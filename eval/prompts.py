"""
TRIAD prompt templates
======================

Three prompt variants used in the benchmark:

  MCQ variants (closed-form, JSON output):
    - P_main  : Normal — direct closed-form instruction
    - P_alt2  : CoT    — step-by-step reasoning before final answer

  Open-ended variant (free-form, JSON output):
    - P_open  : concise natural-language answer + short justification

Design constraints
------------------
* ENGLISH only (dataset is bilingual, but prompts are always English per user decision).
* Options are listed DYNAMICALLY (num_options varies 2-8).
* Strict JSON output enforced; pipeline does one retry if parsing fails.
* Text-Q is always present; Text-D (context + captions) / Image / Audio can be
  ablated independently — the builder receives flags and emits placeholders.
* `category` field from the dataset is NEVER shown to the model
  (only used for post-hoc breakdown analysis).

Placeholder strategy
--------------------
* image OFF → `placeholders/black_224.jpg`    (black RGB 224x224)
* audio OFF → `placeholders/silence_1s.wav`   (1s mono silence, 16 kHz)
* text_d OFF → context / image_caption / audio_caption are explicitly marked as withheld.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

PROMPT_IDS = ("P_main", "P_alt2", "P_open")
Mode = Literal["mcq", "open"]


# --------------------------------------------------------------------------- system prompts

_SYS_MCQ_MAIN = (
    "You are a careful multimodal assistant. "
    "You will be given a question together with up to three context modalities "
    "(a short text passage, an image, and an audio clip). "
    "Exactly one option is the correct answer. "
    "Respond with a single JSON object and nothing else."
)

_SYS_MCQ_COT = (
    "You are a careful multimodal assistant. "
    "You will be given a question and up to three context modalities (text, image, audio). "
    "Before answering, think step by step about what each modality contributes "
    "and whether any of them is uninformative (e.g. a blank image or a silent clip). "
    "Then select exactly one option. Respond with a single JSON object only."
)

_SYS_OPEN = (
    "You are a careful multimodal assistant. "
    "You will be given a question together with up to three context modalities "
    "(text, image, audio). Answer the question in concise natural language "
    "(one short sentence is preferred). "
    "If the available evidence is insufficient or ambiguous, say so explicitly. "
    "Respond with a single JSON object and nothing else."
)


# --------------------------------------------------------------------------- output schema hints

_MCQ_SCHEMA = (
    'Output JSON schema:\n'
    '{\n'
    '  "answer":    "<one of the option keys, e.g. option_A>",\n'
    '  "reasoning": "<one or two short sentences>"\n'
    '}\n'
    'Do not output anything outside the JSON object. Do not wrap it in Markdown.'
)

_MCQ_SCHEMA_COT = (
    'First think through the problem internally, then output ONLY the following JSON:\n'
    '{\n'
    '  "reasoning": "<brief chain of thought, 2-4 sentences>",\n'
    '  "answer":    "<one of the option keys, e.g. option_A>"\n'
    '}\n'
    'No Markdown, no prose outside the JSON.'
)

_OPEN_SCHEMA = (
    'Output JSON schema:\n'
    '{\n'
    '  "answer":     "<concise natural-language answer, ideally one sentence>",\n'
    '  "confidence": "<low | medium | high>",\n'
    '  "reasoning":  "<one or two short sentences>"\n'
    '}\n'
    'Do not output anything outside the JSON object. Do not wrap it in Markdown.'
)


# --------------------------------------------------------------------------- helpers

def _format_options(options: dict[str, str]) -> str:
    """Render options as 'option_A: ...' lines in the dataset's native order."""
    return "\n".join(f"  {k}: {v}" for k, v in options.items())


def _modality_block(
    *,
    context: str,
    image_caption: str,
    audio_caption: str,
    text_d_on: bool,
    image_on: bool,
    audio_on: bool,
) -> str:
    """
    Render a human-readable description of which modalities are provided.
    The actual image / audio bytes are attached separately by the inference client;
    this block only covers the TEXT side and annotates any ablated modalities.
    """
    lines: list[str] = []

    if text_d_on:
        if context:       lines.append(f"[Context passage]\n{context}")
        if image_caption: lines.append(f"[Image caption]\n{image_caption}")
        if audio_caption: lines.append(f"[Audio caption]\n{audio_caption}")
    else:
        lines.append("[Context passage]\n(withheld in this condition)")
        lines.append("[Image caption]\n(withheld in this condition)")
        lines.append("[Audio caption]\n(withheld in this condition)")

    if image_on:
        lines.append("[Image]\n(attached as an input image)")
    else:
        lines.append("[Image]\n(replaced by a blank placeholder — no visual information)")

    if audio_on:
        lines.append("[Audio]\n(attached as an input audio clip)")
    else:
        lines.append("[Audio]\n(replaced by a silent placeholder — no acoustic information)")

    return "\n\n".join(lines)


# --------------------------------------------------------------------------- user-message builders

def _user_mcq(
    sample: dict,
    *,
    text_d_on: bool,
    image_on: bool,
    audio_on: bool,
    cot: bool,
) -> str:
    block = _modality_block(
        context=sample.get("context", ""),
        image_caption=sample.get("image_caption", ""),
        audio_caption=sample.get("audio_caption", ""),
        text_d_on=text_d_on,
        image_on=image_on,
        audio_on=audio_on,
    )
    options_str = _format_options(sample["options"])
    schema = _MCQ_SCHEMA_COT if cot else _MCQ_SCHEMA
    return (
        f"{block}\n\n"
        f"[Question]\n{sample['question']}\n\n"
        f"[Options]\n{options_str}\n\n"
        f"{schema}"
    )


def _user_open(
    sample: dict,
    *,
    text_d_on: bool,
    image_on: bool,
    audio_on: bool,
) -> str:
    block = _modality_block(
        context=sample.get("context", ""),
        image_caption=sample.get("image_caption", ""),
        audio_caption=sample.get("audio_caption", ""),
        text_d_on=text_d_on,
        image_on=image_on,
        audio_on=audio_on,
    )
    return (
        f"{block}\n\n"
        f"[Question]\n{sample['question']}\n\n"
        f"{_OPEN_SCHEMA}"
    )


# --------------------------------------------------------------------------- placeholder handling

_PLACEHOLDER_DIR  = Path(__file__).resolve().parent / "placeholders"
_BLACK_IMG_PATH   = _PLACEHOLDER_DIR / "black_224.jpg"
_SILENCE_WAV_PATH = _PLACEHOLDER_DIR / "silence_1s.wav"


def ensure_placeholders() -> tuple[Path, Path]:
    """Create a black image + a silent wav on disk if missing; return their paths."""
    _PLACEHOLDER_DIR.mkdir(parents=True, exist_ok=True)

    if not _BLACK_IMG_PATH.exists():
        try:
            from PIL import Image  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "Pillow is required for the black placeholder image. pip install pillow"
            ) from e
        Image.new("RGB", (224, 224), (0, 0, 0)).save(_BLACK_IMG_PATH, "JPEG", quality=90)

    if not _SILENCE_WAV_PATH.exists():
        import struct
        import wave
        sr, n = 16000, 16000  # 1 s of 16-bit mono silence @ 16 kHz
        with wave.open(str(_SILENCE_WAV_PATH), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(struct.pack("<" + "h" * n, *([0] * n)))

    return _BLACK_IMG_PATH, _SILENCE_WAV_PATH


# --------------------------------------------------------------------------- public API

def build_prompt(
    sample: dict,
    *,
    prompt_id: str,
    text_d: bool,
    image: bool,
    audio: bool,
    mode: Mode = "mcq",
) -> dict:
    """
    Build a prompt bundle for a single (sample, ablation, prompt_variant) cell.

    Returns dict with:
      system, user, image_path, audio_path, prompt_id, mode, ablation
    """
    if prompt_id not in PROMPT_IDS:
        raise ValueError(f"unknown prompt_id {prompt_id!r}; expected one of {PROMPT_IDS}")
    if mode == "mcq" and prompt_id == "P_open":
        raise ValueError("P_open cannot be used in mcq mode")
    if mode == "open" and prompt_id != "P_open":
        raise ValueError("open mode requires prompt_id=P_open")

    black, silence = ensure_placeholders()
    image_path = sample["image_path"] if image else str(black)
    audio_path = sample["audio_path"] if audio else str(silence)

    if mode == "mcq":
        if prompt_id == "P_main":
            system = _SYS_MCQ_MAIN
            user   = _user_mcq(sample, text_d_on=text_d, image_on=image, audio_on=audio, cot=False)
        else:  # P_alt2
            system = _SYS_MCQ_COT
            user   = _user_mcq(sample, text_d_on=text_d, image_on=image, audio_on=audio, cot=True)
    else:
        system = _SYS_OPEN
        user   = _user_open(sample, text_d_on=text_d, image_on=image, audio_on=audio)

    return {
        "system":     system,
        "user":       user,
        "image_path": image_path,
        "audio_path": audio_path,
        "prompt_id":  prompt_id,
        "mode":       mode,
        "ablation":   {"text_d": text_d, "image": image, "audio": audio},
    }


# --------------------------------------------------------------------------- quick self-test

if __name__ == "__main__":
    demo = {
        "id":            "group_1_1",
        "question":      "When is the school meeting scheduled?",
        "context":       "He told the parents to come to school for a meeting.",
        "image_path":    "/tmp/fake.jpg",
        "audio_path":    "/tmp/fake.wav",
        "image_caption": "A picture of a calendar with Sunday circled.",
        "audio_caption": "Someone said, 'Parents, please take note: remember to come to the school on this day.'",
        "options": {
            "option_A": "This Sunday",
            "option_B": "Next week",
            "option_C": "The time is still unknown",
            "option_D": "There is no meeting",
        },
        "answer": "option_A",
    }
    for pid in ("P_main", "P_alt2"):
        b = build_prompt(demo, prompt_id=pid, text_d=True, image=True, audio=True, mode="mcq")
        print(f"=========== {pid} (all modalities ON) ===========")
        print("SYSTEM:", b["system"])
        print("USER:\n" + b["user"])
        print()
    b = build_prompt(demo, prompt_id="P_main", text_d=False, image=False, audio=True, mode="mcq")
    print("=========== P_main (text_d=OFF, image=OFF, audio=ON) ===========")
    print(b["user"])
    print()
    bo = build_prompt(demo, prompt_id="P_open", text_d=True, image=True, audio=True, mode="open")
    print("=========== P_open ===========")
    print("SYSTEM:", bo["system"])
    print("USER:\n" + bo["user"])
