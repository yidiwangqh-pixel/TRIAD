"""
TRIAD inference pipeline
========================

Orchestrates (model × ablation × prompt_variant × sample) inference cells
for ONE (model, prompt) pair per invocation. The benchmark now keeps three
prompt variants: normal MCQ (P_main), CoT MCQ (P_alt2), and open-ended QA
(P_open, scored by AI judge).

Output layout
-------------
Each invocation produces ONE final JSON file at::

    runs/<model>__<prompt>.json

whose contents are a deep copy of the source dataset (array of samples),
with every sample augmented by a new top-level key::

    "predictions": {
        "full":       {...per-ablation record...},
        "no_text_d":  {...},
        "no_image":   {...},
        "no_audio":   {...},
        "text_only":  {...},
        "image_only": {...},
        "audio_only": {...},
        "none":       {...}
    }

Each ablation record stores: answer, correct, ok, error, tokens_in,
tokens_out, latency_ms, attempts, finish_reason, raw, parsed.

Crash safety + resume
---------------------
During the run, every completed cell is appended to an append-only
shadow JSONL at::

    runs/_shadow/<model>__<prompt>.jsonl

so that a crash loses at most the in-flight cell.  Re-running the same
command will pick up the shadow, skip all ok=True rows, and retry the
rest.  When the run finishes, the shadow is merged into the final JSON
atomically (write to .tmp, then os.replace).

Usage
-----
Single (model, prompt) real run::

    python run_eval.py \
        --client aihub \
        --model gemini-2.5-flash \
        --prompt P_main \
        --mode mcq

Smoke (mock client, 5 samples)::

    python run_eval.py --smoke

Design
------
* `Cell`          = (sample_id, model, ablation, prompt_id, mode)
* `CellResult`    = raw + parsed output plus bookkeeping
* `Client`        = abstract base; `MockClient` returns deterministic fakes
* JSONL shadow    = append-only, one record per line, flushes after every write
* `already_done`  = rebuilds a key-set from an existing shadow for resumption
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Iterator

# local imports
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import build_prompt, ensure_placeholders, PROMPT_IDS  # noqa: E402


# =============================================================================
# Ablation matrix
# =============================================================================

# 8 ablation cells = 2^3 over (text_d, image, audio).
# Key format: "<Td><I><A>" with 1/0 flags, e.g. "111" = full modality.
ABLATION_MATRIX: dict[str, dict[str, bool]] = {
    "full":      {"text_d": True,  "image": True,  "audio": True},   # 111
    "no_text_d": {"text_d": False, "image": True,  "audio": True},   # 011
    "no_image":  {"text_d": True,  "image": False, "audio": True},   # 101
    "no_audio":  {"text_d": True,  "image": True,  "audio": False},  # 110
    "text_only": {"text_d": True,  "image": False, "audio": False},  # 100
    "image_only":{"text_d": False, "image": True,  "audio": False},  # 010
    "audio_only":{"text_d": False, "image": False, "audio": True},   # 001
    "none":      {"text_d": False, "image": False, "audio": False},  # 000
}

DEFAULT_ABLATIONS_MCQ   = list(ABLATION_MATRIX.keys())
DEFAULT_ABLATIONS_OPEN  = ["full"]         # open-ended: full-modality only (per plan A)


# =============================================================================
# Data structures
# =============================================================================

@dataclass(frozen=True)
class Cell:
    sample_id: str
    model:     str
    ablation:  str
    prompt_id: str
    mode:      str                     # "mcq" | "open"

    def key(self) -> str:
        # stable key used for resumption
        return f"{self.model}|{self.ablation}|{self.prompt_id}|{self.mode}|{self.sample_id}"


@dataclass
class CellResult:
    cell:        dict
    ok:          bool
    parsed:      dict | None            # parsed JSON (answer, reasoning, ...)
    raw:         str                    # raw text the model returned
    error:       str | None             # tag such as "JSON_PARSE", "HTTP_500", ...
    latency_ms:  int
    tokens_in:   int | None
    tokens_out:  int | None
    attempts:    int
    model_meta:  dict = field(default_factory=dict)  # finish_reason, version, etc.
    ts:          float = field(default_factory=time.time)


# =============================================================================
# Client abstraction
# =============================================================================

class Client(ABC):
    """Abstract multimodal chat client."""

    name: str = "abstract"

    @abstractmethod
    def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        image_path: str,
        audio_path: str,
        attach_image: bool,
        attach_audio: bool,
        timeout: int = 90,
    ) -> dict:
        """
        Return a dict with keys:
          text, tokens_in, tokens_out, finish_reason, raw_response
        Raise on transport error; wrapper handles retries.
        """


class MockClient(Client):
    """Deterministic mock for smoke-tests and CI."""

    name = "mock"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def chat(self, *, model, system, user, image_path, audio_path,
             attach_image, attach_audio, timeout=90):
        # Fake latency
        time.sleep(0.01)
        # Extract the options block and pretend-pick the first one for MCQ,
        # or emit a short open-ended answer otherwise.
        m = re.search(r"\[Options\]\n((?:\s+option_[A-Z]:[^\n]+\n?)+)", user)
        if m:
            first_opt = re.search(r"option_([A-Z])", m.group(1)).group(1)
            payload = {
                "answer":   f"option_{first_opt}",
                "reasoning": f"[mock:{model}] deterministic fake pick",
            }
        else:
            payload = {
                "answer":     f"[mock:{model}] uncertain given the provided evidence.",
                "confidence": "low",
                "reasoning":  "Mock client — no real inference performed.",
            }
        text = json.dumps(payload, ensure_ascii=False)
        # Fake token counts
        return {
            "text":          text,
            "tokens_in":     max(1, len(user) // 4),
            "tokens_out":    max(1, len(text) // 4),
            "finish_reason": "stop",
            "raw_response":  {"_mock": True, "model": model},
        }


# =============================================================================
# JSON parsing helpers
# =============================================================================

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")

def parse_json_loose(text: str) -> dict | None:
    """
    Try hard to extract a JSON object from the model's raw text.
    Handles markdown fences, leading prose, trailing garbage.
    """
    if not text:
        return None
    # strip common markdown fences
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    # direct parse
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # find the first {...} span
    m = _JSON_BLOCK_RE.search(t)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# =============================================================================
# IO: dataset + output writer
# =============================================================================

def iter_samples(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_samples(path: Path, limit: int | None = None) -> list[dict]:
    out = []
    for i, s in enumerate(iter_samples(path)):
        if limit is not None and i >= limit:
            break
        out.append(s)
    return out


class JsonlWriter:
    """Thread-safe append-only JSONL writer (worker-internal concurrency)."""
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self.f.write(line)
            self.f.flush()

    def close(self) -> None:
        try:
            with self._lock:
                self.f.close()
        except Exception:
            pass


def already_done_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                c = rec.get("cell") or {}
                k = "{m}|{a}|{p}|{o}|{s}".format(
                    m=c.get("model"), a=c.get("ablation"),
                    p=c.get("prompt_id"), o=c.get("mode"),
                    s=c.get("sample_id"),
                )
                if rec.get("ok"):          # only skip successful rows; retry errors
                    keys.add(k)
            except Exception:
                continue
    return keys


# =============================================================================
# Shadow-JSONL -> nested JSON merger
# =============================================================================

def _ablation_view(rec: dict, gold: str | None) -> dict:
    """
    Distill a shadow-jsonl row into the per-ablation object embedded
    inside each sample's "predictions" dict.  Keep enough info to debug
    failures but avoid dumping the full AIHub attempts log to disk.
    """
    parsed      = rec.get("parsed") or {}
    pred_answer = parsed.get("answer") if isinstance(parsed, dict) else None
    correct     = None
    if rec.get("ok") and pred_answer is not None and gold is not None:
        correct = (pred_answer == gold)

    mm = rec.get("model_meta") or {}
    return {
        "ok":            rec.get("ok"),
        "answer":        pred_answer,
        "correct":       correct,
        "parsed":        parsed,
        "raw":           rec.get("raw", ""),
        "error":         rec.get("error"),
        "tokens_in":     rec.get("tokens_in"),
        "tokens_out":    rec.get("tokens_out"),
        "latency_ms":    rec.get("latency_ms"),
        "attempts":      rec.get("attempts"),
        "finish_reason": mm.get("finish_reason"),
        "ts":            rec.get("ts"),
    }


def merge_shadow_to_json(
    *,
    shadow_path: Path,
    source_dataset: Path,
    out_path: Path,
    model: str,
    prompt_id: str,
    mode: str,
) -> dict:
    """
    Read the shadow JSONL produced during a run, group rows by
    sample_id, and emit one final JSON file in the same shape as
    `source_dataset` with an extra "predictions" dict per sample.

    Writes atomically (.tmp then os.replace).  Returns a small stats dict.
    """
    # Load source dataset exactly as-is (keeps original key ordering & format).
    if source_dataset.suffix == ".jsonl":
        source = [json.loads(line) for line in source_dataset.open("r", encoding="utf-8") if line.strip()]
    else:
        source = json.load(source_dataset.open("r", encoding="utf-8"))
    if not isinstance(source, list):
        raise RuntimeError(f"source dataset must be a JSON array, got {type(source)}")

    # Gold answers: look up by id.
    gold_by_id = {s.get("id"): s.get("answer") for s in source}

    # Deep-copy so we can mutate without touching caller's state.
    out_samples = deepcopy(source)
    by_id = {s["id"]: s for s in out_samples}

    # Collect shadow rows for THIS (model, prompt, mode) triple.
    ablation_counts: dict[str, int] = {}
    skipped_foreign = 0
    if shadow_path.exists():
        with shadow_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                c = rec.get("cell") or {}
                if (c.get("model")    != model  or
                    c.get("prompt_id") != prompt_id or
                    c.get("mode")      != mode):
                    skipped_foreign += 1
                    continue
                sid = c.get("sample_id")
                abl = c.get("ablation")
                sample = by_id.get(sid)
                if sample is None:
                    continue  # sample no longer in the dataset
                preds = sample.setdefault("predictions", {})
                # Last row wins (resume case: a successful retry overwrites an earlier error)
                preds[abl] = _ablation_view(rec, gold_by_id.get(sid))
                ablation_counts[abl] = ablation_counts.get(abl, 0) + 1

    # Atomic write.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(out_samples, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_path)

    return {
        "out_path":         str(out_path),
        "samples":          len(out_samples),
        "rows_merged":      sum(ablation_counts.values()),
        "ablation_counts":  ablation_counts,
        "shadow_foreign":   skipped_foreign,
    }


# =============================================================================
# Cell iteration
# =============================================================================

def enumerate_cells(
    *,
    samples:   list[dict],
    models:    list[str],
    ablations: list[str],
    prompts:   list[str],
    mode:      str,
) -> Iterator[tuple[Cell, dict, dict]]:
    """Yield (cell, sample, ablation_flags) tuples in a stable order."""
    for model, ab_name, pid, sample in product(models, ablations, prompts, samples):
        flags = ABLATION_MATRIX[ab_name]
        cell = Cell(
            sample_id=sample["id"],
            model=model,
            ablation=ab_name,
            prompt_id=pid,
            mode=mode,
        )
        yield cell, sample, flags


# =============================================================================
# Inference driver
# =============================================================================

def run_cell(
    *,
    client:   Client,
    cell:     Cell,
    sample:   dict,
    flags:    dict,
    max_retries: int = 1,
    timeout:  int = 90,
) -> CellResult:
    """Run ONE cell with one JSON-parse retry on failure."""
    bundle = build_prompt(
        sample,
        prompt_id=cell.prompt_id,
        text_d=flags["text_d"],
        image=flags["image"],
        audio=flags["audio"],
        mode=cell.mode,
    )

    attempts, last_error, last_raw = 0, None, ""
    last_meta: dict = {}
    t0 = time.time()
    tokens_in = tokens_out = None
    parsed: dict | None = None

    while attempts <= max_retries:
        attempts += 1
        try:
            resp = client.chat(
                model=cell.model,
                system=bundle["system"],
                user=bundle["user"],
                image_path=bundle["image_path"],
                audio_path=bundle["audio_path"],
                attach_image=flags["image"] or True,   # always attach (real or placeholder)
                attach_audio=flags["audio"] or True,
                timeout=timeout,
            )
            last_raw = resp.get("text", "") or ""
            tokens_in = resp.get("tokens_in")
            tokens_out = resp.get("tokens_out")
            last_meta = {
                "finish_reason": resp.get("finish_reason"),
                "raw_keys":      list((resp.get("raw_response") or {}).keys())[:8],
            }
            parsed = parse_json_loose(last_raw)
            if parsed is not None:
                last_error = None
                break
            last_error = "JSON_PARSE"
        except Exception as e:
            last_error = f"CLIENT_ERR:{type(e).__name__}:{str(e)[:200]}"

    latency_ms = int((time.time() - t0) * 1000)
    return CellResult(
        cell=asdict(cell),
        ok=parsed is not None,
        parsed=parsed,
        raw=last_raw,
        error=last_error,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        attempts=attempts,
        model_meta=last_meta,
    )


def run_all(
    *,
    client:    Client,
    data_path: Path,                      # jsonl used by the inference loop
    shadow_path: Path,                    # append-only per-cell log
    final_json_path: Path,                # final nested JSON (merge target)
    source_dataset: Path,                 # original JSON whose shape we mirror
    model:     str,
    prompt_id: str,
    mode:      str,
    ablations: list[str],
    sample_limit: int | None = None,
    max_retries:  int = 1,
    timeout:      int = 90,
    resume:       bool = True,
    log_every:    int = 25,
    concurrency:  int = 1,
) -> dict:
    """Main loop for ONE (model, prompt) pair.  Returns a stats dict.

    When ``concurrency > 1`` cells are dispatched in parallel via a
    ThreadPoolExecutor (I/O-bound HTTP calls; the underlying client must
    be thread-safe, which AIHubClient is — it builds a fresh request per
    call and has no shared mutable state).
    """
    ensure_placeholders()
    samples = load_samples(data_path, limit=sample_limit)
    done_keys = already_done_keys(shadow_path) if resume else set()
    writer = JsonlWriter(shadow_path)

    n_total = len(samples) * len(ablations)
    # Counters mutated from worker threads — guard with a lock.
    counters = {"ok": 0, "err": 0, "skipped": 0, "done": 0}
    counters_lock = threading.Lock()
    t_start = time.time()

    print(f"[run_all] model={model}  prompt={prompt_id}  mode={mode}  "
          f"samples={len(samples)}  ablations={len(ablations)}  "
          f"total_cells={n_total}  resume={resume} "
          f"(already_done={len(done_keys)}) concurrency={concurrency}")

    # Materialise the pending work list (skip already-done cells up front).
    pending: list[tuple[Cell, dict, dict]] = []
    for cell, sample, flags in enumerate_cells(
        samples=samples, models=[model], ablations=ablations,
        prompts=[prompt_id], mode=mode,
    ):
        if cell.key() in done_keys:
            counters["skipped"] += 1
            continue
        pending.append((cell, sample, flags))

    n_remaining = len(pending)

    def _run_one(cell: Cell, sample: dict, flags: dict):
        result = run_cell(
            client=client, cell=cell, sample=sample, flags=flags,
            max_retries=max_retries, timeout=timeout,
        )
        writer.write(asdict(result))
        with counters_lock:
            counters["done"] += 1
            if result.ok:
                counters["ok"] += 1
            else:
                counters["err"] += 1
            if counters["done"] % log_every == 0:
                elapsed = time.time() - t_start
                rate = counters["done"] / max(elapsed, 1e-6)
                remaining = max(0, n_remaining - counters["done"])
                eta = remaining / max(rate, 1e-6)
                print(f"  [{model}|{prompt_id}] "
                      f"[{counters['done']}/{n_remaining}] "
                      f"ok={counters['ok']} err={counters['err']} "
                      f"skip={counters['skipped']} "
                      f"rate={rate:.2f}c/s  eta={eta/60:.1f}min")
        return result

    try:
        if concurrency <= 1:
            for cell, sample, flags in pending:
                _run_one(cell, sample, flags)
        else:
            with ThreadPoolExecutor(max_workers=concurrency,
                                    thread_name_prefix=f"{model}_{prompt_id}") as ex:
                futures = [ex.submit(_run_one, c, s, f) for c, s, f in pending]
                for fut in as_completed(futures):
                    # Propagate unexpected exceptions so we don't silently drop cells.
                    fut.result()
    finally:
        writer.close()

    n_ok, n_err, n_skipped, n_done = (
        counters["ok"], counters["err"], counters["skipped"], counters["done"],
    )

    # Merge shadow -> nested JSON (even on partial runs, so the file is always current).
    merge_stats = merge_shadow_to_json(
        shadow_path=shadow_path,
        source_dataset=source_dataset,
        out_path=final_json_path,
        model=model,
        prompt_id=prompt_id,
        mode=mode,
    )

    stats = {
        "model":             model,
        "prompt_id":         prompt_id,
        "mode":              mode,
        "total_cells":       n_total,
        "already_done":      len(done_keys),
        "executed":          n_done,
        "ok":                n_ok,
        "err":               n_err,
        "skipped_resumed":   n_skipped,
        "elapsed_sec":       round(time.time() - t_start, 2),
        "shadow_path":       str(shadow_path),
        "final_json_path":   str(final_json_path),
        "merge":             merge_stats,
    }
    print(f"[run_all] DONE {stats}")
    return stats


# =============================================================================
# CLI
# =============================================================================

def _parse_csv(arg: str | None, default: list[str]) -> list[str]:
    if arg is None or arg == "":
        return default
    return [x.strip() for x in arg.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(
        description="TRIAD inference pipeline — runs ONE (model, prompt) pair per invocation. "
                    "Use P_main/P_alt2 with --mode mcq and P_open with --mode open."
    )
    # I/O
    data_dir = HERE.parent / "data"
    ap.add_argument("--data",   default=str(data_dir / "triad_clean.jsonl"),
                    help="JSONL used by the inference loop (produced by data_fixer.py)")
    ap.add_argument("--source", default=str(data_dir / "all-modality_ambiguity_complete_with_categories.json"),
                    help="Original JSON dataset whose shape the final output mirrors")
    ap.add_argument("--out-dir", default=str(HERE / "runs"),
                    help="Directory for final JSON outputs (one per model×prompt)")
    # What to run — MUST be a single combination
    ap.add_argument("--model",     required=False, default=None,
                    help="SINGLE model alias (required unless --smoke)")
    ap.add_argument("--prompt",    required=False, default=None,
                    help="SINGLE prompt id: P_main (normal MCQ), P_alt2 (CoT MCQ), or P_open (open answer)")
    ap.add_argument("--mode",      default="mcq", choices=["mcq", "open"])
    ap.add_argument("--ablations", default="",
                    help="comma list; empty=default-for-mode (8 for mcq, 1 for open)")
    # Run-time knobs
    ap.add_argument("--limit",     type=int, default=None, help="first N samples only")
    ap.add_argument("--retries",   type=int, default=1,    help="JSON-parse retries per cell")
    ap.add_argument("--timeout",   type=int, default=90)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="Number of cells to run in parallel WITHIN this worker "
                         "(threads). 1 = serial (default). 4 is a safe start.")
    # Client / smoke
    ap.add_argument("--client",    default="aihub", choices=["mock", "aihub"])
    ap.add_argument("--smoke",     action="store_true",
                    help="mock client + 5 samples + full ablation matrix (P_main, mcq)")
    args = ap.parse_args()

    # Smoke shortcut: mock client, fixed (mock-v1, P_main, mcq, 5 samples).
    if args.smoke:
        args.client = "mock"
        args.model  = args.model  or "mock-v1"
        args.prompt = args.prompt or "P_main"
        args.mode   = "mcq"
        args.limit  = args.limit or 5

    if not args.model or not args.prompt:
        ap.error("--model and --prompt are required (one pair per invocation).")
    if args.prompt not in PROMPT_IDS:
        ap.error(f"unknown --prompt {args.prompt!r}; expected one of {', '.join(PROMPT_IDS)}")

    # Default ablations depend on mode.
    if args.mode == "mcq":
        default_ab = DEFAULT_ABLATIONS_MCQ
    else:
        default_ab = DEFAULT_ABLATIONS_OPEN
    ablations = _parse_csv(args.ablations, default_ab)

    # Validate prompt/mode compatibility (propagates the same rule as prompts.build_prompt).
    if args.mode == "mcq"  and args.prompt == "P_open":
        ap.error("P_open is only valid with --mode open")
    if args.mode == "open" and args.prompt != "P_open":
        ap.error("open mode requires --prompt P_open")

    # Paths: final JSON + shadow JSONL are both keyed by (model, prompt).
    out_dir     = Path(args.out_dir)
    tag         = f"{args.model}__{args.prompt}"
    final_json  = out_dir / f"{tag}.json"
    shadow_dir  = out_dir / "_shadow"
    shadow_json = shadow_dir / f"{tag}.jsonl"

    # Client.
    if args.client == "mock":
        client: Client = MockClient()
    elif args.client == "aihub":
        from aihub_client import AIHubClient
        client = AIHubClient()
    else:
        raise NotImplementedError(f"client={args.client} not wired yet")

    run_all(
        client=client,
        data_path=Path(args.data),
        shadow_path=shadow_json,
        final_json_path=final_json,
        source_dataset=Path(args.source),
        model=args.model,
        prompt_id=args.prompt,
        mode=args.mode,
        ablations=ablations,
        sample_limit=args.limit,
        max_retries=args.retries,
        timeout=args.timeout,
        resume=not args.no_resume,
        log_every=args.log_every,
        concurrency=args.concurrency,
    )


if __name__ == "__main__":
    main()
