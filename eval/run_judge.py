"""
run_judge.py — AI-as-judge for P_open (open-ended) predictions.

Judges two models in parallel:
  * Judge A: api_openai_gpt-5-chat-latest   (param_style=openai)
  * Judge B: api_anthropic_claude-sonnet-4-5-20250929  (param_style=openai; Anthropic route uses OpenAI-style params through AIHub)

Input:  runs/{model}__P_open.json         (already has predictions.full.answer)
Output: runs/_judge/{model}__P_open__judge_{judge_key}.json
        one file per (model, judge) — per-item checkpoint after every row
        (so Ctrl-C / network failure never loses work).

Judge outputs strict JSON:
  {"correctness":"correct"|"partial"|"wrong",
   "hallucination":"none"|"minor"|"major",
   "reason":"..."}

Score mapping:  correct=1.0  partial=0.5  wrong=0.0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
TRIAD_ROOT = HERE.parent
sys.path.insert(0, str(TRIAD_ROOT))
sys.path.insert(0, str(HERE))
from api_eval import Api  # noqa: E402

_API = None
_URL = None


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _gateway():
    global _API, _URL
    if _API is None or _URL is None:
        host = _required_env("AIHUB_HOST")
        port = int(os.getenv("AIHUB_PORT", "8080"))
        user = _required_env("AIHUB_USER")
        token = _required_env("AIHUB_TOKEN")
        _URL = f"http://{host}:{port}/api/v1/data_eval"
        _API = Api(f"http://{host}:{port}", user, token)
    return _API, _URL

# ----------------------------------------------------------------------------
JUDGES = {
    "gpt5": {
        "marker": "api_openai_gpt-5-chat-latest",
        "params": {"max_tokens": 400},
    },
    "claude45": {
        "marker": "api_anthropic_claude-sonnet-4-5-20250929",
        "params": {"max_tokens": 400},
    },
}

RETRYABLE = {1021, 1029, 429, 503, 504}
MAX_RETRIES = 4
BACKOFF_BASE = 1.5

# ----------------------------------------------------------------------------
JUDGE_PROMPT = """You are an impartial evaluation judge for an open-ended question-answering task.
You will receive a question, a reference answer (the ground truth), and a candidate's free-form answer.
Your job is to decide whether the candidate's answer is semantically equivalent to the reference answer in the context of the question.

IMPORTANT:
- Do NOT use any external knowledge to answer the question yourself.
- A minor paraphrase or added polite phrasing that preserves the meaning should still count as "correct".
- If the candidate hedges ("I'm not sure", "maybe X or Y") but still identifies the correct answer as the main choice, count it as "correct".
- If the candidate is partly right (e.g. right entity but wrong detail), mark "partial".
- If the candidate's main claim is different from the reference, mark "wrong".
- "hallucination" describes extra factual claims the candidate added that are NOT in the reference (e.g. a specific date never mentioned). "none" if no extra claim, "minor" if extra but plausible, "major" if extra and wrong/misleading.

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{candidate}

Respond with STRICT JSON only, no markdown code fences, no extra text:
{{"correctness": "correct"|"partial"|"wrong", "hallucination": "none"|"minor"|"major", "reason": "one short sentence"}}
"""


def _call_gateway(marker: str, params: dict, prompt: str,
                  request_id: str, timeout: int = 60) -> dict:
    body = {
        "request_id":   request_id,
        "model_marker": marker,
        "session_id":   f"judge-{marker}",
        "messages":     [{"role": "user",
                          "content": [{"type": "text", "value": prompt}]}],
        "params":       params,
        "timeout":      timeout,
    }
    api, url = _gateway()
    headers = dict(api.get_header())
    last = None
    attempts: list[dict] = []
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout + 10)
            rj = r.json()
        except Exception as e:
            last = f"NET {type(e).__name__}: {str(e)[:160]}"
            attempts.append({"attempt": attempt, "err": last,
                             "ms": int((time.time()-t0)*1000)})
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE * (2**attempt) + random.uniform(0, 0.4))
                continue
            return {"ok": False, "err": last, "attempts": attempts}

        code = rj.get("code")
        ms = int((time.time()-t0)*1000)
        attempts.append({"attempt": attempt, "gw_code": code, "ms": ms})
        if code in (0, None):
            ans = ""
            if isinstance(rj.get("answer"), list) and rj["answer"]:
                ans = rj["answer"][0].get("value", "")
            return {"ok": bool(ans.strip()), "raw": ans, "attempts": attempts,
                    "latency_ms": ms}
        if code in RETRYABLE and attempt < MAX_RETRIES:
            time.sleep(BACKOFF_BASE * (2**attempt) + random.uniform(0, 0.4))
            continue
        last = f"gw={code} msg={str(rj.get('message',''))[:120]}"
        return {"ok": False, "err": last, "attempts": attempts}
    return {"ok": False, "err": last or "unknown", "attempts": attempts}


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_judge(text: str) -> dict:
    """Extract the JSON object from judge's reply. Returns parsed dict or
    {'correctness': None, ...} on failure."""
    if not text:
        return {"correctness": None, "hallucination": None, "reason": "empty"}
    # strip ```json fences
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    # first {...}
    try:
        return json.loads(t)
    except Exception:
        m = _JSON_RE.search(t)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception as e:
                return {"correctness": None, "hallucination": None,
                        "reason": f"parse_err: {e}", "raw": t[:300]}
        return {"correctness": None, "hallucination": None,
                "reason": "no_json", "raw": t[:300]}


SCORE_MAP = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


def _score(parsed: dict):
    v = (parsed or {}).get("correctness")
    if v in SCORE_MAP:
        return SCORE_MAP[v]
    return None


# ----------------------------------------------------------------------------

def _reference_text(rec: dict) -> str:
    """gold answer in plain text, derived from options[answer]."""
    ans_key = rec.get("answer", "")
    opts = rec.get("options", {}) or {}
    gold = opts.get(ans_key, "")
    if gold:
        return str(gold)
    # fallback: the key itself
    return str(ans_key)


def _candidate_text(rec: dict, condition: str = "full") -> str:
    preds = rec.get("predictions", {}) or {}
    p = preds.get(condition) or {}
    if isinstance(p, dict):
        return (p.get("answer") or p.get("response") or p.get("text") or "").strip()
    return str(p).strip()


def _judge_one(rec: dict, judge_key: str, condition: str) -> dict:
    cfg = JUDGES[judge_key]
    q = rec.get("question", "")
    ref = _reference_text(rec)
    cand = _candidate_text(rec, condition)
    if not cand:
        return {"judge": judge_key, "condition": condition, "ok": False,
                "err": "no_candidate", "parsed": None, "score": None}
    prompt = JUDGE_PROMPT.format(question=q, reference=ref, candidate=cand)
    rid = f"judge-{judge_key}-{rec.get('id','?')}"
    res = _call_gateway(cfg["marker"], cfg["params"], prompt, rid)
    if not res.get("ok"):
        return {"judge": judge_key, "condition": condition, "ok": False,
                "err": res.get("err"), "parsed": None, "score": None,
                "attempts": res.get("attempts")}
    raw = res.get("raw", "")
    parsed = _parse_judge(raw)
    return {
        "judge": judge_key,
        "condition": condition,
        "ok": parsed.get("correctness") in SCORE_MAP,
        "parsed": parsed,
        "score": _score(parsed),
        "raw": raw,
        "latency_ms": res.get("latency_ms"),
        "attempts": res.get("attempts"),
    }


def _load_checkpoint(out_path: Path) -> dict:
    if out_path.exists():
        try:
            data = json.load(open(out_path))
            return {r["id"]: r for r in data}
        except Exception:
            return {}
    return {}


def _atomic_write(out_path: Path, records: list):
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_path)


def run_one(model_file: Path, judge_key: str, out_dir: Path,
            condition: str = "full", workers: int = 4, limit: int = 0) -> Path:
    recs = json.load(open(model_file))
    out_path = out_dir / f"{model_file.stem}__judge_{judge_key}.json"
    done = _load_checkpoint(out_path)
    # preserve existing results; only process missing ones
    result_by_id: dict[str, dict] = dict(done)
    todo = []
    for r in recs:
        rid = r.get("id")
        if not rid:
            continue
        prev = done.get(rid, {})
        if prev.get("ok"):
            continue  # already judged
        todo.append(r)
    if limit:
        todo = todo[:limit]
    print(f"[{model_file.name} / {judge_key}] total={len(recs)}  "
          f"cached={len(done)}  todo={len(todo)}  -> {out_path.name}")
    if not todo:
        return out_path

    # snapshot lock-free: we serialize writes after each future finishes
    def work(r):
        res = _judge_one(r, judge_key, condition)
        return (r.get("id"), r, res)

    t0 = time.time()
    done_count = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for fut in as_completed(futs):
            try:
                rid, rec, res = fut.result()
            except Exception as e:
                print(f"  [worker err] {e}")
                continue
            # compose the persisted row: keep id + question + ref + candidate
            # + this judge's result (so the file is self-sufficient)
            prev = result_by_id.get(rid, {})
            row = {
                "id": rid,
                "question": rec.get("question"),
                "reference": _reference_text(rec),
                "candidate": _candidate_text(rec, condition),
                "gold_option": rec.get("answer"),
                "category": rec.get("category"),
                "condition": condition,
                "judge": judge_key,
                "ok": res.get("ok"),
                "parsed": res.get("parsed"),
                "score": res.get("score"),
                "raw": res.get("raw"),
                "err": res.get("err"),
                "latency_ms": res.get("latency_ms"),
                "ts": time.time(),
            }
            # merge: keep old fields if new call failed
            if not row["ok"] and prev.get("ok"):
                pass
            else:
                result_by_id[rid] = row
            done_count += 1
            # per-item checkpoint: write every row
            records = [result_by_id[r.get("id")] for r in recs
                       if r.get("id") in result_by_id]
            _atomic_write(out_path, records)
            if done_count % 20 == 0 or done_count == len(todo):
                ok = sum(1 for v in result_by_id.values() if v.get("ok"))
                dt = time.time() - t0
                rate = done_count / max(dt, 1e-6)
                print(f"  [{model_file.stem} / {judge_key}] "
                      f"{done_count}/{len(todo)} done  ok_total={ok}  "
                      f"{rate:.1f} req/s  elapsed={dt:.0f}s")
    return out_path


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    ap.add_argument("--out-dir",  default=str(HERE / "runs" / "_judge"))
    ap.add_argument("--models", nargs="+", default=None,
                    help="glob-style model prefixes, e.g. gemini-3-pro. "
                         "default = all *__P_open.json in runs/")
    ap.add_argument("--judges", nargs="+", default=list(JUDGES.keys()),
                    choices=list(JUDGES.keys()))
    ap.add_argument("--condition", default="full")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="limit items per (model,judge) for dry-run")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(runs_dir.glob("*__P_open.json"))
    if args.models:
        files = [f for f in files if any(f.name.startswith(m) for m in args.models)]
    if not files:
        print("no __P_open.json files found")
        return

    print(f"=== judges: {args.judges}")
    print(f"=== model files ({len(files)}):")
    for f in files:
        print("  ", f.name)
    print()

    for f in files:
        for jk in args.judges:
            try:
                run_one(f, jk, out_dir, condition=args.condition,
                        workers=args.workers, limit=args.limit)
            except KeyboardInterrupt:
                print("!! interrupted, partial results saved")
                return
            except Exception as e:
                print(f"!! {f.name} / {jk} failed: {e}")


if __name__ == "__main__":
    main()
