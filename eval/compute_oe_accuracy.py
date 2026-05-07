"""
compute_oe_accuracy.py — aggregate AI-judge results for P_open predictions.

Reads runs/_judge/{model}__P_open__judge_{judge}.json and reports:
  * per-model accuracy under each judge  (score: correct=1, partial=0.5, wrong=0)
  * MEAN (consensus) accuracy across 2 judges  -- this is the primary metric
  * STRICT accuracy: 1 only if BOTH judges say "correct"
  * Cohen's kappa between the two judges (ternary: correct/partial/wrong)
  * per-category breakdown (by category.level)

Output: stdout table + optional CSV via --csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE_DIR = HERE / "runs" / "_judge"


def _load(judge_dir: Path) -> dict:
    """Return nested dict: results[model][judge_key][item_id] = row."""
    out: dict[str, dict[str, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict))
    for p in sorted(judge_dir.glob("*__P_open__judge_*.json")):
        m = re.match(r"(.+)__P_open__judge_(.+)\.json", p.name)
        if not m:
            continue
        model, judge = m.group(1), m.group(2)
        rows = json.load(open(p))
        for r in rows:
            out[model][judge][r["id"]] = r
    return out


def _cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    """pairs = list of (label_a, label_b). Returns Cohen's kappa."""
    if not pairs:
        return float("nan")
    labels = sorted({l for pair in pairs for l in pair if l is not None})
    if not labels:
        return float("nan")
    n = len(pairs)
    # observed agreement
    po = sum(1 for a, b in pairs if a == b and a is not None) / n
    # expected agreement
    pa_a = {l: sum(1 for a, _ in pairs if a == l) / n for l in labels}
    pa_b = {l: sum(1 for _, b in pairs if b == l) / n for l in labels}
    pe = sum(pa_a[l] * pa_b[l] for l in labels)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def aggregate(results: dict, judges: list[str]) -> list[dict]:
    rows = []
    for model, per_judge in sorted(results.items()):
        # per-judge scores
        per_judge_mean: dict[str, float] = {}
        per_judge_n:    dict[str, int] = {}
        for jk in judges:
            items = per_judge.get(jk, {})
            scores = [r.get("score") for r in items.values()
                      if r.get("score") is not None]
            per_judge_n[jk] = len(scores)
            per_judge_mean[jk] = sum(scores) / len(scores) if scores else float("nan")

        # combined: for each item_id present in BOTH judges
        ids = set(per_judge.get(judges[0], {}).keys())
        for jk in judges[1:]:
            ids &= set(per_judge.get(jk, {}).keys())
        mean_scores = []
        strict_scores = []
        kappa_pairs = []
        cat_bucket: dict[str, list[float]] = defaultdict(list)
        for iid in ids:
            vs = [per_judge[jk][iid].get("score") for jk in judges]
            cs = [(per_judge[jk][iid].get("parsed") or {}).get("correctness")
                  for jk in judges]
            if any(v is None for v in vs):
                continue
            mean = sum(vs) / len(vs)
            strict = 1.0 if all(c == "correct" for c in cs) else 0.0
            mean_scores.append(mean)
            strict_scores.append(strict)
            if len(judges) == 2:
                kappa_pairs.append((cs[0], cs[1]))
            # pick any judge's category
            cat = (per_judge[judges[0]][iid].get("category") or {}).get("level", "Unknown")
            cat_bucket[cat].append(mean)

        rows.append({
            "model": model,
            "n_both": len(mean_scores),
            **{f"acc_{jk}": per_judge_mean[jk] for jk in judges},
            **{f"n_{jk}": per_judge_n[jk] for jk in judges},
            "acc_mean":   (sum(mean_scores) / len(mean_scores))   if mean_scores   else float("nan"),
            "acc_strict": (sum(strict_scores) / len(strict_scores)) if strict_scores else float("nan"),
            "kappa":      _cohens_kappa(kappa_pairs) if len(judges) == 2 else float("nan"),
            "by_category": {c: sum(v) / len(v) for c, v in cat_bucket.items()},
        })
    return rows


def _fmt(v):
    if v is None:
        return "  -   "
    if isinstance(v, float):
        if v != v:  # NaN
            return "  -   "
        return f"{v:.3f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-dir", default=str(JUDGE_DIR))
    ap.add_argument("--judges", nargs="+", default=["gpt5", "claude45"])
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    results = _load(Path(args.judge_dir))
    if not results:
        print(f"no results in {args.judge_dir}")
        return

    rows = aggregate(results, args.judges)

    # ---- main table ----
    print("\n=== OE accuracy (P_open, condition=full) ===")
    hdr = ["model", "n", *[f"acc_{j}" for j in args.judges],
           "acc_mean(⭐)", "acc_strict", "kappa"]
    print("  " + "  ".join(f"{h:>14}" for h in hdr))
    for r in rows:
        line = [r["model"], str(r["n_both"]),
                *[_fmt(r.get(f"acc_{j}")) for j in args.judges],
                _fmt(r["acc_mean"]), _fmt(r["acc_strict"]), _fmt(r["kappa"])]
        print("  " + "  ".join(f"{c:>14}" for c in line))

    # ---- per-category breakdown ----
    print("\n=== by category.level (acc_mean) ===")
    all_cats = sorted({c for r in rows for c in r["by_category"]})
    print("  " + f"{'model':>28}  " + "  ".join(f"{c:>18}" for c in all_cats))
    for r in rows:
        cells = [_fmt(r["by_category"].get(c)) for c in all_cats]
        print("  " + f"{r['model']:>28}  " + "  ".join(f"{x:>18}" for x in cells))

    # ---- raw per-judge sample sizes ----
    print("\n=== per-judge sample sizes (non-null score) ===")
    for r in rows:
        cells = [f"{j}={r.get(f'n_{j}')}" for j in args.judges]
        print(f"  {r['model']:<35}  " + "  ".join(cells))

    # ---- csv ----
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "n_both",
                        *[f"acc_{j}" for j in args.judges],
                        "acc_mean", "acc_strict", "kappa"])
            for r in rows:
                w.writerow([r["model"], r["n_both"],
                            *[r.get(f"acc_{j}") for j in args.judges],
                            r["acc_mean"], r["acc_strict"], r["kappa"]])
        print(f"\nCSV -> {args.csv}")


if __name__ == "__main__":
    main()
