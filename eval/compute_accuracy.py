#!/usr/bin/env python3
"""
MCQ accuracy table.
Denominator is FIXED to 327 per (model, prompt) cell (= benchmark size).
A cell = (# rows where predictions[<mod>].correct is True) / 327.
Truncated / failed / missing rows count as WRONG (no special handling).

Outputs:
  - markdown table (stdout)
  - tables/main_mcq.tex    (LaTeX booktabs)
Skips:
  - cells whose (model,prompt) wasn't actually run at 327 scale (e.g. gemini-2.5-pro smoke)
  - P_open (scored separately by run_judge.py + compute_oe_accuracy.py)
"""
import json, os, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs", "_salvaged")          # prefer salvaged
FALLBACK = os.path.join(HERE, "runs")                        # fall back if _salvaged empty
OUT_TEX  = os.path.abspath(os.path.join(HERE, "..", "..", "tables", "main_mcq.tex"))

BENCH_N = 327

# Model routing failures (AIHub gateway unavailable). Report as N/A, not 0%,
# because 0% would misleadingly attribute gateway failures to model capability.
UNAVAILABLE = {
    "gemini-2.5-pro": "AIHub routing returned empty gateway responses "
                      "(code=2000) for all requests since 2026-05-02; "
                      "not attributable to the model.",
}

# 8 modality ablation conditions (see run_eval.py)
MODALITIES = [
    "full",         # T + I + A
    "no_text_d",    # T\d + I + A  (remove text disambiguator)
    "no_image",     # T + A
    "no_audio",     # T + I
    "text_only",    # T
    "image_only",   # I
    "audio_only",   # A
    "none",         # blind (random)
]
MOD_LABEL = {
    "full": "Full",
    "no_text_d": r"$\neg$T$_d$",
    "no_image": r"$\neg$I",
    "no_audio": r"$\neg$A",
    "text_only": "T",
    "image_only": "I",
    "audio_only": "A",
    "none": "None",
}

PROMPTS = ["P_main", "P_alt2"]   # P_open is scored by run_judge.py + compute_oe_accuracy.py


def scan(dir_path):
    """Return {(model, prompt): {modality: correct_count, '_total': total_rows}}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(dir_path, "*.json"))):
        fname = os.path.basename(path)
        if fname.startswith("_") or fname.startswith("smoke"):
            continue
        stem = fname[:-5]
        if "__" not in stem:
            continue
        model, prompt = stem.split("__", 1)
        with open(path) as f:
            data = json.load(f)
        cell = {m: 0 for m in MODALITIES}
        cell["_total"] = len(data)
        for rec in data:
            preds = rec.get("predictions") or {}
            for m in MODALITIES:
                p = preds.get(m)
                if p and p.get("correct") is True:
                    cell[m] += 1
        out[(model, prompt)] = cell
    return out


def valid_cell(cell):
    """True iff this (model,prompt) was actually run at full benchmark scale."""
    return cell and cell.get("_total", 0) == BENCH_N


def should_report(model):
    """False if the model is globally unavailable (gateway side)."""
    return model not in UNAVAILABLE


def fmt_pct(c):
    return f"{100*c/BENCH_N:.1f}"


def print_md(stats):
    # column order
    models = sorted({k[0] for k in stats})
    print("# MCQ accuracy (denominator = 327 per cell)\n")
    # one table per prompt
    for prompt in PROMPTS:
        print(f"## {prompt}\n")
        header = "| Model | " + " | ".join(MOD_LABEL[m] for m in MODALITIES) + " |"
        sep    = "|" + "---|" * (len(MODALITIES) + 1)
        print(header)
        print(sep)
        for model in models:
            cell = stats.get((model, prompt))
            if not should_report(model):
                row = [model] + ["N/A"] * len(MODALITIES)
            elif not valid_cell(cell):
                row = [model] + ["—"] * len(MODALITIES)
            else:
                row = [model] + [fmt_pct(cell[m]) for m in MODALITIES]
            print("| " + " | ".join(row) + " |")
        print()

    # per-model micro-avg over P_main/P_alt2 (only prompts that are valid for that model)
    print("## Per-model micro-avg across P_main / P_alt2\n")
    header = "| Model | " + " | ".join(MOD_LABEL[m] for m in MODALITIES) + " |"
    sep    = "|" + "---|" * (len(MODALITIES) + 1)
    print(header)
    print(sep)
    for model in models:
        if not should_report(model):
            row = [model] + ["N/A"] * len(MODALITIES)
            print("| " + " | ".join(row) + " |")
            continue
        valid_prompts = [p for p in PROMPTS if valid_cell(stats.get((model, p)))]
        if not valid_prompts:
            row = [model] + ["—"] * len(MODALITIES)
            print("| " + " | ".join(row) + " |")
            continue
        denom = BENCH_N * len(valid_prompts)
        row = [model]
        for m in MODALITIES:
            c = sum(stats[(model, p)][m] for p in valid_prompts)
            row.append(f"{100*c/denom:.1f}")
        print("| " + " | ".join(row) + " |")
    print()
    if UNAVAILABLE:
        print("> **N/A** = model/gateway unavailable:")
        for m, reason in UNAVAILABLE.items():
            print(f"> - `{m}`: {reason}")
        print()


def print_skipped(stats):
    print("## Cells skipped (not at 327-row scale)\n")
    for (model, prompt), cell in sorted(stats.items()):
        if not valid_cell(cell):
            print(f"- `{model}` / `{prompt}` : total_rows={cell.get('_total', 0)} (excluded)")
    print()


def write_latex(stats):
    models = sorted({k[0] for k in stats})
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    lines = []
    lines.append(r"% Auto-generated by compute_accuracy.py. Denominator = 327 per cell.")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\caption{MCQ accuracy on Triad (\%). Each cell reports "
                 r"\textit{\# correct} / 327. Columns: Full = T+I+A; "
                 r"$\neg$T$_d$ = text disambiguator removed; $\neg$I / $\neg$A = "
                 r"image / audio removed; T / I / A = single-modality; "
                 r"None = blind (random$\approx$25\%). Best per column \textbf{bold}.}")
    lines.append(r"\label{tab:main_mcq}")
    lines.append(r"\begin{tabular}{ll" + "c" * len(MODALITIES) + r"}")
    lines.append(r"\toprule")
    header = "Model & Prompt & " + " & ".join(MOD_LABEL[m] for m in MODALITIES) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # For bolding: find col-wise max across all printed rows (per-prompt, not the avg block)
    all_rows = []
    for model in models:
        if not should_report(model):
            continue
        for prompt in PROMPTS:
            cell = stats.get((model, prompt))
            if valid_cell(cell):
                all_rows.append((model, prompt, [cell[m] for m in MODALITIES]))
    col_max = [max(r[2][i] for r in all_rows) for i in range(len(MODALITIES))] if all_rows else [0]*len(MODALITIES)

    for model in models:
        if not should_report(model):
            name = model.replace("_", r"\_")
            lines.append(f"{name} & -- & " +
                         " & ".join([r"\multicolumn{1}{c}{N/A}"] * len(MODALITIES)) +
                         r" \\")
            if model != models[-1]:
                lines.append(r"\midrule")
            continue
        model_rows = [(m, p, c) for (m, p, c) in all_rows if m == model]
        if not model_rows:
            continue
        for i, (m, p, counts) in enumerate(model_rows):
            cells = []
            for j, c in enumerate(counts):
                pct = f"{100*c/BENCH_N:.1f}"
                if c == col_max[j]:
                    cells.append(r"\textbf{" + pct + r"}")
                else:
                    cells.append(pct)
            name = model.replace("_", r"\_") if i == 0 else ""
            lines.append(f"{name} & {p.replace('_','')} & " + " & ".join(cells) + r" \\")
        if model != models[-1]:
            lines.append(r"\midrule")

    # Micro-avg block
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{l}{\textit{Per-model micro-avg over P\_main / P\_alt2}} \\")
    lines.append(r"\midrule")
    for model in models:
        if not should_report(model):
            name = model.replace("_", r"\_")
            lines.append(f"{name} & AVG & " +
                         " & ".join([r"\multicolumn{1}{c}{N/A}"] * len(MODALITIES)) +
                         r" \\")
            continue
        valid_prompts = [p for p in PROMPTS if valid_cell(stats.get((model, p)))]
        if not valid_prompts:
            continue
        denom = BENCH_N * len(valid_prompts)
        cells = []
        for m in MODALITIES:
            c = sum(stats[(model, p)][m] for p in valid_prompts)
            cells.append(f"{100*c/denom:.1f}")
        lines.append(f"{model.replace('_',chr(92)+'_')} & AVG & " + " & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(OUT_TEX, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[ok] LaTeX written -> {OUT_TEX}")


if __name__ == "__main__":
    stats = scan(RUNS_DIR)
    if not stats:
        print(f"[warn] no files in {RUNS_DIR}, falling back to {FALLBACK}")
        stats = scan(FALLBACK)
    print_md(stats)
    print_skipped(stats)
    write_latex(stats)
