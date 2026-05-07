#!/usr/bin/env python3
"""
GROUP-level MCQ accuracy.

A `group` corresponds to items whose id starts with `group_<G>_<k>`.
A group is counted CORRECT under modality m iff EVERY item in the group
has predictions[m].correct == True. Missing / failed / wrong -> group fails.

Why group-level?
    Random 4-way MCQ guessing passes an item with p=0.25, but passes a
    k-item group only with p=0.25^k (k>=2). So group-level accuracy
    essentially removes the "lucky guess" contribution.

Denominator = 86 groups (fixed), NOT recomputed per-model.
This matches the item-level table where denominator is fixed to 327.
"""
import json, os, glob, re, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs", "_salvaged")
FALLBACK = os.path.join(HERE, "runs")
OUT_TEX  = os.path.abspath(os.path.join(HERE, "..", "..", "tables", "main_mcq_group.tex"))

BENCH_GROUPS = 86

UNAVAILABLE = {
    "gemini-2.5-pro": "AIHub routing returned empty gateway responses "
                      "(code=2000) for all requests since 2026-05-02; "
                      "not attributable to the model.",
}

MODALITIES = [
    "full", "no_text_d", "no_image", "no_audio",
    "text_only", "image_only", "audio_only", "none",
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

PROMPTS = ["P_main", "P_alt2"]

GROUP_RE = re.compile(r"^group_(\d+)_\d+")


def scan(dir_path):
    """Return {(model, prompt): {'_total_groups': N, <mod>: correct_groups}}."""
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

        # group id -> list of (correct_per_modality dict)
        groups = collections.defaultdict(list)
        for rec in data:
            g = GROUP_RE.match(rec.get("id", ""))
            if not g:
                continue
            gid = g.group(1)
            preds = rec.get("predictions") or {}
            per_mod = {m: (preds.get(m) or {}).get("correct") is True for m in MODALITIES}
            groups[gid].append(per_mod)

        cell = {m: 0 for m in MODALITIES}
        cell["_total_items"] = len(data)
        cell["_total_groups"] = len(groups)
        for gid, items in groups.items():
            for m in MODALITIES:
                if all(it[m] for it in items):   # every item in the group correct
                    cell[m] += 1
        out[(model, prompt)] = cell
    return out


def valid_cell(cell):
    """Ran at full scale: 86 groups (== 327 items)."""
    return cell and cell.get("_total_groups", 0) == BENCH_GROUPS


def should_report(model):
    return model not in UNAVAILABLE


def fmt(c):
    return f"{100*c/BENCH_GROUPS:.1f}"


def print_md(stats):
    models = sorted({k[0] for k in stats})
    print(f"# MCQ GROUP-level accuracy (denominator = {BENCH_GROUPS} groups per cell)")
    print()
    print(f"A group is counted correct iff **all items** in the group are answered correctly.")
    print(f"Group-size distribution in benchmark: 2/3/4/8 items (avg 3.8); "
          f"random 4-MCQ guess passes a size-k group with prob $0.25^k$.")
    print()

    for prompt in PROMPTS:
        print(f"## {prompt}")
        print()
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
                row = [model] + [fmt(cell[m]) for m in MODALITIES]
            print("| " + " | ".join(row) + " |")
        print()

    # micro-avg across prompts
    print(f"## Per-model micro-avg across P_main / P_alt2")
    print()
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
        denom = BENCH_GROUPS * len(valid_prompts)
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


def write_latex(stats):
    models = sorted({k[0] for k in stats})
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    lines = []
    lines.append(r"% Auto-generated by compute_group_accuracy.py. Denominator = 86 groups per cell.")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\caption{MCQ \textbf{group-level} accuracy on Triad (\%). "
                 r"A group is correct iff every item in the group is correct. "
                 r"Denominator = 86 groups. This strict metric removes "
                 r"lucky-guess contributions: random 4-way MCQ passes a size-$k$ "
                 r"group with probability $0.25^k$ (group sizes: 2/3/4/8). "
                 r"Columns: Full = T+I+A; $\neg$T$_d$ = text disambiguator "
                 r"removed; $\neg$I / $\neg$A = image / audio removed; "
                 r"T / I / A = single-modality; None = blind. Best per column "
                 r"\textbf{bold}.}")
    lines.append(r"\label{tab:main_mcq_group}")
    lines.append(r"\begin{tabular}{ll" + "c" * len(MODALITIES) + r"}")
    lines.append(r"\toprule")
    header = "Model & Prompt & " + " & ".join(MOD_LABEL[m] for m in MODALITIES) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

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
                pct = f"{100*c/BENCH_GROUPS:.1f}"
                if c == col_max[j]:
                    cells.append(r"\textbf{" + pct + r"}")
                else:
                    cells.append(pct)
            name = model.replace("_", r"\_") if i == 0 else ""
            lines.append(f"{name} & {p.replace('_','')} & " + " & ".join(cells) + r" \\")
        if model != models[-1]:
            lines.append(r"\midrule")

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
        denom = BENCH_GROUPS * len(valid_prompts)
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
    write_latex(stats)
