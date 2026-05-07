# TRIAD Evaluation Scripts

This directory contains the core evaluation code used for TRIAD-style multimodal QA experiments. It supports three evaluation settings:

- `P_main`: standard multiple-choice question answering.
- `P_alt2`: chain-of-thought multiple-choice question answering.
- `P_open`: open-ended answering, followed by AI-as-judge evaluation.

## Core Files

- `prompts.py`: prompt templates and multimodal ablation prompt construction.
- `run_eval.py`: inference entry point for one model and one prompt.
- `run_batch_parallel.sh`: batch launcher for MCQ, CoT MCQ, optional open-ended runs, and optional AI judging.
- `run_judge.py`: AI-as-judge evaluation for `P_open` outputs.
- `compute_oe_accuracy.py`: summarizes open-ended judge scores.
- `compute_accuracy.py`: summarizes MCQ item-level accuracy.
- `compute_group_accuracy.py`: summarizes MCQ group-level accuracy.
- `api_eval.py`: AIHub authentication and request helper.

## Requirements

Use Python 3.10 or newer if possible. Install the runtime dependency:

```bash
pip install requests
```

`run_batch_parallel.sh` requires a Bash-compatible shell, such as Linux, macOS, WSL, or Git Bash on Windows.

## AIHub Configuration

AIHub settings are read from environment variables. Do not hard-code real account names, hosts, tokens, or secrets in the repository.

Required variables:

| Variable | Description |
|---|---|
| `AIHUB_HOST` | AIHub gateway host. |
| `AIHUB_USER` | AIHub user name or access id. |
| `AIHUB_TOKEN` | AIHub token or secret key. |
| `AIHUB_PORT` | Gateway port. Optional; defaults to `8080`. |

PowerShell example:

```powershell
$env:AIHUB_HOST="your-aihub-host"
$env:AIHUB_USER="your-user"
$env:AIHUB_TOKEN="your-token"
$env:AIHUB_PORT="8080"
```

Bash example:

```bash
export AIHUB_HOST="your-aihub-host"
export AIHUB_USER="your-user"
export AIHUB_TOKEN="your-token"
export AIHUB_PORT="8080"
```

## Running Evaluations

Run the default MCQ and CoT MCQ batch:

```bash
bash run_batch_parallel.sh
```

Run open-ended answering and AI judging as well:

```bash
RUN_OPEN=1 RUN_JUDGE=1 bash run_batch_parallel.sh
```

Run a quick small-sample test:

```bash
RUN_OPEN=1 RUN_JUDGE=1 bash run_batch_parallel.sh --limit 10
```

Run a single model and prompt:

```bash
python run_eval.py \
  --client aihub \
  --model gemini-2.5-flash \
  --prompt P_main \
  --mode mcq \
  --concurrency 4
```

Run open-ended inference for one model:

```bash
python run_eval.py \
  --client aihub \
  --model gemini-2.5-flash \
  --prompt P_open \
  --mode open \
  --concurrency 4
```

## Open-Ended Judging

During `P_open` inference, the reference answer is not shown to the evaluated model. The model only receives the question and multimodal context, then generates a natural-language answer.

The judging step reads `runs/{model}__P_open.json` and builds one judge request per sample with:

- `Question`: the original question.
- `Reference answer`: the gold answer text derived from `options[answer]`.
- `Candidate answer`: the model answer from `predictions.full.answer`.

Run judging manually:

```bash
python run_judge.py --models gemini-2.5-flash --workers 4
```

The judge labels each candidate as `correct`, `partial`, or `wrong`, mapped to scores `1.0`, `0.5`, and `0.0`.

## Accuracy Summaries

MCQ item-level accuracy:

```bash
python compute_accuracy.py
```

MCQ group-level accuracy:

```bash
python compute_group_accuracy.py
```

Open-ended judge accuracy:

```bash
python compute_oe_accuracy.py --csv runs/_judge/oe_accuracy.csv
```

## Output Layout

Generated outputs are written under `runs/`:

```text
runs/
  {model}__P_main.json
  {model}__P_alt2.json
  {model}__P_open.json
  _shadow/
  _logs/
  _judge/
```

- `runs/_shadow/`: resumable per-cell JSONL checkpoints.
- `runs/_logs/`: batch logs.
- `runs/_judge/`: AI judge outputs and open-ended score summaries.

## Security Notes

- Never commit real AIHub credentials.
- Rotate any token that was previously committed, shared, or stored in plain text.
- Prefer environment variables, CI secrets, or a local secret manager for credentials.
