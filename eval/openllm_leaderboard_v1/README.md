# Open LLM Leaderboard v1 Evaluation

This directory is the strict SimPO Table 9-style downstream path. It uses the archived HuggingFace Open LLM Leaderboard v1 protocol through EleutherAI `lm-evaluation-harness` pinned to:

`b281b0921b636bc36ad05c0b0b0763bd6dd43463`

Do not use current `lm_eval`, OpenCompass, OpenLLM internal GSM8K evaluation, ZeroEval, chat templates, or modified answer extraction for these numbers.

## Setup

```bash
bash eval/openllm_leaderboard_v1/setup_old_lm_eval.sh
```

The setup script uses `uv` to create a local virtual environment at `eval/openllm_leaderboard_v1/.venv`, clones the old harness, checks out the exact commit, installs it editable with `uv pip install -e`, applies `constraints-old-harness.txt` to avoid incompatible modern HuggingFace packages, verifies the commit, and writes environment information under `eval/openllm_leaderboard_v1/env_info/`.

Optional setup knobs:

```bash
UV_PYTHON=3.10 \
UV_TORCH_BACKEND=auto \
UV_EXTRA_PACKAGES="sentencepiece protobuf" \
bash eval/openllm_leaderboard_v1/setup_old_lm_eval.sh
```

The runners automatically use `eval/openllm_leaderboard_v1/.venv/bin/python` when it exists. Override with `PYTHON=/path/to/python` only if you intentionally want a different environment.

## GSM8K For One Model

```bash
MODEL_PATH=/path/to/model-or-hf-id \
MODEL_NAME=my_model \
OUTPUT_DIR=eval/openllm_leaderboard_v1/outputs/my_model_gsm8k \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_gsm8k.sh
```

With a HuggingFace revision:

```bash
MODEL_PATH=org/model \
REVISION=main \
OUTPUT_DIR=eval/openllm_leaderboard_v1/outputs/org_model_gsm8k \
bash eval/openllm_leaderboard_v1/run_gsm8k.sh
```

This runs:

```bash
python main.py \
  --model=hf-causal-experimental \
  --model_args="pretrained=${MODEL_PATH},use_accelerate=True" \
  --tasks=gsm8k \
  --num_fewshot=5 \
  --batch_size=${BATCH_SIZE:-1} \
  --output_path=${OUTPUT_DIR}/gsm8k.json
```

The script appends `revision=${REVISION}` to `--model_args` only when `REVISION` is set.

Optional 50-example raw generation pass:

```bash
WRITE_OUT=1 SAMPLE_LIMIT=50 MODEL_PATH=/path/to/model OUTPUT_DIR=eval/openllm_leaderboard_v1/outputs/my_model_gsm8k \
  bash eval/openllm_leaderboard_v1/run_gsm8k.sh
```

The full `gsm8k.json` remains the reportable result. The limited write-out pass is saved under `raw_samples_50/` and its metric file is named `gsm8k_50sample_metric_do_not_report.json`.

## All Leaderboard v1 Tasks

```bash
MODEL_PATH=/path/to/model-or-hf-id \
MODEL_NAME=my_model \
OUTPUT_DIR=eval/openllm_leaderboard_v1/outputs/my_model_all \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_all_tasks.sh
```

The script verifies task names from the pinned harness before running:

| task | old harness task name | few-shot |
|---|---:|---:|
| ARC-Challenge | `arc_challenge` | 25 |
| HellaSwag | `hellaswag` | 10 |
| MMLU | `hendrycksTest-*` | 5 |
| TruthfulQA | `truthfulqa_mc` | 0 |
| Winogrande | `winogrande` | 5 |
| GSM8K | `gsm8k` | 5 |

## Compare SFT, DPO, SimPO, And Our Method

```bash
SFT=/path/to/sft \
DPO=/path/to/dpo \
SIMPO=/path/to/simpo \
OUR=/path/to/our_method \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/table9_compare \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/compare_gsm8k_models.sh
```

Outputs per model:

- `RUN_ROOT/<label>/gsm8k.json`
- `RUN_ROOT/<label>/normalized_results.csv`
- `RUN_ROOT/<label>/summary.md`

Combined outputs:

- `RUN_ROOT/gsm8k_comparison_normalized.csv`
- `RUN_ROOT/gsm8k_comparison_summary.md`

## Evaluate The Three Requested Families

The requested model repo IDs are stored in TSV manifests:

- `model_manifests/princeton_llama3_base.tsv`
- `model_manifests/llama3_base_ultrafeedback.tsv`
- `model_manifests/qwen3_base_ultrafeedback.tsv`
- `model_manifests/all_gsm8k.tsv`

Run one family:

```bash
MANIFEST=eval/openllm_leaderboard_v1/model_manifests/llama3_base_ultrafeedback.tsv \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/llama3_base_ultrafeedback_gsm8k \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_gsm8k_manifest.sh
```

Run all three families:

```bash
MANIFEST=eval/openllm_leaderboard_v1/model_manifests/all_gsm8k.tsv \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/all_three_families_gsm8k \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_gsm8k_manifest.sh
```

The batch runner writes per-model outputs under:

```text
RUN_ROOT/<family>/<method>/gsm8k.json
RUN_ROOT/<family>/<method>/normalized_results.csv
RUN_ROOT/<family>/<method>/summary.md
```

Combined outputs:

```text
RUN_ROOT/gsm8k_manifest_normalized.csv
RUN_ROOT/gsm8k_manifest_summary.md
```

Set `SKIP_EXISTING=0` to force re-running a model even if `gsm8k.json` already exists.

Parallel 4-GPU run for 8B checkpoints:

```bash
MANIFEST=eval/openllm_leaderboard_v1/model_manifests/llama3_base_ultrafeedback.tsv \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/llama3_base_ultrafeedback_gsm8k \
GPUS=0,1,2,3 \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_gsm8k_manifest_parallel.sh
```

This splits the manifest across GPUs and runs one model per GPU worker, preserving the same old harness command for each model. Logs are written to `RUN_ROOT/parallel_logs/`.

If a model repo lacks tokenizer files, pass a compatible shared tokenizer repo:

```bash
MANIFEST=eval/openllm_leaderboard_v1/model_manifests/princeton_llama3_base.tsv \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/princeton_llama3_base_gsm8k \
GPUS=0,1,2,3 \
BATCH_SIZE=1 \
TOKENIZER_PATH=princeton-nlp/Llama-3-Base-8B-SFT \
bash eval/openllm_leaderboard_v1/run_gsm8k_manifest_parallel.sh
```

Run a full manifest as a separately labeled chat-template ablation:

```bash
MANIFEST=eval/openllm_leaderboard_v1/model_manifests/llama3_base_ultrafeedback.tsv \
RUN_ROOT=eval/openllm_leaderboard_v1/outputs/llama3_base_ultrafeedback_gsm8k_chat_template \
TOKENIZER_PATH=W-61/llama-3-8b-base-sft-ultrachat-8xh200 \
GPUS=0,1,2,3 \
BATCH_SIZE=1 \
bash eval/openllm_leaderboard_v1/run_gsm8k_chat_template_manifest_parallel.sh
```

## Parsing Existing Results

```bash
eval/openllm_leaderboard_v1/.venv/bin/python eval/openllm_leaderboard_v1/parse_results.py \
  --input eval/openllm_leaderboard_v1/outputs/table9_compare/*/gsm8k.json \
  --output-csv eval/openllm_leaderboard_v1/outputs/table9_compare/gsm8k_comparison_normalized.csv \
  --summary-md eval/openllm_leaderboard_v1/outputs/table9_compare/gsm8k_comparison_summary.md
```

Normalized CSV columns:

`model_name, model_path, evaluator, evaluator_commit, task, num_fewshot, metric, value, output_json, timestamp`

For GSM8K, old harness `acc` is emitted as `exact_match` and converted to a percentage.

## Safety Checks

The scripts fail if:

- the harness checkout is missing or not exactly `b281b0921b636bc36ad05c0b0b0763bd6dd43463`;
- the pinned harness does not expose the expected old task names;
- GSM8K is requested with anything other than 5-shot in this Open LLM Leaderboard v1 path.

These scripts intentionally do not pass `--apply_chat_template`, do not call the modern `lm_eval` CLI, and do not patch GSM8K extraction or post-processing.

## Common Reproduction Failures

- Wrong evaluator version: current `lm_eval` task code and CLI are not the archived leaderboard v1 protocol.
- Wrong task variant: use old `gsm8k`, `truthfulqa_mc`, and `hendrycksTest-*`; do not substitute OpenCompass/OpenLLM/ZeroEval variants.
- Chat template mismatch: Table 9-style runs are completion-style old harness runs, not chat-template runs.
- Stop-token mismatch: old GSM8K uses `greedy_until` with stops `:`, `Question:`, and `Question`; changing stops changes extraction behavior.
- Answer extraction mismatch: old GSM8K expects `#### <number>` in the generated completion and strips commas. Do not replace it with a modern numeric parser.
- Exact-match formatting artifacts: whitespace, commas, missing `####`, decimals, and early stopping can change exact match even when the reasoning looks correct.
