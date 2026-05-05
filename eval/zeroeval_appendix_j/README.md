# ZeroEval Appendix J Evaluation

This directory is only for SimPO Appendix J-style ZeroEval zero-shot GSM/MMLU reporting. Do not mix these outputs with Table 9 Open LLM Leaderboard v1 GSM8K 5-shot outputs.

ZeroEval uses zero-shot prompts and JSON-formatted answer output. In the current WildEval/ZeroEval repository, the relevant task IDs are:

- `gsm`
- `mmlu-redux`

If a paper reproduction requires a specific historical ZeroEval commit, set `ZEROEVAL_COMMIT` before setup.

## Setup

```bash
ZEROEVAL_COMMIT=<optional-commit> \
bash eval/zeroeval_appendix_j/setup_zeroeval.sh
```

The script uses `uv` to create a local virtual environment at `eval/zeroeval_appendix_j/.venv`, clones `https://github.com/WildEval/ZeroEval.git`, optionally checks out `ZEROEVAL_COMMIT`, installs requirements with `uv pip`, prints the ZeroEval commit, and writes environment information under `eval/zeroeval_appendix_j/env_info/`.

Optional setup knobs:

```bash
UV_PYTHON=3.10 \
UV_EXTRA_PACKAGES="vllm" \
ZEROEVAL_COMMIT=<optional-commit> \
bash eval/zeroeval_appendix_j/setup_zeroeval.sh
```

The runner automatically uses `eval/zeroeval_appendix_j/.venv/bin/python` when it exists.

## Run GSM And MMLU

```bash
MODEL_PATH=/path/to/model-or-hf-id \
MODEL_NAME=my_model \
OUTPUT_DIR=eval/zeroeval_appendix_j/outputs/my_model \
SHARDS=1 \
ENGINE=vllm \
BATCH_SIZE=4 \
bash eval/zeroeval_appendix_j/run_zeroeval_gsm_mmlu.sh
```

To run only GSM:

```bash
TASKS=gsm MODEL_PATH=/path/to/model MODEL_NAME=my_model \
  bash eval/zeroeval_appendix_j/run_zeroeval_gsm_mmlu.sh
```

To run only MMLU-Redux:

```bash
TASKS=mmlu-redux MODEL_PATH=/path/to/model MODEL_NAME=my_model \
  bash eval/zeroeval_appendix_j/run_zeroeval_gsm_mmlu.sh
```

Outputs are copied to `OUTPUT_DIR`, including raw ZeroEval JSON, available summary files, and `zeroeval_commit.txt`.

## Separation Rule

Use this directory for Appendix J-style ZeroEval only. Use `eval/openllm_leaderboard_v1/` for Table 9-style GSM8K 5-shot. The numbers answer different protocol questions because they differ in evaluator, prompt format, few-shot count, chat/instruction handling, stop behavior, and answer parsing.
