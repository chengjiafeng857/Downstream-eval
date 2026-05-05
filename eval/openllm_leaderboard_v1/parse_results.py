#!/usr/bin/env python3
"""Normalize archived lm-evaluation-harness JSON outputs."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable


EVALUATOR = "openllm_leaderboard_v1_lm_eval_harness"
EVALUATOR_COMMIT = "b281b0921b636bc36ad05c0b0b0763bd6dd43463"
CSV_FIELDS = [
    "model_name",
    "model_path",
    "evaluator",
    "evaluator_commit",
    "task",
    "num_fewshot",
    "metric",
    "value",
    "output_json",
    "timestamp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, help="Old harness JSON result file(s).")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--evaluator", default=EVALUATOR)
    parser.add_argument("--evaluator-commit", default=EVALUATOR_COMMIT)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-md", required=True)
    return parser.parse_args()


def extract_model_path(model_args: str | None) -> str:
    if not model_args:
        return ""
    match = re.search(r"(?:^|,)pretrained=([^,]+)", model_args)
    return match.group(1) if match else ""


def expand_inputs(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            out.extend(sorted(path.glob("*.json")))
        else:
            out.append(path)
    return out


def metric_name(task: str, metric: str) -> str:
    if task == "gsm8k" and metric == "acc":
        return "exact_match"
    return metric


def metric_value(task: str, metric: str, value: Any) -> float:
    numeric = float(value)
    if task == "gsm8k" and metric == "acc":
        return numeric * 100.0
    if metric in {"acc", "acc_norm", "mc1", "mc2"}:
        return numeric * 100.0
    return numeric


def infer_model_name(path: Path, model_path: str) -> str:
    if path.parent.name:
        return path.parent.name
    if model_path:
        return Path(model_path).name
    return "unknown_model"


def rows_for_file(
    path: Path,
    override_name: str | None,
    override_path: str | None,
    evaluator: str,
    evaluator_commit: str,
    timestamp: str,
) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    config = payload.get("config", {})
    model_path = override_path or extract_model_path(config.get("model_args")) or ""
    model_name = override_name or infer_model_name(path, model_path)
    num_fewshot = config.get("num_fewshot", "")

    rows: list[dict[str, Any]] = []
    for task, metrics in sorted(payload.get("results", {}).items()):
        if task == "gsm8k" and str(num_fewshot) != "5":
            raise SystemExit(
                f"ERROR: {path} contains GSM8K with num_fewshot={num_fewshot}; "
                "Open LLM Leaderboard v1 SimPO Table 9-style GSM8K must be 5-shot."
            )
        for metric, value in sorted(metrics.items()):
            if metric.endswith("_stderr"):
                continue
            if not isinstance(value, (int, float)):
                continue
            rows.append(
                {
                    "model_name": model_name,
                    "model_path": model_path,
                    "evaluator": evaluator,
                    "evaluator_commit": evaluator_commit,
                    "task": task,
                    "num_fewshot": num_fewshot,
                    "metric": metric_name(task, metric),
                    "value": f"{metric_value(task, metric, value):.6f}",
                    "output_json": str(path),
                    "timestamp": timestamp,
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, Any]], path: Path, evaluator: str, evaluator_commit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Open LLM Leaderboard v1 Summary",
        "",
        f"Evaluator: `{evaluator}`",
        f"Commit: `{evaluator_commit}`",
        "",
        "| model | task | few-shot | metric | value (%) | source |",
        "|---|---:|---:|---|---:|---|",
    ]
    for row in rows:
        source = os.path.basename(row["output_json"])
        lines.append(
            f"| {row['model_name']} | {row['task']} | {row['num_fewshot']} | "
            f"{row['metric']} | {float(row['value']):.3f} | `{source}` |"
        )

    mmlu_rows = [
        row
        for row in rows
        if row["task"].startswith("hendrycksTest-") and row["metric"] == "acc"
    ]
    if mmlu_rows:
        by_model: dict[str, list[float]] = {}
        for row in mmlu_rows:
            by_model.setdefault(row["model_name"], []).append(float(row["value"]))
        lines.extend(["", "## MMLU Average", "", "| model | subjects | acc (%) |", "|---|---:|---:|"])
        for model, values in sorted(by_model.items()):
            lines.append(f"| {model} | {len(values)} | {sum(values) / len(values):.3f} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = expand_inputs(args.input)
    rows: list[dict[str, Any]] = []
    for path in inputs:
        rows.extend(
            rows_for_file(
                path,
                args.model_name,
                args.model_path,
                args.evaluator,
                args.evaluator_commit,
                timestamp,
            )
        )
    write_csv(rows, Path(args.output_csv))
    write_markdown(rows, Path(args.summary_md), args.evaluator, args.evaluator_commit)
    print(f"Wrote {len(rows)} normalized rows to {args.output_csv}")
    print(f"Wrote markdown summary to {args.summary_md}")


if __name__ == "__main__":
    main()
