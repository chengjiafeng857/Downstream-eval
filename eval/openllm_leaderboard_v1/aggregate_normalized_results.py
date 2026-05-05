#!/usr/bin/env python3
"""Aggregate per-model normalized CSVs into one comparison table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


FIELDS = [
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
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-md", required=True)
    return parser.parse_args()


def split_model_name(model_name: str) -> tuple[str, str]:
    if "__" in model_name:
        family, method = model_name.split("__", 1)
        return family, method
    return "", model_name


def load_rows(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob("*/*/normalized_results.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, str]], path: Path) -> None:
    gsm_rows = [
        row
        for row in rows
        if row.get("task") == "gsm8k" and row.get("metric") == "exact_match"
    ]
    gsm_rows.sort(key=lambda row: split_model_name(row.get("model_name", "")))

    lines = [
        "# GSM8K Manifest Summary",
        "",
        "| family | method | GSM8K exact match (%) | model path | source |",
        "|---|---|---:|---|---|",
    ]
    for row in gsm_rows:
        family, method = split_model_name(row["model_name"])
        lines.append(
            f"| {family} | {method} | {float(row['value']):.3f} | "
            f"`{row['model_path']}` | `{row['output_json']}` |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input_root))
    write_csv(rows, Path(args.output_csv))
    write_summary(rows, Path(args.summary_md))
    print(f"Wrote {len(rows)} rows to {args.output_csv}")
    print(f"Wrote summary to {args.summary_md}")


if __name__ == "__main__":
    main()
