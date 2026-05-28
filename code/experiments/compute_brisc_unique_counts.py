#!/usr/bin/env python3
"""Summarize unique BRISC overlap counts from Kaggle audit CSVs.

Usage:
    python experiments/compute_brisc_unique_counts.py \
        --train-csv brisc_train_overlap_audit.csv \
        --test-csv brisc_test_overlap_audit.csv \
        --out brisc_overlap_unique_summary.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def summarize(path: Path) -> dict[str, int | str]:
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    source_paths = {r["source_path"] for r in rows if r.get("source_path")}
    target_paths = {r["target_path"] for r in rows if r.get("target_path")}
    exact_targets = {
        r["target_path"]
        for r in rows
        if r.get("target_path") and r.get("match_type") == "exact_sha256"
    }
    near_targets = {
        r["target_path"]
        for r in rows
        if r.get("target_path") and r.get("match_type") == "near_ahash"
    }

    return {
        "csv": str(path),
        "candidate_rows": len(rows),
        "unique_source_images": len(source_paths),
        "unique_brisc_images": len(target_paths),
        "unique_brisc_exact_sha256": len(exact_targets),
        "unique_brisc_near_ahash": len(near_targets),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    summaries = [
        {"audit_pair": "Nickparvar Training vs BRISC test", **summarize(args.train_csv)},
        {"audit_pair": "Nickparvar Testing vs BRISC test", **summarize(args.test_csv)},
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
