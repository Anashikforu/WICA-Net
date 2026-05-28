#!/usr/bin/env python3
"""Audit exact and near-duplicate image overlap between public MRI datasets.

Run this before claiming a public benchmark is independent.

Example:
  python experiments/audit_public_overlap.py \
    --source /kaggle/input/brain-tumor-mri-dataset/Training \
    --target /kaggle/input/datasets/briscdataset/brisc2025/brisc2025/classification_task/test \
    --out /kaggle/working/brisc_overlap_audit.csv \
    --threshold 6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    sha256: str
    phash: int


def iter_images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def average_hash(path: Path, size: int = 16) -> int:
    """Small dependency-free perceptual hash.

    This is less robust than pHash/DCT, but good enough to flag suspicious
    public-dataset overlap for manual review.
    """
    with Image.open(path) as img:
        img = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
        pixels = list(img.getdata())
    mean = sum(pixels) / len(pixels)
    bits = 0
    for pix in pixels:
        bits = (bits << 1) | int(pix >= mean)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def build_records(root: Path) -> list[ImageRecord]:
    records = []
    for path in iter_images(root):
        try:
            records.append(ImageRecord(path, file_sha256(path), average_hash(path)))
        except Exception as exc:
            print(f"skip {path}: {exc}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--threshold",
        type=int,
        default=6,
        help="Average-hash Hamming distance threshold for near-duplicates.",
    )
    args = parser.parse_args()

    source = build_records(args.source)
    target = build_records(args.target)

    sha_to_sources: dict[str, list[ImageRecord]] = {}
    for rec in source:
        sha_to_sources.setdefault(rec.sha256, []).append(rec)

    rows = []
    for t in target:
        exact = sha_to_sources.get(t.sha256, [])
        for s in exact:
            rows.append({
                "match_type": "exact_sha256",
                "distance": 0,
                "source_path": str(s.path),
                "target_path": str(t.path),
            })

        # Brute force is fine for Nickparvar/BRISC scale. For larger datasets,
        # bucket hashes or use an ANN index.
        for s in source:
            d = hamming(s.phash, t.phash)
            if d <= args.threshold and s.sha256 != t.sha256:
                rows.append({
                    "match_type": "near_ahash",
                    "distance": d,
                    "source_path": str(s.path),
                    "target_path": str(t.path),
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["match_type", "distance", "source_path", "target_path"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"source_images={len(source)}")
    print(f"target_images={len(target)}")
    print(f"matches={len(rows)}")
    print(f"out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
