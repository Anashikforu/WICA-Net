"""
Nickparvar V2 Training/ internal near-duplicate audit.

Question: does the same-protocol fit/val split (StratifiedShuffleSplit,
VAL_FRAC=0.15, SPLIT_SEED=42, used by wica-net-m-hp-tuning-honest.ipynb and
wica-net-m-v3-clean-val.ipynb) put near-duplicate images on both sides?

If yes, that explains val accuracy (98-99%) running 3-5pp above every test
number this project has ever produced for this architecture (ceiling 96.25%,
and that required test-set cherry-picking). Same audit method as the
Nickparvar-vs-BRISC cross-dataset check (SHA-256 exact + aHash near-duplicate,
Hamming <= 6) -- just pointed at Training/ against itself instead of against
BRISC.

Run this on Kaggle (needs the Nickparvar V2 dataset attached), or anywhere
the dataset is available locally.
"""

import hashlib
import itertools
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets

# ── Config -- must match the training notebooks exactly ────────────────────
VAL_FRAC = 0.15
SPLIT_SEED = 42
HAMMING_THRESHOLD = 6  # same threshold as the BRISC audit
AHASH_SIZE = 16  # 16x16 average hash, same as the BRISC audit


def find_root():
    candidates = [
        Path('/kaggle/input/datasets/masoudnickparvar/brain-tumor-mri-dataset'),
        Path('/kaggle/input/brain-tumor-mri-dataset'),
        Path('./data/nickparvar-v2'),
    ]
    for r in candidates:
        if (r / 'Training').exists():
            return r
    for t in Path('/kaggle/input').rglob('Training'):
        if (t.parent / 'Testing').exists():
            return t.parent
    raise FileNotFoundError('Nickparvar dataset not found')


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def ahash(path, size=AHASH_SIZE):
    img = Image.open(path).convert('L').resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float64)
    avg = arr.mean()
    bits = (arr > avg).flatten()
    return np.packbits(bits)


def hamming(a, b):
    return int(np.unpackbits(a ^ b).sum())


def main():
    root = find_root()
    print(f'Dataset root: {root}')

    full_tr = datasets.ImageFolder(root / 'Training')
    print(f'Training: {len(full_tr)} images (expect 5600 for V2)')

    labels = full_tr.targets
    sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SPLIT_SEED)
    fit_idx, val_idx = next(sss.split(range(len(labels)), labels))
    print(f'Fit: {len(fit_idx)}  Val: {len(val_idx)}  (same split as the training notebooks)')

    fit_paths = [full_tr.samples[i][0] for i in fit_idx]
    val_paths = [full_tr.samples[i][0] for i in val_idx]
    fit_labels = {p: full_tr.samples[i][1] for i, p in zip(fit_idx, fit_paths)}
    val_labels = {p: full_tr.samples[i][1] for i, p in zip(val_idx, val_paths)}

    # ── Stage 1: exact duplicates (SHA-256) ────────────────────────────────
    print('\n[1/2] Exact duplicate check (SHA-256) between fit and val...')
    fit_hashes = {}
    for p in fit_paths:
        fit_hashes.setdefault(sha256_of(p), []).append(p)

    exact_pairs = []
    for p in val_paths:
        h = sha256_of(p)
        if h in fit_hashes:
            for fit_p in fit_hashes[h]:
                exact_pairs.append((fit_p, p))

    print(f'  Exact SHA-256 duplicates fit<->val: {len(exact_pairs)} pairs')

    # ── Stage 2: near-duplicates (aHash, Hamming <= threshold) ─────────────
    print(f'\n[2/2] Near-duplicate check (aHash, Hamming<={HAMMING_THRESHOLD}) between fit and val...')
    print('  (this is the slow O(n*m) step -- grab coffee)')

    fit_ahashes = [(p, ahash(p)) for p in fit_paths]
    val_ahashes = [(p, ahash(p)) for p in val_paths]

    near_pairs = []
    mismatched_label_near_pairs = []
    for val_p, val_h in val_ahashes:
        for fit_p, fit_h in fit_ahashes:
            d = hamming(val_h, fit_h)
            if d <= HAMMING_THRESHOLD:
                near_pairs.append((fit_p, val_p, d))
                if fit_labels[fit_p] != val_labels[val_p]:
                    mismatched_label_near_pairs.append((fit_p, val_p, d))

    print(f'  Near-duplicate (aHash) fit<->val pairs: {len(near_pairs)}')
    print(f'  Of those, label-mismatched (likely hash false positives): {len(mismatched_label_near_pairs)}')

    unique_val_flagged = len({p for _, p, _ in near_pairs} | {p for _, p in exact_pairs})
    print(f'\n  Unique val images with a fit-side match (exact or near): {unique_val_flagged} / {len(val_paths)} '
          f'({100 * unique_val_flagged / len(val_paths):.1f}%)')

    print('\n--- Verdict ---')
    if unique_val_flagged / len(val_paths) > 0.02:
        print(f'  {100 * unique_val_flagged / len(val_paths):.1f}% of val images have a near/exact match in '
              'fit. This is a plausible explanation for the 98-99% val scores in the HP search -- '
              'those images are not truly held out.')
    else:
        print('  Low overlap. Val leakage from internal near-duplicates is NOT the likely explanation for '
              'the 98-99% val scores -- look elsewhere (e.g. genuine sampling variance on 840 images, or '
              're-check the split/remap code for a bug).')

    out_dir = Path('./nickparvar_v2_internal_dup_audit')
    out_dir.mkdir(exist_ok=True)
    import csv
    with open(out_dir / 'exact_pairs.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['fit_path', 'val_path']); w.writerows(exact_pairs)
    with open(out_dir / 'near_pairs.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['fit_path', 'val_path', 'hamming_distance']); w.writerows(near_pairs)
    print(f'\nSaved: {out_dir}/exact_pairs.csv, {out_dir}/near_pairs.csv')


if __name__ == '__main__':
    main()
