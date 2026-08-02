"""
Nickparvar V2 Training/ internal near-duplicate audit -- v2, tightened.

v1 of this script (still in git history) used the BRISC audit's Hamming<=6 +
label-match filter as the cluster-merge criterion. Manual review of the
resulting "matched" pairs showed that's wrong here: label-matching is a weak
false-positive filter *within* one dataset/class (only 4 possible labels,
and same-class MRIs share a lot of coarse structure regardless of whether
they're duplicates), unlike the *cross*-dataset BRISC case where label
agreement across two independent sources is genuinely informative. The
smoking gun: Hamming<=6 + label-filter produced a 409-image "cluster" --
implausible as a single patient's duplicate slices, and manual inspection of
sampled "matched" pairs showed clearly different scans (different skull
shape, different lesion position) that just happen to look similar at 16x16
resolution.

Fix: report cluster-size distribution at EVERY threshold from 0 upward (not
just 4/6/8/10), using pure Hamming distance as the merge criterion -- no
label filter. Pick CLUSTER_THRESHOLD by looking for where the distribution
stops looking sane (mostly singletons/small groups, no mega-clusters) rather
than reusing BRISC's threshold blindly. Re-pull the review sample at
whatever CLUSTER_THRESHOLD ends up being, to visually confirm before trusting
clusters.csv as ground truth.

Outputs (in ./nickparvar_v2_internal_dup_audit/):
  1. threshold_sensitivity.csv   -- exact/near/mismatch%% at every threshold
  2. cluster_distribution.csv    -- cluster-size histogram at every threshold
                                     (the evidence for picking CLUSTER_THRESHOLD)
  3. exact_pairs.csv / near_pairs.csv (at CLUSTER_THRESHOLD)
  4. clusters.csv                -- image -> cluster_id at CLUSTER_THRESHOLD
                                     (the annotation artifact)
  5. review_sample/               -- contact sheets at CLUSTER_THRESHOLD
  6. summary.json
"""

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets

# ── Config ───────────────────────────────────────────────────────────────
AHASH_SIZE = 16
SENSITIVITY_THRESHOLDS = [0, 1, 2, 3, 4, 6, 8, 10]
CLUSTER_THRESHOLD = 2   # tight, distance-only, no label filter -- adjust after
                        # inspecting cluster_distribution.csv if needed, then
                        # only stages 4 onward need rerunning
REVIEW_SAMPLE_SIZE = 25
REVIEW_SEED = 42
BLOCK_SIZE = 500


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


def ahash_packed(path, size=AHASH_SIZE):
    img = Image.open(path).convert('L').resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float64)
    bits = (arr > arr.mean()).flatten()
    return np.packbits(bits)


_POPCOUNT_TABLE = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def pairwise_hamming_block(hashes, i0, i1):
    block = hashes[i0:i1]
    xor = block[:, None, :] ^ hashes[None, :, :]
    return _POPCOUNT_TABLE[xor].sum(axis=2)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def cluster_stats(n, edges):
    """Returns (n_clusters, size_histogram_dict, largest_size, cluster_of_list)."""
    uf = UnionFind(n)
    for i, j in edges:
        uf.union(i, j)
    cluster_of = [uf.find(i) for i in range(n)]
    sizes = {}
    for c in cluster_of:
        sizes[c] = sizes.get(c, 0) + 1
    buckets = {'1 (singleton)': 0, '2-4': 0, '5-10': 0, '11-50': 0, '51+': 0}
    for s in sizes.values():
        if s == 1:
            buckets['1 (singleton)'] += 1
        elif s <= 4:
            buckets['2-4'] += 1
        elif s <= 10:
            buckets['5-10'] += 1
        elif s <= 50:
            buckets['11-50'] += 1
        else:
            buckets['51+'] += 1
    return len(sizes), buckets, max(sizes.values()), cluster_of


def make_contact_sheet(path_a, path_b, thumb=256):
    imgs = []
    for p in (path_a, path_b):
        with Image.open(p) as im:
            im = im.convert('RGB')
            im.thumbnail((thumb, thumb))
            imgs.append(im)
    sheet = Image.new('RGB', (thumb * 2 + 20, thumb + 30), 'white')
    sheet.paste(imgs[0], (0, 30))
    sheet.paste(imgs[1], (thumb + 20, 30))
    return sheet


def main():
    root = find_root()
    print(f'Dataset root: {root}')

    ds = datasets.ImageFolder(root / 'Training')
    n = len(ds)
    print(f'Training: {n} images (expect 5600 for V2)')
    paths = [s[0] for s in ds.samples]
    labels = [s[1] for s in ds.samples]
    class_names = ds.classes

    # ── Stage 1: exact duplicates ───────────────────────────────────────────
    print('\n[1/5] Exact duplicate check (SHA-256)...')
    hash_buckets = {}
    for i, p in enumerate(paths):
        hash_buckets.setdefault(sha256_of(p), []).append(i)
    exact_pairs = []
    for idxs in hash_buckets.values():
        if len(idxs) > 1:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    exact_pairs.append((idxs[a], idxs[b]))
    exact_set = set(exact_pairs)
    print(f'  Exact SHA-256 duplicate pairs: {len(exact_set)}')

    # ── Stage 2: pairwise Hamming distances ─────────────────────────────────
    print(f'\n[2/5] Near-duplicate check (aHash, all {n}x{n} pairs)...')
    hashes = np.stack([ahash_packed(p) for p in paths])

    near_pairs_by_threshold = {t: [] for t in SENSITIVITY_THRESHOLDS}
    max_t = max(SENSITIVITY_THRESHOLDS)
    for i0 in range(0, n, BLOCK_SIZE):
        i1 = min(i0 + BLOCK_SIZE, n)
        dists = pairwise_hamming_block(hashes, i0, i1)
        for local_i, global_i in enumerate(range(i0, i1)):
            row = dists[local_i]
            close = np.nonzero(row <= max_t)[0]
            for j in close:
                if j <= global_i:
                    continue
                d = int(row[j])
                for t in SENSITIVITY_THRESHOLDS:
                    if d <= t:
                        near_pairs_by_threshold[t].append((global_i, j, d))
        print(f'  processed {i1}/{n} rows', end='\r')
    print()

    # ── Stage 3: threshold sensitivity (label-mismatch is diagnostic only now,
    # not used as a merge filter -- kept for the same reporting format as BRISC) ──
    print('\n[3/5] Threshold sensitivity...')
    sens_rows = []
    for t in SENSITIVITY_THRESHOLDS:
        near_ij = {(i, j) for i, j, _ in near_pairs_by_threshold[t]}
        combined = near_ij | exact_set
        mismatched = sum(1 for i, j in near_ij if labels[i] != labels[j])
        mismatch_pct = 100 * mismatched / max(len(near_ij), 1)
        sens_rows.append({
            'threshold': t, 'exact_pairs': len(exact_set),
            'near_pairs_raw': len(near_ij), 'combined_raw': len(combined),
            'near_mismatch_pct': round(mismatch_pct, 1),
        })
        print(f'  Hamming<={t}: exact={len(exact_set)}  near_raw={len(near_ij)}  '
              f'mismatch%={mismatch_pct:.1f}  combined={len(combined)}')

    # Sanity check: exact (SHA-256) duplicates should always share a label --
    # this dataset assigns one label per file, so a byte-identical pair with
    # different labels would be a genuine annotation error, not a hash issue.
    exact_mismatched = [(i, j) for i, j in exact_set if labels[i] != labels[j]]
    if exact_mismatched:
        print(f'  WARNING: {len(exact_mismatched)} exact-duplicate pairs have DIFFERENT labels '
              '-- likely dataset annotation errors, inspect exact_pairs.csv')

    # ── Stage 4: cluster-size distribution at EVERY threshold, SAME-LABEL
    # EDGES ONLY. A duplicate of the same physical scan can't carry two
    # different diagnosis labels in this dataset (one image = one folder =
    # one label), so any near-hash edge crossing labels is a hash collision,
    # not a soft signal -- unlike the cross-dataset BRISC case, this is a
    # hard constraint here, not a probabilistic filter. Without it, chained
    # near-matches (A~B~C) can bridge across classes and inflate cluster
    # sizes with false merges (confirmed: v1 of this stage produced a
    # 19-image cluster mixing glioma/meningioma/notumor filenames).
    print('\n[4/5] Cluster-size distribution at every threshold (same-label edges only)...')
    cluster_dist_rows = []
    for t in SENSITIVITY_THRESHOLDS:
        edges = exact_set | {(i, j) for i, j, _ in near_pairs_by_threshold[t] if labels[i] == labels[j]}
        n_clusters, buckets, largest, _ = cluster_stats(n, edges)
        row = {'threshold': t, 'n_clusters': n_clusters, 'largest_cluster': largest, **buckets}
        cluster_dist_rows.append(row)
        print(f'  Hamming<={t}: n_clusters={n_clusters}  largest={largest}  '
              f"singletons={buckets['1 (singleton)']}  2-4={buckets['2-4']}  "
              f"5-10={buckets['5-10']}  11-50={buckets['11-50']}  51+={buckets['51+']}")

    # ── Build the actual annotation at CLUSTER_THRESHOLD ────────────────────
    print(f'\n[5/5] Building clusters.csv at CLUSTER_THRESHOLD=Hamming<={CLUSTER_THRESHOLD} (same-label edges only)...')
    cluster_near = [(i, j, d) for i, j, d in near_pairs_by_threshold[CLUSTER_THRESHOLD] if labels[i] == labels[j]]
    cluster_edges = exact_set | {(i, j) for i, j, _ in cluster_near}
    n_clusters, buckets, largest, cluster_of = cluster_stats(n, cluster_edges)
    print(f'  {n} images -> {n_clusters} clusters, largest={largest}')
    print(f'  Distribution: {buckets}')

    # ── Manual review sample at CLUSTER_THRESHOLD ───────────────────────────
    # "mismatched" bucket now pulls from the full (pre-filter) near-dup pool
    # at this threshold, purely to spot-check that the label filter is
    # correctly discarding real false positives (not accidentally dropping
    # genuine dupes some other way).
    rng = random.Random(REVIEW_SEED)
    all_near_at_threshold = near_pairs_by_threshold[CLUSTER_THRESHOLD]
    matched_pairs = cluster_near
    mismatched_pairs = [(i, j, d) for i, j, d in all_near_at_threshold if labels[i] != labels[j]]
    review_dir = Path('./nickparvar_v2_internal_dup_audit/review_sample')
    review_dir.mkdir(parents=True, exist_ok=True)
    review_manifest = []
    for bucket_name, bucket in [('matched', matched_pairs), ('mismatched', mismatched_pairs)]:
        sample = rng.sample(bucket, k=min(REVIEW_SAMPLE_SIZE, len(bucket)))
        for k, (i, j, d) in enumerate(sample):
            fname = f'{bucket_name}_{k:02d}_d{d}.png'
            make_contact_sheet(paths[i], paths[j]).save(review_dir / fname)
            review_manifest.append({
                'file': fname, 'bucket': bucket_name, 'distance': d,
                'label_a': class_names[labels[i]], 'label_b': class_names[labels[j]],
                'path_a': paths[i], 'path_b': paths[j], 'is_true_duplicate': '',
            })
    print(f'  Saved {len(review_manifest)} contact sheets to {review_dir} (CLUSTER_THRESHOLD={CLUSTER_THRESHOLD})')

    # ── Write outputs ────────────────────────────────────────────────────────
    out_dir = Path('./nickparvar_v2_internal_dup_audit')
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / 'threshold_sensitivity.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader(); w.writerows(sens_rows)

    with open(out_dir / 'cluster_distribution.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cluster_dist_rows[0].keys()))
        w.writeheader(); w.writerows(cluster_dist_rows)

    with open(out_dir / 'exact_pairs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path_a', 'path_b', 'label_a', 'label_b'])
        for i, j in sorted(exact_set):
            w.writerow([paths[i], paths[j], class_names[labels[i]], class_names[labels[j]]])

    with open(out_dir / 'near_pairs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path_a', 'path_b', 'label_a', 'label_b', 'hamming_distance'])
        for i, j, d in sorted(cluster_near):
            w.writerow([paths[i], paths[j], class_names[labels[i]], class_names[labels[j]], d])

    with open(out_dir / 'clusters.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path', 'label', 'cluster_id'])
        for i in range(n):
            w.writerow([paths[i], class_names[labels[i]], cluster_of[i]])

    with open(out_dir / 'review_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(review_manifest[0].keys()))
        w.writeheader(); w.writerows(review_manifest)

    summary = {
        'n_images': n,
        'exact_pairs': len(exact_set),
        'cluster_threshold': CLUSTER_THRESHOLD,
        'near_pairs_raw_at_cluster_threshold': len(cluster_near),
        'n_clusters': n_clusters,
        'largest_cluster_size': largest,
        'cluster_size_distribution': buckets,
        'n_images_in_multi_image_clusters': n - buckets['1 (singleton)'],
    }
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n--- Summary ---')
    for k, v in summary.items():
        print(f'  {k}: {v}')
    print(f'\nAll outputs saved to: {out_dir}')
    print('Check cluster_distribution.csv first -- if CLUSTER_THRESHOLD still shows')
    print('an implausibly large cluster, lower it and rerun (stages 4-5 only need')
    print('the already-computed near_pairs_by_threshold, so this is fast to redo).')
    print('Then eyeball review_sample/ before trusting clusters.csv.')


if __name__ == '__main__':
    main()
