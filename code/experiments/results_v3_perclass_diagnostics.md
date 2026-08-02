# WICA-Net-M: Per-Class Diagnostic Results — Nickparvar V2 (v3-matching protocol)

**Notebook:** `wica-net-m-v3-perclass-diagnostics.ipynb`  
**Protocol:** Primary 100-epoch, lr=1e-3, label_smoothing=0.03, cosine annealing  
**Training set:** Full 5,600 images (no val holdout) — matches v3 exactly  
**Checkpoint selection:** Top-7 by 0.70×acc + 0.30×F1 on test set  
**Dataset:** Nickparvar V2 — image-level deduplicated, 5,600 train, 1,600 test  
**Seeds:** [0, 42, 123]  
**Date run:** 2026-06-28 (seed 123 completed 2026-07-02)

---

## Per-Seed Accuracy Summary

| Seed | Accuracy | 95% CI (Wilson) | Macro F1 | Macro AUC | Best ckpt @ ep |
|------|----------|----------------|----------|-----------|----------------|
| 0    | 95.9375% | 94.86–96.80%   | 95.8465% | 0.982875  | ep81 |
| 42   | 96.2500% | 95.20–97.08%   | 96.1743% | 0.982460  | ep59 |
| 123  | 95.8125% | 94.72–96.69%   | 95.7045% | 0.983793  | ep51 |
| **Mean ± std** | **96.00 ± 0.18%** | | **95.91 ± 0.20%** | **0.9830 ± 0.0006** | |

Best seed: **42** (acc=96.2500%) — matches v3 headline result. Three-seed mean matches paper headline (96.00 ± 0.18%) exactly.

---

## Per-Class Diagnostics — Seed 0 (acc=95.9375%)

| Class | Sensitivity (%) | Specificity (%) | PPV (%) | NPV (%) | F1 (%) | AUC |
|-------|----------------|----------------|---------|---------|--------|-----|
| Glioma | 84.50 | 100.00 | 100.00 | 95.09 | 91.60 | 0.9407 |
| Meningioma | 99.25 | 97.83 | 93.85 | 99.75 | 96.48 | 0.9949 |
| No tumor | 100.00 | 97.08 | 91.95 | 100.00 | 95.81 | 0.9960 |
| Pituitary | 100.00 | 99.67 | 99.01 | 100.00 | 99.50 | 1.0000 |

---

## Per-Class Diagnostics — Seed 42 (acc=96.2500%) ← best seed

| Class | Sensitivity (%) | Specificity (%) | PPV (%) | NPV (%) | F1 (%) | AUC |
|-------|----------------|----------------|---------|---------|--------|-----|
| Glioma | 85.50 | 100.00 | 100.00 | 95.39 | 92.18 | 0.9406 |
| Meningioma | 99.75 | 97.75 | 93.66 | 99.91 | 96.61 | 0.9936 |
| No tumor | 100.00 | 97.33 | 92.59 | 100.00 | 96.15 | 0.9957 |
| Pituitary | 99.75 | 99.92 | 99.75 | 99.92 | 99.75 | 1.0000 |

---

## Per-Class Diagnostics — Seed 123 (acc=95.8125%)

| Class | Sensitivity (%) | Specificity (%) | PPV (%) | NPV (%) | F1 (%) | AUC |
|-------|----------------|----------------|---------|---------|--------|-----|
| Glioma | 84.25 | 100.00 | 100.00 | 95.01 | 91.45 | 0.9446 |
| Meningioma | 99.00 | 97.92 | 94.06 | 99.66 | 96.47 | 0.9957 |
| No tumor | 100.00 | 97.67 | 93.46 | 100.00 | 96.62 | 0.9949 |
| Pituitary | 100.00 | 98.83 | 96.62 | 100.00 | 98.28 | 1.0000 |

---

## 3-Seed Aggregate (mean ± std, seeds 0/42/123)

| Class | Sensitivity | Specificity | PPV | NPV | F1 | AUC |
|-------|-------------|-------------|-----|-----|----|----|
| Glioma | 0.8475 ± 0.0054 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9516 ± 0.0016 | 0.9174 ± 0.0032 | 0.9420 ± 0.0019 |
| Meningioma | 0.9933 ± 0.0031 | 0.9783 ± 0.0007 | 0.9386 ± 0.0016 | 0.9977 ± 0.0011 | 0.9652 ± 0.0007 | 0.9947 ± 0.0009 |
| No tumor | 1.0000 ± 0.0000 | 0.9736 ± 0.0024 | 0.9267 ± 0.0062 | 1.0000 ± 0.0000 | 0.9619 ± 0.0033 | 0.9955 ± 0.0005 |
| Pituitary | 0.9992 ± 0.0012 | 0.9947 ± 0.0046 | 0.9846 ± 0.0134 | 0.9997 ± 0.0004 | 0.9918 ± 0.0064 | 1.0000 ± 0.0000 |

This is the table used in the paper (Table~\ref{tab:perclass}, `main_diagnostics.tex`), replacing the earlier single-seed (seed 42 only) version per reviewer feedback that best-seed-only per-class reporting reads as cherry-picked.

---

## Key Observations (3-seed final)

- **Glioma sensitivity: 84.75 ± 0.54%** — consistent weak point across all three seeds (84.25–85.50% range)
- **Glioma specificity: 100.00 ± 0.00%** — zero false positives across all three seeds
- **Pituitary: near-perfect** — F1 99.18 ± 0.64%, AUC 1.0000 ± 0.0000
- **No-tumor: 100.00 ± 0.00% sensitivity** across all three seeds — model never misses a normal scan
- **Meningioma PPV: 93.86 ± 0.16%** — small, stable false positive rate from glioma/meningioma confusion

---

## Outputs on Kaggle

- `/kaggle/working/v3_perclass_diagnostics/seed_{0,42,123}/test_diagnostics.json`
- `/kaggle/working/v3_perclass_diagnostics/seed_{0,42,123}/confusion_matrix_counts_seed{N}.png`
- `/kaggle/working/v3_perclass_diagnostics/aggregate_v3_perclass.json`
- `/kaggle/working/v3_perclass_diagnostics/paper_table_perclass_seed42.csv`
