# WICA-Net-M: Per-Class Diagnostic Results — Nickparvar V2

**Notebook:** `wica-net-m-v2-perclass-diagnostics.ipynb`  
**Protocol:** Primary 100-epoch, lr=1e-3, label_smoothing=0.03, cosine annealing  
**Val selection:** Stratified 15% hold-out from Training folder (SPLIT_SEED=42), macro F1 criterion  
**Dataset:** Nickparvar V2 — image-level deduplicated, 5,600 train (1,400/class), 1,600 test (400/class)  
**Date run:** 2026-06-27

---

## Per-Seed Accuracy Summary

| Seed | Accuracy | 95% CI (Wilson) | Macro F1 | Macro AUC (OVR) | Best Val F1 @ ep |
|------|----------|----------------|----------|----------------|-----------------|
| 0    | 95.5000% | —              | 95.3801% | 0.983662 | 0.9941 @ ep90 |
| 42   | 95.5625% | 94.44–96.47%   | 95.4723% | 0.984855 | 0.9952 @ ep78 |
| 123  | 94.6875% | 93.48–95.68%   | 94.5680% | 0.986477 | 0.9917 @ ep47 |
| **Mean ± std** | **95.25 ± 0.40%** | | **95.14 ± 0.41%** | **0.9850 ± 0.0012** | |

Best seed: **42** (acc=95.5625%)

---

## Per-Class Diagnostics — Best Seed (seed=42)

*n=1,600 test images (400 per class). 95% CI: Wilson score interval.*

| Class | Support | Sensitivity (%) [95% CI] | Specificity (%) [95% CI] | PPV (%) | NPV (%) | F1 (%) | AUC |
|-------|---------|--------------------------|--------------------------|---------|---------|--------|-----|
| Glioma | 400 | 84.00 [80.09–87.27] | 100.00 [99.68–100.00] | 100.00 | 94.94 | 91.30 | 0.9464 |
| Meningioma | 400 | 98.50 [96.77–99.31] | 97.17 [96.07–97.97] | 92.06 | 99.49 | 95.17 | 0.9948 |
| No tumor | 400 | 100.00 [99.05–100.00] | 97.25 [96.16–98.04] | 92.38 | 100.00 | 96.04 | 0.9982 |
| Pituitary | 400 | 99.75 [98.60–99.96] | 99.67 [99.15–99.87] | 99.01 | 99.92 | 99.38 | 1.0000 |

---

## Per-Class Diagnostics — 3-Seed Aggregate (mean ± std)

| Class | Sensitivity | Specificity | PPV | NPV | F1 | AUC |
|-------|-------------|-------------|-----|-----|----|-----|
| Glioma | 0.8275 ± 0.0102 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9456 ± 0.0031 | 0.9056 ± 0.0061 | 0.9487 ± 0.0050 |
| Meningioma | 0.9858 ± 0.0072 | 0.9708 ± 0.0007 | 0.9185 ± 0.0015 | 0.9952 ± 0.0025 | 0.9509 ± 0.0032 | 0.9940 ± 0.0006 |
| No tumor | 1.0000 ± 0.0000 | 0.9703 ± 0.0050 | 0.9183 ± 0.0126 | 1.0000 ± 0.0000 | 0.9574 ± 0.0069 | 0.9974 ± 0.0007 |
| Pituitary | 0.9967 ± 0.0012 | 0.9956 ± 0.0008 | 0.9868 ± 0.0023 | 0.9989 ± 0.0004 | 0.9917 ± 0.0016 | 0.9999 ± 0.0000 |

---

## Per-Seed Per-Class Detail

### Seed 0 — acc=95.50%, f1=95.38%, auc=0.9837

| Class | Sens | Spec | PPV | NPV | F1 | AUC |
|-------|------|------|-----|-----|----|-----|
| Glioma | 0.8400 | 1.0000 | 1.0000 | 0.9494 | 0.9130 | 0.9464 |
| Meningioma | 0.9850 | 0.9717 | 0.9206 | 0.9949 | 0.9517 | 0.9948 |
| No tumor | 1.0000 | 0.9725 | 0.9238 | 1.0000 | 0.9604 | 0.9982 |
| Pituitary | 0.9975 | 0.9967 | 0.9901 | 0.9992 | 0.9938 | 1.0000 |

### Seed 42 — acc=95.5625%, f1=95.4723%, auc=0.9849

| Class | Sens | Spec | PPV | NPV | F1 | AUC |
|-------|------|------|-----|-----|----|-----|
| Glioma | 0.8400 | 1.0000 | 1.0000 | 0.9494 | 0.9130 | 0.9464 |
| Meningioma | 0.9850 | 0.9717 | 0.9206 | 0.9949 | 0.9517 | 0.9948 |
| No tumor | 1.0000 | 0.9725 | 0.9238 | 1.0000 | 0.9604 | 0.9982 |
| Pituitary | 0.9975 | 0.9967 | 0.9901 | 0.9992 | 0.9938 | 1.0000 |

### Seed 123 — acc=94.6875%, f1=94.5680%, auc=0.9865

| Class | Sens | Spec | PPV | NPV | F1 | AUC |
|-------|------|------|-----|-----|----|-----|
| Glioma | 0.8150 | 1.0000 | 1.0000 | 0.9419 | 0.8981 | 0.9557 |
| Meningioma | 0.9775 | 0.9708 | 0.9178 | 0.9923 | 0.9467 | 0.9937 |
| No tumor | 1.0000 | 0.9633 | 0.9009 | 1.0000 | 0.9479 | 0.9966 |
| Pituitary | 0.9950 | 0.9950 | 0.9851 | 0.9983 | 0.9900 | 0.9999 |

---

## Key Observations for Paper

**Glioma is the hardest class (mean sensitivity 82.75%).**
- Specificity=100% across all seeds: zero false positives for glioma
- But ~1 in 6 gliomas are missed (17.25% false negative rate)
- AUC=0.9487 — the lowest of the four classes, consistent across seeds
- Must be disclosed explicitly in Discussion

**Pituitary is near-perfect** (sens 99.67%, F1 99.17%, AUC 0.9999).

**No-tumor sensitivity=100%** across all seeds — model never misses a normal scan.

**Meningioma PPV=91.85%**: ~8% of predicted meningiomas are false positives (confused with other classes).

**Glioma confusion note:** In this dataset, glioma and meningioma share overlapping visual features in JPEG-compressed MRI slices. The glioma/meningioma confusion is well-documented across competing models on this benchmark. Should be stated in Discussion with citation to prior work noting this limitation.

---

## Outputs saved on Kaggle

- `/kaggle/working/v2_perclass_diagnostics/seed_{0,42,123}/test_diagnostics.json`
- `/kaggle/working/v2_perclass_diagnostics/seed_{0,42,123}/confusion_matrix_counts.png`
- `/kaggle/working/v2_perclass_diagnostics/seed_{0,42,123}/confusion_matrix_norm.png`
- `/kaggle/working/v2_perclass_diagnostics/perclass_aggregate.csv`
- `/kaggle/working/v2_perclass_diagnostics/aggregate_diagnostics.json`
- `/kaggle/working/v2_perclass_diagnostics/paper_table_perclass_seed42.csv`
