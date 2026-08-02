# WICA-Net: Downsampling Ablation — Multi-Seed Results

**Notebook:** `wica-net-dwt-fullablation-multiseed.ipynb`  
**Protocol:** Conservative 75-epoch, lr=1e-3, label_smoothing=0.03, cosine annealing  
**Val selection:** Stratified 15% hold-out from Training folder (SPLIT_SEED=42), macro F1 criterion  
**Dataset:** Nickparvar V2 — image-level deduplicated, 5,600 train, 1,600 test  
**Seeds:** [0, 42, 123]  
**Date run:** 2026-06-27

---

## Summary Table (update as variants complete)

| Variant | Params (M) | MACs (G) | s=0 Acc | s=42 Acc | s=123 Acc | Mean Acc ± std | Mean F1 ± std | Status |
|---------|-----------|---------|---------|---------|---------|--------------|-------------|--------|
| Max Pooling | 1.840 | 3.059 | 95.625% | 95.375% | 95.000% | **95.33 ± 0.26%** | **95.24 ± 0.28%** | COMPLETE |
| Strided Conv | 3.116 | 4.318 | 95.1875% | 95.3125% | 95.4375% | **95.31 ± 0.10%** | **95.21 ± 0.10%** | COMPLETE |
| Haar DWT Concat | 2.320 | 3.531 | 95.5625% | 94.8125% | 95.1250% | **95.17 ± 0.31%** | **95.05 ± 0.32%** | COMPLETE |
| Gated Haar DWT (proposed) | 2.467 | 3.531 | 95.3750% | 95.5000% | 95.3125% | **95.40 ± 0.08%** | **95.30 ± 0.08%** | COMPLETE |

*Single-seed s=42 reference (old protocol, wica-net-required-kaggle-experiments.ipynb):*
*MaxPool=94.94%, StridedConv=95.75%, DWTConcat=93.69%, GatedDWT=94.56%*
*Those numbers used a different training run and are superseded by multiseed results above.*

---

## Max Pooling — Complete

| Seed | Acc | F1 | Best Val F1 @ ep |
|------|-----|-----|-----------------|
| 0    | 95.6250% | 95.5658% | 0.9952 @ ep54 |
| 42   | 95.3750% | 95.2837% | 0.9917 @ ep54 |
| 123  | 95.0000% | 94.8756% | 0.9952 @ ep56 |
| **Mean ± std** | **95.33 ± 0.26%** | **95.24 ± 0.28%** | |

---

## Strided Conv — COMPLETE

| Seed | Acc | F1 | Best Val F1 @ ep |
|------|-----|-----|-----------------|
| 0    | 95.1875% | 95.0934% | 0.9905 @ ep44 |
| 42   | 95.3125% | 95.2078% | 0.9940 @ ep69 |
| 123  | 95.4375% | 95.3370% | 0.9929 @ ep62 |
| **Mean ± std** | **95.31 ± 0.10%** | **95.21 ± 0.10%** | |

---

## Haar DWT Concat — COMPLETE

| Seed | Acc | F1 | Best Val F1 @ ep |
|------|-----|-----|-----------------|
| 0    | 95.5625% | 95.4682% | 0.9917 @ ep72 |
| 42   | 94.8125% | 94.6908% | 0.9940 @ ep51 |
| 123  | 95.1250% | 94.9953% | 0.9964 @ ep44 |
| **Mean ± std** | **95.17 ± 0.31%** | **95.05 ± 0.32%** | |

---

## Gated Haar DWT (proposed) — COMPLETE

| Seed | Acc | F1 | Best Val F1 @ ep |
|------|-----|-----|-----------------|
| 0    | 95.3750% | 95.2744% | 0.9940 @ ep60 |
| 42   | 95.5000% | 95.4046% | 0.9952 @ ep58 |
| 123  | 95.3125% | 95.2207% | 0.9917 @ ep57 |
| **Mean ± std** | **95.40 ± 0.08%** | **95.30 ± 0.08%** | |

---

## Paper Framing Notes

**Target for Table 4:** Replace single-seed values with mean ± std.

**Decision rule (from interpretation cell in notebook):**
- If Gated DWT mean > Max Pooling mean by >0.3pp → "Gated DWT clearly leads; Table 4 defensible"
- If Gated DWT mean > Max Pooling mean by ≤0.3pp → "Comparable; retain without strong superiority claim"
- If Max Pooling still leads → Update Discussion: "design space trade-off; gating incurs overhead without consistent accuracy advantage"

**Baseline to beat:** Max Pooling 95.33 ± 0.26% at 1.84M params.  
Gated DWT needs mean ≥ 95.33% at 2.47M params to claim superiority. If not, honest framing required.

---

## Outputs saved on Kaggle

- `/kaggle/working/dwt_fullablation_multiseed/{variant}/seed_{0,42,123}/test_metrics.json`
- `/kaggle/working/dwt_fullablation_multiseed/ablation_summary.csv`
- `/kaggle/working/dwt_fullablation_multiseed/ablation_summary.json`
- `/kaggle/working/dwt_fullablation_multiseed/all_results.json`
