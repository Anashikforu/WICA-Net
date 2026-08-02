# WICA-Net: Code Repository

Code accompanying **"WICA-Net: MRI-Based Brain Tumour Classification Using a Lightweight Wavelet-Integrated Coordinate Attention Network with Frequency-Aware Learning"**

---

## Folder Structure

| Folder | Contents |
|--------|----------|
| `classification/` | Classification experiments on Nickparvar V1/V2, including the leakage-aware (`*-honest-*`) protocol runs |
| `binary_detection/` | Binary tumour detection on BR35H |
| `segmentation/` | 3D segmentation on BraTS Africa 2024 and BraTS 2021, plus the 3D U-Net baseline |
| `ablations/` | Component, downsampling, Coordinate Attention, and Gated DWT ablations (single-seed and multi-seed) |
| `baselines/` | M44 re-implementations and ImageNet-pretrained baselines under the shared protocol |
| `cross_dataset/` | BRISC 2025 zero-shot transfer, TTA, and checkpoint-ensemble evaluation |
| `diagnostics/` | Per-class diagnostics and the Nickparvar–BRISC near-duplicate overlap audit |
| `analysis/` | FLOPs/MACs, Grad-CAM++, and paper figure generation |
| `experiments/` | Result registries and summary tables |

Notebooks suffixed `-honest` follow the leakage-aware protocol. Suffixes `-synced` and `-valsync` denote reruns with a synchronised validation partition.

---

## Datasets

| Dataset | Source |
|---------|--------|
| Nickparvar Brain Tumor MRI | https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset |
| BR35H Binary Detection | https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection |
| BRISC 2025 | https://brisc.grand-challenge.org |
| BraTS Africa 2024 | Available via BraTS challenge access |

---

## Key Results

| Benchmark | Result | Protocol |
|-----------|--------|----------|
| Nickparvar V1 (standard) | 99.42 ± 0.16% (best seed 99.54%) | 3-seed, scratch |
| Nickparvar V2 (deduplicated) | 95.42 ± 0.12% (best seed 95.50%) | 3-seed, leakage-aware, scratch |
| M44 re-implementation, V2 | 90.29 ± 2.42% | 3-seed, same protocol |
| BraTS Africa 3D | 0.872 mean Dice | 75-epoch, scratch |
| BR35H Binary | 99.00%, AUC = 0.9994 | 80/20 split, scratch |

BRISC 2025 is reported as benchmark context only; the overlap audit found 3,026 train-side and 1,442 test-side duplicate candidate pairs against Nickparvar, so it is not independent external validation.
