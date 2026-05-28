# WICA-Net: Code Repository

Code accompanying the paper **"WICA-Net: A Lightweight Wavelet-Integrated Coordinate-Attention Network for Brain Tumor MRI Classification"**

**Author:** Md Ashik Khan, Department of Computer Science and Engineering, IIT Kharagpur

---

## Folder Structure

### `classification/`
Primary classification experiments on Nickparvar V1 and V2 datasets.

| File | Description |
|------|-------------|
| `wica-net-m-v2-updated-96-13.ipynb` | **PRIMARY** — 150-epoch 3-seed run producing 96.00±0.22% on V2 (best seed 96.25%) |
| `wica-net-m-v2-multiseed.ipynb` | V2 multi-seed training (seeds 0, 42, 123) |
| `wica-net-m-v2-150.ipynb` | 150-epoch V2 protocol |
| `wica-net-required-kaggle-experiments.ipynb` | All required paper experiments in one notebook |
| `wica-net-m-multiseed.ipynb` | Multi-seed training |
| `wica-net-m.ipynb` | Original WICA-Net-M notebook |
| `wica-net-v1-paper-style-wicanet-m-architecture-search.ipynb` | V1 standard-split result |
| `wica-net-v2-baseline-comparison.ipynb` | V2 baseline comparison |
| `wica-net-m-v2-9631-seed-sweep-100.ipynb` | Seed sweep experiments |
| `wica-net-m-v2-seed-sweep-extra.ipynb` | Additional seed experiments |
| `wica-net-m-v2-150-research-boost.ipynb` | Hyperparameter exploration |
| `wica-net-m-v3.ipynb` to `v6-novel-965.ipynb` | Architecture development iterations |

### `binary_detection/`
Binary tumor detection on BR35H dataset.

| File | Description |
|------|-------------|
| `wica-net-m-br35h-binary.ipynb` | **PRIMARY** — 99.00% accuracy, AUC=0.9994 on BR35H |
| `wica-net-m-on-br35h-binary-tumor-detection.ipynb` | Alternative BR35H experiment |
| `patch_br35h.py` | BR35H dataset preprocessing script |

### `segmentation/`
3D brain tumor segmentation on BraTS Africa 2024.

| File | Description |
|------|-------------|
| `wica-net-seg-brats-africa.ipynb` | **PRIMARY** — WICA-3D achieving 0.872 mean Dice on BraTS Africa |
| `wica-net-seg-3d-seed-42.ipynb` | Seed-42 3D segmentation run |
| `wica-net-brats-africa-3d-unet-baseline.ipynb` | Standard 3D U-Net baseline (matched protocol) |
| `wica-net-seg-brats-2021.ipynb` | BraTS 2021 segmentation experiment |
| `gen_brats2021.py` | BraTS 2021 data generation script |

### `ablations/`
Ablation studies for architecture design choices.

| File | Description |
|------|-------------|
| `wica-net-ca-ablation-v2.ipynb` | Coordinate Attention placement ablation |
| `wica-net-strided-conv-multiseed-ablation.ipynb` | Multi-seed strided conv vs. Gated DWT ablation |
| `wica-net-m-v2-150-topk-ensemble.ipynb` | TTA and checkpoint ensemble ablation |

### `baselines/`
Baseline and comparison model implementations.

| File | Description |
|------|-------------|
| `wica-net-m44-lightweight-cnn-reproduction.ipynb` | M44 default-setting implementation on V2 (91.94%) |
| `wica-net-m44-v1-paper-style-reproduction.ipynb` | M44 V1 paper-style reproduction |
| `wica-net-m-v2-pretrained-baselines.ipynb` | ImageNet-pretrained baselines on V2 |
| `wica-net-m-baseline-comparison.ipynb` | Baseline comparison across models |

### `analysis/`
Model analysis, FLOPs/MACs, and visualisation.

| File | Description |
|------|-------------|
| `wica-net-flops-macs.ipynb` | FLOPs/MACs computation (3.53G MACs, 7.06G FLOPs) |
| `wica-net-m-grad-cam-visualizations.ipynb` | Grad-CAM++ visualisations for all four classes |
| `wica-net-m-gradcam-viz.ipynb` | Alternative Grad-CAM visualisation notebook |
| `generate_figures.py` | Script to generate paper figures |

### `experiments/`
Benchmark audit scripts and result registries.

| File | Description |
|------|-------------|
| `audit_public_overlap.py` | Nickparvar–BRISC near-duplicate overlap audit |
| `compute_brisc_unique_counts.py` | BRISC overlap candidate count computation |
| `kaggle_required_experiments.py` | Required experiment runner script |
| `kaggle_required_experiments.ipynb` | Required experiment notebook |
| `results_registry.csv` | Final reported results registry |
| `results_registry_template.csv` | Results registry template |
| `flops_macs_summary.csv` | FLOPs/MACs summary table |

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
| Nickparvar V1 (standard) | 99.54% (best seed), 99.42±0.16% (3-seed) | 75-epoch, scratch |
| Nickparvar V2 (clean) | 96.25% (best seed), 96.00±0.22% (3-seed) | 150-epoch, scratch |
| BRISC 2025 | 97.50% (best seed), no fine-tuning | No fine-tuning |
| BraTS Africa 3D | 0.872 mean Dice | 75-epoch, scratch |
| BR35H Binary | 99.00%, AUC=0.9994 | 80/20 split, scratch |
