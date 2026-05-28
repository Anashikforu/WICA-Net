# Kaggle standalone runner for the remaining WICA-Net paper experiments.
#
# Upload this single file to Kaggle and run it as a notebook/script. It has no
# dependency on the local repository. Add these Kaggle datasets before running:
# - Masoud Nickparvar brain-tumor-mri-dataset
# - BRISC 2025, if running public no-fine-tuning or overlap audit
#
# Main outputs are written under /kaggle/working/wica_required_experiments:
# - results_registry.csv
# - aggregate_summary.csv
# - flops_comparison.csv
# - brisc_*_overlap_audit.csv
# - one folder per trained run with checkpoint, metrics, predictions, and config

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
import warnings
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

warnings.filterwarnings("ignore")


# =============================================================================
# Run switches
# =============================================================================

RUN_MAIN_WICA_MULTI_SEED = True
RUN_CA_ABLATION = True
RUN_DOWNSAMPLING_ABLATION = True
RUN_M44_REPRODUCTION = True
RUN_FLOPS_AND_LATENCY_TABLE = True
RUN_BRISC_OVERLAP_AUDIT = True

# Full paper settings. For a quick smoke test, set SMOKE_MODE=True.
SMOKE_MODE = False

SEEDS = [0, 42, 123]
ABLATION_SEED = 42
SPLIT_SEED = 42
VAL_FRACTION = 0.15

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
OUTPUT_ROOT = Path("/kaggle/working/wica_required_experiments")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_TRAINING = {
    "wica_epochs": 75,
    "m44_epochs": 100,
    "batch_size": 64,
    "lr": 2e-4,
    "m44_lr": 1e-4,
    "weight_decay": 1e-4,
    "label_smoothing": 0.05,
    "m44_label_smoothing": 0.0,
    "amp": True,
    "num_workers": 2,
    "pin_memory": True,
}

if SMOKE_MODE:
    BASE_TRAINING.update({
        "wica_epochs": 2,
        "m44_epochs": 2,
        "batch_size": 32,
        "num_workers": 2,
    })

print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Output: {OUTPUT_ROOT}")
print(f"Smoke mode: {SMOKE_MODE}")


# =============================================================================
# Utility
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def json_safe(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=json_safe)


def norm_label(s: str) -> str:
    return s.lower().replace(" ", "").replace("_", "").replace("-", "")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_run_dir(experiment: str, seed: int) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"{stamp}_{experiment}_seed{seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# Dataset discovery and loaders
# =============================================================================

def has_imagefolder_classes(path: Path) -> bool:
    return path.exists() and all((path / c).exists() for c in CLASS_NAMES)


def find_nickparvar_root() -> Path:
    candidates = [
        Path("/kaggle/input/datasets/masoudnickparvar/brain-tumor-mri-dataset"),
        Path("/kaggle/input/brain-tumor-mri-dataset"),
        Path("/kaggle/input/brain-tumor-mri-dataset/brain-tumor-mri-dataset"),
    ]
    for root in candidates:
        if has_imagefolder_classes(root / "Training") and has_imagefolder_classes(root / "Testing"):
            return root

    for train_dir in Path("/kaggle/input").rglob("Training"):
        root = train_dir.parent
        if has_imagefolder_classes(root / "Training") and has_imagefolder_classes(root / "Testing"):
            return root
    raise FileNotFoundError("Could not find Nickparvar dataset with Training/ and Testing/ folders.")


def find_brisc_root() -> Path | None:
    candidates = [
        Path("/kaggle/input/datasets/briscdataset/brisc2025/brisc2025"),
        Path("/kaggle/input/brisc2025/brisc2025"),
        Path("/kaggle/input/brisc2025"),
    ]
    for root in candidates:
        if (root / "classification_task" / "test").exists():
            return root

    for task_dir in Path("/kaggle/input").rglob("classification_task"):
        if (task_dir / "test").exists():
            return task_dir.parent
    return None


NICKPARVAR_ROOT = find_nickparvar_root()
BRISC_ROOT = find_brisc_root()
print(f"Nickparvar root: {NICKPARVAR_ROOT}")
print(f"BRISC root: {BRISC_ROOT if BRISC_ROOT else 'not found'}")


class RemappedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, remap: dict[int, int]):
        self.dataset = dataset
        self.remap = remap

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return x, self.remap[y]


def build_transforms(img_size: int, m44: bool = False):
    if m44:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=(0.85, 1.15)),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), shear=12.5),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((img_size + 16, img_size + 16)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
    return train_tf, eval_tf


def make_loaders(img_size: int, seed: int, batch_size: int, m44: bool = False):
    train_tf, eval_tf = build_transforms(img_size, m44=m44)
    train_full_train_tf = datasets.ImageFolder(NICKPARVAR_ROOT / "Training", transform=train_tf)
    train_full_eval_tf = datasets.ImageFolder(NICKPARVAR_ROOT / "Training", transform=eval_tf)
    test_ds = datasets.ImageFolder(NICKPARVAR_ROOT / "Testing", transform=eval_tf)

    if train_full_train_tf.classes != CLASS_NAMES:
        raise ValueError(f"Unexpected Nickparvar class order: {train_full_train_tf.classes}")
    if test_ds.classes != CLASS_NAMES:
        raise ValueError(f"Unexpected Nickparvar test class order: {test_ds.classes}")

    targets = np.array(train_full_train_tf.targets)
    indices = np.arange(len(targets))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SPLIT_SEED)
    train_idx, val_idx = next(splitter.split(indices, targets))

    if SMOKE_MODE:
        rng = np.random.default_rng(seed)
        train_small, val_small = [], []
        for cls in sorted(set(targets)):
            cls_train = train_idx[targets[train_idx] == cls]
            cls_val = val_idx[targets[val_idx] == cls]
            train_small.extend(rng.choice(cls_train, size=min(64, len(cls_train)), replace=False).tolist())
            val_small.extend(rng.choice(cls_val, size=min(32, len(cls_val)), replace=False).tolist())
        train_idx, val_idx = np.array(sorted(train_small)), np.array(sorted(val_small))

    train_ds = Subset(train_full_train_tf, train_idx.tolist())
    val_ds = Subset(train_full_eval_tf, val_idx.tolist())

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=BASE_TRAINING["num_workers"],
        pin_memory=BASE_TRAINING["pin_memory"],
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=BASE_TRAINING["num_workers"],
        pin_memory=BASE_TRAINING["pin_memory"],
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=BASE_TRAINING["num_workers"],
        pin_memory=BASE_TRAINING["pin_memory"],
    )

    brisc_dl = None
    brisc_class_to_idx = None
    if BRISC_ROOT is not None and (BRISC_ROOT / "classification_task" / "test").exists():
        brisc_raw = datasets.ImageFolder(BRISC_ROOT / "classification_task" / "test", transform=eval_tf)
        nick_norm_to_idx = {norm_label(k): v for k, v in train_full_train_tf.class_to_idx.items()}
        remap = {}
        for cls_name, brisc_idx in brisc_raw.class_to_idx.items():
            n = norm_label(cls_name)
            if n not in nick_norm_to_idx:
                raise ValueError(f"Cannot map BRISC class {cls_name} to {CLASS_NAMES}")
            remap[brisc_idx] = nick_norm_to_idx[n]
        brisc_dl = DataLoader(
            RemappedDataset(brisc_raw, remap),
            batch_size=batch_size,
            shuffle=False,
            num_workers=BASE_TRAINING["num_workers"],
            pin_memory=BASE_TRAINING["pin_memory"],
        )
        brisc_class_to_idx = brisc_raw.class_to_idx

    split_summary = {
        "train_from_training": {CLASS_NAMES[i]: int((targets[train_idx] == i).sum()) for i in range(len(CLASS_NAMES))},
        "val_from_training": {CLASS_NAMES[i]: int((targets[val_idx] == i).sum()) for i in range(len(CLASS_NAMES))},
        "official_testing": {CLASS_NAMES[i]: int(Counter(test_ds.targets).get(i, 0)) for i in range(len(CLASS_NAMES))},
        "brisc_raw_class_to_idx": brisc_class_to_idx,
    }
    return train_dl, val_dl, test_dl, brisc_dl, split_summary


# =============================================================================
# WICA-Net-M architecture and variants
# =============================================================================

class HaarDWT2D(nn.Module):
    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.25
        lh = (x00 + x01 - x10 - x11) * 0.25
        hl = (x00 - x01 + x10 - x11) * 0.25
        hh = (x00 - x01 - x10 + x11) * 0.25
        return ll, torch.cat([lh, hl, hh], dim=1)


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1, act=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CoordinateAttention(nn.Module):
    def __init__(self, in_ch, reduction=24):
        super().__init__()
        mid = max(8, in_ch // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid, in_ch, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, in_ch, 1, bias=False)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = self.shared(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.conv_h(x_h)) * torch.sigmoid(self.conv_w(x_w))


class EfficientResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, expansion=2, use_ca=False, ca_reduction=24, dropout=0.0):
        super().__init__()
        hidden = int(out_ch * expansion)
        self.expand = ConvBNAct(in_ch, hidden, k=1, p=0)
        self.depthwise = ConvBNAct(hidden, hidden, k=3, p=1, groups=hidden)
        self.project = ConvBNAct(hidden, out_ch, k=1, p=0, act=False)
        self.ca = CoordinateAttention(out_ch, ca_reduction) if use_ca else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Identity() if in_ch == out_ch else ConvBNAct(in_ch, out_ch, k=1, p=0, act=False)

    def forward(self, x):
        out = self.project(self.depthwise(self.expand(x)))
        return self.act(self.drop(self.ca(out)) + self.skip(x))


class GatedDWTDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.ll_proj = ConvBNAct(in_ch, out_ch, k=1, p=0, act=False)
        self.hf_proj = ConvBNAct(in_ch * 3, out_ch, k=1, p=0, act=False)
        gate_mid = max(8, in_ch // 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch * 4, gate_mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_mid, out_ch, 1),
            nn.Sigmoid(),
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        ll, hf = self.dwt(x)
        gate = self.gate(torch.cat([ll, hf], dim=1))
        return self.act(self.bn(self.ll_proj(ll) + gate * self.hf_proj(hf)))


class HaarConcatDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.proj = ConvBNAct(in_ch * 4, out_ch, k=1, p=0)

    def forward(self, x):
        ll, hf = self.dwt(x)
        return self.proj(torch.cat([ll, hf], dim=1))


class MaxPoolDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), ConvBNAct(in_ch, out_ch, k=1, p=0))

    def forward(self, x):
        return self.block(x)


class StridedConvDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = ConvBNAct(in_ch, out_ch, k=3, s=2, p=1)

    def forward(self, x):
        return self.block(x)


def make_downsample(kind: str, in_ch: int, out_ch: int) -> nn.Module:
    if kind == "gated_dwt":
        return GatedDWTDownsample(in_ch, out_ch)
    if kind == "haar_concat":
        return HaarConcatDownsample(in_ch, out_ch)
    if kind == "maxpool":
        return MaxPoolDownsample(in_ch, out_ch)
    if kind == "strided_conv":
        return StridedConvDownsample(in_ch, out_ch)
    raise ValueError(f"Unknown downsample kind: {kind}")


WICA_CFG = {
    "stem_channels": [32, 48],
    "stage_channels": [96, 160, 256, 384],
    "stage_blocks": [2, 2, 2, 1],
    "expansion": 2,
    "ca_reduction": 24,
    "dropout": 0.30,
    "head_hidden": 512,
}


class WICANetM(nn.Module):
    def __init__(self, cfg=None, downsample="gated_dwt", ca_mode="late"):
        super().__init__()
        cfg = deepcopy(cfg or WICA_CFG)
        self.downsample = downsample
        self.ca_mode = ca_mode

        s0, s1 = cfg["stem_channels"]
        stage_channels = cfg["stage_channels"]
        stage_blocks = cfg["stage_blocks"]

        self.stem = nn.Sequential(
            ConvBNAct(3, s0, k=3, p=1),
            ConvBNAct(s0, s1, k=3, p=1),
        )

        channels = [s1] + list(stage_channels)
        stages = []
        for i, out_ch in enumerate(stage_channels):
            stages.append(make_downsample(downsample, channels[i], out_ch))
            for _ in range(stage_blocks[i]):
                use_ca = ca_mode == "all" or (ca_mode == "late" and i >= 2)
                stages.append(EfficientResidualBlock(
                    out_ch,
                    out_ch,
                    expansion=cfg["expansion"],
                    use_ca=use_ca,
                    ca_reduction=cfg["ca_reduction"],
                    dropout=0.02 if i >= 2 else 0.0,
                ))
        self.features = nn.Sequential(*stages)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(stage_channels[-1], cfg["head_hidden"]),
            nn.BatchNorm1d(cfg["head_hidden"]),
            nn.SiLU(inplace=True),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["head_hidden"], len(CLASS_NAMES)),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


class PaperM44CNN(nn.Module):
    def __init__(self, num_classes=4, dropout=0.35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4),
            nn.Conv2d(32, 64, kernel_size=4, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4),
            nn.Conv2d(64, 128, kernel_size=4, padding=0),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(5 * 5 * 128, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x))


# =============================================================================
# Metrics, training, evaluation
# =============================================================================

def compute_metrics(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(CLASS_NAMES)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n)), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))

    specificity = []
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specificity.append(tn / (tn + fp) if (tn + fp) > 0 else float("nan"))

    auc_macro = None
    if y_prob is not None:
        try:
            y_bin = label_binarize(y_true, classes=list(range(n)))
            auc_macro = float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))
        except Exception:
            auc_macro = None

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "auc_macro_ovr": auc_macro,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "sensitivity": float(recall[i]),
                "specificity": float(specificity[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(n)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu())
        all_preds.append(probs.argmax(1).cpu())
        all_labels.append(y.cpu())
    return (
        torch.cat(all_probs).numpy(),
        torch.cat(all_preds).numpy(),
        torch.cat(all_labels).numpy(),
    )


def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=BASE_TRAINING["amp"] and DEVICE.type == "cuda"):
            loss = criterion(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_n += x.size(0)
    return total_loss / max(total_n, 1)


def export_evaluation(run_dir: Path, dataset_name: str, y_true, y_pred, y_prob, metrics) -> None:
    pd.DataFrame({
        "label": y_true,
        "pred": y_pred,
        **{f"prob_{CLASS_NAMES[i]}": y_prob[:, i] for i in range(len(CLASS_NAMES))},
    }).to_csv(run_dir / f"{dataset_name}_predictions.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        run_dir / f"{dataset_name}_confusion_matrix.csv"
    )
    save_json(metrics, run_dir / f"{dataset_name}_metrics.json")


def evaluate_and_export(model, loader, run_dir: Path, dataset_name: str):
    prob, pred, label = predict(model, loader)
    metrics = compute_metrics(label, pred, prob)
    export_evaluation(run_dir, dataset_name, label, pred, prob, metrics)
    return metrics


def measure_latency(model, img_size: int, device: torch.device, iters=50):
    model = deepcopy(model).to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t0) * 1000 / iters


def run_training_experiment(
    *,
    experiment: str,
    seed: int,
    build_model_fn,
    img_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    m44: bool = False,
):
    set_seed(seed)
    run_dir = make_run_dir(experiment, seed)
    train_dl, val_dl, test_dl, brisc_dl, split_summary = make_loaders(
        img_size=img_size,
        seed=seed,
        batch_size=BASE_TRAINING["batch_size"],
        m44=m44,
    )

    model = build_model_fn().to(DEVICE)
    n_params = count_params(model)
    best_path = run_dir / "checkpoints" / "best.pt"
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=3e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=BASE_TRAINING["amp"] and DEVICE.type == "cuda")
    history = defaultdict(list)
    best_score, best_epoch = -1.0, 0

    resolved_config = {
        "experiment": experiment,
        "seed": seed,
        "img_size": img_size,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "selection_metric": "val_macro_f1",
        "selection_split": "Nickparvar Training stratified validation",
        "final_test_split": "Nickparvar official Testing",
        "split_summary": split_summary,
        "params": n_params,
    }
    save_json(resolved_config, run_dir / "resolved_config.json")

    print("\n" + "=" * 80)
    print(f"{experiment} | seed={seed} | params={n_params:,} ({n_params / 1e6:.3f}M)")
    print(f"Checkpoint selection: validation from Training only. Official Testing is final.")
    print("=" * 80)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_dl, criterion, optimizer, scaler)
        val_prob, val_pred, val_label = predict(model, val_dl)
        val_metrics = compute_metrics(val_label, val_pred, val_prob)
        score = val_metrics["macro_f1"]
        scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))

        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "experiment": experiment,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_score,
                "class_names": CLASS_NAMES,
                "resolved_config": resolved_config,
            }, best_path)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} "
            f"loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} best={best_score:.4f}@{best_epoch}"
        )

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    save_json(dict(history), run_dir / "history.json")

    val_metrics = evaluate_and_export(model, val_dl, run_dir, "nickparvar_validation")
    test_metrics = evaluate_and_export(model, test_dl, run_dir, "nickparvar_official_test")
    brisc_metrics = None
    if brisc_dl is not None:
        brisc_metrics = evaluate_and_export(model, brisc_dl, run_dir, "brisc_public_zero_shot")

    cpu_ms = measure_latency(model, img_size, torch.device("cpu"), iters=10 if SMOKE_MODE else 50)
    gpu_ms = None
    if DEVICE.type == "cuda":
        gpu_ms = measure_latency(model, img_size, DEVICE, iters=10 if SMOKE_MODE else 50)

    summary = {
        "experiment": experiment,
        "seed": seed,
        "params": n_params,
        "params_m": n_params / 1e6,
        "best_epoch": best_epoch,
        "checkpoint_path": str(best_path),
        "selection_metric": "val_macro_f1",
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "nickparvar_accuracy": test_metrics["accuracy"],
        "nickparvar_macro_f1": test_metrics["macro_f1"],
        "nickparvar_weighted_f1": test_metrics["weighted_f1"],
        "brisc_accuracy": None if brisc_metrics is None else brisc_metrics["accuracy"],
        "brisc_macro_f1": None if brisc_metrics is None else brisc_metrics["macro_f1"],
        "brisc_weighted_f1": None if brisc_metrics is None else brisc_metrics["weighted_f1"],
        "cpu_ms_per_image": cpu_ms,
        "gpu_ms_per_image": gpu_ms,
        "run_dir": str(run_dir),
    }
    save_json(summary, run_dir / "model_summary.json")

    registry_rows = [
        {
            "experiment": experiment,
            "dataset": "nickparvar_official_test",
            "split": "Testing",
            "seed": seed,
            "checkpoint": str(best_path),
            "best_epoch": best_epoch,
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "params_m": n_params / 1e6,
            "source_artifact": str(run_dir / "nickparvar_official_test_metrics.json"),
        },
        {
            "experiment": experiment,
            "dataset": "nickparvar_validation",
            "split": "Training_stratified_val",
            "seed": seed,
            "checkpoint": str(best_path),
            "best_epoch": best_epoch,
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
            "params_m": n_params / 1e6,
            "source_artifact": str(run_dir / "nickparvar_validation_metrics.json"),
        },
    ]
    if brisc_metrics is not None:
        registry_rows.append({
            "experiment": experiment,
            "dataset": "brisc_public_zero_shot",
            "split": "classification_task/test",
            "seed": seed,
            "checkpoint": str(best_path),
            "best_epoch": best_epoch,
            "accuracy": brisc_metrics["accuracy"],
            "macro_f1": brisc_metrics["macro_f1"],
            "weighted_f1": brisc_metrics["weighted_f1"],
            "params_m": n_params / 1e6,
            "source_artifact": str(run_dir / "brisc_public_zero_shot_metrics.json"),
        })
    append_csv(OUTPUT_ROOT / "results_registry.csv", registry_rows)

    print("Summary:")
    print(json.dumps(summary, indent=2, default=json_safe))
    return summary


# =============================================================================
# FLOPs/MACs
# =============================================================================

def profile_macs(model: nn.Module, img_size: int):
    macs = defaultdict(int)
    hooks = []
    model = deepcopy(model).eval()

    def conv_hook(module, inputs, output):
        out = output
        batch, out_ch, out_h, out_w = out.shape
        in_ch = module.in_channels
        k_h, k_w = module.kernel_size
        groups = module.groups
        macs["conv2d"] += int(batch * out_ch * out_h * out_w * (in_ch // groups) * k_h * k_w)

    def linear_hook(module, inputs, output):
        batch = output.shape[0] if output.ndim > 1 else 1
        macs["linear"] += int(batch * module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        model(torch.randn(1, 3, img_size, img_size))

    for h in hooks:
        h.remove()
    total = sum(macs.values())
    return {
        "macs": total,
        "flops_approx_2x_macs": total * 2,
        "conv2d_macs": macs["conv2d"],
        "linear_macs": macs["linear"],
    }


def run_flops_table() -> pd.DataFrame:
    rows = []
    specs = [
        ("WICA-M gated DWT late CA", lambda: WICANetM(downsample="gated_dwt", ca_mode="late"), 224),
        ("WICA-M gated DWT no CA", lambda: WICANetM(downsample="gated_dwt", ca_mode="none"), 224),
        ("WICA-M gated DWT all CA", lambda: WICANetM(downsample="gated_dwt", ca_mode="all"), 224),
        ("WICA-M Haar concat late CA", lambda: WICANetM(downsample="haar_concat", ca_mode="late"), 224),
        ("WICA-M strided conv late CA", lambda: WICANetM(downsample="strided_conv", ca_mode="late"), 224),
        ("WICA-M maxpool late CA", lambda: WICANetM(downsample="maxpool", ca_mode="late"), 224),
        ("M44 paper CNN", lambda: PaperM44CNN(num_classes=len(CLASS_NAMES)), 150),
    ]
    for name, build_fn, img_size in specs:
        model = build_fn()
        prof = profile_macs(model, img_size)
        rows.append({
            "model": name,
            "img_size": img_size,
            "params": count_params(model),
            "params_m": count_params(model) / 1e6,
            **prof,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_ROOT / "flops_comparison.csv", index=False)
    print(df)
    return df


# =============================================================================
# Public overlap audit
# =============================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    sha256: str
    ahash: int


def iter_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def average_hash(path: Path, size: int = 16) -> int:
    with Image.open(path) as img:
        img = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
        pixels = list(img.getdata())
    mean = sum(pixels) / len(pixels)
    bits = 0
    for pix in pixels:
        bits = (bits << 1) | int(pix >= mean)
    return bits


def build_image_records(root: Path) -> list[ImageRecord]:
    records = []
    for path in iter_images(root):
        try:
            records.append(ImageRecord(path, file_sha256(path), average_hash(path)))
        except Exception as exc:
            print(f"skip {path}: {exc}")
    return records


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def audit_overlap(source: Path, target: Path, out_csv: Path, threshold: int = 6) -> pd.DataFrame:
    print(f"Building records: {source}")
    source_records = build_image_records(source)
    print(f"Building records: {target}")
    target_records = build_image_records(target)

    exact = defaultdict(list)
    for rec in target_records:
        exact[rec.sha256].append(rec)

    rows = []
    for s in source_records:
        for t in exact.get(s.sha256, []):
            rows.append({
                "match_type": "exact_sha256",
                "distance": 0,
                "source_path": str(s.path),
                "target_path": str(t.path),
            })

    print(f"Near-duplicate scan: {len(source_records)} x {len(target_records)}")
    for s in source_records:
        for t in target_records:
            d = hamming(s.ahash, t.ahash)
            if d <= threshold and s.sha256 != t.sha256:
                rows.append({
                    "match_type": "near_ahash",
                    "distance": d,
                    "source_path": str(s.path),
                    "target_path": str(t.path),
                })

    df = pd.DataFrame(rows, columns=["match_type", "distance", "source_path", "target_path"])
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows -> {out_csv}")
    return df


def run_brisc_overlap_audit():
    if BRISC_ROOT is None:
        print("BRISC root not found; skipping overlap audit.")
        return
    target = BRISC_ROOT / "classification_task" / "test"
    audit_overlap(
        NICKPARVAR_ROOT / "Training",
        target,
        OUTPUT_ROOT / "brisc_train_overlap_audit.csv",
        threshold=6,
    )
    audit_overlap(
        NICKPARVAR_ROOT / "Testing",
        target,
        OUTPUT_ROOT / "brisc_test_overlap_audit.csv",
        threshold=6,
    )


# =============================================================================
# Experiment plan
# =============================================================================

all_summaries = []

if RUN_BRISC_OVERLAP_AUDIT:
    run_brisc_overlap_audit()

if RUN_FLOPS_AND_LATENCY_TABLE:
    run_flops_table()

main_seed42_summary = None
if RUN_MAIN_WICA_MULTI_SEED:
    for seed in SEEDS:
        summary = run_training_experiment(
            experiment="wica_m_gated_dwt_late_ca_main",
            seed=seed,
            build_model_fn=lambda: WICANetM(downsample="gated_dwt", ca_mode="late"),
            img_size=224,
            epochs=BASE_TRAINING["wica_epochs"],
            lr=BASE_TRAINING["lr"],
            weight_decay=BASE_TRAINING["weight_decay"],
            label_smoothing=BASE_TRAINING["label_smoothing"],
            m44=False,
        )
        all_summaries.append(summary)
        if seed == ABLATION_SEED:
            main_seed42_summary = summary

if RUN_CA_ABLATION:
    for ca_mode in ["none", "all"]:
        all_summaries.append(run_training_experiment(
            experiment=f"wica_m_ca_ablation_{ca_mode}",
            seed=ABLATION_SEED,
            build_model_fn=lambda ca_mode=ca_mode: WICANetM(downsample="gated_dwt", ca_mode=ca_mode),
            img_size=224,
            epochs=BASE_TRAINING["wica_epochs"],
            lr=BASE_TRAINING["lr"],
            weight_decay=BASE_TRAINING["weight_decay"],
            label_smoothing=BASE_TRAINING["label_smoothing"],
            m44=False,
        ))
    if main_seed42_summary is not None:
        late_alias = deepcopy(main_seed42_summary)
        late_alias["experiment"] = "wica_m_ca_ablation_late_reused_from_main_seed42"
        all_summaries.append(late_alias)

if RUN_DOWNSAMPLING_ABLATION:
    for downsample in ["maxpool", "strided_conv", "haar_concat"]:
        all_summaries.append(run_training_experiment(
            experiment=f"wica_m_downsample_ablation_{downsample}",
            seed=ABLATION_SEED,
            build_model_fn=lambda downsample=downsample: WICANetM(downsample=downsample, ca_mode="late"),
            img_size=224,
            epochs=BASE_TRAINING["wica_epochs"],
            lr=BASE_TRAINING["lr"],
            weight_decay=BASE_TRAINING["weight_decay"],
            label_smoothing=BASE_TRAINING["label_smoothing"],
            m44=False,
        ))
    if main_seed42_summary is not None:
        gated_alias = deepcopy(main_seed42_summary)
        gated_alias["experiment"] = "wica_m_downsample_ablation_gated_dwt_reused_from_main_seed42"
        all_summaries.append(gated_alias)

if RUN_M44_REPRODUCTION:
    all_summaries.append(run_training_experiment(
        experiment="m44_strict_reproduction",
        seed=ABLATION_SEED,
        build_model_fn=lambda: PaperM44CNN(num_classes=len(CLASS_NAMES), dropout=0.35),
        img_size=150,
        epochs=BASE_TRAINING["m44_epochs"],
        lr=BASE_TRAINING["m44_lr"],
        weight_decay=BASE_TRAINING["weight_decay"],
        label_smoothing=BASE_TRAINING["m44_label_smoothing"],
        m44=True,
    ))


# =============================================================================
# Aggregate report
# =============================================================================

if all_summaries:
    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(OUTPUT_ROOT / "aggregate_summary.csv", index=False)
    print("\nAggregate summary:")
    print(summary_df[[
        "experiment",
        "seed",
        "nickparvar_accuracy",
        "nickparvar_macro_f1",
        "brisc_accuracy",
        "brisc_macro_f1",
        "params_m",
        "best_epoch",
        "run_dir",
    ]])

    for exp_name, group in summary_df.groupby("experiment"):
        if len(group) >= 2:
            print(f"\n{exp_name} mean +/- std")
            for col in ["nickparvar_accuracy", "nickparvar_macro_f1", "brisc_accuracy", "brisc_macro_f1"]:
                vals = pd.to_numeric(group[col], errors="coerce").dropna()
                if len(vals):
                    print(f"  {col}: {vals.mean():.4f} +/- {vals.std():.4f}")

print(f"\nDone. Artifacts are in: {OUTPUT_ROOT}")
