"""Patch wica-net-m-br35h-binary.ipynb with three fixes:
  1. BR35HDataset subclass — whitelist only 'no'/'yes', ignore extra dirs
  2. LR 1e-3 → 2e-4, dropout 0.30 → 0.20
  3. Broken checkpoint path (removed bad CFG reference)
"""
import json, re
from pathlib import Path

nb_path = Path(__file__).parent / "wica-net-m-br35h-binary.ipynb"
nb = json.loads(nb_path.read_text())

def src(cell): return cell["source"]

# ── helpers ──────────────────────────────────────────────────────────────────
def patch_cell(cells, marker, new_source):
    """Replace source of first cell whose source contains `marker`."""
    for cell in cells:
        if marker in src(cell):
            cell["source"] = new_source
            return True
    raise RuntimeError(f"Marker not found: {marker!r}")

cells = nb["cells"]

# ── PATCH 1: config cell — fix ROOT path, LR, add OUTPUT_DIR ─────────────────
patch_cell(cells, "BR35H_ROOT = Path('/kaggle/input/brain-tumor-detection')",
"""# UPDATE THIS PATH if your Kaggle dataset attachment differs
BR35H_ROOT = Path('/kaggle/input/datasets/ahmedhamada0/brain-tumor-detection')

# Try common directory structures
for candidate in [
    BR35H_ROOT,
    Path('/kaggle/input/brain-tumor-detection'),
    Path('/kaggle/input/br35h-brain-tumor-detection'),
]:
    if (candidate / 'yes').exists() and (candidate / 'no').exists():
        BR35H_ROOT = candidate
        break
    if (candidate / 'Training' / 'yes').exists():
        BR35H_ROOT = candidate
        break

print(f'BR35H root: {BR35H_ROOT}')
print(f'Contents: {sorted(os.listdir(BR35H_ROOT)) if BR35H_ROOT.exists() else "NOT FOUND"}')

SEED       = 42
SIZE       = 224
CLASSES    = ['no', 'yes']
EPOCHS     = 75
LR         = 2e-4        # proven V3 setting (was 1e-3)
BATCH_SIZE = 64
OUTPUT_DIR = Path('/kaggle/working')

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True""")

# ── PATCH 2: dataset cell — replace ImageFolder with BR35HDataset ─────────────
patch_cell(cells, "BR35H may have a single folder",
"""TRAIN_TF = transforms.Compose([
    transforms.Resize((SIZE+16, SIZE+16)), transforms.RandomCrop(SIZE),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3),
])

# ── KEY FIX ──────────────────────────────────────────────────────────────────
# BR35H root contains extra dirs (Br35H-Mask-RCNN, pred) that ImageFolder
# would treat as classes → labels 2 & 3 → CUDA assert on a 2-class model.
# Subclass ImageFolder to whitelist ONLY 'no' (0) and 'yes' (1).
class BR35HDataset(datasets.ImageFolder):
    \"\"\"ImageFolder restricted to binary classes 'no' and 'yes' only.\"\"\"
    def find_classes(self, directory):
        classes = ['no', 'yes']
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx

has_split = (
    (BR35H_ROOT / 'Training').exists() and
    (BR35H_ROOT / 'Testing').exists()
)
if has_split:
    train_ds = BR35HDataset(str(BR35H_ROOT / 'Training'), transform=TRAIN_TF)
    test_ds  = BR35HDataset(str(BR35H_ROOT / 'Testing'),  transform=EVAL_TF)
else:
    full_ds = BR35HDataset(str(BR35H_ROOT), transform=TRAIN_TF)
    n_test  = int(len(full_ds) * 0.2)
    n_train = len(full_ds) - n_test
    train_idx, test_idx = random_split(
        range(len(full_ds)), [n_train, n_test],
        generator=torch.Generator().manual_seed(SEED)
    )
    class SubsetWithTransform(torch.utils.data.Dataset):
        def __init__(self, base_ds, indices, transform):
            self.base_ds   = base_ds
            self.indices   = list(indices)
            self.transform = transform
        def __len__(self):  return len(self.indices)
        def __getitem__(self, i):
            path, label = self.base_ds.samples[self.indices[i]]
            from PIL import Image
            return self.transform(Image.open(path).convert('RGB')), label
    train_ds = SubsetWithTransform(full_ds, train_idx, TRAIN_TF)
    test_ds  = SubsetWithTransform(full_ds, test_idx,  EVAL_TF)

# Sanity check — labels must be only {0, 1}
if hasattr(train_ds, 'targets'):
    bad = set(train_ds.targets) - {0, 1}
    assert not bad, f'Unexpected class indices: {bad}. Check BR35H_ROOT.'

print(f'Train: {len(train_ds)}, Test: {len(test_ds)}')
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                      num_workers=2, pin_memory=True)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=2, pin_memory=True)""")

# ── PATCH 3: model cell — dropout 0.30 → 0.20 ────────────────────────────────
for cell in cells:
    s = src(cell)
    if "nn.Dropout(0.30)" in s and "num_classes" in s:
        cell["source"] = s.replace("nn.Dropout(0.30)", "nn.Dropout(0.20)")
        break

# ── PATCH 4: training cell — fix broken checkpoint path ──────────────────────
for cell in cells:
    s = src(cell)
    if "CFG.get('output_root'" in s:
        cell["source"] = s.replace(
            "Path(CFG.get('output_root','/kaggle/working'))/'br35h_best.pt' if 'CFG' in dir() else '/kaggle/working/br35h_best.pt'",
            "OUTPUT_DIR / 'br35h_best.pt'"
        )
        break

nb_path.write_text(json.dumps(nb, indent=1))
print("✅  Notebook patched successfully.")
print("   Changes applied:")
print("   1. BR35HDataset — whitelists only 'no'/'yes' (fixes CUDA assert)")
print("   2. LR: 1e-3 → 2e-4, Dropout: 0.30 → 0.20")
print("   3. Checkpoint path: cleaned up (removed broken CFG reference)")
