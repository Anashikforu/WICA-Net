import json

with open('wica-net-seg-brats-africa.ipynb', 'r') as f:
    nb = json.load(f)

# Update Title
nb['cells'][0]['source'] = [
    "# WICA-Net-Seg: 3D Brain Tumor Segmentation on BraTS 2021\n",
    "\n",
    "**Architecture:** WICA-Net-M encoder adapted to 3D + U-Net decoder\n",
    "\n",
    "**Core ideas carried over:**\n",
    "- Gated Haar DWT downsampling → extended to 3D (LLL + 7 HF subbands)\n",
    "- Depthwise-separable residual blocks → Conv3d\n",
    "- Coordinate Attention → 3D pooling along D, H, W axes\n",
    "- Hierarchical 4-stage encoder with skip connections to decoder\n",
    "\n",
    "**What changes:**\n",
    "- Input: 4 MRI modalities (T1, T1ce, T2, FLAIR)\n",
    "- Output: 4-class voxel mask (background, NETC, edema, ET)\n",
    "- Training: patch-based (128³ crops, using 96³ by default here for speed)\n",
    "- Loss: Focal Tversky + CrossEntropy\n",
    "\n",
    "**Dataset:** BraTS 2021 Task 1 — ~1250 training patients, globally standard benchmark"
]

# Update Config
for i, cell in enumerate(nb['cells']):
    if "CFG =" in "".join(cell.get('source', [])):
        source = "".join(cell['source'])
        source = source.replace("'/kaggle/input/datasets/shahriyarhasib/brats-africa-dataset'", "'/kaggle/input/brats2021-task1/BraTS2021_Training_Data'")
        source = source.replace("'modalities'   : ['t1n', 't1c', 't2w', 't2f']", "'modalities'   : ['t1', 't1ce', 't2', 'flair']")
        # Insert subset_fraction
        source = source.replace("'val_fraction' : 0.2,", "'val_fraction' : 0.2,\n    'subset_fraction': 0.25,  # Use only 25% of the 1250 patients for faster iteration")
        nb['cells'][i]['source'] = [source]
        
    if "DATA_ROOT =" in "".join(cell.get('source', [])):
        source = "".join(cell['source'])
        source = source.replace("seg_files = sorted(DATA_ROOT.rglob('*-seg.nii'))", "seg_files = sorted(DATA_ROOT.rglob('*seg.nii.gz'))")
        source = source.replace("patient_id  = seg_path.stem.replace('-seg', '')", "patient_id  = seg_path.name.replace('_seg.nii.gz', '')")
        source = source.replace("p = patient_dir / f'{patient_id}-{mod}.nii'", "p = patient_dir / f'{patient_id}_{mod}.nii.gz'")
        nb['cells'][i]['source'] = [source]
        
    if "def load_volume(patient):" in "".join(cell.get('source', [])):
        source = "".join(cell['source'])
        # Add label remapping
        remap_code = "    label[label == 4] = 3\n    return image, label"
        source = source.replace("    return image, label", remap_code)
        # Apply subset fraction
        subset_code = """
# Train / val split
set_seed(CFG['seed'])
shuffled = patients.copy()
random.shuffle(shuffled)
subset_size = max(1, int(len(shuffled) * CFG.get('subset_fraction', 1.0)))
print(f'Using subset of {subset_size} patients out of {len(shuffled)}')
shuffled = shuffled[:subset_size]

n_val     = max(1, int(len(shuffled) * CFG['val_fraction']))
"""
        source = source.replace("""# Train / val split
set_seed(CFG['seed'])
shuffled = patients.copy()
random.shuffle(shuffled)
n_val     = max(1, int(len(shuffled) * CFG['val_fraction']))""", subset_code)
        nb['cells'][i]['source'] = [source]
        
    if "summary = {" in "".join(cell.get('source', [])):
        source = "".join(cell['source'])
        source = source.replace("'WICANetSeg_BraTSAfrica'", "'WICANetSeg_BraTS2021'")
        nb['cells'][i]['source'] = [source]

with open('wica-net-seg-brats-2021.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
