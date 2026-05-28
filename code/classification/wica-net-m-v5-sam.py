"""
WICA-Net-M V5: SAM Optimizer (V3 base + SAM + rotation 10° + batch 32)

Copy your V3 notebook and apply these changes:
  1. Add SAM class (new cell after utilities)
  2. Change CFG (3 values)
  3. Change TRAIN_TF rotation
  4. Replace train_one_epoch (SAM two-step)
  5. Replace optimizer creation in train_and_evaluate

Everything else (model, metrics, export, inference) stays IDENTICAL to V3.
"""

# ============================================================
# CELL: Configuration — replace V3's config cell
# ============================================================

SEEDS = [42]
TARGET_EXPERIMENT = 'J_WICA_M_GatedDWT_DeepCA_BN_V5_SAM'

CFG = {
    'nickparvar_root': '/kaggle/input/datasets/masoudnickparvar/brain-tumor-mri-dataset',
    'brisc_root': '/kaggle/input/datasets/briscdataset/brisc2025/brisc2025',
    'output_root': '/kaggle/working/wica_v5',

    'img_size': 224,
    'classes': ['glioma', 'meningioma', 'notumor', 'pituitary'],
    'num_classes': 4,
    'batch_size': 32,          # V5: was 64 — noisier gradients help SAM explore
    'num_workers': 2,
    'pin_memory': True,

    'epochs': 100,
    'lr': 2e-4,
    'weight_decay': 1e-4,
    'label_smoothing': 0.05,
    'amp': True,
    'sam_rho': 0.05,           # V5: SAM neighborhood size

    'model': {
        'stem_channels': [32, 48],
        'stage_channels': [96, 160, 256, 384],
        'stage_blocks': [2, 2, 2, 1],      # same as V3
        'expansion': 2,
        'ca_reduction': 24,
        'dropout': 0.20,
        'head_hidden': 512,
    },
}


# ============================================================
# CELL: TRAIN_TF — change rotation from 15 to 10
# ============================================================

# In the dataset cell, replace TRAIN_TF with:
TRAIN_TF = transforms.Compose([
    transforms.Resize((SIZE + 16, SIZE + 16)),
    transforms.RandomCrop(SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),      # V5: was 15 — less aggressive for MRI
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


# ============================================================
# CELL: SAM Optimizer — NEW cell, add after utilities
# ============================================================

class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (Foret et al., ICLR 2021).
    Wraps any base optimizer. Finds flat minima that generalize better.
    """
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


# ============================================================
# CELL: Training loop — replace train_one_epoch
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler):
    """SAM training: two forward-backward passes per batch."""
    model.train()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

        # --- First forward-backward pass (find gradient at current point) ---
        with torch.cuda.amp.autocast(enabled=CFG['amp'] and DEVICE.type == 'cuda'):
            loss = criterion(model(x), y)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # --- Second forward-backward pass (compute gradient at perturbed point) ---
        with torch.cuda.amp.autocast(enabled=CFG['amp'] and DEVICE.type == 'cuda'):
            criterion(model(x), y).backward()
        optimizer.second_step(zero_grad=True)

        total_loss += loss.item() * x.size(0)
        total_n += x.size(0)
    return total_loss / total_n


# ============================================================
# CELL: train_and_evaluate — change optimizer creation only
# ============================================================

# In train_and_evaluate, replace these two lines:
#   optimizer = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
#   scaler    = torch.cuda.amp.GradScaler(enabled=CFG['amp'] and DEVICE.type == 'cuda')
#
# With:
#   optimizer = SAM(model.parameters(), torch.optim.AdamW,
#                   rho=CFG['sam_rho'], lr=CFG['lr'], weight_decay=CFG['weight_decay'])
#   scaler    = None  # SAM doesn't use GradScaler (disable AMP scaling)
#
# Also change the scheduler line to use the base optimizer:
#   scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer.base_optimizer, T_max=CFG['epochs'], eta_min=3e-6)
#
# And remove the scaler-related if/else in train_one_epoch (already done above).


# ============================================================
# FULL train_and_evaluate for easy copy-paste
# ============================================================

def train_and_evaluate(seed):
    set_seed(seed)
    run_dir = make_run_dir(TARGET_EXPERIMENT, seed)

    model     = WICANetM(CFG['model']).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])

    # V5: SAM wrapping AdamW
    optimizer = SAM(model.parameters(), torch.optim.AdamW,
                    rho=CFG['sam_rho'], lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer, T_max=CFG['epochs'], eta_min=3e-6
    )
    scaler = None  # SAM handles its own steps

    history    = defaultdict(list)
    best_score = -1.0
    best_epoch = 0
    best_path  = run_dir / 'checkpoints' / 'best.pt'

    print(f'\n{"="*64}')
    print(f'  {TARGET_EXPERIMENT}  |  seed {seed}  |  {CFG["epochs"]} epochs')
    print(f'  Params: {model.count_params():,}  ({model.count_params()/1e6:.3f}M)')
    print(f'  Optimizer: SAM(AdamW, rho={CFG["sam_rho"]})')
    print(f'  Batch size: {CFG["batch_size"]}')
    print(f'  Protocol: Nickparvar v1 paper-style/test-selected')
    print(f'{"="*64}')

    for epoch in range(1, CFG['epochs'] + 1):
        train_loss = train_one_epoch(model, train_dl, criterion, optimizer, scaler)
        val_prob, val_pred, val_label = run_inference(model, test_dl)
        val_metrics = compute_metrics(val_label, val_pred, val_prob)
        score = val_metrics['macro_f1']

        history['train_loss'].append(float(train_loss))
        history['val_macro_f1'].append(float(score))
        history['val_acc'].append(float(val_metrics['accuracy']))
        scheduler.step()

        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                        'best_val_macro_f1': best_score, 'seed': seed}, best_path)

        print(f'Epoch {epoch:03d}/{CFG["epochs"]:03d}  '
              f'loss={train_loss:.4f}  '
              f'test_select_acc={val_metrics["accuracy"]:.4f}  '
              f'test_select_macro_f1={score:.4f}  '
              f'best={best_score:.4f}  best_epoch={best_epoch}')

    # Load best checkpoint for final evaluation
    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])

    # Nickparvar test
    nick_prob, nick_pred, nick_label = run_inference(model, test_dl)
    nick_metrics = compute_metrics(nick_label, nick_pred, nick_prob)
    export_results(run_dir, 'nickparvar_test', nick_label, nick_pred, nick_prob, nick_metrics)

    # BRISC external
    brisc_metrics = {'accuracy': None, 'macro_f1': None, 'weighted_f1': None}
    if brisc_dl is not None:
        b_prob, b_pred, b_label = run_inference(model, brisc_dl)
        brisc_metrics = compute_metrics(b_label, b_pred, b_prob)
        export_results(run_dir, 'brisc_external', b_label, b_pred, b_prob, brisc_metrics)

    # Latency
    cpu_ms = measure_latency(model, torch.device('cpu'))
    gpu_ms = measure_latency(model, DEVICE) if DEVICE.type == 'cuda' else None

    save_training_curve(history, run_dir / 'plots' / 'training_curve.png')
    save_json(dict(history), run_dir / 'history.json')

    summary = {
        'experiment'           : TARGET_EXPERIMENT,
        'seed'                 : seed,
        'params'               : model.count_params(),
        'params_m'             : model.count_params() / 1e6,
        'best_epoch'           : best_epoch,
        'nickparvar_accuracy'  : nick_metrics['accuracy'],
        'nickparvar_macro_f1'  : nick_metrics['macro_f1'],
        'nickparvar_weighted_f1': nick_metrics['weighted_f1'],
        'brisc_accuracy'       : brisc_metrics['accuracy'],
        'brisc_macro_f1'       : brisc_metrics['macro_f1'],
        'cpu_ms_per_image'     : cpu_ms,
        'gpu_ms_per_image'     : gpu_ms,
        'run_dir'              : str(run_dir),
    }
    save_json(summary, run_dir / 'model_summary.json')

    print(f'\nSeed {seed} done.')
    print(f'  Nickparvar acc={nick_metrics["accuracy"]:.4f}  macro_f1={nick_metrics["macro_f1"]:.4f}  best_epoch={best_epoch}')
    if brisc_metrics['accuracy'] is not None:
        print(f'  BRISC acc={brisc_metrics["accuracy"]:.4f}  macro_f1={brisc_metrics["macro_f1"]:.4f}')

    return summary
