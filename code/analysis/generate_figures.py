"""WICA-Net figures — clean layout, architecturally accurate."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

C_STEM="#EDE7F6";C_STEM_EC="#512DA8"
C_DWT="#FFF8E1";C_DWT_EC="#F9A825"
C_ERB="#E3F2FD";C_ERB_EC="#1565C0"
C_CA="#E0F7FA";C_CA_EC="#00838F"
C_HEAD="#FCE4EC";C_HEAD_EC="#C62828"
C_GATE="#FFF3E0";C_GATE_EC="#E65100"
C_MUL="#E65100";C_MUL_EC="#BF360C";C_ADD="#2E7D32"
C_DARK="#1A237E";C_GREY="#37474F"  # darkened for legibility

def rbox(ax,cx,cy,w,h,fc,ec,lw=1.6,r=0.09,zo=3):
    ax.add_patch(FancyBboxPatch((cx-w/2+.02,cy-h/2-.02),w,h,
        boxstyle=f"round,pad=0,rounding_size={r}",fc="#00000015",ec="none",zorder=zo-1))
    ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,
        boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=zo))

def arr(ax,x0,y0,x1,y1,color=C_DARK,lw=1.6,ms=11,cs=None,ls="solid"):
    kw=dict(arrowstyle="-|>",color=color,lw=lw,mutation_scale=ms,linestyle=ls)
    if cs: kw["connectionstyle"]=cs
    ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=kw,zorder=7)

def txt(ax,x,y,s,fs=11,fw="normal",fc=C_DARK,ha="center",va="center",zo=8):
    ax.text(x,y,s,fontsize=fs,fontweight=fw,color=fc,
            ha=ha,va=va,zorder=zo,fontfamily="DejaVu Sans",clip_on=False)

def node(ax,cx,cy,r,fc,label,fs=12):
    ax.add_patch(mpatches.Circle((cx,cy),r,fc=fc,ec="white",lw=1.6,zorder=6))
    txt(ax,cx,cy,label,fs=fs,fw="bold",fc="white",zo=7)


# ── FIG 1 ──────────────────────────────────────────────────────────────────
def draw_tensor(ax, x, y, sp, dep, fc, ec, name="", sub="", res="", ca=False, fs_name=12, fs_sub=10):
    """Draw 3D feature-map cuboid (scaled for W_fig=14)."""
    dx = dep; dy = dep * 0.42
    ax.add_patch(plt.Polygon(
        [[x,y+sp],[x+sp,y+sp],[x+sp+dx,y+sp+dy],[x+dx,y+sp+dy]],
        fc=fc, ec=ec, zorder=9, lw=0.9))
    ax.add_patch(plt.Polygon(
        [[x+sp,y],[x+sp+dx,y+dy],[x+sp+dx,y+sp+dy],[x+sp,y+sp]],
        fc=fc, ec=ec, zorder=8, lw=0.9))
    ax.add_patch(plt.Rectangle((x,y), sp, sp, fc=fc, ec=ec, zorder=10, lw=1.0))

    cx = x + sp/2
    ty = y + sp + dy + 0.04  # Revert base gap
    if ca:
        badge_w = 1.30  # Fixed width so both stages have identical badges
        rbox(ax, cx, ty+0.13, badge_w, 0.25, C_CA_EC, "white", lw=0.9, r=0.04, zo=15)
        txt(ax, cx, ty+0.13, "Coord Attn", fs=10, fw="bold", fc="white", zo=20)
        ty += 0.38
    if sub:
        n_lines = sub.count("\n") + 1
        shift = 0.08 * (n_lines - 1)  # Shift up slightly for extra lines
        txt(ax, cx, ty + 0.11 + shift, sub, fs=fs_sub, fc=C_GREY)
        ty += 0.18 * n_lines + 0.10  # Added slightly more gap before title
    if name:
        txt(ax, cx, ty + 0.11, name, fs=fs_name, fw="bold")
    if res:
        txt(ax, cx, y-0.22, res, fs=fs_sub, fc=C_GREY)
    return sp + dx



def make_arch():
    # ── LNCS text width = 122 mm ≈ 4.80"  ─────────────────────────────────
    # Design at W_fig = 14" → scale = 14/4.80 = 2.92×  at print time
    # Fonts:  24 pt → 8.2 pt print  ✓ clear
    #         18 pt → 6.2 pt print  ✓ acceptable
    #         14 pt → 4.8 pt print  ~ borderline (used only for legend)
    W_fig = 14.0; H_fig = 3.60
    fig, ax = plt.subplots(figsize=(W_fig, H_fig))
    ax.set_xlim(0, W_fig); ax.set_ylim(0, H_fig)
    ax.axis("off"); fig.patch.set_facecolor("white")

    # ── Vertical anchors ───────────────────────────────────────────────────
    Y_B   = 0.90    # bottom of tallest tensor (Stem / Stage 1)
    Y_MID = Y_B + 0.50   # DWT box / arrow centreline

    # ── Module sizes (1 data-unit = 1 inch in W_fig=14 figure) ───────────
    MRI_W   = 0.82   # MRI image square width
    MRI_DEP = 0.02
    STEM_SP = 0.74; STEM_DEP = 0.09

    DWT_W = 0.68; DWT_H = 0.52   # wider so "Gated DWT" fits inside

    # (name, sub, res, sp, dep, fc, ec, coord_attn)
    stages = [
        ("Stage 1", "2 ERBs\n96 ch",  "112×112", 0.68, 0.20, C_ERB, C_ERB_EC, False),
        ("Stage 2", "2 ERBs\n160 ch", "56×56",   0.52, 0.28, C_ERB, C_ERB_EC, False),
        ("Stage 3", "2 ERBs\n256 ch", "28×28",   0.38, 0.36, C_CA,  C_CA_EC,  True),
        ("Stage 4", "1 ERB\n384 ch",  "14×14",   0.24, 0.44, C_CA,  C_CA_EC,  True),
    ]
    stage_ws = [sp + dep for _, _, _, sp, dep, *_ in stages]

    CLS_W = 1.30    # wider so "GAP+MaxPool" fits inside
    LBL_W = 1.20    # dots + longest label "Meningioma"

    # ── Auto-compute GAP to fill full W_fig ────────────────────────────────
    MARGIN = 0.14
    fixed_w = (MRI_W + MRI_DEP
               + STEM_SP + STEM_DEP
               + 4 * DWT_W + sum(stage_ws)
               + CLS_W + LBL_W)
    # 11 inter-element gaps (arrows)
    N_GAPS = 11
    GAP = (W_fig - 2 * MARGIN - fixed_w) / N_GAPS
    GAP = max(GAP, 0.18)

    x = MARGIN

    # ── MRI Input (centred on Y_MID) ────────────────────────────────────────
    mri_bot = Y_MID - MRI_W / 2   # bottom so MRI square is centred on arrow line
    try:
        img = plt.imread(OUT / "gradcam_glioma.png")
        mri = img[55:774, 30:730]
        ax.imshow(mri, extent=[x, x+MRI_W, mri_bot, mri_bot+MRI_W],
                  zorder=11, aspect="auto")
        ax.add_patch(plt.Rectangle((x, mri_bot), MRI_W, MRI_W,
                                   fill=False, ec=C_STEM_EC, zorder=12, lw=1.4))
    except Exception:
        draw_tensor(ax, x, mri_bot, MRI_W, MRI_DEP, C_STEM, C_STEM_EC)
    mri_cx = x + MRI_W / 2
    txt(ax, mri_cx, mri_bot - 0.18, "MRI Input", fs=11, fw="bold")
    txt(ax, mri_cx, mri_bot - 0.36, "224×224×3", fs=10, fc=C_GREY)
    x += MRI_W + MRI_DEP + GAP

    # ── Stem (centred on Y_MID) ────────────────────────────────────────────
    arr(ax, x - GAP + 0.04, Y_MID, x - 0.05, Y_MID)
    draw_tensor(ax, x, Y_MID - STEM_SP / 2, STEM_SP, STEM_DEP, C_STEM, C_STEM_EC,
                name="Stem", sub="Conv3×3×2\n3→48ch", res="224×224")
    x += STEM_SP + STEM_DEP + GAP

    # ── 4 × (Gated DWT → Stage tensor) ────────────────────────────────────
    for sname, ssub, sres, sp, dep, fc, ec, ca in stages:
        arr(ax, x - GAP + 0.04, Y_MID, x - 0.05, Y_MID)
        dwt_cx = x + DWT_W / 2
        rbox(ax, dwt_cx, Y_MID, DWT_W, DWT_H, C_DWT, C_DWT_EC, r=0.07, lw=1.5)
        txt(ax, dwt_cx, Y_MID + 0.12, "Gated", fs=11, fw="bold", fc="#5D4037")
        txt(ax, dwt_cx, Y_MID - 0.13, "DWT",   fs=11, fw="bold", fc="#5D4037")
        x += DWT_W + GAP
        arr(ax, x - GAP + 0.04, Y_MID, x - 0.05, Y_MID)
        s_y = Y_MID - sp / 2
        draw_tensor(ax, x, s_y, sp, dep, fc, ec,
                    name=sname, sub=ssub, res=sres, ca=ca)
        x += sp + dep + GAP

    # ── Classifier ─────────────────────────────────────────────────────────
    arr(ax, x - GAP + 0.04, Y_MID, x - 0.05, Y_MID)
    cls_cx = x + CLS_W / 2
    rbox(ax, cls_cx, Y_MID, CLS_W, 0.76, C_HEAD, C_HEAD_EC, lw=1.8)
    txt(ax, cls_cx, Y_MID + 0.22, "Classifier",  fs=12, fw="bold")
    txt(ax, cls_cx, Y_MID + 0.02, "GAP+MaxPool", fs=10)
    txt(ax, cls_cx, Y_MID - 0.20, "FC 512→4",    fs=10, fc=C_GREY)
    x += CLS_W + GAP

    # ── Output class labels ────────────────────────────────────────────────
    arr(ax, x - GAP + 0.04, Y_MID, x - 0.03, Y_MID)
    dot_x = x + 0.09
    for ci, (cl, cc) in enumerate([("Glioma",     "#EF5350"),
                                    ("Meningioma", "#FFA726"),
                                    ("No Tumor",   "#66BB6A"),
                                    ("Pituitary",  "#AB47BC")]):
        cy = Y_MID + 0.32 - ci * 0.22
        ax.add_patch(mpatches.Circle((dot_x, cy), 0.075,
                                     fc=cc, ec="white", lw=0.9,
                                     zorder=10, clip_on=False))
        ax.text(dot_x + 0.16, cy, cl,
                fontsize=10, fontweight="bold", color=C_DARK,
                ha="left", va="center", fontfamily="DejaVu Sans",
                zorder=10, clip_on=False)

    leg = [(C_STEM, C_STEM_EC, "MRI / Feature Tensor"),
           (C_DWT,  C_DWT_EC,  "Gated Haar DWT"),
           (C_ERB,  C_ERB_EC,  "Efficient Residual"),
           (C_CA,   C_CA_EC,   "Residual + Coord Attn"),
           (C_HEAD, C_HEAD_EC, "Classifier Head")]
    lx = 0.14; step = (W_fig - 0.28) / len(leg)
    for fc2, ec2, lb in leg:
        rbox(ax, lx + 0.14, 0.20, 0.28, 0.24, fc2, ec2, lw=1.0, r=0.05, zo=3)
        txt(ax, lx + 0.34, 0.20, lb, fs=11, ha="left")
        lx += step

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"architecture.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print("✅  architecture saved")

# ── FIG 2 ──────────────────────────────────────────────────────────────────
def make_dwt():
    W, H = 20.0, 6.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off"); fig.patch.set_facecolor("white")

    SR = 0.25
    Y_LL   = 5.10
    Y_MID  = 3.30
    Y_GATE = 1.30

    X_IN   = 1.00
    X_SPLIT= 3.80
    X_T1   = 6.20
    X_T2   = 10.20
    X_MUL  = 12.20
    X_T3   = 14.00
    X_ADD  = 15.80
    X_OUT  = 18.20

    # 1. Input Tensor
    draw_tensor(ax, X_IN, Y_MID-0.3, 0.6, 0.6, "#EDE7F6", "#5E35B1", "Input", "H×W×C", fs_name=15, fs_sub=12)

    # 2. Haar DWT Arrow -> Split point
    X_HAAR_START = X_IN + 1.4
    arr(ax, X_HAAR_START, Y_MID, X_SPLIT, Y_MID)
    txt(ax, (X_HAAR_START + X_SPLIT)/2, Y_MID+0.35, "Haar DWT", fs=16, fw="bold", fc="#5D4037")

    # Split arrows
    arr(ax, X_SPLIT, Y_MID, X_T1-0.2, Y_LL, cs="arc3,rad=-0.1")
    arr(ax, X_SPLIT, Y_MID, X_T1-0.2, Y_MID)
    arr(ax, X_SPLIT, Y_MID, X_T2-0.2, Y_GATE, color=C_GREY, ls="dashed", cs="arc3,rad=0.18")

    txt(ax, X_SPLIT+0.7, Y_LL-0.4, "LL Path", fs=14, fw="bold", fc=C_ERB_EC)
    txt(ax, X_SPLIT+1.0, Y_MID+0.25, "HF Path", fs=14, fw="bold", fc=C_ERB_EC)
    txt(ax, X_SPLIT+2.8, Y_GATE-0.3, "Adaptive Gate", fs=16, fw="bold", fc="#BF360C")
    txt(ax, X_SPLIT+1.2, Y_GATE+1.4, "[LL; HF]", fs=14, fw="bold", fc=C_GREY)

    # 3. T1 Tensors (After Haar DWT)
    draw_tensor(ax, X_T1, Y_LL-0.2, 0.4, 0.3, C_DWT, C_DWT_EC, "LL Tensor", "H/2×W/2×C", fs_name=15, fs_sub=12)
    draw_tensor(ax, X_T1, Y_MID-0.2, 0.4, 0.9, C_DWT, C_DWT_EC, "HF Tensor", "H/2×W/2×3C", fs_name=15, fs_sub=12)

    # 4. Projections Arrows
    arr(ax, X_T1+0.7, Y_LL, X_T2-0.2, Y_LL)
    txt(ax, (X_T1+0.7 + X_T2)/2, Y_LL+0.35, "1×1 / DW Proj", fs=15, fw="bold", fc=C_ERB_EC)

    arr(ax, X_T1+1.3, Y_MID, X_T2-0.2, Y_MID)
    txt(ax, (X_T1+1.3 + X_T2)/2, Y_MID+0.35, "1×1 / DW Proj", fs=15, fw="bold", fc=C_ERB_EC)

    # 5. T2 Tensors (After Projections & Gate)
    draw_tensor(ax, X_T2, Y_LL-0.2, 0.4, 0.6, C_ERB, C_ERB_EC, "LL Proj", "Tensor", fs_name=15, fs_sub=12)
    draw_tensor(ax, X_T2, Y_MID-0.2, 0.4, 0.6, C_ERB, C_ERB_EC, "HF Proj", "Tensor", fs_name=15, fs_sub=12)
    draw_tensor(ax, X_T2, Y_GATE-0.05, 0.4, 0.1, C_GATE, C_GATE_EC, "Gate Map", "g, α", fs_name=15, fs_sub=12)

    # 6. Multiplier
    node(ax, X_MUL, Y_MID, SR, C_MUL, "⊙", fs=18)
    arr(ax, X_T2+1.0, Y_MID, X_MUL-SR, Y_MID)
    arr(ax, X_T2+0.6, Y_GATE+0.1, X_MUL, Y_MID-SR*1.2, color=C_GATE_EC, lw=1.6, ms=10, cs="arc3,rad=-0.1")

    # 7. T3 Tensor (Gated HF)
    arr(ax, X_MUL+SR, Y_MID, X_T3-0.2, Y_MID)
    draw_tensor(ax, X_T3, Y_MID-0.2, 0.4, 0.6, C_MUL, C_MUL_EC, "Gated HF", "Tensor", fs_name=15, fs_sub=12)

    # 8. Adder
    node(ax, X_ADD, Y_MID, SR, C_ADD, "+", fs=22)
    arr(ax, X_T3+1.0, Y_MID, X_ADD-SR, Y_MID)
    arr(ax, X_T2+1.0, Y_LL, X_ADD, Y_MID+SR*1.2, color=C_ERB_EC, lw=1.8, ms=12, cs="arc3,rad=0.0")

    # 9. BN+SiLU Arrow -> Output Tensor
    X_BN = (X_ADD+SR + X_OUT)/2
    arr(ax, X_ADD+SR, Y_MID, X_OUT-0.2, Y_MID)
    txt(ax, X_BN, Y_MID+0.35, "BN + SiLU", fs=16, fw="bold", fc="#4A148C")

    draw_tensor(ax, X_OUT, Y_MID-0.2, 0.4, 0.6, "#F3E5F5", "#6A1B9A", "Output", "H/2×W/2×C", fs_name=15, fs_sub=12)


    for ext in ("pdf","png"):
        fig.savefig(OUT/f"gated_dwt.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("✅  gated_dwt saved")


# ── FIG 3 ──────────────────────────────────────────────────────────────────
def make_acc_params():
    """Accuracy vs Parameters plot — top conference standard."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    
    # Configure publication-grade LaTeX serif fonts
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'Times'] + plt.rcParams['font.serif']
    plt.rcParams['text.usetex'] = False

    W, H = 7.0, 5.2
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Data from experimental results — honest protocol (dedup-aware split,
    # val_macro_f1-selected checkpoint, single test touch, 100-epoch budget), three-seed
    # mean (seeds 0, 42, 123) for every model including M44. ConvNeXt-T omitted as a size
    # outlier (28.59M params); see paper text. M44's mean (90.29%) carries an unusually
    # large std (2.42pp, ~20x every other model's) driven by a single divergent seed;
    # see paper text for the seed-instability discussion — not shown as an error bar here.
    # (Model Name, Params (M), Accuracy (%), Pretrained, OffsetX, OffsetY, ha, va, rotation, fontsize)
    data = [
        ("WICA-Net", 2.47, 95.42, False, -0.5, 0.32,  "right", "center", 0, 12),
        ("EfficientNet-B0",   4.01,  95.60, True,  0.9, 0.20, "left",   "center", 0, 11),
        ("DenseNet-121",      6.96,  95.52, True,  0.8, -0.05, "left",   "center", 0, 11),
        ("ResNet-50",         23.52, 95.48, True,  1.0, -0.20, "left", "center", 0, 11),
        ("MobileNetV3-S",     1.52,  95.23, True,  1.6, -0.35, "right", "center", 0, 11),
        ("MobileNetV3-L",     4.21,  95.23, True,  0.9, 0.0, "left",   "center", 0, 11),
        ("M44",               1.81,  90.29, False, 1.2, 0.0,  "left",   "center", 0, 11),
    ]

    # Plot Baselines
    for name, params, acc, pre, ox, oy, ha, va, rot, fs in data:
        if name.startswith("WICA-Net"): continue
        color = "#1565C0" if pre else "#757575"
        marker = "o" if pre else "^"

        ax.scatter(params, acc, s=140, c=color, marker=marker, edgecolors="white", lw=1.2, zorder=5, alpha=0.9)
        ax.text(params + ox, acc + oy, name, fontsize=fs, fontweight="bold", color="#37474F", ha=ha, va=va,
                rotation=rot, rotation_mode="anchor")

    # Highlight OURS
    name, params, acc, pre, ox, oy, ha, va, rot, fs = data[0]
    ax.scatter(params, acc, s=380, c="#C62828", marker="*", edgecolors="#FFEB3B", lw=1.5, zorder=10, label="WICA-Net")
    ax.text(params + ox, acc + oy, name, fontsize=fs, fontweight="bold", color="#C62828", ha=ha, va=va)

    # Styling
    ax.set_xlabel("Trainable Parameters (Millions)", fontsize=20, fontweight="bold", labelpad=10)
    ax.set_ylabel("Classification Accuracy (%)", fontsize=20, fontweight="bold", labelpad=10)
    ax.set_title("Accuracy vs. Trainable Parameters", fontsize=22, fontweight="bold", pad=20)
    
    ax.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.tick_params(axis="both", labelsize=16)
    
    # Custom Legend
    legend_elements = [
        Line2D([0], [0], marker="*", color="white", markerfacecolor="#C62828", markeredgecolor="#FFEB3B", markersize=14, label="WICA-Net"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor="#1565C0", markeredgecolor="white", markersize=10, label="ImageNet Pretrained"),
        Line2D([0], [0], marker="^", color="white", markerfacecolor="#757575", markeredgecolor="white", markersize=10, label="From Scratch"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=12, frameon=True, fancybox=True, shadow=True)

    # Set axis limits for better focus and whitespace
    # y-floor lowered from 91 to fit M44's updated 3-seed mean (90.29%, was 92.12% single-seed)
    ax.set_xlim(-5, 35)
    ax.set_ylim(89.5, 97)

    for ext in ("pdf","png"):
        fig.savefig(OUT/f"accuracy_vs_params.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print("✅  accuracy_vs_params saved")


# ── BRISC Comparison ───────────────────────────────────────────────────────
def make_brisc_comparison():
    """Horizontal bar chart: supervised vs no-fine-tuning BRISC accuracy."""
    import matplotlib.pyplot as plt
    import numpy as np

    # Configure publication-grade LaTeX serif fonts
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'Times'] + plt.rcParams['font.serif']
    plt.rcParams['text.usetex'] = False

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # (label, acc, err, color, y_pos)
    # Protocol is embedded in the Y-axis label.
    entries = [
        ("MobileViTV2-100 (Supervised)",  98.88, "#2B5C8F", 2.0),
        ("ResNet-18 (Supervised)",         98.72, "#2B5C8F", 1.0),
        ("EfficientNet-B0 (Supervised)",   98.72, "#2B5C8F", 0.0),
        ("WICA-Net-M strict (No fine-tuning)", 96.40, "#C62828", 5.0),
        ("DenseWolf-K (No fine-tuning)",  93.30, "#78909C", 4.0),
    ]

    y_pos  = [e[3] for e in entries]
    names  = [e[0] for e in entries]
    vals   = [e[1] for e in entries]
    colors = [e[2] for e in entries]

    # Plot clean horizontal bars without error caps (removes all black dashes)
    bars = ax.barh(y_pos, vals, height=0.55, color=colors, alpha=0.90,
                   edgecolor="white", linewidth=0.5, zorder=3)

    # Print data values next to each bar with larger, bold, highly readable font
    for val, y_p, col in zip(vals, y_pos, colors):
        label = f"{val:.2f}%"
        ax.text(val + 0.25, y_p, label, va="center", ha="left",
                fontsize=18, fontweight="bold", color=col)

    # Clean, subtle divider between supervised and no-fine-tuning groups
    ax.axhline(3.0, color="#CBD5E1", linewidth=1.2, linestyle="--", zorder=1)

    # Format Axes with significantly larger fonts for publication legibility
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=16, fontweight="bold", color="#2C3E50")
    ax.set_xlabel("BRISC 2025 Accuracy (%)", fontsize=20, fontweight="bold", labelpad=10)
    
    ax.set_xlim(89, 102)
    ax.set_ylim(-0.6, 5.8)
    
    ax.set_title("BRISC 2025 Public Benchmark", fontsize=22, fontweight="bold", pad=16)
    
    # Hide top and right spines
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    
    # Subtle horizontal grid lines for ease of reading
    ax.grid(axis="x", color="#F1F5F9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=16)

    fig.tight_layout(pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"brisc_comparison.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✅  brisc_comparison saved")


# ── FIG 6: Multi-Dataset Performance ──────────────────────────────────────────
def make_multi_dataset():
    """Five-benchmark horizontal bar chart tuned for full-width paper rendering."""

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'Times'] + plt.rcParams['font.serif']
    plt.rcParams['text.usetex'] = False

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # (label, mean, std_or_None, color, descriptor)
    benchmarks = [
        ("Nickparvar V1",   99.42, 0.16, "#8A95A5", "standard"),
        ("Nickparvar V2",   96.00, 0.22, "#2B5C8F", "clean"),
        ("BRISC 2025",      97.30, 0.35, "#2E7D32", "public"),
        ("BraTS Africa",    87.19, None, "#6A1B9A", "Dice x100"),
        ("BR35H",           99.00, None, "#C62828", "binary"),
    ]

    y = np.arange(len(benchmarks))[::-1]
    means = [b[1] for b in benchmarks]
    errs = [b[2] for b in benchmarks]
    colors = [b[3] for b in benchmarks]
    labels = [f"{b[0]}\n{b[4]}" for b in benchmarks]

    bars = ax.barh(y, means, height=0.58, color=colors, alpha=0.9,
                   edgecolor="white", linewidth=0.6, zorder=3)

    for yi, bar, mean, err, color in zip(y, bars, means, errs, colors):
        val_str = f"{mean:.2f}%"
        if err is not None:
            val_str += f" ± {err:.2f}"
        ax.text(mean + 0.30, yi, val_str, va="center", ha="left",
                fontsize=12.5, fontweight="bold", color=color)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.4, fontweight="bold", color="#1F2937")
    ax.set_xlabel("Performance (%)", fontsize=13.0, fontweight="bold", labelpad=6)
    ax.set_xlim(84, 101.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.grid(axis="x", color="#EEF2F7", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=11.0)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.35)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"multi_dataset_performance.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✅  multi_dataset_performance saved")


def make_seed_variance():
    """Per-seed accuracy spread across benchmarks (Okabe-Ito colorblind-safe palette).
    Shows the actual seed 0/42/123 values, not just the aggregated std, per the
    show-individual-points-not-just-summary-statistics principle."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'Times'] + plt.rcParams['font.serif']
    plt.rcParams['text.usetex'] = False

    # seed -> (value, marker, color); colors are Okabe-Ito (colorblind-safe)
    SEED_COLORS = {0: "#0072B2", 42: "#E69F00", 123: "#009E73"}
    SEED_MARKERS = {0: "o", 42: "s", 123: "^"}

    # (label, per-seed values, is_brisc, mean, std) -- mean/std are the values already
    # cited throughout main_diagnostics.tex (sample std, ddof=1, for V1/BRISC; ddof=0
    # for V2 honest-protocol, matching the exact figures each was originally reported
    # with) -- hardcoded here rather than recomputed so this figure can never drift
    # out of sync with the prose numbers even if the ddof convention differs upstream.
    panels = [
        ("Nickparvar V1\n(Standard)", {0: 99.47, 42: 99.24, 123: 99.54}, False, 99.42, 0.16),
        ("Nickparvar V2\n(Honest protocol, 100ep)", {0: 95.25, 42: 95.50, 123: 95.50}, False, 95.42, 0.12),
        ("BRISC 2025\n(No fine-tuning, 100ep)", {0: 98.30, 42: 97.60, 123: 96.90}, True, 97.60, 0.70),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4))
    fig.patch.set_facecolor("white")

    for ax, (label, seed_vals, is_brisc, mean, std) in zip(axes, panels):

        # individual seed points, horizontally dodged so overlapping values are visible
        order = sorted(seed_vals.keys())
        jitter = {0: -0.16, 42: 0.0, 123: 0.16}
        for seed in order:
            v = seed_vals[seed]
            ax.scatter(jitter[seed], v, s=70, color=SEED_COLORS[seed], marker=SEED_MARKERS[seed],
                       edgecolor="white", linewidth=0.8, zorder=5,
                       label=f"seed {seed}" if ax is axes[0] else None)

        # mean +/- std as a black error bar behind the points
        ax.errorbar(0.0, mean, yerr=std, fmt="_", color="#2C3E50", markersize=22,
                    markeredgewidth=2.2, elinewidth=1.6, capsize=5, capthick=1.6, zorder=4)

        pad = max(std * 3.2, 0.28)
        ax.set_ylim(mean - pad, mean + pad)
        ax.set_xlim(-0.45, 0.45)
        ax.set_xticks([])
        ax.set_facecolor("white")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.grid(axis="y", color="#F1F5F9", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=10)

        ax.set_title(label, fontsize=11.5, fontweight="bold", color="#2C3E50", pad=8)
        ax.text(0.0, mean + pad * 0.82, f"±{std:.2f}%", ha="center", va="top",
                fontsize=11, fontweight="bold", color="#2C3E50")

    axes[0].set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold", labelpad=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(pad=0.7)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"seed_variance.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✅  seed_variance saved")


if __name__ == "__main__":
    make_arch()
    make_dwt()
    make_acc_params()
    make_brisc_comparison()
    make_multi_dataset()
    make_seed_variance()
    print("All figures →", OUT)
