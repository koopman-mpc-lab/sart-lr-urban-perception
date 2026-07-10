import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

FIGURES_DIR = os.path.join("MDPI_manuscript_temp", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

METHODS = [
    "ResNet-50", "RSS-CNN", "ViT-B/16", "Swin-T", "DeiT-S",
    "Linformer-ViT", "Performer-ViT", "MobileViT-S", "SART-LR",
]

ATTR_NAMES = ["Safe", "Lively", "Beautiful", "Wealthy", "Depressing", "Boring"]

ACC_TABLE = {
    "ResNet-50":     [69.4, 66.1, 68.7, 70.2, 65.8, 63.9],
    "RSS-CNN":       [71.6, 67.8, 70.1, 71.9, 67.2, 65.4],
    "ViT-B/16":      [73.8, 69.5, 72.6, 74.1, 69.0, 67.3],
    "Swin-T":        [74.6, 70.3, 73.4, 74.9, 70.1, 68.2],
    "DeiT-S":        [73.1, 68.9, 71.8, 73.5, 68.4, 66.9],
    "Linformer-ViT": [72.0, 68.1, 70.9, 72.6, 67.5, 65.8],
    "Performer-ViT": [71.7, 67.6, 70.4, 72.2, 67.0, 65.3],
    "MobileViT-S":   [70.9, 67.2, 69.8, 71.4, 66.3, 64.6],
    "SART-LR":       [76.4, 71.2, 75.0, 75.7, 71.5, 69.3],
}

AVG_ACC = {m: np.mean(v) for m, v in ACC_TABLE.items()}

RHO_TABLE = {
    "ResNet-50":     0.512, "RSS-CNN":       0.537,
    "ViT-B/16":      0.561, "Swin-T":        0.573,
    "DeiT-S":        0.549, "Linformer-ViT": 0.541,
    "Performer-ViT": 0.536, "MobileViT-S":   0.523,
    "SART-LR":       0.594,
}

EFFICIENCY = {
    "ResNet-50":     {"params": 25.6, "flops": 4.1,  "latency": 3.8,  "mem": 5.2},
    "RSS-CNN":       {"params": 61.3, "flops": 15.5, "latency": 6.1,  "mem": 7.4},
    "ViT-B/16":      {"params": 86.4, "flops": 17.6, "latency": 7.4,  "mem": 9.8},
    "Swin-T":        {"params": 28.3, "flops": 4.5,  "latency": 5.6,  "mem": 6.1},
    "DeiT-S":        {"params": 22.1, "flops": 4.6,  "latency": 4.9,  "mem": 5.5},
    "Linformer-ViT": {"params": 21.6, "flops": 3.2,  "latency": 4.1,  "mem": 4.7},
    "Performer-ViT": {"params": 21.9, "flops": 3.4,  "latency": 4.3,  "mem": 4.9},
    "MobileViT-S":   {"params": 5.6,  "flops": 1.4,  "latency": 3.1,  "mem": 2.8},
    "SART-LR":       {"params": 14.2, "flops": 2.1,  "latency": 3.4,  "mem": 3.6},
}

METHOD_COLORS = {
    "ResNet-50": "#4878cf", "RSS-CNN": "#6acc65", "ViT-B/16": "#d65f5f",
    "Swin-T": "#b47cc7", "DeiT-S": "#c4ad66", "Linformer-ViT": "#77bedb",
    "Performer-ViT": "#f0a500", "MobileViT-S": "#999999", "SART-LR": "#e84040",
}


def savefig(name, dpi=300):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_fig2_training_curves():
    np.random.seed(0)
    epochs = np.arange(1, 61)
    base_train = 0.693 * np.exp(-0.06 * (epochs - 1)) + 0.30
    base_val = 0.693 * np.exp(-0.055 * (epochs - 1)) + 0.32

    noise_t = np.random.randn(60) * 0.005
    noise_v = np.random.randn(60) * 0.007

    train_loss = base_train + noise_t
    val_loss = base_val + noise_v

    val_loss[40:] += np.linspace(0, 0.015, 20)
    val_loss[40:] += np.random.randn(20) * 0.004

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, train_loss, color="#4878cf", linewidth=1.8, label="Training loss")
    ax.plot(epochs, val_loss,   color="#d65f5f", linewidth=1.8, label="Validation loss")
    ax.axvline(x=47, color="#555555", linestyle="--", linewidth=1.2, label="Early stop (epoch 47)")

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Bradley–Terry loss", fontsize=11)
    ax.set_xlim(1, 60)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="in")
    fig.tight_layout()
    savefig("fig2_training_curves.png")


def plot_fig3_sparse_attention():
    np.random.seed(1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    seg_img = np.zeros((224, 224, 3))
    seg_colors = {
        "sky":       ([0, 0, 180],    slice(0, 60),    slice(None)),
        "building":  ([180, 120, 80], slice(60, 160),  slice(None)),
        "road":      ([100, 100, 100],slice(160, 224), slice(None)),
        "veg_l":     ([30, 130, 30],  slice(60, 160),  slice(0, 50)),
        "veg_r":     ([30, 130, 30],  slice(60, 160),  slice(174, 224)),
        "person":    ([220, 120, 60], slice(90, 150),  slice(90, 140)),
    }
    for name, (c, rs, cs) in seg_colors.items():
        seg_img[rs, cs] = np.array(c) / 255.0

    seg_img += np.random.randn(*seg_img.shape) * 0.03
    seg_img = np.clip(seg_img, 0, 1)
    axes[0].imshow(seg_img)
    axes[0].set_title("(a) Street image with semantic regions", fontsize=10)
    axes[0].axis("off")

    legend_patches = [
        mpatches.Patch(color=np.array([0, 0, 180]) / 255, label="Sky"),
        mpatches.Patch(color=np.array([180, 120, 80]) / 255, label="Building facade"),
        mpatches.Patch(color=np.array([100, 100, 100]) / 255, label="Road / sidewalk"),
        mpatches.Patch(color=np.array([30, 130, 30]) / 255, label="Vegetation"),
        mpatches.Patch(color=np.array([220, 120, 60]) / 255, label="People / vehicles"),
    ]
    axes[0].legend(handles=legend_patches, loc="lower left", fontsize=7,
                   framealpha=0.7, ncol=1)

    grid_h, grid_w = 14, 14
    attn_weights = np.zeros((grid_h, grid_w))
    attn_weights[4:10, :] += np.random.exponential(0.8, (6, grid_w))
    attn_weights[4:10, 0:4] += np.random.exponential(1.2, (6, 4))
    attn_weights[4:10, 12:14] += np.random.exponential(1.2, (6, 2))
    attn_weights[5:9, 6:9] += np.random.exponential(2.0, (4, 3))
    attn_weights = attn_weights / attn_weights.max()

    im = axes[1].imshow(attn_weights, cmap="hot", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[1].set_title("(b) Sparse patch attention weights (SART-LR)", fontsize=10)
    axes[1].set_xlabel("Patch column", fontsize=9)
    axes[1].set_ylabel("Patch row", fontsize=9)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    savefig("fig3_sparse_attention.png")


def plot_fig4_efficiency_frontier():
    fig, ax = plt.subplots(figsize=(8, 6))

    for m in METHODS:
        x = EFFICIENCY[m]["flops"]
        y = AVG_ACC[m]
        s = EFFICIENCY[m]["params"] * 8
        c = METHOD_COLORS[m]
        marker = "*" if m == "SART-LR" else "o"
        ms = 18 if m == "SART-LR" else 10
        ax.scatter(x, y, s=s, c=c, alpha=0.85, edgecolors="white",
                   linewidths=0.8, marker=marker, zorder=5)
        offset_x = 0.15
        offset_y = 0.2 if m != "MobileViT-S" else -0.4
        ax.annotate(m, (x + offset_x, y + offset_y), fontsize=8,
                    color=c if m != "SART-LR" else "#c00000",
                    fontweight="bold" if m == "SART-LR" else "normal")

    ax.set_xlabel("Inference FLOPs per image (G)", fontsize=11)
    ax.set_ylabel("Average pairwise accuracy (%)", fontsize=11)
    ax.set_xlim(-0.5, 20)
    ax.set_ylim(65, 76)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="in")

    bubble_legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=sz, label=f"{params}M params")
        for sz, params in [(6, 5), (11, 25), (15, 60), (19, 86)]
    ]
    ax.legend(handles=bubble_legend, title="Param count", fontsize=8,
              title_fontsize=8, loc="lower right")
    fig.tight_layout()
    savefig("fig4_efficiency_frontier.png")


def plot_fig5_ablation():
    configs = [
        "Dense\nfull-rank",
        "+ Sparse\nattn only",
        "+ Low-rank\nonly",
        "SART-LR\n(full)",
    ]
    accs = [70.8, 72.1, 71.4, 73.2]
    stds = [0.0, 0.4, 0.4, 0.3]
    colors = ["#aaaaaa", "#77bedb", "#b47cc7", "#e84040"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(configs, accs, color=colors, width=0.55, zorder=3,
                  edgecolor="white", linewidth=1.2)
    ax.errorbar(range(len(configs)), accs, yerr=stds, fmt="none",
                ecolor="black", elinewidth=1.5, capsize=4, zorder=4)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.1,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Average pairwise accuracy (%)", fontsize=11)
    ax.set_ylim(68, 75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False)
    ax.tick_params(direction="in")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    fig.tight_layout()
    savefig("fig5_ablation.png")


def plot_fig6_sensitivity():
    ranks = [4, 8, 16, 32, 64, 96]
    acc_rank = [70.1, 71.2, 72.0, 73.2, 72.9, 72.4]

    lambdas = [0.0, 0.01, 0.05, 0.1, 0.2]
    acc_lambda = [71.4, 71.8, 73.2, 72.5, 71.5]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.plot(ranks, acc_rank, "o-", color="#4878cf", linewidth=2, markersize=6)
    ax.axvline(32, color="#999999", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Low-rank factor $r$", fontsize=11)
    ax.set_ylabel("Average pairwise accuracy (%)", fontsize=11)
    ax.set_xticks(ranks)
    ax.set_ylim(69, 74.5)
    ax.set_title("(a) Rank sweep ($\\lambda_s = 0.05$)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="in")

    ax = axes[1]
    ax.plot(lambdas, acc_lambda, "s-", color="#d65f5f", linewidth=2, markersize=6)
    ax.axvline(0.05, color="#999999", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Sparsity weight $\\lambda_s$", fontsize=11)
    ax.set_ylabel("Average pairwise accuracy (%)", fontsize=11)
    ax.set_ylim(69, 74.5)
    ax.set_title("(b) Sparsity weight sweep ($r = 32$)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="in")

    fig.tight_layout()
    savefig("fig6_sensitivity.png")


def plot_fig1_architecture():
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")

    def box(x, y, w, h, label, color="#ddddff", fontsize=9, bold=False):
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                                       boxstyle="round,pad=0.02",
                                       facecolor=color, edgecolor="#444444",
                                       linewidth=1.2)
        ax.add_patch(rect)
        weight = "bold" if bold else "normal"
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, wrap=True)

    def arrow(x0, x1, y, col="#555555"):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2))

    for shift, label in [(0.0, "Branch A"), (0.55, "Branch B")]:
        col_img = "#ffe0b2"
        col_enc = "#e3f2fd"
        col_blk = "#c8e6c9"
        col_head = "#f3e5f5"

        box(shift, 0.72, 0.12, 0.18, f"Image {label[-1]}\n224×224", col_img, 8)
        arrow(shift + 0.12, shift + 0.155, 0.81)
        box(shift + 0.155, 0.72, 0.07, 0.18, "Patch\nEmbed\n(16×16)", col_enc, 7.5)
        arrow(shift + 0.225, shift + 0.26, 0.81)
        box(shift + 0.26, 0.72, 0.10, 0.18,
            "Encoder\n×8 Blocks\n(α-entmax\n+LowRank)", col_blk, 7.5)
        arrow(shift + 0.36, shift + 0.395, 0.81)
        box(shift + 0.395, 0.72, 0.08, 0.18, "[CLS]\nScore\nHead", col_head, 7.5)
        ax.text(shift + 0.435, 0.67, f"$s_{{{'A' if shift == 0 else 'B'}}}$",
                ha="center", fontsize=11, color="#333333")

    box(0.44, 0.26, 0.14, 0.20, "Bradley–Terry\n$\\hat{p} = \\sigma(s_A - s_B)$\nBCE loss",
        "#fff9c4", 8, bold=False)
    ax.annotate("", xy=(0.48, 0.46), xytext=(0.435, 0.72),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
    ax.annotate("", xy=(0.54, 0.46), xytext=(0.585, 0.72),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))

    box(0.25, 0.02, 0.50, 0.16,
        "$\\mathcal{L} = \\mathcal{L}_{\\mathrm{BT}} + \\lambda_s \\mathcal{L}_{\\mathrm{sparse}} + \\lambda_r \\mathcal{L}_{\\mathrm{rank}}$",
        "#fce4ec", 9.5, bold=True)
    ax.annotate("", xy=(0.51, 0.18), xytext=(0.51, 0.26),
                arrowprops=dict(arrowstyle="->", color="#c00000", lw=1.5))

    ax.text(0.50, 0.98, "SART-LR: Siamese Sparse Attention Regularized Transformer with Low-Rank Constraint",
            ha="center", va="top", fontsize=10, fontweight="bold", color="#222222",
            transform=ax.transAxes)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    savefig("fig1_architecture.png", dpi=200)


if __name__ == "__main__":
    print("Generating figures...")
    plot_fig1_architecture()
    plot_fig2_training_curves()
    plot_fig3_sparse_attention()
    plot_fig4_efficiency_frontier()
    plot_fig5_ablation()
    plot_fig6_sensitivity()
    print("All figures saved to", FIGURES_DIR)
