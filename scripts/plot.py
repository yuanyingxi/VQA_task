"""
Publication figure generator for the WACV 2027 VizWiz-VQA robustness paper.

Outputs (all written to PROJECT_ROOT/figures/):
    fig2_corruption_examples.{png,pdf}  -- synthetic corruption montage
    fig3a_synthetic_rr_heatmap.{png,pdf} -- RR heatmap at severity 5
    fig3b_native_quality.{png,pdf}      -- native quality grouped bar chart

Usage:
    python -m scripts.plot
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageFilter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEST_IMAGE = (
    ROOT / "data" / "VizWiz-VQA" / "raw" / "test" / "test" / "VizWiz_test_00000460.jpg"
)

# ---------------------------------------------------------------------------
# Matplotlib defaults (publication serif, WACV-style)
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.compression": 9,
    }
)


# ---------------------------------------------------------------------------
# Degradation transforms (replicated from src/augmentation.py so the script
# stays lightweight and runnable without torch/torchvision).
# Severity schedules follow the ImageNet-C protocol used in the paper.
# ---------------------------------------------------------------------------
_BLUR_SIGMA = (1.0, 2.0, 3.0, 4.0, 6.0)
_NOISE_SIGMA = (20.0, 31.0, 46.0, 66.0, 97.0)
_BRIGHT_OFFSET = (26, 51, 77, 102, 128)
_JPEG_QUALITY = (25, 18, 15, 10, 7)
_OCCLUSION_AREA = (0.05, 0.10, 0.20, 0.30, 0.40)


def _apply_blur(img: Image.Image, severity: int = 5) -> Image.Image:
    sigma = _BLUR_SIGMA[severity - 1]
    k = int(2 * sigma) | 1
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def _apply_noise(img: Image.Image, severity: int = 5, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.array(img, dtype=np.float32)
    noise = rng.normal(0.0, _NOISE_SIGMA[severity - 1], arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _apply_brightness(img: Image.Image, severity: int = 5) -> Image.Image:
    offset = _BRIGHT_OFFSET[severity - 1]
    hsv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + offset, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return Image.fromarray(rgb)


def _apply_jpeg(img: Image.Image, severity: int = 5) -> Image.Image:
    quality = _JPEG_QUALITY[severity - 1]
    ok, buf = cv2.imencode(
        ".jpg", np.array(img)[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        return img
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return Image.fromarray(decoded)


def _apply_occlusion(img: Image.Image, severity: int = 5, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = img.size
    area = _OCCLUSION_AREA[severity - 1] * w * h
    aspect = rng.uniform(0.5, 2.0)
    bw = max(1, int(np.sqrt(area * aspect)))
    bh = max(1, int(area / bw))
    bw = min(bw, w)
    bh = min(bh, h)
    x = rng.integers(0, w - bw + 1)
    y = rng.integers(0, h - bh + 1)
    arr = np.array(img).copy()
    arr[y : y + bh, x : x + bw] = 0
    return Image.fromarray(arr)


CORRUPTION_FUNCS = {
    "Blur": _apply_blur,
    "Noise": _apply_noise,
    "Brightness": _apply_brightness,
    "JPEG": _apply_jpeg,
    "Occlusion": _apply_occlusion,
}

# Order used in Fig.2 (clean first, then corruptions)
CORRUPTION_ORDER = ["Clean"] + list(CORRUPTION_FUNCS.keys())

# ---------------------------------------------------------------------------
# Data for Fig.3a / Fig.3b (taken from the verified sec/5_result.tex tables)
# ---------------------------------------------------------------------------
MODELS = ["VGG16", "ResNet50", "ViT-B", "ConvNeXt-B"]

# Table 2: Relative Robustness (RR) at severity 5
RR_DATA = {
    "Noise": [0.989, 0.885, 1.000, 1.010],
    "Brightness": [0.909, 0.974, 0.924, 0.932],
    "JPEG": [0.914, 1.006, 0.958, 0.974],
    "Blur": [1.028, 1.044, 1.033, 1.032],
    "Occlusion": [0.987, 1.050, 1.021, 1.010],
}

# Table 3: Native quality VQA accuracy (%)
NATIVE_GROUPS = [
    "Flaw-free",
    "Blur",
    "Bright",
    "Dark",
    "Framing",
    "Obstruction",
    "Rotation",
    "Other",
]
NATIVE_ACCS = {
    "VGG16": [44.93, 44.52, 44.30, 44.48, 46.30, 48.64, 38.18, 52.78],
    "ResNet50": [45.75, 44.77, 45.70, 44.75, 46.33, 46.38, 36.16, 50.00],
    "ViT-B": [46.96, 46.25, 46.59, 45.16, 47.73, 50.58, 39.66, 53.24],
    "ConvNeXt-B": [45.68, 46.37, 44.58, 45.06, 48.22, 50.32, 40.00, 50.46],
}
NATIVE_STDS = {
    "VGG16": [1.13, 0.28, 0.58, 1.56, 0.44, 0.70, 2.19, 4.81],
    "ResNet50": [0.64, 0.71, 0.86, 1.02, 0.89, 1.25, 1.41, 0.00],
    "ViT-B": [0.83, 0.33, 0.83, 0.51, 0.53, 2.79, 0.61, 2.12],
    "ConvNeXt-B": [0.88, 0.53, 0.82, 1.86, 1.13, 1.82, 0.40, 2.89],
}

# Pastel palette for grouped bars (light, publication-friendly)
BAR_COLORS = {
    "VGG16": "#A6CEE3",  # light blue
    "ResNet50": "#FDD99F",  # light yellow
    "ViT-B": "#F4A6B3",  # light pink
    "ConvNeXt-B": "#C8C8C8",  # light gray
}


# ---------------------------------------------------------------------------
# Fig.2 -- corruption montage (2x3 grid: clean + 5 corruptions)
# ---------------------------------------------------------------------------
def plot_fig2(save_dir: Path = FIG_DIR, severity: int = 5) -> None:
    if not TEST_IMAGE.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE}")

    img = Image.open(TEST_IMAGE).convert("RGB")
    # Use a square display crop so all panels have identical aspect ratio.
    size = 256
    img.thumbnail((size, size))
    # Center crop to square
    w, h = img.size
    crop = min(w, h)
    left = (w - crop) // 2
    top = (h - crop) // 2
    img = img.crop((left, top, left + crop, top + crop))
    img = img.resize((size, size), Image.Resampling.LANCZOS)

    panels = {"Clean": img}
    panels.update(
        {name: func(img, severity) for name, func in CORRUPTION_FUNCS.items()}
    )
    labels = CORRUPTION_ORDER

    # 2 rows x 3 columns, single-column friendly (~3.5 in wide)
    # Extra vertical space for per-panel titles + bottom caption
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 3.2))
    fig.suptitle(
        f"Synthetic corruptions at severity {severity}",
        fontsize=10,
        fontweight="bold",
        y=0.95,
    )
    axes = axes.flatten()

    for idx, name in enumerate(labels):
        ax = axes[idx]
        ax.imshow(panels[name])
        ax.set_title(name, fontsize=7, fontweight="bold", pad=7)
        ax.axis("off")

    # Hide unused axes if any (6 panels for 6 items, but keep robust)
    for idx in range(len(labels), len(axes)):
        axes[idx].axis("off")
    
    fig.tight_layout(
        h_pad=1.0,
        w_pad=1.0,
    )

    for ext in ("png", "pdf"):
        fig.savefig(save_dir / f"fig2_corruption_examples.{ext}")
    plt.close(fig)
    print(f"[Fig.2] wrote {save_dir / 'fig2_corruption_examples.*'}")


# ---------------------------------------------------------------------------
# Fig.3a -- synthetic RR heatmap
# ---------------------------------------------------------------------------
def plot_fig3a(save_dir: Path = FIG_DIR) -> None:
    # Rows = models, cols = corruptions
    rows = MODELS
    cols = list(RR_DATA.keys())
    mat = np.array([RR_DATA[c] for c in cols]).T  # shape (n_models, n_corruptions)

    fig, ax = plt.subplots(figsize=(5.0, 3.2))

    # Diverging colormap centered at RR=1.0: soft blue (<1), white (=1), soft red (>1)
    # Round symmetric range to even 0.04-spaced ticks for a clean colorbar.
    sym = max(mat.max() - 1.0, 1.0 - mat.min())
    vmin = np.floor((1.0 - sym) * 100) / 100  # 0.88
    vmax = np.ceil((1.0 + sym) * 100) / 100  # 1.12
    cmap = sns.diverging_palette(
        250, 15, s=65, l=62, sep=1, as_cmap=True, center="light"
    )

    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(rows)))
    # Horizontal, centered labels so ticks sit directly below each cell
    ax.set_xticklabels(cols, rotation=0, ha="center")
    ax.set_yticklabels(rows)
    ax.set_xlabel("Corruption type")
    ax.set_ylabel("Vision encoder")
    # Place the metric name as the figure title; keep the colorbar side clean
    ax.set_title("Relative Robustness (RR)", fontsize=10, pad=12)

    # Annotate cells with RR values
    for i in range(len(rows)):
        for j in range(len(cols)):
            val = mat[i, j]
            # text color: dark on light cells, white on dark (saturated) cells
            text_color = "black" if abs(val - 1.0) < 0.05 else "white"
            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    # Give the colorbar more room on the right and make it narrower so
    # tick labels do not collide with the figure border or the RR=1 line.
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.08, aspect=32)

    # Clear visual boundary at RR = 1.0 (degradation vs improvement).
    cbar.ax.axhline(1.0, color="black", linewidth=1.5)

    # Uniform 0.04-spaced ticks for a clean, evenly-spaced colorbar.
    # The RR = 1.0 boundary is marked by the thick line only.
    ticks = np.arange(vmin, vmax + 0.001, 0.04)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(save_dir / f"fig3a_synthetic_rr_heatmap.{ext}")
    plt.close(fig)
    print(f"[Fig.3a] wrote {save_dir / 'fig3a_synthetic_rr_heatmap.*'}")


# ---------------------------------------------------------------------------
# Fig.3b -- native quality grouped bar chart
# ---------------------------------------------------------------------------
def plot_fig3b(save_dir: Path = FIG_DIR) -> None:
    x = np.arange(len(NATIVE_GROUPS))
    width = 0.18
    n_models = len(MODELS)

    fig, ax = plt.subplots(figsize=(7.0, 3.5))

    for idx, model in enumerate(MODELS):
        means = np.array(NATIVE_ACCS[model])
        stds = np.array(NATIVE_STDS[model])
        offset = width * (idx - (n_models - 1) / 2)
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            label=model,
            color=BAR_COLORS[model],
            edgecolor="black",
            linewidth=0.5,
            capsize=2,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
        )

    ax.set_xticks(x)
    # Centered labels so each group name sits directly below its cluster of bars
    ax.set_xticklabels(NATIVE_GROUPS, rotation=0, ha="center")
    ax.set_ylabel("VQA accuracy (%)")
    ax.set_xlabel("Image quality group")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=4,
        frameon=False,
    )
    ax.set_ylim(30, 58)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axhline(0, color="black", linewidth=0.5)

    # Highlight the Rotation drop with a light background band
    rot_idx = NATIVE_GROUPS.index("Rotation")
    ax.axvspan(rot_idx - 0.48, rot_idx + 0.48, color="gray", alpha=0.08, zorder=0)

    fig.tight_layout(rect=[0, 0, 1, 1.05])
    for ext in ("png", "pdf"):
        fig.savefig(save_dir / f"fig3b_native_quality.{ext}")
    plt.close(fig)
    print(f"[Fig.3b] wrote {save_dir / 'fig3b_native_quality.*'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    if not TEST_IMAGE.exists():
        print(f"WARNING: test image not found at {TEST_IMAGE}", file=sys.stderr)
        print("Fig.2 will be skipped.", file=sys.stderr)
    else:
        plot_fig2()

    plot_fig3a()
    plot_fig3b()
    print(f"\nAll figures written to: {FIG_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
