"""
Usage:
    python -m scripts.plot_training --log_file path/to/log.log                              # single model (figures/<model>/training_curves.png)
    python -m scripts.plot_training --log_file a.log --log_file b.log --log_file c.log      # multi-model comparison (figures/comparison/comparison.png)
    python -m scripts.plot_training --model_name vgg_lstm_concat                            # scan dir (all logs in that dir)
    python -m scripts.plot_training --log_dir logs/my_model --output my_figures             # custom dir
"""
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ─── RC Params (clean research style) ──────────────────────────────
# Inspired by typical NeurIPS / ICML / CVPR paper figures:
# thin lines, white background, no top/right spines, readable fonts
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         12,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "legend.fontsize":   10,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "#333333",
    "axes.linewidth":    0.8,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "legend.frameon":    True,
    "legend.framealpha": 0.85,
    "legend.edgecolor":  "#cccccc",
    "legend.fancybox":   False,
    "lines.linewidth":   1.2,
    "lines.markersize":  5,
})

# ─── Config ─────────────────────────────────────────────────────────
OUTPUT_DEFAULT = "figures"
FIGURE_SIZE = (12, 4.5)  # slightly wider + shorter for side-by-side
DPI = 250

# ColorBrewer Set1 (colorblind-friendly, distinct)
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

# Marker cycle (for multi-experiment clarity)
MARKERS = ["o", "s", "D", "^", "v"]


def parse_training_log(log_path: str) -> list[dict]:
    """
    Parse a training log file and return per-epoch metrics.

    Expected log line format:
        Epoch  X | Train Loss X.XXXX | Train Acc X.XXXX | Val Loss X.XXXX | Val Acc X.XXXX | Val VQA X.XXXX | LR X.XXXXXX
    """
    epochs = []
    pattern = re.compile(
        r"Epoch\s+(\d+)\s+\|"
        r"\s+Train Loss\s+([\d.]+)\s+\|"
        r"\s+Train Acc\s+([\d.]+)\s+\|"
        r"\s+Val Loss\s+([\d.]+)\s+\|"
        r"\s+Val Acc\s+([\d.]+)\s+\|"
        r"\s+Val VQA\s+([\d.]+)"
    )
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epochs.append({
                    "epoch": int(m.group(1)),
                    "train_loss": float(m.group(2)),
                    "train_acc": float(m.group(3)),
                    "val_loss": float(m.group(4)),
                    "val_acc": float(m.group(5)),
                    "val_vqa": float(m.group(6)),
                })
    return epochs


def extract_experiment_label(log_path: str) -> str:
    """Short run ID from log filename."""
    basename = os.path.basename(log_path)
    m = re.search(r"train_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", basename)
    if m:
        return f"{m.group(1)}{m.group(2)}{m.group(3)}-{m.group(4)}{m.group(5)}"
    return basename.replace(".log", "").replace("train_", "")


def _set_spines(ax):
    """Remove top and right spines; thin remaining ones."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_linewidth(0.8)


# ColorBlind-friendly palette for comparison (extends COLORS)
_COMPARE_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628",
                   "#f781bf", "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"]
_COMPARE_LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]


def plot_comparison_curves(exp_data: dict, output_dir: str, model_name: str = "comparison"):
    """
    Multi-experiment comparison plot: single axes with all Val VQA curves overlaid.

    Args:
        exp_data: dict of {experiment_label: [epoch_dict, ...]}
        output_dir: directory to save figures
        model_name: used in the figure title
    """
    if not exp_data:
        print("  No training data found. Nothing to plot.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    _set_spines(ax)

    best_annotations = []
    for idx, (name, data) in enumerate(exp_data.items()):
        if not data:
            continue
        epochs = [d["epoch"] for d in data]
        vqa = [d["val_vqa"] for d in data]

        c = _COMPARE_COLORS[idx % len(_COMPARE_COLORS)]
        ls = _COMPARE_LINESTYLES[idx % len(_COMPARE_LINESTYLES)]

        ax.plot(epochs, vqa, color=c, linestyle=ls, linewidth=1.4,
                marker="o", markersize=4, label=name)

        # Annotate best VQA point
        best = max(data, key=lambda e: e["val_vqa"])
        ax.annotate(
            f"{best['val_vqa']:.3f}",
            xy=(best["epoch"], best["val_vqa"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=8, color=c, alpha=0.85,
            arrowprops=dict(arrowstyle="-", color=c, alpha=0.4, lw=0.6),
        )

    # Axes styling
    ax.set_xlabel("Epoch")
    ax.set_ylabel("VQA Accuracy")
    ax.set_title("VizWiz-VQA",
                 fontweight="normal", pad=10, fontsize=13)
    ax.set_xlim(left=0.5)
    fig.text(0.5, -0.01, "Early stopping applied (patience=5)",
             ha="center", fontsize=9, color="#888888", fontstyle="italic")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))

    # Dynamic y-range
    all_vqa = [d["val_vqa"] for m in exp_data.values() for d in m]
    if all_vqa:
        bottom = max(0.0, min(all_vqa) - 0.04)
        top = min(1.0, max(all_vqa) + 0.02)
        ax.set_ylim(bottom=bottom, top=top)

    # Legend inside lower right
    ax.legend(loc="lower right",
              framealpha=0.85, edgecolor="#dddddd",
              title="Model", title_fontsize=10)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    for fmt in ["png", "svg"]:
        out_path = os.path.join(output_dir, f"comparison.{fmt}")
        plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  Saved: {out_path} ({size_kb:.0f} KB)")

    plt.close()
    n_exp = len(exp_data)
    print(f"  -> Compared {n_exp} experiment(s)")


def plot_curves(exp_data: dict, output_dir: str, model_name: str = "vgg_lstm_concat"):
    """
    Generate side-by-side loss and VQA accuracy plots (research-paper style).

    Args:
        exp_data: dict of {experiment_label: [epoch_dict, ...]}
        output_dir: directory to save figures
        model_name: used in the figure title
    """
    if not exp_data:
        print("  No training data found. Nothing to plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGURE_SIZE)

    single = len(exp_data) == 1  # use clean labels if only one experiment

    for idx, (name, data) in enumerate(exp_data.items()):
        if not data:
            continue
        epochs = [d["epoch"] for d in data]
        c = COLORS[idx % len(COLORS)]
        m = MARKERS[idx % len(MARKERS)]

        # Always show markers
        use_marker = True

        # Labels: clean "Train / Val" when single experiment
        lbl_train_loss = "Train" if single else f"{name} (Train)"
        lbl_val_loss   = "Val"   if single else f"{name} (Val)"
        lbl_train_acc  = "Train" if single else f"{name} (Train Acc)"
        lbl_val_vqa    = "Val"   if single else f"{name} (Val VQA)"

        # -- Loss (left) ------------------------------------------------
        ax1.plot(epochs, [d["train_loss"] for d in data],
                 linestyle="--", color=c, linewidth=1.0, alpha=0.6,
                 marker=m if use_marker else None, markersize=4,
                 label=lbl_train_loss)
        ax1.plot(epochs, [d["val_loss"] for d in data],
                 linestyle="-", color=c, linewidth=1.4,
                 marker=m if use_marker else None, markersize=4,
                 label=lbl_val_loss)

        # -- VQA Accuracy (right) ---------------------------------------
        ax2.plot(epochs, [d["train_acc"] for d in data],
                 linestyle="--", color=c, linewidth=1.0, alpha=0.6,
                 marker=m if use_marker else None, markersize=4,
                 label=lbl_train_acc)
        ax2.plot(epochs, [d["val_vqa"] for d in data],
                 linestyle="-", color=c, linewidth=1.4,
                 marker=m if use_marker else None, markersize=4,
                 label=lbl_val_vqa)

    # ====================== Loss plot ==================================
    _set_spines(ax1)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss", fontweight="normal", pad=10)
    ax1.set_xlim(left=0.5)
    handles1, labels1 = ax1.get_legend_handles_labels()
    if handles1:
        ax1.legend(handles1, labels1, framealpha=0.8, edgecolor="#dddddd",
                   loc="upper right")

    # ====================== Accuracy plot ==============================
    _set_spines(ax2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("VQA Accuracy", fontweight="normal", pad=10)
    ax2.set_xlim(left=0.5)

    # Set y-axis to percentage
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))

    # Lower y-axis bound with some padding
    all_vqa = [d["val_vqa"] for d_list in exp_data.values() for d in d_list]
    if all_vqa:
        bottom = max(0.0, min(all_vqa) - 0.04)
    else:
        bottom = 0.0
    ax2.set_ylim(bottom=bottom)

    handles2, labels2 = ax2.get_legend_handles_labels()
    if handles2:
        ax2.legend(handles2, labels2, framealpha=0.8, edgecolor="#dddddd",
                   loc="lower right")

    # ====================== Overall ====================================
    fig.suptitle(f"VizWiz-VQA  ·  {model_name}",
                 fontsize=13, fontweight="normal", y=1.02, color="#333333")
    fig.text(0.5, -0.01, "Early stopping applied (patience=5)",
             ha="center", fontsize=9, color="#888888", fontstyle="italic")
    plt.tight_layout()

    # Save
    os.makedirs(output_dir, exist_ok=True)
    for fmt in ["png", "svg"]:
        out_path = os.path.join(output_dir, f"training_curves.{fmt}")
        plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  Saved: {out_path} ({size_kb:.0f} KB)")

    plt.close()
    n_exp = len(exp_data)
    print(f"  -> Plotted {n_exp} experiment(s)")


def main():
    parser = argparse.ArgumentParser(description="Plot training curves from log files")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Log directory (default: logs/<MODEL_NAME>)")
    parser.add_argument("--log_file", type=str, action="append", default=None,
                        help="Log file path (can be specified multiple times for comparison)")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name (used to locate log dir and figure title; auto-inferred from log dir or --log_file parent)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: figures/<model_name>)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    # ── Mode 1: --log_file (one or more files) ────────────────────────
    if args.log_file:
        if len(args.log_file) == 1:
            # ── Single file: side-by-side loss + accuracy ──────────
            log_path = Path(args.log_file[0])
            if not log_path.exists():
                print(f"  Log file not found: {log_path}")
                sys.exit(1)
            model_name = args.model_name or log_path.parent.name
            output_dir = args.output or str(project_root / "figures" / model_name)
            label = extract_experiment_label(str(log_path))
            epochs = parse_training_log(str(log_path))
            exp_data = {}
            if epochs:
                exp_data[label] = epochs
                print(f"  {log_path.name}: {len(epochs)} epochs")
            else:
                print(f"  {log_path.name}: no epoch data found")
                sys.exit(1)
            plot_curves(exp_data, output_dir, model_name)
            return
        else:
            # ── Multiple files: comparison plot (VQA only) ─────────
            model_name = args.model_name or "comparison"
            output_dir = args.output or str(project_root / "figures" / model_name)
            exp_data = {}
            for log_path_str in args.log_file:
                log_path = Path(log_path_str)
                if not log_path.exists():
                    print(f"  Log file not found: {log_path}")
                    sys.exit(1)
                label = log_path.parent.name
                epochs = parse_training_log(str(log_path))
                if epochs:
                    exp_data[label] = epochs
                    print(f"  {log_path.name} ({label}): {len(epochs)} epochs")
                else:
                    print(f"  {log_path.name}: no epoch data found")
            if not exp_data:
                print("  No valid data from any log file.")
                sys.exit(1)
            plot_comparison_curves(exp_data, output_dir, model_name)
            return

    # ── Mode 2: --log_dir / --model_name (directory scan) ─────────────
    model_name = args.model_name or "vgg_lstm_concat"
    output_dir = args.output or str(project_root / "figures" / model_name)
    if args.log_dir is None:
        log_dir = project_root / "logs" / model_name
    else:
        log_dir = Path(args.log_dir)

    if not log_dir.exists():
        print(f"  Log directory not found: {log_dir}")
        sys.exit(1)

    log_files = sorted(log_dir.glob("train_*.log"))
    if not log_files:
        print(f"  No train_*.log files found in {log_dir}")
        sys.exit(1)

    print(f"  Found {len(log_files)} log file(s) in {log_dir}")

    exp_data = {}
    for log_file in log_files:
        label = extract_experiment_label(str(log_file))
        epochs = parse_training_log(str(log_file))
        if epochs:
            exp_data[label] = epochs
            print(f"  {log_file.name}: {len(epochs)} epochs")
        else:
            print(f"  {log_file.name}: no epoch data found (not a training log?)")

    plot_curves(exp_data, output_dir, model_name)


if __name__ == "__main__":
    main()
