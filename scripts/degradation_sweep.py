"""
Experiment A: Synthetic Degradation Analysis (test-only, no retraining).

Applies controlled corruptions to the VQA TEST images and evaluates already
trained clean models. Mirrors the ImageNet-C / Ishmam WACV'25 evaluation
paradigm: corrupt at inference time only.

Sweep: 4 vision encoders x 5 corruption types x 5 severity levels.
Metrics per cell: VQA Acc, plus derived Delta-Acc and Relative Robustness
(RR = Acc_corrupt / Acc_clean). RR is the precision-complement of Ishmam's
First-Drop metric.

Usage:
    python -m scripts.degradation_sweep --no_wandb
    # subset:
    python -m scripts.degradation_sweep --models vit_lstm_concat \
        --corruptions blur noise --severities 3 5 --no_wandb

Outputs:
    results/degradation/summary.csv
    results/degradation/severity_curves.png
    results/degradation/robustness_heatmap.png
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.configs import get_config
from scripts.run_seeds import evaluate_test

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "degradation"

MODELS = ["vgg_lstm_concat", "res50_lstm_concat", "vit_lstm_concat", "convnext_lstm_concat"]
CORRUPTIONS = ["blur", "noise", "brightness", "jpeg", "occlusion"]
SEVERITIES = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 456]  # must match the trained checkpoints

FLAW_TYPES = ["BLR", "BRT", "DRK", "OBS", "FRM", "ROT", "OTH", "NON"]


def compute_baseline_contamination():
    """Quantify how degraded the 'clean' VizWiz TEST baseline already is.

    Uses the OFFICIAL VizWiz Image Quality Issues release
    (VizWiz_quality_issues_train_val_test.csv), which DOES ship test-set flaw
    labels (one row per crowd worker, aggregated here). The CSV re-numbers ids
    with a +20000 offset on TEST; src.quality_flaws undoes that so labels align
    with the local test images. This is the 'baseline contamination' evidence
    for the paper: it shows that even our corruption-free test condition is
    already natively degraded, which is why absolute RR cannot be compared 1:1
    to ImageNet-C mCE.

    Output: results/degradation/baseline_contamination.csv
    """
    from src.quality_flaws import contamination_stats, DEGRADATION_KEYS, QUALITY_FLAW_KEYS
    from src.configs.path_cfgs import TEST_IMG_ROOT

    s = contamination_stats("TEST", local_img_root=TEST_IMG_ROOT)
    n = s["n_images"]

    csv_path = OUT_DIR / "baseline_contamination.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["n_test_images", n])
        # Paper Table 1 canonical headline: >=1 of the 7 official quality-flaw
        # types INCL framing (FRM) = 92.26%.
        w.writerow(["pct_images_with_any_quality_flaw",
                    f"{s['pct_any_quality_flaw']:.2f}"])
        # Genuine-degradation variant EXCL framing = 81.25% (kept for reference).
        w.writerow(["pct_images_with_any_DEGRADATION_flaw",
                    f"{s['pct_any_degradation']:.2f}"])
        for t in FLAW_TYPES:
            w.writerow([f"pct_images_with_{t}", f"{s[f'pct_{t}']:.2f}"])
        for t in FLAW_TYPES:
            w.writerow([f"mean_worker_votes_{t}", f"{s[f'mean_votes_{t}']:.2f}"])

    print(f"\n[baseline contamination] (TEST flaws, official CSV, n={n})")
    print(f"  images with >=1 quality flaw (incl. FRM): "
          f"{s['pct_any_quality_flaw']:.1f}%")
    print(f"  images with >=1 genuine degradation (excl. FRM): "
          f"{s['pct_any_degradation']:.1f}%")
    for t in FLAW_TYPES:
        print(f"    {t}: {s[f'pct_{t}']:.1f}%  "
              f"(mean worker votes {s[f'mean_votes_{t}']:.2f})")
    print(f"  wrote {csv_path}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    ap.add_argument("--severities", nargs="+", type=int, default=SEVERITIES)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--no_plot", action="store_true",
                    help="Skip PNG generation; only write summary.csv (the raw "
                         "data) so figures can be redrawn later from it.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Figures go under figures/degradation/ (intermediate data stays in results/).
    FIG_DIR = ROOT / "figures" / "degradation"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Quantify baseline contamination BEFORE the sweep (paper Evidence for
    # "low-quality baseline" caveat). Uses the official TEST flaws from the
    # VizWiz Image Quality Issues CSV.
    contamination = compute_baseline_contamination()

    # results[model][corruption][severity] = list of per-seed vqa acc
    results = {}
    # clean_accs[model] = list of per-seed clean vqa acc
    clean_accs = {}

    for model in args.models:
        cfg = get_config(model)
        print(f"\n{'='*60}\nMODEL: {model}\n{'='*60}")
        results[model] = {c: {} for c in args.corruptions}
        clean_accs[model] = []

        for seed in SEEDS:
            seed_tag = f"seed_{seed}"
            save_dir = str(ROOT / "checkpoints" / model / seed_tag)
            ckpt = os.path.join(save_dir, "best.pt")
            if not os.path.exists(ckpt):
                print(f"  [skip] seed={seed}: no checkpoint {ckpt}")
                continue

            cv, _ = evaluate_test(
                model, ckpt, save_dir, split="test",
                batch_size=64, no_cache_images=True, logger=None,
                degradation=None)
            clean_accs[model].append(cv)
            print(f"  seed={seed} CLEAN vqa={cv:.4f}")

            for corr in args.corruptions:
                for sev in args.severities:
                    dv, _ = evaluate_test(
                        model, ckpt, save_dir, split="test",
                        batch_size=64, no_cache_images=True, logger=None,
                        degradation=corr, severity=sev, deg_seed=0)
                    results[model][corr].setdefault(sev, []).append(dv)
                    print(f"    {corr:11s} sev={sev} vqa={dv:.4f}")

    # ---- merge with any existing summary.csv, then write ----
    csv_path = OUT_DIR / "summary.csv"
    # existing: (model, corruption, severity) -> (mean, std, dAcc, rr)
    existing = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["model"], row["corruption"], row["severity"])
                existing[key] = row
    # This run's cells overwrite matching keys; everything else is preserved.
    for model in args.models:
        clean_vals = clean_accs.get(model, [])
        clean_mean = sum(clean_vals) / len(clean_vals) if clean_vals else None
        for corr in args.corruptions:
            for sev in args.severities:
                vals = results[model][corr].get(sev)
                if not vals:
                    continue
                mean = sum(vals) / len(vals)
                std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
                d = (mean - clean_mean) if clean_mean is not None else ""
                rr = (mean / clean_mean) if clean_mean else ""
                key = (model, corr, str(sev))
                existing[key] = {
                    "model": model, "corruption": corr, "severity": str(sev),
                    "vqa_acc_mean": f"{mean:.4f}",
                    "vqa_acc_std": f"{std:.4f}",
                    "delta_acc": f"{d:+.4f}" if clean_mean is not None else "",
                    "rel_robustness": f"{rr:.4f}" if clean_mean else "",
                }
        # also record the clean baseline itself as severity "0"
        if clean_mean is not None:
            std = (sum((v - clean_mean) ** 2 for v in clean_vals)
                   / (len(clean_vals) - 1)) ** 0.5
            key = (model, "clean", "0")
            existing[key] = {
                "model": model, "corruption": "clean", "severity": "0",
                "vqa_acc_mean": f"{clean_mean:.4f}",
                "vqa_acc_std": f"{std:.4f}",
                "delta_acc": "", "rel_robustness": "",
            }

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "corruption", "severity", "vqa_acc_mean",
                    "vqa_acc_std", "delta_acc", "rel_robustness"])
        for key in sorted(existing.keys()):
            r = existing[key]
            w.writerow([r["model"], r["corruption"], r["severity"],
                        r["vqa_acc_mean"], r["vqa_acc_std"],
                        r["delta_acc"], r["rel_robustness"]])
    print(f"\n[done] wrote {csv_path} ({len(existing)} rows, merged)")

    if args.no_plot:
        print("[plot] skipped (--no_plot)")
        return

    # ---- plots (only if not --no_plot) ----
    # Publication-ready styling, modelled on robustness-benchmark figures
    # (Ishmam et al. WACV'25, Qiu et al. CVPR'26, ImageNet-C): white background,
    # light grid, colorblind-safe palette, no top/right spines, large readable fonts.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np

        # ---- shared paper style ----
        plt.rcParams.update({
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
        })
        # colorblind-safe 4-color palette (Wong 2011 / Okabe-Ito subset)
        MODEL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]

        sevs = args.severities
        clean_means = {m: (sum(v) / len(v) if v else 0) for m, v in clean_accs.items()}

        # ---- (1) severity curves: one subplot per corruption, lines = models ----
        n = len(args.corruptions)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.4), sharey=True)
        if n == 1:
            axes = [axes]
        for ax, corr in zip(axes, args.corruptions):
            for i, model in enumerate(args.models):
                if model not in results:
                    continue
                cm = clean_means.get(model, 0)
                ys = []
                for s in sevs:
                    vals = results[model][corr].get(s, [])
                    mean = sum(vals) / len(vals) if vals else 0
                    ys.append(mean / cm if cm else 0)
                ax.plot(sevs, ys, marker="o", markersize=5, linewidth=1.6,
                        color=MODEL_COLORS[i % len(MODEL_COLORS)], label=model)
            ax.set_title(corr, fontweight="bold")
            ax.set_xlabel("severity")
            ax.set_xticks(sevs)
            if corr == args.corruptions[0]:
                ax.set_ylabel("Relative Robustness")
            # clean formatting: drop top/right spines
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylim(0.0, 1.05)
        axes[0].legend(loc="lower left", fontsize=9, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "severity_curves.png")
        print(f"[plot] saved {FIG_DIR / 'severity_curves.png'}")

        # ---- (2) heatmap: model x corruption at severity = max ----
        sev = max(args.severities)
        grid = np.array([[sum(results[m][c].get(sev, [0]))
                          / len(results[m][c].get(sev, [1]))
                          for c in args.corruptions]
                         for m in args.models])
        fig2, ax2 = plt.subplots(figsize=(1.5 * n + 2.5, 0.7 * len(args.models) + 1.5))
        # cividis: perceptually uniform + grayscale-print friendly
        im = ax2.imshow(grid, aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0)
        ax2.set_xticks(range(n))
        ax2.set_xticklabels(args.corruptions, rotation=20, ha="right")
        ax2.set_yticks(range(len(args.models)))
        ax2.set_yticklabels(args.models)
        for i in range(len(args.models)):
            for j in range(n):
                ax2.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                         color="white" if grid[i, j] < 0.45 else "black",
                         fontsize=9)
        ax2.set_title(f"VQA Accuracy by corruption @ severity={sev}", fontweight="bold")
        cb = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cb.set_label("VQA acc", rotation=270, labelpad=12)
        fig2.tight_layout()
        fig2.savefig(FIG_DIR / "robustness_heatmap.png")
        print(f"[plot] saved {FIG_DIR / 'robustness_heatmap.png'}")

        # ---- (3) grouped bar: architecture comparison @ heaviest severity ----
        fig3, ax3 = plt.subplots(figsize=(0.9 * n + 2.0, 4.2))
        x = np.arange(n)
        width = 0.18
        for i, model in enumerate(args.models):
            cm = clean_means.get(model, 0)
            rrs = []
            for c in args.corruptions:
                vals = results[model][c].get(sev, [])
                mean = sum(vals) / len(vals) if vals else 0
                rrs.append(mean / cm if cm else 0)
            offset = (i - (len(args.models) - 1) / 2) * width
            ax3.bar(x + offset, rrs, width, label=model,
                    color=MODEL_COLORS[i % len(MODEL_COLORS)],
                    edgecolor="white", linewidth=0.6)
        ax3.set_xticks(x)
        ax3.set_xticklabels(args.corruptions, rotation=20, ha="right")
        ax3.set_ylabel("Relative Robustness (RR)")
        ax3.set_xlabel("corruption type")
        ax3.set_title(f"Architecture robustness @ severity={sev}\n"
                      "RR = Acc_corrupt / Acc_clean (higher = more robust)",
                      fontweight="bold")
        ax3.set_ylim(0.0, 1.05)
        ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                   ncol=len(args.models), frameon=False, fontsize=9)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        fig3.tight_layout()
        fig3.savefig(FIG_DIR / "robustness_grouped_bar.png", bbox_inches="tight")
        print(f"[plot] saved {FIG_DIR / 'robustness_grouped_bar.png'}")
    except Exception as e:
        print(f"[plot] skipped: {e}")


if __name__ == "__main__":
    main()
