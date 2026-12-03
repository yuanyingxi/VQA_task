"""
Experiment B: Real Quality Stratification (VizWiz-QualityIssues).

Unlike Experiment A (synthetic corruptions), this experiment applies NO
degradation. It uses the dataset's OWN crowd-labeled quality flaws to split
the VQA TEST set into groups (blur / bright / dark / obstruction / ...)
and measures how each model performs on naturally low-quality images vs.
clean-ish images.

Data source:
    Official VizWiz Image Quality Issues release
    (VizWiz_quality_issues_train_val_test.csv), which ships flaw labels for the
    TEST split (one row per crowd worker, 5 workers per image). The CSV
    re-numbers test ids (+20000); src.quality_flaws undoes that offset so labels
    align with the local test images (7993/8000 matched; 7 test images have no
    flaw annotation and are excluded from grouping).

Usage:
    # 1) (one-time) verify labels match the VQA test images, then run clean
    #    inference on the test split for every model:
    python -m scripts.quality_stratify --verify_only
    python -m scripts.quality_stratify --run_inference
    # 2) produce grouped stats + plots:
    python -m scripts.quality_stratify

Outputs:
    results/quality_stratify/<model>/predictions_test.json   (clean test preds)
    results/quality_stratify/summary.csv
    results/quality_stratify/grouped_bar.png
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.configs.path_cfgs import TEST_ANN, TEST_IMG_ROOT
from src.quality_flaws import load_flaw_map as _load_csv_flaw_map

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "quality_stratify"

# Flaw keys in VizWiz-QualityIssues and the groups we report.
FLAW_GROUPS = {
    "blur": "BLR",
    "bright": "BRT",
    "dark": "DRK",
    "obstruction": "OBS",
    "framing": "FRM",
    "rotated": "ROT",
    "other": "OTH",
}
# A "clean" reference group = images with NO flaw votes on any axis.
MODELS = ["vgg_lstm_concat", "res50_lstm_concat", "vit_lstm_concat", "convnext_lstm_concat"]


def load_flaw_map():
    """Load TEST flaw votes (0..5 worker count per flaw) keyed by image stem.

    Uses the official CSV via src.quality_flaws, which undoes the id offset and
    keeps only stems present under TEST_IMG_ROOT. Verifies file existence.
    """
    flaw_map = _load_csv_flaw_map("TEST", local_img_root=TEST_IMG_ROOT)
    missing = 0
    for stem in flaw_map:
        if not os.path.exists(os.path.join(TEST_IMG_ROOT, f"{stem}.jpg")):
            missing += 1
    print(f"[verify] loaded {len(flaw_map)} flaw records (TEST, official CSV); "
          f"{missing} have no matching image file under {TEST_IMG_ROOT}")
    return flaw_map


def assign_group(flaws):
    """Return the first flaw group with votes > 0, else 'clean'."""
    for grp, key in FLAW_GROUPS.items():
        if flaws.get(key, 0) > 0:
            return grp
    return "clean"


def run_inference():
    """Run clean test inference for each model via scripts.test (imported)."""
    from src.configs import get_config
    from scripts.test import parse_args, main as test_main
    import importlib

    for model in MODELS:
        cfg = get_config(model)
        out_dir = OUT_DIR / model
        out_dir.mkdir(parents=True, exist_ok=True)
        # Try top-level best.pt, then seed_42/best.pt as fallback
        ckpt = str(Path(cfg.CKPT_DIR) / "best.pt")
        if not os.path.exists(ckpt):
            ckpt = str(Path(cfg.CKPT_DIR) / "seed_42" / "best.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] no checkpoint for {model}: {ckpt}")
            continue
        pred_path = out_dir / "predictions_test.json"
        # Monkeypatch sys.argv for test.main
        sys.argv = [
            "scripts/test.py",
            "--ckpt", ckpt,
            "--model_name", model,
            "--split", "test",
            "--no_wandb",
            "--no_cache_images",
            "--save_dir", cfg.CKPT_DIR,
        ]
        print(f"[infer] {model} on test split ...")
        try:
            test_main()
        except SystemExit:
            pass
        # test.main writes to cfg.OUTPUT_DIR; copy to our location
        src = Path(cfg.OUTPUT_DIR) / "predictions_test.json"
        if src.exists():
            import shutil
            shutil.copy(src, pred_path)
            print(f"  -> saved {pred_path}")
        else:
            print(f"  !! expected predictions not found at {src}")


def compute_grouped():
    """Group each model's test predictions by flaw type and compute VQA Acc."""
    from src.metrics import vqa_accuracy

    flaw_map = load_flaw_map()
    # Build stem -> list of (gt_answers) from TEST_ANN
    with open(TEST_ANN, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    gt_map = {}
    for ann in annotations:
        stem = os.path.splitext(ann["image"])[0]
        gt_map[stem] = ann["answers"]

    rows = []
    for model in MODELS:
        pred_path = OUT_DIR / model / "predictions_test.json"
        if not pred_path.exists():
            print(f"[skip] no predictions for {model}; run --run_inference first")
            continue
        with open(pred_path, "r", encoding="utf-8") as f:
            preds = json.load(f)

        # group -> list of vqa scores
        group_scores = defaultdict(list)
        matched = 0
        for pred in preds:
            stem = os.path.splitext(pred["image"])[0]
            flaws = flaw_map.get(stem)
            if flaws is None:
                continue  # image not in quality-issues val set
            matched += 1
            grp = assign_group(flaws)
            gt = gt_map.get(stem, [])
            if gt:
                group_scores[grp].append(vqa_accuracy(pred["answer"], gt))
        print(f"[group] {model}: matched {matched}/{len(preds)} preds to flaw labels")

        # compute mean per group
        group_mean = {g: (sum(v) / len(v) if v else None)
                      for g, v in group_scores.items()}
        clean_acc = group_mean.get("clean")
        for grp in ["clean"] + list(FLAW_GROUPS.keys()):
            acc = group_mean.get(grp)
            if acc is None:
                continue
            delta = (acc - clean_acc) if clean_acc is not None else None
            rows.append({
                "model": model,
                "group": grp,
                "n": len(group_scores.get(grp, [])),
                "vqa_acc": acc,
                "delta_vs_clean": delta,
            })
            print(f"  {grp:12s} n={len(group_scores.get(grp,[])):5d} "
                  f"acc={acc:.4f} d={delta:+.4f}" if delta is not None
                  else f"  {grp:12s} n={len(group_scores.get(grp,[])):5d} acc={acc:.4f}")

    # write CSV
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("model,group,n,vqa_acc,delta_vs_clean\n")
        for r in rows:
            d = "" if r["delta_vs_clean"] is None else f"{r['delta_vs_clean']:.4f}"
            f.write(f"{r['model']},{r['group']},{r['n']},{r['vqa_acc']:.4f},{d}\n")
    print(f"[done] wrote {csv_path}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify_only", action="store_true",
                    help="Only check that flaw labels correspond to val images.")
    ap.add_argument("--run_inference", action="store_true",
                    help="Run clean val inference for all models first.")
    ap.add_argument("--no_plot", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        load_flaw_map()
        print("Verification complete (see missing-count above).")
        return

    if args.run_inference:
        run_inference()

    rows = compute_grouped()

    if not args.no_plot and rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            groups = ["clean"] + list(FLAW_GROUPS.keys())
            models = MODELS
            import numpy as np
            fig, ax = plt.subplots(figsize=(10, 5))
            x = np.arange(len(groups))
            width = 0.2
            for i, m in enumerate(models):
                accs = []
                for g in groups:
                    r = next((r for r in rows if r["model"] == m and r["group"] == g), None)
                    accs.append(r["vqa_acc"] * 100 if r else 0)
                ax.bar(x + (i - 1.5) * width, accs, width, label=m)
            ax.set_xticks(x)
            ax.set_xticklabels(groups, rotation=20)
            ax.set_ylabel("VQA Accuracy (%)")
            ax.set_title("Real-quality stratification (VizWiz test, by flaw type)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT_DIR / "grouped_bar.png", dpi=150)
            print(f"[plot] saved {OUT_DIR / 'grouped_bar.png'}")
        except Exception as e:
            print(f"[plot] skipped: {e}")


if __name__ == "__main__":
    main()
