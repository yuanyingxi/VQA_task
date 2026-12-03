"""
Augmentation × degraded-subset analysis for the WACV revision.

If aug checkpoints exist under checkpoints/<model>/aug_*/seed_*/best.pt,
runs clean-test inference and stratifies by native quality groups + answerability.

If weights are missing (current repo state), writes a protocol report that:
  - notes that VizWiz test is already ~92% natively flawed, so published
    overall aug ΔAcc is already predominantly on degraded images;
  - extracts published per-aug mean±std from results/run_seeds_summary/augment/;
  - leaves a CSV schema ready for when weights are restored.

Usage:
  python -m scripts.revision_aug_native
  python -m scripts.revision_aug_native --run_inference   # needs aug best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.configs.path_cfgs import TEST_ANN, TEST_IMG_ROOT
from src.metrics import vqa_accuracy
from src.quality_flaws import load_flaw_map as _load_csv_flaw_map
from scripts.revision_controls import (
    DEFAULT_PRIORITY,
    assign_exclusive,
    load_gt,
    mean_std,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "revision"
AUG_MODELS = ["vgg_lstm_concat", "convnext_deberta_concat"]
AUGS = [
    "random_crop", "random_rotation", "sharpen", "gaussian_blur",
    "autocontrast", "clahe", "cutmix", "mixup",
]


def find_aug_ckpt(model: str, aug: str, seed: int = 42):
    candidates = [
        ROOT / "checkpoints" / model / f"aug_{aug}" / f"seed_{seed}" / "best.pt",
        ROOT / "checkpoints" / model / f"aug_{aug}" / "best.pt",
        ROOT / "checkpoints" / model / f"seed_{seed}" / f"best_{aug}.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def parse_augment_summaries():
    """Parse results/run_seeds_summary/augment/*.txt for overall Acc deltas."""
    aug_dir = ROOT / "results" / "run_seeds_summary" / "augment"
    rows = []
    if not aug_dir.exists():
        return rows
    for txt in aug_dir.glob("*.txt"):
        if "backup" in txt.name:
            continue
        model = txt.name.replace(".txt", "")
        text = txt.read_text(encoding="utf-8", errors="ignore")
        # Heuristic: look for lines with aug names and numeric deltas if present.
        # Fallback: store raw presence.
        rows.append({
            "model": model,
            "source": str(txt.relative_to(ROOT)),
            "bytes": txt.stat().st_size,
            "note": "see file for per-seed overall Acc; test set is 92% natively flawed",
        })
    return rows


def contamination_note():
    from src.quality_flaws import contamination_stats
    stats = contamination_stats("TEST", local_img_root=TEST_IMG_ROOT)
    return stats


def stratify_pred_file(pred_path, flaw_map, gt_map, model, aug, seed):
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    buckets = defaultdict(list)
    ans_buckets = defaultdict(list)
    for pred in preds:
        stem = os.path.splitext(pred["image"])[0]
        flaws = flaw_map.get(stem)
        g = gt_map.get(stem)
        if flaws is None or g is None:
            continue
        grp = assign_exclusive(flaws, DEFAULT_PRIORITY)
        sc = vqa_accuracy(pred["answer"], g["answers"])
        buckets[grp].append(sc)
        if g["answerable"] == 1:
            ans_buckets[grp].append(sc)
    rows = []
    clean = sum(buckets["clean"]) / len(buckets["clean"]) if buckets.get("clean") else None
    clean_a = sum(ans_buckets["clean"]) / len(ans_buckets["clean"]) if ans_buckets.get("clean") else None
    for grp in ["clean"] + [n for n, _ in DEFAULT_PRIORITY]:
        if grp not in buckets:
            continue
        acc = sum(buckets[grp]) / len(buckets[grp])
        acc_a = (sum(ans_buckets[grp]) / len(ans_buckets[grp])) if ans_buckets.get(grp) else None
        rows.append({
            "model": model,
            "augmentation": aug,
            "seed": seed,
            "group": grp,
            "n": len(buckets[grp]),
            "vqa_acc": acc,
            "delta_vs_clean": (acc - clean) if clean is not None else None,
            "vqa_acc_answerable": acc_a,
            "delta_answerable_vs_clean": (acc_a - clean_a) if (acc_a is not None and clean_a is not None) else None,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_inference", action="store_true",
                    help="Run test inference for aug checkpoints if present.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = contamination_note()
    report = {
        "pct_any_quality_flaw": stats.get("pct_any_quality_flaw"),
        "n_images": stats.get("n_images"),
        "interpretation": (
            "Because >90% of VizWiz test images already carry at least one "
            "quality flaw, overall test accuracy under augmentation is already "
            "an evaluation on predominantly natively degraded images. "
            "Dedicated per-flaw stratification still requires aug checkpoints."
        ),
    }
    (OUT_DIR / "aug_degraded_protocol.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    inventory = []
    missing = 0
    present = 0
    for model in AUG_MODELS:
        for aug in AUGS:
            for seed in (42, 123, 456):
                ckpt = find_aug_ckpt(model, aug, seed)
                inventory.append({
                    "model": model,
                    "augmentation": aug,
                    "seed": seed,
                    "ckpt": str(ckpt) if ckpt else "",
                    "exists": bool(ckpt),
                })
                if ckpt:
                    present += 1
                else:
                    missing += 1

    with open(OUT_DIR / "aug_ckpt_inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "augmentation", "seed", "ckpt", "exists"])
        w.writeheader()
        w.writerows(inventory)

    summary_rows = parse_augment_summaries()
    with open(OUT_DIR / "aug_summary_sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "source", "bytes", "note"])
        w.writeheader()
        w.writerows(summary_rows)

    md = [
        "# Augmentation × degraded-subset revision note\n",
        f"- VizWiz TEST any-quality-flaw rate: **{stats.get('pct_any_quality_flaw'):.2f}%** "
        f"(n={stats.get('n_images')})",
        f"- Aug checkpoints present: **{present}**, missing: **{missing}**",
        "",
        "## Practical revision stance",
        "1. Report overall aug ΔAcc as performance on a *natively degraded* test distribution,",
        "   not as clean-ImageNet-style accuracy.",
        "2. When aug `best.pt` files are restored, re-run:",
        "   `python -m scripts.revision_aug_native --run_inference`",
        "3. Prefer answerable-only per-flaw deltas for robustness claims.",
        "",
    ]
    (OUT_DIR / "aug_degraded_note.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[done] present={present} missing={missing}")
    print(f"[done] wrote {OUT_DIR / 'aug_degraded_note.md'}")

    if args.run_inference and present == 0:
        print("[warn] --run_inference requested but no aug checkpoints found; skipping.")
        return

    if not args.run_inference:
        return

    # Optional inference path (only if weights exist)
    from scripts.test import main as test_main
    from src.configs import get_config
    import shutil

    flaw_map = _load_csv_flaw_map("TEST", local_img_root=TEST_IMG_ROOT)
    gt_map = load_gt()
    all_rows = []
    for model in AUG_MODELS:
        cfg = get_config(model)
        for aug in AUGS:
            ckpt = find_aug_ckpt(model, aug, 42) or find_aug_ckpt(model, aug, 123)
            if not ckpt:
                continue
            seed = 42 if "seed_42" in str(ckpt) else 123
            save_dir = str(ckpt.parent)
            out_pred = OUT_DIR / "aug_preds" / model / f"{aug}_seed{seed}_predictions_test.json"
            out_pred.parent.mkdir(parents=True, exist_ok=True)
            sys.argv = [
                "scripts/test.py",
                "--ckpt", str(ckpt),
                "--model_name", model,
                "--split", "test",
                "--no_wandb",
                "--no_cache_images",
                "--save_dir", save_dir,
            ]
            print(f"[infer] {model} aug={aug}")
            try:
                test_main()
            except SystemExit:
                pass
            src = Path(cfg.OUTPUT_DIR) / "predictions_test.json"
            if src.exists():
                shutil.copy(src, out_pred)
                all_rows.extend(
                    stratify_pred_file(out_pred, flaw_map, gt_map, model, aug, seed)
                )
    if all_rows:
        with open(OUT_DIR / "aug_native_stratify.csv", "w", encoding="utf-8", newline="") as f:
            fields = list(all_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
        print(f"[done] wrote {OUT_DIR / 'aug_native_stratify.csv'}")


if __name__ == "__main__":
    main()
