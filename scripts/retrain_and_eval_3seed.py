"""
Retrain the 4 LSTM-concat models and bring the two single-seed robustness
experiments (Synthetic Degradation + Real Quality Stratification) to a 3-seed
estimate.

Two modes
---------
DEFAULT (RECOMMENDED, ~18.5h train on one GPU, ~8-9h eval):
    Retrain only seeds {123,456} (8 trainings). seed=42's checkpoints were
    deleted, but its *evaluation results* are still saved in the two summary.csv
    files (one number per cell / per flaw-group). We reconstruct the 3rd seed by
    MERGING the saved seed=42 numbers with the freshly trained 123/456:
        per-cell/per-group 3-seed value = mean( [seed42_from_csv] + [acc_123] + [acc_456] )
    Assumes the training pipeline is unchanged since seed=42 was first run (same
    config -> same accuracy distribution). Methodologically this equals "adding 2
    more seeds to an existing seed=42 run", which is standard practice.

FALLBACK (full 12-training rerun, ~28h):
    python -m scripts.retrain_and_eval_3seed --no_wandb --seeds 42 123 456
    Trains all 3 seeds; evaluation uses the 3 checkpoints directly (no merge).

Incremental + resumable evaluation (IMPORTANT)
----------------------------------------------
Stage 2 and Stage 3 DO NOT hold all results in memory and write once at the end.
Instead, every single cell (degradation: model,seed,corruption,severity) or group
(quality: model,seed,group) is APPENDED to a progress file the moment it is
computed, and flushed to disk immediately:
    results/degradation/_progress.csv      (append mode, never truncated)
    results/quality_stratify/_progress.csv (append mode, never truncated)
If the run crashes / is killed / loses power, the progress file already contains
everything computed so far. Re-running the SAME command will READ those completed
rows back, SKIP re-inference for them, and only compute the missing ones, then
append them as well. So a crash costs at most the in-flight cell (~2.5 min), not
the whole 8-hour sweep. The final summary.csv is regenerated at the end of a
completed (or resumed) run from the progress file + the saved seed=42 backup.

What it does, in order
----------------------
1. TRAIN   : for each model x seed in EVAL_SEEDS, call train_model() and save to
             checkpoints/<model>/seed_<seed>/best.pt. Skips if best.pt exists
             (resumable / idempotent).
2. DEGRADE : BACK UP results/degradation/summary.csv -> summary_seed42_backup.csv
             (first run only, never overwritten). Stream-evaluate each eval seed
             per cell into _progress.csv (append + flush). Merge saved seed=42
             cell values (backup) + fresh seeds -> 3-seed mean & population std,
             write results/degradation/summary.csv. Recompute baseline_contamination
             and the two figures (unless --no_plot).
3. QUALITY : BACK UP results/quality_stratify/summary.csv -> summary_seed42_backup.csv
             (first run only). Stream-evaluate each eval seed per group into
             _progress.csv (append + flush). Merge saved seed=42 group values ->
             3-seed mean & population std, write results/quality_stratify/summary.csv.

Std convention
--------------
All "model accuracy +/-" tables use SAMPLE std (ddof=1, dividing by n-1):
  - run_seeds baseline summary (statistics.stdev)
  - degradation summary (scripts.degradation_sweep, sample)
  - quality summary (this script)
This matches run_seeds.paired_ttest (also stdev) and the conventional ML-paper
reporting of seed variability. Paired *differences* (augmentation delta) likewise
use sample std (ddof=1) -- same convention, fully consistent.

Usage
-----
    # retrain 123/456 + both evals, merging saved seed=42  (RECOMMENDED)
    python -m scripts.retrain_and_eval_3seed --no_wandb

    # only re-run the two evaluations using EXISTING 123/456 checkpoints
    python -m scripts.retrain_and_eval_3seed --no_wandb --skip_training

    # force retrain even if best.pt exists
    python -m scripts.retrain_and_eval_3seed --no_wandb --force_retrain

    # full 12-training rerun (all 3 seeds, no merge):
    python -m scripts.retrain_and_eval_3seed --no_wandb --seeds 42 123 456

Notes
-----
* Training uses config EPOCHS (30) and config LRs -- do NOT pass --epochs so the
  new runs stay comparable to the existing seed=42 baseline numbers in the paper.
* The two backups (summary_seed42_backup.csv) are written automatically on the
  first run; they are never overwritten, so the original seed=42 numbers are
  always recoverable.
* Re-running after a crash is SAFE: progress files are append-only and the script
  resumes from them. No need to delete anything.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.configs import get_config
from src.configs.path_cfgs import TEST_ANN, TEST_IMG_ROOT
from src.quality_flaws import load_flaw_map as _load_csv_flaw_map
from src.metrics import vqa_accuracy

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"
QUAL_OUT = ROOT / "results" / "quality_stratify"
DEGR_OUT = ROOT / "results" / "degradation"

MODELS = ["vgg_lstm_concat", "res50_lstm_concat", "vit_lstm_concat", "convnext_lstm_concat"]
SEEDS = [123, 456]  # default EVAL_SEEDS: seed=42 is RECONSTRUCTED from summary.csv
CORRUPTIONS = ["blur", "noise", "brightness", "jpeg", "occlusion"]
SEVERITIES = [1, 2, 3, 4, 5]
S42 = 42

# Copied verbatim from scripts/quality_stratify.py so the grouping is identical.
FLAW_GROUPS = {
    "blur": "BLR", "bright": "BRT", "dark": "DRK", "obstruction": "OBS",
    "framing": "FRM", "rotated": "ROT", "other": "OTH",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _backup(path: Path):
    """Copy `path` to `<stem>_seed42_backup<ext>` ONCE (never overwrites)."""
    backup = path.with_name(path.stem + "_seed42_backup" + path.suffix)
    if path.exists() and not backup.exists():
        shutil.copy(path, backup)
        print(f"  [backup] {path.name} -> {backup.name}")
    return backup


def _ckpt_of(model, seed):
    return str(CHECKPOINTS / model / f"seed_{seed}" / "best.pt")


def _open_progress(out_dir: Path, name, fields):
    """Open an append-only progress CSV. Returns (file, writer, done_dict).

    `done_dict` maps the composite key to its saved vqa_acc so callers can skip
    re-computing completed cells. The file is never truncated -- new rows are
    appended, so a crash never loses previously written progress.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / name
    done = {}
    if prog_path.exists() and prog_path.stat().st_size > 0:
        with open(prog_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done[_key_from_row(row, fields)] = float(row["vqa_acc"])
        print(f"  [resume] loaded {len(done)} completed cells from {prog_path.name}")
    f = open(prog_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if prog_path.stat().st_size == 0:
        w.writeheader()
    return f, w, done


def _key_from_row(row, fields):
    # fields: degradation -> ('model','seed','corruption','severity','vqa_acc')
    #         quality     -> ('model','seed','group','vqa_acc','n')
    if "severity" in fields:
        return (row["model"], int(row["seed"]), row["corruption"], str(row["severity"]))
    return (row["model"], int(row["seed"]), row["group"])


# ---------------------------------------------------------------------------
# Stage 1 -- training
# ---------------------------------------------------------------------------
def stage_train(models, seeds, force_retrain, no_wandb):
    import torch
    from scripts.train import train_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'#'*70}\n# STAGE 1: TRAIN  (device={device})\n{'#'*70}")
    if device.type != "cuda":
        print("!! WARNING: no CUDA detected -- training will run on CPU and be slow.")

    for model in models:
        for seed in seeds:
            seed_tag = f"seed_{seed}"
            save_dir = str(CHECKPOINTS / model / seed_tag)
            ckpt = os.path.join(save_dir, "best.pt")
            if os.path.exists(ckpt) and not force_retrain:
                print(f"  [skip] {model} seed={seed}: {ckpt} already exists")
                continue
            os.makedirs(save_dir, exist_ok=True)
            log_dir = str(ROOT / "logs" / model / seed_tag)
            print(f"\n>>> TRAIN {model} seed={seed}")
            print(f"    save_dir={save_dir}")
            try:
                train_model(
                    model_name=model,
                    epochs=None,          # use config EPOCHS (30)
                    seed=seed,
                    save_dir=save_dir,
                    log_dir=log_dir,
                    no_wandb=no_wandb,
                )
            except Exception as exc:
                print(f"  [ERROR] training failed for {model} seed={seed}: {exc}")
                continue
            if not os.path.exists(ckpt):
                print(f"  [WARN] no checkpoint produced at {ckpt}")


# ---------------------------------------------------------------------------
# Stage 2 -- synthetic degradation (incremental, append-only, resumable)
# ---------------------------------------------------------------------------
def stage_degradation(no_plot, models, eval_seeds):
    from scripts.run_seeds import evaluate_test
    from scripts.degradation_sweep import compute_baseline_contamination

    merge_s42 = S42 not in eval_seeds
    print(f"\n{'#'*70}\n# STAGE 2: DEGRADATION SWEEP "
          f"(eval_seeds={eval_seeds}, merge_saved_seed42={merge_s42})\n{'#'*70}")
    DEGR_OUT.mkdir(parents=True, exist_ok=True)

    # 1. back up the existing summary.csv (seed=42 source when merging)
    csv_path = DEGR_OUT / "summary.csv"
    backup = _backup(csv_path)
    seed42_cell, seed42_delta, seed42_clean = {}, {}, {}
    if merge_s42 and backup.exists():
        with open(backup, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["model"], row["corruption"], str(row["severity"]))
                if row["corruption"] == "clean":
                    seed42_clean[row["model"]] = float(row["vqa_acc_mean"])
                seed42_cell[key] = float(row["vqa_acc_mean"])
                try:
                    seed42_delta[key] = float(row["delta_acc"])
                except (KeyError, ValueError):
                    seed42_delta[key] = None

    # 2. seed-independent baseline contamination evidence
    compute_baseline_contamination()

    # 3. stream-evaluate, appending one row per cell to _progress.csv
    prog_f, prog_w, done = _open_progress(
        DEGR_OUT, "_progress.csv",
        ["model", "seed", "corruption", "severity", "vqa_acc"])
    accs = defaultdict(lambda: defaultdict(dict))  # accs[model][seed][(corr,sev)] = vqa
    try:
        for model in models:
            for seed in eval_seeds:
                ckpt = _ckpt_of(model, seed)
                if not os.path.exists(ckpt):
                    print(f"  [skip] {model} seed={seed}: no checkpoint {ckpt}")
                    continue
                save_dir = str(CHECKPOINTS / model / f"seed_{seed}")
                # ---- CLEAN ----
                k_clean = (model, seed, "clean", "0")
                if k_clean in done:
                    cv = done[k_clean]
                    print(f"  [skip] {model} seed={seed} CLEAN (cached)")
                else:
                    cv, _ = evaluate_test(model, ckpt, save_dir, split="test",
                                          batch_size=64, no_cache_images=True, logger=None,
                                          degradation=None)
                    prog_w.writerow({"model": model, "seed": seed,
                                     "corruption": "clean", "severity": 0,
                                     "vqa_acc": f"{cv:.4f}"})
                    prog_f.flush()
                    print(f"  seed={seed} CLEAN vqa={cv:.4f}")
                accs[model][seed][("clean", "0")] = cv
                # ---- corrupted cells ----
                for corr in CORRUPTIONS:
                    for sev in SEVERITIES:
                        key = (model, seed, corr, str(sev))
                        if key in done:
                            dv = done[key]
                        else:
                            dv, _ = evaluate_test(model, ckpt, save_dir, split="test",
                                                  batch_size=64, no_cache_images=True,
                                                  logger=None, degradation=corr,
                                                  severity=sev, deg_seed=0)
                            prog_w.writerow({"model": model, "seed": seed,
                                             "corruption": corr, "severity": sev,
                                             "vqa_acc": f"{dv:.4f}"})
                            prog_f.flush()
                        accs[model][seed][(corr, str(sev))] = dv
    finally:
        prog_f.close()
    print(f"  [progress] appended to {DEGR_OUT / '_progress.csv'}")

    # 4. merge -> 3-seed mean & population std, write summary.csv
    rows = []
    for model in models:
        clean_new = [accs[model][s].get(("clean", "0"))
                     for s in eval_seeds if ("clean", "0") in accs[model].get(s, {})]
        clean_new = [v for v in clean_new if v is not None]
        if not clean_new:
            continue
        s42_clean = seed42_clean.get(model)
        if s42_clean is None and merge_s42:
            for corr in CORRUPTIONS:
                c = seed42_cell.get((model, corr, "1"))
                d = seed42_delta.get((model, corr, "1"))
                if c is not None and d is not None:
                    s42_clean = c - d
                    break
        clean_vals = ([s42_clean] if s42_clean is not None else []) + clean_new
        clean_mean = mean(clean_vals)
        for corr in CORRUPTIONS:
            for sev in SEVERITIES:
                vals = []
                for s in eval_seeds:
                    v = accs[model].get(s, {}).get((corr, str(sev)))
                    if v is not None:
                        vals.append(v)
                if merge_s42:
                    s42 = seed42_cell.get((model, corr, str(sev)))
                    if s42 is not None:
                        vals = [s42] + vals
                if not vals:
                    continue
                m = mean(vals)
                sd = stdev(vals) if len(vals) > 1 else 0.0
                delta = m - clean_mean
                rr = m / clean_mean if clean_mean else ""
                rows.append({
                    "model": model, "corruption": corr, "severity": sev,
                    "vqa_acc_mean": m, "vqa_acc_std": sd,
                    "delta_acc": delta, "rel_robustness": rr,
                })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "corruption", "severity",
                    "vqa_acc_mean", "vqa_acc_std", "delta_acc", "rel_robustness"])
        for r in rows:
            rr = "" if r["rel_robustness"] == "" else f"{r['rel_robustness']:.4f}"
            w.writerow([r["model"], r["corruption"], r["severity"],
                        f"{r['vqa_acc_mean']:.4f}", f"{r['vqa_acc_std']:.4f}",
                        f"{r['delta_acc']:+.4f}", rr])
    tag = "3-seed (saved seed=42 + " + str(eval_seeds) + ")" if merge_s42 else \
          f"{len(eval_seeds)}-seed ({eval_seeds})"
    print(f"  -> wrote {csv_path} ({len(rows)} rows, {tag})")

    if not no_plot:
        _draw_degradation_figures(rows, DEGR_OUT)


def _draw_degradation_figures(rows, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"  [skip figures] matplotlib unavailable: {exc}")
        return

    by_model = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_model[r["model"]][r["corruption"]][int(r["severity"])] = (
            r["vqa_acc_mean"], r["rel_robustness"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model in by_model:
        rrs = []
        for sev in SEVERITIES:
            vals = [by_model[model][c][sev][1] for c in CORRUPTIONS
                    if sev in by_model[model][c] and by_model[model][c][sev][1] != ""]
            rrs.append(mean(vals) if vals else float("nan"))
        ax.plot(SEVERITIES, rrs, marker="o", label=model.replace("_lstm_concat", ""))
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Severity"); ax.set_ylabel("Relative Robustness (RR)")
    ax.set_title("Synthetic Degradation -- RR vs Severity (3-seed)")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(out_dir / "severity_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    data, labels = [], []
    for model in by_model:
        row = []
        for c in CORRUPTIONS:
            vals = [by_model[model][c][sev][1] for sev in SEVERITIES
                    if sev in by_model[model][c] and by_model[model][c][sev][1] != ""]
            row.append(mean(vals) if vals else float("nan"))
        data.append(row); labels.append(model.replace("_lstm_concat", ""))
    im = ax.imshow(np.array(data), aspect="auto", cmap="RdYlGn", vmin=0.8, vmax=1.05)
    ax.set_xticks(range(len(CORRUPTIONS))); ax.set_xticklabels(CORRUPTIONS, fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(CORRUPTIONS)):
            ax.text(j, i, f"{data[i][j]:.3f}", ha="center", va="center", fontsize=7)
    ax.set_title("Mean RR over severities (3-seed)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout(); fig.savefig(out_dir / "robustness_heatmap.png", dpi=130); plt.close(fig)
    print("  -> wrote severity_curves.png, robustness_heatmap.png")


# ---------------------------------------------------------------------------
# Stage 3 -- real quality stratification (incremental, append-only, resumable)
# ---------------------------------------------------------------------------
def _run_clean_inference(model, ckpt, pred_dir):
    """Run clean test inference via scripts.test and copy predictions into pred_dir.

    vocab files (answer_vocab.json / question_vocab.json) live in the checkpoint
    dir where train_model saved them, so --save_dir MUST point there. scripts.test
    writes predictions to cfg.OUTPUT_DIR, which we then copy to pred_dir.
    """
    from scripts.test import main as test_main

    pred_path = Path(pred_dir) / "predictions_test.json"
    Path(pred_dir).mkdir(parents=True, exist_ok=True)
    ckpt_dir = os.path.dirname(ckpt)  # checkpoints/<model>/seed_<seed>

    sys.argv = [
        "scripts/test.py",
        "--ckpt", ckpt,
        "--model_name", model,
        "--split", "test",
        "--no_wandb",
        "--no_cache_images",
        "--save_dir", ckpt_dir,
    ]
    try:
        test_main()
    except SystemExit:
        pass

    cfg = get_config(model)
    src = Path(cfg.OUTPUT_DIR) / "predictions_test.json"
    if src.exists():
        shutil.copy(src, pred_path)
        print(f"    -> saved {pred_path}")
    else:
        print(f"    !! expected predictions not found at {src}")


def _assign_group(flaws):
    for grp, key in FLAW_GROUPS.items():
        if flaws.get(key, 0) > 0:
            return grp
    return "clean"


def stage_quality(models, eval_seeds):
    merge_s42 = S42 not in eval_seeds
    print(f"\n{'#'*70}\n# STAGE 3: REAL QUALITY STRATIFICATION "
          f"(eval_seeds={eval_seeds}, merge_saved_seed42={merge_s42})\n{'#'*70}")

    csv_path = QUAL_OUT / "summary.csv"
    backup = _backup(csv_path)
    seed42_group = {}
    if merge_s42 and backup.exists():
        with open(backup, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seed42_group[(row["model"], row["group"])] = float(row["vqa_acc"])

    flaw_map = _load_csv_flaw_map("TEST", local_img_root=TEST_IMG_ROOT)
    with open(TEST_ANN, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    gt_map = {os.path.splitext(a["image"])[0]: a["answers"] for a in annotations}

    # 3. stream-evaluate, appending one row per (model,seed,group)
    prog_f, prog_w, done_q = _open_progress(
        QUAL_OUT, "_progress.csv",
        ["model", "seed", "group", "vqa_acc", "n"])
    accs_q = defaultdict(lambda: defaultdict(dict))  # accs_q[model][seed][grp] = (acc, n)
    try:
        for model in models:
            for seed in eval_seeds:
                ckpt = _ckpt_of(model, seed)
                if not os.path.exists(ckpt):
                    print(f"  [skip] {model} seed={seed}: no checkpoint {ckpt}")
                    continue
                pred_dir = QUAL_OUT / model / f"seed_{seed}"
                pred_path = pred_dir / "predictions_test.json"
                if not pred_path.exists():
                    _run_clean_inference(model, ckpt, str(pred_dir))
                if not pred_path.exists():
                    print(f"  [skip] {model} seed={seed}: inference produced no predictions")
                    continue
                with open(pred_path, "r", encoding="utf-8") as f:
                    preds = json.load(f)

                per_group = defaultdict(list)
                per_group_n = {}
                for pred in preds:
                    stem = os.path.splitext(pred["image"])[0]
                    flaws = flaw_map.get(stem)
                    if flaws is None:
                        continue
                    grp = _assign_group(flaws)
                    gt = gt_map.get(stem, [])
                    if gt:
                        per_group[grp].append(vqa_accuracy(pred["answer"], gt))
                for grp, scores in per_group.items():
                    if not scores:
                        continue
                    acc = sum(scores) / len(scores)
                    n = len(scores)
                    k = (model, seed, grp)
                    if k not in done_q:
                        prog_w.writerow({"model": model, "seed": seed, "group": grp,
                                         "vqa_acc": f"{acc:.4f}", "n": n})
                        prog_f.flush()
                    accs_q[model][seed][grp] = (acc, n)
                print(f"  seed={seed} grouped {len(per_group)} flaw-groups")
    finally:
        prog_f.close()
    print(f"  [progress] appended to {QUAL_OUT / '_progress.csv'}")

    # 4. merge saved seed=42 (from backup) + fresh seeds -> write summary.csv
    QUAL_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in models:
        grps = accs_q.get(model)
        if not grps:
            continue
        # gather per-seed group accs (exclude any sentinel keys)
        seed_vals = defaultdict(list)   # grp -> [acc from each eval seed]
        group_n = {}
        for seed in eval_seeds:
            gmap = grps.get(seed, {})
            for grp, (acc, n) in gmap.items():
                seed_vals[grp].append(acc)
                group_n[grp] = n
        if merge_s42:
            for grp in list(seed_vals.keys()):
                s42 = seed42_group.get((model, grp))
                if s42 is not None:
                    seed_vals[grp] = [s42] + seed_vals[grp]
        clean_means = seed_vals.get("clean")
        clean_acc = mean(clean_means) if clean_means else None
        for grp in ["clean"] + list(FLAW_GROUPS.keys()):
            vals = seed_vals.get(grp)
            if not vals:
                continue
            m_acc = mean(vals)
            sd = stdev(vals) if len(vals) > 1 else 0.0
            delta = (m_acc - clean_acc) if clean_acc is not None else None
            n = group_n.get(grp, "")
            rows.append({
                "model": model, "group": grp, "n": n,
                "vqa_acc_mean": m_acc, "vqa_acc_std": sd,
                "delta_vs_clean_mean": delta,
            })
            print(f"  {model:18s} {grp:12s} n={n:5} "
                  f"acc={m_acc:.4f}±{sd:.4f}"
                  + (f" d={delta:+.4f}" if delta is not None else ""))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "n", "vqa_acc_mean", "vqa_acc_std",
                    "delta_vs_clean_mean"])
        for r in rows:
            d = "" if r["delta_vs_clean_mean"] is None else f"{r['delta_vs_clean_mean']:.4f}"
            w.writerow([r["model"], r["group"], r["n"],
                        f"{r['vqa_acc_mean']:.4f}", f"{r['vqa_acc_std']:.4f}", d])
    tag = "3-seed (saved seed=42 + " + str(eval_seeds) + ")" if merge_s42 else \
          f"{len(eval_seeds)}-seed ({eval_seeds})"
    print(f"  -> wrote {csv_path} ({len(rows)} rows, {tag})")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Retrain 4 LSTM models + merge saved seed=42 into the two "
                    "robustness experiments for a 3-seed estimate. Evaluation is "
                    "incremental and resumable: each cell is appended to "
                    "_progress.csv and a crash loses at most the in-flight cell.")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                    help="Seeds to TRAIN/EVAL. Default [123,456] (seed=42 is read "
                         "from the saved summary.csv). Use --seeds 42 123 456 for a "
                         "full 12-training rerun with no merge.")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--skip_training", action="store_true",
                    help="Skip Stage 1 (assume checkpoints already exist).")
    ap.add_argument("--force_retrain", action="store_true",
                    help="Retrain even if best.pt already exists.")
    ap.add_argument("--no_plot", action="store_true",
                    help="Skip degradation figures (faster).")
    args = ap.parse_args()

    if not args.skip_training:
        stage_train(args.models, args.seeds, args.force_retrain, args.no_wandb)
    else:
        print("[skip_training] Stage 1 omitted.")

    stage_degradation(args.no_plot, args.models, args.seeds)
    stage_quality(args.models, args.seeds)
    print("\nDONE. Degradation & quality stratification now at 3-seed estimate.")


if __name__ == "__main__":
    main()
