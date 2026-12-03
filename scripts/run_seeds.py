"""
Multi-seed, paired-comparison runner for VQA experiments.

Usage
-----
    # default fixed seed set [42,123,456,789,101]; override with --seeds
    python -m scripts.run_seeds --models vgg_lstm_concat convnext_deberta_concat --no_wandb

    # run all 8 data augmentation variants (Section 3.4 experiments)
    python -m scripts.run_seeds --models vgg_lstm_concat convnext_deberta_concat \
        --augmentation --no_wandb

What it does
------------
* For each model and each seed, calls ``train_model(...)`` (which internally
  calls ``set_seed(seed)``, so seed=42 exactly reproduces the original run)
  and then evaluates the held-out test split. Each seed gets its own
  checkpoint dir so ``best.pt`` is never overwritten.
* Logs per-seed VQA Accuracy / SBERT to a file (and optionally W&B).
* After all models finish, performs **paired t-tests** between every pair of
  models over their shared seeds, reporting ``Δmean ± std`` and a p-value.
  This is the statistically rigorous comparison an Evaluations & Datasets
  track expects.

No existing file is modified; this script only orchestrates train_model and
reuses the evaluation logic from scripts.test.
"""
import argparse
import json
import os
import sys
import statistics as st
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Fixed seed set used unless the CLI overrides it. seed=42 reproduces the
# original single-run experiment; the rest add variance estimates.
# Hardcoded to 3 seeds for this study.
DEFAULT_SEEDS = [42, 123, 456]

# All 8 data augmentation variants from Section 3.4 (Table 2).
# AUGMENTATIONS = ["random_crop", "random_rotation",
#                  "sharpen", "gaussian_blur", "autocontrast", "clahe",
#                  "cutmix", "mixup"]

AUGMENTATIONS = ["cutmix", "mixup", ]

 
# --------------------------------------------------------------------------- 
# Reuse evaluation logic from scripts.test (kept identical, no edits there)
# ---------------------------------------------------------------------------
def evaluate_test(model_name, ckpt_path, save_dir, split="test",
                  batch_size=64, no_cache_images=True, logger=None,
                  degradation=None, severity=1, deg_seed=0, transform=None):
    """Replicates scripts/test.py eval (VQA Acc + SBERT) for a given ckpt.

    If ``degradation`` is given, the eval transform applies that test-time
    corruption before ToTensor/Normalize. If ``transform`` is supplied it is
    used directly (overrides both). Default (no args) = clean val transform,
    identical to prior behaviour.
    """
    from src.configs import get_config
    from src.configs.path_cfgs import (
        VAL_ANN, TEST_ANN, VAL_IMG_ROOT, TEST_IMG_ROOT,
    )
    from src.dataset import VizWizVQADataset
    from src.engine import predict
    from src.metrics import vqa_accuracy, sbert_similarity
    from src.augmentation import (
        build_val_transform, build_eval_transform_with_degradation,
    )
    from scripts.train import _get_model_class

    cfg = get_config(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    with open(os.path.join(save_dir, "answer_vocab.json"), "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    answer_to_idx = vocab_data["answer_to_idx"]
    idx_to_answer = {int(k): v for k, v in vocab_data["idx_to_answer"].items()}
    num_answers = len(answer_to_idx)
    with open(os.path.join(save_dir, "question_vocab.json"), "r", encoding="utf-8") as f:
        word_to_idx = json.load(f)

    ann_path = VAL_ANN if split == "val" else TEST_ANN
    img_root = VAL_IMG_ROOT if split == "val" else TEST_IMG_ROOT

    if transform is not None:
        pass
    elif degradation is not None:
        transform = build_eval_transform_with_degradation(
            degradation, severity, seed=deg_seed)
    else:
        transform = build_val_transform()
    use_tf = hasattr(cfg, "TEXT_ENCODER")
    text_encoder_name = getattr(cfg, "TEXT_ENCODER", None)
    text_max_len = getattr(cfg, "TEXT_MAX_LEN", None)
    dataset = VizWizVQADataset(
        ann_path=ann_path, img_root=img_root,
        answer_to_idx=answer_to_idx, word_to_idx=word_to_idx,
        transform=transform, max_samples=None,
        use_tf_text_encoder=use_tf, text_encoder_name=text_encoder_name,
        text_max_len=text_max_len, cache_images=not no_cache_images,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY)

    ModelClass = _get_model_class(model_name)
    model = ModelClass(vocab_size=len(word_to_idx), num_answers=num_answers)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    predictions = predict(model, loader, device, idx_to_answer)

    with open(ann_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    gt_map = {os.path.splitext(a["image"])[0]: a["answers"] for a in annotations}

    from src.utils import AverageMeter
    vqa_meter, sbert_meter = AverageMeter(), AverageMeter()
    for pred in predictions:
        gt = gt_map.get(pred["image"], [])
        if gt:
            vqa_meter.update(vqa_accuracy(pred["answer"], gt), 1)
            sbert_meter.update(sbert_similarity(pred["answer"], gt), 1)
    if logger:
        logger.info("%s  VQA Acc=%.4f  SBERT=%.4f", split, vqa_meter.avg, sbert_meter.avg)
    return vqa_meter.avg, sbert_meter.avg


def paired_ttest(a_vals, b_vals):
    """Paired t-test on two equal-length lists. Returns (mean_diff, std_diff, t, p, df).

    Uses the sample standard deviation (ddof=1, dividing by n-1) for the
    standard error, as is standard for a paired Student's t-test.
    """
    from math import sqrt
    import statistics as _st
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    if n < 2:
        return None
    md = _st.mean(diffs)
    sd = _st.stdev(diffs)
    if sd == 0:
        return md, 0.0, float("inf"), 0.0, n - 1
    se = sd / sqrt(n)
    t = md / se
    # two-sided p-value via Student's t CDF (scipy may be absent -> fall back)
    try:
        from scipy import stats
        p = 2 * (1 - stats.t.cdf(abs(t), df=n - 1))
    except Exception:
        p = float("nan")
    return md, sd, t, p, n - 1


def run_augmentation_sweep(args, root, seeds):
    """Run all 8 augmentation variants, self-compared vs no-aug baseline."""
    from src.utils import get_logger, now_str

    for model_name in args.models:
        summary_dir = root / "results" / "run_seeds_summary" / "augment"
        os.makedirs(str(summary_dir), exist_ok=True)
        json_path = summary_dir / f"{model_name}.json"
        txt_path = summary_dir / f"{model_name}.txt"

        # Load existing .json to locate baseline (no-aug) per-seed data
        all_runs = {}
        if json_path.exists():
            try:
                with open(str(json_path), "r", encoding="utf-8") as f:
                    all_runs = json.load(f)
            except Exception:
                all_runs = {}
        baseline_per_seed = {}
        for run_data in all_runs.values():
            if run_data.get("augmentation") is None and run_data.get("model") == model_name:
                baseline_per_seed = {int(s): tuple(v) for s, v in
                                     run_data.get("per_seed", {}).items()}
                break
        if not baseline_per_seed:
            print(f"  WARNING: no baseline entry for {model_name} in {json_path}. "
                  f"Self-comparison will be skipped but training proceeds.")

        for aug in AUGMENTATIONS:
            print(f"\n{'=' * 70}\n{model_name}  aug={aug}\n{'=' * 70}")
            aug_dir = root / "checkpoints" / model_name / f"aug_{aug}"
            log_base = root / "logs" / model_name / f"run_seeds_aug_{aug}"
            logger = get_logger(
                f"run_seeds_{model_name}_{aug}",
                log_file=str(log_base / "run_seeds.log"),
            )
            per_seed = {}
            for seed in seeds:
                save_dir = str(aug_dir / f"seed_{seed}")
                ckpt = os.path.join(save_dir, "best.pt")
                os.makedirs(save_dir, exist_ok=True)
                logger.info(">>> seed=%d  aug=%s  save_dir=%s", seed, aug, save_dir)
                val_acc = 0.0
                try:
                    val_acc = __import__("scripts.train", fromlist=["train_model"]).train_model(
                        model_name=model_name,
                        epochs=args.epochs,
                        seed=seed,
                        augmentation=aug,
                        save_dir=save_dir,
                        log_dir=str(log_base / f"seed_{seed}"),
                        no_wandb=args.no_wandb,
                    )
                except Exception as exc:
                    logger.exception("Training failed for %s aug=%s seed=%d: %s",
                                     model_name, aug, seed, exc)
                    continue
                if not os.path.exists(ckpt):
                    logger.warning("No checkpoint at %s, skipping eval", ckpt)
                    continue
                test_vqa, test_sbert = evaluate_test(
                    model_name, ckpt, save_dir,
                    split="test", batch_size=args.batch_size or 64,
                    no_cache_images=True, logger=logger,
                )
                per_seed[seed] = (test_vqa, test_sbert, val_acc)
                logger.info("seed=%d -> val=%.4f test_vqa=%.4f test_sbert=%.4f",
                            seed, val_acc, test_vqa, test_sbert)
                print(f"  seed={seed:>4}  val={val_acc:.4f}  "
                      f"test_vqa={test_vqa:.4f}  test_sbert={test_sbert:.4f}")

            if not per_seed:
                print(f"  No successful seeds, skipping.")
                continue

            tvqa = [v[0] for v in per_seed.values()]
            tsbe = [v[1] for v in per_seed.values()]
            mean_vqa, std_vqa = st.mean(tvqa), st.stdev(tvqa)
            mean_sbe, std_sbe = st.mean(tsbe), st.stdev(tsbe)

            # Self-comparison (aug vs same model, no aug)
            self_res = None
            if baseline_per_seed:
                shared = sorted(s for s in per_seed if s in baseline_per_seed)
                if len(shared) >= 2:
                    a_vals = [per_seed[s][0] for s in shared]
                    b_vals = [baseline_per_seed[s][0] for s in shared]
                    res = paired_ttest(a_vals, b_vals)
                    if res:
                        md, sd, t, p_val, df = res
                        self_res = dict(shared_seeds=shared, delta_vqa_mean=md,
                                        delta_vqa_std=sd, t_stat=t, p_value=p_val, df=df)

            # Print
            line = (f"  {aug:24s}  VQA={mean_vqa:.4f}±{std_vqa:.4f}  "
                    f"SBERT={mean_sbe:.4f}±{std_sbe:.4f}")
            if self_res:
                r = self_res
                better = ">" if r["delta_vqa_mean"] > 0 else "<"
                line += (f"\n    self-compare (aug vs none, n={len(r['shared_seeds'])}): "
                         f"ΔVQA={r['delta_vqa_mean']:+.4f}±{r['delta_vqa_std']:.4f}  "
                         f"t={r['t_stat']:.3f}  p={r['p_value']:.4f}  aug {better} none")
            print(line)

            # Persist
            ts = now_str()
            payload = dict(run_id=ts, model=model_name, augmentation=aug,
                           seeds=list(per_seed.keys()),
                           test_vqa_mean=mean_vqa, test_vqa_std=std_vqa,
                           test_sbert_mean=mean_sbe, test_sbert_std=std_sbe,
                           per_seed={str(k): list(v) for k, v in per_seed.items()})
            if self_res:
                payload["self_compare"] = self_res
            all_runs[ts] = payload
            with open(str(json_path), "w", encoding="utf-8") as f:
                json.dump(all_runs, f, indent=2, ensure_ascii=False)

            txt_lines = [
                "",
                "─" * 70,
                f"RUN {ts}  model={model_name}  aug={aug}  seeds={list(per_seed.keys())}",
                "─" * 70,
                f"  {aug:24s}  VQA={mean_vqa:.4f}±{std_vqa:.4f}  "
                f"SBERT={mean_sbe:.4f}±{std_sbe:.4f}",
                "    per-seed VQA: " + ", ".join(
                    f"{k}={v[0]:.4f}" for k, v in per_seed.items()),
            ]
            if self_res:
                r = self_res
                txt_lines.append(
                    f"    self-compare (aug vs none, n={len(r['shared_seeds'])}): "
                    f"ΔVQA={r['delta_vqa_mean']:+.4f}±{r['delta_vqa_std']:.4f}  "
                    f"t={r['t_stat']:.3f}  p={r['p_value']:.4f}")
            with open(str(txt_path), "a", encoding="utf-8") as f:
                f.write("\n".join(txt_lines) + "\n")

        print(f"\nResults for {model_name}:\n  {json_path}\n  {txt_path} (appended)")
    print("\nAugmentation sweep complete.")


def main():
    ap = argparse.ArgumentParser(description="Multi-seed paired VQA runner")
    ap.add_argument("--models", nargs="+", required=True,
                    help="Model names, e.g. vgg_lstm_concat convnext_deberta_concat")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                    help="Random seeds (default: 42 123 456 789 101)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--augmentation", action="store_true",
                     help="Run all 8 data augmentation variants (instead of single baseline)")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--no_wandb", action="store_true")
    args = ap.parse_args()

    from src.configs import get_config
    from src.utils import get_logger, now_str

    root = Path(get_config(args.models[0]).PROJECT_ROOT)
    seeds = args.seeds

    # ---- augmentation mode: all 8 variants, self-compared vs no-aug baseline ----
    if args.augmentation:
        run_augmentation_sweep(args, root, seeds)
        return

    # results[model] = {seed: (test_vqa, test_sbert, val_vqa)}
    results = {}

    for model_name in args.models:
        print(f"\n{'='*70}\nMODEL: {model_name}\n{'='*70}")
        log_dir = str(root / "logs" / model_name / "run_seeds")
        logger = get_logger(f"run_seeds_{model_name}",
                            log_file=os.path.join(log_dir, "run_seeds.log"))
        per_seed = {}
        for seed in seeds:
            seed_tag = f"seed_{seed}"
            save_dir = str(root / "checkpoints" / model_name / seed_tag)
            ckpt = os.path.join(save_dir, "best.pt")

            logger.info(">>> seed=%d  save_dir=%s", seed, save_dir)
            val_acc = 0.0
            # train_model calls set_seed(seed) internally -> seed=42 reproduces origin
            try:
                val_acc = __import__("scripts.train", fromlist=["train_model"]) \
                    .train_model(
                        model_name=model_name,
                        epochs=args.epochs,
                        seed=seed,
                        augmentation=args.augmentation,
                        save_dir=save_dir,
                        log_dir=str(root / "logs" / model_name / seed_tag),
                        no_wandb=args.no_wandb,
                    )
            except Exception as exc:  # keep going so one failure doesn't kill the sweep
                logger.exception("Training failed for %s seed=%d: %s", model_name, seed, exc)
                continue

            if not os.path.exists(ckpt):
                logger.warning("No checkpoint at %s, skipping eval", ckpt)
                continue

            test_vqa, test_sbert = evaluate_test(
                model_name, ckpt, save_dir,
                split="test", batch_size=args.batch_size or 64,
                no_cache_images=True, logger=logger,
            )
            per_seed[seed] = (test_vqa, test_sbert, val_acc)
            logger.info("seed=%d -> val=%.4f test_vqa=%.4f test_sbert=%.4f",
                        seed, val_acc, test_vqa, test_sbert)
            print(f"  seed={seed:>4}  val={val_acc:.4f}  "
                  f"test_vqa={test_vqa:.4f}  test_sbert={test_sbert:.4f}")

        results[model_name] = per_seed

    # ---- aggregate per model ----
    print(f"\n{'='*70}\nPER-MODEL SUMMARY (seeds={seeds})\n{'='*70}")
    summary = {}
    for model_name, per_seed in results.items():
        if not per_seed:
            continue
        tvqa = [v[0] for v in per_seed.values()]
        tsbe = [v[1] for v in per_seed.values()]
        summary[model_name] = {
            "seeds": list(per_seed.keys()),
            "test_vqa_mean": st.mean(tvqa),
            "test_vqa_std": st.stdev(tvqa),
            "test_sbert_mean": st.mean(tsbe),
            "test_sbert_std": st.stdev(tsbe),
            "per_seed": per_seed,
        }
        print(f"{model_name:32s}  VQA={st.mean(tvqa):.4f}±{st.stdev(tvqa):.4f}"
              f"  SBERT={st.mean(tsbe):.4f}±{st.stdev(tsbe):.4f}")

    # ---- paired t-tests: every model vs the fixed baseline (vgg_lstm_concat) ----
    # Each model's result is compared ONLY against the baseline, and the
    # comparison is written under that model's own summary block.
    BASELINE_MODEL = "vgg_lstm_concat"
    print(f"\n{'='*70}\nPAIRED COMPARISONS vs BASELINE ({BASELINE_MODEL})\n{'='*70}")

    # baseline per-seed VQA, loaded from its checkpoints if available, else
    # recovered from the already-written summary.txt (reliable: it prints an
    # explicit "per-seed VQA:" line) or, as a last resort, summary.json.
    # NOTE: per_seed array layout is NOT consistent across runs (some store
    # [val, test_vqa, sbert], others [test_vqa, sbert, ...]), so we never rely
    # on a fixed index -- we parse the txt, which is unambiguous.
    baseline_vals = {}
    if BASELINE_MODEL in results and results[BASELINE_MODEL]:
        baseline_vals = {s: results[BASELINE_MODEL][s][0]
                         for s in results[BASELINE_MODEL]}
    else:
        aug_tag = args.augmentation or "baseline"
        summary_txt_path = str(
            root / "results" / "run_seeds_summary" / aug_tag / "summary.txt")
        if os.path.exists(summary_txt_path):
            try:
                import re as _re
                with open(summary_txt_path, "r", encoding="utf-8") as f:
                    _txt = f.read()
                # find the baseline model's per-seed VQA line
                _m = _re.search(
                    r"^\s*" + _re.escape(BASELINE_MODEL) +
                    r"\s+VQA=.*\n\s*per-seed VQA:\s*(.+)", _txt, _re.M)
                if _m:
                    baseline_vals = {int(s): float(v)
                                     for s, v in _re.findall(
                                         r"(\d+)=([0-9.]+)", _m.group(1))}
            except Exception:
                pass
        # fallback: summary.json (uses index 0; may be wrong if layout differs)
        if not baseline_vals:
            summary_json_path = str(
                root / "results" / "run_seeds_summary" / aug_tag / "summary.json")
            if os.path.exists(summary_json_path):
                try:
                    with open(summary_json_path, "r", encoding="utf-8") as f:
                        prev = json.load(f)
                    for run in prev.values():
                        if run.get("augmentation") in (None, args.augmentation,
                                                        aug_tag):
                            for m, mp in run["per_model"].items():
                                if m == BASELINE_MODEL:
                                    baseline_vals = {int(s): float(v[0])
                                                     for s, v in mp["per_seed"].items()}
                                    break
                        if baseline_vals:
                            break
                except Exception:
                    pass

    paired = {}  # model_name -> comparison dict (vs baseline)
    baseline_seeds = set(baseline_vals.keys())
    for m, per_seed in results.items():
        if m == BASELINE_MODEL or not per_seed:
            continue
        shared = [s for s in per_seed if s in baseline_seeds]
        if len(shared) < 2:
            print(f"{m} vs {BASELINE_MODEL}: not enough shared seeds ({shared})")
            paired[m] = {"note": "not enough shared seeds",
                         "shared_seeds": shared, "baseline": BASELINE_MODEL}
            continue
        a_vals = [per_seed[s][0] for s in shared]          # this model
        b_vals = [baseline_vals[s] for s in shared]        # baseline
        res = paired_ttest(a_vals, b_vals)
        if res is None:
            continue
        md, sd, t, p, df = res
        better = ">" if md > 0 else "<"
        line = (f"{m} - {BASELINE_MODEL} (n={len(shared)}): "
                f"ΔVQA={md:+.4f}±{sd:.4f}  t={t:.3f}  p={p:.4f} "
                f"-> {m} {better} {BASELINE_MODEL}")
        print(line)
        paired[m] = {
            "model_a": m, "model_b": BASELINE_MODEL, "shared_seeds": shared,
            "delta_vqa_mean": md, "delta_vqa_std": sd,
            "t_stat": t, "p_value": p, "df": df,
            "better": m if md > 0 else BASELINE_MODEL,
        }

    # ---- persist results to disk: one summary only (json merged + txt appended) ----
    # Detailed per-seed logs already live in logs/<model>/run_seeds/, so here we
    # keep just a single consolidated summary (no per-run scatter files).
    out_dir = str(root / "results" / "run_seeds_summary")
    os.makedirs(out_dir, exist_ok=True)
    aug_tag = args.augmentation or "baseline"
    out_dir = os.path.join(out_dir, aug_tag)
    os.makedirs(out_dir, exist_ok=True)

    ts = now_str()
    run_payload = {
        "run_id": ts,
        "models": args.models,
        "seeds": list(seeds),
        "augmentation": args.augmentation,
        "baseline_model": BASELINE_MODEL,
        "per_model": {m: {
            "seeds": s["seeds"],
            "test_vqa_mean": s["test_vqa_mean"],
            "test_vqa_std": s["test_vqa_std"],
            "test_sbert_mean": s["test_sbert_mean"],
            "test_sbert_std": s["test_sbert_std"],
            "per_seed": {str(k): list(v) for k, v in s["per_seed"].items()},
        } for m, s in summary.items()},
        "paired_vs_baseline": paired,
    }

    # (1) summary.json — merged accumulator across runs (one file, no scatter)
    summary_json_path = os.path.join(out_dir, "summary.json")
    all_runs = {}
    if os.path.exists(summary_json_path):
        try:
            with open(summary_json_path, "r", encoding="utf-8") as f:
                all_runs = json.load(f)
        except Exception:
            all_runs = {}
    all_runs[ts] = run_payload
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(all_runs, f, indent=2, ensure_ascii=False)

    # (2) summary.txt — APPENDED (not overwritten).
    # Each model block gets its own paired comparison line(s) under it.
    txt_path = os.path.join(out_dir, "summary.txt")
    lines_out = []
    lines_out.append("\n" + "=" * 70)
    lines_out.append(f"RUN {ts}  (augmentation={aug_tag})  seeds={list(seeds)}")
    lines_out.append("=" * 70)
    lines_out.append("PER-MODEL (test split):")
    for m, s in summary.items():
        lines_out.append(
            f"  {m:32s}  VQA={s['test_vqa_mean']:.4f}±{s['test_vqa_std']:.4f}"
            f"  SBERT={s['test_sbert_mean']:.4f}±{s['test_sbert_std']:.4f}")
        lines_out.append(f"    per-seed VQA: " + ", ".join(
            f"{k}={v[0]:.4f}" for k, v in s["per_seed"].items()))
        # paired comparison written under THIS model's block (skip baseline itself)
        if m == BASELINE_MODEL:
            continue
        pc = paired.get(m)
        lines_out.append("  PAIRED vs baseline:")
        if pc is None or "note" in pc:
            note = (pc or {}).get("note", "no comparison available")
            lines_out.append(f"    {note}")
        else:
            lines_out.append(
                f"    {pc['model_a']} - {pc['model_b']} (n={len(pc['shared_seeds'])}): "
                f"ΔVQA={pc['delta_vqa_mean']:+.4f}  sd(diff)={pc['delta_vqa_std']:.4f}  "
                f"t={pc['t_stat']:.3f}  p={pc['p_value']:.4f}")
    with open(txt_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + "\n")

    print(f"\nResults written to:\n  {summary_json_path}\n  {txt_path} (appended)")

    # ---- optional W&B summary run (separate from per-seed runs) ----
    if not args.no_wandb:
        from src.wb_utils import init_wandb, log_wandb, finish_wandb
        wb = init_wandb(
            project=os.environ.get("WANDB_PROJECT", "vizwiz-vqa"),
            run_name="run_seeds_summary",
            config={"models": args.models, "seeds": seeds,
                    "augmentation": args.augmentation},
            tags=["run_seeds", "summary"],
            job_type="summary",
        )
        if wb:
            for model_name, s in summary.items():
                log_wandb({
                    f"{model_name}/test_vqa_mean": s["test_vqa_mean"],
                    f"{model_name}/test_vqa_std": s["test_vqa_std"],
                    f"{model_name}/test_sbert_mean": s["test_sbert_mean"],
                    f"{model_name}/test_sbert_std": s["test_sbert_std"],
                })
            finish_wandb()

    print("\nDone.")


if __name__ == "__main__":
    main()
