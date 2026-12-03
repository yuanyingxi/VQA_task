"""
Explain synthetic-blur RR>1 via unanswerable prediction / GT answerability.

1) CPU: from existing clean preds, report pred-unanswerable rate by native group
   and by GT answerability.
2) GPU (optional): for available checkpoints, compare clean vs synthetic blur
   severity-5: Acc, pred-unanswerable rate, Acc on GT-answerable / GT-unanswerable.

Usage:
  python -m scripts.revision_blur_mechanism              # CPU only
  python -m scripts.revision_blur_mechanism --run_gpu    # + blur-5 inference
  python -m scripts.revision_blur_mechanism --run_gpu --models vit_lstm_concat
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.configs import get_config
from src.configs.path_cfgs import TEST_ANN, TEST_IMG_ROOT
from src.dataset import VizWizVQADataset
from src.engine import predict
from src.metrics import vqa_accuracy
from src.augmentation import build_val_transform, build_eval_transform_with_degradation
from src.quality_flaws import load_flaw_map as _load_csv_flaw_map
from scripts.train import _get_model_class
from scripts.revision_controls import (
    DEFAULT_PRIORITY,
    MODELS,
    MODEL_SHORT,
    assign_exclusive,
    load_gt,
    pred_paths,
    mean_std,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "revision"


def analyze_clean_pred_unans():
    """CPU analysis on existing clean predictions."""
    gt_map = load_gt()
    flaw_map = _load_csv_flaw_map("TEST", local_img_root=TEST_IMG_ROOT)
    rows = []
    for model in MODELS:
        seed_group = defaultdict(lambda: defaultdict(list))  # seed -> group -> rates proxy
        seed_by_ans = defaultdict(lambda: {"ans": [], "unans": []})
        for seed, path in pred_paths(model):
            with open(path, "r", encoding="utf-8") as f:
                preds = json.load(f)
            grp_pred_unans = defaultdict(list)
            for pred in preds:
                stem = os.path.splitext(pred["image"])[0]
                flaws = flaw_map.get(stem)
                g = gt_map.get(stem)
                if flaws is None or g is None:
                    continue
                pred_u = pred["answer"].strip().lower() == "unanswerable"
                group = assign_exclusive(flaws, DEFAULT_PRIORITY)
                grp_pred_unans[group].append(1.0 if pred_u else 0.0)
                key = "ans" if g["answerable"] == 1 else "unans"
                seed_by_ans[seed][key].append(1.0 if pred_u else 0.0)
            for group, vals in grp_pred_unans.items():
                seed_group[seed][group] = sum(vals) / len(vals)

        for group in ["clean"] + [n for n, _ in DEFAULT_PRIORITY]:
            rates = [seed_group[s][group] for s in seed_group if group in seed_group[s]]
            if not rates:
                continue
            m, s = mean_std(rates)
            rows.append({
                "model": model,
                "model_short": MODEL_SHORT[model],
                "slice": f"group:{group}",
                "pred_unanswerable_rate_mean": m,
                "pred_unanswerable_rate_std": s,
            })
        for tag in ("ans", "unans"):
            rates = []
            for seed in seed_by_ans:
                vals = seed_by_ans[seed][tag]
                if vals:
                    rates.append(sum(vals) / len(vals))
            if rates:
                m, s = mean_std(rates)
                rows.append({
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "slice": f"gt_{'answerable' if tag=='ans' else 'unanswerable'}",
                    "pred_unanswerable_rate_mean": m,
                    "pred_unanswerable_rate_std": s,
                })
    return rows


def _load_model(model_name, ckpt, save_dir, device):
    checkpoint = torch.load(ckpt, map_location="cpu")
    with open(os.path.join(save_dir, "answer_vocab.json"), "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    answer_to_idx = vocab_data["answer_to_idx"]
    idx_to_answer = {int(k): v for k, v in vocab_data["idx_to_answer"].items()}
    with open(os.path.join(save_dir, "question_vocab.json"), "r", encoding="utf-8") as f:
        word_to_idx = json.load(f)
    cfg = get_config(model_name)
    use_tf = hasattr(cfg, "TEXT_ENCODER")
    ModelClass = _get_model_class(model_name)
    model = ModelClass(vocab_size=len(word_to_idx), num_answers=len(answer_to_idx))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, idx_to_answer, answer_to_idx, word_to_idx, cfg


def summarize_condition(preds, gt_map, tag):
    scores_all, scores_ans, scores_unans = [], [], []
    pred_u_all, pred_u_ans, pred_u_unans = [], [], []
    for pred in preds:
        stem = os.path.splitext(pred["image"])[0]
        g = gt_map.get(stem)
        if g is None:
            continue
        sc = vqa_accuracy(pred["answer"], g["answers"])
        pu = pred["answer"].strip().lower() == "unanswerable"
        scores_all.append(sc)
        pred_u_all.append(1.0 if pu else 0.0)
        if g["answerable"] == 1:
            scores_ans.append(sc)
            pred_u_ans.append(1.0 if pu else 0.0)
        else:
            scores_unans.append(sc)
            pred_u_unans.append(1.0 if pu else 0.0)
    def avg(xs):
        return sum(xs) / len(xs) if xs else None
    return {
        "condition": tag,
        "n": len(scores_all),
        "acc_all": avg(scores_all),
        "acc_answerable": avg(scores_ans),
        "acc_unanswerable_gt": avg(scores_unans),
        "pred_unans_rate_all": avg(pred_u_all),
        "pred_unans_rate_on_answerable": avg(pred_u_ans),
        "pred_unans_rate_on_unanswerable": avg(pred_u_unans),
    }


def run_gpu(models, severity=5, seed=123, bs=64, num_workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_map = load_gt()
    rows = []
    # Prefer Windows-safe start method for workers.
    try:
        import torch.multiprocessing as mp
        mp.set_sharing_strategy("file_system")
    except Exception:
        pass

    for model_name in models:
        save_dir = str(ROOT / "checkpoints" / model_name / f"seed_{seed}")
        ckpt = os.path.join(save_dir, "best.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] missing {ckpt}", flush=True)
            continue
        print(f"[gpu] {model_name} seed={seed} clean + blur/{severity} "
              f"(bs={bs}, workers={num_workers})", flush=True)
        model, idx_to_answer, answer_to_idx, word_to_idx, cfg = _load_model(
            model_name, ckpt, save_dir, device
        )

        def run(transform, tag):
            use_tf = hasattr(cfg, "TEXT_ENCODER")
            dataset = VizWizVQADataset(
                ann_path=TEST_ANN,
                img_root=TEST_IMG_ROOT,
                answer_to_idx=answer_to_idx,
                word_to_idx=word_to_idx,
                transform=transform,
                max_samples=None,
                use_tf_text_encoder=use_tf,
                text_encoder_name=getattr(cfg, "TEXT_ENCODER", None),
                text_max_len=getattr(cfg, "TEXT_MAX_LEN", None),
                cache_images=False,
            )
            loader = DataLoader(
                dataset,
                batch_size=bs,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=(num_workers > 0),
            )
            print(f"  -> infer {tag} ...", flush=True)
            preds = predict(model, loader, device, idx_to_answer)
            out_path = OUT_DIR / "blur_preds" / model_name / f"seed_{seed}_{tag}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(preds, f)
            stats = summarize_condition(preds, gt_map, tag)
            stats.update({
                "model": model_name,
                "model_short": MODEL_SHORT[model_name],
                "seed": seed,
            })
            print(
                f"  <- {tag}: acc={stats['acc_all']:.4f} "
                f"predU={stats['pred_unans_rate_all']:.4f}",
                flush=True,
            )
            return stats

        # Reuse existing clean preds when available to save GPU time.
        clean_path = OUT_DIR / "blur_preds" / model_name / f"seed_{seed}_clean.json"
        if clean_path.exists():
            print(f"  [reuse] {clean_path}", flush=True)
            with open(clean_path, "r", encoding="utf-8") as f:
                clean_preds = json.load(f)
            clean_stats = summarize_condition(clean_preds, gt_map, "clean")
            clean_stats.update({
                "model": model_name,
                "model_short": MODEL_SHORT[model_name],
                "seed": seed,
            })
            rows.append(clean_stats)
        else:
            rows.append(run(build_val_transform(), "clean"))

        blur_tag = f"blur_s{severity}"
        blur_path = OUT_DIR / "blur_preds" / model_name / f"seed_{seed}_{blur_tag}.json"
        if blur_path.exists():
            print(f"  [reuse] {blur_path}", flush=True)
            with open(blur_path, "r", encoding="utf-8") as f:
                blur_preds = json.load(f)
            blur_stats = summarize_condition(blur_preds, gt_map, blur_tag)
            blur_stats.update({
                "model": model_name,
                "model_short": MODEL_SHORT[model_name],
                "seed": seed,
            })
            rows.append(blur_stats)
        else:
            rows.append(run(
                build_eval_transform_with_degradation("blur", severity, seed=0),
                blur_tag,
            ))

        del model
        torch.cuda.empty_cache()
    return rows


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[done] wrote {path} ({len(rows)} rows)")


def write_md(clean_rows, gpu_rows):
    path = OUT_DIR / "blur_mechanism.md"
    lines = ["# Synthetic blur / unanswerable mechanism\n"]
    lines.append("## Clean-test predicted-unanswerable rates (existing preds)\n")
    lines.append("| Model | Slice | Pred-unans rate (%) |")
    lines.append("|---|---|---:|")
    for r in clean_rows:
        lines.append(
            f"| {r['model_short']} | {r['slice']} | {100*r['pred_unanswerable_rate_mean']:.2f} |"
        )
    if gpu_rows:
        lines.append("\n## Clean vs synthetic blur (GPU)\n")
        lines.append(
            "| Model | Cond | Acc all | Acc ans | Acc unans-GT | "
            "PredU all | PredU on-ans | PredU on-unans |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in gpu_rows:
            def p(x):
                return "NA" if x is None else f"{100*x:.2f}"
            lines.append(
                f"| {r['model_short']} | {r['condition']} | {p(r['acc_all'])} | "
                f"{p(r['acc_answerable'])} | {p(r['acc_unanswerable_gt'])} | "
                f"{p(r['pred_unans_rate_all'])} | {p(r['pred_unans_rate_on_answerable'])} | "
                f"{p(r['pred_unans_rate_on_unanswerable'])} |"
            )
        lines.append(
            "\nInterpretation: if blur raises Acc mainly via higher Acc on "
            "GT-unanswerable items and/or higher pred-unanswerable rate, the "
            "RR>1 pattern is an answerability artifact rather than true robustness.\n"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_gpu", action="store_true")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_rows = analyze_clean_pred_unans()
    write_csv(
        OUT_DIR / "clean_pred_unanswerable_rates.csv",
        clean_rows,
        ["model", "model_short", "slice", "pred_unanswerable_rate_mean", "pred_unanswerable_rate_std"],
    )

    gpu_rows = []
    if args.run_gpu:
        gpu_rows = run_gpu(
            args.models,
            severity=args.severity,
            seed=args.seed,
            bs=args.batch_size,
            num_workers=args.num_workers,
        )
        write_csv(
            OUT_DIR / "synthetic_blur_answerability.csv",
            gpu_rows,
            [
                "model", "model_short", "seed", "condition", "n",
                "acc_all", "acc_answerable", "acc_unanswerable_gt",
                "pred_unans_rate_all", "pred_unans_rate_on_answerable",
                "pred_unans_rate_on_unanswerable",
            ],
        )
    write_md(clean_rows, gpu_rows)


if __name__ == "__main__":
    main()
