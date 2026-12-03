"""
WACV-R2 revision controls for native-quality analysis.

Addresses reviewer/AC concerns:
  1) Answerability confounding (answerable-only Acc + unanswerable rate by group)
  2) Multi-label one-vs-rest (vs mutually exclusive priority groups)
  3) Priority-order sensitivity
  4) Bootstrap CIs for small groups

Uses existing clean-test predictions under results/quality_stratify/ (CPU-only).

Usage:
  python -m scripts.revision_controls
  python -m scripts.revision_controls --no_plot
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.configs.path_cfgs import TEST_ANN, TEST_IMG_ROOT
from src.metrics import vqa_accuracy
from src.quality_flaws import QUALITY_FLAW_KEYS, load_flaw_map as _load_csv_flaw_map

ROOT = Path(__file__).resolve().parent.parent
PRED_ROOT = ROOT / "results" / "quality_stratify"
OUT_DIR = ROOT / "results" / "revision"

MODELS = [
    "vgg_lstm_concat",
    "res50_lstm_concat",
    "vit_lstm_concat",
    "convnext_lstm_concat",
]
MODEL_SHORT = {
    "vgg_lstm_concat": "VGG16",
    "res50_lstm_concat": "ResNet50",
    "vit_lstm_concat": "ViT-B",
    "convnext_lstm_concat": "ConvNeXt-B",
}

# Default paper priority (exclusive assignment).
DEFAULT_PRIORITY = [
    ("blur", "BLR"),
    ("bright", "BRT"),
    ("dark", "DRK"),
    ("obstruction", "OBS"),
    ("framing", "FRM"),
    ("rotated", "ROT"),
    ("other", "OTH"),
]

# Alternative orders for sensitivity analysis.
ALT_PRIORITIES = {
    "paper_default": DEFAULT_PRIORITY,
    "rotation_first": [
        ("rotated", "ROT"),
        ("blur", "BLR"),
        ("bright", "BRT"),
        ("dark", "DRK"),
        ("obstruction", "OBS"),
        ("framing", "FRM"),
        ("other", "OTH"),
    ],
    "framing_first": [
        ("framing", "FRM"),
        ("blur", "BLR"),
        ("bright", "BRT"),
        ("dark", "DRK"),
        ("obstruction", "OBS"),
        ("rotated", "ROT"),
        ("other", "OTH"),
    ],
    "severity_first": [
        ("obstruction", "OBS"),
        ("rotated", "ROT"),
        ("blur", "BLR"),
        ("bright", "BRT"),
        ("dark", "DRK"),
        ("framing", "FRM"),
        ("other", "OTH"),
    ],
}

FLAW_NAME = {k: n for n, k in DEFAULT_PRIORITY}


def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=0):
    if not values:
        return None, None, None
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return sum(values) / n, lo, hi


def load_gt():
    with open(TEST_ANN, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    gt = {}
    for ann in annotations:
        stem = os.path.splitext(ann["image"])[0]
        gt[stem] = {
            "answers": ann["answers"],
            "answerable": int(ann.get("answerable", 1)),
            "question": ann.get("question", ""),
        }
    return gt


def load_flaw_map():
    return _load_csv_flaw_map("TEST", local_img_root=TEST_IMG_ROOT)


def pred_paths(model: str):
    """Return [(seed_tag, path), ...] for available prediction files."""
    out = []
    top = PRED_ROOT / model / "predictions_test.json"
    if top.exists():
        out.append(("42", top))  # top-level historically seed_42
    for seed in ("123", "456"):
        p = PRED_ROOT / model / f"seed_{seed}" / "predictions_test.json"
        if p.exists():
            out.append((seed, p))
    return out


def assign_exclusive(flaws, priority):
    for name, key in priority:
        if flaws.get(key, 0) > 0:
            return name
    return "clean"


def one_vs_rest_flags(flaws):
    """Multi-label: flaw present if >=1 worker vote."""
    flags = {}
    any_flaw = False
    for name, key in DEFAULT_PRIORITY:
        present = flaws.get(key, 0) > 0
        flags[name] = present
        any_flaw = any_flaw or present
    flags["clean"] = not any_flaw
    return flags


def iter_scored(model, seed, path, flaw_map, gt_map):
    with open(path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    for pred in preds:
        stem = os.path.splitext(pred["image"])[0]
        flaws = flaw_map.get(stem)
        g = gt_map.get(stem)
        if flaws is None or g is None:
            continue
        score = vqa_accuracy(pred["answer"], g["answers"])
        pred_unans = pred["answer"].strip().lower() == "unanswerable"
        yield {
            "model": model,
            "seed": seed,
            "stem": stem,
            "score": score,
            "answerable": g["answerable"] == 1,
            "pred_unans": pred_unans,
            "pred": pred["answer"],
            "flaws": flaws,
            "answerable_conf": float(pred.get("answerable_conf", 0.0)),
        }


def mean_std(xs):
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, var ** 0.5


def analyze_exclusive(records_by_seed, priority, label):
    """Per-model mean±std over seeds for exclusive groups; all / answerable-only."""
    rows = []
    # seed -> group -> list scores / unans rates
    for model in MODELS:
        # collect per-seed group stats
        seed_stats = defaultdict(dict)  # seed -> group -> dict
        for seed, recs in records_by_seed[model].items():
            buckets = defaultdict(list)
            unans_num = defaultdict(int)
            unans_den = defaultdict(int)
            ans_scores = defaultdict(list)
            for r in recs:
                g = assign_exclusive(r["flaws"], priority)
                buckets[g].append(r["score"])
                unans_den[g] += 1
                if not r["answerable"]:
                    unans_num[g] += 1
                if r["answerable"]:
                    ans_scores[g].append(r["score"])
            for g in set(list(buckets) + ["clean"] + [n for n, _ in priority]):
                if g not in buckets and g not in ans_scores:
                    continue
                seed_stats[seed][g] = {
                    "n": len(buckets.get(g, [])),
                    "acc": (sum(buckets[g]) / len(buckets[g])) if buckets.get(g) else None,
                    "n_ans": len(ans_scores.get(g, [])),
                    "acc_ans": (sum(ans_scores[g]) / len(ans_scores[g])) if ans_scores.get(g) else None,
                    "unans_rate": (unans_num[g] / unans_den[g]) if unans_den.get(g) else None,
                }

        groups = ["clean"] + [n for n, _ in priority]
        for g in groups:
            accs, accs_ans, unans, ns, n_ans = [], [], [], [], []
            for seed, gst in seed_stats.items():
                if g not in gst:
                    continue
                st = gst[g]
                if st["acc"] is not None:
                    accs.append(st["acc"])
                    ns.append(st["n"])
                if st["acc_ans"] is not None:
                    accs_ans.append(st["acc_ans"])
                    n_ans.append(st["n_ans"])
                if st["unans_rate"] is not None:
                    unans.append(st["unans_rate"])
            if not accs:
                continue
            m, s = mean_std(accs)
            m_a, s_a = mean_std(accs_ans) if accs_ans else (None, None)
            m_u, s_u = mean_std(unans) if unans else (None, None)
            # delta vs clean
            clean_accs = []
            clean_ans = []
            for seed, gst in seed_stats.items():
                if "clean" in gst and gst["clean"]["acc"] is not None:
                    clean_accs.append(gst["clean"]["acc"])
                if "clean" in gst and gst["clean"]["acc_ans"] is not None:
                    clean_ans.append(gst["clean"]["acc_ans"])
            clean_m = sum(clean_accs) / len(clean_accs) if clean_accs else None
            clean_am = sum(clean_ans) / len(clean_ans) if clean_ans else None
            rows.append({
                "analysis": label,
                "model": model,
                "model_short": MODEL_SHORT[model],
                "group": g,
                "n": int(round(sum(ns) / len(ns))) if ns else 0,
                "n_answerable": int(round(sum(n_ans) / len(n_ans))) if n_ans else 0,
                "vqa_acc_mean": m,
                "vqa_acc_std": s,
                "delta_vs_clean": (m - clean_m) if clean_m is not None else None,
                "vqa_acc_answerable_mean": m_a,
                "vqa_acc_answerable_std": s_a,
                "delta_answerable_vs_clean": (m_a - clean_am) if (m_a is not None and clean_am is not None) else None,
                "gt_unanswerable_rate_mean": m_u,
                "gt_unanswerable_rate_std": s_u,
            })
    return rows


def analyze_one_vs_rest(records_by_seed):
    rows = []
    for model in MODELS:
        seed_stats = defaultdict(dict)
        for seed, recs in records_by_seed[model].items():
            # clean reference
            clean_scores, clean_ans = [], []
            pos = {n: [] for n, _ in DEFAULT_PRIORITY}
            pos_ans = {n: [] for n, _ in DEFAULT_PRIORITY}
            unans_num = {n: 0 for n, _ in DEFAULT_PRIORITY}
            unans_den = {n: 0 for n, _ in DEFAULT_PRIORITY}
            clean_unans_n = clean_unans_d = 0
            for r in recs:
                flags = one_vs_rest_flags(r["flaws"])
                if flags["clean"]:
                    clean_scores.append(r["score"])
                    clean_unans_d += 1
                    if not r["answerable"]:
                        clean_unans_n += 1
                    if r["answerable"]:
                        clean_ans.append(r["score"])
                for name, _ in DEFAULT_PRIORITY:
                    if flags[name]:
                        pos[name].append(r["score"])
                        unans_den[name] += 1
                        if not r["answerable"]:
                            unans_num[name] += 1
                        if r["answerable"]:
                            pos_ans[name].append(r["score"])
            seed_stats[seed]["clean"] = {
                "n": len(clean_scores),
                "acc": sum(clean_scores) / len(clean_scores) if clean_scores else None,
                "n_ans": len(clean_ans),
                "acc_ans": sum(clean_ans) / len(clean_ans) if clean_ans else None,
                "unans_rate": clean_unans_n / clean_unans_d if clean_unans_d else None,
            }
            for name, _ in DEFAULT_PRIORITY:
                seed_stats[seed][name] = {
                    "n": len(pos[name]),
                    "acc": sum(pos[name]) / len(pos[name]) if pos[name] else None,
                    "n_ans": len(pos_ans[name]),
                    "acc_ans": sum(pos_ans[name]) / len(pos_ans[name]) if pos_ans[name] else None,
                    "unans_rate": unans_num[name] / unans_den[name] if unans_den[name] else None,
                }

        for g in ["clean"] + [n for n, _ in DEFAULT_PRIORITY]:
            accs, accs_ans, unans, ns, n_ans = [], [], [], [], []
            for seed, gst in seed_stats.items():
                st = gst.get(g)
                if not st:
                    continue
                if st["acc"] is not None:
                    accs.append(st["acc"]); ns.append(st["n"])
                if st["acc_ans"] is not None:
                    accs_ans.append(st["acc_ans"]); n_ans.append(st["n_ans"])
                if st["unans_rate"] is not None:
                    unans.append(st["unans_rate"])
            if not accs:
                continue
            m, s = mean_std(accs)
            m_a, s_a = mean_std(accs_ans) if accs_ans else (None, None)
            m_u, s_u = mean_std(unans) if unans else (None, None)
            clean_accs = [seed_stats[sd]["clean"]["acc"] for sd in seed_stats if seed_stats[sd]["clean"]["acc"] is not None]
            clean_ans = [seed_stats[sd]["clean"]["acc_ans"] for sd in seed_stats if seed_stats[sd]["clean"]["acc_ans"] is not None]
            clean_m = sum(clean_accs) / len(clean_accs) if clean_accs else None
            clean_am = sum(clean_ans) / len(clean_ans) if clean_ans else None
            rows.append({
                "analysis": "one_vs_rest",
                "model": model,
                "model_short": MODEL_SHORT[model],
                "group": g,
                "n": int(round(sum(ns) / len(ns))) if ns else 0,
                "n_answerable": int(round(sum(n_ans) / len(n_ans))) if n_ans else 0,
                "vqa_acc_mean": m,
                "vqa_acc_std": s,
                "delta_vs_clean": (m - clean_m) if clean_m is not None else None,
                "vqa_acc_answerable_mean": m_a,
                "vqa_acc_answerable_std": s_a,
                "delta_answerable_vs_clean": (m_a - clean_am) if (m_a is not None and clean_am is not None) else None,
                "gt_unanswerable_rate_mean": m_u,
                "gt_unanswerable_rate_std": s_u,
            })
    return rows


def analyze_bootstrap_ci(records_by_seed, priority):
    """Bootstrap CI on pooled seed_42 (or first available) exclusive groups."""
    rows = []
    for model in MODELS:
        seeds = records_by_seed[model]
        if not seeds:
            continue
        # prefer seed 42
        seed = "42" if "42" in seeds else sorted(seeds.keys())[0]
        recs = seeds[seed]
        buckets = defaultdict(list)
        ans_buckets = defaultdict(list)
        for r in recs:
            g = assign_exclusive(r["flaws"], priority)
            buckets[g].append(r["score"])
            if r["answerable"]:
                ans_buckets[g].append(r["score"])
        for g in ["clean"] + [n for n, _ in priority]:
            for tag, b in (("all", buckets), ("answerable", ans_buckets)):
                vals = b.get(g, [])
                if not vals:
                    continue
                m, lo, hi = bootstrap_ci(vals, n_boot=1000, seed=42)
                rows.append({
                    "model": model,
                    "model_short": MODEL_SHORT[model],
                    "seed": seed,
                    "group": g,
                    "subset": tag,
                    "n": len(vals),
                    "mean": m,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                })
    return rows


def write_csv(path: Path, rows: list, fieldnames: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[done] wrote {path} ({len(rows)} rows)")


def fmt(x, pct=True, digits=2):
    if x is None:
        return "NA"
    return f"{100 * x:.{digits}f}" if pct else f"{x:.{digits}f}"


def write_latex_snippets(exclusive_rows, ovr_rows, sens_rows):
    """Write a ready-to-paste markdown/tex summary for the paper."""
    path = OUT_DIR / "paper_numbers.md"
    lines = ["# Revision control numbers (auto-generated)\n"]

    # Unanswerable rate table (paper_default)
    lines.append("## GT unanswerable rate by exclusive group (paper_default)\n")
    lines.append("| Group | N | Unans rate (%) |")
    lines.append("|---|---:|---:|")
    # use first model rates (same GT for all)
    by_g = {}
    for r in exclusive_rows:
        if r["analysis"] != "paper_default" or r["model"] != MODELS[0]:
            continue
        by_g[r["group"]] = r
    for g in ["clean"] + [n for n, _ in DEFAULT_PRIORITY]:
        r = by_g.get(g)
        if not r:
            continue
        lines.append(
            f"| {g} | {r['n']} | {fmt(r['gt_unanswerable_rate_mean'])} |"
        )

    lines.append("\n## Answerable-only delta vs clean (paper_default, ConvNeXt-B)\n")
    lines.append("| Group | ΔAcc all | ΔAcc answerable-only |")
    lines.append("|---|---:|---:|")
    for r in exclusive_rows:
        if r["analysis"] != "paper_default" or r["model"] != "convnext_lstm_concat":
            continue
        lines.append(
            f"| {r['group']} | {fmt(r['delta_vs_clean'])} | {fmt(r['delta_answerable_vs_clean'])} |"
        )

    lines.append("\n## One-vs-rest vs exclusive (blur / rotated, all models mean ΔAcc)\n")
    lines.append("| Model | Blur excl Δ | Blur 1vsR Δ | Rot excl Δ | Rot 1vsR Δ |")
    lines.append("|---|---:|---:|---:|---:|")
    for model in MODELS:
        def get(rows, analysis, group):
            for r in rows:
                if r["model"] == model and r["analysis"] == analysis and r["group"] == group:
                    return r["delta_vs_clean"]
            return None
        lines.append(
            f"| {MODEL_SHORT[model]} | {fmt(get(exclusive_rows,'paper_default','blur'))} | "
            f"{fmt(get(ovr_rows,'one_vs_rest','blur'))} | "
            f"{fmt(get(exclusive_rows,'paper_default','rotated'))} | "
            f"{fmt(get(ovr_rows,'one_vs_rest','rotated'))} |"
        )

    lines.append("\n## Priority sensitivity: rotation ΔAcc (all images)\n")
    lines.append("| Model | " + " | ".join(ALT_PRIORITIES.keys()) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(ALT_PRIORITIES)) + "|")
    for model in MODELS:
        vals = []
        for aname in ALT_PRIORITIES:
            v = None
            for r in sens_rows:
                if r["model"] == model and r["analysis"] == aname and r["group"] == "rotated":
                    v = r["delta_vs_clean"]
                    break
            vals.append(fmt(v))
        lines.append(f"| {MODEL_SHORT[model]} | " + " | ".join(vals) + " |")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] wrote {path}")


def maybe_plot(exclusive_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"[plot] skipped: {e}")
        return

    # Answerable-only delta heatmap-like grouped bars for paper_default
    groups = ["blur", "bright", "dark", "obstruction", "framing", "rotated"]
    models = MODELS
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, key, title in (
        (axes[0], "delta_vs_clean", "All images ΔAcc vs clean"),
        (axes[1], "delta_answerable_vs_clean", "Answerable-only ΔAcc vs clean"),
    ):
        x = np.arange(len(groups))
        width = 0.2
        for i, m in enumerate(models):
            vals = []
            for g in groups:
                r = next(
                    (r for r in exclusive_rows
                     if r["analysis"] == "paper_default" and r["model"] == m and r["group"] == g),
                    None,
                )
                vals.append(100 * r[key] if r and r[key] is not None else 0.0)
            ax.bar(x + (i - 1.5) * width, vals, width, label=MODEL_SHORT[m])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=20)
        ax.set_ylabel("ΔAcc (pp)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = OUT_DIR / "answerable_vs_all_delta.png"
    fig.savefig(out, dpi=150)
    print(f"[plot] saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_plot", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_map = load_gt()
    flaw_map = load_flaw_map()
    print(f"[data] gt={len(gt_map)} flaw={len(flaw_map)}")

    records_by_seed = {m: {} for m in MODELS}
    for model in MODELS:
        for seed, path in pred_paths(model):
            recs = list(iter_scored(model, seed, path, flaw_map, gt_map))
            records_by_seed[model][seed] = recs
            n_ans = sum(1 for r in recs if r["answerable"])
            print(f"[load] {model} seed={seed}: {len(recs)} matched, answerable={n_ans}")

    # 1) exclusive paper_default with answerability
    exclusive_rows = analyze_exclusive(records_by_seed, DEFAULT_PRIORITY, "paper_default")
    # 2) one-vs-rest
    ovr_rows = analyze_one_vs_rest(records_by_seed)
    # 3) priority sensitivity
    sens_rows = []
    for name, priority in ALT_PRIORITIES.items():
        sens_rows.extend(analyze_exclusive(records_by_seed, priority, name))
    # 4) bootstrap CI
    ci_rows = analyze_bootstrap_ci(records_by_seed, DEFAULT_PRIORITY)

    fields = [
        "analysis", "model", "model_short", "group", "n", "n_answerable",
        "vqa_acc_mean", "vqa_acc_std", "delta_vs_clean",
        "vqa_acc_answerable_mean", "vqa_acc_answerable_std", "delta_answerable_vs_clean",
        "gt_unanswerable_rate_mean", "gt_unanswerable_rate_std",
    ]
    write_csv(OUT_DIR / "native_exclusive_answerable.csv", exclusive_rows, fields)
    write_csv(OUT_DIR / "native_one_vs_rest.csv", ovr_rows, fields)
    write_csv(OUT_DIR / "native_priority_sensitivity.csv", sens_rows, fields)
    write_csv(
        OUT_DIR / "native_bootstrap_ci.csv",
        ci_rows,
        ["model", "model_short", "seed", "group", "subset", "n", "mean", "ci95_lo", "ci95_hi"],
    )
    write_latex_snippets(exclusive_rows, ovr_rows, sens_rows)

    if not args.no_plot:
        maybe_plot(exclusive_rows)

    print("[done] revision native controls complete")


if __name__ == "__main__":
    main()
