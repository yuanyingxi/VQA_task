---
name: vqa-task
description: >-
  Project index and operating overview for the VizWiz-VQA dual-encoder robustness
  study (VQA_task). Use at the start of every conversation in this repo, and
  whenever working on training, evaluation, degradation/quality experiments,
  configs, models, metrics, paper claims, or results interpretation.
---

# VQA_task — Project Index

VizWiz-VQA **dual-encoder** robustness study for **WACV E&D** (evaluation, not method novelty).
Fixed fusion/training protocol; vary encoders; report seed variance + synthetic/real degradation.

## First actions each conversation

1. Treat this skill as the project map.
2. For operational gotchas (env, registries, red lines), also respect root `AGENTS.md`.
3. For deep tables/commands, open [reference.md](reference.md) only when needed.

## One-line thesis

Unified protocol comparing dual-encoder VQA under clean / synthetic corruptions / real VizWiz quality flaws — claim a **unified protocol**, not a new framework or SOTA.

## Environment

- Conda only: `D:\Anaconda\envs\VQA_task\python.exe` (torch 2.6.0+cu126). Never system Python.
- From repo root: `conda activate VQA_task` then `python -m scripts.<name> ...`
- Local `inspect.py` shadows stdlib → use `python -I` for scipy/numpy one-offs.

## Repo map

| Path | Role |
|---|---|
| `src/models/common/` | Encoder blocks (VGG/ResNet/ViT/ConvNeXt/LSTM/BERT*) |
| `src/models/` | Combined models (concat + one cross-attn) |
| `src/configs/` | Per-model config + `path_cfgs.py` |
| `src/{dataset,engine,metrics,augmentation,quality_flaws}.py` | Data / train loop / metrics / augs / flaws |
| `scripts/train.py` | Single model+seed → `checkpoints/<model>/seed_N/best.pt` |
| `scripts/test.py` | Eval checkpoint (`--split test`, optional `--degradation`) |
| `scripts/run_seeds.py` | Multi-seed + paired t-test vs `vgg_lstm_concat` |
| `scripts/degradation_sweep.py` | Exp A: synthetic test corruptions (no retrain) |
| `scripts/quality_stratify.py` | Exp B: real VizWiz quality-flaw stratification |
| `results/` | Summaries (seeds / degradation / quality_stratify) |
| `papers/` | Live manuscript (`paper-compaction.docx`) |
| `README.md` | Human docs; `AGENTS.md` | Agent ops bible |

## Models (10 registered)

Baseline: `vgg_lstm_concat`. Best concat combo: `convnext_deberta_concat`.
`convnext_deberta_crossattn` = independent MCAN-ed line (not in fusion comparison tables).

Paper core set ≈ 9 concat models (5 VGG×text + 3 vision×LSTM + best combo).

**New model = edit 3 places:** `src/configs/__init__.py`, `scripts/train.py`, `scripts/test.py` + new `*_config.py`.

## Locked training recipe

`EP=30, BS=64, LR_IMG=5e-5, LR_TXT=5e-4, WD=0.05, EARLY_STOP=False`. Do not change without re-running seeds.

## Metrics

- **Headline:** `vqa_accuracy` (official VizWiz; filters `answer_confidence=="no"`).
- **Secondary only:** `sbert_similarity` — must be defined in paper; never lead results.

## Experiments

- **A** `python -m scripts.degradation_sweep` — test-time ImageNet-C-calibrated corruptions; seeds hardcoded `[42,123,456]`; merged `results/degradation/summary.csv`.
- **B** `python -m scripts.quality_stratify` — needs preds JSON (or `--run_inference`); official flaw CSV offsets TEST-20000 / VAL-28000 / TRAIN-0.
- **Seeds** `python -m scripts.run_seeds` — sample std `ddof=1`; paired vs baseline only.

## Paper red lines

- No VLM baseline training; no “new framework”; no “CNN > ViT” unless *your* degradation data shows it.
- Freezing = “train last stage” fairness story (VGG fc6+fc7 intentional ~89%).
- `gaussian_blur` train aug is `p=0.5`, not always-on.
- Native flaw results are **associations**, not causal; use answerable-only / one-vs-rest controls (`scripts/revision_controls.py`).
- Synthetic blur $\mathrm{RR}{>}1$ is an unanswerable artifact (`scripts/revision_blur_mechanism.py`).
- **Active submission draft:** `papers/icprv-2027-short/` (ICPRv 2027 Short). WACV R2 was rejected; long revision kept at `papers/revision-resubmission/`.
- **Next-agent handoff + polish checklist:** [papers/icprv-2027-short/AGENT_HANDOFF_AND_POLISH_PLAN.md](../../../papers/icprv-2027-short/AGENT_HANDOFF_AND_POLISH_PLAN.md) — read before continuing paper work. No retraining for this submission line.

## Where to dig next

- Commands, model table, freeze table, corruption ranges → [reference.md](reference.md)
- Full narrative docs → `README.md`
- Ops/non-obvious pitfalls → `AGENTS.md`
- ICPRv Short status / polish plan → `papers/icprv-2027-short/AGENT_HANDOFF_AND_POLISH_PLAN.md`
