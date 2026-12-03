# AGENTS.md — VQA_task (VizWiz-VQA dual-encoder study, targeting WACV E&D Track)

## Environment (non-obvious)
- Use the conda env, NOT the system Python:
  `D:\Anaconda\envs\VQA_task\python.exe` (torch 2.6.0+cu126, numpy 1.26.4).
  System `D:\Python\Python313` has NO torch — never run training with it.
- Run scripts as modules from the repo root: `python -m scripts.train ...`
  (scripts add the project root to sys.path; running `python scripts/train.py`
  directly also works because of that insert).
- In VS Code terminal just use `conda activate VQA_task` then `python -m ...`.
- `scipy` is installed but importing `scipy`/`numpy` from a dir containing a
  local `inspect.py` fails (std-lib shadowing). Use `python -I` (isolated,
  ignores cwd) for one-off stat scripts that need scipy.

## Entrypoints
- `scripts/train.py` — trains one model/seed; writes `checkpoints/<model>/seed_N/best.pt`.
- `scripts/test.py` — evaluates a checkpoint; `--ckpt ... --split test`.
- `scripts/run_seeds.py` — multi-seed orchestrator: trains+eval each seed,
  writes `results/run_seeds_summary/<aug>/summary.txt` (APPENDED) + `summary.json`.
  Default seeds = [42,123,456] (hardcoded DEFAULT_SEEDS). Use `--seeds` to override.
- `scripts/run_seeds.py` paired t-test uses **sample std (stdev, ddof=1)**,
  not pstdev. Each non-baseline model is compared only vs the fixed baseline
  `vgg_lstm_concat`; baseline block itself has no PAIRED section.

## Model registry (edit in TWO places)
New models must be added to `_MODEL_REGISTRY` in BOTH `scripts/train.py` and
`scripts/test.py` (and a matching `<name>_config.py` in `src/configs/`).
Missing test.py entry breaks evaluation; a stale entry (e.g. the deleted
`vit_bert_concat`) is harmless but should be removed.

## Configs are unified (verified)
All 13 configs now use: EP=30, BS=64, LR_IMG=5e-5, LR_TXT=5e-4, WD=0.05,
EARLY_STOP=False. Do not change these without re-running the affected seeds.

## Freezing / trainable-parameter convention (must match paper text)
- VGG16: fc6+fc7 fully trained (~89% of params) — intentionally kept, NOT a bug.
- ResNet50: layer4 trainable (~64%). ViT: last 4/12 blocks (~34%).
  ConvNeXt: last stage only (~31%) — FIXED 2026-07: `src/models/common/ConvNeXt.py`
  idx map is now {0:0,1:2,2:4,3:6,4:8} with `min(idx, len(self.features))`.
- Text encoders: BERT/RoBERTa/DeBERTa freeze 10/12, DistilBERT 4/6 (last 2 trainable).
- Paper must describe this as "training the last stage" for fairness — NOT claim
  a custom frozen scheme.

## Metrics — exact definitions (use in paper verbatim)
- `vqa_accuracy`: official VizWiz metric — filters "no" answers by confidence.
- `sbert_similarity`: custom auxiliary metric (mean cosine sim of prediction vs
  top-3 GT answers). NOT official — must be explicitly defined in the paper.
  SBERT numbers are a secondary diagnostic, not a results headline.

## Augmentation (src/augmentation.py)
- `gaussian_blur` uses p=0.5 (RandomApply), not always-on — note this in paper.
- Pixel-level enhancers (sharpen, clahe, autocontrast, zoom_in_crop) are
  single-select only. Batch-level: mixup/cutmix via `get_batch_aug_fn`.
- **Test-time degradation transforms DO exist** (added 2026-07):
  `build_degradation_transform(kind, severity, seed)` + `build_eval_transform_with_degradation`.
  Calibrated to ImageNet-C: blur σ=(1,2,3,4,6), noise pixel-σ=(20,31,46,66,97),
  brightness add=(26,51,77,102,128), jpeg q=(25,18,15,10,7), occlusion=(0.05,0.10,0.20,0.30,0.40).

## Experiment A — synthetic degradation sweep (scripts/degradation_sweep.py)
- Applies corruptions to TEST images of already-trained clean models; NO retraining.
- ALL args have defaults. Full run (4 models, 5 corruptions, 5 severities, seeds 42/123/456):
  `python -m scripts.degradation_sweep`  (omit args — they default to the full set).
- `--no_plot` skips figure generation; otherwise 3 publication-ready PNGs are
  written to `figures/degradation/`.
- `--seeds` is NOT a valid argument (SEEDS is hardcoded to [42,123,456] to match
  trained checkpoints). Passing `--seeds ...` will error.
- Writes merged `results/degradation/summary.csv`: key=(model,corruption,severity);
  re-running overwrites matching cells and preserves others. Clean baseline stored
  as corruption="clean", severity="0".

## Experiment B — real image-quality stratification (scripts/quality_stratify.py)
- Splits TEST predictions by official VizWiz quality flaws (CSV offsets:
  TEST-20000, VAL-28000, TRAIN-0). See `src/quality_flaws.py`.
- Reads precomputed `results/quality_stratify/<model>/predictions_test.json`
  (clean test preds). If missing, run `python -m scripts.quality_stratify --run_inference`
  first; `--verify_only` just checks flaw-label↔image match; `--no_plot` skips figures.
- No `--seeds` arg (uses the same fixed checkpoints via the predictions files).

## Results files
- `results/run_seeds_summary/baseline/summary.txt` has a METRICS LEGEND header.
- summary.txt is append-only across runs; each RUN block = one `run_seeds` call.
- `results/degradation/summary.csv` is merged/incremental (see Experiment A).

## Paper / submission context (WACV 2027 E&D, ~mid-Aug deadline)
See `outputs/WACV_2027_ED_Track_Experiment_Improvement_Guide.md` for the
reframing plan. Highest-priority experiments (now coded):
1. **Degradation analysis** (★★★★★): synthetic corruptions on test images, no retrain
   (`scripts/degradation_sweep.py`). Cite Ishmam et al., "Visual Robustness Benchmark
   for VQA", WACV 2025 — the direct prior; differentiate by dual-encoder training +
   augmentation interplay on VizWiz, not off-the-shelf models.
2. **Real-quality stratification** (★★★★★): `scripts/quality_stratify.py` on official flaws.
3. **Seed variance** (★★★★☆): already implemented (run_seeds + paired t-test);
   report mean±std, cite Jordan 2024 / Henderson 2018 on NN training variance.
- Do NOT train a VLM baseline (compute + off-topic); one Discussion sentence only.
- Do NOT claim a "new framework" — claim a "unified protocol" for fair comparison.
- Do NOT claim "CNN more robust than ViT" unless your own degradation data shows it
  (current Table 1: ViT ~46.4 vs ConvNeXt ~46.4 vs ResNet ~45.0, differences small).

## Repo layout
- `src/models/common/` — encoder building blocks (VGG, ResNet50, ViT, ConvNeXt,
  LSTM, BERT/RoBERTa/DeBERTa/DistilBERT). `src/models/` — combined models.
- `src/configs/` — one config per model + `path_cfgs.py` (data/anno paths).
- `src/dataset.py`, `src/engine.py`, `src/metrics.py`, `src/augmentation.py`,
  `src/quality_flaws.py`.
- `papers/paper-compaction.docx` is the live manuscript.
- `data/`, `checkpoints/`, `outputs/`, `logs/`, `results/`, `wandb/` are large/runtime.
