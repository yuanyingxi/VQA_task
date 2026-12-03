# Number audit (no retraining)

| Paper item | Source | Status |
|---|---|---|
| Reference Acc (vision×LSTM, text sweep, best combo) | `results/run_seeds_summary/baseline/summary.txt` | OK (logs present) |
| Synthetic RR @ severity 5 | `results/degradation/summary.csv` (`rel_robustness`) | OK; paper rounds to 3 decimals (e.g. VGG blur 1.0277→1.028) |
| Native exclusive Acc / Δ | `results/revision/native_exclusive_answerable.csv` + quality stratify preds | OK via `paper_numbers.md` |
| Answerable-only Δ (ConvNeXt) | `results/revision/paper_numbers.md` | OK matches Table answerable_control |
| One-vs-rest blur/rot | `results/revision/paper_numbers.md` / `native_one_vs_rest.csv` | OK |
| Priority sensitivity (rotation) | `results/revision/paper_numbers.md` | OK |
| Blur PredU mechanism | `results/revision/blur_mechanism.md` / `synthetic_blur_answerability.csv` | OK (ResNet clean PredU 44.39→52.71) |
| Aug ΔAcc VGG / ConvNeXt+DeBERTa | `results/run_seeds_summary/augment/*.txt` | OK (e.g. VGG crop +0.0148→+1.48pp; Mixup −4.80pp) |
| Aug×native fine tables | — | **Dropped**: aug `best.pt` archive missing (0/48); do not claim per-flaw aug |

**Checkpoint note:** many `checkpoints/**/best.pt` absent locally; numbers above come from completed run logs / revision CSVs. Paper Limitations must state that weights for some text/aug runs are not redistributed in this archive.
