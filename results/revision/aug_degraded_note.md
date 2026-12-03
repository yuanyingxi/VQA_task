# Augmentation × degraded-subset revision note

- VizWiz TEST any-quality-flaw rate: **92.26%** (n=7993)
- Aug checkpoints present: **0**, missing: **48**

## Practical revision stance
1. Report overall aug ΔAcc as performance on a *natively degraded* test distribution,
   not as clean-ImageNet-style accuracy.
2. When aug `best.pt` files are restored, re-run:
   `python -m scripts.revision_aug_native --run_inference`
3. Prefer answerable-only per-flaw deltas for robustness claims.
