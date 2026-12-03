SUPPLEMENTARY MATERIAL

expA_synthetic_degradation_full.csv
    Per-model VQA accuracy under 5 synthetic corruptions x 5 severity levels (4 models x 5 x 5 = 100 rows). 
    Columns: model, corruption, severity, vqa_acc_mean, vqa_acc_std, delta_acc, rel_robustness. Source data for Table 3 / Figure 3.
    NOTE: clean (no-degradation) is NOT a row here; it is reported as the baseline in Table 2 of the main paper.

expB_native_quality_full.csv
    Per-model VQA accuracy across 8 native VizWiz quality groups (4 models x 8 = 32 rows). 
    Columns: model, group, n, vqa_acc_mean, vqa_acc_std, delta_vs_clean_mean. Source data for Table 4 / Figure 4.

figures/
    fig2_corruption_examples.png     - qualitative synthetic corruption samples (Figure 2).
    fig3a_synthetic_rr_heatmap.png   - Relative Robustness heatmap at severity 5 (Figure 3).
    fig3b_native_quality.png         - native quality-strata accuracy chart (Figure 4).

predictions/
    Per-model test-set predictions (question_id, prediction, ground truth) for all 9 trained models. Provided as raw evidence for reproducibility and error analysis. Model names match those in the main paper.

README.txt
    This file.
