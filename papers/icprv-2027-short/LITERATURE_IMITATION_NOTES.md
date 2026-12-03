# Literature imitation notes (for ICPRv Short rewrite)

Updated: 2026-12-02  
Scope: recent evaluation / robustness / multimodal papers at mid-tier and related venues; extract **writing patterns**, not new experiments.

## Papers read (primary)

| Paper | Venue / type | Why relevant |
|---|---|---|
| Ishmam et al., Visual Robustness Benchmark for VQA | WACV 2025 | Closest prior: synthetic visual corruptions for VQA; off-the-shelf models on VQAv2 |
| Chen et al., AdaRobustness (adaptation robustness under multimodal corruptions) | NeurIPS 2023 Datasets & Benchmarks | Empirical VL benchmark; numbered findings; Relative Robustness (RR) |
| Taori et al., Measuring Robustness to Natural Distribution Shifts | NeurIPS 2020 | Synthetic ≠ natural transfer; correlation language |
| Hendrycks et al., Many Faces of Robustness | ICCV 2021 | Synthetic corruptions can track *some* real corruptions; still need care |
| Laugros et al., Using Synthetic Corruptions… | arXiv 2021 | When synthetic benchmarks do/don’t predict natural shifts |
| Jimenez et al., CARETS | ACL 2022 | Capability-specific VQA robustness tests; actionable weaknesses |
| DARE | TACL 2025 / arXiv 2024 | Robustness axes as protocol variants; report inconsistencies explicitly |
| Chiu et al., VizWiz quality issues | CVPR 2020 | Native multi-label flaws + answerability (our native axis) |
| Gurari / Bigham VizWiz | CVPR 2018 / UIST 2010 | Assistive VQA setting |
| Robust VQA survey (TPAMI 2024) | TPAMI | Mostly linguistic/OOD bias — positions visual degradation as under-explored |
| BMVC 2024 accepted list | BMVC | Many Dataset/Benchmark / robustness evaluation titles; empirical track culture |
| ICPRv 2027 Instructions | Official CFP | Short = empirical analyses / Resource Papers / evaluation methodologies + 2-page self-review |

## What successful empirical papers do (imitate)

1. **Lead with a deployment / comparability gap**, not a new module.  
   AdaRobustness / Ishmam / DePALM-style: “lack of matched comparison” is the contribution hook.
2. **Abstract ends with 2–4 numbered findings.**  
   AdaRobustness pattern: “(1) … (2) … (3) … We hope this benefits …”
3. **Name the paper type.**  
   For ICPRv Short: explicitly a **Resource / evaluation-methodology** paper (evaluation protocol), not a method paper.
4. **One closest prior, one crisp difference.**  
   Closest = Ishmam WACV’25. Difference = matched dual-encoder training on VizWiz + native flaw analysis with answerability / multi-label controls (not off-the-shelf synthetic-only on VQAv2).
5. **Use RR / ΔAcc and say what they mean.**  
   Keep Relative Robustness; for blur RR>1, explain the unanswerable artifact (CARETS-style “actionable weakness”).
6. **Synthetic vs native: cite Taori; avoid causal verbs.**  
   Phrase as association / non-interchangeability of rankings.
7. **Practical takeaways box / bullets.**  
   Mid-tier eval papers win when reviewers can reuse the advice.
8. **Limitations paragraph is mandatory and specific.**  
   Single dataset, dual-encoder scope, confounded exclusive groups, no VLM baseline.
9. **ICPRv Short is self-contained in 8 pages** — not a cut Long paper. Narrow scope, keep controls that answer WACV reject concerns.

## Do NOT imitate

- SOTA leaderboard framing / “new framework”
- Claiming CNN≫ViT without severity-matched evidence
- Treating exclusive VizWiz flaw groups as controlled interventions
- Padding with VLM baselines (off-scope + compute)

## Concrete rewrite directives for our draft

- Title: protocol / confounding-aware evaluation on VizWiz.
- Abstract: three numbered findings + Resource-paper closing sentence.
- Related: one paragraph vs Ishmam; one vs Taori/AdaRobustness; short linguistic-robustness survey pointer.
- Merge Method+Setup; Results keep: RR table, answerable-only + OVR tables, blur PredU paragraph, one aug table, takeaways.
- Self-review answers the six ICPRv questions; closest prior = Ishmam; contribution = confounding-aware dual-encoder protocol.
