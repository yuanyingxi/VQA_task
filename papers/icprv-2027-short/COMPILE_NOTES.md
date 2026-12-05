# ICPRv 2027 Short — compile notes

- Template: Springer `llncs.cls` + `splncs04.bst` (official Short / Resource category)
- Build (this machine): portable `tectonic -X compile main.tex` from `papers/icprv-2027-short/`  
  Alternative: `latexmk -pdf main.tex` when TeX Live / MiKTeX is installed
- Target layout: scientific content ≤8 pages (excl. refs); refs free; mandatory self-review = exactly 2 final pages
- Category intent: **Resource / empirical evaluation** (evaluation protocol), not method novelty
- Supporting notes: `LITERATURE_IMITATION_NOTES.md`, `NUMBER_AUDIT.md`, `AGENT_HANDOFF_AND_POLISH_PLAN.md`

## Current page map (`main.pdf`, 2026-12-04 polish)

| Pages | Content |
|---|---|
| 1–7 | Scientific body (title → conclusion); **≤8 allowed** |
| 8–9 | References |
| 10–11 | Mandatory Paper Self-Review (Q1–Q5 then Q6) |

Density restored without training: compact reference Acc table, answerable ΔAcc figure, aug ΔAcc table, RR table + heatmap. Protocol overview `fig1.pdf` and native Acc `fig3b` kept local but **omitted** to stay under the Short budget (answerable-control figure carries the native confound message).

2026-12-05: surgical de-AI prose pass on abstract/intro/related/native closer/takeaways/conclusion/self-review Q1–Q5 (numbers unchanged).

## Page check command
```powershell
pdftotext -layout main.pdf -
```
Look for `References` then `Mandatory Paper Self-Review` spanning two pages.
