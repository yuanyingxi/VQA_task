# ICPRv 2027 Short — compile notes

- Template: Springer `llncs.cls` + `splncs04.bst`
- Build: `latexmk -pdf main.tex` from this directory
- Target layout: scientific content ≤8 pages (excl. refs); refs free; mandatory self-review = exactly 2 final pages
- Current `main.pdf`: **9 pages total** ≈ content+refs (pp.1–7) + self-review (pp.8–9). Content before References ends on p.5 → **within Short limit**
- Category intent: **Resource / empirical evaluation** (evaluation protocol), not method novelty
- Supporting notes: `LITERATURE_IMITATION_NOTES.md`, `NUMBER_AUDIT.md`
- **Next-agent handoff + polish checklist:** `AGENT_HANDOFF_AND_POLISH_PLAN.md` (no retraining; fill ~6.5–7.5 content pages using existing figs/tables)

## Page check command
```powershell
pdftotext -layout main.pdf -
```
Look for `References` then `Mandatory Paper Self-Review` spanning two pages.
