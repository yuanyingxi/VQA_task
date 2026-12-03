# Agent Handoff + ICPRv Short Polish Plan

**Audience:** the next Cursor agent (or human) continuing this repo.  
**Updated:** 2026-12-03  
**Primary goal now:** polish and layout-fill the ICPRv 2027 **Short** paper until it feels submission-ready. **Do not retrain.**

Read this file first for submission context. Then still respect:

- [`.cursor/skills/vqa-task/SKILL.md`](../../.cursor/skills/vqa-task/SKILL.md) — project index  
- [`AGENTS.md`](../../AGENTS.md) — env / ops red lines  
- [`LITERATURE_IMITATION_NOTES.md`](LITERATURE_IMITATION_NOTES.md) — writing patterns to imitate  
- [`NUMBER_AUDIT.md`](NUMBER_AUDIT.md) — which table numbers map to which `results/` files  
- [`COMPILE_NOTES.md`](COMPILE_NOTES.md) — build / page rules  
- [`BACKUP_VENUES.md`](BACKUP_VENUES.md) — BMVC / PRCV after ICPRv  

---

## 0. 30-second briefing

| Item | Fact |
|---|---|
| Project | VizWiz-VQA **dual-encoder** robustness study (evaluation protocol, not a new architecture) |
| Past venue | WACV 2027 E&D Round 2 **Rejected** (Submission 1475) |
| Reject root cause | Native exclusive quality groups confounded by answerability / multi-label co-occurrence / priority order; synthetic vs native blur treated too causally |
| What was fixed | Answerable-only, one-vs-rest, priority sensitivity, blur PredU mechanism, softened claims, takeaways |
| Current target | **ICPRv 2027 Short** (CCF-C), Resource / empirical evaluation |
| Deadlines (re-check website) | Registration ~**2027-03-01 AoE**; full paper ~**2027-03-08 AoE** — https://www.icpr2027.com/ |
| Backup venues | BMVC 2027, PRCV 2027 (same science; template swap later) |
| Live Short draft | [`papers/icprv-2027-short/main.tex`](main.tex) → [`main.pdf`](main.pdf) |
| Long WACV-format revision (keep, do not submit to ICPR) | [`papers/revision-resubmission/`](../revision-resubmission/) |
| Training policy | **No retraining** of baseline / text / aug / new seeds for this submission line |

---

## 1. Project thesis (do not drift)

**One-line claim:** Under a **matched** dual-encoder training/fusion protocol on VizWiz, we provide a **confounding-aware evaluation protocol** for synthetic ImageNet-C-style corruptions and native VizWiz quality-flaw associations, plus practitioner takeaways.

**Say:**

- unified / matched **protocol**
- observational **associations** for native flaws
- Resource / evaluation-methodology Short paper

**Do not say:**

- “new framework”
- SOTA / architecture novelty
- “CNN more robust than ViT” unless *this* degradation table clearly supports it
- causal language for exclusive native groups (`cause`, `due to blur`, `robustness of rotation`)

**Closest prior work (must stay sharp in Intro + Self-review Q2):**  
Ishmam et al., *Visual Robustness Benchmark for VQA*, WACV 2025 — off-the-shelf / synthetic-heavy, largely VQAv2-oriented.  
**Our difference:** matched dual-encoder training on VizWiz + native flaw analysis with answerability / multi-label controls + blur→unanswerable artifact explanation.

---

## 2. What this conversation already decided / finished

### 2.1 Venue triage (suitable-only)

Kept only fully topical venues for a **non-architecture empirical** paper:

1. ICPRv 2027 Short — explicit welcome for empirical analyses / benchmarks / evaluation methodologies / resource papers  
2. BMVC 2027 — Datasets and Evaluation + multimodal  
3. PRCV 2027 — Performance Evaluation and Benchmarks + multimodal  

Dropped borderline venues (ICIP page-limit / image-processing tilt; IJCNN method culture + tight deadline; ICONIP/ICTAI too generic).

Source of truth: [`papers/revision-resubmission/VENUE_RECOMMENDATIONS.md`](../revision-resubmission/VENUE_RECOMMENDATIONS.md)

### 2.2 WACV reject revision (already implemented)

Plan file (historical): `wacv_review_revision_*.plan.md`  
Scripts:

- `scripts/revision_controls.py` — answerable-only / one-vs-rest / priority sensitivity  
- `scripts/revision_blur_mechanism.py` — PredU / RR>1 artifact  
- `scripts/revision_aug_native.py` — aug×native note; **aug checkpoints mostly missing**  

Results: `results/revision/` (CSVs, `paper_numbers.md`, `blur_mechanism.md`, plots)

Long paper rewrite lives under `papers/revision-resubmission/` (WACV kit, ~10 pages).  
ICPR Short is a **compressed Resource rewrite**, not a mechanical page chop of the long PDF.

### 2.3 Explicit user decisions

- **No more training** for the submission path (including missing aug `best.pt`).  
- Science is “enough”; remaining work is **polish + template layout / fill Short quality**.  
- This handoff doc should be detailed enough that another agent can continue without re-deriving context.  
- After writing this doc: **self-check, then git commit + push** (requested).

### 2.4 Literature imitation already done

See [`LITERATURE_IMITATION_NOTES.md`](LITERATURE_IMITATION_NOTES.md). Patterns already partially applied in Short `main.tex`:

- Resource framing + numbered abstract findings  
- Ishmam as closest prior  
- RR metric + takeaways + limitations  
- Taori-style synthetic≠native wording  
- AdaRobustness-style empirical checklist tone  

---

## 3. Repo map (submission-relevant)

### 3.1 Code / data / results

| Path | Role |
|---|---|
| `src/models/`, `src/models/common/` | Encoders + combined dual-encoder models |
| `src/configs/` | Per-model configs; locked recipe EP=30, BS=64, LR_IMG=5e-5, LR_TXT=5e-4, WD=0.05 |
| `src/{dataset,engine,metrics,augmentation,quality_flaws}.py` | Data, train/eval loop, VizWiz Acc, augs, flaw CSV offsets |
| `scripts/train.py`, `scripts/test.py`, `scripts/run_seeds.py` | Train / eval / multi-seed (**do not run for polish**) |
| `scripts/degradation_sweep.py` | Exp A synthetic corruptions on test images |
| `scripts/quality_stratify.py` | Exp B native flaw stratification |
| `scripts/revision_*.py` | Post-hoc confounding / blur / aug notes |
| `results/run_seeds_summary/` | Baseline + aug summary logs |
| `results/degradation/summary.csv` | Synthetic RR / Acc |
| `results/revision/` | Control analyses for paper tables |
| `checkpoints/` | Many `best.pt` missing locally — do not block on restoring for Short |

### 3.2 Paper trees (do not confuse)

| Tree | Purpose | Submit to ICPRv? |
|---|---|---|
| `papers/icprv-2027-short/` | **Active** LNCS Short + self-review | **YES** |
| `papers/revision-resubmission/` | WACV-format revised long draft + venue notes | No (asset mine for figures/tables) |
| `papers/wacv-2027-author-kit-template/` | Older WACV kit copy | No |

### 3.3 Environment

- Conda env only: `D:\Anaconda\envs\VQA_task\python.exe`  
- From repo root: `conda activate VQA_task` then `python -m scripts.<name>`  
- Never system Python for torch work  
- Local `inspect.py` can shadow stdlib → `python -I` for scipy one-offs  

### 3.4 Metrics

- Headline: official VizWiz `vqa_accuracy` (filters `answer_confidence=="no"`)  
- Secondary only: `sbert_similarity` — never lead results  
- Robustness: `RR = Acc(c) / Acc(ref)`; ΔAcc in percentage points  

---

## 4. Current Short draft status (as of handoff)

### 4.1 Build facts

- Class: Springer `llncs.cls`, bib style `splncs04.bst`  
- Build: from `papers/icprv-2027-short/` run `latexmk -pdf main.tex`  
- Recent `main.pdf`: **9 pages total**  
  - Scientific content + start of refs ~ pages 1–5  
  - Remaining refs ~ pages 6–7  
  - Mandatory self-review = pages 8–9 (**exactly 2 pages required**)  
- **Page budget under-filled:** ICPRv allows **8 pages of content excluding references**. Current body before `References` is only ~4.5–5 pages → Short can feel thin. Polish plan below is mainly to **fill quality**, not to invent experiments.

### 4.2 What is already in Short `main.tex`

- Title: confounding-aware evaluation protocol  
- Abstract with three numbered findings + Resource closing  
- Intro contributions + scope  
- Short related work (Ishmam / Taori / AdaRobustness cite)  
- Protocol section (axes A/B/C)  
- Results: RR table + heatmap, answerable-only table, one-vs-rest table, native figure, blur artifact paragraph, aug paragraph, takeaways  
- Conclusion + limitations  
- Self-review Q1–Q6  

### 4.3 Known gaps vs long revision draft

Missing or only verbal (available as assets to restore **without training**):

- Compact **reference accuracy** table  
- Full **augmentation ΔAcc** table (numbers exist in `results/run_seeds_summary/augment/*.txt` and long `sec/5_result.tex`)  
- Figure `answerable_vs_all_delta.png` (already copied under `figures/`)  
- Optional protocol overview `fig1.pdf`  
- Optional corruption examples `fig2_*.pdf` only if still under ~7 content pages after other adds  

### 4.4 Number audit posture

[`NUMBER_AUDIT.md`](NUMBER_AUDIT.md) says primary tables match logs.  
**Do not invent new numbers.** If a restored table disagrees with `results/`, prefer `results/` and fix the table.  
Aug×native fine-grained tables remain **dropped** (missing checkpoints).

---

## 5. Detailed polish + layout-fill plan (NEXT AGENT: execute this)

**Success target:** a Short PDF that (a) uses ~6.5–7.5 of the 8 content pages, (b) looks like a complete Resource paper, (c) keeps claims soft and audited, (d) has clean LNCS formatting and a compliant 2-page self-review.

### Phase A — Inventory before editing (30–60 min)

1. Recompile once; run `pdftotext -layout main.pdf -` and note where `References` and `Mandatory Paper Self-Review` start.  
2. List figures present in `figures/` and which are unused in `main.tex`.  
3. Open long draft tables in `papers/revision-resubmission/sec/5_result.tex` and mark candidates to **copy** (not recalculate).  
4. Skim `NUMBER_AUDIT.md` and `results/revision/paper_numbers.md`.

### Phase B — Fill visual / tabular density (highest impact)

Work only in `papers/icprv-2027-short/main.tex` (+ figures already local).

**B1. Add answerable-control figure**

- Insert `answerable_vs_all_delta.png` near the answerable-only / native discussion.  
- Caption must say exclusive-group ΔAcc for all vs answerable-only; observational.  
- Width ~0.85–0.95 `\linewidth`; avoid Overfull.

**B2. Restore compact reference Acc table**

- Source: long draft `tab:reference_accuracy` or `results/run_seeds_summary/baseline/summary.txt`.  
- Keep short: vision×LSTM block + best combo row is enough; text sweep can be one sentence if space tight.  
- Place early in Results (“Reference accuracy”).

**B3. Restore augmentation table**

- Source: long draft `tab:data_augmentation` (VGG16+LSTM vs ConvNeXt+DeBERTa ΔAcc ± std).  
- Replace the current prose-only aug paragraph with **table + 3–4 interpreting sentences**.  
- Explicitly state: measured on natively degraded VizWiz test (>90% flawed), not clean ImageNet-style robustness.

**B4. Optional protocol figure**

- If after B1–B3 content pages are still <~6.5, add shrunk `fig1.pdf` in Protocol section.  
- If already ≥7.0 content pages, skip fig1/fig2 to avoid spilling past 8.

**B5. Caption / float hygiene**

- Use `[t]` / `\FloatBarrier` before bibliography (already partly present).  
- Running heads: keep `\titlerunning` / `\authorrunning` short.  
- No duplicate float destination warnings if avoidable.

### Phase C — Prose polish (imitate literature notes)

**C1. Abstract / Intro**

- Keep Resource wording (“evaluation protocol”, “reusable methodology”).  
- Ensure three findings stay empirical, not methodological invention.  
- Scope paragraph stays: dual-encoder classification on VizWiz only.

**C2. Causal-language sweep (mandatory)**

Search `main.tex` for and rewrite if needed:

- cause / causes / caused  
- due to  
- proves / proof that  
- more robust because  

Prefer: associate / under exclusive grouping / under our protocol / artifact / sensitivity.

**C3. Related work**

- Keep one sharp Ishmam contrast sentence.  
- Keep Taori / Chen2023NeurIPS for synthetic vs natural / VL corruption benchmarking.  
- Do not expand into a survey.

**C4. Results narrative**

- After RR table: “degradation-specific; no universal ranking.”  
- After native controls: exclusive rotation “headline” is unstable → report controls.  
- Blur: RR>1 explained by PredU / GT-unanswerable Acc; cite ResNet numbers from `blur_mechanism.md`.  
- Takeaways: keep 4 bullets, actionable.

**C5. Self-review (exactly 2 pages after refs)**

ICPRv requires Q1–Q5 on page 1 of self-review, Q6 on page 2. Verify after compile:

1. Main contribution = protocol + controls + takeaways (Resource)  
2. Closest prior = Ishmam; difference as above  
3. Evidence = listed tables/figures/logs  
4. Limitations = single dataset, dual-encoder only, fixed text in vision sweeps, residual confounding, incomplete weight archive  
5. Importance = assistive VQA evaluation checklist  
6. LLM-usage = honest, anonymous, no fabricated results; human validated numbers against `results/`

Do **not** put new scientific claims only in self-review.

### Phase D — Consistency / submission gate

1. Spot-check every numeric table against `NUMBER_AUDIT.md` sources.  
2. `latexmk -pdf -interaction=nonstopmode main.tex`  
3. Confirm:
   - no Fatal / important Overfull on tables  
   - content pages before `References` ≤ 8  
   - self-review spans exactly 2 final pages  
   - anonymous authors  
4. Update `COMPILE_NOTES.md` with final page map.  
5. Re-check https://www.icpr2027.com/ instructions (deadlines, double-blind, self-review rules) before human upload.

### Phase E — Explicitly out of scope

- `scripts/train.py`, `run_seeds.py`, restoring 48 aug checkpoints  
- New models, VLM baselines, hyperparameter changes  
- Rewriting exclusive native results as causal  
- Submitting `revision-resubmission/main.pdf` to ICPRv  
- Expanding to Long unless Short truly cannot fit required controls (controls already fit; prefer fill Short)

### Suggested execution order for next agent

```text
A inventory → B1 figure → B2 ref table → B3 aug table → compile page check
→ optional B4 fig1 → C prose + causal sweep → C5 self-review fit
→ D gate → update COMPILE_NOTES
```

Estimated effort if uninterrupted: **0.5–1.5 days** of editing/compile loops (no GPU training).

---

## 6. Key numbers the next agent should not “rediscover by training”

Use these as anchors; full detail in `results/`:

- Synthetic RR@5 (from paper / `summary.csv`): e.g. ResNet noise **0.885**; all blur RR **>1** (~1.028–1.044)  
- ConvNeXt exclusive blur Δ: **+0.69 → −2.68** pp after answerable-only  
- Exclusive rotation Δ roughly **−5.7 to −9.6** pp → one-vs-rest roughly **−1.2 to +0.4** pp  
- ResNet blur PredU: **44.4% → 52.7%**; GT-unanswerable Acc **84.0% → 88.8%**; answerable Acc ~flat  
- Aug: VGG random crop **+1.48±0.42** pp; Mixup **−4.80±0.34** (VGG) / **−2.75±0.16** (ConvNeXt+DeBERTa)  

If restoring tables, copy from long draft or regenerate text from these logs — **do not retrain**.

---

## 7. Red lines (agent must obey)

1. No training / no new seeds / no checkpoint hunts that block polish.  
2. No claim inflation beyond audited associations.  
3. Keep ICPRv category as **Short Resource / empirical**.  
4. Self-review must remain anonymous and exactly 2 pages.  
5. Do not delete `revision-resubmission/`; it is the table/figure quarry.  
6. Headline metric remains VizWiz VQA Acc; SBERT secondary only.  
7. `gaussian_blur` train aug is `p=0.5` if mentioned.  
8. Freezing story = “last stage” fairness; VGG fc6+fc7 trainable is intentional.  

---

## 8. Acceptance checklist (definition of done for polish)

- [ ] `main.pdf` rebuilt cleanly from `main.tex`  
- [ ] Content before References uses most of the 8-page allowance without exceeding it  
- [ ] Answerable delta figure present  
- [ ] Reference Acc table and Aug ΔAcc table present (or explicitly justified omission in COMPILE_NOTES — default is **present**)  
- [ ] Causal-language sweep done  
- [ ] Self-review Q1–Q6 complete, 2 pages, anonymous  
- [ ] Numbers spot-checked vs `NUMBER_AUDIT.md`  
- [ ] `COMPILE_NOTES.md` updated with final page structure  
- [ ] Human still must upload to CMT and verify website deadlines  

---

## 9. After ICPRv (only if needed)

See [`BACKUP_VENUES.md`](BACKUP_VENUES.md). Same science; swap template; may restore one more appendix table. Still no mandatory retraining.

---

## 10. Pointers for humans / agents opening a fresh chat

1. Read **this file**.  
2. Read `SKILL.md` + `AGENTS.md`.  
3. Open `papers/icprv-2027-short/main.tex` and execute **Section 5**.  
4. Do not restart venue search unless deadlines change on the official site.  
5. Do not reopen “should we train VLMs?” — already decided **no**.
