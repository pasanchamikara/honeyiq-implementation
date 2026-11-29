---
name: research-sync
description: Keep HoneyIQ's written claims consistent with code and results across README.md, docs01/, thesis-01/doc0 (Markdown) ⇄ thesis-01/latex (LaTeX), slides-01/, explanation.md and summary.md. Use after any code or result change, when editing thesis or doc text, when asked to "update the docs/thesis", or when checking that a number is still correct.
---

# Research sync: one fact, many places

## Where facts live

| Fact type | Source of truth | Mirrors that must agree |
|---|---|---|
| SEDM table, R1–R4, thresholds | `defender/matrix_policy.py` | `docs01/defender.md`, `docs01/parameter_selection.md`, thesis-01 Ch.3 (md + tex), `appendix_b_hyperparams`, `explanation.md`, `slides-01/slides.tex`, `slides-01/simple_explanation.md`, README |
| Headline det/FPR + CIs | `results/thesis01_eval/primary_benign_comparison.json` | thesis-01 Ch.4 + abstract + conclusion, slides-01, README Key Results |
| Extended metrics (F1, proportionality, ρ) | `logs/sedm_eval_results*.json` or `results/thesis01_eval/sedm_eval_reeval/` | README Extended Metrics, thesis-01 Ch.4 |
| Per-intent reward/actions | `results/**/evaluation_summary.csv`, `action_distribution.csv` | README, thesis-01 Ch.4 |
| Dynamic mechanisms | `results/thesis01_eval/{escalation_mode_comparison,reputation_*,adaptive_thresholds_trace}.json` | `docs01/dynamic_response.md`, thesis-01 Ch.4/5 |
| Classifier accuracy and noise robustness | `logs/classifier_eval_report.json`, `logs/classifier_noise_robustness.json` | README, thesis-01 Ch.4/5 |
| API signatures | the code | `docs01/api_reference.md`, `thesis-01/*/appendix_a_api` |
| Figures | `results/**.png`, `logs/*.png`, `thesis-01/eval_scripts/make_figures.py` | `thesis-01/latex/figures/` (copied, so re-copy after regenerating) |

`thesis-01/doc0/NN_*.md` and `thesis-01/latex/chapters/NN_*.tex` are a **pair**. Edit both in the same
change with the same content. `docs/` and `thesis/` are legacy, so leave them alone unless asked.

## Procedure
1. **Inventory:** grep every mirror for the changed fact, e.g. `grep -rn "0\.65\|ESC_HIGH" docs01 thesis-01 slides-01 README.md explanation.md`.
   Search numbers in several renderings (`0.80`, `80%`, `0.8`, LaTeX `80\%`).
2. **Trace:** for each number, open its source file and confirm the exact value and protocol. If no
   source exists, the number is **unsourced**. Flag it; don't invent a source.
3. **Edit** prose so the number, its CI or n, the variant (oracle or classifier), and the protocol all
   travel together. Keep the house tone: plain, explicit about limits, no "near-perfect" without the
   synthetic-data caveat.
4. **LaTeX hygiene:** escape `%`, `_`, `&`; keep `\label`/`\ref` names stable; tables use `booktabs`
   like the existing chapters. No toolchain is installed here, so check the syntax by eye and say it's uncompiled.
5. **Report** a table of every location touched (file:line, old → new, source file). List every number
   you found stale but did not change, and say why.

## Red flags to stop and report rather than "fix"
- Two sources disagree (e.g. README vs. a JSON). That's an integrity question, so use the `eval-integrity` skill.
- A prose claim is stronger than the evidence ("eliminates false positives", "real-world").
- A figure in `thesis-01/latex/figures/` is older than its source PNG or JSON.
