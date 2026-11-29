---
name: run-evaluation
description: Run HoneyIQ evaluations (evaluate.py, evaluation/sedm_eval.py, thesis-01/eval_scripts/*, main.py demo/compare, the OpenCanary scenario) reproducibly, without clobbering committed results, and read their outputs correctly. Use when asked to run, re-run, regenerate, smoke-test or compare evaluation numbers, or before quoting any metric.
---

# Running HoneyIQ evaluations

## 1. Choose the right protocol

| Question | Script | Protocol (fixed; do not improvise) | Variant |
|---|---|---|---|
| Headline det/FP rate with CIs (thesis-01 primary) | `thesis-01/eval_scripts/eval_primary_benign.py` | original: benign 0.0, 30×200 · **revised primary: benign 0.3, 50×500** | classifier-driven |
| Per-intent reward/action distribution + plots | `evaluate.py` | `--episodes 30 --steps 200 --seed 42` (`--benign-ratio 0.3` for mixed) | classifier-driven |
| Precision/recall/F1/F2, proportionality, late-miss, containment, Spearman ρ | `python -m evaluation.sedm_eval` | `--episodes 50 --steps 500 --benign-ratio 0.30 --variant both` | oracle **and** classifier |
| Window vs EMA escalation | `thesis-01/eval_scripts/eval_escalation_mode.py` | as in script | — |
| Reputation (R4) | `thesis-01/eval_scripts/eval_reputation.py` | as in script (env has no IP identity; R4 only exists via this harness or the live scenario) | — |
| AdaptiveThresholds trace | `thesis-01/eval_scripts/eval_adaptive_thresholds.py` | as in script | — |
| Live pipeline end-to-end | `python -m opencanary_integration.emulator.scenario --quiet` | `--scenario kill_chain` | — |
| Thesis figures from the JSON above | `thesis-01/eval_scripts/make_figures.py` | after the eval scripts | — |

Seeds: base 42, and episode i uses `42 + 13*i`. Changing the seed or the episode budget makes a different
experiment, so name it as one.

## 2. Pick the output location before you run

- **Smoke / exploratory:** always redirect output to `results/_scratch/<name>/`
  (`--out-dir`, `--log-dir`). Use `--episodes 3 --steps 50`.
- **Deliberate regeneration of a cited artifact:** write to the canonical path only after the user asks,
  and only after `check_invariants.py` passes. Then run `git diff --stat results/ logs/` and report which
  files changed.
- The `thesis-01/eval_scripts/*` scripts hard-code `results/thesis01_eval/`. For a smoke run, copy the
  script to the scratchpad and change `OUT_DIR`, or run it only when regeneration is intended.
- If a run polluted canonical artifacts by accident: `git checkout -- results/ logs/`.

## 3. Run

```bash
python .claude/skills/honeyiq-invariants/scripts/check_invariants.py   # gate first
python evaluate.py --episodes 3 --steps 50 --out-dir results/_scratch/eval_smoke
```
A full protocol can take minutes, so run it in the background and wait for the notification instead of polling.
A sklearn `InconsistentVersionWarning` when loading `models/classifier.joblib` is a reproducibility
finding. Report it; don't suppress it.

## 4. Read outputs correctly

- `evaluate.py` → `evaluation_summary.csv` (mean ± std across episodes), `action_distribution.csv`,
  `sedm_table.csv`, PNGs, and per-intent `opencanary_*_audit.jsonl`. Per-episode FPR has tiny denominators
  at benign 0.0, so prefer pooled counts from `eval_primary_benign.py`.
- `sedm_eval` → `sedm_eval_results.json` (oracle) and `sedm_eval_results_clf.json` (classifier). Oracle
  specificity/FPR are tautological under R1, so only cite them as an upper bound.
- `results/thesis01_eval/*.json` → raw TP/FP/TN/FN plus Wilson CIs. These are the numbers the thesis should cite.
- Known caveat: stage/attack-type breakdowns from `evaluate.py` may be shifted one step (see CLAUDE.md
  "Known open issues"). Don't build a new claim on them without the `eval-integrity` check.

## 5. Report

For each number, give: value, CI or ±std, n (attack steps / benign steps), variant (oracle or classifier),
protocol (benign ratio, episodes×steps, seed), and source file. Compare against the currently cited value
and call out any change beyond the CI. If a run was skipped or failed, say so with the error output.
