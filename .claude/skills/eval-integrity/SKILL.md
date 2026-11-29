---
name: eval-integrity
description: Audit checklist for any HoneyIQ code that computes or reports metrics: evaluation loops, MetricsCollector, sedm_eval, thesis-01/eval_scripts, plots and tables. Use when writing or reviewing evaluation code, when a number looks too good or too bad, when two scripts disagree, or before a metric goes into the thesis.
---

# Evaluation integrity checklist

This project has already shipped two independent label-lag bugs that inflated FPR by up to 10×.
They lived in code that "only" computed statistics. Treat every evaluation loop as guilty until it
passes this list. Cite file:line for each item.

## A. Temporal alignment (the Bug 8/9 family)
1. Is every label used for scoring (`is_attack`, attack type, stage, threat) decoded from the **same**
   `state` the action was chosen from, *before* `env.step(action)`?
   The env contract (checked by the `env` invariant group) is that `info` from `step()` describes
   the returned `next_state`.
2. Are **all** recorded fields aligned, not just `is_attack`? A dict that mixes the aligned
   `is_attack` with t+1 `attack_type`/`kill_chain_stage` is a partial fix (see the CLAUDE.md known issue
   in `evaluate.py`).
3. Do `features` fed to the classifier come from the `info` that produced `state` (the previous step's
   `info`, or the reset `info`)?
4. Is the reward attributed correctly? `env.step(a)` scores `a` against step t+1's threat. That's
   acceptable for a descriptive number only if the report says so.

## B. Tautology and leakage
5. Does the policy decide from ground truth (oracle) while being scored against that same ground truth?
   Then FP=0 and Det=1 hold by construction (R1). Is the variant labelled?
6. Classifier-driven variant: is `state[0:10]` fully zeroed before writing the predicted one-hot? Are
   stage/intent still ground truth, and is that disclosed? (Intent being known to the defender is an
   assumption the thesis must state.)
7. Was the classifier evaluated on data generated with a seed or generator path disjoint from its training
   data? Is `models/classifier.joblib` the model the numbers claim?

## C. Statistics
8. Raw counts (TP/FP/TN/FN) tracked and reported, not only rates.
9. Wilson 95% CI for every proportion. Use `wilson_ci` from `thesis-01/eval_scripts/eval_primary_benign.py`
   rather than re-implementing it.
10. Small denominators: how many benign steps back the FPR? At `benign_ratio=0.0` it may be single
    digits, so the claim must be qualified or the mixed protocol used.
11. Mean of per-episode rates vs. pooled rate: which one is reported, and is it consistent across
    tables? Per-episode means over-weight short or rare-class episodes.
12. Paired comparisons (A vs. B) use identical seeds and trajectories. State a difference as significant
    only if the CIs separate or a paired test supports it.

## D. Definitions
13. "Detection" = action ≥ LOG on an attack step (`MetricsCollector`); "FP" = action ≥ LOG on a benign
    step. Does the new code use the same threshold? If it uses another (e.g. ≥ BLOCK for "containment"),
    is the metric named differently?
14. Proportionality and late-stage-miss definitions match `evaluation/sedm_eval.py` and thesis Ch.4.

## E. Artifacts
15. Output goes to a scratch dir unless regeneration is intended. No canonical file was silently overwritten.
16. Every number placed in prose maps to a file and the command that produced it (`research-sync` skill).

## How to report
For each finding give: checklist item, file:line, a concrete failure scenario (inputs → wrong number),
estimated direction and size of the bias, and whether any currently cited number is affected. Separate
**confirmed** findings (you reproduced the effect, e.g. with a 3-episode scratch run comparing aligned vs.
lagged scoring) from **plausible** ones. Don't fix evaluation code silently. A fix changes published numbers,
so it goes through `research-change` / `research-sync`.
