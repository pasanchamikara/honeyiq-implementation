---
name: experiment-protocol
description: Design and write a new HoneyIQ experiment (a thesis-01/eval_scripts/eval_*.py script) that produces citable, reproducible numbers with raw counts, Wilson CIs, paired seeds and a JSON artifact. Use when asked to evaluate a new mechanism, compare two configurations, run an ablation or sensitivity sweep, or answer "does X improve Y?".
---

# Writing a HoneyIQ experiment

The thesis-01 experiments (`eval_primary_benign`, `eval_escalation_mode`, `eval_reputation`,
`eval_adaptive_thresholds`) are the house pattern. New experiments copy that shape so their outputs
can go straight into `thesis-01` via `make_figures.py`.

## Before writing code: the pre-registration block
Put this at the top of the script docstring, and decide it **before** looking at any result:
1. **Question:** one sentence, e.g. "Does EMA escalation change R3's firing rate vs. window?"
2. **Mechanism:** why the change should matter, in terms of the code path.
3. **Primary metric** and its exact definition, reusing `MetricsCollector` / `sedm_eval` definitions where possible.
4. **Protocol:** intents, episodes × steps, benign_ratio, base seed, and the oracle or classifier variant.
   Default to the revised primary protocol (benign 0.3, 50×500, seed 42, `seed + 13*i`).
5. **Comparison:** what A and B are, run on **identical seeds** so trajectories are paired.
6. **What would count as "no effect"**: CIs overlap, or |Δ| below a stated tolerance.
7. **What this experiment cannot show**: e.g. R4 cannot be judged right or wrong without analyst labels.

## Code rules
- Start from `template_eval.py` in this skill's directory and copy it to `thesis-01/eval_scripts/eval_<name>.py`.
- Import `wilson_ci` from `eval_primary_benign` rather than copy-pasting it again.
- Decode labels from `state` before `env.step()` (integrity rule 1). For classifier-driven runs, use the
  `clf_state` substitution exactly as in `evaluate.py`.
- Load the classifier **once** and share it across intents.
- Opt-in features are enabled only inside the experiment, through constructor arguments. Never change a default.
- Track raw TP/FP/TN/FN (or the relevant counts), and save everything to one JSON file:
  `{"meta": {question, protocol, seed, git_sha, sklearn_version, script}, "results": {...}}`.
- `OUT_DIR` honours an env var (`HONEYIQ_OUT_DIR`) so smoke runs can go to `results/_scratch/`.
- Keep figures separate: add a function to `make_figures.py` that reads the JSON. Don't plot inside the eval script.

## Running
1. `check_invariants.py` passes.
2. Smoke: `HONEYIQ_OUT_DIR=results/_scratch/<name> python thesis-01/eval_scripts/eval_<name>.py --smoke`
3. Full run only once the smoke output looks sane. Run it in the background if it's long.
4. Sanity-check the result against the mechanism. An effect bigger than the mechanism can explain is a bug
   until proven otherwise, so run the `eval-integrity` checklist.

## Reporting
A result table with counts, rate, and CI per arm; the Δ with its interpretation against the pre-registered
"no effect" rule; one paragraph of limitations. Negative and null results are reported with the same
prominence as positive ones. The thesis has already kept rejected approaches (DQN) as findings.
