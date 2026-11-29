---
name: sedm-policy-change
description: Procedure for changing HoneyIQ's decision logic: the SEDM table in defender/matrix_policy.py, band/rate/reputation thresholds, override rules R1–R4, TransitionModel probabilities, threat/reward formulas, or adding a new override or dynamic mechanism. Use before editing any of those, or when asked to "tune", "improve the policy", "add a rule" or "make it adaptive".
---

# Changing the SEDM policy safely

The SEDM *is* the thesis contribution. Every cell, threshold and rule is cited in thesis-01 Ch.3,
`docs01/defender.md`, `docs01/parameter_selection.md`, `explanation.md` and `slides-01/`. A change
that can't be justified in one sentence of prose doesn't belong in the table.

## 1. Classify the change

| Change | Blast radius | Requires |
|---|---|---|
| New opt-in mechanism (default off) | Low | invariant + own experiment + docs01 section |
| New override rule (e.g. R5) | Medium | position in precedence order justified; `info["override_applied"]` label; invariants for its precedence |
| Threshold value change | **High** | evidence that the old value is miscalibrated against a real signal (rule 6 in CLAUDE.md); all headline numbers regenerated |
| SEDM cell change | **High** | proportionality argument; monotonicity kept, or a deliberate exception agreed with the user; all headline numbers regenerated |
| TransitionModel / severity / threat weights | **Very high** | every esc_risk and band shifts, so the full evaluation and all thesis tables regenerate |

For any **High** or **Very high** change, confirm with the user before editing. Those changes invalidate the thesis's results chapter.

## 2. Design checks (answer in writing before coding)
- **Signal:** what observed quantity drives this, and is it actually available at decision time in
  *both* the env and the live pipeline? If it exists only in one, it must default off in the other
  (see how `reputation` is out-of-band and 0.0 in the env).
- **Precedence:** where does it sit in R4 → R1 → R2 → R3, and what happens when two rules both apply?
  Only the first-firing label is logged, so make sure that's still informative.
- **Upgrade semantics:** overrides upgrade the *matrix base action* by one level. They never jump to a
  fixed severity. Keep it that way unless asked.
- **Defaults-off:** at its default, the mechanism must produce identical actions for every
  (stage, attack, rate, intent, reputation). Prove it with an invariant.
- **Counterfactual logging:** if a controller observes a rule's firing rate, record the condition
  *before* short-circuiting (see how `r3_condition` is recorded ahead of R4/R1/R2 in `_apply_overrides`).
- **Non-claims:** write down what it doesn't do, and put that in the docstring.

## 3. Implement
- Change `matrix_policy.py` only. `PolicyEngine` and `Defender` must pick it up through `MatrixPolicy`.
  Thread any new input as a keyword argument with a neutral default through
  `decide` → `decide_from_state` → `Defender.observe` → `PolicyEngine.decide`.
- New constants are UPPER_CASE at module top, each with a rationale comment.
- Expose every intermediate value in the `info` dict.

## 4. Verify
1. `check_invariants.py`: all groups pass. Add invariants for the new behaviour, at its default and when enabled.
2. Smoke: `python main.py demo --steps 50 --no-render --no-plot --log-dir results/_scratch/demo` and
   `python -m opencanary_integration.emulator.scenario --quiet`.
3. Measure with a paired experiment (`experiment-protocol` skill). For High-radius changes, re-run the
   primary protocols (`run-evaluation` skill) into scratch first and diff against the cited numbers.

## 5. Propagate
Use the `research-sync` skill. At minimum, update `docs01/defender.md` (table and rules),
`docs01/parameter_selection.md`, `docs01/api_reference.md` if signatures changed, and the
`thesis-01/doc0` and `latex` methodology chapter (both, kept in sync). If the cheat-sheet table changed,
update `explanation.md` and `slides-01/`. Add a `docs/BUGS_AND_FIXES.md` entry if the change fixes a defect.
