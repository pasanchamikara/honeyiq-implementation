---
name: honeyiq-invariants
description: Run and maintain the HoneyIQ invariant checker, the repo's regression gate in place of a test suite. Use after ANY change to attacker/, environment/, defender/, evaluation/ or opencanary_integration/. Also use before regenerating results, before claiming a change is "verified", or when asked to add a test or regression check.
---

# HoneyIQ invariants: the regression gate

The repo has no pytest suite. `scripts/check_invariants.py` encodes the properties that the
published results depend on. It runs in seconds, writes no files, and exits 1 on any failure.

```bash
python .claude/skills/honeyiq-invariants/scripts/check_invariants.py            # all groups
python .claude/skills/honeyiq-invariants/scripts/check_invariants.py --only sedm,overrides -v
```
Use `venv/Scripts/python` on Windows or `venv/bin/python` on POSIX if the system Python lacks the deps.

## Groups and what a failure means

| Group | Guards | A failure usually means |
|---|---|---|
| `sedm` | 7×3 shape, monotone severity along both axes, threshold ordering, risk ∈ [0,1] | A table edit broke proportionality, so the Spearman ρ and proportionality claims are at risk |
| `overrides` | R1 ALLOW, R4-before-R1, R2/R3 upgrade exactly one level, R3 strict `>`, only R1 downgrades, determinism | The rule order or semantics changed, so thesis Ch.3 and `docs01/defender.md` are now wrong |
| `state` | 24-dim layout and the encode↔decode round-trip | Every harness and the live pipeline may now disagree on what a state means |
| `markov` | Transition matrices are row-stochastic per intent | esc_risk is no longer a probability |
| `env` | Seed determinism, the **info-describes-next_state** contract (Bugs 8/9), benign injection rate, escalation-mode default | Evaluations are irreproducible or label-misaligned |
| `dynamic` | Defaults-off for reputation/adaptive, AdaptiveThresholds bounded, reputation half-life math | An opt-in mechanism leaked into default behaviour |
| `live` | `PolicyEngine` ≡ `MatrixPolicy`; `build_state` ≡ `encode_state` | Training-side and live-side policies diverged |

## Rules
- A failing invariant is information. **Never weaken a check just to make it pass.** If a change is
  *intended* to alter an invariant (e.g. a deliberately non-monotone table cell), confirm with the user,
  update the check and its rationale in the same change, and list every doc or thesis claim affected.
- When adding a mechanism, add its invariant here. Use the `@check("group", "name")` decorator, plain
  `assert` with an informative message, no file I/O, and keep each check under ~1 s.
- Good invariants are properties (monotone, bounded, equivalent, deterministic, defaults-preserving),
  not snapshot numbers. Snapshot numbers belong to experiments (`experiment-protocol` skill).
- "Verified" in a summary means: the invariants pass **and** the relevant smoke run completed. Report both outcomes.
