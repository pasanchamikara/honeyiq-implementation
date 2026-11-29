# HoneyIQ — Research Implementation Guide

HoneyIQ is a thesis research codebase. It is an attacker–defender simulation in which a
**Markov-chain attacker** walks the Lockheed Martin Cyber Kill Chain and emits
synthetic UNSW-NB15-style flow features. A **deterministic Stage-Escalation Decision
Matrix (SEDM)** chooses one of five honeypot actions per step. A RandomForest
classifier supplies the attack-type guess; the SEDM itself has no learned parameters.

The product of this repo is **defensible numbers and an honest thesis**, not features.
A change that makes a metric look better without a mechanism you can explain is a
regression. Interpretability is the thesis's core argument (DQN was tried and removed,
see `docs01/dqn_practicality.md`). Don't reintroduce opaque learning without the user
explicitly asking.

## Canonical vs. legacy — read the right thing

| Area | Canonical (current) | Legacy (history only; don't update unless asked) |
|---|---|---|
| Docs | `docs01/` | `docs/` (pre-SEDM; describes DQN as active). Exception: `docs/BUGS_AND_FIXES.md` is the live bug log |
| Thesis | `thesis-01/` (`doc0/*.md` ⇄ `latex/chapters/*.tex`, `eval_scripts/`) | `thesis/` |
| Slides | `slides-01/` | `thesis/slides/` |
| Thesis-grade results | `results/thesis01_eval/` | `results/evaluation*/`, `logs/*` (still cited; regenerate deliberately) |
| Plain-language explainer | `explanation.md` | — |
| Latest change summary | `summary.md` | — |

Dead code, kept on purpose. Don't import or "fix" it unless asked:
- `defender/dqn.py`, `models/*dqn_agent.pt`, `torch` in `requirements.txt`.
- `train.py`'s `dqn_config`, and `Defender.learn()`, `epsilon`, `steps_done`, which are stubs.
- `opencanary_integration/dispatcher/`, which imports a missing `dispatcher.models` and is orphaned.

## Architecture in one screen

```
attacker/        attack_types.py (enums, ATTACK_SEVERITY, KILL_CHAIN_WEIGHT, feature dists, personas)
                 transition_model.py (intent-shaped Markov chains)  attacker.py (session-coherent traffic)
environment/     cyber_env.py — CyberSecurityEnv (Gymnasium) + encode_state()  ← the 24-dim contract
defender/        matrix_policy.py — SEDM table + R1–R4 overrides   (THE policy)
                 classifier.py (RF)  honeypot.py (actions, threat level, reward)  defender.py (orchestrator)
                 adaptive_thresholds.py (bounded RATE_THRESHOLD deadband, opt-in)
evaluation/      metrics.py (MetricsCollector)  sedm_eval.py (extended metrics, oracle vs classifier)
opencanary_integration/  ingest → engine (session_tracker, reputation, state_builder, policy_engine) → emulator
evaluate.py      primary 4-intent evaluation + OpenCanary demo      main.py  demo|compare|train|analyze
```

Decision path: stage + intent → `TransitionModel` gives `esc_risk = P(next stage > current)`.
That risk falls into a band (<0.35 Low, <0.65 Medium, else High), the band picks `_SEDM[stage][band]`,
and the overrides run in this order: **R4** (reputation ≥ 0.60, upgrade) → **R1** (NORMAL → ALLOW) →
**R2** (DOS/WORMS, upgrade) → **R3** (rate > 0.80, upgrade). An "upgrade" moves one level up, clamped at ALERT.
`composite_risk` is for logging only and never changes the action.

State vector (`encode_state`), shared by the env, every harness, and the live pipeline:
`[0:10]` attack one-hot · `[10:17]` stage one-hot · `[17]` threat · `[18]` count/100 · `[19]` escalation rate · `[20:24]` intent one-hot.

## Research-integrity rules (non-negotiable)

1. **Score an action against the observation it was chosen from.** `env.step(a)` returns `info`
   for the *next* state. Decode labels from `state` **before** calling `env.step()`.
   This bug was introduced twice independently (Bugs 8 and 9 in `docs/BUGS_AND_FIXES.md`) and
   inflated FPR by up to 10×. Any new loop must follow the pattern in
   `thesis-01/eval_scripts/eval_primary_benign.py`.
2. **Oracle numbers are tautological.** When the SEDM decides from ground-truth `state[0:10]`,
   R1 guarantees FP = 0. Headline detection/FP claims must come from the **classifier-driven** variant:
   replace `state[0:10]` with the classifier's predicted one-hot, decide from that, and score against
   ground truth. Label every reported number oracle or classifier-driven.
3. **Report rates with raw counts and Wilson 95% CIs.** If a rate has a small denominator (e.g. FPR at
   `benign_ratio=0.0`), say so. Don't publish a bare "0.00%".
4. **Synthetic-data caveat travels with every headline.** Classes come from disjoint parametric
   distributions, so near-perfect accuracy is expected and optimistic. Cite the noise-robustness
   sweep (`logs/classifier_noise_robustness.json`) wherever near-perfect accuracy is claimed.
5. **New behaviour defaults off.** Every new parameter must reproduce the prior behaviour exactly at
   its default (the convention behind `escalation_mode="window"`, `reputation=0.0`, `adaptive_thresholds=None`).
   An opt-in mechanism is evaluated in its own experiment and never silently folded into headline numbers.
6. **Don't adapt what has no signal.** `ESC_LOW_THRESHOLD`/`ESC_HIGH_THRESHOLD` bucket a static,
   hand-authored Markov output, so nothing observable can calibrate them. Every adaptive mechanism must
   name the real signal it adapts to, and what it does **not** claim (see `AdaptiveThresholds` docstring).
7. **Seeds are explicit and fixed.** The base seed is 42, and episode `i` uses `seed + i*13`. Use the same
   seed for paired comparisons (A/B over the same attacker trajectory).
8. **Never let smoke runs overwrite real artifacts.** Point `--out-dir`/`--log-dir` at
   `results/_scratch/` (gitignored) for anything except a deliberate regeneration. If a smoke run did
   overwrite `results/` or `logs/`, restore with `git checkout -- results/ logs/`.
9. **Don't retrain or overwrite `models/classifier.joblib`** (or `models/opportunistic/`) unless asked.
   Every downstream number depends on it. If you do retrain, record the sklearn version and holdout accuracy.
10. **Numbers have provenance.** Any figure in README / `docs01/` / `thesis-01/` / `slides-01/` must be
    traceable to a file under `results/` or `logs/` and the command that produced it. If code changes
    invalidate a number, regenerate it or mark it stale. Never hand-edit a number.

### Known open issues (unverified impact — confirm before citing or fixing)
- `evaluate.py::evaluate_intent` re-aligns only `info["is_attack"]`. `attack_type`,
  `kill_chain_stage`, and `threat_level` in `StepRecord` still come from step t+1. The same goes for
  `kc_counts` and the OpenCanary audit lines. Stage/attack breakdowns from that script may be shifted by one step.
- `CyberSecurityEnv.step()` computes `reward` for action *t* against the attacker's step *t+1*, so
  "mean reward" inherits the same lag. Reward is descriptive only (the SEDM doesn't learn), but say so if you cite it.
- `SessionState.last_seen` defaults to the naive `datetime.utcnow`. It's harmless today because `update()`
  always sets an aware datetime, but it's a trap for new constructors.
- `Defender.observe()` decides from `state` (oracle) and returns the classifier's prediction alongside
  it. Callers that want classifier-driven decisions must do the `clf_state` substitution themselves.

## Commands

Python 3.12+. Windows (this machine) uses `venv\Scripts\python`; POSIX uses `venv/bin/python`.
```bash
python -m venv venv && venv/Scripts/python -m pip install -r requirements.txt   # torch is optional/unused
python .claude/skills/honeyiq-invariants/scripts/check_invariants.py          # ~seconds; run after ANY code change
python evaluate.py --episodes 30 --steps 200 --seed 42 --out-dir results/_scratch/eval
python -m evaluation.sedm_eval --episodes 50 --steps 500 --benign-ratio 0.30 --variant both --log-dir results/_scratch/sedm
python thesis-01/eval_scripts/eval_primary_benign.py     # writes results/thesis01_eval/ (canonical, deliberate only)
python main.py demo --steps 50 --no-render --no-plot --log-dir results/_scratch/demo   # smoke of Defender.observe
python -m opencanary_integration.emulator.scenario --quiet                            # live-pipeline smoke
```
There is no pytest suite. `check_invariants.py` is the regression gate. Use small episode counts
(`--episodes 3 --steps 50`) for smoke runs, and full protocols only to regenerate cited numbers.
No LaTeX toolchain is installed here, so edit `.tex` but don't claim it compiles.

## Code conventions
- Enums are `IntEnum`; index arrays by `int(enum)`. Never hard-code numeric offsets outside `encode_state`.
- Tunables are module-level UPPER_CASE constants, each with a comment giving its rationale and calibration.
  Mirror every new one in `docs01/parameter_selection.md`.
- Decisions must stay explainable. Anything that changes an action must surface in `MatrixPolicy.decide`'s
  `info` dict (`override_applied`, `base_action`, …). The audit trail is part of the research claim.
- Live pipeline modules use `datetime.now(timezone.utc)`, never naive datetimes.
- Keep the training env and the live pipeline on **one** policy implementation (`MatrixPolicy`). Don't fork logic into `opencanary_integration/`.
- Write docstrings that state what a mechanism **does not** claim, not just what it does. That's the house style.
- Don't commit unless asked. Don't commit `venv/`, `results/_scratch/`, or `.claude/settings.local.json`.

## Project tooling (`.claude/`)
- **Skills:** `honeyiq-invariants` (the regression gate), `run-evaluation` (protocols, scratch dirs, reading
  outputs), `eval-integrity` (audit checklist for any metric code), `experiment-protocol` (writing a new
  `thesis-01/eval_scripts/` experiment), `sedm-policy-change` (changing the table, thresholds, or overrides),
  `research-sync` (propagating numbers and claims into docs01, thesis-01 md+tex, slides-01, README).
- **Agents:** `eval-auditor` (read-only metric-integrity review), `policy-engineer` (implements code
  changes under these rules), `experiment-runner` (runs protocols, reports counts and CIs),
  `research-writer` (doc/thesis sync), `claim-verifier` (adversarially tries to refute one claim).
- **Workflows** (`.claude/workflows/`): `research-change` (implement → gate → audit → measure → sync),
  `verify-claims` (re-derive every numeric claim in a document), `eval-audit` (multi-lens audit of the
  evaluation code with adversarial verification).
