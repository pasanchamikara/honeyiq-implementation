"""
HoneyIQ invariant checker — fast (<10 s), no files written, exit code 0/1.

Encodes the properties the research claims depend on. If one of these fails,
a published number (README, docs01/, thesis-01/) may no longer be valid.

Usage (from repo root):
    python .claude/skills/honeyiq-invariants/scripts/check_invariants.py
    python .claude/skills/honeyiq-invariants/scripts/check_invariants.py --only sedm,env
    python .claude/skills/honeyiq-invariants/scripts/check_invariants.py --repo D:/honeyiq-implementation

Groups: sedm, overrides, state, markov, env, dynamic, live
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from datetime import timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo resolution — works from any cwd
# ---------------------------------------------------------------------------

def _resolve_repo(cli_repo: str | None) -> Path:
    if cli_repo:
        return Path(cli_repo).resolve()
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if (parent / "defender" / "matrix_policy.py").exists():
            return parent
    sys.exit("Cannot locate repo root (looked for defender/matrix_policy.py). Pass --repo.")


RESULTS: list[tuple[str, str, bool, str]] = []   # (group, name, ok, detail)


def check(group: str, name: str):
    def deco(fn):
        fn._group, fn._name = group, name
        CHECKS.append(fn)
        return fn
    return deco


CHECKS: list = []


# ---------------------------------------------------------------------------
# sedm — the decision matrix itself
# ---------------------------------------------------------------------------

@check("sedm", "matrix is 7 stages x 3 bands of HoneypotAction")
def _():
    from defender.matrix_policy import MatrixPolicy
    from defender.honeypot import HoneypotAction
    m = MatrixPolicy.get_matrix_actions()
    assert len(m) == 7 and all(len(r) == 3 for r in m), f"shape {len(m)}x{[len(r) for r in m]}"
    assert all(isinstance(a, HoneypotAction) for r in m for a in r)


@check("sedm", "severity is monotone non-decreasing along bands (Low->High)")
def _():
    from defender.matrix_policy import MatrixPolicy
    m = MatrixPolicy.get_matrix_actions()
    for s, row in enumerate(m):
        assert all(int(row[b]) <= int(row[b + 1]) for b in range(2)), f"stage {s}: {[a.name for a in row]}"


@check("sedm", "severity is monotone non-decreasing along kill-chain stages")
def _():
    from defender.matrix_policy import MatrixPolicy
    m = MatrixPolicy.get_matrix_actions()
    for b in range(3):
        col = [int(m[s][b]) for s in range(7)]
        assert col == sorted(col), f"band {b}: {col}"


@check("sedm", "band thresholds ordered 0 < ESC_LOW < ESC_HIGH < 1")
def _():
    import defender.matrix_policy as mp
    assert 0.0 < mp.ESC_LOW_THRESHOLD < mp.ESC_HIGH_THRESHOLD < 1.0, (
        mp.ESC_LOW_THRESHOLD, mp.ESC_HIGH_THRESHOLD)
    assert 0.0 < mp.RATE_THRESHOLD < 1.0 and 0.0 < mp.REPUTATION_THRESHOLD <= 1.0


@check("sedm", "escalation_risk and composite_risk stay in [0, 1] for every stage x intent")
def _():
    from attacker.attack_types import AttackerIntent, KillChainStage, AttackType
    from defender.matrix_policy import MatrixPolicy
    p = MatrixPolicy()
    for intent in AttackerIntent:
        for stage in KillChainStage:
            for atk in AttackType:
                for rate in (0.0, 0.5, 1.0):
                    _, info = p.decide(stage, atk, rate, intent)
                    assert 0.0 <= info["escalation_risk"] <= 1.0, info
                    assert 0.0 <= info["composite_risk"] <= 1.0, info


# ---------------------------------------------------------------------------
# overrides — R1..R4 semantics and precedence
# ---------------------------------------------------------------------------

def _grid():
    from attacker.attack_types import AttackerIntent, KillChainStage
    for intent in AttackerIntent:
        for stage in KillChainStage:
            yield intent, stage


@check("overrides", "R1: NORMAL with zero reputation -> ALLOW (any stage/intent/rate)")
def _():
    from attacker.attack_types import AttackType
    from defender.honeypot import HoneypotAction
    from defender.matrix_policy import MatrixPolicy
    p = MatrixPolicy()
    for intent, stage in _grid():
        for rate in (0.0, 0.81, 1.0):
            a, info = p.decide(stage, AttackType.NORMAL, rate, intent, reputation=0.0)
            assert a == HoneypotAction.ALLOW and info["override_applied"] == "R1_NORMAL_ALLOW", info


@check("overrides", "R4 precedes R1: high reputation on NORMAL upgrades base action, not ALLOW")
def _():
    from attacker.attack_types import AttackType
    from defender.honeypot import HoneypotAction
    import defender.matrix_policy as mp
    p = mp.MatrixPolicy()
    for intent, stage in _grid():
        a, info = p.decide(stage, AttackType.NORMAL, 0.0, intent, reputation=mp.REPUTATION_THRESHOLD)
        base = HoneypotAction[info["base_action"]]
        assert info["override_applied"] == "R4_REPEAT_OFFENDER", info
        assert int(a) == min(int(base) + 1, int(HoneypotAction.ALERT)), info


@check("overrides", "R2: DOS/WORMS upgrade base action by exactly one level (clamped at ALERT)")
def _():
    from attacker.attack_types import AttackType
    from defender.honeypot import HoneypotAction
    from defender.matrix_policy import MatrixPolicy
    p = MatrixPolicy()
    for intent, stage in _grid():
        for atk in (AttackType.DOS, AttackType.WORMS):
            a, info = p.decide(stage, atk, 0.0, intent)
            base = HoneypotAction[info["base_action"]]
            assert info["override_applied"] == "R2_HIGH_IMPACT", info
            assert int(a) == min(int(base) + 1, int(HoneypotAction.ALERT)), info


@check("overrides", "R3: strict '>' at RATE_THRESHOLD (equal does not fire, above does)")
def _():
    from attacker.attack_types import AttackType
    import defender.matrix_policy as mp
    p = mp.MatrixPolicy()
    for intent, stage in _grid():
        _, at = p.decide(stage, AttackType.EXPLOITS, mp.RATE_THRESHOLD, intent)
        _, above = p.decide(stage, AttackType.EXPLOITS, mp.RATE_THRESHOLD + 1e-6, intent)
        assert at["override_applied"] == "none", at
        assert above["override_applied"] == "R3_HIGH_RATE", above


@check("overrides", "only R1 may lower severity below the matrix base action")
def _():
    from attacker.attack_types import AttackType
    from defender.honeypot import HoneypotAction
    from defender.matrix_policy import MatrixPolicy
    p = MatrixPolicy()
    for intent, stage in _grid():
        for atk in AttackType:
            for rate in (0.0, 0.9):
                for rep in (0.0, 0.9):
                    a, info = p.decide(stage, atk, rate, intent, reputation=rep)
                    if info["override_applied"] != "R1_NORMAL_ALLOW":
                        assert int(a) >= int(HoneypotAction[info["base_action"]]), info


@check("overrides", "decisions are deterministic (same input -> same action and info)")
def _():
    from attacker.attack_types import AttackType
    from defender.matrix_policy import MatrixPolicy
    p1, p2 = MatrixPolicy(), MatrixPolicy()
    for intent, stage in _grid():
        assert p1.decide(stage, AttackType.BACKDOORS, 0.4, intent) == \
               p2.decide(stage, AttackType.BACKDOORS, 0.4, intent)


# ---------------------------------------------------------------------------
# state — the 24-dim contract shared by env, eval harnesses and live pipeline
# ---------------------------------------------------------------------------

@check("state", "encode_state layout: [0:10] atk, [10:17] stage, 17 threat, 18 count/100, 19 rate, [20:24] intent")
def _():
    import numpy as np
    from attacker.attack_types import AttackType, KillChainStage, AttackerIntent
    from environment.cyber_env import encode_state, STATE_DIM
    assert STATE_DIM == 24
    s = encode_state(AttackType.SHELLCODE, KillChainStage.INSTALLATION, 0.42, 250, 0.33,
                     AttackerIntent.TARGETED)
    assert s.shape == (24,) and s.dtype == np.float32
    assert int(np.argmax(s[0:10])) == int(AttackType.SHELLCODE) and s[0:10].sum() == 1
    assert int(np.argmax(s[10:17])) == int(KillChainStage.INSTALLATION) and s[10:17].sum() == 1
    assert abs(s[17] - 0.42) < 1e-6 and s[18] == 1.0 and abs(s[19] - 0.33) < 1e-6
    assert int(np.argmax(s[20:24])) == int(AttackerIntent.TARGETED) and s[20:24].sum() == 1


@check("state", "decide_from_state decodes exactly what encode_state encoded")
def _():
    from attacker.attack_types import AttackType, AttackerIntent
    from environment.cyber_env import encode_state
    from defender.matrix_policy import MatrixPolicy
    p = MatrixPolicy()
    for intent, stage in _grid():
        for atk in AttackType:
            s = encode_state(atk, stage, 0.5, 10, 0.2, intent)
            _, a = p.decide_from_state(s)
            _, b = p.decide(stage, atk, float(s[19]), intent)
            assert a == b, (a, b)


# ---------------------------------------------------------------------------
# markov — transition model sanity
# ---------------------------------------------------------------------------

@check("markov", "attack and stage transition matrices are row-stochastic for every intent")
def _():
    import numpy as np
    from attacker.attack_types import AttackerIntent
    from attacker.transition_model import TransitionModel
    for intent in AttackerIntent:
        tm = TransitionModel(intent=intent)
        for name, M in (("attack", tm.get_attack_matrix()), ("stage", tm.get_stage_matrix())):
            M = np.asarray(M)
            assert (M >= 0).all(), f"{intent.name} {name} has negatives"
            assert np.allclose(M.sum(axis=1), 1.0, atol=1e-6), f"{intent.name} {name} rows {M.sum(axis=1)}"


# ---------------------------------------------------------------------------
# env — reproducibility and the label-alignment contract (Bugs 8/9)
# ---------------------------------------------------------------------------

@check("env", "same seed -> identical trajectory (states, rewards, labels)")
def _():
    import numpy as np
    from attacker.attack_types import AttackerIntent
    from environment.cyber_env import CyberSecurityEnv

    def roll(seed):
        env = CyberSecurityEnv(attacker_intent=AttackerIntent.STEALTHY, max_steps=60,
                               seed=seed, benign_ratio=0.3)
        s, _ = env.reset(seed=seed)
        out = [s.copy()]
        for t in range(60):
            s, r, *_ , info = env.step(t % 5)
            out.append(np.append(s, [r, float(info["is_attack"])]))
        return out

    a, b = roll(7), roll(7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), "non-deterministic under fixed seed"


@check("env", "info returned by step() describes the RETURNED next_state (not the decision state)")
def _():
    import numpy as np
    from attacker.attack_types import AttackerIntent, AttackType
    from environment.cyber_env import CyberSecurityEnv
    env = CyberSecurityEnv(attacker_intent=AttackerIntent.OPPORTUNISTIC, max_steps=200,
                           seed=3, benign_ratio=0.3)
    env.reset(seed=3)
    for _t in range(200):
        nxt, _, _, _, info = env.step(1)
        atk = AttackType(int(np.argmax(nxt[0:10])))
        assert atk == info["attack_type"], (atk, info["attack_type"])
        assert (atk != AttackType.NORMAL) == bool(info["is_attack"]), (atk, info["is_attack"])
    # Consequence for every evaluation loop: score the action chosen from
    # `state` against labels decoded from `state` itself — never against the
    # `info` returned by the env.step() that consumed that action.


@check("env", "benign injection actually produces NORMAL steps at roughly benign_ratio")
def _():
    from attacker.attack_types import AttackerIntent
    from environment.cyber_env import CyberSecurityEnv
    env = CyberSecurityEnv(attacker_intent=AttackerIntent.AGGRESSIVE, max_steps=2000,
                           seed=11, benign_ratio=0.3)
    env.reset(seed=11)
    benign = sum(not env.step(0)[4]["is_attack"] for _ in range(2000))
    # Lower bound only is tight: the attacker's own chain can add NORMAL steps on top.
    assert 0.25 * 2000 <= benign <= 0.65 * 2000, f"benign steps {benign}/2000"


@check("env", "escalation_mode defaults to 'window' and rejects unknown modes")
def _():
    from environment.cyber_env import CyberSecurityEnv
    assert CyberSecurityEnv().escalation_mode == "window"
    try:
        CyberSecurityEnv(escalation_mode="bogus")
    except ValueError:
        return
    raise AssertionError("bogus escalation_mode accepted")


# ---------------------------------------------------------------------------
# dynamic — defaults-off guarantees and bounded adaptation
# ---------------------------------------------------------------------------

@check("dynamic", "defaults off: MatrixPolicy() has no adaptive controller; Defender.observe reputation=0")
def _():
    import inspect
    from defender.matrix_policy import MatrixPolicy
    from defender.defender import Defender
    assert MatrixPolicy()._adaptive is None
    assert inspect.signature(Defender.observe).parameters["reputation"].default == 0.0
    assert inspect.signature(MatrixPolicy.decide).parameters["reputation"].default == 0.0


@check("dynamic", "AdaptiveThresholds never leaves initial +/- bound, even under saturating input")
def _():
    from defender.adaptive_thresholds import AdaptiveThresholds
    for signal in (True, False):
        at = AdaptiveThresholds(initial_threshold=0.8, bound=0.1, observation_window=50)
        for _ in range(5000):
            at.record(signal)
        assert 0.7 - 1e-9 <= at.threshold <= 0.9 + 1e-9, at.threshold


@check("dynamic", "ReputationTracker: one half-life halves the score; score clamps at max")
def _():
    from opencanary_integration.engine.reputation import ReputationTracker
    rt = ReputationTracker(decay_half_life_seconds=100.0, offense_increment=0.5)
    s = rt.record_offense("10.0.0.1", 1.0)
    assert abs(s - 0.5) < 1e-6, s
    rt._entries["10.0.0.1"].last_update -= timedelta(seconds=100.0)
    assert abs(rt.get("10.0.0.1") - 0.25) < 1e-3, rt.get("10.0.0.1")
    for _ in range(10):
        s = rt.record_offense("10.0.0.2", 1.0)
    assert s <= 1.0 + 1e-9, s


# ---------------------------------------------------------------------------
# live — the OpenCanary pipeline must agree with the training-side policy
# ---------------------------------------------------------------------------

@check("live", "PolicyEngine.decide == MatrixPolicy.decide_from_state for identical state/reputation")
def _():
    import logging
    from attacker.attack_types import AttackType, AttackerIntent
    from environment.cyber_env import encode_state
    from defender.matrix_policy import MatrixPolicy
    from opencanary_integration.engine.policy_engine import PolicyEngine
    logging.disable(logging.WARNING)
    try:
        eng = PolicyEngine(model_dir="__no_such_dir__")
    finally:
        logging.disable(logging.NOTSET)
    ref = MatrixPolicy()
    for intent, stage in _grid():
        for atk in (AttackType.NORMAL, AttackType.EXPLOITS, AttackType.WORMS):
            for rep in (0.0, 0.7):
                s = encode_state(atk, stage, 0.5, 5, 0.85, intent)
                a_live, _ = eng.decide(s, reputation=rep)
                a_ref, _ = ref.decide_from_state(s, reputation=rep)
                assert a_live == a_ref, (stage, atk, rep, a_live, a_ref)


@check("live", "state_builder.build_state matches encode_state for a tracked session")
def _():
    import numpy as np
    from attacker.attack_types import AttackType
    from defender.honeypot import compute_threat_level
    from environment.cyber_env import encode_state
    from opencanary_integration.engine.session_tracker import SessionTracker
    from opencanary_integration.engine.state_builder import build_state
    tr = SessionTracker()
    for atk in (AttackType.RECONNAISSANCE, AttackType.EXPLOITS, AttackType.BACKDOORS):
        sess = tr.update("192.0.2.9", atk)
    for mode, rate in (("window", sess.escalation_rate), ("ema", sess.escalation_ema)):
        tl = compute_threat_level(sess.current_attack, sess.current_stage, rate, sess.attack_count)
        exp = encode_state(sess.current_attack, sess.current_stage, tl, sess.attack_count, rate,
                           sess.inferred_intent)
        assert np.allclose(build_state(sess, escalation_mode=mode), exp), mode


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--only", default="", help="comma-separated groups")
    ap.add_argument("-v", "--verbose", action="store_true", help="print tracebacks")
    args = ap.parse_args()

    repo = _resolve_repo(args.repo)
    sys.path.insert(0, str(repo))
    os.chdir(repo)   # some modules resolve models/ relative to cwd
    groups = {g.strip() for g in args.only.split(",") if g.strip()}

    failed = 0
    for fn in CHECKS:
        if groups and fn._group not in groups:
            continue
        try:
            fn()
            print(f"PASS [{fn._group}] {fn._name}")
        except Exception as exc:  # noqa: BLE001 — report every failure, keep going
            failed += 1
            print(f"FAIL [{fn._group}] {fn._name}\n      -> {type(exc).__name__}: {exc}")
            if args.verbose:
                traceback.print_exc()

    ran = sum(1 for f in CHECKS if not groups or f._group in groups)
    print(f"\n{ran - failed}/{ran} invariants hold" + ("" if not failed else f" — {failed} FAILED"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
