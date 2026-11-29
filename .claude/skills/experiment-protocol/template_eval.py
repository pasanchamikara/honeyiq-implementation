"""
Thesis-01 experiment: <NAME>

Pre-registration (fill in BEFORE running; do not edit after seeing results):
  Question    : <one sentence>
  Mechanism   : <which code path changes, and why it should move the metric>
  Primary     : <metric + exact definition, e.g. FPR = FP/(FP+TN), positive = action >= LOG>
  Protocol    : intents=all, episodes x steps=50x500, benign_ratio=0.3, seed=42 (+13*i), variant=classifier
  Arms        : A = <baseline, all defaults>   B = <opt-in change>   (identical seeds -> paired)
  No effect if: Wilson 95% CIs overlap, or |delta| < <tolerance>
  Cannot show : <limits, e.g. correctness of R4 without analyst labels>

Copy to thesis-01/eval_scripts/eval_<name>.py. Smoke run:
  HONEYIQ_OUT_DIR=results/_scratch/<name> python thesis-01/eval_scripts/eval_<name>.py --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import sklearn

from attacker.attack_types import AttackerIntent, AttackType
from defender.classifier import AttackClassifier
from defender.honeypot import HoneypotAction
from defender.matrix_policy import MatrixPolicy
from environment.cyber_env import CyberSecurityEnv
from eval_primary_benign import wilson_ci  # single shared implementation

NAME = "<name>"
OUT_DIR = os.environ.get("HONEYIQ_OUT_DIR", os.path.join(REPO, "results", "thesis01_eval"))
SEED = 42


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def make_arm(arm: str, intent: AttackerIntent, n_steps: int, benign_ratio: float):
    """Return (env, policy) for an arm. Opt-in features are enabled ONLY here."""
    env_kwargs = dict(attacker_intent=intent, max_steps=n_steps, seed=SEED, benign_ratio=benign_ratio)
    policy_kwargs = dict(default_intent=intent)
    if arm == "B":
        pass  # e.g. env_kwargs["escalation_mode"] = "ema"
    return CyberSecurityEnv(**env_kwargs), MatrixPolicy(**policy_kwargs)


def run_arm(arm, intent, n_episodes, n_steps, benign_ratio, clf):
    env, mp = make_arm(arm, intent, n_steps, benign_ratio)
    c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    overrides: dict[str, int] = {}

    for ep in range(n_episodes):
        state, info = env.reset(seed=SEED + 13 * ep)        # paired across arms
        for _ in range(n_steps):
            features = info.get("features", {})
            # --- labels from the observation the action is chosen from (Bug 8/9) ---
            true_atk = AttackType(int(np.argmax(state[0:10])))
            is_attack = true_atk != AttackType.NORMAL
            # --- classifier-driven decision (breaks the R1 tautology) ---
            pred = clf.predict(features) if features and clf.is_fitted else true_atk
            clf_state = state.copy()
            clf_state[0:10] = 0.0
            clf_state[int(pred)] = 1.0
            action, dinfo = mp.decide_from_state(clf_state)
            overrides[dinfo["override_applied"]] = overrides.get(dinfo["override_applied"], 0) + 1

            positive = int(action) >= int(HoneypotAction.LOG)
            key = ("tp" if positive else "fn") if is_attack else ("fp" if positive else "tn")
            c[key] += 1

            state, _r, terminated, truncated, info = env.step(int(action))  # only AFTER scoring
            if terminated or truncated:
                break

    n_att, n_ben = c["tp"] + c["fn"], c["fp"] + c["tn"]
    det = wilson_ci(c["tp"], n_att) if n_att else (float("nan"),) * 3
    fpr = wilson_ci(c["fp"], n_ben) if n_ben else (float("nan"),) * 3
    return {**c, "n_attack": n_att, "n_benign": n_ben,
            "detection_rate": det[0], "detection_rate_ci95": list(det[1:]),
            "fpr": fpr[0], "fpr_ci95": list(fpr[1:]), "override_counts": overrides}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 episodes x 50 steps")
    args = ap.parse_args()
    n_ep, n_steps, benign = (3, 50, 0.3) if args.smoke else (50, 500, 0.3)

    clf = AttackClassifier()
    clf.load(os.path.join(REPO, "models", "classifier.joblib"))    # loaded once, shared

    results = {}
    for intent in AttackerIntent:
        results[intent.name] = {arm: run_arm(arm, intent, n_ep, n_steps, benign, clf) for arm in ("A", "B")}
        a, b = results[intent.name]["A"], results[intent.name]["B"]
        print(f"{intent.name:<14} A fpr={a['fpr']:.4f} {a['fpr_ci95']} | B fpr={b['fpr']:.4f} {b['fpr_ci95']}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{NAME}{'_smoke' if args.smoke else ''}.json")
    meta = {"script": os.path.relpath(__file__, REPO), "git_sha": _git_sha(), "seed": SEED,
            "episodes": n_ep, "steps": n_steps, "benign_ratio": benign, "variant": "classifier",
            "sklearn_version": sklearn.__version__, "question": __doc__.split("Question    :")[1].split("\n")[0].strip()}
    with open(out, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
