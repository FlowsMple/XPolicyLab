"""Unit tests for reward_spec / live reward_status exposure in XPolicyLab Maniverse_Rollout harness."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

_WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from XPolicyLab.policy.Maniverse_Rollout.harness import config
from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import (
    EnvironmentSpec,
    Feedback,
    Observation,
    StepResult,
    Tool,
)
from XPolicyLab.policy.Maniverse_Rollout.harness.policies.prompts import prepare_decision_inputs
from XPolicyLab.policy.Maniverse_Rollout.harness.postmortem import _evidence
from XPolicyLab.policy.Maniverse_Rollout.harness.runner import run_episode
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.action_receipt import compact_action_receipt


_ACTION_TOOL = Tool(
    "move",
    "Execute one test move.",
    {
        "type": "object",
        "properties": {"kind": {"enum": ["pose"]}},
        "required": ["kind"],
        "additionalProperties": False,
    },
)


class _RecordingPolicy:
    def __init__(self, calls_per_turn):
        self._turns = list(calls_per_turn)
        self.contexts = []
        self.prepared_notes = []
        self._api_calls = 0

    @property
    def usage(self):
        return {
            "api_calls": self._api_calls,
            "tokens": {
                "input_tokens": 100 * self._api_calls,
                "output_tokens": 20 * self._api_calls,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
            "reported_tokens": 120 * self._api_calls,
            "unknown_usage_calls": 0,
        }

    def decide(self, context, images, tools, *, deadline):
        del images, deadline
        self._api_calls += 1
        self.contexts.append(dict(context))
        prepared = prepare_decision_inputs(dict(context), tools)
        self.prepared_notes.append(list(prepared.context.get("operating_notes") or ()))
        if self._turns:
            return self._turns.pop(0)
        return [("end_attempt", {"outcome": "blocked", "reason": "done"})]

    def close(self):
        return None


class _RewardFakeEnv:
    def __init__(self, *, expose: bool):
        self.expose = expose
        self.ticks = 0
        self.stage = 0
        self.reward_spec = (
            {
                "evaluator_bound": True,
                "task_py_sha256": "a" * 64,
                "source": "def run_reward(self):\n    # Stage 1: lid > 0.85\n    pass\n",
                "stage_summary": {"check_stages": 2, "final_check_stages": 1},
            }
            if expose
            else None
        )

    def reset(self, seed, *, deadline, instruction=None):
        del seed, deadline, instruction
        return Feedback()

    def describe(self, requested_tools):
        del requested_tools
        return EnvironmentSpec(
            instruction="Open lid and pack item.",
            observation={"arms": ["left_arm"]},
            action=_ACTION_TOOL,
            read_tools=(),
            evaluator_bound=True,
            native_instruction="Open lid and pack item.",
            reward_spec=self.reward_spec,
        )

    def inspect_reward_status(self):
        if not self.expose:
            return None
        return {
            "evaluator_bound": True,
            "task_success": False,
            "env_failed": False,
            "active_phase": "check",
            "completed_check_stages": self.stage,
            "total_check_stages": 2,
            "completed_final_checks": 0,
            "total_final_checks": 1,
            "current_stage": {
                "phase": "check",
                "stage_index": self.stage + 1,
                "total_stages_in_phase": 2,
                "passed_count": 0,
                "total_count": 1,
                "all_passed": False,
                "conditions": [{"func": "is_joint_position_above_ratio", "passed": False}],
            },
        }

    def observe(self, *, include_images=True):
        del include_images
        state = {"native_tick": self.ticks}
        status = self.inspect_reward_status()
        if status is not None:
            state["reward_status"] = status
        return Observation(state, ())

    def step(self, action, *, max_ticks, deadline):
        del action, max_ticks, deadline
        self.ticks += 10
        self.stage = 1
        execution = {"arrived": True, "applied_ticks": 10}
        if self.expose:
            execution["reward_progress"] = {
                "active_phase": "check",
                "completed_check_stages": 1,
                "total_check_stages": 2,
                "env_failed": False,
                "task_success": False,
            }
        return StepResult(10, Feedback(), execution)

    def query(self, name, arguments):
        raise AssertionError(f"unexpected query {name}({arguments})")

    def finish(self):
        return {"complete": True, "native_ticks": self.ticks, "frames": 2, "cameras": []}

    def close(self):
        return None


def _base_job() -> dict:
    return config.validate(
        {
            "adapter": "fake:Env",
            "model": "test-model",
            "seed": 1,
            "max_ticks": 200,
            "max_api_calls": 10,
            "wall_seconds": 60,
            "request_seconds": 30,
        }
    )


class RewardExposureHarnessTest(unittest.TestCase):
    def test_exposed_reward_flows_to_interface_context_run_and_postmortem(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep"
            out.mkdir()
            env = _RewardFakeEnv(expose=True)
            policy = _RecordingPolicy(
                [
                    [("move", {"kind": "pose"})],
                    [("end_attempt", {"outcome": "blocked", "reason": "stage 2 stuck"})],
                ]
            )
            outcome = run_episode(env, policy, _base_job(), out, time.monotonic() + 30.0)
            (out / "run.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")

            iface = json.loads((out / "interface.json").read_text(encoding="utf-8"))
            self.assertIn("reward_spec", iface)
            self.assertEqual(iface["reward_spec"]["source"], env.reward_spec["source"])

            # Policy received static reward_spec + live per-turn reward_status + prompt guidance.
            self.assertEqual(len(policy.contexts), 2)
            self.assertEqual(policy.contexts[0]["reward_spec"], env.reward_spec)
            self.assertEqual(policy.contexts[0]["observation"]["reward_status"]["completed_check_stages"], 0)
            self.assertEqual(policy.contexts[1]["observation"]["reward_status"]["completed_check_stages"], 1)
            self.assertTrue(any("reward_spec" in n and "reward_status" in n for n in policy.prepared_notes[0]))

            # run.json captures final reward_status.
            self.assertEqual(outcome["reward_status"]["completed_check_stages"], 1)

            # Postmortem _evidence exposes reward_spec, final_reward_status, and action reward_progress.
            ev = _evidence(out, outcome, failures={})
            self.assertEqual(ev["reward_spec"]["source"], env.reward_spec["source"])
            self.assertEqual(ev["final_reward_status"]["completed_check_stages"], 1)
            self.assertEqual(ev["recent_actions"][0]["receipt"]["reward_progress"]["completed_check_stages"], 1)

    def test_disabled_reward_exposure_omits_all_reward_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep_hidden"
            out.mkdir()
            env = _RewardFakeEnv(expose=False)
            policy = _RecordingPolicy(
                [
                    [("move", {"kind": "pose"})],
                    [("end_attempt", {"outcome": "blocked", "reason": "done"})],
                ]
            )
            outcome = run_episode(env, policy, _base_job(), out, time.monotonic() + 30.0)
            iface = json.loads((out / "interface.json").read_text(encoding="utf-8"))
            self.assertNotIn("reward_spec", iface)
            self.assertNotIn("reward_spec", policy.contexts[0])
            self.assertNotIn("reward_status", policy.contexts[0]["observation"])
            self.assertFalse(any("reward_spec" in n for n in policy.prepared_notes[0]))
            self.assertNotIn("reward_status", outcome)
            ev = _evidence(out, outcome, failures={})
            self.assertNotIn("reward_spec", ev)
            self.assertNotIn("final_reward_status", ev)

    def test_compact_action_receipt_prioritizes_reward_progress(self):
        huge = {
            "arrived": True,
            "reward_progress": {
                "active_phase": "check",
                "completed_check_stages": 2,
                "total_check_stages": 4,
                "env_failed": False,
                "task_success": False,
            },
            "filler": ["x" * 200 for _ in range(60)],
        }
        compacted = compact_action_receipt(huge)
        self.assertIn("reward_progress", compacted)
        self.assertEqual(compacted["reward_progress"]["completed_check_stages"], 2)


if __name__ == "__main__":
    unittest.main()
