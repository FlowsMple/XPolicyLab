"""Unit tests for P0-P2 harness features: planning cache, gate image skip, Flash replay, and agy pre-warm."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from Maniverse_Rollout.harness import config
from Maniverse_Rollout.harness.contracts import EnvironmentSpec, Feedback, Image, Observation, StepResult, Tool
from Maniverse_Rollout.harness.policies import build_policy
from Maniverse_Rollout.harness.policies.antigravity import AntigravityCLIPolicy
from Maniverse_Rollout.harness.policies.flash_replay import FlashReplayPolicy
from Maniverse_Rollout.harness.runner import run_episode
from Maniverse_Rollout.harness.runtime.query_context import CurrentTickQueries, arguments_key
from Maniverse_Rollout.harness.runtime.symbolic_plan import (
    apply_relative_pose,
    extract_symbolic_plan,
    relative_pose,
    validate_symbolic_plan,
)


class _DummyEnv:
    supports_tick_scoped_query_results = True

    def __init__(self, *, fail_pick=False, object_shift=(0.0, 0.0, 0.0)):
        self.tick = 0
        self.observe_calls = []
        self.query_calls = []
        self.step_calls = []
        self.fail_pick = fail_pick
        self.object_shift = object_shift

    def reset(self, seed, **kwargs):
        del seed, kwargs
        return Feedback()

    def describe(self, requested):
        del requested
        action = Tool("move", "Move", {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]})
        reads = (
            Tool("compute_grasp", "Compute grasp", {"type": "object", "properties": {"arm": {"type": "string"}, "label": {"type": "string"}}}),
            Tool("propose_hand_grasp", "Hand grasp", {"type": "object", "properties": {"arm": {"type": "string"}, "label": {"type": "string"}}}),
            Tool("compute_hand_grasp", "Compute hand grasp", {"type": "object", "properties": {"arm": {"type": "string"}, "label": {"type": "string"}}}),
            Tool("assess_grasp", "Assess grasp", {"type": "object", "properties": {"arm": {"type": "string"}, "label": {"type": "string"}}}),
        )
        return EnvironmentSpec(
            instruction="Pick cube and place on mat.",
            action=action,
            read_tools=reads,
            observation={},
            evaluator_bound=True,
        )

    def observe(self, *, include_images=True):
        self.observe_calls.append(include_images)
        dx, dy, dz = self.object_shift
        state = {
            "native_tick": self.tick,
            "scene_summary": {
                "cube": {"kind": "rigid", "pose": [0.2 + dx, 0.1 + dy, 0.8 + dz, 1.0, 0.0, 0.0, 0.0]},
                "mat": {"kind": "rigid", "pose": [0.5 + dx, 0.2 + dy, 0.8 + dz, 1.0, 0.0, 0.0, 0.0]},
            },
        }
        imgs = (Image("cam_head", b"\xff\xd8\xff\xd9"),) if include_images else ()
        return Observation(state, imgs)

    def query(self, name, args):
        self.query_calls.append((name, args))
        if name == "compute_grasp":
            return {"native_tick": self.tick, "candidate": {"candidate_id": f"cid_{self.tick}", "grasp_key": "k1"}}
        if name == "assess_grasp":
            return {"native_tick": self.tick, "accepted": True, "width_mm": 30.0}
        return {"native_tick": self.tick, "ok": True}

    def step(self, action, **kwargs):
        del kwargs
        self.step_calls.append(action)
        if self.fail_pick and action.get("kind") == "pick":
            return StepResult(ticks=5, execution={"interrupted": True, "reason": "slip"}, feedback=Feedback())
        self.tick += 10
        done = action.get("kind") == "place"
        return StepResult(
            ticks=10,
            execution={"arrived": True, "applied_ticks": 10},
            feedback=Feedback(terminated=done, success=True if done else None, reason="solved" if done else ""),
        )

    def step_group(self, actions, **kwargs):
        return self.step(actions[0], **kwargs)

    def finish(self):
        return {"complete": True, "native_ticks": self.tick}

    def close(self):
        pass


class _ScriptedFallbackPolicy:
    def __init__(self, calls_queue):
        self._queue = list(calls_queue)
        self.calls = 0
        self.closed = False

    @property
    def usage(self):
        return {
            "api_calls": self.calls,
            "tokens": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
            "reported_tokens": 0,
            "unknown_usage_calls": 0,
        }

    def decide(self, context, images, tools, *, deadline):
        del context, images, tools, deadline
        self.calls += 1
        return self._queue.pop(0)

    def close(self):
        self.closed = True


class TestConfigPostmortemAndFlash(unittest.TestCase):
    def test_postmortem_default_tokens_and_flash_plan_validation(self):
        self.assertEqual(config.POSTMORTEM_DEFAULTS["max_reported_tokens"], 4_000_000)
        valid_plan = {"schema_version": "1.0", "steps": [{"kind": "home", "arm": "left"}]}
        job = config.validate({"flash_plan": valid_plan})
        self.assertEqual(job["flash_plan"], valid_plan)
        with self.assertRaises(ValueError):
            config.validate({"flash_plan": {"schema_version": "9.9", "steps": []}})


class TestPlanningCacheAndGateImageSkip(unittest.TestCase):
    def test_same_tick_planning_cache_and_gate_skips_images(self):
        env = _DummyEnv()
        policy = _ScriptedFallbackPolicy([
            [("assess_grasp", {"arm": "left", "label": "cube"})],
            [("assess_grasp", {"arm": "left", "label": "cube"})],
            [("submit_trajectory", {
                "groups": [
                    {
                        "actions": [{"kind": "home", "arm": "left"}],
                        "gate": {"require_arrived": True},
                    },
                    {
                        "actions": [{"kind": "place", "arm": "left", "label": "cube"}],
                    },
                ],
            })],
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            job = config.validate({
                "tools": ["assess_grasp", "compute_grasp"],
                "max_ticks": 100,
                "max_api_calls": 10,
                "wall_seconds": 60,
                "request_seconds": 30,
            })
            outcome = run_episode(env, policy, job, out, time.monotonic() + 30.0)
        self.assertTrue(outcome["task_success"])
        # Second identical assess_grasp at tick 0 must hit planning cache!
        self.assertEqual(len(env.query_calls), 1)
        self.assertEqual(outcome["interaction_metrics"]["planning_cache_hits"], 1)
        self.assertEqual(outcome["interaction_metrics"]["geometry_cache_hits"], 0)
        # Deterministic gate between group 1 and group 2 passed include_images=False!
        self.assertIn(False, env.observe_calls)


class TestSymbolicPlanAndFlashReplay(unittest.TestCase):
    def _write_fake_succeeded_episode(self, ep_dir: Path) -> None:
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "episode.json").write_text(
            json.dumps({"task_success": True, "instruction": "Pick cube and place on mat.", "acknowledged_ticks": 20}),
            encoding="utf-8",
        )
        rec = ep_dir / "recording"
        rec.mkdir(parents=True, exist_ok=True)
        (rec / "object_states.json").write_text(
            json.dumps({
                "frames": [
                    {
                        "native_tick": 0,
                        "objects": {
                            "cube_0": {"layout_label": "cube", "kind": "rigid", "pose": [0.2, 0.1, 0.8, 1, 0, 0, 0]},
                            "mat_0": {"layout_label": "mat", "kind": "rigid", "pose": [0.5, 0.2, 0.8, 1, 0, 0, 0]},
                        },
                    },
                    {
                        "native_tick": 10,
                        "objects": {
                            "cube_0": {"layout_label": "cube", "kind": "rigid", "pose": [0.2, 0.1, 0.9, 1, 0, 0, 0]},
                            "mat_0": {"layout_label": "mat", "kind": "rigid", "pose": [0.5, 0.2, 0.8, 1, 0, 0, 0]},
                        },
                    },
                ]
            }),
            encoding="utf-8",
        )
        rows = [
            {
                "event": "result",
                "tool": "compute_grasp",
                "before_tick": 0,
                "after_tick": 0,
                "input": {"arm": "left", "label": "cube"},
                "result": {
                    "candidate": {
                        "candidate_id": "orig_cid_1",
                        "label": "cube",
                        "arm": "left",
                        "grasp_key": "k1",
                        "working_point_env_m": [0.2, 0.1, 0.82],
                        "tool_axis_env": [0.0, 0.0, -1.0],
                        "jaw_axis_env": [0.0, 1.0, 0.0],
                    }
                },
            },
            {
                "event": "result",
                "tool": "move",
                "before_tick": 0,
                "after_tick": 10,
                "input": {"kind": "pick", "arm": "left", "candidate_id": "orig_cid_1"},
                "result": {"arrived": True, "applied_ticks": 10},
            },
            {
                "event": "result",
                "tool": "move",
                "before_tick": 10,
                "after_tick": 20,
                "input": {
                    "kind": "place",
                    "arm": "left",
                    "label": "cube",
                    "support_label": "mat",
                    "object_pose": [0.5, 0.2, 0.85, 1.0, 0.0, 0.0, 0.0],
                },
                "result": {"arrived": True, "applied_ticks": 10},
            },
        ]
        (ep_dir / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_extract_and_zero_llm_replay_with_object_pose_adaptation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_ep = root / "ep_src"
            self._write_fake_succeeded_episode(src_ep)
            plan = extract_symbolic_plan(src_ep)
            validate_symbolic_plan(plan)
            self.assertEqual(len(plan["steps"]), 2)
            self.assertEqual(plan["steps"][0]["kind"], "pick")
            self.assertAlmostEqual(plan["steps"][0]["local_point_m"][2], 0.02, places=5)
            self.assertEqual(plan["steps"][1]["kind"], "place")
            self.assertAlmostEqual(plan["steps"][1]["relative_object_pose"][2], 0.05, places=5)

            # Replay on shifted scene (+0.15m X, -0.05m Y) -> 0 fallback LLM calls!
            env = _DummyEnv(object_shift=(0.15, -0.05, 0.0))
            fallback = _ScriptedFallbackPolicy([])
            out = root / "ep_replay"
            out.mkdir()
            flash = FlashReplayPolicy(plan, fallback, output=out)
            job = config.validate({
                "tools": ["compute_grasp"],
                "max_ticks": 100,
                "max_api_calls": 10,
                "wall_seconds": 60,
                "request_seconds": 30,
            })
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 0)
            self.assertEqual(outcome["model_usage"]["remote_api_calls"], 0)
            self.assertEqual(outcome["model_usage"]["flash_replay_calls"], 3)
            # Verify placement pose adapted to shifted mat (+0.15, -0.05)!
            place_cmd = env.step_calls[-1]
            self.assertEqual(place_cmd["kind"], "place")
            self.assertAlmostEqual(place_cmd["object_pose"][0], 0.65, places=4)
            self.assertAlmostEqual(place_cmd["object_pose"][1], 0.15, places=4)
            self.assertAlmostEqual(place_cmd["object_pose"][2], 0.85, places=4)
            receipt = json.loads((out / "flash_replay.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["zero_llm_replay"])
            self.assertFalse(receipt["fallback_triggered"])

    def test_flash_replay_seamless_fallback_on_interruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_ep = root / "ep_src"
            self._write_fake_succeeded_episode(src_ep)
            plan = extract_symbolic_plan(src_ep)
            env = _DummyEnv(fail_pick=True)
            fallback = _ScriptedFallbackPolicy([
                [("move", {"kind": "place", "arm": "left", "label": "cube"})],
            ])
            out = root / "ep_fb"
            out.mkdir()
            flash = FlashReplayPolicy(plan, fallback, output=out)
            job = config.validate({
                "tools": ["compute_grasp"],
                "max_ticks": 100,
                "max_api_calls": 10,
                "wall_seconds": 60,
                "request_seconds": 30,
            })
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 1)
            receipt = json.loads((out / "flash_replay.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["fallback_triggered"])
            self.assertIn("interrupted", receipt["fallback_reason"])


class TestAntigravityStandbyPrewarm(unittest.TestCase):
    def test_warm_up_consumes_standby_session_with_single_spawn(self):
        from unittest.mock import patch

        spawned = []

        class _FakeSession:
            def __init__(self, *, agy_bin, model, session_dir, schema_tool_names, sandbox, effort):
                del agy_bin, model, sandbox
                self.session_dir = Path(session_dir)
                self.session_dir.mkdir(parents=True, exist_ok=True)
                self.schema_tool_names = set(schema_tool_names)
                self.effort = effort
                self.alive = True
                self.closed = False
                spawned.append(self)

            def close(self):
                self.alive = False
                self.closed = True

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with patch(
                "Maniverse_Rollout.harness.policies.antigravity._PersistentAgySession",
                _FakeSession,
            ), patch(
                "Maniverse_Rollout.harness.policies.antigravity._agy_supports_stream_json",
                return_value=True,
            ):
                policy = AntigravityCLIPolicy(model="gemini-4-neon", output=out, persistent=True, effort="high")
                tools = [Tool("move", "Move", {"type": "object", "properties": {}})]
                policy.warm_up(tools, has_skills=False)
                # Wait briefly for daemon spawn thread
                for _ in range(50):
                    if spawned:
                        break
                    time.sleep(0.01)
                self.assertEqual(len(spawned), 1)
                import hashlib
                key = hashlib.sha256(policy.system_prompt.encode("utf-8")).hexdigest()[:16]
                sess = policy._get_or_create_session(key, ["move"], include_checkpoint=True, effort="high")
                self.assertIs(sess, spawned[0])
                self.assertEqual(len(spawned), 1)
                policy.close()
                self.assertTrue(spawned[0].closed)


if __name__ == "__main__":
    unittest.main()
