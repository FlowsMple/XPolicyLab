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

from XPolicyLab.policy.Maniverse_Rollout.harness import config
from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import EnvironmentSpec, Feedback, Image, Observation, StepResult, Tool
from XPolicyLab.policy.Maniverse_Rollout.harness.policies import build_policy
from XPolicyLab.policy.Maniverse_Rollout.harness.policies.antigravity import AntigravityCLIPolicy
from XPolicyLab.policy.Maniverse_Rollout.harness.policies.flash_replay import FlashReplayPolicy
from XPolicyLab.policy.Maniverse_Rollout.harness.runner import run_episode
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.query_context import CurrentTickQueries, arguments_key
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.symbolic_plan import (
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
        self.assertEqual(config.DEFAULTS["max_reported_tokens"], 48_000_000)
        self.assertEqual(config.POSTMORTEM_DEFAULTS["max_reported_tokens"], 4_000_000)
        valid_plan = {"schema_version": "1.0", "steps": [{"kind": "home", "arm": "left"}]}
        job = config.validate({"flash_plan": valid_plan})
        self.assertEqual(job["flash_plan"], valid_plan)
        with self.assertRaises(ValueError):
            config.validate({"flash_plan": {"schema_version": "9.9", "steps": []}})


class TestStallDetectionGatesAndPlanPnpReceipts(unittest.TestCase):
    def test_physical_progress_stall_detection_and_general_operating_notes(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.policies.prompts import operating_notes, proposal_notes
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.progress import PhysicalProgress

        prog = PhysicalProgress()
        # Repeated articulate failures on the same joint with varying targets -> action_stall!
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "hinge_a", "joint_target": 1.2}],
            {"interrupted": "joint_progress_mismatch", "joint": "hinge_a", "initial": 1.59, "position": 1.597, "target": 1.2, "at_joint_limit": "upper", "joint_upper": 1.597, "opposite_direction_detected": True},
            ticks=40,
            native_tick=40,
        )
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "hinge_a", "joint_target": 0.8}],
            {"interrupted": "joint_progress_mismatch", "joint": "hinge_a", "initial": 1.597, "position": 1.597, "target": 0.8, "at_joint_limit": "upper", "joint_upper": 1.597},
            ticks=40,
            native_tick=80,
        )
        snap = prog.context()
        self.assertEqual(len(snap.get("action_stalls", [])), 1)
        stall = snap["action_stalls"][0]
        self.assertEqual((stall["kind"], stall["arm"], stall["joint"], stall["attempts"]), ("articulate", "left_arm", "hinge_a", 2))
        self.assertTrue(stall["zero_progress"])
        self.assertEqual(stall["at_joint_limit"], "upper")
        self.assertNotIn("candidate_id", json.dumps(snap))

        # Repeated disengage failures with new_robot_contact -> tracked in repeated_failures + action_stalls
        dis_cmd = [{"kind": "disengage", "arm": "left_arm", "label": "box", "joint": "hinge_a"}]
        prog.observe(dis_cmd, {"interrupted": "new_robot_contact", "failed_stage": "withdraw", "detached": False, "joint": "hinge_a"}, ticks=20, native_tick=100)
        prog.observe(dis_cmd, {"interrupted": "new_robot_contact", "failed_stage": "withdraw", "detached": False, "joint": "hinge_a"}, ticks=20, native_tick=120)
        # Repeated hand preshape collision -> tracked in repeated_failures + action_stalls
        hand_cmd = [{"kind": "hand", "arm": "left_arm", "preshape": "point"}]
        prog.observe(hand_cmd, {"rejected": "scene_path_collision", "arm": "left_arm", "link": "finger", "obstacle": "box"}, ticks=0, native_tick=120)
        prog.observe(hand_cmd, {"rejected": "scene_path_collision", "arm": "left_arm", "link": "finger", "obstacle": "box"}, ticks=0, native_tick=120)
        snap = prog.context()
        stall_kinds = {s["kind"] for s in snap["action_stalls"]}
        self.assertEqual(stall_kinds, {"articulate", "disengage", "hand"})
        self.assertGreaterEqual(len(snap["repeated_failures"]), 2)

        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["articulate", "disengage", "hand", "home"]}}})
        notes = "\n".join(operating_notes({
            "physical_progress": snap,
            "rejected_moves_at_current_tick": [
                {"rejected": "all_trajectory_candidates_rejected"},
                {"rejected": "all_trajectory_candidates_rejected"},
            ],
        }, [move_tool]))
        self.assertIn("Repeated articulate stall", notes)
        self.assertIn("Repeated disengage stall", notes)
        self.assertIn("Repeated hand preshape collision", notes)
        self.assertIn("Multiple trajectory candidate batches", notes)

        # Successful disengage clears articulate + disengage stalls; clean pose clears hand stall
        prog.observe(dis_cmd, {"detached": True, "contacts": [], "measured_opening": 1.0, "joint": "hinge_a"}, ticks=0, native_tick=120)
        prog.observe([{"kind": "pose", "arm": "left_arm", "pose": [0.1, 0.2, 0.3, 1, 0, 0, 0]}], {"arrived": True}, ticks=10, native_tick=130)
        self.assertNotIn("action_stalls", prog.context())

        # Stale stall expires after switching strategy cleanly (e.g. pick stalled -> articulate succeeds on same arm)
        pick_cmd = [{"kind": "pick", "arm": "left_arm", "candidate_id": "c_tmp"}]
        prog.observe(pick_cmd, {"interrupted": "arrival_mismatch", "label": "box", "failed_stage": "approach"}, ticks=20, native_tick=150)
        prog.observe(pick_cmd, {"interrupted": "arrival_mismatch", "label": "box", "failed_stage": "approach"}, ticks=20, native_tick=170)
        self.assertEqual(len(prog.context().get("action_stalls", [])), 1)
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "hinge_a", "joint_target": 1.5}],
            {"joint": "hinge_a", "initial": 0.0, "position": 1.48, "target": 1.5, "arrived": True},
            ticks=30,
            native_tick=200,
        )
        self.assertNotIn("action_stalls", prog.context())

        # Parallel-jaw gripper contact_label note, partial articulation IK note, and dexterous settling note
        jaw_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "gripper"]}, "contact_label": {"type": "string"}}})
        jaw_notes = "\n".join(operating_notes({}, [jaw_move]))
        self.assertIn("contact_label=<target>", jaw_notes)

        dex_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["hand", "articulate", "disengage"]}}})
        arc_notes = "\n".join(operating_notes({"physical_progress": {"last_group": {"reason": "no_ik_solution"}}}, [dex_move]))
        self.assertIn("stops mid-arc", arc_notes)
        settle_notes = "\n".join(operating_notes({"physical_progress": {"last_group": {"reason": "arrival_mismatch"}}}, [dex_move]))
        self.assertIn("compliant settling", settle_notes)

        # plan_pick_and_place proposal_notes (pregrasp IK + container support geometry unavailable)
        pnp_fail = list(proposal_notes("plan_pick_and_place", {
            "feasible": False, "time_budget_exhausted": True,
            "grasp_rejections": {"left_arm": {"pregrasp/no_ik_solution": 12}},
            "place_rejections": {"complete_support_collision_geometry_unavailable": 1},
        }, {}, set()))
        self.assertTrue(any("pregrasp IK" in n for n in pnp_fail))
        self.assertTrue(any("container/articulated support" in n for n in pnp_fail))

    def test_deterministic_gate_handles_hand_touch_and_disengage_fail_closed(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.trajectory import evaluate_deterministic_gate

        # Hand preshape group without `arrived` key passes when actions are hand-only and applied_ticks > 0
        hand_ok = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"planned_ticks": 40, "applied_ticks": 40},
            {},
            {},
            actions=[{"kind": "hand", "arm": "left_arm", "preshape": "point"}],
        )
        self.assertTrue(hand_ok["passed"])

        # Bare execution without actions still fails closed!
        bare_fail = evaluate_deterministic_gate({"require_arrived": True}, {"applied_ticks": 40}, {}, {})
        self.assertFalse(bare_fail["passed"])

        # Touch with contact_confirmed=True passes even if contact_approach stopped early (arrived=False)
        touch_ok = evaluate_deterministic_gate(
            {"require_arrived": True},
            {
                "contact_confirmed": True,
                "stages": [
                    {"stage": "standoff", "result": {"arrived": True}},
                    {"stage": "contact_approach", "result": {"arrived": False, "interrupted": "arrival_mismatch"}},
                ],
            },
            {},
            {},
            actions=[{"kind": "touch", "arm": "left_arm", "candidate_id": "c1"}],
        )
        self.assertTrue(touch_ok["passed"])

        # Touch with contact_confirmed=False FAILS CLOSED!
        touch_fail = evaluate_deterministic_gate(
            {"require_arrived": True},
            {
                "contact_confirmed": False,
                "stages": [{"stage": "contact_approach", "result": {"arrived": False}}],
            },
            {},
            {},
            actions=[{"kind": "touch", "arm": "left_arm", "candidate_id": "c1"}],
        )
        self.assertFalse(touch_fail["passed"])

        # Disengage passes on detached=True and fails closed on detached=False
        dis_ok = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"detached": True, "applied_ticks": 0},
            {},
            {},
            actions=[{"kind": "disengage", "arm": "left_arm", "label": "box"}],
        )
        self.assertTrue(dis_ok["passed"])
        dis_fail = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"detached": False, "applied_ticks": 20},
            {},
            {},
            actions=[{"kind": "disengage", "arm": "left_arm", "label": "box"}],
        )
        self.assertFalse(dis_fail["passed"])

    def test_query_context_preserves_plan_pick_and_place_receipt_and_evidence(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.query_context import planning_evidence

        cache = CurrentTickQueries()
        pnp_result = {
            "feasible": True,
            "native_tick": 0,
            "label": "cube",
            "arm": "right_arm",
            "support_label": "mat",
            "placement_id": "pl_0",
            "placement_pose": [0.5, 0.2, 0.85, 1.0, 0.0, 0.0, 0.0],
            "approach_offset_m": [0.0, 0.0, 0.06],
            "estimated_motion_ticks": 420,
            "execution_mode": "pick_place",
            "grasp_candidate": {"candidate_id": "c_pnp", "grasp_key": "k_pnp", "arm": "right_arm", "label": "cube", "width_mm": 32.0},
            "ready_submit_trajectory": {
                "groups": [
                    {"actions": [{"kind": "pick", "arm": "right_arm", "candidate_id": "c_pnp"}], "gate": {"require_arrived": True}},
                    {"actions": [{"kind": "place", "arm": "right_arm", "label": "cube", "placement_id": "pl_0"}]},
                ]
            },
            "bulky_debug": "x" * 7000,
        }
        ev = planning_evidence("plan_pick_and_place", pnp_result, query={"label": "cube"})
        self.assertEqual(ev["placement_id"], "pl_0")
        self.assertIn("ready_submit_trajectory", ev)
        receipt = cache.planning_receipt("0/1/0", pnp_result, json.dumps(pnp_result), ev, 0)
        self.assertIn("ready_submit_trajectory", receipt)
        self.assertEqual(receipt["placement_pose"], [0.5, 0.2, 0.85, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(receipt["grasp_candidate"]["candidate_id"], "c_pnp")
        self.assertNotIn("bulky_debug", receipt)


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

    def test_plan_pick_and_place_multi_group_submit_trajectory_and_dexterous_sequence_replay(self):
        # 1. Multi-group submit_trajectory from plan_pick_and_place receipt (pick -> place with placement_id)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_ep = root / "ep_pnp"
            src_ep.mkdir()
            (src_ep / "episode.json").write_text(
                json.dumps({"task_success": True, "instruction": "Pick cube to mat.", "acknowledged_ticks": 30}),
                encoding="utf-8",
            )
            rec = src_ep / "recording"
            rec.mkdir()
            (rec / "object_states.json").write_text(
                json.dumps({
                    "frames": [
                        {"native_tick": 0, "objects": {
                            "cube_0": {"layout_label": "cube", "pose": [0.2, 0.1, 0.8, 1, 0, 0, 0]},
                            "mat_0": {"layout_label": "mat", "pose": [0.5, 0.2, 0.8, 1, 0, 0, 0]},
                        }},
                        {"native_tick": 15, "objects": {
                            "cube_0": {"layout_label": "cube", "pose": [0.2, 0.1, 0.9, 1, 0, 0, 0]},
                            "mat_0": {"layout_label": "mat", "pose": [0.5, 0.2, 0.8, 1, 0, 0, 0]},
                        }},
                    ]
                }),
                encoding="utf-8",
            )
            pnp_rows = [
                {
                    "event": "result",
                    "tool": "plan_pick_and_place",
                    "before_tick": 0,
                    "after_tick": 0,
                    "input": {"label": "cube", "support_label": "mat", "arm": "auto"},
                    "result": {
                        "feasible": True,
                        "label": "cube",
                        "arm": "left",
                        "support_label": "mat",
                        "placement_id": "pl_42",
                        "placement_pose": [0.5, 0.2, 0.85, 1.0, 0.0, 0.0, 0.0],
                        "approach_offset_m": [0.0, 0.0, 0.06],
                        "grasp_candidate": {
                            "candidate_id": "pnp_cid_1",
                            "grasp_key": "k_pnp",
                            "arm": "left",
                            "label": "cube",
                            "working_point_env_m": [0.2, 0.1, 0.82],
                            "tool_axis_env": [0.0, 0.0, -1.0],
                            "jaw_axis_env": [0.0, 1.0, 0.0],
                        },
                    },
                },
                # Group 1 (pick) followed by Group 2 (place using placement_id from tick 0!)
                {
                    "event": "group_result",
                    "before_tick": 0,
                    "after_tick": 15,
                    "actions": [{"kind": "pick", "arm": "left", "candidate_id": "pnp_cid_1"}],
                    "result": {"arrived": True, "applied_ticks": 15},
                },
                {
                    "event": "group_result",
                    "before_tick": 15,
                    "after_tick": 30,
                    "actions": [{"kind": "place", "arm": "left", "label": "cube", "placement_id": "pl_42"}],
                    "result": {"arrived": True, "applied_ticks": 15},
                },
            ]
            (src_ep / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in pnp_rows) + "\n", encoding="utf-8")
            plan = extract_symbolic_plan(src_ep)
            self.assertEqual(len(plan["steps"]), 2)
            self.assertEqual(plan["steps"][1]["support_label"], "mat")
            self.assertAlmostEqual(plan["steps"][1]["relative_object_pose"][2], 0.05, places=5)
            self.assertEqual(plan["steps"][1]["approach_offset_m"], [0.0, 0.0, 0.06])

            # Replay on shifted scene -> 0 LLM calls!
            env = _DummyEnv(object_shift=(-0.1, 0.05, 0.0))
            fallback = _ScriptedFallbackPolicy([])
            out = root / "replay_pnp"
            out.mkdir()
            flash = FlashReplayPolicy(plan, fallback, output=out)
            job = config.validate({"tools": ["compute_grasp"], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 0)
            self.assertAlmostEqual(env.step_calls[-1]["object_pose"][0], 0.4, places=4)
            self.assertAlmostEqual(env.step_calls[-1]["object_pose"][1], 0.25, places=4)

        # 2. Dexterous touch -> articulate -> disengage sequence (preserving joint/joint_target & 0-tick detached disengage)
        class _DexEnv(_DummyEnv):
            def query(self, name, args):
                self.query_calls.append((name, args))
                if name == "propose_hand_grasp":
                    return {"native_tick": self.tick, "candidates": [{"candidate_id": f"hcid_{self.tick}", "grasp_key": "hg_1"}]}
                return super().query(name, args)

            def step(self, action, **kwargs):
                del kwargs
                self.step_calls.append(action)
                if action.get("kind") == "disengage":
                    return StepResult(
                        ticks=0,
                        execution={"detached": True, "applied_ticks": 0},
                        feedback=Feedback(terminated=True, success=True, reason="solved"),
                    )
                self.tick += 10
                return StepResult(ticks=10, execution={"arrived": True, "applied_ticks": 10}, feedback=Feedback())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dex = root / "ep_dex"
            src_dex.mkdir()
            (src_dex / "episode.json").write_text(
                json.dumps({"task_success": True, "instruction": "Open articulated latch.", "acknowledged_ticks": 30}),
                encoding="utf-8",
            )
            dex_rows = [
                {
                    "event": "result",
                    "tool": "propose_hand_grasp",
                    "before_tick": 0,
                    "after_tick": 0,
                    "input": {
                        "arm": "left", "label": "box", "joint": "hinge_0", "joint_target": 1.5,
                        "strategy": "push_point", "body": "link_a", "approach_m": None, "lift_m": None,
                    },
                    "result": {"candidates": [{"candidate_id": "h0", "grasp_key": "hg_1", "arm": "left", "label": "box", "strategy": "push_point", "preshape": "point"}]},
                },
                {
                    "event": "group_result",
                    "before_tick": 0,
                    "after_tick": 10,
                    "actions": [{"kind": "touch", "arm": "left", "candidate_id": "h0"}],
                    "result": {"contact_confirmed": True, "applied_ticks": 10},
                },
                {
                    "event": "group_result",
                    "before_tick": 10,
                    "after_tick": 20,
                    "actions": [{"kind": "articulate", "arm": "left", "label": "box", "joint": "hinge_0", "joint_target": 1.5}],
                    "result": {"joint": "hinge_0", "position": 1.5, "applied_ticks": 10},
                },
                {
                    "event": "result",
                    "tool": "move",
                    "before_tick": 20,
                    "after_tick": 30,
                    "input": {"kind": "disengage", "arm": "left", "label": "box", "joint": "hinge_0"},
                    "result": {"detached": True, "applied_ticks": 10},
                },
            ]
            (src_dex / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in dex_rows) + "\n", encoding="utf-8")
            dex_plan = extract_symbolic_plan(src_dex)
            self.assertEqual([s["kind"] for s in dex_plan["steps"]], ["touch", "articulate", "disengage"])
            self.assertEqual(dex_plan["steps"][0]["joint"], "hinge_0")
            self.assertEqual(dex_plan["steps"][0]["joint_target"], 1.5)
            self.assertEqual(dex_plan["steps"][0]["strategy"], "push_point")

            env = _DexEnv()
            fallback = _ScriptedFallbackPolicy([])
            out = root / "replay_dex"
            out.mkdir()
            flash = FlashReplayPolicy(dex_plan, fallback, output=out)
            job = config.validate({"tools": ["propose_hand_grasp"], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 0)
            self.assertEqual(env.query_calls[0][0], "propose_hand_grasp")
            self.assertEqual(env.query_calls[0][1]["joint"], "hinge_0")
            self.assertEqual(env.query_calls[0][1]["joint_target"], 1.5)
            # Compiled move(kind="touch") MUST strictly emit only {"arm", "kind", "candidate_id"} per robodojo schema
            self.assertEqual(set(env.step_calls[0].keys()), {"arm", "kind", "candidate_id"})
            self.assertEqual(set(env.step_calls[1].keys()), {"arm", "kind", "label", "joint", "joint_target"})
            self.assertEqual(set(env.step_calls[2].keys()), {"arm", "kind", "label", "joint"})

        # 3. Fail closed to fallback LLM when a relative_object_pose anchor is missing from live scene_summary
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            plan_missing = {
                "schema_version": "1.0",
                "steps": [{
                    "kind": "place",
                    "arm": "left",
                    "label": "cube",
                    "support_label": "missing_mat",
                    "object_pose": [0.5, 0.2, 0.85, 1, 0, 0, 0],
                    "relative_object_pose": [0.0, 0.0, 0.05, 1, 0, 0, 0],
                }],
            }
            fallback = _ScriptedFallbackPolicy([[("move", {"kind": "home", "arm": "left"})]])
            flash = FlashReplayPolicy(plan_missing, fallback, output=out)
            calls = flash.decide(
                {"native_tick": 0, "observation": {"scene_summary": {"cube": {"pose": [0, 0, 0, 1, 0, 0, 0]}}}},
                (),
                [Tool("move", "Move", {"type": "object", "properties": {}})],
                deadline=time.monotonic() + 10.0,
            )
            self.assertEqual(calls, [("move", {"kind": "home", "arm": "left"})])
            self.assertEqual(fallback.calls, 1)
            self.assertTrue(flash._handed_off)

        # 4. Multi-group raw_pose_chain from plan_pick_and_place anchors approach/grasp/lift to object and pre_place/place/retreat to support
        with tempfile.TemporaryDirectory() as td:
            src_chain = Path(td) / "ep_chain"
            src_chain.mkdir()
            (src_chain / "episode.json").write_text(
                json.dumps({"task_success": True, "instruction": "Move block to tray.", "acknowledged_ticks": 80}),
                encoding="utf-8",
            )
            rec = src_chain / "recording"
            rec.mkdir()
            (rec / "object_states.json").write_text(
                json.dumps({
                    "frames": [
                        {"native_tick": 0, "objects": {
                            "block_0": {"layout_label": "block", "pose": [0.1, 0.1, 0.8, 1, 0, 0, 0]},
                            "tray_0": {"layout_label": "tray", "pose": [0.5, 0.2, 0.8, 1, 0, 0, 0]},
                        }},
                    ]
                }),
                encoding="utf-8",
            )
            chain_rows = [
                {"event": "group_result", "before_tick": 0, "after_tick": 10, "actions": [{"kind": "pose", "arm": "left", "pose": [0.1, 0.1, 0.95, 1, 0, 0, 0]}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 10, "after_tick": 20, "actions": [{"kind": "pose", "arm": "left", "pose": [0.1, 0.1, 0.85, 1, 0, 0, 0]}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 20, "after_tick": 30, "actions": [{"kind": "gripper", "arm": "left", "opening": 0.0, "closure": None, "contact_label": "block"}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 30, "after_tick": 40, "actions": [{"kind": "pose", "arm": "left", "pose": [0.1, 0.1, 0.95, 1, 0, 0, 0], "carry_label": "block"}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 40, "after_tick": 50, "actions": [{"kind": "pose", "arm": "left", "pose": [0.5, 0.2, 0.95, 1, 0, 0, 0], "carry_label": "block"}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 50, "after_tick": 60, "actions": [{"kind": "pose", "arm": "left", "pose": [0.5, 0.2, 0.85, 1, 0, 0, 0], "carry_label": "block", "support_label": "tray"}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 60, "after_tick": 70, "actions": [{"kind": "gripper", "arm": "left", "opening": 1.0}], "result": {"arrived": True}},
                {"event": "group_result", "before_tick": 70, "after_tick": 80, "actions": [{"kind": "pose", "arm": "left", "pose": [0.5, 0.2, 0.96, 1, 0, 0, 0]}], "result": {"arrived": True}},
            ]
            (src_chain / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in chain_rows) + "\n", encoding="utf-8")
            chain_plan = extract_symbolic_plan(src_chain)
            anchors = [s.get("anchor_label") for s in chain_plan["steps"]]
            self.assertEqual(anchors, ["block", "block", None, "block", "tray", "tray", None, "tray"])
            # Also verify hand step with explicit opening=None and closure=None never raises TypeError
            hand_none_dir = Path(td) / "ep_hand_none"
            hand_none_dir.mkdir()
            (hand_none_dir / "episode.json").write_text(json.dumps({"task_success": True, "instruction": "Lift.", "acknowledged_ticks": 20}), encoding="utf-8")
            (hand_none_dir / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in [
                {"event": "group_result", "before_tick": 0, "after_tick": 10, "actions": [{"kind": "hand", "arm": "left", "preshape": "power_wrap", "opening": None, "closure": None}], "result": {"applied_ticks": 10}},
                {"event": "group_result", "before_tick": 10, "after_tick": 20, "actions": [{"kind": "pose", "arm": "left", "pose": [0.1, 0.1, 0.95, 1, 0, 0, 0], "carry_label": "block"}], "result": {"arrived": True}},
            ]) + "\n", encoding="utf-8")
            self.assertEqual(len(extract_symbolic_plan(hand_none_dir)["steps"]), 2)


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
                "XPolicyLab.policy.Maniverse_Rollout.harness.policies.antigravity._PersistentAgySession",
                _FakeSession,
            ), patch(
                "XPolicyLab.policy.Maniverse_Rollout.harness.policies.antigravity._agy_supports_stream_json",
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


class TestIter3HarnessAndFlashUpgrades(unittest.TestCase):
    def test_flash_extract_and_replay_accept_touch_contact_confirmed_with_arrived_false_and_anchor_via_poses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "ep_touch_via"
            src.mkdir()
            (src / "episode.json").write_text(
                json.dumps({"task_success": True, "instruction": "Touch and reposition.", "acknowledged_ticks": 40}),
                encoding="utf-8",
            )
            rec = src / "recording"
            rec.mkdir()
            (rec / "object_states.json").write_text(
                json.dumps({
                    "frames": [{
                        "native_tick": 0,
                        "objects": {"part_0": {"layout_label": "part", "pose": [0.1, 0.2, 0.8, 1, 0, 0, 0]}},
                    }]
                }),
                encoding="utf-8",
            )
            rows = [
                {
                    "event": "result",
                    "tool": "propose_hand_grasp",
                    "before_tick": 0,
                    "after_tick": 0,
                    "input": {"arm": "left", "label": "part", "joint": "j0", "joint_target": 1.2, "strategy": "push_point"},
                    "result": {"candidates": [{"candidate_id": "c_t0", "grasp_key": "gk0", "arm": "left", "label": "part"}]},
                },
                {
                    "event": "group_result",
                    "before_tick": 0,
                    "after_tick": 15,
                    "actions": [{"kind": "touch", "arm": "left", "candidate_id": "c_t0"}],
                    "result": {"contact_confirmed": True, "arrived": False, "applied_ticks": 15},
                },
                {
                    "event": "group_result",
                    "before_tick": 15,
                    "after_tick": 30,
                    "actions": [{
                        "kind": "pose",
                        "arm": "left",
                        "pose": [0.1, 0.2, 0.95, 1, 0, 0, 0],
                        "via_poses": [[0.1, 0.15, 1.0, 1, 0, 0, 0]],
                        "support_label": "part",
                    }],
                    "result": {"arrived": True, "applied_ticks": 15},
                },
            ]
            (src / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            plan = extract_symbolic_plan(src)
            self.assertEqual([s["kind"] for s in plan["steps"]], ["touch", "pose"])
            self.assertIn("relative_via_poses", plan["steps"][1])

            # Replay against shifted part (+0.2 in X) and touch returning arrived=False, contact_confirmed=True
            class _TouchViaEnv(_DummyEnv):
                def observe(self, *, include_images=True):
                    del include_images
                    return Observation(
                        {"native_tick": self.tick, "scene_summary": {"part": {"pose": [0.3, 0.2, 0.8, 1, 0, 0, 0]}}},
                        (),
                    )

                def query(self, name, args):
                    self.query_calls.append((name, dict(args)))
                    if name == "propose_hand_grasp":
                        return {"native_tick": self.tick, "candidates": [{"candidate_id": "live_t", "grasp_key": "gk0"}]}
                    return super().query(name, args)

                def step(self, action, *, max_ticks, deadline):
                    del max_ticks, deadline
                    self.step_calls.append(dict(action))
                    self.tick += 10
                    if action["kind"] == "touch":
                        return StepResult(ticks=10, execution={"contact_confirmed": True, "arrived": False, "applied_ticks": 10}, feedback=Feedback())
                    return StepResult(ticks=10, execution={"arrived": True, "applied_ticks": 10}, feedback=Feedback(terminated=True, success=True))

            env = _TouchViaEnv()
            fallback = _ScriptedFallbackPolicy([])
            out = root / "replay"
            out.mkdir()
            flash = FlashReplayPolicy(plan, fallback, output=out)
            job = config.validate({"tools": ["propose_hand_grasp"], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 0)
            self.assertAlmostEqual(env.step_calls[1]["pose"][0], 0.3, places=5)
            self.assertAlmostEqual(env.step_calls[1]["via_poses"][0][0], 0.3, places=5)
            self.assertAlmostEqual(env.step_calls[1]["via_poses"][0][1], 0.15, places=5)

    def test_compute_hand_grasp_planning_evidence_and_multigroup_final_expectation_and_prompt_notes(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.policies.prompts import operating_notes
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.query_context import planning_evidence
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.trajectory import validate_groups

        # 1. compute_hand_grasp & compute_grasp preserve candidate + poses in planning_evidence
        chg = {
            "feasible": True,
            "arm": "left_arm",
            "preshape": "point",
            "computed_pregrasp_pose": [0.1, 0.2, 1.1, 1, 0, 0, 0],
            "computed_grasp_pose": [0.1, 0.2, 1.0, 1, 0, 0, 0],
            "candidate": {"candidate_id": "hg_99", "grasp_key": "k99", "arm": "left_arm", "preshape": "point"},
        }
        ev = planning_evidence("compute_hand_grasp", chg)
        self.assertTrue(ev["feasible"])
        self.assertEqual(ev["candidate"]["candidate_id"], "hg_99")
        self.assertEqual(ev["computed_grasp_pose"], chg["computed_grasp_pose"])

        # 2. Gated 2-group and 3-group trajectories accept optional expectation on final group;
        # ungated 2-group trajectories still forbid expectation on the second group.
        g_gated = {"actions": [{"arm": "left", "kind": "pose"}], "gate": {"require_arrived": True}}
        g_exp = {"actions": [{"arm": "left", "kind": "pose"}], "expectation": "Arm reached standoff."}
        g_final_exp = {"actions": [{"arm": "left", "kind": "home"}], "expectation": "Arm parked cleanly."}
        validate_groups([g_gated, g_gated, g_final_exp], "arm")
        validate_groups([g_gated, g_final_exp], "arm")
        with self.assertRaises(Exception):
            validate_groups([g_exp, g_final_exp], "arm")

        # 3. operating_notes surfaces joint-limit and current-tick relative_replan_unavailable guidance only when active
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "articulate"]}}})
        notes_active = "\n".join(operating_notes({
            "native_tick": 100,
            "rejected_moves_at_current_tick": [{"rejected": "joint_target_outside_range_or_joint_unknown"}],
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 80,
                "after_tick": 100,
                "result": {"pending_preflight": {"rejection": {"rejected": "relative_replan_unavailable"}}},
            }],
        }, [move_tool]))
        self.assertIn("joint_target", notes_active)
        self.assertIn("relative_pose", notes_active)
        notes_stale = "\n".join(operating_notes({
            "native_tick": 200,
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 80,
                "after_tick": 100,
                "result": {"pending_preflight": {"rejection": {"rejected": "relative_replan_unavailable"}}},
            }],
        }, [move_tool]))
        self.assertNotIn("relative_pose", notes_stale)

    def test_symbolic_plan_and_flash_replay_anchor_navigate_steps(self):
        import math

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep_dir = root / "src_ep"
            rec_dir = ep_dir / "recording"
            rec_dir.mkdir(parents=True)
            (ep_dir / "episode.json").write_text(
                json.dumps({"task_success": True, "instruction": "Dock and pick.", "acknowledged_ticks": 40}),
                encoding="utf-8",
            )
            # Object workbench at (1.0, 2.0, 0.75) yaw=0; shelf at (3.0, 2.0, 0.80) yaw=0.
            (rec_dir / "object_states.json").write_text(
                json.dumps([
                    {
                        "native_tick": 0,
                        "objects": {
                            "workbench": {"pose": [1.0, 2.0, 0.75, 1.0, 0.0, 0.0, 0.0]},
                            "shelf": {"pose": [3.0, 2.0, 0.80, 1.0, 0.0, 0.0, 0.0]},
                        },
                    },
                    {
                        "native_tick": 20,
                        "objects": {
                            "workbench": {"pose": [1.0, 2.0, 0.75, 1.0, 0.0, 0.0, 0.0]},
                            "shelf": {"pose": [3.0, 2.0, 0.80, 1.0, 0.0, 0.0, 0.0]},
                        },
                    },
                ]),
                encoding="utf-8",
            )
            yaw_90 = math.pi / 2.0
            dock_wb = [1.0, 1.3, 0.0, round(math.cos(yaw_90 / 2), 7), 0.0, 0.0, round(math.sin(yaw_90 / 2), 7)]
            decisions = [
                {
                    "event": "result",
                    "tool": "propose_base_pose",
                    "input": {"label": "workbench"},
                    "result": {"label": "workbench", "candidates": [{"base_pose": dock_wb}]},
                },
                {
                    "event": "group_result",
                    "before_tick": 0,
                    "after_tick": 20,
                    "actions": [{"kind": "navigate", "target_pose": dock_wb}],
                    "result": {"arrived": True, "applied_ticks": 20, "measured_base_pose": dock_wb},
                },
                {
                    "event": "group_result",
                    "before_tick": 20,
                    "after_tick": 30,
                    "actions": [{"kind": "navigate", "target_xy_yaw": [3.0, 1.4, yaw_90]}],
                    "result": {"arrived": True, "applied_ticks": 10, "measured_base_pose": [3.0, 1.4, 0.0, dock_wb[3], 0.0, 0.0, dock_wb[6]]},
                },
                {
                    "event": "group_result",
                    "before_tick": 30,
                    "after_tick": 40,
                    "actions": [{"kind": "place", "arm": "left_arm", "label": "book", "support_label": "shelf", "object_pose": [3.0, 2.0, 0.85, 1.0, 0.0, 0.0, 0.0]}],
                    "result": {"arrived": True, "applied_ticks": 10},
                },
            ]
            (ep_dir / "decisions.jsonl").write_text(
                "\n".join(json.dumps(d) for d in decisions) + "\n",
                encoding="utf-8",
            )

            plan = extract_symbolic_plan(ep_dir)
            nav0, nav1 = plan["steps"][0], plan["steps"][1]
            self.assertEqual(nav0["kind"], "navigate")
            self.assertEqual(nav0["anchor_label"], "workbench")
            self.assertIn("relative_base_pose", nav0)
            self.assertEqual(nav1["kind"], "navigate")
            self.assertEqual(nav1["anchor_label"], "shelf")
            self.assertIn("relative_base_pose", nav1)
            self.assertNotIn("target_xy_yaw", nav1)

            # Replay on a perturbed episode: workbench shifted (+0.6, -0.4) and rotated +90 deg around Z!
            q90 = [round(math.cos(yaw_90 / 2), 7), 0.0, 0.0, round(math.sin(yaw_90 / 2), 7)]

            class _NavReplayEnv(_DummyEnv):
                def observe(self, *, include_images=True):
                    self.observe_calls.append(include_images)
                    state = {
                        "native_tick": self.tick,
                        "scene_summary": {
                            "workbench": {"kind": "rigid", "pose": [1.6, 1.6, 0.75, *q90]},
                            "shelf": {"kind": "rigid", "pose": [3.5, 2.2, 0.80, 1.0, 0.0, 0.0, 0.0]},
                        },
                    }
                    imgs = (Image("cam_head", b"\xff\xd8\xff\xd9"),) if include_images else ()
                    return Observation(state, imgs)

                def step(self, action, **kwargs):
                    del kwargs
                    self.step_calls.append(dict(action))
                    self.tick += 10
                    done = action.get("kind") == "place"
                    return StepResult(
                        ticks=10,
                        execution={"arrived": True, "applied_ticks": 10},
                        feedback=Feedback(terminated=done, success=True if done else None),
                    )

            env = _NavReplayEnv()
            fallback = _ScriptedFallbackPolicy([])
            out = root / "replay_nav"
            out.mkdir()
            flash = FlashReplayPolicy(plan, fallback, output=out)
            job = config.validate({"tools": [], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            outcome = run_episode(env, flash, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(fallback.calls, 0)
            # Original dock_wb was (0.0, -0.7) in workbench frame facing +Y (yaw=+90 deg).
            # Rotated +90 deg around workbench (1.6, 1.6) -> (+0.7, 0.0) offset => (2.3, 1.6), facing -X (yaw=180 deg).
            act0 = env.step_calls[0]
            self.assertEqual(act0["kind"], "navigate")
            self.assertAlmostEqual(act0["target_pose"][0], 2.3, places=4)
            self.assertAlmostEqual(act0["target_pose"][1], 1.6, places=4)
            self.assertAlmostEqual(act0["target_pose"][2], 0.0, places=5)
            # Upright quaternion: qx == qy == 0
            self.assertAlmostEqual(act0["target_pose"][4], 0.0, places=6)
            self.assertAlmostEqual(act0["target_pose"][5], 0.0, places=6)
            # Second navigate shifted by (+0.5, +0.2) with shelf -> (3.5, 1.6)
            act1 = env.step_calls[1]
            self.assertAlmostEqual(act1["target_pose"][0], 3.5, places=4)
            self.assertAlmostEqual(act1["target_pose"][1], 1.6, places=4)

    def test_deterministic_gate_blocks_bare_air_grasp_before_motion_group(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.trajectory import evaluate_deterministic_gate

        close_actions = [{"arm": "left_arm", "kind": "gripper", "opening": 0.0}]
        nav_next = [{"kind": "navigate", "relative_xy_yaw": {"dy_m": -0.3, "frame": "env"}, "direct": True}]
        home_next = [{"arm": "left_arm", "kind": "home"}]

        # 1. Bare gripper close with ZERO observed contact followed by navigate MUST fail closed.
        air_grasp = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"applied_ticks": 100, "planned_ticks": 100},
            {},
            {"native_tick": 100},
            actions=close_actions,
            next_actions=nav_next,
        )
        self.assertFalse(air_grasp["passed"])
        self.assertEqual(air_grasp["decision"], "REPLAN")
        self.assertIn("closing_gripper_contact", air_grasp["checked"])

        # 2. Bare gripper close WITH real measured object contact on that arm passes cleanly.
        real_grasp = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"applied_ticks": 100, "planned_ticks": 100},
            {},
            {"native_tick": 100, "active_contacts_summary": {"arm_contacts": {"left_arm": ["chair"]}}},
            actions=close_actions,
            next_actions=nav_next,
        )
        self.assertTrue(real_grasp["passed"])
        self.assertEqual(real_grasp["decision"], "CONTINUE")

        # 3. Closing empty gripper before homing is not blocked.
        before_home = evaluate_deterministic_gate(
            {"require_arrived": True},
            {"applied_ticks": 100, "planned_ticks": 100},
            {},
            {"native_tick": 100},
            actions=close_actions,
            next_actions=home_next,
        )
        self.assertTrue(before_home["passed"])

    def test_applicable_skills_filters_inapplicable_capabilities(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import EnvironmentSpec, Tool
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.skills import applicable_skills

        skills = {
            "dexterous-hand-manipulation": {"name": "dexterous-hand-manipulation", "description": "hand", "text": "x"},
            "navigate-and-dock": {"name": "navigate-and-dock", "description": "nav", "text": "x"},
            "use-reference-demonstration": {"name": "use-reference-demonstration", "description": "vid", "text": "x"},
            "operate-articulated-link": {"name": "operate-articulated-link", "description": "art", "text": "x"},
            "verify-grasp-and-transfer": {"name": "verify-grasp-and-transfer", "description": "grasp", "text": "x"},
        }
        jaw_mobile = EnvironmentSpec(
            "goal", {},
            Tool("move", "", {"properties": {"kind": {"enum": ["pick", "place", "pose", "gripper", "navigate", "articulate"]}}}),
            (), True, "goal", "arm",
        )
        out1 = applicable_skills(skills, jaw_mobile, {"move", "plan_navigation"})
        self.assertNotIn("dexterous-hand-manipulation", out1)
        self.assertNotIn("use-reference-demonstration", out1)
        self.assertIn("navigate-and-dock", out1)
        self.assertIn("operate-articulated-link", out1)
        self.assertIn("verify-grasp-and-transfer", out1)

        hand_fixed = EnvironmentSpec(
            "goal", {},
            Tool("move", "", {"properties": {"kind": {"enum": ["pick", "place", "pose", "hand"]}}}),
            (), True, "goal", "arm",
        )
        out2 = applicable_skills(skills, hand_fixed, {"move", "propose_hand_grasp"})
        self.assertIn("dexterous-hand-manipulation", out2)
        self.assertNotIn("navigate-and-dock", out2)
        self.assertNotIn("operate-articulated-link", out2)

        bare = EnvironmentSpec("goal", {}, Tool("advance", "", {}), (), True, "goal", None)
        self.assertEqual(set(applicable_skills(skills, bare, {"advance"})), set(skills))


if __name__ == "__main__":
    unittest.main()
