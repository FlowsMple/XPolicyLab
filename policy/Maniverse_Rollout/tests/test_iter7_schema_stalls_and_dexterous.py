"""Unit tests for Iteration 7 harness fixes: actionable schema errors, 2-group gated expectation,
dexterous contact gates/progress, cross-retry stall tracking, and zero-tick turn escalation."""
from __future__ import annotations

import io
from pathlib import Path
import tempfile
from tempfile import TemporaryDirectory
import time
import unittest

from jsonschema import Draft202012Validator

from XPolicyLab.policy.Maniverse_Rollout.harness import config
from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import (
    EnvironmentSpec,
    Feedback,
    Observation,
    RejectedAction,
    StepResult,
    Tool,
)
from XPolicyLab.policy.Maniverse_Rollout.harness.policies.prompts import operating_notes
from XPolicyLab.policy.Maniverse_Rollout.harness.runner import Episode, run_episode
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.progress import PhysicalProgress
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.recovery import RecoveryQueue
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.skills import load_skills
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.trajectory import evaluate_deterministic_gate


_MOVE_ONEOF_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"enum": ["pose", "pick", "home"]},
        "arm": {"enum": ["left_arm", "right_arm"]},
        "pose": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
        "relative_pose": {"type": "object"},
        "candidate_id": {"type": "string"},
        "carry_label": {"type": "string"},
        "contact_label": {"type": "string"},
        "support_label": {"type": "string"},
        "via_poses": {"type": "array", "items": {"type": "array"}},
    },
    "required": ["kind"],
    "oneOf": [
        {
            "properties": {"kind": {"const": "pick"}},
            "required": ["candidate_id"],
            "propertyNames": {"enum": ["kind", "arm", "candidate_id"]},
        },
        {
            "properties": {"kind": {"const": "home"}},
            "propertyNames": {"enum": ["kind", "arm", "via_poses"]},
        },
        {
            "properties": {"kind": {"const": "pose"}},
            "propertyNames": {
                "enum": [
                    "kind", "arm", "pose", "relative_pose", "candidate_id",
                    "carry_label", "contact_label", "support_label", "via_poses",
                ]
            },
            "dependentRequired": {"support_label": ["carry_label"]},
            "oneOf": [
                {"required": ["pose"], "not": {"anyOf": [{"required": ["candidate_id"]}, {"required": ["relative_pose"]}]}},
                {"required": ["relative_pose"], "propertyNames": {"enum": ["kind", "arm", "relative_pose", "carry_label", "support_label"]}},
                {"required": ["candidate_id"], "propertyNames": {"enum": ["kind", "arm", "candidate_id"]}},
            ],
            "if": {"required": ["via_poses"]},
            "then": {
                "properties": {"arm": {"enum": ["left_arm", "right_arm"]}},
                "not": {"anyOf": [{"required": ["candidate_id"]}, {"required": ["contact_label"]}, {"required": ["support_label"]}]},
            },
        },
    ],
}


class _SchemaAndStreakEnv:
    def __init__(self, *, reject_moves: bool = False):
        self.tick = 0
        self.reject_moves = reject_moves

    def reset(self, seed, **kwargs):
        del seed, kwargs
        return Feedback()

    def describe(self, requested):
        del requested
        return EnvironmentSpec(
            instruction="Complete manipulation task.",
            observation={"arms": ["left_arm", "right_arm"]},
            action=Tool("move", "Move arm.", _MOVE_ONEOF_SCHEMA),
            read_tools=(),
            evaluator_bound=True,
            simultaneous_key="arm",
        )

    def observe(self, *, include_images=True):
        del include_images
        return Observation({"native_tick": self.tick}, ())

    def step(self, action, **kwargs):
        del kwargs
        if self.reject_moves:
            raise RejectedAction("carried_object_path_obstructed", arm=action.get("arm"))
        self.tick += 10
        return StepResult(10, Feedback(), {"arrived": True, "applied_ticks": 10})

    def step_group(self, actions, **kwargs):
        return self.step(actions[0], **kwargs)

    def finish(self):
        return {"complete": True, "native_ticks": self.tick}

    def close(self):
        pass


class _RecordingScriptPolicy:
    def __init__(self, script):
        self._script = list(script)
        self.calls = 0
        self.contexts = []

    @property
    def usage(self):
        return {
            "api_calls": self.calls,
            "tokens": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            "reported_tokens": 0,
            "unknown_usage_calls": 0,
        }

    def decide(self, context, images, tools, *, deadline):
        del images, tools, deadline
        self.calls += 1
        self.contexts.append(dict(context))
        if self._script:
            return self._script.pop(0)
        return [("end_attempt", {"outcome": "blocked", "reason": "done"})]

    def close(self):
        pass


class TestIter7SchemaStallsAndDexterous(unittest.TestCase):
    def test_unexpected_replay_error_terminates_instead_of_retrying(self):
        def replay(env, *_args):
            env.tick += 1
            raise OSError("unknown replay progress")

        env = _SchemaAndStreakEnv()
        episode = Episode(env, None, {"max_ticks": 50}, Path("."), time.monotonic() + 10)
        episode.spec = env.describe([])
        episode._prev_source_dir = Path(".")
        episode._prev_trajectory = [{"after_tick": 2}]
        episode._resume_hooks = {"replay_prefix_live": replay}
        episode.dispatch("replay_previous_steps", {"up_to_step": 1}, 1, {}, {})
        self.assertTrue(episode.feedback.terminated)
        self.assertFalse(episode.feedback.success)
        self.assertEqual(episode.feedback.reason, "prefix_verification_failed")

    def test_explicit_contact_cannot_use_another_arm_or_an_earlier_tick(self):
        for arm, tick in (("left", 10), ("right", 20), ("left", 20)):
            progress = {"objects": {"cube": {"arms": {arm: {
                "two_finger_contact": {"status": "confirmed", "native_tick": tick},
            }}}}}
            result = evaluate_deterministic_gate(
                {"require_two_jaw_contact": True}, {"arrived": True}, progress, {"native_tick": 20},
                actions=[{"kind": "gripper", "arm": "left", "opening": 0.1}],
                next_actions=[{"kind": "pose", "arm": "left"}],
            )
            with self.subTest(arm=arm, tick=tick):
                self.assertEqual(result["passed"], (arm, tick) == ("left", 20))

    def test_contact_and_lift_must_share_arm_object_and_tick(self):
        gate = {"require_two_jaw_contact": True, "require_independent_lift": True}
        for arm, target, tick in (("right", "ball", 20), ("right", "cube", 20), ("left", "ball", 20),
                                  ("left", "cube", 19), ("left", "cube", 20)):
            objects = {"cube": {"arms": {"left": {"two_finger_contact": {"status": "confirmed", "native_tick": 20}}}}}
            arms = objects.setdefault(target, {"arms": {}})["arms"]
            arms.setdefault(arm, {})["independent_lift"] = {"status": "confirmed", "native_tick": tick}
            for action in ({"kind": "hand", "closure": 0.9}, {"kind": "gripper", "opening": 0.1}):
                for following in (None, [{"kind": "pose"}], [{"kind": "articulate"}]):
                    result = evaluate_deterministic_gate(
                        gate, {"arrived": True}, {"objects": objects}, {"native_tick": 20},
                        actions=[{**action, "arm": "left"}], next_actions=following,
                    )
                    self.assertEqual(result["passed"], (arm, target, tick) == ("left", "cube", 20), result)

    def test_dual_arm_hold_and_explicit_empty_observation(self):
        result = evaluate_deterministic_gate(
            {"require_holding": "ball", "require_holding_arm": "right"}, {"arrived": True}, {},
            {"held": {"left": "cube", "right": "ball"}},
            actions=[{"arm": "left", "kind": "gripper", "opening": 0.1}], next_actions=[{"kind": "pose"}],
        )
        self.assertTrue(result["passed"], result)
        for predicate in ("require_two_jaw_contact", "require_independent_lift"):
            result = evaluate_deterministic_gate(
                {predicate: True}, {"arrived": True, "contact_fingers": ["a", "b"], "independent_lift_confirmed": True},
                {}, {"held": {}},
            )
            self.assertFalse(result["passed"])

    def test_prefix_deadline_reserves_half_without_rate_estimate(self):
        deadlines = []

        def replay(env, source, stop_tick, deadline, output):
            deadlines.append(deadline)
            raise RejectedAction("no_execution")

        env = _SchemaAndStreakEnv()
        before = time.monotonic()
        episode = Episode(env, None, {"max_ticks": 50}, Path("."), before + 10)
        episode.spec = env.describe([])
        episode._prev_source_dir = Path(".")
        episode._prev_trajectory = [{"after_tick": 2}]
        episode._resume_hooks = {"replay_prefix_live": replay}
        with self.assertRaises(RejectedAction):
            episode.dispatch("replay_previous_steps", {"up_to_step": 1}, 1, {}, {})
        self.assertGreaterEqual(deadlines[0], before + 5)
        self.assertLessEqual(deadlines[0], time.monotonic() + 5)

    def test_actionable_oneof_schema_errors_for_move_and_submit_trajectory(self):
        env = _SchemaAndStreakEnv()
        pose7 = [0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0]
        policy = _RecordingScriptPolicy([
            # 1. via_poses + support_label conflict inside submit_trajectory candidates
            [("submit_trajectory", {
                "candidates": [{
                    "id": "bad_via",
                    "groups": [{"actions": [{
                        "kind": "pose",
                        "arm": "right_arm",
                        "pose": pose7,
                        "carry_label": "item",
                        "support_label": "table",
                        "via_poses": [pose7],
                    }]}],
                }],
            })],
            # 2. Disallowed property for kind=pick
            [("move", {"kind": "pick", "arm": "left_arm", "candidate_id": "c1", "support_label": "table"})],
            # 3. Conflicting target modes pose + relative_pose
            [("move", {"kind": "pose", "arm": "left_arm", "pose": pose7, "relative_pose": {"translation_m": [0, 0, 0.05]}})],
            # 4. Valid 2-group gated trajectory with expectation on final group
            [("submit_trajectory", {
                "groups": [
                    {"actions": [{"kind": "home", "arm": "left_arm"}], "gate": {"require_arrived": True}},
                    {"actions": [{"kind": "home", "arm": "right_arm"}], "expectation": "Both arms parked cleanly."},
                ],
            })],
            [("end_attempt", {"outcome": "blocked", "reason": "finished test"})],
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            job = config.validate({"tools": [], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            run_episode(env, policy, job, out, time.monotonic() + 30.0)

        # Turn 2 sees turn 1's actionable via_poses + support_label error
        err1 = policy.contexts[1]["recent_decisions"][-1]["result"]
        self.assertIn("via_poses", err1["rejected"])
        self.assertIn("support_label", err1["rejected"])
        self.assertEqual(err1.get("conflicting_fields"), ["support_label"])
        self.assertIn("recovery", err1)

        # Turn 3 sees turn 2's disallowed field error for kind=pick
        err2 = policy.contexts[2]["recent_decisions"][-1]["result"]
        self.assertIn("support_label", err2["rejected"])
        self.assertIn("pick", err2["rejected"])
        self.assertEqual(err2.get("invalid_field"), "support_label")

        # Turn 4 sees turn 3's conflicting pose + relative_pose diagnostic
        err3 = policy.contexts[3]["recent_decisions"][-1]["result"]
        self.assertIn("pose", err3["rejected"])
        self.assertIn("relative_pose", err3["rejected"])

        # Turn 5 sees turn 4's 2-group gated trajectory succeeded and propagated final expectation
        res4 = policy.contexts[4]["recent_decisions"][-1]["result"]
        self.assertNotIn("rejected", res4)
        self.assertEqual(res4.get("expectation_for_next_observation"), "Both arms parked cleanly.")

    def test_dexterous_is_grasp_contact_honored_in_gate_and_progress(self):
        # Two same-side fingers touching WITHOUT thumb opposition (is_grasp_contact=False) must fail closed!
        same_side_report = {
            "arm": "left_arm",
            "label": "container",
            "applied_ticks": 40,
            "loaded_fingers": ["l_index_tip", "l_middle_tip"],
            "loaded_finger_groups": ["index", "middle"],
            "is_grasp_contact": False,
        }
        gate_fail = evaluate_deterministic_gate(
            {"require_arrived": True, "require_two_jaw_contact": True},
            same_side_report,
            {},
            {},
            actions=[{"kind": "hand", "arm": "left_arm", "contact_label": "container"}],
        )
        self.assertFalse(gate_fail["passed"])

        # Explicit is_grasp_contact=True (e.g. thumb + palm) must pass require_two_jaw_contact!
        opposed_report = {
            "arm": "left_arm",
            "label": "container",
            "applied_ticks": 40,
            "loaded_fingers": ["l_thumb_tip"],
            "is_grasp_contact": True,
        }
        gate_ok = evaluate_deterministic_gate(
            {"require_arrived": True, "require_two_jaw_contact": True},
            opposed_report,
            {},
            {},
            actions=[{"kind": "hand", "arm": "left_arm", "contact_label": "container"}],
        )
        self.assertTrue(gate_ok["passed"])

        # PhysicalProgress honors is_grasp_contact boolean and tracks grasp_contact_unconfirmed
        prog = PhysicalProgress()
        prog.observe([{"kind": "hand", "arm": "left_arm", "contact_label": "container"}], same_side_report, ticks=40, native_tick=40)
        grip = prog.context()["objects"]["container"]["arms"]["left_arm"]
        self.assertEqual(grip["two_finger_contact"]["status"], "absent")
        self.assertEqual(grip["independent_lift"]["status"], "absent")

        prog.observe([{"kind": "hand", "arm": "left_arm", "contact_label": "container"}], opposed_report, ticks=40, native_tick=80)
        grip2 = prog.context()["objects"]["container"]["arms"]["left_arm"]
        self.assertEqual(grip2["two_finger_contact"]["status"], "confirmed")

        # grasp_contact_unconfirmed records in recent_failures and triggers persistent pick stall across disengage
        pick_cmd = [{"kind": "pick", "arm": "left_arm", "candidate_id": "c1"}]
        prog.observe(pick_cmd, {"interrupted": "grasp_contact_unconfirmed", "label": "container", "grasp_key": "k1"}, ticks=50, native_tick=130)
        self.assertEqual(prog.context()["recent_failures"][0]["reason"], "grasp_contact_unconfirmed")
        # Intervening disengage hides immediate stall but preserves persistent streak
        prog.observe([{"kind": "disengage", "arm": "left_arm", "label": "container"}], {"detached": True, "contacts": [], "measured_opening": 1.0}, ticks=10, native_tick=140)
        self.assertNotIn("action_stalls", prog.context())
        # Second pick failure on same (arm, label) immediately surfaces action_stalls with attempts=2!
        prog.observe(pick_cmd, {"interrupted": "grasp_contact_unconfirmed", "label": "container", "grasp_key": "k2"}, ticks=50, native_tick=190)
        stalls = prog.context().get("action_stalls", [])
        self.assertEqual(len(stalls), 1)
        self.assertEqual((stalls[0]["kind"], stalls[0]["attempts"]), ("pick", 2))

    def test_cross_retry_articulate_stall_survives_touch_and_disengage_and_resets_on_success(self):
        prog = PhysicalProgress()
        # 1. touch -> articulate fails on joint_a
        prog.observe([{"kind": "touch", "arm": "left_arm", "candidate_id": "t1"}], {"contact_confirmed": True}, ticks=30, native_tick=30)
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "joint_a", "joint_target": 1.4}],
            {"interrupted": "joint_progress_mismatch", "label": "box", "joint": "joint_a", "initial": 0.0, "position": 0.005, "target": 1.4},
            ticks=40, native_tick=70,
        )
        # 2. disengage -> touch -> articulate fails on sibling joint_b
        prog.observe([{"kind": "disengage", "arm": "left_arm", "label": "box"}], {"detached": True, "contacts": [], "measured_opening": 1.0}, ticks=15, native_tick=85)
        prog.observe([{"kind": "touch", "arm": "left_arm", "candidate_id": "t2"}], {"contact_confirmed": True}, ticks=30, native_tick=115)
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "joint_b", "joint_target": 1.4}],
            {"interrupted": "joint_progress_mismatch", "label": "box", "joint": "joint_b", "initial": 0.0, "position": 0.004, "target": 1.4},
            ticks=40, native_tick=155,
        )
        stalls = prog.context().get("action_stalls", [])
        self.assertEqual(len(stalls), 1)
        self.assertEqual((stalls[0]["kind"], stalls[0]["attempts"]), ("articulate", 2))
        self.assertTrue(stalls[0]["zero_progress"])

        # 3. Another touch does NOT wipe the active articulate stall!
        prog.observe([{"kind": "touch", "arm": "left_arm", "candidate_id": "t3"}], {"contact_confirmed": True}, ticks=30, native_tick=185)
        self.assertEqual(len(prog.context().get("action_stalls", [])), 1)

        # 4. Successful articulate clears both active stall and persistent streak!
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "joint_b", "joint_target": 1.4}],
            {"arrived": True, "label": "box", "joint": "joint_b", "initial": 0.0, "position": 1.38, "target": 1.4},
            ticks=60, native_tick=245,
        )
        self.assertNotIn("action_stalls", prog.context())
        # Next isolated failure starts fresh at attempts=1
        prog.observe(
            [{"kind": "articulate", "arm": "left_arm", "label": "box", "joint": "joint_a", "joint_target": 1.4}],
            {"interrupted": "joint_progress_mismatch", "label": "box", "joint": "joint_a", "initial": 0.0, "position": 0.005, "target": 1.4},
            ticks=40, native_tick=285,
        )
        self.assertNotIn("action_stalls", prog.context())

    def test_same_tick_planning_turns_and_prompt_notes_escalation(self):
        env = _SchemaAndStreakEnv(reject_moves=True)
        pose7 = [0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0]
        policy = _RecordingScriptPolicy([
            [("move", {"kind": "pose", "arm": "right_arm", "pose": pose7})],
            [("move", {"kind": "pose", "arm": "right_arm", "pose": pose7})],
            [("move", {"kind": "pose", "arm": "right_arm", "pose": pose7})],
            [("end_attempt", {"outcome": "blocked", "reason": "done"})],
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            job = config.validate({"tools": [], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            run_episode(env, policy, job, out, time.monotonic() + 30.0)

        # Turns 1 and 2 omit same_tick_planning_turns; turns 3 and 4 include it
        self.assertNotIn("same_tick_planning_turns", policy.contexts[0])
        self.assertNotIn("same_tick_planning_turns", policy.contexts[1])
        self.assertEqual(policy.contexts[2].get("same_tick_planning_turns"), 3)
        self.assertEqual(policy.contexts[3].get("same_tick_planning_turns"), 4)

        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "articulate"]}}})
        notes = "\n".join(operating_notes(policy.contexts[2], [move_tool]))
        self.assertIn("advanced zero ticks amid rejections", notes)
        self.assertIn("lay-on-side + regrasp", notes)

        # overlapping_joint_commands + shared_lift + pick stall notes
        notes2 = "\n".join(operating_notes({
            "observation_spec": {"shared_motion_joints": {"lift": "left_joint"}},
            "rejected_moves_at_current_tick": [{"rejected": "overlapping_joint_commands"}],
            "physical_progress": {"action_stalls": [{"kind": "pick", "arm": "left_arm", "attempts": 2}]},
        }, [move_tool]))
        self.assertIn("overlapping_joint_commands", notes2)
        self.assertIn("Sequence single-arm groups", notes2)
        self.assertIn("Repeated pick stall", notes2)

    def test_all_skills_parse_cleanly_in_both_directories(self):
        xpl_skills_dir = Path(__file__).resolve().parents[1] / "skills"
        wedojo_skills_dir = Path(__file__).resolve().parents[4] / "src" / "Maniverse_Rollout" / "skills"
        xpl_skills = load_skills(xpl_skills_dir)
        self.assertGreaterEqual(len(xpl_skills), 10)
        if wedojo_skills_dir.is_dir():
            wedojo_skills = load_skills(wedojo_skills_dir)
            self.assertEqual(set(xpl_skills), set(wedojo_skills))
            for name in xpl_skills:
                self.assertEqual(xpl_skills[name]["sha256"], wedojo_skills[name]["sha256"], f"skill mismatch: {name}")

    def test_direct_batch_and_per_tick_heavy_planning_budget_guards(self):
        class _SlowGraspEnv(_SchemaAndStreakEnv):
            supports_tick_scoped_query_results = True

            def __init__(self):
                super().__init__(reject_moves=False)
                self.query_calls = []

            def describe(self, requested):
                spec = super().describe(requested)
                reads = (
                    Tool("compute_hand_grasp", "Compute hand grasp.", {
                        "type": "object",
                        "properties": {"idx": {"type": "integer"}},
                    }),
                )
                return EnvironmentSpec(
                    instruction=spec.instruction,
                    observation=spec.observation,
                    action=spec.action,
                    read_tools=reads,
                    evaluator_bound=True,
                    simultaneous_key="arm",
                )

            def query(self, name, args):
                self.query_calls.append((name, dict(args)))
                time.sleep(0.05)
                return {"native_tick": self.tick, "feasible": True, "candidate_id": f"cid_{args.get('idx')}"}

        env = _SlowGraspEnv()
        # Turn 1: direct batch of 4 slow compute_hand_grasp calls with 0.08s batch cap ->
        # call 0 (0.05s) + call 1 (0.05s, total 0.10s >= 0.08s) run; calls 2 & 3 short-circuit!
        # Turn 2: advance tick via home -> resets per-tick spend.
        policy = _RecordingScriptPolicy([
            [
                ("compute_hand_grasp", {"idx": 0}),
                ("compute_hand_grasp", {"idx": 1}),
                ("compute_hand_grasp", {"idx": 2}),
                ("compute_hand_grasp", {"idx": 3}),
            ],
            [("move", {"kind": "home", "arm": "left_arm"})],
            [("end_attempt", {"outcome": "blocked", "reason": "done"})],
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            job = config.validate({
                "tools": ["compute_hand_grasp"],
                "max_ticks": 100,
                "max_api_calls": 10,
                "wall_seconds": 60,
                "request_seconds": 30,
                "program_tool": {
                    "enabled": True,
                    "max_heavy_tool_calls": 12,
                    "max_heavy_tool_seconds": 0.08,
                },
            })
            run_episode(env, policy, job, out, time.monotonic() + 30.0)

        self.assertEqual(len(env.query_calls), 2)
        batch_results = policy.contexts[1]["query_results"]
        self.assertEqual(len(batch_results), 4)
        self.assertTrue(batch_results[0]["result"].get("feasible"))
        self.assertTrue(batch_results[1]["result"].get("feasible"))
        self.assertTrue(batch_results[2]["result"].get("budget_exceeded"))
        self.assertEqual(batch_results[2]["result"].get("reason"), "turn_planning_budget_exceeded")
        self.assertTrue(batch_results[3]["result"].get("budget_exceeded"))

        # Verify planning_budget_at_current_tick note and submit_trajectory(candidates) collision note
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose"]}}})
        preview_tool = Tool("preview_motion", "Preview", {"type": "object", "properties": {}})
        traj_tool = Tool("submit_trajectory", "Submit", {"type": "object", "properties": {"candidates": {"type": "array"}}})
        notes = "\n".join(operating_notes({
            "native_tick": 709,
            "planning_budget_at_current_tick": {"native_tick": 709, "heavy_calls": 12, "heavy_seconds": 85.4, "by_tool": {"object_move_target": 12}},
            "rejected_moves_at_current_tick": [{"rejected": "carried_object_path_obstructed"}],
        }, [move_tool, preview_tool, traj_tool]))
        self.assertIn("Already spent 85s (12 heavy planning calls) at tick 709", notes)
        self.assertIn("submit_trajectory(candidates=[...])", notes)

    def test_recovery_queue_skips_redundant_exhausted_same_tick_route_comparisons(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.recovery import RecoveryQueue

        q = RecoveryQueue()
        calls = []

        def compare(kind, pending, *, remaining_ticks):
            del pending, remaining_ticks
            calls.append((kind, q.tick))
            return {"status": "no_feasible_route"}

        act1 = [{"kind": "pose", "arm": "right_arm", "carry_label": "item", "pose": [0.1, 0.3, 0.96, 1, 0, 0, 0]}]
        act2 = [{"kind": "pose", "arm": "right_arm", "carry_label": "item", "pose": [0.1, 0.3, 0.97, 1, 0, 0, 0]}]
        act_other_arm = [{"kind": "pose", "arm": "left_arm", "carry_label": "item", "pose": [0.1, 0.3, 0.97, 1, 0, 0, 0]}]
        rep_right = {"rejected": "carried_object_path_obstructed", "arm": "right_arm", "label": "item"}
        rep_left = {"rejected": "carried_object_path_obstructed", "arm": "left_arm", "label": "item"}

        # First zero-tick rejection at tick 709 runs compare_recovery once -> marks (right_arm, item, reason) exhausted.
        q.observe(act1, rep_right, 709, 709, {})
        list(q.comparisons(compare, remaining_ticks=1000))
        self.assertEqual(calls, [("route", 709)])

        # Tweaked pose hitting the same (right_arm, item, reason) at tick 709 MUST NOT re-run compare_recovery!
        q.observe(act2, rep_right, 709, 709, {})
        list(q.comparisons(compare, remaining_ticks=1000))
        self.assertEqual(calls, [("route", 709)])

        # Different arm at tick 709 still runs compare_recovery.
        q.observe(act_other_arm, rep_left, 709, 709, {})
        list(q.comparisons(compare, remaining_ticks=1000))
        self.assertEqual(calls, [("route", 709), ("route", 709)])

        # After any physics tick advance (709 -> 720), right_arm route comparison is fresh again.
        q.observe([{"kind": "home", "arm": "left_arm"}], {"arrived": True}, 709, 720, {})
        q.observe(act2, rep_right, 720, 720, {})
        list(q.comparisons(compare, remaining_ticks=980))
        self.assertEqual(calls, [("route", 709), ("route", 709), ("route", 720)])

    def test_recovery_queue_retires_non_actionable_insufficient_and_unavailable_entries(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.recovery import RecoveryQueue

        q = RecoveryQueue()
        grasp_calls = []

        def compare_grasp(kind, pending, *, remaining_ticks):
            del pending, remaining_ticks
            grasp_calls.append((kind, q.tick))
            return {"status": "insufficient_alternatives", "options": []}

        # Slip registers grasp recovery; insufficient_alternatives with no blocked arms retires cleanly
        # without polluting q.current or re-probing on subsequent actions!
        q.observe(
            [{"kind": "pose", "arm": "right_arm", "carry_label": "item", "pose": [0.1, 0.2, 1.0, 1, 0, 0, 0]}],
            {"interrupted": "object_slip", "arm": "right_arm", "label": "item"},
            100, 200, {},
        )
        entries = list(q.comparisons(compare_grasp, remaining_ticks=500))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["comparison"]["status"], "insufficient_alternatives")
        self.assertNotIn("item", q.grasps)
        self.assertFalse(q.current)
        # Subsequent action on the same object must NOT re-probe stale retired grasp recovery
        q.observe([{"kind": "gripper", "arm": "right_arm", "opening": 1.0}], {"arrived": True}, 200, 220, {})
        q.observe([{"kind": "pick", "arm": "right_arm", "label": "item", "candidate_id": "c2"}], {"arrived": True}, 220, 260, {})
        self.assertEqual(list(q.comparisons(compare_grasp, remaining_ticks=400)), [])
        self.assertEqual(len(grasp_calls), 1)

        # Route comparison_unavailable retires without polluting q.current (no false effort escalation)
        q2 = RecoveryQueue()
        q2.observe(
            [{"kind": "pose", "arm": "left_arm", "pose": [0, 0, 1, 1, 0, 0, 0]}],
            {"rejected": "robot_scene_sweep_collision", "arm": "left_arm", "obstacle": "wall"},
            500, 500, {},
        )
        r_entries = list(q2.comparisons(lambda *a, **k: {"status": "comparison_unavailable"}, remaining_ticks=500))
        self.assertEqual(len(r_entries), 1)
        self.assertIsNone(q2.route)
        self.assertFalse(q2.current)

    def test_repeated_pose_slip_and_pregrasp_and_terminal_hand_collision_guidance(self):
        prog = PhysicalProgress()
        carry = [{"kind": "pose", "arm": "right_arm", "carry_label": "item", "pose": [0.1, 0.2, 1.0, 1, 0, 0, 0]}]
        prog.observe(carry, {"interrupted": "object_slip", "arm": "right_arm", "label": "item"}, ticks=80, native_tick=80)
        self.assertNotIn("action_stalls", prog.context())
        prog.observe(carry, {"interrupted": "object_slip", "arm": "right_arm", "label": "item"}, ticks=80, native_tick=160)
        stalls = prog.context().get("action_stalls", [])
        self.assertEqual(len(stalls), 1)
        self.assertEqual((stalls[0]["kind"], stalls[0]["last_reason"], stalls[0]["attempts"]), ("pose", "object_slip", 2))
        self.assertIn("set the object down", stalls[0]["recovery"])

        # Opening gripper clears the pose slip streak cleanly
        prog.observe([{"kind": "gripper", "arm": "right_arm", "opening": 1.0}], {"arrived": True}, ticks=20, native_tick=180)
        prog.observe(carry, {"interrupted": "object_slip", "arm": "right_arm", "label": "item"}, ticks=80, native_tick=260)
        self.assertNotIn("action_stalls", prog.context())

        # object_moved_during_pregrasp is recorded in recent_failures
        pick_cmd = [{"kind": "pick", "arm": "right_arm", "candidate_id": "c1"}]
        prog.observe(pick_cmd, {"interrupted": "object_moved_during_pregrasp", "label": "item", "grasp_key": "k1"}, ticks=50, native_tick=310)
        self.assertEqual(prog.context()["recent_failures"][0]["reason"], "object_moved_during_pregrasp")

        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "place"]}}})
        notes = "\n".join(operating_notes({
            "physical_progress": {"action_stalls": [{"kind": "pose", "arm": "right_arm", "last_reason": "object_slip", "attempts": 2}]},
            "rejected_moves_at_current_tick": [
                {"rejected": "placement_terminal_hand_collision"},
                {"rejected": "object_moved_during_pregrasp"},
            ],
        }, [move_tool]))
        self.assertIn("placement_terminal_hand_collision", notes)
        self.assertIn("object_moved_during_pregrasp", notes)
        self.assertIn("Repeated object_slip on this held grip", notes)

    def test_recovery_skips_articulated_pick_grasp_and_non_route_kinds(self):
        q = RecoveryQueue()
        # Articulated pick (test_lift=False) with grasp_contact_unconfirmed must NOT trigger rigid grasp recovery
        q.observe(
            [{"kind": "pick", "arm": "left_arm", "candidate_id": "c_art", "test_lift": False}],
            {"interrupted": "grasp_contact_unconfirmed", "failed_stage": "compliant_close", "label": "box_unit"},
            100, 300, {"c_art": {"label": "box_unit", "joint": "latch_a"}},
        )
        self.assertFalse(q.grasps)

        # Articulated pick inferred from candidate["joint"] even without explicit test_lift=False
        q.observe(
            [{"kind": "pick", "arm": "left_arm", "candidate_id": "c_joint"}],
            {"interrupted": "grasp_contact_unconfirmed", "failed_stage": "compliant_close", "label": "box_unit"},
            300, 500, {"c_joint": {"label": "box_unit", "joint": "latch_b"}},
        )
        self.assertFalse(q.grasps)

        # Rigid pick (no joint, test_lift not False) STILL registers grasp recovery
        q.observe(
            [{"kind": "pick", "arm": "left_arm", "candidate_id": "c_rigid"}],
            {"interrupted": "grasp_contact_unconfirmed", "failed_stage": "compliant_close", "label": "bottle"},
            500, 650, {"c_rigid": {"label": "bottle", "grasp_key": "left_arm/bottle/0"}},
        )
        self.assertIn("bottle", q.grasps)

        # Non-route action kinds (hand, gripper, disengage, navigate) must NOT register route recovery
        for non_route in (
            {"kind": "hand", "arm": "left_arm", "preshape": "open"},
            {"kind": "gripper", "arm": "left_arm", "opening": 0.85},
            {"kind": "disengage", "arm": "left_arm", "label": "box_unit"},
        ):
            q2 = RecoveryQueue()
            q2.observe([non_route], {"rejected": "scene_path_collision", "arm": "left_arm", "obstacle": "wall"}, 10, 10, {})
            self.assertIsNone(q2.route, f"{non_route['kind']} should not register route recovery")

        # Pose collision still registers route recovery normally
        q3 = RecoveryQueue()
        q3.observe(
            [{"kind": "pose", "arm": "left_arm", "pose": [0.1, 0.2, 0.9, 1, 0, 0, 0]}],
            {"rejected": "robot_scene_sweep_collision", "arm": "left_arm", "obstacle": "wall"},
            10, 10, {},
        )
        self.assertIsNotNone(q3.route)

    def test_candidate_screening_cache_and_wall_time_budget(self):
        screen_calls = []

        class SlowPreviewEnv:
            def preview_trajectory_candidate(self, groups, *, max_ticks=None, pending=None):
                act = groups[0]["actions"][0]
                screen_calls.append(act.get("pose"))
                if act.get("confirm_collision"):
                    return {"native_tick": 0, "feasible": True, "screened": True, "motion_ticks": 10}
                if act.get("pose") == [9, 9, 9, 1, 0, 0, 0]:
                    if isinstance(pending, dict):
                        pending["k1"] = True
                    return {"native_tick": 0, "feasible": False, "screened": True,
                            "rejection": {"rejected": "robot_scene_sweep_collision"}}
                time.sleep(0.03)
                return {"native_tick": 0, "feasible": False, "screened": True,
                        "rejection": {"rejected": "no_ik_solution", "stage": "move"}}

        with TemporaryDirectory() as tmp:
            ep = Episode(SlowPreviewEnv(), None, {"max_ticks": 1000, "candidate_screening_max_seconds": 0.05},
                         Path(tmp), time.monotonic() + 30)
            ep.trace = io.StringIO()
            bad_a = {"kind": "pose", "arm": "left_arm", "pose": [0.1, 0.0, 0.8, 1, 0, 0, 0]}
            bad_b = {"kind": "pose", "arm": "left_arm", "pose": [0.2, 0.0, 0.8, 1, 0, 0, 0]}
            bad_c = {"kind": "pose", "arm": "left_arm", "pose": [0.3, 0.0, 0.8, 1, 0, 0, 0]}
            plan = {
                "candidates": [
                    {"id": "c1", "groups": [{"actions": [bad_a]}]},
                    {"id": "c1_dup", "groups": [{"actions": [bad_a]}]},
                    {"id": "c2", "groups": [{"actions": [bad_b]}]},
                    {"id": "c3_skipped", "groups": [{"actions": [bad_c]}]},
                ]
            }
            selected, rejected, _ = ep._select_trajectory_candidate(plan, submission=1)
            self.assertIsNone(selected)
            # c1 screened once, c1_dup served from cache (not re-screened!), c2 screened (2nd uncached -> >=0.06s >= 0.05s), c3 skipped by budget!
            self.assertEqual(len(screen_calls), 2)
            self.assertEqual([r["id"] for r in rejected], ["c1", "c1_dup", "c2", "c3_skipped"])
            self.assertEqual(rejected[1]["rejected"], "no_ik_solution")
            self.assertEqual(rejected[3]["rejected"], "candidate_screening_budget_exceeded")

            # Same-tick confirm_collision=True bypasses rejected cache
            confirm_plan = {"candidates": [{"id": "c_confirm", "groups": [{"actions": [{**bad_a, "confirm_collision": True}]}]}]}
            selected2, _, _ = ep._select_trajectory_candidate(confirm_plan, submission=2)
            self.assertIsNotNone(selected2)
            self.assertEqual(selected2["id"], "c_confirm")

            # Pending confirmation rejections are NOT cached
            pend_act = {"kind": "pose", "arm": "left_arm", "pose": [9, 9, 9, 1, 0, 0, 0]}
            before_n = len(screen_calls)
            ep._select_trajectory_candidate({"candidates": [{"id": "p1", "groups": [{"actions": [pend_act]}]}]}, submission=3)
            ep._select_trajectory_candidate({"candidates": [{"id": "p2", "groups": [{"actions": [pend_act]}]}]}, submission=4)
            self.assertEqual(len(screen_calls) - before_n, 2)

            # Tick reset clears rejected candidate cache
            ep._reset_tick_planning_spend()
            self.assertFalse(ep._rejected_candidate_preflights)

    def test_schema_error_enum_and_conditional_required_diagnostics(self):
        schema = {
            "type": "object",
            "oneOf": [
                {
                    "properties": {
                        "kind": {"const": "gripper"},
                        "arm": {"type": "string"},
                        "opening": {"type": "number"},
                        "contact_label": {"enum": ["item_a", "item_b"]},
                    },
                    "required": ["kind", "arm", "opening"],
                },
                {
                    "properties": {
                        "kind": {"const": "pose"},
                        "arm": {"type": "string"},
                        "pose": {"type": "array"},
                        "grasp_center_pose": {"type": "array"},
                        "expected_effect": {"type": "object"},
                    },
                    "required": ["kind", "arm"],
                    "allOf": [
                        {
                            "if": {"required": ["expected_effect"]},
                            "then": {"required": ["pose"]},
                        }
                    ],
                },
            ],
        }
        validator = Draft202012Validator(schema)

        # Case 1: articulated label passed to gripper.contact_label (enum violation)
        bad_gripper = {"kind": "gripper", "arm": "right_arm", "opening": 0.0, "contact_label": "cabinet_door"}
        err1 = next(validator.iter_errors(bad_gripper))
        msg1, det1 = Episode._explain_schema_error(err1, schema)
        self.assertEqual(det1.get("invalid_field"), "contact_label")
        self.assertIn("item_a", msg1)
        self.assertIn("omit optional 'contact_label'", det1.get("recovery", ""))

        # Case 2: expected_effect combined with grasp_center_pose (conditional if/then required 'pose')
        bad_pose = {
            "kind": "pose", "arm": "right_arm",
            "grasp_center_pose": [0, 0, 1, 1, 0, 0, 0],
            "expected_effect": {"target": "item_a"},
        }
        err2 = next(validator.iter_errors(bad_pose))
        msg2, det2 = Episode._explain_schema_error(err2, schema)
        self.assertEqual(det2.get("trigger_fields"), ["expected_effect"])
        self.assertIn("required when expected_effect is set", msg2)
        self.assertIn("explicit pose", det2.get("recovery", ""))

    def test_unfixed_articulated_base_drift_detection_and_operating_notes(self):
        with TemporaryDirectory() as tmp:
            ep = Episode(object(), None, {"max_ticks": 1000}, Path(tmp), time.monotonic() + 30)
            init_state = {
                "scene_summary": {"portable_case": {"kind": "articulated", "pose": [0.0, -0.30, 0.90, 1, 0, 0, 0]}},
                "tool_pose": {"left_arm": [0, 0, 1, 1, 0, 0, 0], "right_arm": [0, 0, 1, 1, 0, 0, 0]},
            }
            # Initial observation records baseline; no link op yet -> no drift alert
            self.assertEqual(ep._articulated_base_drift(init_state), [])
            # Record articulated pick (test_lift=False) by left_arm
            ep.observe_execution(
                [{"kind": "pick", "arm": "left_arm", "candidate_id": "c1", "test_lift": False}],
                {"interrupted": "grasp_contact_unconfirmed", "label": "portable_case"},
                0, 200,
            )
            # Object shifted +4.5 cm in +Y while right_arm is idle -> drift detected!
            drifted_state = {
                "scene_summary": {"portable_case": {"kind": "articulated", "pose": [0.0, -0.255, 0.90, 1, 0, 0, 0]}},
                "tool_pose": {"left_arm": [0, 0, 1, 1, 0, 0, 0], "right_arm": [0, 0, 1, 1, 0, 0, 0]},
                "active_contacts_summary": {"arm_contacts": {"left_arm": ["portable_case"]}, "held": {}},
            }
            drifts = ep._articulated_base_drift(drifted_state)
            self.assertEqual(len(drifts), 1)
            self.assertEqual(drifts[0]["label"], "portable_case")
            self.assertAlmostEqual(drifts[0]["drift_m"], 0.045, places=3)
            self.assertEqual(drifts[0]["idle_arms"], ["right_arm"])

            # Once right_arm actively braces portable_case, alert suppresses
            braced_state = {
                **drifted_state,
                "active_contacts_summary": {
                    "arm_contacts": {"left_arm": ["portable_case"], "right_arm": ["portable_case"]},
                    "held": {},
                },
            }
            self.assertEqual(ep._articulated_base_drift(braced_state), [])

            # Prompts emit bracing guidance, disengage/carry_label guidance, and propose_hand_grasp timeout guidance
            move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "gripper", "disengage"]}, "contact_label": {"type": "string"}}})
            phg_tool = Tool("propose_hand_grasp", "PHG", {"type": "object"})
            notes = "\n".join(operating_notes({
                "native_tick": 200,
                "articulated_base_drift": drifts,
                "rejected_moves_at_current_tick": [
                    {"rejected": "disengage_requires_supported_object"},
                    {"rejected": "measured_payload_requires_carry_label"},
                ],
                "planning_queries_at_current_tick": [
                    {"tool": "propose_hand_grasp", "time_budget_exhausted": True},
                ],
            }, [move_tool, phg_tool]))
            self.assertIn("Unfixed articulated object 'portable_case'", notes)
            self.assertIn("Brace its main body/base with right_arm", notes)
            self.assertIn("disengage applies only to a contacted/grasped", notes)
            self.assertIn("measured_payload_requires_carry_label", notes)
            self.assertIn("propose_hand_grasp hit its planning time budget", notes)

    def test_round5_generic_timeout_evidence_nav_cache_and_multigroup_receipt(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.action_receipt import compact_action_receipt
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.query_context import CurrentTickQueries, arguments_key, planning_evidence

        # 1. planning_evidence preserves time_budget_exhausted for ALL proposal tools (not only plan_pick_and_place)
        ev = planning_evidence("propose_edge_grasp", {"candidates": [], "time_budget_exhausted": True, "rejections": {"no_ik": 4}})
        self.assertIs(ev.get("time_budget_exhausted"), True)

        # 2. Same-tick planning cache caches plan_navigation / propose_base_pose / propose_support_motion,
        #    except plan_navigation(rebake_navmesh=True) which always bypasses cache
        cache = CurrentTickQueries()
        nav_args = {"target_xy_yaw": [1.0, 2.0, 0.0]}
        nav_key = arguments_key(nav_args)
        cache.remember_planning("plan_navigation", nav_key, {"feasible": True, "ticks": 120}, nav_args)
        self.assertEqual(cache.planning_result("plan_navigation", nav_key, nav_args), {"feasible": True, "ticks": 120})
        rebake_args = {"target_xy_yaw": [1.0, 2.0, 0.0], "rebake_navmesh": True}
        rebake_key = arguments_key(rebake_args)
        cache.remember_planning("plan_navigation", rebake_key, {"feasible": True, "ticks": 120}, rebake_args)
        self.assertIsNone(cache.planning_result("plan_navigation", rebake_key, rebake_args))
        bp_args = {"label": "target_table"}
        bp_key = arguments_key(bp_args)
        cache.remember_planning("propose_base_pose", bp_key, {"candidates": [{"xy_yaw": [1, 2, 0]}]}, bp_args)
        self.assertIsNotNone(cache.planning_result("propose_base_pose", bp_key, bp_args))

        # 3. compact_action_receipt preserves per-group summaries for 3-8 group trajectories
        big_groups = [{"arrived": True, "applied_ticks": 100 + i, "blob": "x" * 2500} for i in range(4)]
        compacted = compact_action_receipt({"groups": big_groups, "selected_candidate_id": "plan_a"})
        self.assertIsInstance(compacted["groups"], list)
        self.assertEqual(len(compacted["groups"]), 4)
        self.assertTrue(all(g.get("arrived") is True for g in compacted["groups"]))

        # 4. Generic prompt notes for propose_edge_grasp timeout, effect_not_achieved, and moving_link_lacks_thin_push_surface
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "touch", "articulate"]}}})
        edge_tool = Tool("propose_edge_grasp", "PEG", {"type": "object"})
        notes = "\n".join(operating_notes({
            "native_tick": 100,
            "planning_queries_at_current_tick": [
                {"tool": "propose_edge_grasp", "time_budget_exhausted": True},
            ],
            "rejected_moves_at_current_tick": [
                {"rejected": "effect_not_achieved"},
                {"rejected": "moving_link_lacks_thin_push_surface"},
            ],
        }, [move_tool, edge_tool]))
        self.assertIn("propose_edge_grasp hit its planning time budget", notes)
        self.assertIn("Avoid top-surface downward friction", notes)
        self.assertIn("moving_link_lacks_thin_push_surface", notes)

    def test_round6_pose_arrival_mismatch_stall_dexterous_pnp_and_clustered_guidance(self):
        prog = PhysicalProgress()
        carry = [{"kind": "pose", "arm": "left_arm", "carry_label": "cup", "pose": [0.1, 0.2, 1.0, 1, 0, 0, 0]}]
        prog.observe(carry, {"arrived": False, "position_error_m": 0.0112}, ticks=300, native_tick=300)
        self.assertNotIn("action_stalls", prog.context())
        prog.observe(carry, {"arrived": False, "position_error_m": 0.0098}, ticks=280, native_tick=580)
        stalls = prog.context().get("action_stalls", [])
        self.assertEqual(len(stalls), 1)
        self.assertEqual((stalls[0]["kind"], stalls[0]["last_reason"], stalls[0]["attempts"]), ("pose", "arrival_mismatch", 2))
        self.assertAlmostEqual(stalls[0]["last_position_error_m"], 0.0098, places=4)
        self.assertIn("gravity sag", stalls[0]["recovery"])

        # Clean arrived pose resets arrival_mismatch streak
        prog.observe(carry, {"arrived": True, "position_error_m": 0.002}, ticks=100, native_tick=680)
        prog.observe(carry, {"arrived": False, "position_error_m": 0.010}, ticks=100, native_tick=780)
        self.assertNotIn("action_stalls", prog.context())

        # Dexterous plan_pick_and_place no_ik_solution across grasp/transport/place recommends hand tools (not assess_grasp)
        hand_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "hand", "pick", "place"]}}})
        pnp_tool = Tool("plan_pick_and_place", "PnP", {"type": "object"})
        hand_notes = "\n".join(operating_notes({
            "native_tick": 200,
            "physical_progress": {"last_group": {"reason": "scene_path_collision"}},
            "planning_queries_at_current_tick": [
                {"tool": "plan_pick_and_place", "feasible": False,
                 "transport_rejections": {"right_arm": {"predelivery/no_ik_solution": 2}}},
            ],
        }, [hand_move, pnp_tool]))
        self.assertIn("propose_hand_grasp/compute_hand_grasp + propose_placement", hand_notes)
        self.assertNotIn("assess_grasp", hand_notes)
        self.assertIn("avoid wide power_wrap/tripod_pinch sweeps", hand_notes)

        # Parallel-jaw arrival_mismatch + support_motion_requires_rigid_target notes
        jaw_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "gripper", "pick", "place"]}}})
        jaw_notes = "\n".join(operating_notes({
            "native_tick": 580,
            "physical_progress": {
                "last_group": {"reason": "arrival_mismatch"},
                "action_stalls": [{"kind": "pose", "arm": "left_arm", "last_reason": "arrival_mismatch", "attempts": 2}],
            },
            "rejected_moves_at_current_tick": [{"rejected": "support_motion_requires_rigid_target"}],
        }, [jaw_move]))
        self.assertIn("payload gravity sag", jaw_notes)
        self.assertIn("Repeated pose arrival_mismatch", jaw_notes)
        self.assertIn("support_motion_requires_rigid_target", jaw_notes)

    def test_round7_candidate_screening_tracks_heavy_spend_and_idle_arm_note(self):
        class TimedPreviewEnv:
            def preview_trajectory_candidate(self, groups, *, max_ticks=None, pending=None):
                time.sleep(0.01)
                return {"native_tick": 0, "feasible": False, "screened": True,
                        "rejection": {"rejected": "robot_scene_sweep_collision"}}

        with TemporaryDirectory() as tmp:
            ep = Episode(TimedPreviewEnv(), None, {"max_ticks": 1000}, Path(tmp), time.monotonic() + 30)
            ep.trace = io.StringIO()
            plan = {
                "candidates": [
                    {"id": "c1", "groups": [{"actions": [{"kind": "pose", "arm": "right_arm", "pose": [0.1, 0, 1, 1, 0, 0, 0]}]}]},
                    {"id": "c2", "groups": [{"actions": [{"kind": "pose", "arm": "right_arm", "pose": [0.2, 0, 1, 1, 0, 0, 0]}]}]},
                ]
            }
            ep._select_trajectory_candidate(plan, submission=1)
            self.assertEqual(ep.tick_heavy_calls, 2)
            self.assertEqual(ep.tick_heavy_by_tool.get("preview_motion"), 2)
            self.assertGreater(ep.tick_heavy_seconds, 0.015)

        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick"]}}})
        notes = "\n".join(operating_notes({
            "native_tick": 100,
            "rejected_moves_at_current_tick": [
                {"rejected": "all_trajectory_candidates_rejected"},
                {"rejected": "all_trajectory_candidates_rejected"},
            ],
        }, [move_tool]))
        self.assertIn("swap to the opposite idle arm", notes)

    def test_round8_repeated_empty_proposals_tracking_and_carried_path_note(self):
        with TemporaryDirectory() as tmp:
            ep = Episode(object(), None, {"max_ticks": 1000}, Path(tmp), time.monotonic() + 30)
            ep._active_read_names = {"propose_edge_grasp", "plan_pick_and_place"}
            # Two empty/timed-out propose_edge_grasp calls increment streak to 2
            ep._record_read_side_effects(
                "propose_edge_grasp", {"label": "flat_unit", "arm": "left_arm"},
                {"candidates": [], "time_budget_exhausted": True}, "{}", request=1, call_index=0,
            )
            self.assertEqual(ep._empty_proposal_streak.get(("propose_edge_grasp", "flat_unit")), 1)
            ep._record_read_side_effects(
                "propose_edge_grasp", {"label": "flat_unit", "arm": "right_arm"},
                {"candidates": []}, "{}", request=2, call_index=0,
            )
            self.assertEqual(ep._empty_proposal_streak.get(("propose_edge_grasp", "flat_unit")), 2)

            # Successful non-timed-out result clears the streak for that (tool, label)
            ep._record_read_side_effects(
                "propose_edge_grasp", {"label": "flat_unit", "arm": "right_arm"},
                {"candidates": [{"candidate_id": "c1", "grasp_key": "k1"}]}, "{}", request=3, call_index=0,
            )
            self.assertNotIn(("propose_edge_grasp", "flat_unit"), ep._empty_proposal_streak)

            # plan_pick_and_place failures suppress the default "try one plan_pick_and_place" note and emit pivot note
            move_hand = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "hand", "pick", "place"]}}})
            pnp = Tool("plan_pick_and_place", "PnP", {"type": "object"})
            notes_fresh = "\n".join(operating_notes({"native_tick": 0}, [move_hand, pnp]))
            self.assertIn("try at most one plan_pick_and_place probe", notes_fresh)

            notes_repeated = "\n".join(operating_notes({
                "native_tick": 50,
                "repeated_empty_proposals": [
                    {"tool": "plan_pick_and_place", "label": "small_box", "empty_or_timeout_calls": 2},
                ],
                "rejected_moves_at_current_tick": [{"rejected": "carried_object_path_obstructed"}],
            }, [move_hand, pnp]))
            self.assertNotIn("try at most one plan_pick_and_place probe", notes_repeated)
            self.assertIn("plan_pick_and_place on 'small_box' returned empty or timed out 2 times", notes_repeated)
            self.assertIn("compute_hand_grasp", notes_repeated)
            self.assertIn("carried_object_path_obstructed", notes_repeated)

    def test_round10_skip_non_route_reasons_and_contact_body_mismatch_note(self):
        # unexpected_pick_contact and placement_terminal_hand_collision do not register dead route comparisons
        q = RecoveryQueue()
        q.observe(
            [{"kind": "pick", "arm": "left_arm", "candidate_id": "c1"}],
            {"interrupted": "unexpected_pick_contact", "failed_stage": "approach", "arm": "left_arm", "label": "part"},
            100, 200, {"c1": {"label": "part"}},
        )
        self.assertIsNone(q.route)
        q.observe(
            [{"kind": "place", "arm": "left_arm", "label": "part", "object_pose": [0, 0, 1, 1, 0, 0, 0]}],
            {"rejected": "placement_terminal_hand_collision", "arm": "left_arm", "label": "part"},
            200, 200, {},
        )
        self.assertIsNone(q.route)

        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "articulate"]}}})
        notes = "\n".join(operating_notes({
            "native_tick": 10,
            "rejected_moves_at_current_tick": [{"rejected": "contact_body_is_not_joint_moving_link"}],
        }, [move_tool]))
        self.assertIn("Omit body", notes)

    def test_schema_reports_all_missing_and_unexpected_fields_at_the_failing_path(self):
        item = {
            "type": "object",
            "properties": {"start": {}, "end": {}},
            "required": ["start", "end"],
            "additionalProperties": False,
        }
        schema = {"type": "array", "items": item}
        data = [{"start_x": 1, "end_x": 2}]
        validator = Draft202012Validator(schema)
        for err in validator.iter_errors(data):
            message, details = Episode._explain_schema_error(err, schema)
            self.assertEqual(details["argument_path"], [0])
            self.assertEqual(details["missing_fields"], ["start", "end"])
            self.assertEqual(details["unexpected_fields"], ["end_x", "start_x"])
            self.assertIn("start, end", message)
        self.assertFalse(validator.is_valid(data))
        item["patternProperties"] = {".*_x$": {}}
        err = next(Draft202012Validator(schema).iter_errors(data))
        _, details = Episode._explain_schema_error(err, schema)
        self.assertNotIn("unexpected_fields", details)
        self.assertEqual(details["missing_fields"], ["start", "end"])

    def test_field_alternatives_explain_missing_or_conflicting_options(self):
        for keyword, count in (("oneOf", "exactly one"), ("anyOf", "at least one")):
            options = [{"required": ["single"]}, {"required": ["batch"]}]
            item = {"properties": {"single": {}, "batch": {}}, keyword: options, "additionalProperties": False}
            schema = {"type": "array", "items": item}
            validator = Draft202012Validator(schema)
            for args in ({}, {"unknown": 0}, {"single": 1, "batch": [2]}):
                if len(args) == 2 and keyword == "anyOf":
                    self.assertTrue(validator.is_valid([args]))
                    continue
                error = next(validator.iter_errors([args]))
                message, info = Episode._explain_schema_error(error, schema)
                self.assertEqual(info["argument_path"], [0])
                self.assertEqual(info["alternative_fields"], ["single", "batch"])
                self.assertIn(count, message)
                self.assertIn("single, batch", info["recovery"])
                if "unknown" in args:
                    self.assertEqual(info["unexpected_fields"], ["unknown"])
            self.assertTrue(validator.is_valid([{"single": 1}]))

    def test_mixed_constraints_are_not_treated_as_field_choices(self):
        schema = {"oneOf": [{"required": ["x"], "properties": {"x": {"type": "number"}}}, {"required": ["y"]}]}
        error = next(Draft202012Validator(schema).iter_errors({"x": "wrong type"}))
        _, info = Episode._explain_schema_error(error, schema)
        self.assertNotIn("alternative_fields", info)

    def test_round12_additional_properties_schema_diagnostics(self):
        schema = {
            "type": "object",
            "properties": {"target_xy_yaw": {"type": "array"}, "direct": {"type": "boolean"}},
            "additionalProperties": False,
        }
        v = Draft202012Validator(schema)
        err = next(v.iter_errors({"target_xy_yaw": [1, 2, 0], "position_tolerance_m": 0.1, "yaw_tolerance_deg": 10}))
        msg, det = Episode._explain_schema_error(err, schema)
        self.assertEqual(det.get("unexpected_fields"), ["position_tolerance_m", "yaw_tolerance_deg"])
        self.assertEqual(det.get("allowed_fields"), ["direct", "target_xy_yaw"])
        self.assertIn("Allowed: direct, target_xy_yaw", msg)
        self.assertIn("Remove 'position_tolerance_m'", det.get("recovery", ""))

    def test_round13_single_arm_lock_detection_reset_and_operating_note(self):
        with TemporaryDirectory() as tmp:
            ep = Episode(object(), None, {"max_ticks": 1000}, Path(tmp), time.monotonic() + 30)
            state = {
                "tool_pose": {"left_arm": [0, 0, 1, 1, 0, 0, 0], "right_arm": [0, 0, 1, 1, 0, 0, 0]},
                "active_contacts_summary": {"held": {}},
            }
            # 3 consecutive failures on right_arm while left_arm has 0 execs triggers single_arm_lock_warning
            for t in (0, 50, 100):
                ep.observe_execution(
                    [{"kind": "pose", "arm": "right_arm", "pose": [0.1, 0, 1, 1, 0, 0, 0]}],
                    {"rejected": "robot_scene_sweep_collision"}, t, t,
                )
            warn = ep._single_arm_lock_warning(state)
            self.assertIsNotNone(warn)
            self.assertEqual(warn["blocked_arm"], "right_arm")
            self.assertEqual(warn["idle_arms"], ["left_arm"])
            self.assertEqual(warn["consecutive_arm_failures"], 3)

            # Prompt emits crisp switch-arm / bimanual-handoff guidance
            move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "place"]}}})
            notes = "\n".join(operating_notes({"native_tick": 100, "single_arm_lock_warning": warn}, [move_tool]))
            self.assertIn("Single-arm lock detected: 'right_arm'", notes)
            self.assertIn("switch to left_arm", notes)
            self.assertIn("bimanual handoff (right_arm -> left_arm)", notes)

            # Clean execution on left_arm clears right_arm's lock streak
            ep.observe_execution(
                [{"kind": "pose", "arm": "left_arm", "pose": [0.2, 0, 1, 1, 0, 0, 0]}],
                {"arrived": True}, 100, 180,
            )
            self.assertIsNone(ep._single_arm_lock_warning(state))

    def test_round14_nested_rejection_extraction_and_articulated_nav_operating_notes(self):
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "place", "articulate", "navigate"]}}})
        # 1. Nested rejected_candidates inside all_trajectory_candidates_rejected must trigger specific notes
        ctx_nested = {
            "native_tick": 120,
            "rejected_moves_at_current_tick": [
                {
                    "rejected": "all_trajectory_candidates_rejected",
                    "selected_candidate_id": None,
                    "rejected_candidates": [
                        {"id": "c1", "rejected": "articulated_carry_requires_loaded_jaws_on_all_bodies"},
                        {"id": "c2", "rejected": "carried_object_path_obstructed"},
                    ],
                },
            ],
        }
        notes_nested = "\n".join(operating_notes(ctx_nested, [move_tool]))
        self.assertIn("Multi-body articulated carry guard", notes_nested)
        self.assertIn("carried_object_path_obstructed", notes_nested)
        self.assertIn("confirm_collision=true", notes_nested)

        # 2. Successful candidate selection should NOT fire false-positive error notes for bypassed rejected_candidates
        ctx_success = {
            "native_tick": 120,
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 100,
                "after_tick": 120,
                "result": {
                    "selected_candidate_id": "c2",
                    "rejected_candidates": [{"id": "c1", "rejected": "articulated_carry_requires_loaded_jaws_on_all_bodies"}],
                    "groups": [{"arrived": True}],
                },
            }],
        }
        notes_success = "\n".join(operating_notes(ctx_success, [move_tool]))
        self.assertNotIn("Multi-body articulated carry guard", notes_success)

        # 3. Group-level interruptions (moving link contact / joint progress mismatch / nav collision) & search examples
        ctx_groups = {
            "native_tick": 200,
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 150,
                "after_tick": 200,
                "result": {
                    "groups": [
                        {"interrupted": "hand_contact_on_moving_link_required"},
                        {"interrupted": "joint_progress_mismatch"},
                        {"rejected": "direct_path_obstacle_collision"},
                    ],
                },
            }],
        }
        notes_groups = "\n".join(operating_notes(ctx_groups, [move_tool]))
        self.assertIn("measured loaded contact on the joint's moving link", notes_groups)
        self.assertIn("joint_progress_mismatch", notes_groups)
        self.assertIn("plan_navigation(direct=false)", notes_groups)

        # 4. joints_outside_assembly_tolerance inside propose_edge_grasp search.examples triggers carry guard note
        #    and CurrentTickQueries.planning_receipt preserves it when candidates is empty
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.query_context import CurrentTickQueries
        qc = CurrentTickQueries()
        receipt = qc.planning_receipt(
            "r1",
            {
                "native_tick": 0,
                "candidates": [],
                "search": {"examples": [{"stage": "geometry", "reason": "joints_outside_assembly_tolerance"}]},
            },
            "{}",
            {},
            0,
        )
        self.assertIn("search", receipt)
        ctx_search = {
            "native_tick": 0,
            "planning_queries_at_current_tick": [{"tool": "propose_edge_grasp", **receipt}],
        }
        notes_search = "\n".join(operating_notes(ctx_search, [move_tool, Tool("propose_edge_grasp", "Edge", {"type": "object"})]))
        self.assertIn("Multi-body articulated carry guard", notes_search)

    def test_round16_local_single_arm_lock_and_disengage_nonfinger_contact_notes(self):
        with TemporaryDirectory() as tmp:
            ep = Episode(object(), None, {"max_ticks": 1000}, Path(tmp), time.monotonic() + 30)
            state_free = {
                "tool_pose": {"left_arm": [0, 0, 1, 1, 0, 0, 0], "right_arm": [0, 0, 1, 1, 0, 0, 0]},
                "active_contacts_summary": {"held": {}},
            }
            # Simulate balanced earlier stage: left_arm ran 10 times, right_arm ran 10 times
            ep._arm_exec_counts = {"left_arm": 10, "right_arm": 10}
            # 3 failures on right_arm while left_arm was active earlier -> no global lock yet
            for t in (100, 150, 200):
                ep.observe_execution(
                    [{"kind": "pose", "arm": "right_arm", "pose": [0.1, 0, 1, 1, 0, 0, 0]}],
                    {"rejected": "placement_terminal_hand_collision"}, t, t,
                )
            self.assertIsNone(ep._single_arm_lock_warning(state_free))
            # 4th consecutive failure on right_arm while left_arm sits empty -> triggers local lock
            ep.observe_execution(
                [{"kind": "pose", "arm": "right_arm", "pose": [0.1, 0, 1, 1, 0, 0, 0]}],
                {"rejected": "placement_terminal_hand_collision"}, 200, 200,
            )
            warn = ep._single_arm_lock_warning(state_free)
            self.assertIsNotNone(warn)
            self.assertEqual(warn["blocked_arm"], "right_arm")
            self.assertEqual(warn["idle_arms"], ["left_arm"])
            self.assertEqual(warn["consecutive_arm_failures"], 4)
            # If left_arm is holding something, do not treat it as idle
            state_busy = {
                "tool_pose": state_free["tool_pose"],
                "active_contacts_summary": {"held": {"left_arm": "other_part"}},
            }
            self.assertIsNone(ep._single_arm_lock_warning(state_busy))

        move_tool = Tool("move", "Move", {"type": "object", "properties": {
            "kind": {"enum": ["pose", "disengage", "home"]},
            "via_poses": {"type": "array"},
        }})
        notes = "\n".join(operating_notes({
            "native_tick": 300,
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 250,
                "after_tick": 300,
                "result": {"groups": [{"rejected": "disengage_nonfinger_contact"}]},
            }],
        }, [move_tool]))
        self.assertIn("disengage_nonfinger_contact", notes)
        self.assertIn("-tool_axis", notes)
        self.assertIn("never combine via_poses with contact_label", notes)

    def test_round17_premature_blocked_end_attempt_guard_and_notes(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            fake_policy = SimpleNamespace(usage={"api_calls": 24})
            ep = Episode(
                object(), fake_policy,
                {"max_ticks": 8000, "max_api_calls": 64},
                Path(tmp), time.monotonic() + 750,
            )
            ep.spec = SimpleNamespace(action=SimpleNamespace(name="move"), evaluator_bound=True)
            ep.ticks = 5033  # 2967 ticks, ~750s wall, 40 calls remaining (Run 146 scenario)
            outcome = {"status": "running"}

            # 1. First premature end_attempt(blocked) with ample budget is rejected once
            res1 = ep.dispatch("end_attempt", {"outcome": "blocked", "reason": "insufficient ticks"}, 24, {}, outcome)
            self.assertEqual(res1.get("rejected"), "premature_end_attempt")
            self.assertFalse(ep.feedback.truncated)
            self.assertNotIn("model_outcome", outcome)

            # 2. Second end_attempt(blocked) is permitted cleanly so a genuinely stuck model can exit
            res2 = ep.dispatch("end_attempt", {"outcome": "blocked", "reason": "persists"}, 25, {}, outcome)
            self.assertEqual(res2.get("reason"), "model_ended_attempt")
            self.assertTrue(ep.feedback.truncated)

            # 3. env_failed=True allows immediate end_attempt(blocked) on first call
            ep_fail = Episode(
                object(), fake_policy,
                {"max_ticks": 8000, "max_api_calls": 64},
                Path(tmp), time.monotonic() + 750,
            )
            ep_fail.spec = ep.spec
            ep_fail.ticks = 1000
            ep_fail._last_obs_env_failed = True
            res_fail = ep_fail.dispatch("end_attempt", {"outcome": "blocked", "reason": "forbid breached"}, 5, {}, {})
            self.assertEqual(res_fail.get("reason"), "model_ended_attempt")
            self.assertTrue(ep_fail.feedback.truncated)

            # 4. Tight remaining ticks (< 1500) allows immediate end_attempt(blocked) on first call
            ep_tight = Episode(
                object(), fake_policy,
                {"max_ticks": 8000, "max_api_calls": 64},
                Path(tmp), time.monotonic() + 750,
            )
            ep_tight.spec = ep.spec
            ep_tight.ticks = 7000
            res_tight = ep_tight.dispatch("end_attempt", {"outcome": "blocked", "reason": "low ticks"}, 40, {}, {})
            self.assertEqual(res_tight.get("reason"), "model_ended_attempt")
            self.assertTrue(ep_tight.feedback.truncated)

            # 5. Operating notes fire for premature_end_attempt & stage_budget pacing discipline
            move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "navigate"]}}})
            notes = "\n".join(operating_notes({
                "native_tick": 5033,
                "remaining_ticks": 2967,
                "stage_budget": {"wall_limited_ticks_after_next_decision": 1200},
                "recent_decisions": [{"tool": "end_attempt", "before_tick": 5033, "after_tick": 5033, "result": res1}],
            }, [move_tool]))
            self.assertIn("premature_end_attempt", notes)
            self.assertIn("Budget discipline", notes)

    def test_round18_assess_grasp_batching_and_zero_tick_dribble_escalation(self):
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick"]}}})
        assess_tool = Tool("assess_grasp", "Assess", {"type": "object"})
        # 1. assess_grasp note teaches ONE execute_program + check_path=False pre-filter + raising point_m[2]
        notes_base = "\n".join(operating_notes({"native_tick": 0}, [move_tool, assess_tool]))
        self.assertIn("check_path=False", notes_base)
        self.assertIn("execute_program", notes_base)
        self.assertIn("raise point_m[2]", notes_base)

        # 2. same_tick_planning_turns=3 with accepted=False receipt escalates cleanly
        notes_rej = "\n".join(operating_notes({
            "native_tick": 500,
            "same_tick_planning_turns": 3,
            "planning_queries_at_current_tick": [{"tool": "assess_grasp", "accepted": False}],
        }, [move_tool, assess_tool]))
        self.assertIn("advanced zero ticks amid rejections", notes_rej)
        self.assertIn("check_path=False", notes_rej)

        # 3. same_tick_planning_turns=4 even with no explicit rejections triggers zero-tick dribble warning
        notes_dribble = "\n".join(operating_notes({
            "native_tick": 500,
            "same_tick_planning_turns": 4,
        }, [move_tool, assess_tool]))
        self.assertIn("4 consecutive turns at tick 500 advanced zero physics ticks", notes_dribble)

    def test_round19_dexterous_safety_lid_pivot_and_wide_door_closing_notes(self):
        # 1. Dexterous hand upfront note forbids side-approach power_wrap on clustered/drop-off items
        #    and joint_progress_mismatch pivots from top-surface touch to compliant power_wrap/hook lift
        hand_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "hand", "touch", "articulate"]}}})
        hand_notes = "\n".join(operating_notes({
            "native_tick": 100,
            "recent_decisions": [{
                "tool": "submit_trajectory",
                "before_tick": 50,
                "after_tick": 100,
                "result": {"groups": [{"interrupted": "joint_progress_mismatch"}]},
            }],
        }, [hand_move]))
        self.assertIn("Dexterous crowded-item & drop-off safety", hand_notes)
        self.assertIn("precision_pinch", hand_notes)
        self.assertIn("Stop looping open-hand top-surface touch", hand_notes)
        self.assertIn("compliant power_wrap/hook/scoop lift", hand_notes)

        # 2. Parallel-jaw wide-open hinged door closing skips propose_edge_grasp & articulate
        jaw_move = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick", "gripper", "articulate"]}}})
        jaw_notes = "\n".join(operating_notes({
            "native_tick": 200,
            "rejected_moves_at_current_tick": [{"rejected": "two_loaded_fingertips_on_moving_link_required"}],
        }, [jaw_move]))
        self.assertNotIn("Dexterous crowded-item & drop-off safety", jaw_notes)
        self.assertIn("wide-open (>=60 deg) hinged door/panel", jaw_notes)
        self.assertIn("skip propose_edge_grasp and articulate", jaw_notes)

    def test_round20_recovery_retires_insufficient_alternatives_even_with_blocked_arms(self):
        q = RecoveryQueue()
        calls = []

        def compare_insufficient(kind, pending, *, remaining_ticks):
            del remaining_ticks
            calls.append((kind, q.tick, pending["failed_tick"]))
            return {
                "status": "insufficient_alternatives",
                "options": [],
                "blocked_arms": {"right_arm": "jaw_contact_present"},
            }

        # 1. Failed pick registers grasp recovery; first insufficient_alternatives retires even with blocked_arms
        q.observe(
            [{"kind": "pick", "arm": "right_arm", "label": "item", "candidate_id": "c1"}],
            {"interrupted": "grasp_contact_unconfirmed", "arm": "right_arm", "label": "item"},
            300, 354, {},
        )
        entries = list(q.comparisons(compare_insufficient, remaining_ticks=5000))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["comparison"]["status"], "insufficient_alternatives")
        self.assertNotIn("item", q.grasps)
        self.assertFalse(q.current)

        # Moving the previously blocked arm must NOT re-fire a stale probe for failed_tick=354
        q.observe([{"kind": "hand", "arm": "right_arm", "preshape": "open"}], {"arrived": True}, 354, 400, {})
        q.observe([{"kind": "pose", "arm": "right_arm", "pose": [0, 0, 1, 1, 0, 0, 0]}], {"arrived": True}, 400, 500, {})
        self.assertEqual(list(q.comparisons(compare_insufficient, remaining_ticks=4500)), [])
        self.assertEqual(len(calls), 1)

        # 2. Prerequisite status (await_open_gripper) still re-arms cleanly when blocked arm moves,
        #    and then retires cleanly once the subsequent full probe returns insufficient_alternatives
        q2 = RecoveryQueue()
        seq = iter([
            {"status": "await_open_gripper", "blocked_arms": {"right_arm": "gripper_not_open"}},
            {"status": "insufficient_alternatives", "options": [], "blocked_arms": {"right_arm": "still_busy"}},
        ])
        q2_calls = []

        def compare_seq(kind, pending, *, remaining_ticks):
            del kind, pending, remaining_ticks
            q2_calls.append(q2.tick)
            return next(seq)

        q2.observe(
            [{"kind": "pick", "arm": "right_arm", "label": "item", "candidate_id": "c1"}],
            {"interrupted": "grasp_contact_unconfirmed", "arm": "right_arm", "label": "item"},
            300, 354, {},
        )
        e1 = list(q2.comparisons(compare_seq, remaining_ticks=5000))
        self.assertEqual(e1[0]["comparison"]["status"], "await_open_gripper")
        self.assertIn("item", q2.grasps)
        q2.observe([{"kind": "hand", "arm": "right_arm", "preshape": "open"}], {"arrived": True}, 354, 420, {})
        e2 = list(q2.comparisons(compare_seq, remaining_ticks=4500))
        self.assertEqual(e2[0]["comparison"]["status"], "insufficient_alternatives")
        self.assertNotIn("item", q2.grasps)
        self.assertFalse(q2.current)
        # Further moves by right_arm never re-fire
        q2.observe([{"kind": "pose", "arm": "right_arm", "pose": [0, 0, 1, 1, 0, 0, 0]}], {"arrived": True}, 420, 500, {})
        self.assertEqual(list(q2.comparisons(compare_seq, remaining_ticks=4000)), [])
        self.assertEqual(q2_calls, [354, 420])

    def test_round22_prefix_replay_preserves_late_clean_subgoals_hint(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.policies.prompts import prepare_decision_inputs
        replay_tool = Tool("replay_previous_steps", "Replay", {"type": "object", "properties": {"up_to_step": {"type": "integer"}}})
        move_tool = Tool("move", "Move", {"type": "object", "properties": {"kind": {"enum": ["pose", "pick"]}}})
        prepared = prepare_decision_inputs(
            {
                "native_tick": 0,
                "remaining_ticks": 1000000000,
                "previous_attempt": {"replayable_steps": [5, 10, 20]},
            },
            [move_tool, replay_tool],
        )
        notes = "\n".join(prepared.context.get("operating_notes") or ())
        self.assertIn("replay_previous_steps(up_to_step=k)", notes)
        self.assertIn("earliest clean boundary preserving the best confirmed progress", notes)
        self.assertIn("estimated_seconds_per_tick", notes)
        self.assertNotIn("prefer replaying up to the latest", notes)
        self.assertIn("rewinding past already-recovered early events", notes)

    def test_hand_gate_uses_effective_finger_targets_before_next_motion(self):
        overrides = dict.fromkeys(("thumb", "index", "middle", "ring", "pinky"), 0.75)
        cases = (
            ({"preshape": "power_wrap"}, "REPLAN"),
            ({"preshape": "power_wrap", "closure": 0.92}, "REPLAN"),
            ({"closure": 0.1, "fingers": overrides}, "REPLAN"),
            ({"opening": 0.9, "fingers": {"thumb": 0.8}}, "REPLAN"),
            ({"closure": 0.9, "fingers": dict.fromkeys(overrides, 0.1)}, "CONTINUE"),
            ({"preshape": "open"}, "CONTINUE"),
        )
        for command, decision in cases:
            with self.subTest(command=command):
                result = evaluate_deterministic_gate(
                    {"require_arrived": True},
                    {"arm": "left", "applied_ticks": 40, "is_grasp_contact": False},
                    {}, {"native_tick": 40, "active_contacts_summary": {"held": {}}},
                    actions=[{"kind": "hand", "arm": "left", "contact_label": "cube", **command}],
                    next_actions=[{"kind": "pose", "arm": "left"}],
                )
                self.assertEqual(result["decision"], decision)

    def test_hand_and_gripper_apply_the_same_finger_overrides_before_motion(self):
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        cases = (
            (0.9, dict.fromkeys(fingers, 0.75), "REPLAN"),
            (0.1, dict.fromkeys(fingers, 0.1), "CONTINUE"),
            (0.9, {"thumb": 0.8}, "REPLAN"),
            (0.1, {"thumb": 0.1}, "REPLAN"),
            (0.9, None, "CONTINUE"),
            (0.1, None, "REPLAN"),
        )
        for opening, overrides, expected in cases:
            for kind in ("hand", "gripper"):
                with self.subTest(kind=kind, opening=opening, overrides=overrides):
                    action = {"arm": "left", "kind": kind, "opening": opening}
                    if overrides is not None:
                        action.update(preshape="power_wrap", fingers=overrides)
                    result = evaluate_deterministic_gate(
                        {"require_arrived": True}, {"planned_ticks": 40, "applied_ticks": 40},
                        {}, {"native_tick": 40, "active_contacts_summary": {"held": {}}},
                        actions=[action], next_actions=[{"kind": "pose", "arm": "left"}],
                    )
                    self.assertEqual(result["decision"], expected)
                    if expected == "REPLAN":
                        self.assertIn("closing_gripper_contact", result["reason"])

    def test_explicit_hand_targets_keep_precision_when_receipt_rounds_to_half(self):
        # All six targets produce the same four-decimal target_closure in the receipt.
        cases = (
            ({"closure": 0.49999}, "CONTINUE"),
            ({"closure": 0.5}, "CONTINUE"),
            ({"closure": 0.50001}, "REPLAN"),
            ({"opening": 0.50001}, "CONTINUE"),
            ({"opening": 0.5}, "CONTINUE"),
            ({"opening": 0.49999}, "REPLAN"),
        )
        receipt = {"arm": "left", "applied_ticks": 40, "target_closure": 0.5, "is_grasp_contact": False}
        for command, expected in cases:
            with self.subTest(command=command):
                result = evaluate_deterministic_gate(
                    {"require_arrived": True}, receipt,
                    {}, {"native_tick": 40, "active_contacts_summary": {"held": {}}},
                    actions=[{"kind": "hand", "arm": "left", "contact_label": "cube", **command}],
                    next_actions=[{"kind": "pose", "arm": "left"}],
                )
                self.assertEqual(result["decision"], expected)
                if expected == "REPLAN":
                    self.assertIn("closing_gripper_contact", result["reason"])

    def test_hand_gate_uses_only_the_closing_arms_receipt(self):
        action = {"kind": "hand", "arm": "left", "fingers": {"thumb": 0.1}}
        for arm, expected in (("left", "REPLAN"), ("right", "CONTINUE")):
            with self.subTest(arm=arm):
                result = evaluate_deterministic_gate(
                    {"require_arrived": True},
                    {"arrived": True, "arms": {arm: {"target_closure": 0.92}}},
                    {}, {"active_contacts_summary": {"held": {}}},
                    actions=[action], next_actions=[{"kind": "pose", "arm": "left"}],
                )
                self.assertEqual(result["decision"], expected)

    def test_round27_trajectory_gate_hand_close_unlabelled_receipts_bimanual_and_contradictions(self):
        from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.trajectory import evaluate_deterministic_gate

        next_pose = [{"kind": "pose", "arm": "left"}]

        # R27-10a: preshape-only, fingers-only, and closure=None+opening<0.5 are closing actions;
        # open/relaxed_open/flat_palm/point preshapes and low-closure fingers are non-closing.
        for closing_action in (
            {"kind": "hand", "arm": "left", "preshape": "power_wrap", "contact_label": "cube"},
            {"kind": "hand", "arm": "left", "fingers": {"thumb": 0.9, "index": 0.85}, "contact_label": "cube"},
            {"kind": "hand", "arm": "left", "closure": None, "opening": 0.1, "contact_label": "cube"},
        ):
            res = evaluate_deterministic_gate(
                {"require_arrived": True},
                {"arrived": True},
                {},
                {"active_contacts_summary": {"held": {}}},
                actions=[closing_action],
                next_actions=next_pose,
            )
            self.assertEqual(res["decision"], "REPLAN", f"closing action must fail without contact: {closing_action}")

        for non_closing_action in (
            {"kind": "hand", "arm": "left", "preshape": "open"},
            {"kind": "hand", "arm": "left", "preshape": "relaxed_open"},
            {"kind": "hand", "arm": "left", "preshape": "flat_palm"},
            {"kind": "hand", "arm": "left", "preshape": "point"},
            {"kind": "hand", "arm": "left", "preshape": "power_wrap", "closure": 0.0},
            {"kind": "hand", "arm": "left", "fingers": {"thumb": 0.1}},
        ):
            res = evaluate_deterministic_gate(
                {"require_arrived": True},
                {"arrived": True},
                {},
                {"active_contacts_summary": {"held": {}}},
                actions=[non_closing_action],
                next_actions=next_pose,
            )
            self.assertEqual(res["decision"], "CONTINUE", f"non-closing action should pass: {non_closing_action}")

        # R27-10b Case A: live obs.held binds (arm, label) when execution receipt omits 'label'.
        obs_held_left = {"active_contacts_summary": {"held": {"left": "cube"}}}
        unlabelled_contact = {"arrived": True, "arm": "left", "contact_fingers": ["link7", "link8"]}
        self.assertEqual(
            evaluate_deterministic_gate({"require_two_jaw_contact": True}, unlabelled_contact, {}, obs_held_left)["decision"],
            "CONTINUE",
        )
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_holding": "cube", "require_two_jaw_contact": True},
                unlabelled_contact,
                {},
                obs_held_left,
            )["decision"],
            "CONTINUE",
        )
        # Wrong arm / wrong held object still fails closed.
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_holding": "cube", "require_two_jaw_contact": True},
                {"arrived": True, "arm": "right", "contact_fingers": ["link7", "link8"]},
                {},
                {"active_contacts_summary": {"held": {"left": "cube", "right": "ball"}}},
            )["decision"],
            "REPLAN",
        )
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_two_jaw_contact": True},
                unlabelled_contact,
                {},
                {"active_contacts_summary": {"held": {}}},
            )["decision"],
            "REPLAN",
        )

        # R27-10b Case B: unlabelled atomic execution receipt satisfies dual predicates on same arm without obs.held,
        # while cross-arm split still fails closed.
        unlabelled_dual = {
            "arrived": True,
            "arm": "left",
            "contact_fingers": ["link7", "link8"],
            "independent_lift_confirmed": True,
        }
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_two_jaw_contact": True, "require_independent_lift": True},
                unlabelled_dual,
                {},
                {},
            )["decision"],
            "CONTINUE",
        )
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_two_jaw_contact": True, "require_independent_lift": True},
                {
                    "arrived": True,
                    "arm": "left",
                    "contact_fingers": ["link7", "link8"],
                    "arms": {"right": {"independent_lift_confirmed": True}},
                },
                {},
                {},
            )["decision"],
            "REPLAN",
        )

        # R27-10c: bimanual hold on right ('cube') + closing left on 'ball' without require_holding_arm passes.
        bimanual_obs = {"active_contacts_summary": {"held": {"right": "cube", "left": "ball"}}}
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_holding": "cube"},
                {"arrived": True},
                {},
                bimanual_obs,
                actions=[{"kind": "gripper", "arm": "left", "opening": 0.1, "contact_label": "ball"}],
                next_actions=next_pose,
            )["decision"],
            "CONTINUE",
        )
        # Explicit require_holding_arm='left' + contact_label='ball' != require_holding='cube' still fails closed.
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_holding": "cube", "require_holding_arm": "left"},
                {"arrived": True},
                {},
                bimanual_obs,
                actions=[{"kind": "gripper", "arm": "left", "opening": 0.1, "contact_label": "ball"}],
                next_actions=next_pose,
            )["decision"],
            "REPLAN",
        )

        # R27-10d: observed=True closing arm still checks execution release and progress absence contradictions.
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_arrived": True},
                {"arrived": True, "arm": "left", "released": True},
                {},
                obs_held_left,
                actions=[{"kind": "gripper", "arm": "left", "opening": 0.1}],
                next_actions=next_pose,
            )["decision"],
            "REPLAN",
        )
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_arrived": True},
                {"arrived": True},
                {"objects": {"cube": {"arms": {"left": {"two_finger_contact": {"status": "absent"}}}}}},
                obs_held_left,
                actions=[{"kind": "gripper", "arm": "left", "opening": 0.1}],
                next_actions=next_pose,
            )["decision"],
            "REPLAN",
        )

    def test_unlabelled_negative_receipts_contradict_holding_and_nested_arms_equally(self):
        prog = {
            "objects": {
                "cube": {
                    "arms": {
                        "left": {
                            "two_finger_contact": {"status": "confirmed", "native_tick": 40},
                            "independent_lift": {"status": "confirmed", "native_tick": 40},
                        }
                    }
                }
            }
        }
        obs_no_held = {"native_tick": 40}
        # Real compliant_hand_close receipt omits 'label' and reports is_grasp_contact=False.
        hand_fail = {
            "arm": "left",
            "preshape": "power_wrap",
            "target_closure": 0.92,
            "applied_ticks": 40,
            "loaded_fingers": [],
            "is_grasp_contact": False,
        }
        for gate in (
            {"require_arrived": True, "require_two_jaw_contact": True},
            {"require_arrived": True, "require_holding": "cube", "require_two_jaw_contact": True},
            {"require_arrived": True, "require_holding": "cube", "require_holding_arm": "left", "require_two_jaw_contact": True},
        ):
            with self.subTest(hand_fail_gate=gate):
                res = evaluate_deterministic_gate(gate, hand_fail, prog, obs_no_held)
                self.assertEqual(res["decision"], "REPLAN")
        res_close = evaluate_deterministic_gate(
            {"require_arrived": True},
            hand_fail,
            prog,
            obs_no_held,
            actions=[{"kind": "hand", "arm": "left", "preshape": "power_wrap", "contact_label": "cube"}],
            next_actions=[{"kind": "pose", "arm": "left"}],
        )
        self.assertEqual(res_close["decision"], "REPLAN")

        # Equivalent flat and per-arm released=True receipts must agree across hold, contact, and lift gates.
        flat_rel = {"arm": "left", "arrived": True, "released": True}
        arms_rel = {"arms": {"left": {"arrived": True, "released": True}}}
        for gate in (
            {"require_arrived": True, "require_holding": "cube", "require_holding_arm": "left"},
            {"require_arrived": True, "require_holding": "cube", "require_two_jaw_contact": True},
            {"require_arrived": True, "require_two_jaw_contact": True},
            {"require_arrived": True, "require_holding": "cube", "require_holding_arm": "left", "require_independent_lift": True},
        ):
            with self.subTest(released_gate=gate):
                self.assertEqual(evaluate_deterministic_gate(gate, flat_rel, prog, obs_no_held)["decision"], "REPLAN")
                self.assertEqual(evaluate_deterministic_gate(gate, arms_rel, prog, obs_no_held)["decision"], "REPLAN")

        # Bimanual: right arm unlabelled failure does not falsely contradict left holding cube when obs.held binds right elsewhere.
        bimanual_obs = {"native_tick": 40, "active_contacts_summary": {"held": {"left": "cube", "right": "ball"}}}
        right_fail = {"arms": {"right": {"arrived": True, "is_grasp_contact": False, "loaded_fingers": []}}, "arrived": True}
        self.assertEqual(
            evaluate_deterministic_gate(
                {"require_arrived": True, "require_holding": "cube", "require_holding_arm": "left"},
                right_fail,
                prog,
                bimanual_obs,
            )["decision"],
            "CONTINUE",
        )

        # Always-open preshapes stay open regardless of closure scalar in compile_hand_target.
        for preshape in ("open", "relaxed_open", "flat_palm"):
            with self.subTest(open_preshape=preshape):
                res_open = evaluate_deterministic_gate(
                    {"require_arrived": True},
                    {"arm": "left", "applied_ticks": 20},
                    {},
                    {"native_tick": 20, "active_contacts_summary": {"held": {}}},
                    actions=[{"kind": "hand", "arm": "left", "preshape": preshape, "closure": 0.9}],
                    next_actions=[{"kind": "pose", "arm": "left"}],
                )
                self.assertEqual(res_open["decision"], "CONTINUE")

    def test_agents_md_matches_wedojo_copy(self):
        xpl_agents = Path(__file__).resolve().parents[1] / "AGENTS.md"
        wedojo_agents = Path(__file__).resolve().parents[4] / "src" / "Maniverse_Rollout" / "AGENTS.md"
        if wedojo_agents.is_file():
            self.assertEqual(
                xpl_agents.read_text(encoding="utf-8"),
                wedojo_agents.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
