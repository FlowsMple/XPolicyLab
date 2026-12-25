"""Unit tests for Iteration 7 harness fixes: actionable schema errors, 2-group gated expectation,
dexterous contact gates/progress, cross-retry stall tracking, and zero-tick turn escalation."""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from Maniverse_Rollout.harness import config
from Maniverse_Rollout.harness.contracts import (
    EnvironmentSpec,
    Feedback,
    Observation,
    RejectedAction,
    StepResult,
    Tool,
)
from Maniverse_Rollout.harness.policies.prompts import operating_notes
from Maniverse_Rollout.harness.runner import run_episode
from Maniverse_Rollout.harness.runtime.progress import PhysicalProgress
from Maniverse_Rollout.harness.runtime.skills import load_skills
from Maniverse_Rollout.harness.runtime.trajectory import evaluate_deterministic_gate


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


if __name__ == "__main__":
    unittest.main()
