"""Unit tests for Opt 3 heavy-planning budget & early-exit inside execute_program."""
from __future__ import annotations

import time
import unittest

from XPolicyLab.policy.Maniverse_Rollout.harness import config
from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import RejectedAction
from XPolicyLab.policy.Maniverse_Rollout.harness.runtime.program_tool import (
    DEFAULT_MAX_HEAVY_TOOL_CALLS,
    DEFAULT_MAX_HEAVY_TOOL_SECONDS,
    HEAVY_PLANNING_TOOLS,
    normalize_program_tool_config,
    program_tool_declaration,
    run_program,
)


class TestProgramHeavyPlanningBudget(unittest.TestCase):
    def test_config_preserves_legacy_5_key_defaults_and_validates_optional_heavy_caps(self):
        # Legacy validate({"program_tool": True}) keeps exact 5-key shape.
        job_bool = config.validate({"program_tool": True})
        self.assertEqual(
            set(job_bool["program_tool"].keys()),
            {"enabled", "allow_actions", "max_calls", "max_timeout_s", "exclude_tools"},
        )
        # normalize_program_tool_config supplies clean heavy defaults automatically.
        norm = normalize_program_tool_config(job_bool["program_tool"])
        self.assertEqual(norm.max_heavy_tool_seconds, DEFAULT_MAX_HEAVY_TOOL_SECONDS)
        self.assertEqual(norm.max_heavy_tool_calls, DEFAULT_MAX_HEAVY_TOOL_CALLS)

        # Explicit overrides pass validation and round-trip idempotently.
        job_custom = config.validate({
            "program_tool": {
                "enabled": True,
                "max_heavy_tool_seconds": 15,
                "max_heavy_tool_calls": 6,
            }
        })
        self.assertEqual(job_custom["program_tool"]["max_heavy_tool_seconds"], 15.0)
        self.assertEqual(job_custom["program_tool"]["max_heavy_tool_calls"], 6)
        self.assertEqual(config.validate(job_custom), job_custom)

        # 0 or None cleanly disables individual caps.
        norm_off = normalize_program_tool_config({
            "enabled": True,
            "max_heavy_tool_seconds": 0,
            "max_heavy_tool_calls": None,
        })
        self.assertIsNone(norm_off.max_heavy_tool_seconds)
        self.assertIsNone(norm_off.max_heavy_tool_calls)

        # Invalid types/values fail closed.
        for bad in (
            {"enabled": True, "max_heavy_tool_seconds": -1.0},
            {"enabled": True, "max_heavy_tool_seconds": True},
            {"enabled": True, "max_heavy_tool_seconds": float("nan")},
            {"enabled": True, "max_heavy_tool_calls": -1},
            {"enabled": True, "max_heavy_tool_calls": True},
            {"enabled": True, "max_heavy_tool_calls": 2.5},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config.validate({"program_tool": bad})

        # Tool declaration advertises heavy planning budget & early-exit rule.
        decl = program_tool_declaration(norm, ["compute_hand_grasp", "inspect_geometry"])
        self.assertIn("budget_exceeded", decl.description)
        self.assertIn("1–2 feasible candidates", decl.description)

    def test_heavy_call_count_budget_short_circuits_and_preserves_found_candidates(self):
        host_calls: list[tuple[str, dict]] = []

        def host_call(name: str, kw: dict) -> dict:
            host_calls.append((name, dict(kw)))
            if name == "inspect_geometry":
                return {"label": kw["label"], "bounds": [0.1, 0.1, 0.1]}
            idx = int(kw.get("idx", 0))
            if idx == 1:
                return {"feasible": True, "candidate_id": "cand_good_1"}
            return {"feasible": False, "rejected_reason": "no_ik_solution"}

        # Script attempts 35 compute_hand_grasp calls WITHOUT breaking on budget_exceeded,
        # plus a lightweight inspect_geometry call AFTER heavy budget is hit!
        source = """
found = []
budget_hits = 0
for i in range(35):
    r = tools.compute_hand_grasp(idx=i)
    if r.get("budget_exceeded"):
        budget_hits += 1
        continue
    if r.get("feasible"):
        found.append(r["candidate_id"])
geom = tools.inspect_geometry(label="box")
output = {"found": found, "budget_hits": budget_hits, "geom_label": geom["label"]}
"""
        receipt = run_program(
            source,
            config={
                "enabled": True,
                "max_calls": 24,
                "max_heavy_tool_calls": 4,
                "max_heavy_tool_seconds": 30.0,
            },
            allowed_tools=("compute_hand_grasp", "inspect_geometry"),
            host_call=host_call,
        )
        self.assertEqual(receipt["status"], "completed")
        self.assertIsNone(receipt["error"])
        # Only 4 heavy host calls ran (31 were short-circuited!), plus 1 lightweight inspect_geometry!
        heavy_ran = [c for c in host_calls if c[0] in HEAVY_PLANNING_TOOLS]
        light_ran = [c for c in host_calls if c[0] not in HEAVY_PLANNING_TOOLS]
        self.assertEqual(len(heavy_ran), 4)
        self.assertEqual(len(light_ran), 1)
        self.assertEqual(receipt["output"], {"found": ["cand_good_1"], "budget_hits": 31, "geom_label": "box"})
        pb = receipt["planning_budget"]
        self.assertTrue(pb["budget_exceeded"])
        self.assertEqual(pb["exceeded_reason"], "heavy_tool_call_limit")
        self.assertEqual(pb["heavy_tool_calls"], 4)
        self.assertEqual(pb["max_heavy_tool_calls"], 4)
        self.assertEqual(pb["short_circuited_calls"], 31)

    def test_heavy_elapsed_time_budget_counts_rejected_calls_and_short_circuits_cleanly(self):
        host_calls: list[str] = []

        def host_call(name: str, kw: dict) -> dict:
            host_calls.append(name)
            time.sleep(0.08)
            if kw.get("fail"):
                raise RejectedAction("no_ik_solution")
            return {"feasible": True, "candidate_id": f"cid_{len(host_calls)}"}

        # Call 1 succeeds (0.08s), Call 2 raises RejectedAction (0.08s -> total 0.16s >= 0.12s budget!),
        # Call 3 immediately gets budget_exceeded payload and breaks out cleanly!
        source = """
found = []
short_payload = None
for i in range(10):
    try:
        r = tools.compute_grasp(fail=(i == 1))
    except ProgramToolError:
        continue
    if r.get("budget_exceeded"):
        short_payload = r
        break
    if r.get("feasible"):
        found.append(r["candidate_id"])
output = {"found": found, "short_reason": short_payload["reason"] if short_payload else None}
"""
        receipt = run_program(
            source,
            config={
                "enabled": True,
                "max_calls": 24,
                "max_heavy_tool_calls": 12,
                "max_heavy_tool_seconds": 0.12,
            },
            allowed_tools=("compute_grasp",),
            host_call=host_call,
        )
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(len(host_calls), 2)
        self.assertEqual(receipt["output"], {"found": ["cid_1"], "short_reason": "program_planning_budget_exceeded"})
        pb = receipt["planning_budget"]
        self.assertTrue(pb["budget_exceeded"])
        self.assertEqual(pb["exceeded_reason"], "heavy_tool_time_limit")
        self.assertEqual(pb["heavy_tool_calls"], 2)
        self.assertGreaterEqual(pb["heavy_tool_seconds"], 0.12)
        self.assertEqual(pb["short_circuited_calls"], 1)

    def test_infinite_loop_ignoring_budget_exceeded_trips_fuse_and_preserves_partial_output(self):
        host_calls: list[str] = []

        def host_call(name: str, kw: dict) -> dict:
            del kw
            host_calls.append(name)
            return {"feasible": True, "candidate_id": "cid_saved"}

        source = """
output = {"found": []}
while True:
    r = tools.preview_motion()
    if r.get("feasible"):
        output["found"].append(r["candidate_id"])
"""
        started = time.monotonic()
        receipt = run_program(
            source,
            config={
                "enabled": True,
                "max_calls": 10,
                "max_heavy_tool_calls": 2,
                "max_heavy_tool_seconds": 25.0,
            },
            allowed_tools=("preview_motion",),
            host_call=host_call,
        )
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 3.0)
        self.assertEqual(len(host_calls), 2)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("program_planning_budget_exceeded", receipt["error"])
        self.assertEqual(receipt["output"], {"found": ["cid_saved", "cid_saved"]})
        self.assertTrue(receipt["planning_budget"]["budget_exceeded"])


if __name__ == "__main__":
    unittest.main()
