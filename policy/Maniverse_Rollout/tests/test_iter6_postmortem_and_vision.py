"""Unit tests for Iteration 6 harness resilience: postmortem timeout cap, fallback retry, and on-demand observe_images."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from XPolicyLab.policy.Maniverse_Rollout.harness import config
from XPolicyLab.policy.Maniverse_Rollout.harness.contracts import (
    EnvironmentSpec,
    Feedback,
    Image,
    Observation,
    RetryablePolicyError,
    StepResult,
    Tool,
    ToolResult,
)
from XPolicyLab.policy.Maniverse_Rollout.harness.postmortem import (
    POSTMORTEM_MAX_REQUEST_SECONDS,
    review_attempt,
    run_campaign,
)
from XPolicyLab.policy.Maniverse_Rollout.harness.runner import run_episode


class _OnDemandDummyEnv:
    def __init__(self):
        self.tick = 0
        self.observe_calls: list[bool] = []
        self.observe_images_calls = 0
        self.step_calls: list[dict] = []

    def reset(self, seed, **kwargs):
        del seed, kwargs
        self.tick = 0
        return Feedback()

    def describe(self, requested_tools):
        del requested_tools
        move = Tool("move", "Move arm.", {
            "type": "object",
            "properties": {
                "kind": {"enum": ["pick", "place"]},
                "arm": {"type": "string"},
                "label": {"type": "string"},
            },
            "required": ["kind", "arm"],
            "additionalProperties": False,
        })
        return EnvironmentSpec(
            instruction="Move target to goal.",
            observation={"frames": ["env"]},
            action=move,
            read_tools=(),
            evaluator_bound=True,
            native_instruction="Move target to goal.",
            simultaneous_key="arm",
        )

    def observe(self, *, include_images: bool = True):
        self.observe_calls.append(include_images)
        state = {
            "native_tick": self.tick,
            "scene_summary": {"cube": {"kind": "rigid", "pose": [0.2, 0.1, 0.8, 1.0, 0.0, 0.0, 0.0]}},
        }
        imgs = (Image("cam_head", b"\xff\xd8\xff\xd9"),) if include_images else ()
        return Observation(state, imgs)

    def observe_images(self):
        self.observe_images_calls += 1
        return (Image(f"cam_head_t{self.tick}", b"\xff\xd8\xff\xd9"),)

    def step(self, action, **kwargs):
        del kwargs
        self.step_calls.append(dict(action))
        self.tick += 10
        done = action.get("kind") == "place"
        return StepResult(
            ticks=10,
            execution={"arrived": True, "applied_ticks": 10},
            feedback=Feedback(terminated=done, success=True if done else None, reason="solved" if done else None),
        )

    def step_group(self, actions, **kwargs):
        return self.step(actions[0], **kwargs)

    def finish(self):
        return {"complete": True, "directory": "recording", "native_ticks": self.tick, "frames": 2, "cameras": ["cam_head"]}

    def close(self):
        pass


class TestIter6PostmortemAndOnDemandVision(unittest.TestCase):
    def _make_sealed_attempt(self, path: Path, *, sparse_preview: bool = False) -> None:
        path.mkdir(parents=True, exist_ok=True)
        run_doc = {
            "status": "stopped",
            "reason": "wall_clock_budget",
            "task_success": False,
            "candidate_success": False,
            "acknowledged_ticks": 1200,
            "recording": {"complete": True, "directory": "recording", "frames": 4, "native_ticks": 1200},
            "process": {"lease_reclaimed": True, "returncode": 0},
        }
        (path / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")
        (path / "memory.json").write_text(json.dumps({"tick": 1200, "note": "Keep verified setup."}), encoding="utf-8")
        vid = path / "recording" / "preview_video" / "episode_0000000_cam_third_view.mp4"
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(b"stub")
        alignment = {"state_native_ticks": [0, 400, 800, 1200]}
        if sparse_preview:
            alignment["preview_video_ticks"] = [0, 1200]
        (path / "recording" / "alignment.json").write_text(json.dumps(alignment), encoding="utf-8")
        (path / "recording" / "manifest.json").write_text(json.dumps({}), encoding="utf-8")

    def test_postmortem_caps_request_seconds_reads_preview_ticks_and_recovers_from_timeout(self):
        class _SparseStubVideo:
            frame_count = 2

            def __init__(self, path):
                self.path = path

            def query(self, arguments):
                idx = int(arguments["frame_index"])
                return ToolResult({"frame_index": idx, "time_seconds": float(idx)}, (Image(f"f{idx}", b"jpg"),))

            def close(self):
                pass

        captured_req_secs: list[int] = []

        class _FlakyTimeoutPolicy:
            def __init__(self):
                self.calls = 0

            @property
            def usage(self):
                return {"api_calls": self.calls, "reported_tokens": 0}

            def decide(self, context, images, tools, *, deadline):
                del context, images, tools, deadline
                self.calls += 1
                if self.calls == 1:
                    raise RetryablePolicyError("api_request_timeout")
                return [("finish_postmortem", {
                    "decision": "retry",
                    "summary": "Recovered after single timeout.",
                    "evidence": ["episode_0000000_cam_third_view:1"],
                    "plan": {
                        "change": "Use closer contact point.",
                        "basis": "Frame 1 at tick 1200 showed wide standoff.",
                        "verification": "Confirm contact_confirmed=True before moving.",
                    },
                })]

        def _fake_build(job, output, key_file, *, system_prompt=None, output_tokens=None):
            del output, key_file, system_prompt, output_tokens
            captured_req_secs.append(int(job["request_seconds"]))
            return _FlakyTimeoutPolicy()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "attempt_01"
            self._make_sealed_attempt(src, sparse_preview=True)
            out1 = root / "pm_600"
            out1.mkdir()
            job_large = config.validate({
                "instruction": "Complete task",
                "request_seconds": 600,
                "postmortem": {"wall_seconds": 360},
            })
            with patch("XPolicyLab.policy.Maniverse_Rollout.harness.policies.build_policy", side_effect=_fake_build), \
                 patch("XPolicyLab.policy.Maniverse_Rollout.harness.postmortem.time.sleep"):
                rep = review_attempt(src, out1, job_large, None, [], video_reader_factory=_SparseStubVideo)
            self.assertEqual(rep["status"], "finished")
            self.assertEqual(captured_req_secs[-1], POSTMORTEM_MAX_REQUEST_SECONDS)
            self.assertEqual(rep["evidence"]["episode_0000000_cam_third_view:1"]["native_tick"], 1200)

            out2 = root / "pm_20"
            out2.mkdir()
            job_tight = config.validate({
                "instruction": "Complete task",
                "request_seconds": 20,
                "postmortem": {"wall_seconds": 360},
            })
            with patch("XPolicyLab.policy.Maniverse_Rollout.harness.policies.build_policy", side_effect=_fake_build), \
                 patch("XPolicyLab.policy.Maniverse_Rollout.harness.postmortem.time.sleep"):
                rep2 = review_attempt(src, out2, job_tight, None, [], video_reader_factory=_SparseStubVideo)
            self.assertEqual(rep2["status"], "finished")
            self.assertEqual(captured_req_secs[-1], 20)

    def test_campaign_falls_back_to_next_attempt_on_postmortem_timeout_and_stops_on_quota_or_final(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Attempt 1 postmortem times out -> campaign falls back and launches Attempt 2 (which wins)!
            out_ok = root / "camp_fallback"
            out_ok.mkdir()
            job = config.validate({"instruction": "Finish task", "postmortem": {"max_retries": 1}})
            launched: list[tuple[str, dict]] = []

            def _launch_win_on_2(job_doc, path, key_file, *, slot=None, resume=None):
                del job_doc, key_file, slot, resume
                agent_meta = json.loads((path / "attempt_agent.json").read_text(encoding="utf-8"))
                launched.append((path.name, agent_meta))
                self._make_sealed_attempt(path)
                if path.name == "attempt_02":
                    return {
                        "status": "finished", "reason": "native_task_success",
                        "task_success": True, "candidate_success": True,
                        "recording": {"complete": True}, "process": {"lease_reclaimed": True},
                    }
                return json.loads((path / "run.json").read_text(encoding="utf-8"))

            def _timed_out_review(source, out_dir, job_doc, key_file, history, stop_file, **kwargs):
                del source, job_doc, key_file, history, stop_file, kwargs
                rep = {"status": "failed", "reason": "postmortem_wall_clock_budget", "inspected_frames": ["cam:0"]}
                (out_dir / "postmortem.json").write_text(json.dumps(rep), encoding="utf-8")
                return rep

            with patch("XPolicyLab.policy.Maniverse_Rollout.harness.postmortem.review_attempt", side_effect=_timed_out_review):
                camp = run_campaign(
                    job, out_ok, None, _launch_win_on_2,
                    lambda r: bool(r.get("candidate_success")),
                    lease_factory=lambda *, label="": nullcontext(object()),
                )
            self.assertEqual(camp["status"], "finished")
            self.assertEqual(camp["successful_attempt"], "attempt_02")
            self.assertEqual([name for name, _ in launched], ["attempt_01", "attempt_02"])
            self.assertEqual(camp["attempts"][0]["disposition"], "retry_fallback")
            self.assertEqual(camp["attempts"][0]["postmortem_fallback_reason"], "postmortem_wall_clock_budget")
            att2_agent = launched[1][1]
            self.assertEqual(att2_agent["next_attempt"]["decision"], "retry")
            self.assertTrue(att2_agent["next_attempt"]["postmortem_fallback"])
            self.assertEqual(att2_agent["previous_episode_memory"]["tick"], 1200)
            self.assertIn("previous_attempt", att2_agent)

            # 2. Quota exhaustion still fails closed without retrying.
            out_q = root / "camp_quota"
            out_q.mkdir()
            quota_launches: list[str] = []

            def _launch_stop(job_doc, path, key_file, *, slot=None, resume=None):
                del job_doc, key_file, slot, resume
                quota_launches.append(path.name)
                self._make_sealed_attempt(path)
                return json.loads((path / "run.json").read_text(encoding="utf-8"))

            def _quota_review(source, out_dir, job_doc, key_file, history, stop_file, **kwargs):
                del source, job_doc, key_file, history, stop_file, kwargs
                rep = {"status": "failed", "reason": "api_quota_exhausted"}
                (out_dir / "postmortem.json").write_text(json.dumps(rep), encoding="utf-8")
                return rep

            with patch("XPolicyLab.policy.Maniverse_Rollout.harness.postmortem.review_attempt", side_effect=_quota_review):
                camp_q = run_campaign(
                    job, out_q, None, _launch_stop,
                    lambda r: False,
                    lease_factory=lambda *, label="": nullcontext(object()),
                )
            self.assertEqual(camp_q["status"], "stopped")
            self.assertEqual(camp_q["reason"], "postmortem_failed")
            self.assertEqual(quota_launches, ["attempt_01"])

            # 3. Postmortem timeout on FINAL attempt (attempt > max_retries) stops cleanly.
            out_fin = root / "camp_final"
            out_fin.mkdir()
            final_launches: list[str] = []

            def _launch_always_stop(job_doc, path, key_file, *, slot=None, resume=None):
                del job_doc, key_file, slot, resume
                final_launches.append(path.name)
                self._make_sealed_attempt(path)
                return json.loads((path / "run.json").read_text(encoding="utf-8"))

            with patch("XPolicyLab.policy.Maniverse_Rollout.harness.postmortem.review_attempt", side_effect=_timed_out_review):
                camp_f = run_campaign(
                    job, out_fin, None, _launch_always_stop,
                    lambda r: False,
                    lease_factory=lambda *, label="": nullcontext(object()),
                )
            self.assertEqual(camp_f["status"], "stopped")
            self.assertEqual(camp_f["reason"], "postmortem_failed")
            self.assertEqual(final_launches, ["attempt_01", "attempt_02"])

    def test_runner_defers_observe_images_when_policy_skips_and_fetches_on_demand(self):
        class _SelectivePolicy:
            def __init__(self):
                self.calls = 0
                self.seen_img_counts: list[int] = []
                self.wants_flags = [True, False, True]

            @property
            def usage(self):
                return {"api_calls": self.calls, "reported_tokens": 0}

            def wants_observation_images(self, context, tools=None):
                del context, tools
                return self.wants_flags[min(self.calls, len(self.wants_flags) - 1)]

            def decide(self, context, images, tools, *, deadline):
                del context, tools, deadline
                self.seen_img_counts.append(len(images))
                self.calls += 1
                if self.calls == 1:
                    return [("move", {"kind": "pick", "arm": "left", "label": "cube"})]
                if self.calls == 2:
                    return [("move", {"kind": "pick", "arm": "left", "label": "cube"})]
                return [("move", {"kind": "place", "arm": "left", "label": "cube"})]

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            env = _OnDemandDummyEnv()
            pol = _SelectivePolicy()
            job = config.validate({"tools": [], "max_ticks": 100, "max_api_calls": 10, "wall_seconds": 60, "request_seconds": 30})
            outcome = run_episode(env, pol, job, out, time.monotonic() + 30.0)
            self.assertTrue(outcome["task_success"])
            self.assertEqual(env.observe_calls, [False, False, False])
            self.assertEqual(env.observe_images_calls, 2)
            self.assertEqual(pol.seen_img_counts, [1, 0, 1])


if __name__ == "__main__":
    unittest.main()
