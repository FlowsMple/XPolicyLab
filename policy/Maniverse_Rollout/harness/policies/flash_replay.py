"""Zero-LLM Flash Symbolic Plan replay policy with automatic fail-safe LLM fallback.

Executes a verified object-anchor-relative ``symbolic_plan`` directly against
live ``scene_summary`` poses and native physics/planning tools (0 LLM calls).
On ANY rejection, interruption, missing anchor, or post-plan non-termination,
writes ``flash_replay.json`` and seamlessly hands control to ``fallback_policy``
from the exact live simulation tick.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..artifacts import write_json
from ..runtime.symbolic_plan import (
    apply_relative_pose,
    load_symbolic_plan,
)

_ACTION_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "pick": frozenset({"arm", "kind", "candidate_id", "test_lift", "confirm_collision"}),
    "touch": frozenset({"arm", "kind", "candidate_id"}),
    "clamp": frozenset({"arm", "kind", "candidate_id"}),
    "place": frozenset({
        "arm", "kind", "label", "support_label", "object_pose",
        "approach_offset_m", "support_normal_env", "confirm_collision",
    }),
    "pose": frozenset({
        "arm", "kind", "pose", "carry_label", "contact_label", "support_label",
        "via_poses", "confirm_collision", "lift_position_m", "support_arm", "contact_surface",
    }),
    "articulate": frozenset({"arm", "kind", "label", "joint", "joint_target", "axis_sign"}),
    "disengage": frozenset({"arm", "kind", "label", "joint", "holding_arm", "check_opening"}),
    "gripper": frozenset({"arm", "kind", "opening", "contact_label", "preshape", "fingers", "confirm_collision"}),
    "hand": frozenset({"arm", "kind", "preshape", "closure", "opening", "fingers", "contact_label", "confirm_collision"}),
    "home": frozenset({"arm", "kind", "via_poses", "confirm_collision"}),
    "navigate": frozenset({
        "kind", "target_pose", "target_xy_yaw", "relative_xy_yaw", "key_point",
        "direct", "turn_in_place_threshold_deg", "target_projection_tolerance_m",
        "position_tolerance_m", "yaw_tolerance_deg",
    }),
}


def _result_has_failure(res: Any, *, tool: Any = None) -> str | None:
    if not isinstance(res, dict):
        return None
    if res.get("rejected"):
        return f"rejected:{res['rejected']}"
    if res.get("error"):
        return f"error:{res['error']}"
    if res.get("interrupted"):
        return f"interrupted:{res.get('reason') or res.get('interrupted')}"
    if res.get("arrived") is False and res.get("contact_confirmed") is not True:
        return "move_not_arrived"
    if (
        res.get("applied_ticks") == 0
        and tool in ("move", "submit_trajectory")
        and res.get("detached") is not True
        and res.get("arrived") is not True
    ):
        return "zero_applied_ticks"
    if res.get("feasible") is False:
        return "query_infeasible"
    groups = res.get("groups")
    if isinstance(groups, list):
        for group in groups:
            issue = _result_has_failure(group, tool="move")
            if issue is not None:
                return issue
    return None


def _row_has_failure(row: dict[str, Any]) -> str | None:
    return _result_has_failure(row.get("result"), tool=row.get("tool"))


def _extract_candidate_id(result: dict[str, Any], preferred_key: str | None = None) -> str | None:
    if not isinstance(result, dict):
        return None
    if isinstance(result.get("candidate_id"), str) and result["candidate_id"]:
        return result["candidate_id"]
    for key in ("candidate", "grasp_candidate", "grasp"):
        cand = result.get(key)
        if isinstance(cand, dict) and isinstance(cand.get("candidate_id"), str) and cand["candidate_id"]:
            return cand["candidate_id"]
    cands = result.get("candidates")
    if isinstance(cands, list) and cands:
        if preferred_key:
            for item in cands:
                if isinstance(item, dict) and item.get("grasp_key") == preferred_key and isinstance(item.get("candidate_id"), str):
                    return item["candidate_id"]
        for item in cands:
            if isinstance(item, dict) and isinstance(item.get("candidate_id"), str) and item["candidate_id"]:
                return item["candidate_id"]
    return None


class FlashReplayPolicy:
    """Deterministic object-relative plan replayer wrapping any fallback LLM ``Policy``."""

    def __init__(
        self,
        plan: str | Path | dict[str, Any],
        fallback_policy: Any,
        *,
        output: Path,
    ):
        self.plan = load_symbolic_plan(plan)
        self.steps: list[dict[str, Any]] = list(self.plan["steps"])
        self.fallback_policy = fallback_policy
        self.output = Path(output)
        self._step_idx = 0
        self._phase = "idle"  # "idle" | "resolve" | "execute"
        self._handed_off = False
        self._fallback_reason: str | None = None
        self._fallback_tick: int | None = None
        self._replay_calls = 0
        self._completed_steps = 0
        self._receipt_written = False

    @property
    def usage(self) -> dict[str, Any]:
        base = dict(self.fallback_policy.usage)
        base_calls = int(base.get("api_calls", 0))
        return {
            **base,
            "api_calls": base_calls + self._replay_calls,
            "remote_api_calls": int(base.get("remote_api_calls", base_calls)),
            "flash_replay_calls": self._replay_calls,
            "flash_fallback_triggered": self._handed_off,
        }

    def warm_up(self, tools: Any, **kwargs: Any) -> None:
        # Defer warming fallback LLM unless/until fallback is actually needed.
        del tools, kwargs

    def _write_receipt(self) -> None:
        self._receipt_written = True
        try:
            write_json(self.output / "flash_replay.json", {
                "enabled": True,
                "schema_version": self.plan.get("schema_version"),
                "source_episode": self.plan.get("source_episode"),
                "total_steps": len(self.steps),
                "completed_steps": self._completed_steps,
                "replay_decisions": self._replay_calls,
                "fallback_triggered": self._handed_off,
                "fallback_reason": self._fallback_reason,
                "fallback_tick": self._fallback_tick,
                "zero_llm_replay": not self._handed_off,
            })
        except OSError:
            pass

    def close(self) -> None:
        self._write_receipt()
        close_fn = getattr(self.fallback_policy, "close", None)
        if callable(close_fn):
            close_fn()

    def _handoff(
        self,
        reason: str,
        context: dict[str, Any],
        images: Any,
        tools: Any,
        *,
        deadline: float,
    ) -> list[tuple[str | None, dict[str, Any]]]:
        self._handed_off = True
        self._fallback_reason = reason
        self._fallback_tick = context.get("native_tick")
        self._write_receipt()
        # Provide compact handoff note so the fallback LLM knows what Flash already executed.
        enriched = {
            **context,
            "flash_replay_handoff": {
                "completed_steps": self._completed_steps,
                "total_steps": len(self.steps),
                "reason": reason,
                "note": "Deterministic symbolic replay stopped here; continue from the live observation.",
            },
        }
        return self.fallback_policy.decide(enriched, images, tools, deadline=deadline)

    def _latest_row(self, context: dict[str, Any]) -> dict[str, Any] | None:
        qrows = context.get("query_results")
        if isinstance(qrows, list) and qrows:
            last = qrows[-1]
            if isinstance(last, dict):
                return last
        drows = context.get("recent_decisions")
        if isinstance(drows, list) and drows:
            last = drows[-1]
            if isinstance(last, dict):
                return last
        return None

    def _build_resolve_query(
        self,
        step: dict[str, Any],
        tool_names: set[str],
    ) -> tuple[str, dict[str, Any]] | None:
        arm = step.get("arm")
        label = step.get("label")
        if not arm:
            return None
        backend = step.get("grasp_backend") or ("hand" if step["kind"] == "touch" else "rigid")
        if backend == "hand":
            if (
                "compute_hand_grasp" in tool_names
                and label
                and "local_point_m" in step
                and "local_finger_axis" in step
                and "local_palm_normal" in step
            ):
                qargs: dict[str, Any] = {
                    "arm": arm,
                    "label": label,
                    "frame": "object",
                    "point_m": step["local_point_m"],
                    "finger_axis": step["local_finger_axis"],
                    "palm_normal": step["local_palm_normal"],
                }
                if step.get("preshape"):
                    qargs["preshape"] = step["preshape"]
                if "query_approach_m" in step:
                    qargs["approach_m"] = step["query_approach_m"]
                if "query_lift_m" in step:
                    qargs["lift_m"] = step["query_lift_m"]
                return "compute_hand_grasp", qargs
            if "propose_hand_grasp" in tool_names and label:
                qargs = {"arm": arm, "label": label}
                if step.get("strategy"):
                    qargs["strategy"] = step["strategy"]
                if step.get("body"):
                    qargs["body"] = step["body"]
                if step.get("joint"):
                    qargs["joint"] = step["joint"]
                if step.get("joint_target") is not None:
                    qargs["joint_target"] = step["joint_target"]
                if "query_approach_m" in step:
                    qargs["approach_m"] = step["query_approach_m"]
                if "query_lift_m" in step:
                    qargs["lift_m"] = step["query_lift_m"]
                return "propose_hand_grasp", qargs
            return None

        # Rigid gripper grasp resolution
        if (
            "compute_grasp" in tool_names
            and label
            and "local_point_m" in step
            and "local_tool_axis" in step
            and "local_jaw_axis" in step
        ):
            qargs = {
                "arm": arm,
                "label": label,
                "frame": "object",
                "point_m": step["local_point_m"],
                "tool_axis": step["local_tool_axis"],
                "jaw_axis": step["local_jaw_axis"],
            }
            if "query_approach_m" in step:
                qargs["approach_m"] = step["query_approach_m"]
            if "query_lift_m" in step:
                qargs["lift_m"] = step["query_lift_m"]
            return "compute_grasp", qargs
        prefer_edge = (
            step.get("source_tool") == "propose_edge_grasp"
            or step.get("joint") is not None
            or step.get("contact_mode") is not None
        )
        if prefer_edge and "propose_edge_grasp" in tool_names and label:
            qargs = {"arm": arm, "label": label}
            if step.get("joint"):
                qargs["joint"] = step["joint"]
            if step.get("joint_target") is not None:
                qargs["joint_target"] = step["joint_target"]
            if step.get("contact_mode"):
                qargs["contact_mode"] = step["contact_mode"]
            return "propose_edge_grasp", qargs
        if "propose_grasp" in tool_names and label:
            qargs = {"arm": arm, "label": label}
            if step.get("grasp_key"):
                qargs["preferred_grasp_key"] = step["grasp_key"]
            return "propose_grasp", qargs
        if "propose_edge_grasp" in tool_names and label:
            qargs = {"arm": arm, "label": label}
            if step.get("joint"):
                qargs["joint"] = step["joint"]
            if step.get("joint_target") is not None:
                qargs["joint_target"] = step["joint_target"]
            if step.get("contact_mode"):
                qargs["contact_mode"] = step["contact_mode"]
            return "propose_edge_grasp", qargs
        return None

    def _compile_move_action(
        self,
        step: dict[str, Any],
        scene_summary: dict[str, Any],
        *,
        candidate_id: str | None = None,
    ) -> dict[str, Any] | None:
        kind = step["kind"]
        if kind in ("pick", "touch", "clamp"):
            if not candidate_id or not step.get("arm"):
                return None
            allowed = _ACTION_KEYS_BY_KIND[kind]
            action = {k: v for k, v in step.items() if k in allowed}
            action["candidate_id"] = candidate_id
            return action

        if kind == "place":
            allowed = _ACTION_KEYS_BY_KIND["place"]
            action = {k: v for k, v in step.items() if k in allowed}
            sup = step.get("support_label")
            rel = step.get("relative_object_pose")
            if isinstance(sup, str) and sup and rel is not None:
                sup_entry = scene_summary.get(sup)
                if not (isinstance(sup_entry, dict) and isinstance(sup_entry.get("pose"), list) and len(sup_entry["pose"]) == 7):
                    return None
                action["object_pose"] = apply_relative_pose(sup_entry["pose"], rel)
            return action

        if kind == "pose":
            allowed = _ACTION_KEYS_BY_KIND["pose"]
            action = {k: v for k, v in step.items() if k in allowed}
            anchor = step.get("anchor_label")
            rel = step.get("relative_tool_pose")
            if isinstance(anchor, str) and anchor and rel is not None:
                anc_entry = scene_summary.get(anchor)
                if not (isinstance(anc_entry, dict) and isinstance(anc_entry.get("pose"), list) and len(anc_entry["pose"]) == 7):
                    return None
                action["pose"] = apply_relative_pose(anc_entry["pose"], rel)
                rel_vias = step.get("relative_via_poses")
                if isinstance(rel_vias, list) and rel_vias:
                    action["via_poses"] = [apply_relative_pose(anc_entry["pose"], wp) for wp in rel_vias]
            return action

        if kind == "navigate":
            allowed = _ACTION_KEYS_BY_KIND["navigate"]
            action = {k: v for k, v in step.items() if k in allowed}
            anchor = step.get("anchor_label")
            rel = step.get("relative_base_pose")
            if isinstance(anchor, str) and anchor and rel is not None:
                anc_entry = scene_summary.get(anchor)
                if not (isinstance(anc_entry, dict) and isinstance(anc_entry.get("pose"), list) and len(anc_entry["pose"]) == 7):
                    return None
                raw_target = apply_relative_pose(anc_entry["pose"], rel)
                grounded_z = (
                    float(step["target_pose"][2])
                    if isinstance(step.get("target_pose"), list) and len(step["target_pose"]) == 7
                    else float(raw_target[2])
                )
                w, x, y, z = [float(v) for v in raw_target[3:7]]
                n = math.sqrt(w * w + x * x + y * y + z * z)
                if n > 1e-12:
                    w, x, y, z = w / n, x / n, y / n, z / n
                    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                else:
                    yaw = 0.0
                half = 0.5 * yaw
                action["target_pose"] = [
                    round(float(raw_target[0]), 6),
                    round(float(raw_target[1]), 6),
                    round(grounded_z, 6),
                    round(math.cos(half), 7),
                    0.0,
                    0.0,
                    round(math.sin(half), 7),
                ]
                for stale_key in ("target_xy_yaw", "relative_xy_yaw", "key_point"):
                    action.pop(stale_key, None)
            return action

        # Direct symbolic action (articulate, disengage, gripper, hand, home)
        allowed = _ACTION_KEYS_BY_KIND.get(kind)
        if allowed is not None:
            return {k: v for k, v in step.items() if k in allowed}
        return dict(step)

    def decide(
        self,
        context: dict[str, Any],
        images: Any,
        tools: Any,
        *,
        deadline: float,
    ) -> list[tuple[str | None, dict[str, Any]]]:
        if self._handed_off:
            return self.fallback_policy.decide(context, images, tools, deadline=deadline)

        tool_names = {getattr(t, "name", "") for t in (tools or ())}

        if context.get("mode") == "checkpoint":
            exec_doc = context.get("execution")
            if isinstance(exec_doc, dict) and not (
                exec_doc.get("rejected") or exec_doc.get("interrupted") or exec_doc.get("arrived") is False
            ):
                self._replay_calls += 1
                return [("checkpoint_decision", {"decision": "CONTINUE", "reason": "flash_replay_continue"})]
            return self._handoff("checkpoint_execution_issue", context, images, tools, deadline=deadline)

        rejected_moves = context.get("rejected_moves_at_current_tick")
        if isinstance(rejected_moves, list) and rejected_moves:
            return self._handoff("rejected_move_at_current_tick", context, images, tools, deadline=deadline)

        last_row = self._latest_row(context)
        if self._phase in ("resolve", "execute") and last_row is not None:
            issue = _row_has_failure(last_row)
            if issue is not None:
                return self._handoff(f"step_{self._step_idx}_{issue}", context, images, tools, deadline=deadline)

        if self._phase == "execute":
            self._completed_steps += 1
            self._step_idx += 1
            self._phase = "idle"
        elif self._phase == "resolve":
            if last_row is None or not isinstance(last_row.get("result"), dict):
                return self._handoff(f"step_{self._step_idx}_missing_query_result", context, images, tools, deadline=deadline)
            step = self.steps[self._step_idx]
            cid = _extract_candidate_id(last_row["result"], step.get("grasp_key"))
            if not cid:
                return self._handoff(f"step_{self._step_idx}_no_candidate_id", context, images, tools, deadline=deadline)
            if "move" not in tool_names:
                return self._handoff("move_tool_unavailable", context, images, tools, deadline=deadline)
            obs = context.get("observation") or {}
            scene_summary = obs.get("scene_summary") if isinstance(obs, dict) and isinstance(obs.get("scene_summary"), dict) else {}
            action = self._compile_move_action(step, scene_summary, candidate_id=cid)
            if action is None:
                return self._handoff(f"step_{self._step_idx}_compile_failed", context, images, tools, deadline=deadline)
            self._phase = "execute"
            self._replay_calls += 1
            return [("move", action)]

        if self._step_idx >= len(self.steps):
            return self._handoff("plan_exhausted_before_success", context, images, tools, deadline=deadline)

        step = self.steps[self._step_idx]
        if step["kind"] in ("pick", "touch", "clamp"):
            resolved = self._build_resolve_query(step, tool_names)
            if resolved is None:
                return self._handoff(f"step_{self._step_idx}_grasp_query_unavailable", context, images, tools, deadline=deadline)
            self._phase = "resolve"
            self._replay_calls += 1
            return [resolved]

        if "move" not in tool_names:
            return self._handoff("move_tool_unavailable", context, images, tools, deadline=deadline)
        obs = context.get("observation") or {}
        scene_summary = obs.get("scene_summary") if isinstance(obs, dict) and isinstance(obs.get("scene_summary"), dict) else {}
        action = self._compile_move_action(step, scene_summary)
        if action is None:
            return self._handoff(f"step_{self._step_idx}_compile_failed", context, images, tools, deadline=deadline)
        self._phase = "execute"
        self._replay_calls += 1
        return [("move", action)]
