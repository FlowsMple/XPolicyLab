"""Deterministic offline policy for exercising the native rollout API."""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

from . import mock_usage


class MockNativePolicy:
    """Use the real RoboDojo tools and PhysX while replacing the network policy."""

    def __init__(self):
        self.calls = 0
        index = os.environ.get("WEDOJO_MOCK_GRASP_INDEX")
        self._grasp_index = int(index) if index is not None else None
        self._label = None
        self._tested = set()
        self._pages = set()
        self._geometry = None
        self._screened = False
        self._carry_attempted = False
        self._custom_checked = set()
        self._last_page = None
        self._stack_phase = "scene"
        self._stack_arm = None
        self._stack_labels = []
        self._stack_positions = {}
        self._stack_order = []
        self._stack_index = 0
        self._stack_current = None
        self._stack_tool_pose = None
        self._stack_grasp_pose = None
        self._stack_place_pose = None
        self._stack_rejections = 0
        self._stack_logged = False
        self._stack_probe_pose_sent = False

    @property
    def usage(self):
        return mock_usage(self.calls)

    @staticmethod
    def _result(context, tool):
        rows = [*context.get("recent_decisions", ()), *context.get("query_results", ())]
        for row in reversed(rows):
            if row.get("tool") != tool:
                continue
            result = row.get("result")
            if isinstance(result, dict):
                return result
            if isinstance(result, str):
                try:
                    parsed = json.loads(result)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict):
                    return parsed
        return None

    def _stack_context(self, context):
        """Return the current bowl poses and a reachable hand for the local demo."""
        scene = self._result(context, "inspect_scene") or {}
        labels = [name for name in ("bowl0", "bowl1", "bowl2") if name in scene]
        if not labels:
            labels = [name for name in scene if name.startswith("bowl")]
        if not self._stack_labels and labels:
            self._stack_labels = labels
            self._stack_positions = {
                name: scene[name].get("pose") for name in labels
                if isinstance(scene[name], dict) and isinstance(scene[name].get("pose"), list)
            }
            self._stack_order = [name for name in labels if name != labels[0]]
            self._stack_phase = "scene"
        arms = list((context.get("observation") or {}).get("tool_pose", {}))
        if self._stack_arm not in arms:
            requested = os.environ.get("WEDOJO_MOCK_ARM")
            if requested in arms:
                self._stack_arm = requested
            elif arms:
                center = np.mean([self._stack_positions[name][:3] for name in self._stack_labels], axis=0) \
                    if self._stack_positions else np.zeros(3)
                self._stack_arm = min(
                    arms,
                    key=lambda arm: float(np.linalg.norm(
                        np.asarray((context["observation"]["tool_pose"].get(arm) or [0, 0, 0])[:3]) - center
                    )),
                )
        if scene:
            for name in self._stack_labels:
                pose = scene.get(name, {}).get("pose") if isinstance(scene.get(name), dict) else None
                if isinstance(pose, list) and len(pose) == 7:
                    self._stack_positions[name] = pose
        return self._stack_positions, self._stack_arm

    @staticmethod
    def _last_rejected(context):
        for row in reversed(context.get("recent_decisions", ())):
            if row.get("tool") == "move":
                result = row.get("result")
                if isinstance(result, str):
                    try:
                        result = json.loads(result)
                    except (TypeError, ValueError):
                        result = None
                return isinstance(result, dict) and "rejected" in result
        return False

    def _stack_decide(self, context):
        if not self._stack_logged:
            self._stack_logged = True
            note = json.dumps({
                "tool_pose": (context.get("observation") or {}).get("tool_pose"),
                "robot": (context.get("observation") or {}).get("robot"),
            }, ensure_ascii=False)
            if os.environ.get("WEDOJO_MOCK_PROBE_ONLY") == "1":
                self._stack_phase = "probe_done"
            return [("update_memory", {"note": note})]
        if os.environ.get("WEDOJO_MOCK_IK_PROBE") == "1":
            observation = context.get("observation") or {}
            poses = observation.get("tool_pose") or {}
            arm = os.environ.get("WEDOJO_MOCK_ARM") or next(iter(poses), None)
            if not self._stack_probe_pose_sent and arm in poses:
                self._stack_probe_pose_sent = True
                return [("move", {"arm": arm, "kind": "pose", "pose": poses[arm]})]
            return [("end_attempt", {"outcome": "blocked", "reason": "ik_probe_complete"})]
        if self._stack_phase == "probe_done":
            return [("end_attempt", {"outcome": "blocked", "reason": "probe_complete"})]
        if not self._stack_labels and self._result(context, "inspect_scene") is None:
            self._stack_phase = "await_scene"
            return [("inspect_scene", {})]
        positions, arm = self._stack_context(context)
        if not arm or len(self._stack_labels) < 3:
            return [("end_attempt", {"outcome": "blocked", "reason": "stack_scene_unavailable"})]
        observation = context.get("observation") or {}
        current_tool = (observation.get("tool_pose") or {}).get(arm)
        if not isinstance(current_tool, list) or len(current_tool) != 7:
            return [("end_attempt", {"outcome": "blocked", "reason": "hand_pose_unavailable"})]
        if self._last_rejected(context):
            self._stack_rejections += 1
            if self._stack_rejections > 2:
                return [("end_attempt", {"outcome": "blocked", "reason": "hand_motion_rejected"})]
        else:
            self._stack_rejections = 0

        if self._stack_phase == "scene":
            self._stack_phase = "geometry"
            return [("inspect_geometry", {"label": name, "include_collision_bounds": True})
                    for name in self._stack_labels]
        if self._stack_phase == "geometry":
            self._stack_phase = "open"
            return [("move", {"arm": arm, "kind": "gripper", "opening": 1.0})]
        if self._stack_index >= len(self._stack_order):
            self._stack_phase = "home"
        if self._stack_phase == "home":
            self._stack_phase = "done"
            return [("move", {"arm": arm, "kind": "home"})]
        if self._stack_phase == "done":
            return [("end_attempt", {"outcome": "completed", "reason": "stack sequence submitted"})]

        target, base = self._stack_order[self._stack_index], self._stack_labels[0]
        target_pose, base_pose = positions.get(target), positions.get(base)
        if not isinstance(target_pose, list) or not isinstance(base_pose, list):
            return [("end_attempt", {"outcome": "blocked", "reason": "bowl_pose_unavailable"})]
        if self._stack_current != target:
            self._stack_current = target
            candidate_poses = observation.get("tool_pose") or {}
            if candidate_poses:
                self._stack_arm = min(
                    candidate_poses,
                    key=lambda name: float(np.linalg.norm(
                        np.asarray(candidate_poses[name][:3]) - np.asarray(target_pose[:3])
                    )),
                )
                arm = self._stack_arm
                current_tool = candidate_poses[arm]
            self._stack_tool_pose = list(current_tool)
            wrist_target = [target_pose[0], target_pose[1] - 0.30, target_pose[2]]
            self._stack_grasp_pose = [*wrist_target, *current_tool[3:]]
            stack_height = 0.10 * (self._stack_index + 1)
            place_wrist = [base_pose[0], base_pose[1] - 0.30, base_pose[2] + stack_height]
            self._stack_place_pose = [*place_wrist, *current_tool[3:]]

        if self._stack_phase == "open":
            self._stack_phase = "approach"
            return [("move", {"arm": arm, "kind": "gripper", "opening": 1.0})]
        if self._stack_phase == "approach":
            self._stack_phase = "grasp"
            return [("move", {"arm": arm, "kind": "pose", "pose": self._stack_grasp_pose})]
        if self._stack_phase == "grasp":
            self._stack_phase = "lift"
            return [("move", {"arm": arm, "kind": "gripper", "opening": 0.0})]
        if self._stack_phase == "lift":
            self._stack_phase = "place"
            lift_wrist = [target_pose[0], target_pose[1] - 0.30, target_pose[2] + 0.18]
            return [("move", {"arm": arm, "kind": "pose", "pose": [*lift_wrist, *current_tool[3:]]})]
        if self._stack_phase == "place":
            self._stack_phase = "release"
            return [("move", {"arm": arm, "kind": "pose", "pose": self._stack_place_pose})]
        if self._stack_phase == "release":
            self._stack_phase = "retreat"
            return [("move", {"arm": arm, "kind": "gripper", "opening": 1.0})]
        if self._stack_phase == "retreat":
            self._stack_phase = "refresh"
            retreat_wrist = [base_pose[0], base_pose[1] - 0.30, base_pose[2] + 0.28]
            return [("move", {"arm": arm, "kind": "pose", "pose": [*retreat_wrist, *current_tool[3:]]})]
        if self._stack_phase == "refresh":
            self._stack_index += 1
            self._stack_current = None
            self._stack_phase = "scene"
            return [("inspect_scene", {})]
        return [("end_attempt", {"outcome": "blocked", "reason": "stack_state_invalid"})]

    def decide(self, context, images, tools, *, deadline):
        del images, deadline
        self.calls += 1
        if "stack the three bowls" in str(context.get("task", "")).lower():
            return self._stack_decide(context)
        available = {tool.name for tool in tools}
        state = context["observation"]
        tick = state["native_tick"]
        if self._label is None:
            if not {"inspect_scene", "inspect_geometry"} <= available:
                return [("end_attempt", {"outcome": "blocked", "reason": "asset inspection tools unavailable"})]
            scene = self._result(context, "inspect_scene")
            if scene is None:
                return [("inspect_scene", {})]
            rigid = [name for name, item in scene.items() if isinstance(item, dict) and item.get("kind") == "rigid"]
            if "target" in rigid:
                self._label = "target"
            elif len(rigid) == 1:
                self._label = rigid[0]
            else:
                return [("end_attempt", {"outcome": "blocked", "reason": "no unambiguous rigid target"})]
            self._target_xyz = np.array(scene[self._label]["pose"][:3])
            return [("inspect_geometry", {"label": self._label, "include_collision_bounds": True})]

        label = self._label
        arms = list(state["tool_pose"])
        requested = os.environ.get("WEDOJO_MOCK_ARM")
        arms = ([requested] if requested in arms else
                sorted(arms, key=lambda arm: np.linalg.norm(state["tool_pose"][arm][:3] - self._target_xyz)))
        if self._geometry is None:
            self._geometry = self._result(context, "inspect_geometry") or {}
        colliders = self._geometry.get("collision_bounds", [])
        if not self._screened and colliders and "assess_grasp" in available:
            self._screened = True
            box = max(colliders, key=lambda row: np.prod(row["dims_m"]))
            rotation = Rotation.from_quat(box["pose"][3:], scalar_first=True).as_matrix()
            axis = int(np.argmin(box["dims_m"][:2]))
            return [("assess_grasp", {"arm": arms[0], "label": label, "frame": "env",
                                      "point_m": box["pose"][:3], "tool_axis": (-rotation[:, 2]).tolist(),
                                      "jaw_axis": rotation[:, axis].tolist(), "check_path": False})]

        progress = context.get("physical_progress", {}).get("objects", {}).get(label, {})
        for arm, evidence in progress.get("arms", {}).items():
            if evidence.get("independent_lift", {}).get("status") == "confirmed":
                if context.get("evaluator_bound"):
                    if not self._carry_attempted and "pick up" in context["task"].lower():
                        self._carry_attempted = True
                        pose = list(state["tool_pose"][arm])
                        pose[2] += .06
                        return [("move", {"arm": arm, "kind": "pose", "pose": pose, "carry_label": label})]
                    return [("end_attempt", {"outcome": "blocked", "reason": "test lift confirmed, native goal pending"})]
                return [("end_attempt", {"outcome": "completed", "reason": f"measured independent lift with {arm}"})]
        annotated = "propose_grasp" in available
        latest = self._result(context, "propose_grasp" if annotated else "assess_grasp") or {}
        flipped = os.environ.get("WEDOJO_MOCK_GRASP_FLIPPED")
        if latest.get("native_tick") == tick:
            candidates = latest.get("candidates", [])
            if not annotated and latest.get("candidate"):
                candidates = [latest["candidate"]]
            for candidate in candidates:
                key = candidate["grasp_key"]
                if key in self._tested or (self._grasp_index is not None
                                           and candidate.get("annotation_index") != self._grasp_index):
                    continue
                if flipped is not None and str(candidate.get("flipped")).lower() != flipped.lower():
                    continue
                self._tested.add(key)
                return [("move", {"arm": key.split("/", 1)[0], "kind": "pick",
                                  "candidate_id": candidate["candidate_id"]})]
        for arm in arms:
            if not annotated:
                if ("assess_grasp" not in available or self._grasp_index is not None
                        or (tick, arm) in self._custom_checked or not self._geometry.get("bounds")):
                    continue
                self._custom_checked.add((tick, arm))
                points = np.asarray(self._geometry["bounds"]) * self._geometry.get("scale", 1.)
                jaw = np.eye(3)[np.argmin(np.ptp(points, axis=0)[:2])]
                return [("assess_grasp", {"arm": arm, "label": label, "frame": "object",
                                         "point_m": ((points.min(0) + points.max(0)) / 2).tolist(),
                                         "jaw_axis": jaw.tolist(), "tool_axis": [0., 0., -1.], "check_path": True})]
            page = (tick, arm, 0)
            if page in self._pages and self._last_page == (tick, arm):
                next_offset = latest.get("next_offset")
                if isinstance(next_offset, int):
                    page = (tick, arm, next_offset)
            if page not in self._pages:
                self._last_page = (tick, arm)
                self._pages.add(page)
                opening = state.get("measured_gripper_opening_normalized", {}).get(arm, 1.)
                if opening < .85:
                    return [("move", {"kind": "gripper", "opening": 1., "arm": arm})]
                return [("propose_grasp", {"label": label, "arm": arm, "offset": page[2]})]
        return [("end_attempt", {"outcome": "blocked", "reason": "no untried feasible grasp proposal"})]


MockNativeQwen = MockNativePolicy
