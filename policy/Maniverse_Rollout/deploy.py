"""Environment-side XPolicyLab deploy bridge for unmodified Maniverse_Eval.

Runs the decoupled Maniverse_Rollout harness against an unmodified ``EvalEnv``
(``TASK_ENV``) while delegating LLM/Agent decisions over WebSocket to the
XPolicyLab policy server (``model.py``).

- In ``EVAL_ENV_TYPE=debug`` (or ``harness_mode=passthrough``), falls back to
  the standard ``update_obs`` -> ``get_action`` -> ``take_action`` loop so
  XPolicyLab's debug smoke test passes cleanly with zero simulator objects.
- In simulator evaluation, adapts ``TASK_ENV`` to the harness ``Environment``
  protocol, exposing every read/privileged tool supported by the live
  ``TASK_ENV`` instance (and gracefully omitting tools whose pre-boot hooks
  were not enabled in ``Maniverse_Eval``).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import uuid

import numpy as np

from XPolicyLab.utils.process_data import decode_image_bit, encode_image_bit

from .harness.config import POLICY_DIR, validate as validate_job
from .harness.contracts import (
    EnvironmentSpec,
    Feedback,
    Image,
    Observation,
    RejectedAction,
    StepResult,
    Tool,
    ToolResult,
)
from .harness.policies.remote import RemoteWSPolicy
from .harness.runner import run_episode


def _plain(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _rgb_to_jpeg_bytes(raw_color: Any) -> bytes:
    if isinstance(raw_color, (bytes, bytearray, memoryview)):
        rgb = decode_image_bit(bytes(raw_color))
    else:
        rgb = np.asarray(raw_color)
    return bytes(encode_image_bit(rgb))


class EvalEnvHarnessAdapter:
    """Adapt an already-initialized unmodified ``EvalEnv`` (``TASK_ENV``) to ``Environment``."""

    supports_tick_scoped_query_results = True
    capabilities = ("inspect_scene", "inspect_geometry", "crop_image")

    def __init__(self, task_env: Any, *, action_type: str = "joint") -> None:
        self.task_env = task_env
        self.action_type = action_type
        self.requested: set[str] = set()
        self._last_obs: dict[str, Any] | None = None
        self._last_images: dict[str, np.ndarray] = {}
        self._ticks = 0
        self._arms: dict[str, Any] = {}
        manager = getattr(task_env, "robot_manager", None)
        for robot in getattr(manager, "robot_list", ()) or ():
            if getattr(robot, "type", "target") == "target":
                self._arms[str(robot.arm_name)] = robot

    def configure_tools(self, requested_tools: Any) -> None:
        self.requested = set(requested_tools)

    def reset(self, seed: int, *, deadline: float, instruction: str | None = None) -> Feedback:
        del seed, deadline, instruction
        # EvalEnv already reset the episode before calling eval_one_episode().
        self._ticks = 0
        self._last_obs = self.task_env.get_obs()
        return Feedback()

    def _layout_inventory(self) -> dict[str, dict[str, Any]]:
        scene_mgr = getattr(self.task_env, "scene_manager", None)
        layout = getattr(scene_mgr, "layout_manager", None)
        if layout is None or not hasattr(layout, "MAP"):
            return {}
        inventory = getattr(layout, "inst_type", [{}])[0] or {}
        items: dict[str, dict[str, Any]] = {}
        for values in layout.MAP.values():
            for row in values[0][0]:
                inst_name = row.get("inst_name")
                label = row.get("label") or inst_name
                if not inst_name or not label:
                    continue
                kind = inventory.get(inst_name, "unknown")
                entry: dict[str, Any] = {"instance": inst_name, "kind": kind}
                try:
                    pos, quat = layout.get_object_pose(0, inst_name=inst_name, relative=True)
                    entry["pose"] = [*_plain(pos), *_plain(quat)]
                except Exception:
                    pass
                items[str(label)] = entry
        return items

    def describe(self, requested_tools: Any) -> EnvironmentSpec:
        req = set(requested_tools)
        obs = self._last_obs or self.task_env.get_obs()
        self._last_obs = obs
        instruction = str(obs.get("instruction") or getattr(self.task_env, "task_name", "") or "Complete the task.")
        cameras = list((obs.get("vision") or {}).keys())
        arms = list(self._arms.keys()) or ["left_arm", "right_arm"]
        pose_schema = {"type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "number"}}
        action_tool = Tool(
            "move",
            "Command one robot arm pose (world/env XYZ+WXYZ), joint vector, gripper opening [0,1], or home.",
            {
                "type": "object",
                "properties": {
                    "arm": {"enum": arms},
                    "kind": {"enum": ["pose", "joint", "gripper"]},
                    "pose": pose_schema,
                    "joints": {"type": "array", "minItems": 1, "items": {"type": "number"}},
                    "opening": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["arm", "kind"],
                "additionalProperties": False,
            },
        )
        read_tools: list[Tool] = []
        items = self._layout_inventory()
        if "inspect_scene" in req and items:
            read_tools.append(
                Tool(
                    "inspect_scene",
                    "List active scene object labels, kinds, and env-local poses.",
                    {"type": "object", "properties": {}, "additionalProperties": False},
                )
            )
        if "inspect_geometry" in req and items:
            read_tools.append(
                Tool(
                    "inspect_geometry",
                    "Read pose and joint state for a named scene object.",
                    {
                        "type": "object",
                        "properties": {"label": {"enum": sorted(items)}},
                        "required": ["label"],
                        "additionalProperties": False,
                    },
                )
            )
        if "crop_image" in req and cameras:
            read_tools.append(
                Tool(
                    "crop_image",
                    "Crop a rectangular pixel region [left, top, right, bottom] from the latest camera image.",
                    {
                        "type": "object",
                        "properties": {
                            "camera": {"enum": cameras},
                            "box": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer", "minimum": 0}},
                        },
                        "required": ["camera", "box"],
                        "additionalProperties": False,
                    },
                )
            )
        return EnvironmentSpec(
            instruction=instruction,
            native_instruction=instruction,
            evaluator_bound=True,
            observation={
                "cameras": cameras,
                "arms": arms,
                "pose_frame": "env_local_xyz_wxyz",
                "eval_host": "Maniverse_Eval",
            },
            action=action_tool,
            read_tools=tuple(read_tools),
        )

    def observe(self) -> Observation:
        obs = self._last_obs if self._last_obs is not None else self.task_env.get_obs()
        self._last_obs = obs
        images: list[Image] = []
        self._last_images.clear()
        for cam, payload in (obs.get("vision") or {}).items():
            if not isinstance(payload, dict) or "color" not in payload:
                continue
            raw_color = payload["color"]
            rgb = decode_image_bit(bytes(raw_color)) if isinstance(raw_color, (bytes, bytearray, memoryview)) else np.asarray(raw_color)
            self._last_images[str(cam)] = rgb
            images.append(Image(str(cam), _rgb_to_jpeg_bytes(rgb)))
        state = {
            "native_tick": self._ticks,
            "robot": _plain(obs.get("state") or {}),
        }
        return Observation(state=state, images=tuple(images))

    def query(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | ToolResult:
        if name == "inspect_scene":
            return {"native_tick": self._ticks, **self._layout_inventory()}
        if name == "inspect_geometry":
            items = self._layout_inventory()
            label = str(arguments["label"])
            if label not in items:
                raise RejectedAction("unknown_object_label", label=label)
            entry = dict(items[label])
            entry["native_tick"] = self._ticks
            scene_mgr = getattr(self.task_env, "scene_manager", None)
            layout = getattr(scene_mgr, "layout_manager", None)
            if layout is not None and entry.get("kind") == "articulation":
                try:
                    inst = layout.find_instance(0, entry["instance"])
                    entry["joints"] = _plain(inst.get_all_joints_info())
                except Exception:
                    pass
            return entry
        if name == "crop_image":
            cam = str(arguments["camera"])
            if cam not in self._last_images:
                raise RejectedAction("unknown_camera", camera=cam)
            rgb = self._last_images[cam]
            h, w = rgb.shape[:2]
            x0, y0, x1, y1 = (int(v) for v in arguments["box"])
            x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
            y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
            if x1 <= x0 or y1 <= y0:
                raise RejectedAction("empty_crop_box", box=[x0, y0, x1, y1], image_size=[w, h])
            crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            return ToolResult(
                {"native_tick": self._ticks, "camera": cam, "box": [x0, y0, x1, y1], "image_size": [w, h]},
                (Image(f"{cam}_crop", _rgb_to_jpeg_bytes(crop)),),
            )
        raise RejectedAction("unsupported_tool", tool=name)

    def _current_action_template(self) -> dict[str, np.ndarray]:
        obs = self._last_obs or self.task_env.get_obs()
        state = obs.get("state") or {}
        manager = self.task_env.robot_manager
        action: dict[str, np.ndarray] = {}
        for robot in manager.robot_list:
            if getattr(robot, "type", "target") != "target":
                continue
            arm_key = manager.process_name(robot.arm_name)
            ee_key = manager.process_name(robot.gripper_name)
            if self.action_type == "ee":
                pose_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                if pose_key in state:
                    action[pose_key] = np.asarray(state[pose_key], dtype=np.float32).copy()
            elif arm_key in state:
                action[arm_key] = np.asarray(state[arm_key], dtype=np.float32).copy()
            if ee_key in state:
                action[ee_key] = np.asarray(state[ee_key], dtype=np.float32).copy()
        return action

    def step(self, action: dict[str, Any], *, max_ticks: int, deadline: float) -> StepResult:
        del max_ticks, deadline
        if self.task_env.is_episode_end():
            return StepResult(0, self._feedback(), {"arrived": False, "interrupted": "episode_ended"})
        arm_name = str(action["arm"])
        kind = str(action["kind"])
        manager = self.task_env.robot_manager
        robot = self._arms.get(arm_name)
        if robot is None:
            raise RejectedAction("unknown_arm", arm=arm_name)

        cmd_seq: list[dict[str, np.ndarray]] = []
        base_cmd = self._current_action_template()
        arm_key = manager.process_name(robot.arm_name)
        ee_key = manager.process_name(robot.gripper_name)

        if kind == "gripper":
            if "opening" not in action:
                raise RejectedAction("missing_opening")
            cmd = copy.deepcopy(base_cmd)
            opening = float(np.clip(action["opening"], 0.0, 1.0))
            dim = int(np.asarray(base_cmd.get(ee_key, [opening])).size)
            cmd[ee_key] = np.full((dim,), opening, dtype=np.float32)
            cmd_seq = [cmd]
        elif kind == "joint":
            joints = action.get("joints")
            if not isinstance(joints, list) or not joints:
                raise RejectedAction("missing_joints")
            cmd = copy.deepcopy(base_cmd)
            cmd[arm_key] = np.asarray(joints, dtype=np.float32)
            cmd_seq = [cmd]
        elif kind == "pose":
            pose = action.get("pose")
            if not isinstance(pose, list) or len(pose) != 7:
                raise RejectedAction("invalid_pose")
            if self.action_type == "ee":
                pose_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                cmd = copy.deepcopy(base_cmd)
                cmd[pose_key] = np.asarray(pose, dtype=np.float32)
                cmd_seq = [cmd]
            else:
                planner = getattr(manager, "planner", {}).get(robot.robot_name)
                if planner is None:
                    raise RejectedAction("planner_unavailable", arm=arm_name)
                current = manager.get_joint(robot, env_idx_list=[0])[0]
                plan = planner.plan_path(
                    current,
                    np.asarray(pose, dtype=np.float64),
                    real_robot_pose=copy.deepcopy(robot.entity_origin_pose),
                )
                if not isinstance(plan, dict) or plan.get("status") != "Success" or plan.get("position") is None:
                    raise RejectedAction("planning_failed", arm=arm_name, status=plan.get("status") if isinstance(plan, dict) else None)
                traj = np.asarray(plan["position"], dtype=np.float32)
                if traj.ndim == 1:
                    traj = traj[None, :]
                for waypoint in traj:
                    cmd = copy.deepcopy(base_cmd)
                    cmd[arm_key] = waypoint.copy()
                    cmd_seq.append(cmd)
        else:
            raise RejectedAction("unsupported_action_kind", kind=kind)

        applied = 0
        for cmd in cmd_seq:
            self.task_env.take_action(cmd)
            applied += 1
            self._ticks += 1
            if self.task_env.is_episode_end():
                break
        self._last_obs = self.task_env.get_obs()
        return StepResult(applied, self._feedback(), {"arrived": True, "applied_steps": applied})

    def _feedback(self) -> Feedback:
        ended = bool(self.task_env.is_episode_end())
        success = None
        if ended:
            try:
                reward = float(self.task_env.reward_manager.get_reward()[0])
                success = reward > 0.999
            except Exception:
                success = None
        return Feedback(
            terminated=ended and bool(success),
            truncated=ended and not bool(success),
            success=success,
            reason="native_task_success" if success else ("episode_ended" if ended else "in_progress"),
        )

    def finish(self) -> dict[str, Any]:
        return {"complete": True, "native_ticks": self._ticks, "host": "Maniverse_Eval"}

    def close(self) -> None:
        # Never close EvalEnv; Maniverse_Eval owns its lifecycle across seeds.
        return None


def _passthrough_eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            for action_idx, action in enumerate(actions):
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                    break
                model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
    finally:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Run one episode in unmodified Maniverse_Eval using the decoupled harness over WS."""
    deploy_cfg = getattr(TASK_ENV, "deploy_cfg", None) or {}
    mode = str(deploy_cfg.get("harness_mode") or os.environ.get("MANIVERSE_ROLLOUT_HARNESS_MODE", "auto")).lower()
    if os.environ.get("EVAL_ENV_TYPE") == "debug" or mode == "passthrough":
        _passthrough_eval_one_episode(TASK_ENV, model_client)
        return

    model_client.call(func_name="reset")
    action_type = str(deploy_cfg.get("action_type") or "joint")
    wall_seconds = int(deploy_cfg.get("wall_seconds") or 3600)
    privileged_cfg = deploy_cfg.get("privileged")
    if privileged_cfg is None:
        privileged_cfg = {"default": True, "overrides": {}}
    elif isinstance(privileged_cfg, dict) and "default" not in privileged_cfg:
        privileged_cfg = {"default": True, **privileged_cfg}
    job = validate_job({
        "adapter": "XPolicyLab.policy.Maniverse_Rollout.deploy:EvalEnvHarnessAdapter",
        "resource": "process",
        "seed": int(getattr(TASK_ENV, "eval_seed", 0) or 0),
        "max_ticks": int(deploy_cfg.get("max_ticks") or getattr(TASK_ENV, "step_lim", 8000) or 8000),
        "max_api_calls": int(deploy_cfg.get("max_api_calls") or 96),
        "wall_seconds": wall_seconds,
        "request_seconds": int(deploy_cfg.get("request_seconds") or 240),
        "skills_directory": str(POLICY_DIR / "skills"),
        "privileged": privileged_cfg,
    })
    env = EvalEnvHarnessAdapter(TASK_ENV, action_type=action_type)
    policy = RemoteWSPolicy(model_client, job=job, request_seconds=job["request_seconds"])
    run_root = deploy_cfg.get("run_root") or os.environ.get("MANIVERSE_ROLLOUT_RUN_ROOT")
    tmp_dir: tempfile.TemporaryDirectory | None = None
    if run_root:
        out_dir = Path(run_root).expanduser().resolve() / f"eval_{uuid.uuid4().hex[:12]}"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_dir = tempfile.TemporaryDirectory(prefix="maniverse-rollout-eval-")
        out_dir = Path(tmp_dir.name)
    try:
        run_episode(env, policy, job, out_dir, deadline=time.monotonic() + wall_seconds)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    if int(getattr(TASK_ENV, "num_envs", 1) or 1) != 1:
        raise ValueError("Maniverse_Rollout supports one environment per policy server (set eval_batch=false)")
    eval_one_episode(TASK_ENV, model_client)
