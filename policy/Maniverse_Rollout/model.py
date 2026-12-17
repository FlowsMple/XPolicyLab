"""XPolicyLab PolicyServer model hosting the decoupled Maniverse_Rollout harness policy.

Supports:
1. Standard XPolicyLab ``ModelTemplate`` contract (including ``EVAL_ENV_TYPE=debug``
   closed-loop verification with RGB image validation and action-dim alignment).
2. Custom WS RPC methods (``start_harness_session``, ``harness_decide``,
   ``harness_usage``, ``end_harness_session``) so an Environment/Tool Host
   (e.g. ``deploy.py`` in unmodified ``Maniverse_Eval`` or ``wedojo`` rollout)
   can drive all privileged simulation tools in-process while keeping LLM/Agent
   policy credentials, dependencies, and sessions isolated on the policy server.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import uuid

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_batch_size, get_robot_action_dim_info

from .harness.config import POLICY_DIR, ROOT as _DEFAULT_WORKSPACE_ROOT, XPOLICYLAB_ROOT, validate as validate_job
from .harness.contracts import Image, RetryablePolicyError, RolloutLimit, Tool
from .harness.policies import USAGE_FIELDS, build_policy


def _read_wedojo_link() -> dict[str, Any]:
    link_file = POLICY_DIR / "wedojo_link.json"
    if not link_file.is_file():
        return {}
    try:
        data = json.loads(link_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _default_key_file() -> Path | None:
    env_key = os.environ.get("WEDOJO_KEY_FILE")
    if env_key and env_key.strip():
        candidate = Path(env_key).expanduser().resolve()
        if candidate.is_file():
            return candidate
    link = _read_wedojo_link()
    linked_key = link.get("key_file")
    if isinstance(linked_key, str) and linked_key.strip():
        candidate = Path(linked_key).expanduser().resolve()
        if candidate.is_file():
            return candidate
    for base in (_DEFAULT_WORKSPACE_ROOT.parent, XPOLICYLAB_ROOT.parent):
        candidate = base / "api_key.json"
        if candidate.is_file():
            return candidate
    return None


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.action_type = str(model_cfg.get("action_type") or "joint")
        self.env_cfg_type = str(model_cfg.get("env_cfg_type") or "arx_x5")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        self.debug = os.environ.get("EVAL_ENV_TYPE") == "debug"

        self._obs: dict[str, Any] | None = None
        self._harness_policy: Any = None
        self._session_dir: Path | None = None
        self._session_tmp: tempfile.TemporaryDirectory | None = None

    def _close_harness_policy(self) -> None:
        policy = self._harness_policy
        self._harness_policy = None
        if policy is not None:
            close_fn = getattr(policy, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if self._session_tmp is not None:
            try:
                self._session_tmp.cleanup()
            except Exception:
                pass
            self._session_tmp = None
        self._session_dir = None

    def reset(self):
        self._obs = None
        self._close_harness_policy()

    def on_trial_end(self, result=None):
        del result
        self.reset()

    def update_obs(self, obs):
        if isinstance(obs, dict) and isinstance(obs.get("vision"), dict):
            for camera in obs["vision"].values():
                if isinstance(camera, dict) and "color" in camera:
                    arr = np.asarray(camera["color"])
                    if arr.ndim != 3 or arr.shape[-1] != 3:
                        raise ValueError("Expected decoded HxWx3 RGB images from PolicyServer")
        self._obs = obs

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Maniverse_Rollout supports one environment per policy server (set eval_batch=false)")
        self.update_obs(obs_list[0])

    def get_action(self):
        arm_dims = self.robot_action_dim_info["arm_dim"]
        ee_dims = self.robot_action_dim_info["ee_dim"]
        num_arms = len(arm_dims)
        if num_arms == 1:
            arm_keys = ["arm_joint_state"] if self.action_type == "joint" else ["ee_pose"]
            ee_keys = ["ee_joint_state"]
        elif num_arms == 2:
            arm_keys = (
                ["left_arm_joint_state", "right_arm_joint_state"]
                if self.action_type == "joint"
                else ["left_ee_pose", "right_ee_pose"]
            )
            ee_keys = ["left_ee_joint_state", "right_ee_joint_state"]
        else:
            raise NotImplementedError(f"Unsupported number of arms: {num_arms}")

        state = self._obs.get("state", {}) if isinstance(self._obs, dict) else {}
        action_dict: dict[str, np.ndarray] = {}
        for idx, (arm_key, ee_key) in enumerate(zip(arm_keys, ee_keys)):
            if self.action_type == "joint":
                raw = state.get(arm_key)
                if raw is not None and np.asarray(raw).size == arm_dims[idx]:
                    action_dict[arm_key] = np.asarray(raw, dtype=np.float32).reshape(arm_dims[idx]).copy()
                else:
                    action_dict[arm_key] = np.zeros(arm_dims[idx], dtype=np.float32)
            else:
                raw = state.get(arm_key)
                if raw is not None and np.asarray(raw).size == 7:
                    action_dict[arm_key] = np.asarray(raw, dtype=np.float32).reshape(7).copy()
                else:
                    action_dict[arm_key] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            raw_ee = state.get(ee_key)
            if raw_ee is not None and np.asarray(raw_ee).size == ee_dims[idx]:
                action_dict[ee_key] = np.asarray(raw_ee, dtype=np.float32).reshape(ee_dims[idx]).copy()
            else:
                action_dict[ee_key] = np.zeros(ee_dims[idx], dtype=np.float32)
        return [action_dict]

    def get_action_batch(self, env_idx_list=None):
        count = len(env_idx_list) if env_idx_list is not None else 1
        return [self.get_action() for _ in range(count)]

    # --- Decoupled Harness RPC methods (invoked via WS CALL from Environment Host) ---

    def _build_session_job(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = self.model_cfg
        raw: dict[str, Any] = {
            "provider": cfg.get("provider", "qwen"),
            "model": cfg.get("model", "qwen4-max"),
            "base_url": cfg.get("base_url"),
            "api_key_env": cfg.get("api_key_env"),
            "agy_bin": cfg.get("agy_bin", "agy"),
            "agy_sandbox": bool(cfg.get("agy_sandbox", True)),
            "agy_effort": cfg.get("agy_effort"),
            "agy_persistent": bool(cfg.get("agy_persistent", True)),
            "agy_checkpoint_mode": cfg.get("agy_checkpoint_mode", "inline"),
            "agy_fast_sync": bool(cfg.get("agy_fast_sync", False)),
            "prompt_caching": cfg.get("prompt_caching", True),
            "memory": bool(cfg.get("memory", True)),
            "mock_policy": bool(cfg.get("mock_policy", False) or cfg.get("mock_qwen", False)),
            "max_ticks": int(cfg.get("max_ticks", 8000)),
            "max_api_calls": int(cfg.get("max_api_calls", 96)),
            "max_reported_tokens": int(cfg.get("max_reported_tokens", 12000000)),
            "max_output_tokens": int(cfg.get("max_output_tokens", 49152)),
            "request_seconds": int(cfg.get("request_seconds", 240)),
            "wall_seconds": int(cfg.get("wall_seconds", 3600)),
            "api_retries": int(cfg.get("api_retries", 2)),
            "skills_directory": cfg.get("skills_directory") or str(POLICY_DIR / "skills"),
            "privileged": (
                cfg.get("privileged")
                if cfg.get("privileged") is not None
                else {"default": True, "overrides": {}}
            ),
        }
        if isinstance(overrides, dict):
            if overrides.get("tools") and "privileged" not in overrides:
                raw["privileged"] = None
            for key, value in overrides.items():
                if key in raw and value is not None:
                    raw[key] = value
                elif key in ("instruction", "seed", "privileged", "tools", "adapter", "resource", "options"):
                    raw[key] = value
        return validate_job(raw)

    def start_harness_session(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self._close_harness_policy()
        overrides = payload.get("job") if isinstance(payload, dict) else None
        job = self._build_session_job(overrides)
        run_root = self.model_cfg.get("run_root") or os.environ.get("MANIVERSE_ROLLOUT_RUN_ROOT")
        if run_root:
            session_dir = Path(run_root).expanduser().resolve() / f"session_{uuid.uuid4().hex[:12]}"
            session_dir.mkdir(parents=True, exist_ok=True)
            self._session_dir = session_dir
        else:
            self._session_tmp = tempfile.TemporaryDirectory(prefix="maniverse-rollout-policy-")
            self._session_dir = Path(self._session_tmp.name)
        key_file_raw = self.model_cfg.get("key_file")
        key_file = Path(key_file_raw).expanduser().resolve() if key_file_raw else _default_key_file()
        self._harness_policy = build_policy(job, self._session_dir, key_file)
        return {"ok": True, "session_dir": str(self._session_dir), "usage": self.harness_usage()}

    def harness_usage(self) -> dict[str, Any]:
        if self._harness_policy is None:
            return {
                "api_calls": 0,
                "tokens": dict.fromkeys(USAGE_FIELDS, 0),
                "reported_tokens": 0,
                "unknown_usage_calls": 0,
            }
        return self._harness_policy.usage

    def harness_decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._harness_policy is None:
            self.start_harness_session(payload)
        assert self._harness_policy is not None
        context = payload.get("context") or {}
        images = tuple(
            Image(str(item["name"]), base64.b64decode(item["jpeg_b64"]))
            for item in (payload.get("images") or ())
            if isinstance(item, dict) and "name" in item and "jpeg_b64" in item
        )
        tools = tuple(
            Tool(str(item["name"]), str(item.get("description", "")), dict(item["schema"]))
            for item in (payload.get("tools") or ())
            if isinstance(item, dict) and "name" in item and isinstance(item.get("schema"), dict)
        )
        timeout_s = float(payload.get("timeout_seconds") or self.model_cfg.get("request_seconds", 240))
        deadline = time.monotonic() + max(1.0, timeout_s)
        try:
            calls = self._harness_policy.decide(context, images, tools, deadline=deadline)
        except RetryablePolicyError as exc:
            return {"error_kind": "retryable", "error": str(exc), "usage": self.harness_usage()}
        except RolloutLimit as exc:
            return {"error_kind": "limit", "error": str(exc), "usage": self.harness_usage()}
        return {
            "calls": [[name, args] for name, args in calls],
            "usage": self.harness_usage(),
        }

    def end_harness_session(self) -> dict[str, Any]:
        usage = self.harness_usage()
        self._close_harness_policy()
        return {"ok": True, "usage": usage}
