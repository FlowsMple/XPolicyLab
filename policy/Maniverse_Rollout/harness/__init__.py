"""Simulator-free autonomous rollout harness living in XPolicyLab."""
from __future__ import annotations

import importlib

_EXPORTS = {
    "sha256": ".artifacts",
    "write_json": ".artifacts",
    "Environment": ".contracts",
    "EnvironmentSpec": ".contracts",
    "Feedback": ".contracts",
    "Image": ".contracts",
    "Observation": ".contracts",
    "RejectedAction": ".contracts",
    "RetryablePolicyError": ".contracts",
    "RolloutLimit": ".contracts",
    "StepResult": ".contracts",
    "Tool": ".contracts",
    "ToolResult": ".contracts",
    "check_running": ".contracts",
    "is_stopped": ".contracts",
    "Policy": ".policies",
    "USAGE_FIELDS": ".policies",
    "build_policy": ".policies",
    "compatible_tool_definition": ".policies",
    "load_api_key": ".policies",
    "mock_usage": ".policies",
    "normalize_tool_schema": ".policies",
    "normalize_usage": ".policies",
    "recover_usage": ".policies",
    "register_mock_factory": ".policies",
    "register_policy_provider": ".policies",
    "Episode": ".runner",
    "capability_request": ".runner",
    "decide": ".runner",
    "prepare_interface": ".runner",
    "run_episode": ".runner",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
