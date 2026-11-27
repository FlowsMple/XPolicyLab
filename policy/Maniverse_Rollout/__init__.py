"""Maniverse_Rollout decoupled Agent Harness packaged as an XPolicyLab policy."""
from __future__ import annotations

import importlib

_EXPORTS = {
    "Environment": ".harness.contracts",
    "EnvironmentSpec": ".harness.contracts",
    "Feedback": ".harness.contracts",
    "Image": ".harness.contracts",
    "Observation": ".harness.contracts",
    "RejectedAction": ".harness.contracts",
    "RetryablePolicyError": ".harness.contracts",
    "RolloutLimit": ".harness.contracts",
    "StepResult": ".harness.contracts",
    "Tool": ".harness.contracts",
    "ToolResult": ".harness.contracts",
    "Policy": ".harness.policies",
    "build_policy": ".harness.policies",
    "Episode": ".harness.runner",
    "run_episode": ".harness.runner",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
