"""The simulator-free environment boundary used by the autonomous rollout harness."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from functools import cached_property
import time
from typing import Any, Protocol


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict

    def definition(self):
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


@dataclass(frozen=True)
class Image:
    name: str
    jpeg: bytes

    @cached_property
    def base64_jpeg(self):
        return base64.b64encode(self.jpeg).decode("ascii")


@dataclass(frozen=True)
class Observation:
    state: dict
    images: tuple[Image, ...] = ()


@dataclass(frozen=True)
class ToolResult:
    data: dict
    images: tuple[Image, ...] = ()


@dataclass(frozen=True)
class EnvironmentSpec:
    instruction: str
    observation: dict
    action: Tool
    read_tools: tuple[Tool, ...] = ()
    evaluator_bound: bool | None = None
    native_instruction: str | None = None
    # Distinct values of this action field can share a native step_group call.
    simultaneous_key: str | None = None
    # Optional adapter-specific system prompt overriding the policy's default prompt.
    system_prompt: str | None = None
    # Matching commands must be the only action in their group.
    solo_action_schemas: tuple[dict, ...] = ()
    reward_reference: dict | None = None
    reward_spec: dict | None = None


@dataclass(frozen=True)
class Feedback:
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    reason: str = "in_progress"
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    ticks: int
    feedback: Feedback
    execution: dict = field(default_factory=dict)


class RejectedAction(ValueError):
    """The action was rejected before any simulation step."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.details = details

    def report(self):
        return {"rejected": str(self), **self.details}


class RolloutLimit(RuntimeError):
    """A known stop condition. The current attempt can be recorded and closed."""


class RetryablePolicyError(RolloutLimit):
    """An API attempt ended before any response could be dispatched."""


def is_stopped(output):
    return bool(
        (output / "STOP").exists()
        or ((output.parent / "STOP").exists()
            and ((output / "attempt_agent.json").is_file() or (output / "parallel_attempt.json").is_file()))
    )


def check_running(output, deadline):
    if is_stopped(output):
        raise RolloutLimit("external_stop")
    if time.monotonic() >= deadline:
        raise RolloutLimit("wall_clock_budget")


class Environment(Protocol):
    """Standard Environment / Tool Host protocol consumed by the rollout harness.

    In addition to the required methods below, an Environment Host may expose
    optional protocol hooks (discovered cleanly via ``getattr`` without ever
    requiring the harness to import simulator packages):

    - ``capabilities``: sequence of supported read-tool capability names.
    - ``supports_tick_scoped_query_results``: bool enabling per-tick query cache.
    - ``configure_tools(requested_tools)``: configure sensors before ``reset()``.
    - ``set_rollout_tick_limit(max_ticks)``: declare episode tick horizon.
    - ``step_group(actions, *, max_ticks, deadline)``: synchronized multi-arm step.
    - ``transfer_timing()``: return native transfer timing lower-bound metadata.
    - ``compare_recovery(kind, pending, *, remaining_ticks)``: read-only recovery check.
    - ``restore_placement_queries(queries, validators)``: restore placement handles on resume.
    - ``sync_physical_progress(progress_context)`` / ``bind_physical_progress(progress)``:
      receive measured physical progress evidence.
    - ``physics_telemetry()``: return ``{"physics_step_seconds": float}`` telemetry.
    - ``create_gripper_audit()`` / ``gripper_audit_boundary(audit)``: optional cycle audit.
    - ``inspect_reward_status()``: optional read-only live reward progress snapshot.
    """

    def reset(self, seed: int, *, deadline: float, instruction: str | None = None) -> Feedback: ...
    def describe(self, requested_tools: Any) -> EnvironmentSpec: ...
    def observe(self) -> Observation: ...
    def step(self, action: dict, *, max_ticks: int, deadline: float) -> StepResult: ...
    def query(self, name: str, arguments: dict) -> dict | ToolResult: ...
    def finish(self) -> dict: ...
    def close(self) -> None: ...
