"""Autonomous observation, decision and execution harness for one continuous episode."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, replace
from inspect import Parameter, signature
import json
import math
from pathlib import Path
import time

from jsonschema import Draft202012Validator

from .artifacts import write_json
from .contracts import (
    Feedback, RejectedAction, RetryablePolicyError, RolloutLimit, Tool, ToolResult,
    check_running, is_stopped as is_stopped,
)
from .runtime.action_receipt import RECEIPT_LIMIT, compact_action_receipt, resolved_pose_actions
from .runtime.program_tool import (
    DEFAULT_MAX_HEAVY_TOOL_CALLS, DEFAULT_MAX_HEAVY_TOOL_SECONDS, HEAVY_PLANNING_TOOLS,
    PROGRAM_TOOL, ProgramRunner, allowed_program_tools, normalize_program_tool_config,
    program_tool_declaration,
)
from .runtime.progress import MotionFailures, PhysicalProgress
from .runtime.experience import aligned_boundaries, previous_record, replay_menu, replay_seconds_per_tick, stage_budget
from .runtime.query_context import (
    CurrentTickQueries, PLANNING_TOOLS, READ_QUERY_RESULT, arguments_key,
    planning_evidence, visible_plans, visible_rows,
)
from .runtime.recovery import RecoveryQueue, conditional_pickup_goals, grasp_query_origin
from .runtime.skills import AGENT_INSTRUCTIONS, applicable_skills, load_skills, skill_catalog, skill_for_prompt, skill_tool
from .runtime.skill_updates import apply_skill_update, failure_evidence, update_skill_tool
from .runtime.trajectory import (
    CHECKPOINT, checkpoint_verdict, evaluate_deterministic_gate, trajectory_tool,
    validate_trajectory_plan,
)
from .runtime.transfer_budget import environment_transfer_timing, observed_transfer_timing

END = Tool("end_attempt", "Finish with a reason and your observed outcome.", {
    "type": "object", "properties": {"reason": {"type": "string", "minLength": 1},
                                     "outcome": {"enum": ["completed", "blocked"]}}, "required": ["reason"],
    "additionalProperties": False,
})
MEMORY = Tool("update_memory", "Replace the persistent episode note. Include confirmed progress, failed attempts "
              "and next steps. Mark coordinates with the observation tick.", {
                  "type": "object", "properties": {"note": {"type": "string", "maxLength": 4000}},
                  "required": ["note"], "additionalProperties": False,
              })
DEFAULT_RESUME_HOOKS_FACTORY = None


def _physics_seconds(environment):
    telemetry = getattr(environment, "physics_telemetry", None)
    if callable(telemetry):
        data = telemetry()
        if isinstance(data, dict) and isinstance(data.get("physics_step_seconds"), (int, float)):
            return float(data["physics_step_seconds"])
    raw = getattr(environment, "physics_step_seconds", None)
    return float(raw) if isinstance(raw, (int, float)) else None


def _can_restore_placement_queries(environment) -> bool:
    if callable(getattr(environment, "restore_placement_queries", None)):
        return True
    return callable(getattr(getattr(environment, "_placement_ids", None), "restore_requeries", None))


def _restore_placement_queries(environment, queries, validators) -> None:
    restore = getattr(environment, "restore_placement_queries", None)
    if callable(restore):
        restore(queries, validators)
        return
    placement_ids = getattr(environment, "_placement_ids", None)
    if callable(getattr(placement_ids, "restore_requeries", None)):
        placement_ids.restore_requeries(queries, validators)


def compact_retry_plan(attempt_agent):
    """Keep actionable retry guidance in every turn without re-sending bulky evidence dumps."""
    if not isinstance(attempt_agent, dict) or attempt_agent.get("next_attempt") is None:
        return None

    def slim(entry):
        if not isinstance(entry, dict):
            return entry
        return {k: entry[k] for k in ("source", "decision", "summary", "plan", "inspected_frames") if k in entry}

    compact = {"agent": attempt_agent.get("agent"), "next_attempt": slim(attempt_agent["next_attempt"])}
    lessons = attempt_agent.get("previous_lessons")
    if isinstance(lessons, list) and lessons:
        compact["previous_lessons"] = [slim(item) for item in lessons[-3:]]
    return compact


def capability_request(environment, job):
    policy = job.get("privileged")
    if policy is None:
        return dict.fromkeys(job["tools"], True)
    modes = policy.get("overrides", {})
    catalog = getattr(environment, "capabilities", None)
    if catalog is not None:
        unknown = set(modes) - set(catalog)
        if unknown:
            raise ValueError(f"unknown capabilities: {sorted(unknown)}")
    defaults = dict.fromkeys(catalog or (), "if_available") if policy.get("default") else {}
    return defaults | modes


def accepts_instruction(environment):
    parameters = signature(environment.reset).parameters
    return "instruction" in parameters or any(v.kind == Parameter.VAR_KEYWORD for v in parameters.values())


def prepare_interface(environment, job, output, modes, skills):
    requested = [k for k, mode in modes.items() if mode]
    set_tick_limit = getattr(environment, "set_rollout_tick_limit", None)
    if callable(set_tick_limit):
        set_tick_limit(job["max_ticks"])
    spec = environment.describe(requested)
    native = spec.native_instruction if spec.native_instruction is not None else spec.instruction
    instruction = job.get("instruction") or spec.instruction
    if not instruction.strip():
        raise ValueError("environment_task_underspecified")
    bound = spec.evaluator_bound
    if bound is None:
        # An instruction-aware adapter may simply echo the user's text. Such an
        # echo cannot bind an evaluator. A legacy reset still describes its own goal.
        declares_native_goal = spec.native_instruction is not None or not accepts_instruction(environment)
        bound = job.get("instruction") is None or (declares_native_goal and instruction == native)
    spec = replace(spec, instruction=instruction, native_instruction=native, evaluator_bound=bound)
    available = {tool.name: tool for tool in spec.read_tools}
    trajectory = trajectory_tool(spec, job.get("memory", True))
    builtin = [trajectory, END]
    if job.get("memory", True):
        builtin.append(MEMORY)
    reserved = {END.name, MEMORY.name, "read_skill", trajectory.name, CHECKPOINT.name}
    if (getattr(environment, "supports_tick_scoped_query_results", False)
            and PLANNING_TOOLS.intersection(available).intersection(requested)):
        builtin.append(READ_QUERY_RESULT)
        reserved.add(READ_QUERY_RESULT.name)
    if skills:
        builtin.extend((skill_tool(skills), update_skill_tool(skills)))
        reserved.add("update_skill")
    if (len(available) != len(spec.read_tools) or spec.action.name in reserved
            or (reserved | {spec.action.name}) & available.keys()):
        raise ValueError("conflicting_environment_tools")
    missing = set(requested) - available.keys()
    required = sorted(k for k in missing if modes[k] is True)
    if required:
        raise ValueError("unsupported_environment_tools: " + ", ".join(required))
    if (job.get("privileged") or {}).get("default"):
        requested += [k for k in available if k not in modes]
    if spec.simultaneous_key and not callable(getattr(environment, "step_group", None)):
        raise ValueError("environment_declares_simultaneous_actions_without_step_group")
    active_tool_names = {spec.action.name, *(k for k in requested if k in available)}
    filtered_skills = applicable_skills(skills, spec, active_tool_names) if skills else skills
    if skills and filtered_skills is not skills:
        # Update read_skill / update_skill schemas to match applicable skills while keeping runtime lookup safe.
        skills.clear()
        skills.update(filtered_skills)
        builtin = [
            skill_tool(skills) if t.name == "read_skill"
            else (update_skill_tool(skills) if t.name == "update_skill" else t)
            for t in builtin
        ]
    tools = [spec.action, *builtin, *(available[k] for k in requested if k in available)]
    program_cfg = normalize_program_tool_config(job.get("program_tool"))
    if program_cfg.enabled:
        if PROGRAM_TOOL in available or spec.action.name == PROGRAM_TOOL:
            raise ValueError("conflicting_environment_tools")
        allowed = allowed_program_tools(
            program_cfg, (tool.name for tool in tools), action_name=spec.action.name,
        )
        tools.append(program_tool_declaration(program_cfg, allowed))
    validators = {}
    for tool in tools:
        Draft202012Validator.check_schema(tool.schema)
        validators[tool.name] = Draft202012Validator(tool.schema)
    write_json(output / "interface.json", {
        "instruction": instruction, "native_instruction": native, "evaluator_bound": bound,
        **({"reward_reference": spec.reward_reference} if spec.reward_reference is not None else {}),
        **({"reward_spec": spec.reward_spec} if spec.reward_spec is not None else {}),
        "unavailable_optional": sorted(missing), "observation": spec.observation,
        "available_skills": skill_catalog(skills),
        "tools": [tool.definition() for tool in tools],
    })
    return spec, tools, validators


def decide(policy, context, images, tools, job, output, deadline, prior_usage=None):
    prior_usage = prior_usage or {}
    for attempt in range(job.get("api_retries", 2) + 1):
        check_running(output, deadline)
        usage = policy.usage
        if usage["api_calls"] + prior_usage.get("api_calls", 0) >= job["max_api_calls"]:
            raise RolloutLimit("api_call_budget")
        if usage["reported_tokens"] + prior_usage.get("reported_tokens", 0) >= job["max_reported_tokens"]:
            raise RolloutLimit("reported_token_budget")
        try:
            return policy.decide(context, images, tools, deadline=deadline)
        except RetryablePolicyError as error:
            if attempt == job.get("api_retries", 2):
                raise
            context = {**context, "api_retry": {"reason": str(error), "action_executed": False,
                                                "instruction": "Return complete tool calls using the available schema."}}
            time.sleep(max(0., min(.5 * 2 ** min(attempt, 4), deadline - time.monotonic())))


def trace_event(trace, event, row):
    trace.write(json.dumps({"event": event, **row}, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def measure_seconds(totals, name):
    started = time.perf_counter()
    try:
        yield
    finally:
        totals[name] = totals.get(name, 0.) + (time.perf_counter() - started)


def _field_diagnostics(invalid):
    """Describe field errors without guessing which conditional branch to take."""
    node = invalid.schema
    instance = invalid.instance
    props = node.get("properties", {})
    choices = []
    if invalid.validator in ("oneOf", "anyOf"):
        for branch in invalid.validator_value:
            if not isinstance(branch, dict) or branch.keys() != {"required"} or len(branch["required"]) != 1:
                return None
            choices.append(branch["required"][0])
        if len(set(choices)) != len(choices):
            return None
    elif invalid.validator not in ("required", "additionalProperties"):
        return None

    missing = [key for key in node.get("required", ()) if key not in instance]
    unexpected = []
    # A pattern can admit keys that do not appear in properties.
    if node.get("additionalProperties") is False and not node.get("patternProperties"):
        unexpected = sorted((key for key in instance if key not in props), key=str)

    details = {}
    parts = []
    recovery = []
    if choices:
        details["alternative_fields"] = choices
        count = "exactly one" if invalid.validator == "oneOf" else "at least one"
        instruction = f"Supply {count} of these fields ({', '.join(choices)})."
        parts.append(instruction)
        recovery.append(instruction)
    if missing:
        details["missing_fields"] = missing
        names = ", ".join(missing)
        parts.append(f"Missing required fields: {names}.")
        recovery.append(f"Supply {names}.")
    if unexpected:
        details["unexpected_fields"] = unexpected
        names = ", ".join(map(repr, unexpected))
        parts.append(f"Unexpected field(s) {names} not allowed here.")
        recovery.append(f"Remove {names} and use only the allowed parameters for this tool.")
        if props and not choices:
            allowed = sorted(props)
            details["allowed_fields"] = allowed
            parts.append(f"Allowed: {', '.join(allowed)}.")
    if not parts:
        return None
    details["recovery"] = " ".join(recovery)
    return " ".join(parts)[:500], details


class Episode:
    def __init__(self, environment, policy, job, output, deadline):
        self.env = environment
        self.policy = policy
        self.job = job
        self.output = output
        self.deadline = deadline
        self.timing_seconds = {}
        self.query_seconds = {}
        self.reads_at_tick = set()
        self.read_calls = 0
        self.repeated_read_calls = 0
        self.geometry_cache_hits = 0
        self.planning_cache_hits = 0
        self.deterministic_checkpoints_passed = 0
        self.deterministic_checkpoints_failed = 0
        self.trajectory_candidates_screened = 0
        self.trajectory_candidate_fallbacks = 0
        self.program_executions = 0
        self.program_subcalls = 0
        self._active_validators = {}
        self._active_read_names = set()
        self.feedback = Feedback()
        self.ticks = self.actions = 0
        self.history = deque(maxlen=6)
        self.failed_moves = deque(maxlen=8)
        self.plan_results = deque(maxlen=16)
        self.query_cache = CurrentTickQueries() if getattr(environment, "supports_tick_scoped_query_results", False) else None
        self.memory = self.skill = None
        self.skill_failures = {}
        self.attachments = []
        self.batch_results = []
        self.prior_usage = {}
        self.progress = PhysicalProgress()
        self.gripper_audit = None
        self.visible_candidates = {}
        self.recovery = RecoveryQueue()
        self.compare_recovery = getattr(environment, "compare_recovery", None)
        self.transfer_timing_observations = deque(maxlen=12)
        self.resumed_placement_queries = {}
        self.inspected_joints = {}
        self.placement_previews = {}
        self._prev_source_dir = None
        self._prev_videos = {}
        self._prev_aligned_ticks = []
        self._prev_video_readers = {}
        self._prev_trajectory = []
        self._branch_steps = {}
        self._branch_indexed = False
        self._replay_rate = None
        self._replay_choice = None
        self._prev_context = None
        self._resume_hooks = None
        self.preview_validator = None
        self.last_action_kind = None
        self.timed_ticks = 0
        self.last_reward_status = None
        self.same_tick_turns = 0
        self._last_plan_tick = None
        self.tick_heavy_calls = 0
        self.tick_heavy_seconds = 0.0
        self.tick_heavy_by_tool = {}
        self._rejected_candidate_preflights = {}
        self._articulated_initial_pos = {}
        self._articulated_link_ops = {}
        self._empty_proposal_streak = {}
        self._arm_exec_counts = {}
        self._arm_fail_streak = {}
        self.motion_failures = MotionFailures()
        self._replay_boundaries = []
        self._max_replay_tick = None
        self._premature_blocked_rejections = 0
        self._saw_missing_collision_geometry = False
        self._last_obs_env_failed = False

    def _reset_tick_planning_spend(self):
        self.tick_heavy_calls = 0
        self.tick_heavy_seconds = 0.0
        self.tick_heavy_by_tool.clear()
        self._rejected_candidate_preflights.clear()

    def _record_heavy_tool_spend(self, name, elapsed_s):
        self.tick_heavy_calls += 1
        self.tick_heavy_seconds += max(0.0, float(elapsed_s))
        self.tick_heavy_by_tool[name] = self.tick_heavy_by_tool.get(name, 0) + 1

    def _init_previous_attempt(self, attempt_agent):
        if not isinstance(attempt_agent, dict):
            return []
        prev = attempt_agent.get("previous_attempt")
        if not isinstance(prev, dict):
            return []
        self._max_replay_tick = prev.get("max_replay_tick")
        raw_src = prev.get("source_dir")
        source_dir = Path(raw_src).expanduser().resolve() if isinstance(raw_src, str) and raw_src.strip() else None
        self._prev_source_dir = source_dir if (source_dir is not None and source_dir.is_dir()) else None
        evidence = {}
        if self._prev_source_dir is not None:
            try:
                evidence = previous_record(self._prev_source_dir)
            except (OSError, ValueError, KeyError, TypeError):
                # A malformed optional history must not prevent a fresh start.
                evidence = {}
        raw_traj = prev.get("trajectory")
        if evidence.get("trajectory") and (not raw_traj or (self._prev_source_dir / "prefix_verification.json").is_file()):
            raw_traj = evidence["trajectory"]
        trajectory = []
        if isinstance(raw_traj, list):
            for item in raw_traj:
                if isinstance(item, dict) and isinstance(item.get("after_tick"), int) and item["after_tick"] > 0:
                    trajectory.append(item)
        self._prev_trajectory = trajectory
        videos = {}
        aligned_ticks = []
        video_meta = {}
        if self._prev_source_dir is not None:
            rec_dir = self._prev_source_dir / "recording"
            preview_dir = rec_dir / "preview_video"
            if preview_dir.is_dir():
                for path in sorted(preview_dir.glob("*.mp4")):
                    if path.is_file() and path.resolve().is_relative_to(rec_dir.resolve()):
                        videos[path.stem] = path
            align_path = rec_dir / "alignment.json"
            if align_path.is_file():
                try:
                    align_doc = json.loads(align_path.read_text())
                    aligned_ticks = align_doc.get("preview_video_ticks") or align_doc.get("state_native_ticks", [])
                except Exception:
                    aligned_ticks = []
            prev_vid_meta = prev.get("videos") if isinstance(prev.get("videos"), dict) else {}
            for name in videos:
                entry = prev_vid_meta.get(name) if isinstance(prev_vid_meta.get(name), dict) else {}
                video_meta[name] = {
                    "frame_count": entry.get("frame_count") or (len(aligned_ticks) if aligned_ticks else None),
                }
        self._prev_videos = videos
        self._prev_aligned_ticks = aligned_ticks

        extra_tools = []
        if videos:
            extra_tools.append(
                Tool(
                    "inspect_failed_video",
                    "Inspect one frame from the previous failed attempt's recorded video by video ID and frame index.",
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["video", "frame_index"],
                        "properties": {
                            "video": {"enum": list(videos)},
                            "frame_index": {"type": "integer", "minimum": 0},
                        },
                    },
                )
            )
        can_replay = bool(
            trajectory
            and self._prev_source_dir is not None
            and (self._prev_source_dir / "run.json").is_file()
            and (self._prev_source_dir / "recording" / "manifest.json").is_file()
        )
        branch_status = {}
        can_replay = can_replay and callable(DEFAULT_RESUME_HOOKS_FACTORY)
        if can_replay:
            self._resume_hooks = DEFAULT_RESUME_HOOKS_FACTORY()
            can_replay = callable(self._resume_hooks.get("replay_prefix_live"))
            index = self._resume_hooks.get("branch_points")
            if can_replay and callable(index):
                self._branch_indexed = True
                self._replay_rate = replay_seconds_per_tick(self._prev_source_dir)
                remaining = max(0., self.deadline - time.monotonic())
                if self._replay_rate:
                    branch_status["estimated_seconds_per_tick"] = round(self._replay_rate, 6)
                    branch_status["replay_budget_seconds"] = round(remaining / 2, 2)
                try:
                    points = {(row["before_tick"], row["after_tick"]): row
                              for row in index(self._prev_source_dir)
                              if row["after_tick"] < self.job["max_ticks"]
                              and row.get("robot_states_available") is not False
                              and (not self._replay_rate or row["after_tick"] * self._replay_rate <= remaining / 2)
                              and (self._max_replay_tick is None or row["after_tick"] <= self._max_replay_tick)}
                    self._branch_steps = {
                        i: points[key] for i, action in enumerate(trajectory, 1)
                        if (key := (action.get("before_tick"), action["after_tick"])) in points
                    }
                    branch_status["replayable_steps"] = list(self._branch_steps)
                    if self._max_replay_tick is not None:
                        branch_status["max_replay_tick"] = self._max_replay_tick
                    for step, point in self._branch_steps.items():
                        if point["after_tick"] == prev.get("preferred_tick"):
                            branch_status["recommended_step"] = step
                            break
                    if self._branch_steps:
                        branch_status["robot_states_available"] = next(iter(self._branch_steps.values()))["robot_states_available"]
                except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
                    branch_status["unavailable"] = str(error)[:200]
                can_replay = bool(self._branch_steps)
        if can_replay:
            extra_tools.append(
                Tool(
                    "replay_previous_steps",
                    "At tick 0, replay controls to a sampled boundary and check state agreement. "
                    "This consumes native ticks. Inspect progress before continuing.",
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["up_to_step"],
                        "properties": {
                            "up_to_step": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": len(trajectory),
                                **({"enum": list(self._branch_steps)} if self._branch_steps else {}),
                            }
                        },
                    },
                )
            )
        if trajectory or video_meta or evidence.get("measured") or evidence.get("rejections"):
            self._prev_context = {
                "videos": video_meta,
                "trajectory": trajectory,
                **{key: evidence[key] for key in ("measured", "rejections") if evidence.get(key)},
                "replayable_max_step": max(self._branch_steps, default=len(trajectory)) if can_replay else 0,
                **branch_status,
            }
        return extra_tools

    def _close_previous_video_readers(self):
        for reader in self._prev_video_readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self._prev_video_readers.clear()

    def _inspect_previous_video(self, args):
        from .postmortem import ReferenceVideo
        video_id = args["video"]
        if video_id not in self._prev_videos:
            raise RejectedAction("unknown_previous_video", video=video_id)
        reader = self._prev_video_readers.get(video_id)
        if reader is None:
            reader = self._prev_video_readers[video_id] = ReferenceVideo(self._prev_videos[video_id])
        result = reader.query({"frame_index": int(args["frame_index"])})
        index = result.data["frame_index"]
        data = {
            "video": video_id,
            "frame_index": index,
            "time_seconds": result.data["time_seconds"],
        }
        if len(self._prev_aligned_ticks) == reader.frame_count:
            data["native_tick"] = self._prev_aligned_ticks[index]
        from .contracts import Image
        self.attachments.append(Image(f"prev_{video_id}:{index}", result.images[0].jpeg))
        return data

    def _replay_previous_steps(self, args):
        if self.ticks > 0:
            raise RejectedAction("replay_previous_steps_only_at_tick_0", current_tick=self.ticks)
        up_to_step = int(args["up_to_step"])
        if not 1 <= up_to_step <= len(self._prev_trajectory):
            raise RejectedAction("invalid_replay_step", up_to_step=up_to_step, max_step=len(self._prev_trajectory))
        if self._prev_source_dir is None:
            raise RejectedAction("previous_attempt_unavailable")
        hooks = self._resume_hooks
        if hooks is None and callable(DEFAULT_RESUME_HOOKS_FACTORY):
            hooks = self._resume_hooks = DEFAULT_RESUME_HOOKS_FACTORY()
        replay_fn = hooks.get("replay_prefix_live") if isinstance(hooks, dict) else None
        if not callable(replay_fn):
            raise RejectedAction("replay_prefix_live_unavailable")
        stop_tick = int(self._prev_trajectory[up_to_step - 1]["after_tick"])
        if ((self._max_replay_tick is not None and stop_tick > self._max_replay_tick)
                or (self._branch_indexed and up_to_step not in self._branch_steps)):
            raise RejectedAction("unverified_branch_point", up_to_step=up_to_step)
        if stop_tick >= self.job["max_ticks"]:
            raise RejectedAction("insufficient_prefix_budget", prefix_ticks=stop_tick)
        # Preserve at least half of the remaining decision window for new work.
        # Recheck at dispatch because video queries and model calls consume time.
        remaining = max(0., self.deadline - time.monotonic())
        estimate = self._replay_rate * stop_tick if self._replay_rate else None
        if estimate and estimate > remaining / 2:
            raise RejectedAction("insufficient_prefix_time", estimated_seconds=round(estimate, 2),
                                 remaining_seconds=round(remaining, 2))
        self._replay_choice = {"selected_step": up_to_step, "selected_tick": stop_tick,
                               "recommended_step": (self._prev_context or {}).get("recommended_step"),
                               "estimated_seconds": estimate, "remaining_seconds": remaining}
        try:
            res = replay_fn(self.env, self._prev_source_dir, stop_tick, self.deadline - remaining / 2, self.output)
        except RejectedAction:
            raise  # The adapter guarantees no simulation step was attempted.
        except Exception as error:  # noqa: BLE001 - an adapter failure can leave physical progress unknown
            res = {"prefix_verification": {"status": "failed", "reason": str(error)[:400]}}
        applied_ticks = int(res.get("applied_ticks") or 0)
        self.ticks = applied_ticks
        self.actions += sum(item["after_tick"] <= applied_ticks for item in self._prev_trajectory[:up_to_step])
        self.failed_moves.clear()
        self.reads_at_tick.clear()
        self.plan_results.clear()
        if self.query_cache is not None:
            self.query_cache.clear()
        self.placement_previews.clear()
        self._empty_proposal_streak.clear()
        self._arm_exec_counts.clear()
        self._arm_fail_streak.clear()
        self.motion_failures = MotionFailures()
        self._premature_blocked_rejections = 0
        self._reset_tick_planning_spend()
        verification = dict(res.get("prefix_verification") or {})
        if verification.get("status") != "failed":
            try:
                self.restore_progress(self._prev_source_dir, applied_ticks, resume_hooks=hooks)
                if self.resumed_placement_queries:
                    _restore_placement_queries(self.env, self.resumed_placement_queries, self._active_validators)
                sync_progress = getattr(self.env, "sync_physical_progress", None)
                if callable(sync_progress):
                    sync_progress(self.progress.context())
                if self.gripper_audit is not None:
                    self.gripper_audit.restore(self._prev_source_dir, applied_ticks)
            except Exception as error:
                verification.update(status="failed", reason=f"restore_progress failed: {error}"[:240])
        if verification.get("status") == "failed":
            self.feedback = Feedback(terminated=True, success=False, reason="prefix_verification_failed",
                                     details={"reason": verification.get("reason")})
        elif res.get("task_success"):
            self.feedback = Feedback(terminated=True, success=True, reason="native_task_success")
        elif res.get("terminated"):
            self.feedback = Feedback(terminated=True, success=False, reason="native_terminated_during_replay")
        else:
            self.feedback = Feedback(details={"replayed_steps": up_to_step, "replayed_ticks": applied_ticks})
        return {
            "replayed_steps": self.actions,
            "prefix_verification": verification,
            "applied_ticks": applied_ticks,
            "native_tick": self.ticks,
            "task_success": self.feedback.success is True,
            "note": (verification.get("reason") if self.feedback.terminated else
                     "Replay complete. Inspect the current observation before submitting new actions."),
        }

    def remember_joint_inventory(self, args, result, tick):
        label = args.get("label")
        if not isinstance(label, str) or not label or not args.get("include_joint_frames") or not isinstance(result, dict):
            return
        joints = result.get("joints")
        frames = result.get("joint_frames")
        if not isinstance(joints, dict) or not isinstance(frames, dict):
            return
        inventory = {j: {k: row[k] for k in ("lower", "upper")} for j, row in joints.items()
                     if isinstance(row, dict) and isinstance(frames.get(j), dict) and frames[j].get("available") is True
                     and all(type(row.get(k)) in (float, int) and math.isfinite(row[k]) for k in ("lower", "upper"))
                     and row["lower"] < row["upper"]}
        if inventory:
            self.inspected_joints[label] = {"observed_at_tick": tick, "joint_limits": inventory}

    def placement_lookahead(self, state, validators):
        peer = state.get("available_parallel_placement")
        if not isinstance(peer, dict):
            return {}
        free, held = peer.get("unloaded_arm"), peer.get("held_label")
        if not free or not held or "propose_edge_grasp" not in validators:
            return {}
        checked = [w for row in reversed(self.plan_results) for w in row.get("empty_arm_waypoints", ())
                   if w["arm"] == free and w["label"] != held and w["native_tick"] == self.ticks]
        if checked:
            preview = self.compare_placement_staging(peer, checked[0], validators)
            comparison = ("Compare the entry alone and with the empty-arm waypoint using preview_motion. "
                          if "preview_motion" in validators and not preview else "")
            return {"placement_lookahead": {"empty_arm": free, "held_object": held, "checked_waypoints": checked[:2],
                    **({"entry_comparison": preview} if preview else {}),
                    "next": comparison + "For an intended later operation, place can take the empty-arm pose in its group."}}
        other = {label: row for label, row in self.inspected_joints.items() if label != held}
        if not other:
            return {}
        return {"placement_lookahead": {"empty_arm": free, "held_object": held, "previously_inspected_joints": other,
                "next": "If a later operation calls for a one-sided push on an inspected joint, choose its "
                        "target from the instruction and query propose_edge_grasp on the empty arm with "
                        "contact_mode=push and include_open_standoff=true. Only the empty-arm approach can overlap "
                        "this placement. Recheck contact and joint state afterward. Place alone if no next operation applies."}}

    def compare_placement_staging(self, peer, waypoint, validators):
        """Compare an observed placement entry with and without the queried free-arm setup."""
        if "preview_motion" not in validators or not callable(getattr(self.env, "query", None)):
            return None
        for row in reversed(self.plan_results):
            preview = row.get("entry_motion_preview_input") or {}
            for option in preview.get("candidates", [preview]):
                actions = option.get("actions", ())
                if len(actions) != 1:
                    continue
                carry = actions[0]
                if (carry.get("kind") != "pose" or carry.get("arm") != peer.get("holding_arm")
                        or carry.get("carry_label") != peer["held_label"]):
                    continue
                stage = {"kind": "pose", "arm": waypoint["arm"], "pose": waypoint["pose"]}
                query = {"candidates": [{"id": "placement_entry", "actions": [carry]},
                                        {"id": "placement_entry_and_setup", "actions": [carry, stage]}]}
                validator = validators["preview_motion"]
                if not validator.is_valid(query):
                    return None
                origin = row.get("input", {})
                landing = option.get("id") or origin.get("placement_id")
                key = (landing, origin.get("support_label"), json.dumps(query, sort_keys=True))
                if key not in self.placement_previews:
                    if len(self.placement_previews) >= 2:
                        return None
                    try:
                        report = self.query("preview_motion", query)
                    except RejectedAction as error:
                        report = {"native_tick": self.ticks, **error.report()}
                    if not isinstance(report, dict) or report.get("native_tick") != self.ticks:
                        return None
                    evidence = {k: report[k] for k in ("native_tick", "candidates", "rejected", "scope") if k in report}
                    if landing:
                        evidence["placement_id"] = landing
                    if origin.get("support_label"):
                        evidence["support_label"] = origin["support_label"]
                    evidence["scope_of_comparison"] = (
                        "Entry motion only. The paired option also brings the unloaded arm to its queried waypoint. "
                        "Contact, final placement, release and the later operation require fresh checks.")
                    self.placement_previews[key] = evidence
                    trace_event(self.trace, "automatic_placement_preview",
                                {"native_tick": self.ticks, "input": query, "result": evidence})
                return self.placement_previews[key]
        return None

    def remember_candidates(self, result, tool=None, args=None, tick=None):
        """Resolve action IDs only from grasp geometry already shown at this tick."""
        if tool == "propose_handover":
            self.recovery.remember_handover(args, result, self.ticks if tick is None else tick)
            return
        options = result.get("options")
        groups = [result]
        if isinstance(options, list):
            groups.extend(r for r in options if isinstance(r, dict))
        rows = [(result, tool, args), (result.get("candidate"), tool, args), (result.get("grasp_candidate"), tool, args)]
        for group in groups:
            source_tool, source_args = tool, args
            if (tool == "propose_functional_transfer" and isinstance(args, dict) and "label" in args
                    and "support_label" in args and group.get("placement") and group.get("arm")):
                landing = group["placement"]
                source_tool = result.get("grasp_method")
                source_args = {"label": args["label"], "arm": group["arm"]}
                if landing.get("placement_id"):
                    source_args.update(placement_id=landing["placement_id"], support_label=args["support_label"])
                elif "object_pose" in landing and "approach_offset_m" in landing:
                    source_args.update(goal_object_pose=landing["object_pose"], approach_offset_m=landing["approach_offset_m"])
            for field in ("candidates", "pickup_only_candidates", "partial_candidates"):
                if isinstance(group.get(field), list):
                    rows.extend((row, source_tool, source_args) for row in group[field])
        sources = result.get("handover_source_grasps")
        if isinstance(sources, dict):
            goals = conditional_pickup_goals(result, args, self.ticks if tick is None else tick)
            for donor, group in sources.items():
                if not isinstance(group, list):
                    continue
                for row in group:
                    if not isinstance(row, dict):
                        continue
                    landings = goals.get((donor, row.get("candidate_id"), row.get("grasp_key")))
                    if landings:
                        for landing in sorted(landings):
                            source_args = {"arm": donor, "label": args["label"], "support_label": args["support_label"],
                                           "placement_id": landing}
                            if result.get("grasp_method") == "propose_edge_grasp":
                                source_args["pickup_strategy"] = "low_gravity_moment"
                            rows.append((row, result.get("grasp_method"), source_args))
                    else:
                        rows.append((row, tool, args))
        comparison = result.get("landing_family_comparison") or {}
        if comparison.get("native_tick") == (self.ticks if tick is None else tick):
            for option in comparison.get("options", ()):
                query = option.get("query", {})
                if query.get("tool") == tool and isinstance(query.get("input"), dict):
                    rows.extend((candidate, tool, query["input"]) for candidate in option.get("complete_candidates", ()))
        for row, source_tool, source_args in rows:
            if isinstance(row, dict) and isinstance(row.get("candidate_id"), str) and row.get("grasp_key"):
                entry = {k: row[k] for k in
                    ("arm", "label", "grasp_key", "pregrasp_pose", "tool_pose", "lift_pose",
                     "contact_mode", "joint", "joint_target", "holding_arm") if k in row}
                previous = self.visible_candidates.get(row["candidate_id"], {})
                origin = grasp_query_origin(source_tool, source_args, self.ticks if tick is None else tick, previous.get("source_query"))
                if origin:
                    entry["source_query"] = origin
                self.visible_candidates[row["candidate_id"]] = entry

    def _articulated_base_drift(self, state):
        """Detect unfixed articulated objects drifting from their initial pose during link manipulation."""
        if not isinstance(state, dict):
            return []
        summary = state.get("scene_summary")
        if not isinstance(summary, dict):
            return []
        for label, row in summary.items():
            if not isinstance(label, str) or not isinstance(row, dict) or row.get("kind") not in ("articulation", "articulated"):
                continue
            pose = row.get("pose")
            if (isinstance(pose, (list, tuple)) and len(pose) >= 3
                    and all(type(v) in (int, float) and math.isfinite(v) for v in pose[:3])):
                self._articulated_initial_pos.setdefault(label, (float(pose[0]), float(pose[1]), float(pose[2])))
        if not self._articulated_link_ops:
            return []
        tool_pose = state.get("tool_pose")
        all_arms = sorted(a for a in tool_pose if isinstance(a, str)) if isinstance(tool_pose, dict) else []
        contacts = state.get("active_contacts_summary") if isinstance(state.get("active_contacts_summary"), dict) else {}
        held = contacts.get("held") if isinstance(contacts.get("held"), dict) else {}
        arm_contacts = contacts.get("arm_contacts") if isinstance(contacts.get("arm_contacts"), dict) else {}
        prog_objects = self.progress.context().get("objects", {})
        drifts = []
        for label, last_arm in self._articulated_link_ops.items():
            init_pos = self._articulated_initial_pos.get(label)
            row = summary.get(label)
            if init_pos is None or not isinstance(row, dict):
                continue
            pose = row.get("pose")
            if (not isinstance(pose, (list, tuple)) or len(pose) < 3
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in pose[:3])):
                continue
            # Skip objects intentionally picked/lifted as whole payloads.
            if label in held.values():
                continue
            obj_prog = prog_objects.get(label, {})
            if any(
                isinstance(arm_info, dict) and (arm_info.get("independent_lift") or {}).get("status") == "confirmed"
                for arm_info in (obj_prog.get("arms") or {}).values()
            ):
                continue
            dx, dy, dz = float(pose[0]) - init_pos[0], float(pose[1]) - init_pos[1], float(pose[2]) - init_pos[2]
            drift_m = math.hypot(dx, dy, dz)
            if drift_m < 0.025:
                continue
            bracing_arms = [
                a for a in all_arms
                if a != last_arm and isinstance(arm_contacts.get(a), list) and label in arm_contacts[a]
            ]
            if bracing_arms:
                continue
            idle_arms = [a for a in all_arms if a != last_arm and a not in held]
            drifts.append({
                "label": label,
                "drift_m": round(drift_m, 3),
                "delta_xyz_m": [round(dx, 3), round(dy, 3), round(dz, 3)],
                "last_arm": last_arm,
                "idle_arms": idle_arms,
            })
        return drifts

    def _single_arm_lock_warning(self, state):
        """Detect one arm looping on repeated failures while an opposite arm sits idle."""
        if not isinstance(state, dict) or not self._arm_fail_streak:
            return None
        tool_pose = state.get("tool_pose")
        all_arms = sorted(a for a in tool_pose if isinstance(a, str)) if isinstance(tool_pose, dict) else []
        if len(all_arms) < 2:
            return None
        contacts = state.get("active_contacts_summary") if isinstance(state.get("active_contacts_summary"), dict) else {}
        held = contacts.get("held") if isinstance(contacts.get("held"), dict) else (
            state.get("held") if isinstance(state.get("held"), dict) else {}
        )
        worst_arm, worst_streak = max(self._arm_fail_streak.items(), key=lambda kv: kv[1])
        if worst_streak < 3 or worst_arm not in all_arms:
            return None
        blocked_execs = self._arm_exec_counts.get(worst_arm, 0)
        idle_arms = [
            a for a in all_arms
            if a != worst_arm and not held.get(a)
            and (worst_streak >= 4 or self._arm_exec_counts.get(a, 0) <= max(1, blocked_execs // 4))
        ]
        if not idle_arms:
            return None
        return {
            "blocked_arm": worst_arm,
            "idle_arms": idle_arms,
            "consecutive_arm_failures": worst_streak,
            "arm_exec_counts": {a: self._arm_exec_counts.get(a, 0) for a in all_arms},
        }

    def observe_execution(self, actions, report, before, after, feedback=None):
        actions = resolved_pose_actions(actions, report)
        cost = observed_transfer_timing(actions, report, before, after)
        if cost is not None:
            self.transfer_timing_observations.append(cost)
        self.progress.observe(actions, report, ticks=after - before, native_tick=after,
                              feedback=feedback, candidates=self.visible_candidates)
        sync_progress = getattr(self.env, "sync_physical_progress", None)
        if callable(sync_progress):
            sync_progress(self.progress.context())
        if callable(self.compare_recovery):
            self.recovery.observe(actions, report, before, after, self.visible_candidates)
        has_issue = isinstance(report, dict) and (
            bool(report.get("rejected")) or bool(report.get("interrupted")) or report.get("arrived") is False
        )
        if isinstance(report, dict):
            if self.motion_failures.update_stage(report.get("reward_progress")):
                self._arm_fail_streak.clear()
            self.motion_failures.observe(actions, report, self.visible_candidates)
            self.motion_failures.record_execution(actions, report, after - before, self.visible_candidates)
        if before < after and actions and not has_issue and isinstance(report, dict):
            self._replay_boundaries.append({
                "before_tick": before, "after_tick": after,
                "reward_progress": report.get("reward_progress"),
            })
        act_arms = sorted({a.get("arm") for a in actions if isinstance(a, dict) and isinstance(a.get("arm"), str)})
        if before < after:
            if not has_issue and any(isinstance(a, dict) and a.get("kind") == "navigate" for a in actions):
                self._arm_fail_streak.clear()
            for op_arm in act_arms:
                self._arm_exec_counts[op_arm] = self._arm_exec_counts.get(op_arm, 0) + 1
                if has_issue:
                    self._arm_fail_streak[op_arm] = self._arm_fail_streak.get(op_arm, 0) + 1
                else:
                    # Clean execution on another arm breaks single-arm lock; clean pick/place/articulate resets own streak
                    for other_arm in list(self._arm_fail_streak):
                        if other_arm != op_arm:
                            self._arm_fail_streak.pop(other_arm, None)
                    if any(isinstance(a, dict) and a.get("arm") == op_arm
                           and a.get("kind") in ("pick", "place", "articulate") for a in actions):
                        self._arm_fail_streak.pop(op_arm, None)
        elif has_issue:
            for op_arm in act_arms:
                self._arm_fail_streak[op_arm] = self._arm_fail_streak.get(op_arm, 0) + 1
        if before < after:
            for action in actions:
                if not isinstance(action, dict):
                    continue
                kind = action.get("kind")
                cand = self.visible_candidates.get(action.get("candidate_id"), {})
                is_link_op = (
                    kind in ("articulate", "touch")
                    or (kind == "pick" and (
                        action.get("test_lift") is False
                        or bool(cand.get("joint"))
                        or (isinstance(report, dict) and bool(report.get("joint")))
                    ))
                )
                if is_link_op:
                    op_arm = action.get("arm")
                    op_label = (
                        action.get("label")
                        or (report.get("label") if isinstance(report, dict) else None)
                        or cand.get("label")
                    )
                    if isinstance(op_arm, str) and op_arm and isinstance(op_label, str) and op_label:
                        self._articulated_link_ops[op_label] = op_arm
            self.visible_candidates.clear()

    def refresh_recovery(self):
        if not callable(self.compare_recovery):
            return {}
        with measure_seconds(self.timing_seconds, "automatic_recovery"):
            for entry in self.recovery.comparisons(self.compare_recovery, self.job["max_ticks"] - self.ticks):
                trace_event(self.trace, "automatic_recovery", entry)
                self.remember_recovery(entry)
        if self.recovery.current:
            return {"automatic_recovery": list(self.recovery.current.values())}
        return {}

    def remember_recovery(self, entry):
        if entry["kind"] == "grasp":
            result = entry["comparison"]
            for option in [*result.get("options", []), *result.get("pickup_only_options", [])]:
                origin = option.get("source_query", {})
                self.remember_candidates({"candidates": [option]}, origin.get("tool"),
                                         origin.get("input"), entry["native_tick"])
                candidate = self.visible_candidates.get(option.get("candidate_id"), {})
                if origin.get("goal_ambiguous") and candidate.get("source_query"):
                    candidate["source_query"]["goal_ambiguous"] = True
        elif entry["kind"] == "route" and self.recovery.route is not None:
            self.recovery.route["deferred"] = entry["comparison"].get("retry_after_state_change") is True

    def restore_progress(self, source, end_tick, *, resume_hooks=None):
        if resume_hooks is None and callable(DEFAULT_RESUME_HOOKS_FACTORY):
            resume_hooks = DEFAULT_RESUME_HOOKS_FACTORY()
        if not isinstance(resume_hooks, dict):
            raise RuntimeError("restore_progress requires environment-supplied resume_hooks")
        recorded_policy_results = resume_hooks["recorded_policy_results"]
        recorded_placement_queries = resume_hooks["recorded_placement_queries"]
        previous = None
        for owner, item in recorded_policy_results(source, end_tick):
            if owner != previous:
                self.visible_candidates.clear()
                self.recovery.new_worker()
                previous = owner
            if item["event"] == "automatic_recovery":
                self.remember_recovery(item)
                continue
            before, after = item["before_tick"], item["after_tick"]
            if item["event"] == "group_result" or item.get("tool") == "move":
                actions = item["actions"] if item["event"] == "group_result" else [item["input"]]
                self.observe_execution(actions, item["result"], before, after)
            elif item["tool"] in ("propose_grasp", "propose_edge_grasp", "propose_hand_grasp", "compute_grasp", "compute_hand_grasp", "propose_functional_transfer", "propose_handover", "plan_pick_and_place"):
                self.remember_candidates(item["result"], item["tool"], item["input"], before)
            elif item["tool"] == "inspect_geometry":
                self.remember_joint_inventory(item["input"], item["result"], before)
        self.visible_candidates.clear()
        self.recovery.new_worker()
        if _can_restore_placement_queries(self.env):
            self.resumed_placement_queries = recorded_placement_queries(source, end_tick)

    def request(self, context, images, tools):
        extra = {}
        if self.spec.reward_reference is not None:
            extra["reward_reference"] = self.spec.reward_reference
        if self.spec.reward_spec is not None:
            extra["reward_spec"] = self.spec.reward_spec
        if extra:
            context = {**context, **extra}
        phase = "policy_checkpoint" if context.get("mode") == "checkpoint" else "policy_plan"
        with measure_seconds(self.timing_seconds, phase):
            return decide(self.policy, context, images, tools, self.job, self.output, self.deadline, self.prior_usage)

    def observe(self, *, include_images: bool = True):
        with measure_seconds(self.timing_seconds, "observation"):
            obs = None
            if not include_images:
                try:
                    obs = self.env.observe(include_images=False)
                except TypeError:
                    obs = None
            if obs is None:
                obs = self.env.observe()
            if isinstance(obs.state, dict) and isinstance(obs.state.get("reward_status"), dict):
                self.last_reward_status = obs.state["reward_status"]
                if self.motion_failures.update_stage(self.last_reward_status):
                    self._arm_fail_streak.clear()
            return obs

    def query(self, name, args):
        with measure_seconds(self.query_seconds, name):
            return self.env.query(name, args)

    def note(self, text):
        self.memory = {"tick": self.ticks, "note": text}
        write_json(self.output / "memory.json", self.memory)

    def record_result(self, event, row):
        trace_event(self.trace, event, row)
        if self.job.get("skills_directory"):
            evidence = failure_evidence(event, row)
            if evidence:
                self.skill_failures[evidence["failure_id"]] = evidence

    def execute(self, actions):
        remaining = self.job["max_ticks"] - self.ticks
        check_running(self.output, self.deadline)
        if remaining <= 0:
            raise RolloutLimit("environment_step_budget")
        limits = {"max_ticks": remaining, "deadline": self.deadline}
        if self.gripper_audit is not None:
            before = self.env.gripper_audit_boundary(self.gripper_audit)
        try:
            with measure_seconds(self.timing_seconds, "environment_action"):
                result = (self.env.step(actions[0], **limits) if len(actions) == 1
                          else self.env.step_group(actions, **limits))
        except RejectedAction as error:
            report = error.report()
            self.failed_moves.append({"input": actions[0] if len(actions) == 1 else actions, **report})
            self.observe_execution(actions, report, self.ticks, self.ticks)
            return report
        if type(result.ticks) is not int or not 0 <= result.ticks <= remaining:
            raise RuntimeError("adapter_step_count_outside_budget")
        if self.gripper_audit is not None and result.ticks:
            self.gripper_audit.observe(actions, before, self.env.gripper_audit_boundary(self.gripper_audit))
        self.feedback = result.feedback if self.spec.evaluator_bound else replace(result.feedback, success=None)
        self.observe_execution(actions, result.execution, self.ticks, self.ticks + result.ticks, self.feedback)
        if result.ticks == 0:
            if "rejected" in result.execution:
                self.failed_moves.append({"input": actions[0] if len(actions) == 1 else actions, **result.execution})
            return {**result.execution, "applied_ticks": 0}
        self.actions += 1
        self.ticks += result.ticks
        self.timed_ticks += result.ticks
        self.last_action_kind = actions[0].get("kind")
        self.failed_moves.clear()
        self.reads_at_tick.clear()
        self.plan_results.clear()
        if self.query_cache is not None:
            self.query_cache.clear()
        self.placement_previews.clear()
        if any(isinstance(a, dict) and a.get("kind") == "navigate" for a in actions):
            self._empty_proposal_streak.clear()
        self._reset_tick_planning_spend()
        return result.execution

    def preflight(self, actions, submission, *, trace_name="pending_preflight"):
        """Use only the advertised read tool. The model still reviews feasible continuations."""
        args = {"actions": actions}
        if self.preview_validator is None or not self.preview_validator.is_valid(args):
            return None
        try:
            preview = self.query("preview_motion", args)
        except RejectedAction as error:
            preview = {"feasible": False, "rejection": error.report()}
        if isinstance(preview, ToolResult):
            preview = preview.data
        if not isinstance(preview, dict) or "feasible" not in preview:
            return None
        if preview.get("native_tick", self.ticks) != self.ticks:
            preview = {"feasible": False, "rejection": {"rejected": "stale_motion_preview"}}
        ticks = preview.get("motion_ticks")
        if preview["feasible"] and type(ticks) is int and ticks > self.job["max_ticks"] - self.ticks:
            preview = {"feasible": False, "motion_ticks": ticks,
                       "rejection": {"rejected": "pending_motion_exceeds_remaining_ticks"}}
        summary = {k: preview[k] for k in ("feasible", "motion_ticks", "rejection", "retained_for_same_tick_submission")
                   if k in preview}
        trace_event(self.trace, trace_name, {"submission": submission, "tick": self.ticks,
                                             "result": summary})
        return summary

    @staticmethod
    def _condense_candidate_rejection(cid, screen):
        rej = screen.get("rejection") if isinstance(screen.get("rejection"), dict) else {}
        code = rej.get("rejected") or screen.get("rejected") or "candidate_preflight_rejected"
        diag = {"id": cid, "feasible": False, "rejected": str(code)[:160]}
        for field in ("stage", "arm", "link", "obstacle", "reason", "recovery"):
            value = rej.get(field)
            if value is not None:
                diag[field] = value[:240] if isinstance(value, str) else value
        if "motion_ticks" in screen and type(screen["motion_ticks"]) is int:
            diag["motion_ticks"] = screen["motion_ticks"]
        return diag

    def _screen_trajectory_candidate(self, candidate, submission, *, pending=None):
        check_running(self.output, self.deadline)
        self.trajectory_candidates_screened += 1
        groups = candidate["groups"]
        first_actions = groups[0]["actions"]
        remaining = self.job["max_ticks"] - self.ticks
        env_screen = getattr(self.env, "preview_trajectory_candidate", None)
        if callable(env_screen):
            t0 = time.monotonic()
            try:
                with measure_seconds(self.query_seconds, "preview_motion"):
                    try:
                        preview = env_screen(groups, max_ticks=remaining, pending=pending)
                    except TypeError:
                        preview = env_screen(groups, max_ticks=remaining)
            except RejectedAction as error:
                preview = {"feasible": False, "rejection": error.report()}
            finally:
                self._record_heavy_tool_spend("preview_motion", time.monotonic() - t0)
            if isinstance(preview, ToolResult):
                preview = preview.data
            if isinstance(preview, dict) and "feasible" in preview:
                if preview.get("native_tick", self.ticks) != self.ticks:
                    preview = {"feasible": False, "rejection": {"rejected": "stale_motion_preview"}}
                ticks = preview.get("motion_ticks")
                if preview["feasible"] and type(ticks) is int and ticks > remaining:
                    preview = {"feasible": False, "motion_ticks": ticks,
                               "rejection": {"rejected": "pending_motion_exceeds_remaining_ticks"}}
                summary = {k: preview[k] for k in ("feasible", "motion_ticks", "rejection",
                                                   "retained_for_same_tick_submission", "screened")
                           if k in preview}
                trace_event(self.trace, "candidate_preflight", {
                    "submission": submission, "tick": self.ticks, "candidate_id": candidate["id"],
                    "result": summary,
                })
                return summary
        preflight = self.preflight(first_actions, submission, trace_name="candidate_preflight")
        if preflight is not None:
            return preflight
        return {"feasible": True, "screened": False}

    def _observe_screen_failure(self, actions, screen):
        if not isinstance(screen, dict) or screen.get("feasible") is not False:
            return
        rejection = screen.get("rejection") or screen
        if isinstance(rejection, dict):
            arm = self.motion_failures.observe(actions, rejection, self.visible_candidates)
            if arm:
                self._arm_fail_streak[arm] = self._arm_fail_streak.get(arm, 0) + 1

    def _select_trajectory_candidate(self, plan, submission):
        rejected_candidates = []
        pending = {}
        screen_started = time.monotonic()
        raw_budget = self.job.get("candidate_screening_max_seconds", 30.0)
        screen_budget = float(raw_budget) if type(raw_budget) in (int, float) else 30.0
        if screen_budget > 0.0 and self.tick_heavy_seconds >= 45.0:
            screen_budget = min(screen_budget, 15.0)
        min_screened = 2
        screened_uncached = 0
        for index, candidate in enumerate(plan["candidates"]):
            first_actions = candidate["groups"][0]["actions"]
            uses_confirm = any(isinstance(a, dict) and a.get("confirm_collision") for a in first_actions)
            cache_key = None if uses_confirm else arguments_key(first_actions)
            if cache_key is not None and cache_key in self._rejected_candidate_preflights:
                cached_screen = self._rejected_candidate_preflights[cache_key]
                trace_event(self.trace, "candidate_preflight", {
                    "submission": submission, "tick": self.ticks, "candidate_id": candidate["id"],
                    "cached": True, "result": cached_screen,
                })
                rejected_candidates.append(self._condense_candidate_rejection(candidate["id"], cached_screen))
                continue
            if (screen_budget > 0.0 and screened_uncached >= min_screened
                    and (time.monotonic() - screen_started) >= screen_budget):
                budget_screen = {
                    "feasible": False,
                    "rejection": {
                        "rejected": "candidate_screening_budget_exceeded",
                        "reason": (
                            f"Candidate screening exceeded {screen_budget:.0f}s budget after {screened_uncached} "
                            "uncached checks; submit fewer distinct candidates or isolate a simpler recovery move."
                        ),
                    },
                }
                for remaining_cand in plan["candidates"][index:]:
                    rejected_candidates.append(
                        self._condense_candidate_rejection(remaining_cand["id"], budget_screen)
                    )
                break
            pending_before = set(pending)
            screen = self._screen_trajectory_candidate(candidate, submission, pending=pending)
            screened_uncached += 1
            if screen.get("feasible") is True:
                if index > 0:
                    self.trajectory_candidate_fallbacks += 1
                return candidate, rejected_candidates, screen
            self._observe_screen_failure(first_actions, screen)
            rej_code = (
                screen.get("rejection", {}).get("rejected")
                if isinstance(screen.get("rejection"), dict)
                else None
            )
            if (cache_key is not None and set(pending) == pending_before
                    and rej_code not in ("stale_motion_preview", "wall_clock_budget", "candidate_screening_budget_exceeded")):
                self._rejected_candidate_preflights[cache_key] = screen
            rejected_candidates.append(self._condense_candidate_rejection(candidate["id"], screen))
        if pending:
            publish = getattr(self.env, "publish_pending_candidate_confirmations", None)
            if callable(publish):
                publish(self.ticks, pending)
        return None, rejected_candidates, None

    def _prepare_trajectory_submission(self, args, request):
        self._validate_tool_args("submit_trajectory", args, self._active_validators)
        validate_trajectory_plan(args, self.spec.simultaneous_key, getattr(self.spec, "solo_action_schemas", ()))
        selected, rejected_candidates, screen = self._select_trajectory_candidate(args, request)
        selection = {"selected": selected, "rejected_candidates": rejected_candidates, "screen": screen}
        logged_input = {**args, "groups": selected["groups"]} if selected is not None else args
        return logged_input, selection

    def review(self, groups, execution, submission, preflight=None, *, observation=None, gate_result=None, call_index=None):
        if observation is None:
            observation = self.observe()
        context = {"mode": "checkpoint", "task": self.spec.instruction, "native_tick": self.ticks,
                   "remaining_ticks": self.job["max_ticks"] - self.ticks,
                   "observation": observation.state, "image_names": [image.name for image in observation.images],
                   "finished_group": groups[0], "execution": compact_action_receipt(execution),
                   "pending_group": groups[1], "feedback": asdict(self.feedback),
                   "physical_progress": self.progress.context(), **self.refresh_recovery()}
        if preflight is not None:
            context["pending_preflight"] = preflight
        if gate_result is not None:
            context["deterministic_gate"] = gate_result
        calls = []
        try:
            calls = self.request(context, observation.images, [CHECKPOINT])
            name, args = calls[0]
            if len(calls) == 1 and name == CHECKPOINT.name and Draft202012Validator(CHECKPOINT.schema).is_valid(args):
                verdict = checkpoint_verdict(args, context)
            else:
                verdict = {"decision": "REPLAN", "reason": "Invalid checkpoint response."}
        except RetryablePolicyError as error:
            verdict = {"decision": "REPLAN", "reason": str(error)}
        trace_row = {"request": self.policy.usage["api_calls"],
                     "submission": submission, "tick": self.ticks, "calls": calls, **verdict}
        if call_index is not None:
            trace_row["call_index"] = call_index
        if gate_result is not None:
            trace_row["deterministic_gate"] = gate_result
        trace_event(self.trace, "checkpoint", trace_row)
        return verdict

    def trajectory(self, plan, submission, *, candidate_selection=None, call_index=None):
        binding = {"call_index": call_index} if call_index is not None else {}
        if candidate_selection is None and "candidates" in plan and "groups" not in plan:
            validate_trajectory_plan(plan, self.spec.simultaneous_key, getattr(self.spec, "solo_action_schemas", ()))
            selected, rejected_candidates, screen = self._select_trajectory_candidate(plan, submission)
            candidate_selection = {"selected": selected, "rejected_candidates": rejected_candidates, "screen": screen}
        if candidate_selection is not None:
            selected = candidate_selection["selected"]
            rejected_candidates = candidate_selection["rejected_candidates"]
            screen = candidate_selection["screen"]
            trace_event(self.trace, "candidate_selection", {
                "request": submission,
                "tick": self.ticks,
                "selected_candidate_id": selected["id"] if selected is not None else None,
                "candidates_checked": len(rejected_candidates) + (1 if selected is not None else 0),
                "rejected_candidates": rejected_candidates,
            })
            if selected is None:
                failure = {
                    "rejected": "all_trajectory_candidates_rejected",
                    "selected_candidate_id": None,
                    "candidates_checked": len(plan["candidates"]),
                    "rejected_candidates": rejected_candidates,
                    "applied_ticks": 0,
                    "recovery": "Review rejected_candidates diagnostics and adjust pose, arm, grasp, or waypoints.",
                }
                self.failed_moves.append({
                    "input": {"candidates": [c["id"] for c in plan["candidates"]]},
                    "rejected": "all_trajectory_candidates_rejected",
                    "rejected_candidates": rejected_candidates,
                })
                return failure
            groups = selected["groups"]
        else:
            validate_trajectory_plan(plan, self.spec.simultaneous_key, getattr(self.spec, "solo_action_schemas", ()))
            groups = plan["groups"]
        if "memory" in plan:
            self.note(plan["memory"])
        results = []
        checkpoints_log = []
        report = {"groups": results}
        if candidate_selection is not None:
            report["selected_candidate_id"] = candidate_selection["selected"]["id"]
            if candidate_selection["rejected_candidates"]:
                report["rejected_candidates"] = candidate_selection["rejected_candidates"]
            screen = candidate_selection["screen"]
            if isinstance(screen, dict) and type(screen.get("motion_ticks")) is int:
                report["selected_candidate_preflight_ticks"] = screen["motion_ticks"]
        if len(groups) == 1 and groups[0].get("expectation"):
            report["expectation_for_next_observation"] = groups[0]["expectation"]
        for number, group in enumerate(groups, 1):
            before = self.ticks
            execution = self.execute(group["actions"])
            results.append(execution)
            self.record_result("group_result", {**binding, "request": submission, "group": number, "before_tick": before,
                               "after_tick": self.ticks, "actions": group["actions"], "result": execution})
            if number == len(groups):
                if len(groups) >= 2 and isinstance(group.get("expectation"), str) and group["expectation"].strip():
                    report["expectation_for_next_observation"] = group["expectation"]
                break
            next_group = groups[number]
            if ("rejected" in execution or execution.get("interrupted") or execution.get("arrived") is False
                    or self.feedback.terminated or self.feedback.truncated or self.ticks >= self.job["max_ticks"]):
                report["pending_discarded"] = True
                break
            if (self.spec.observation.get("candidate_id_scope") == "current_native_tick" and self.ticks > before
                    and any("candidate_id" in action for action in next_group["actions"])):
                report.update(pending_discarded=True, pending_discard_reason="candidate_expired_after_first_group")
                break
            preflight = self.preflight(next_group["actions"], submission)
            if preflight is not None and preflight["feasible"] is not True:
                self._observe_screen_failure(next_group["actions"], preflight)
                report.update(pending_discarded=True, pending_discard_reason="pending_preflight_rejected",
                              pending_preflight=preflight)
                break
            gate = group.get("gate")
            if gate is not None:
                observation = self.observe(include_images=False)
                gate_verdict = evaluate_deterministic_gate(
                    gate, execution, self.progress.context(), observation.state,
                    actions=group["actions"],
                    next_actions=next_group["actions"],
                )
                if gate_verdict["passed"]:
                    self.deterministic_checkpoints_passed += 1
                    trace_event(self.trace, "checkpoint", {
                        **binding, "request": submission, "submission": submission, "tick": self.ticks,
                        "calls": [], **gate_verdict,
                    })
                    report["checkpoint"] = gate_verdict
                    checkpoints_log.append(gate_verdict)
                    if len(groups) > 2:
                        report["checkpoints"] = checkpoints_log
                    continue
                self.deterministic_checkpoints_failed += 1
                if gate.get("on_fail", "replan") == "checkpoint":
                    if not observation.images:
                        observation = self.observe(include_images=True)
                    try:
                        verdict = self.review(
                            [group, next_group], execution, submission, preflight,
                            observation=observation, gate_result=gate_verdict, call_index=call_index,
                        )
                    except RolloutLimit as error:
                        trace_event(self.trace, "checkpoint_discarded", {"submission": submission, "tick": self.ticks,
                                    "reason": str(error)})
                        raise
                    combined = {**verdict, "deterministic_gate": gate_verdict}
                    report["checkpoint"] = combined
                    checkpoints_log.append(combined)
                    if len(groups) > 2:
                        report["checkpoints"] = checkpoints_log
                    if verdict["decision"] != "CONTINUE":
                        report["pending_discarded"] = True
                        break
                    continue
                trace_event(self.trace, "checkpoint", {
                    **binding, "request": submission, "submission": submission, "tick": self.ticks,
                    "calls": [], **gate_verdict,
                })
                report["checkpoint"] = gate_verdict
                checkpoints_log.append(gate_verdict)
                if len(groups) > 2:
                    report["checkpoints"] = checkpoints_log
                report["pending_discarded"] = True
                report["pending_discard_reason"] = "deterministic_gate_failed"
                break
            try:
                verdict = self.review([group, next_group], execution, submission, preflight, call_index=call_index)
            except RolloutLimit as error:
                trace_event(self.trace, "checkpoint_discarded", {"submission": submission, "tick": self.ticks,
                            "reason": str(error)})
                raise
            report["checkpoint"] = verdict
            checkpoints_log.append(verdict)
            if len(groups) > 2:
                report["checkpoints"] = checkpoints_log
            if verdict["decision"] != "CONTINUE":
                report["pending_discarded"] = True
                break
        return report

    @staticmethod
    def _explain_schema_error(invalid, schema):
        """Unwrap opaque oneOf/anyOf schema rejections into concise, actionable field diagnostics."""
        path = list(invalid.absolute_path)
        details = {"argument_path": path, "constraint": invalid.validator}
        message = invalid.message[:500]

        def _extract_required_keys(node):
            found = []
            if isinstance(node, dict):
                req = node.get("required")
                if isinstance(req, list):
                    found.extend(k for k in req if isinstance(k, str))
                for key in ("anyOf", "oneOf", "allOf"):
                    if isinstance(node.get(key), list):
                        for item in node[key]:
                            found.extend(_extract_required_keys(item))
            return list(dict.fromkeys(found))

        if isinstance(invalid.instance, dict) and isinstance(invalid.schema, dict):
            fields = _field_diagnostics(invalid)
            if fields is not None:
                message, info = fields
                return message, {**details, **info}

        if invalid.validator in ("oneOf", "anyOf") and isinstance(invalid.instance, dict):
            inst = invalid.instance
            kind = inst.get("kind")
            branches = invalid.schema.get(invalid.validator) if isinstance(invalid.schema, dict) else None
            matched_branch = None
            if isinstance(kind, str) and isinstance(branches, list):
                for br in branches:
                    if not isinstance(br, dict):
                        continue
                    k_spec = (br.get("properties") or {}).get("kind")
                    if isinstance(k_spec, dict) and (
                        k_spec.get("const") == kind
                        or (isinstance(k_spec.get("enum"), list) and kind in k_spec["enum"])
                    ):
                        matched_branch = br
                        break
            if matched_branch is not None:
                sub_errors = list(Draft202012Validator(matched_branch).iter_errors(inst))
                if sub_errors:
                    sub = sub_errors[0]
                    details["action_kind"] = kind
                    details["sub_constraint"] = sub.validator
                    if sub.validator == "not" and isinstance(sub.schema, dict):
                        forbidden = [k for k in _extract_required_keys(sub.schema.get("not")) if k in inst]
                        trigger = []
                        if_node = matched_branch.get("if")
                        if isinstance(if_node, dict):
                            trigger = [k for k in _extract_required_keys(if_node) if k in inst]
                        if forbidden:
                            details["conflicting_fields"] = forbidden
                            if trigger:
                                details["trigger_fields"] = trigger
                                message = (
                                    f"Invalid field combination for kind={kind!r}: "
                                    f"{', '.join(trigger)} cannot be combined with {', '.join(forbidden)}."
                                )
                            else:
                                message = f"Disallowed field combination for kind={kind!r}: {', '.join(forbidden)}."
                            details["recovery"] = (
                                "Omit the incompatible field(s) or split the operation into sequential trajectory groups."
                            )
                        else:
                            message = f"Invalid field combination for kind={kind!r}: {sub.message[:300]}"
                    elif sub.validator == "propertyNames" or "propertyNames" in sub.schema_path:
                        bad_key = sub.instance if isinstance(sub.instance, str) else None
                        allowed = (
                            sub.validator_value
                            if isinstance(sub.validator_value, list)
                            else (sub.schema.get("enum") if isinstance(sub.schema, dict) else None)
                        )
                        if bad_key:
                            details["invalid_field"] = bad_key
                        if isinstance(allowed, list):
                            details["allowed_fields"] = allowed
                            message = f"Field {bad_key!r} is not allowed for kind={kind!r}. Allowed: {', '.join(map(str, allowed))}."
                        else:
                            message = f"Field {bad_key!r} is not allowed for kind={kind!r}."
                        details["recovery"] = f"Remove {bad_key!r} or use only fields allowed for kind={kind!r}."
                    elif sub.validator in ("required", "dependentRequired"):
                        trigger = []
                        cond_nodes = []
                        if isinstance(matched_branch.get("if"), dict):
                            cond_nodes.append(matched_branch)
                        if isinstance(matched_branch.get("allOf"), list):
                            cond_nodes.extend(n for n in matched_branch["allOf"] if isinstance(n, dict) and isinstance(n.get("if"), dict))
                        for node in cond_nodes:
                            if_keys = [k for k in _extract_required_keys(node.get("if")) if k in inst]
                            then_req = _extract_required_keys(node.get("then"))
                            if if_keys and any(k not in inst for k in then_req):
                                trigger.extend(k for k in if_keys if k not in trigger)
                        if trigger:
                            details["trigger_fields"] = trigger
                            message = f"Invalid kind={kind!r}: {sub.message[:300]} (required when {', '.join(trigger)} is set)."
                            details["recovery"] = (
                                f"Supply the required field(s) alongside {', '.join(trigger)} "
                                f"(e.g. pass explicit pose instead of relative_pose/grasp_center_pose), or omit {', '.join(trigger)}."
                            )
                        else:
                            message = f"Invalid kind={kind!r}: {sub.message[:350]}"
                            details["recovery"] = f"Supply the required fields for kind={kind!r} (or omit dependent optional fields)."
                    elif sub.validator == "enum":
                        bad_field = ".".join(map(str, sub.absolute_path)) if sub.absolute_path else None
                        allowed = sub.validator_value if isinstance(sub.validator_value, list) else None
                        if bad_field:
                            details["invalid_field"] = bad_field
                        if allowed is not None:
                            details["allowed_values"] = allowed[:20]
                            preview = ", ".join(map(str, allowed[:12])) + ("..." if len(allowed) > 12 else "")
                            if bad_field:
                                message = f"Invalid {bad_field!r}={sub.instance!r} for kind={kind!r}. Allowed: {preview}."
                            else:
                                message = f"Invalid value {sub.instance!r} for kind={kind!r}. Allowed: {preview}."
                        else:
                            message = f"Invalid kind={kind!r}: {sub.message[:350]}"
                        branch_req = set(matched_branch.get("required") or ())
                        if bad_field and bad_field not in branch_req:
                            details["recovery"] = (
                                f"Use one of the allowed {bad_field!r} values for kind={kind!r}, "
                                f"or omit optional {bad_field!r} when targeting an articulated/non-listed object."
                            )
                        else:
                            details["recovery"] = f"Use one of the allowed values for kind={kind!r}."
                    elif sub.validator == "oneOf" and isinstance(sub.schema, dict) and isinstance(sub.schema.get("oneOf"), list):
                        modes = [
                            _extract_required_keys(b)
                            for b in sub.schema["oneOf"]
                            if isinstance(b, dict)
                        ]
                        mode_names = [m[0] for m in modes if m]
                        present = [m for m in mode_names if m in inst]
                        if len(present) > 1:
                            message = f"kind={kind!r} accepts only one target mode, got conflicting {present}."
                        elif not present and mode_names:
                            message = f"kind={kind!r} requires exactly one of {mode_names}."
                        else:
                            # Matched target mode failed an inner constraint (e.g. propertyNames on relative_pose/candidate_id)
                            inner = None
                            for b in sub.schema["oneOf"]:
                                if isinstance(b, dict) and any(k in inst for k in _extract_required_keys(b)):
                                    errs = list(Draft202012Validator(b).iter_errors(inst))
                                    if errs:
                                        inner = errs[0]
                                        break
                            if inner is not None and (inner.validator == "propertyNames" or "propertyNames" in inner.schema_path):
                                bad_key = inner.instance
                                allowed = (
                                    inner.validator_value
                                    if isinstance(inner.validator_value, list)
                                    else (inner.schema.get("enum") if isinstance(inner.schema, dict) else None)
                                )
                                message = f"Field {bad_key!r} is not allowed with {present} in kind={kind!r}."
                                if isinstance(allowed, list):
                                    details["allowed_fields"] = allowed
                            else:
                                message = f"Invalid kind={kind!r}: {(inner.message if inner else sub.message)[:350]}"
                        details["recovery"] = f"Use a single valid field combination for kind={kind!r}."
                    else:
                        message = f"Invalid kind={kind!r}: {sub.message[:400]}"
            return message, details

        if len(path) == 1 and path[0] in schema.get("properties", {}):
            prop = schema["properties"][path[0]]
            if "type" in prop:
                details["expected_type"] = prop["type"]
            if path[0] not in schema.get("required", []):
                details["recovery"] = ("Use the declared JSON type for this property. "
                                       "If the operation permits its default, omit the property.")
        return message, details

    def _validate_tool_args(self, name, args, validators):
        if name not in validators:
            detail = args.get("error", "Unknown or disabled tool.") if isinstance(args, dict) else "Unknown or disabled tool."
            raise RejectedAction(detail)
        invalid = next(validators[name].iter_errors(args), None)
        if invalid is not None:
            message, details = self._explain_schema_error(invalid, validators[name].schema)
            raise RejectedAction(message, **details)

    def _record_read_side_effects(self, name, args, result, serialized, request, call_index, *, batch=False, origin=None):
        model_result = result
        if name in self._active_read_names and isinstance(result, dict) and name != READ_QUERY_RESULT.name:
            if name in ("propose_edge_grasp", "propose_grasp", "propose_hand_grasp", "plan_pick_and_place", "propose_functional_transfer"):
                prop_label = args.get("label") if isinstance(args, dict) and isinstance(args.get("label"), str) else None
                has_cands = bool(
                    result.get("candidates")
                    or result.get("options")
                    or result.get("partial_candidates")
                    or result.get("pickup_only_candidates")
                    or result.get("feasible") is True
                )
                pkey = (name, prop_label)
                if has_cands and not result.get("time_budget_exhausted"):
                    self._empty_proposal_streak.pop(pkey, None)
                elif not has_cands or result.get("time_budget_exhausted") is True:
                    self._empty_proposal_streak[pkey] = self._empty_proposal_streak.get(pkey, 0) + 1
            if name == "inspect_geometry":
                self.remember_joint_inventory(args, result, self.ticks)
            if name in ("propose_grasp", "propose_edge_grasp", "propose_hand_grasp", "compute_grasp", "compute_hand_grasp", "propose_functional_transfer", "propose_handover", "plan_pick_and_place"):
                self.remember_candidates(result, name, args)
            timing = environment_transfer_timing(self.env) if name in (
                "propose_grasp", "propose_edge_grasp", "propose_functional_transfer") else None
            evidence = planning_evidence(name, result, remaining_ticks=self.job["max_ticks"] - self.ticks,
                                         query=args, native_timing=timing,
                                         transfer_observations=self.transfer_timing_observations)
            if (self.query_cache is not None and name in PLANNING_TOOLS and len(serialized) > RECEIPT_LIMIT
                    and READ_QUERY_RESULT.name in self._active_validators):
                result_id = f"{self.ticks}/{request}/{call_index}"
                evidence = self.query_cache.planning_receipt(result_id, result, serialized, evidence, self.ticks)
                model_result = evidence
            if evidence:
                plan_row = {"tool": name, "input": args, "request": request, **evidence}
                if batch or origin is not None:
                    plan_row["call_index"] = call_index
                if origin is not None:
                    plan_row["origin"] = origin
                self.plan_results.append(plan_row)
        return model_result

    def _execute_program(self, args, request, skills, outcome):
        cfg = normalize_program_tool_config(self.job.get("program_tool"))
        if not cfg.enabled:
            raise RejectedAction("program_tool_disabled")
        if self.tick_heavy_seconds >= 60.0 or self.tick_heavy_calls >= 14:
            tight_calls = min(cfg.max_heavy_tool_calls, 4) if cfg.max_heavy_tool_calls is not None else None
            tight_secs = min(cfg.max_heavy_tool_seconds, 12.0) if cfg.max_heavy_tool_seconds is not None else None
            cfg = replace(cfg, max_heavy_tool_calls=tight_calls, max_heavy_tool_seconds=tight_secs)
        allowed = allowed_program_tools(
            cfg, self._active_validators.keys(), action_name=self.spec.action.name,
        )
        self.program_executions += 1
        sub_counter = 0

        def host_call(sub_name, sub_args):
            nonlocal sub_counter
            idx = sub_counter
            sub_counter += 1
            self.program_subcalls += 1
            call_tag = f"p{idx}"
            before = self.ticks
            row = {
                "request": request,
                "tool": sub_name,
                "input": sub_args,
                "before_tick": before,
                "call_index": call_tag,
                "program_call_index": idx,
                "origin": "program",
            }
            rejected_exc = None
            candidate_selection = None
            if sub_name == "submit_trajectory" and isinstance(sub_args, dict) and "candidates" in sub_args:
                try:
                    logged_input, candidate_selection = self._prepare_trajectory_submission(sub_args, request)
                    row["input"] = logged_input
                except RejectedAction as error:
                    rejected_exc = error
            trace_event(self.trace, "decision", row)
            if rejected_exc is not None:
                result = rejected_exc.report()
            else:
                try:
                    if candidate_selection is None:
                        self._validate_tool_args(sub_name, sub_args, self._active_validators)
                    first_image = len(self.attachments)
                    result = (
                        self.trajectory(row["input"], request, candidate_selection=candidate_selection, call_index=call_tag)
                        if sub_name == "submit_trajectory"
                        else self.dispatch(sub_name, sub_args, request, skills, outcome)
                    )
                    if len(self.attachments) > first_image:
                        pictures = [
                            replace(image, name=f"Program {idx + 1} ({sub_name}): {image.name}")
                            for image in self.attachments[first_image:]
                        ]
                        self.attachments[first_image:] = pictures
                        row["images"] = [image.name for image in pictures]
                except RejectedAction as error:
                    rejected_exc = error
                    result = error.report()
            serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
            if rejected_exc is None:
                self._record_read_side_effects(
                    sub_name, sub_args, result, serialized, request, call_tag, origin="program",
                )
            row.update(after_tick=self.ticks, result=result)
            self.record_result("result", row)
            if rejected_exc is not None:
                raise rejected_exc
            return result

        def should_stop():
            if self.feedback.terminated:
                return "episode_terminated"
            if self.feedback.truncated:
                return "episode_truncated"
            if self.ticks >= self.job["max_ticks"]:
                return "environment_step_budget"
            return None

        runner = ProgramRunner(
            cfg,
            allowed,
            host_call,
            should_stop=should_stop,
            check_running=lambda: check_running(self.output, self.deadline),
        )
        with measure_seconds(self.timing_seconds, "program_execution"):
            return runner.run(args["source"], timeout_s=args.get("timeout_s"), deadline=self.deadline)

    def dispatch(self, name, args, request, skills, outcome):
        if name == PROGRAM_TOOL:
            return self._execute_program(args, request, skills, outcome)
        if name == self.spec.action.name:
            return self.execute([args])
        if name == "submit_trajectory":
            return self.trajectory(args, request)
        if name == END.name:
            model_outcome = args.get("outcome", "blocked")
            if (model_outcome == "blocked"
                    and self._premature_blocked_rejections < 1
                    and not self._last_obs_env_failed
                    and not self._saw_missing_collision_geometry):
                remaining_ticks = self.job.get("max_ticks", 0) - self.ticks
                remaining_wall_s = max(0, int(self.deadline - time.monotonic()))
                policy_usage = getattr(self.policy, "usage", None) if self.policy is not None else None
                used_calls = (policy_usage.get("api_calls", 0) if isinstance(policy_usage, dict) else 0) + self.prior_usage.get("api_calls", 0)
                max_calls = self.job.get("max_api_calls")
                remaining_calls = (max_calls - used_calls) if isinstance(max_calls, int) else 999
                if remaining_ticks >= 1500 and remaining_wall_s >= 300 and remaining_calls >= 8:
                    self._premature_blocked_rejections += 1
                    return {
                        "rejected": "premature_end_attempt",
                        "remaining_ticks": remaining_ticks,
                        "remaining_wall_seconds": remaining_wall_s,
                        "remaining_api_calls": remaining_calls,
                        "recovery": (
                            f"Substantial budget remains ({remaining_ticks} ticks, {remaining_wall_s}s wall, "
                            f"{remaining_calls} turns) and no forbid/failure rule was triggered. Do not abandon "
                            "a recoverable subgoal due to conservative tick estimates—continue from your latest "
                            "progress or pivot strategy (switch arm, clear a blocking movable obstacle, or use a "
                            "direct short move). Only call end_attempt(outcome='blocked') again if a genuine "
                            "non-budget physical impasse persists."
                        ),
                    }
            outcome.update(model_reason=args["reason"][:1000], model_outcome=model_outcome)
            if not self.spec.evaluator_bound and outcome["model_outcome"] == "completed":
                self.feedback = Feedback(terminated=True, reason="model_finished_unscored")
            else:
                self.feedback = Feedback(truncated=True, reason="model_ended_attempt")
            return {"reason": self.feedback.reason}
        if name == MEMORY.name:
            self.note(args["note"])
            return {"saved_at_tick": self.ticks}
        if name == "read_skill":
            self.skill = skills[args["name"]]
            return self.skill
        if name == READ_QUERY_RESULT.name and self.query_cache is not None:
            return self.query_cache.read(args["result_id"])
        if name == "inspect_failed_video" and self._prev_videos:
            return self._inspect_previous_video(args)
        if name == "replay_previous_steps" and self._prev_trajectory:
            return self._replay_previous_steps(args)
        if skills and name == "update_skill":
            try:
                receipt = apply_skill_update(self.job["skills_directory"], skills, args, self.skill_failures, self.output)
            except RejectedAction:
                raise
            except (OSError, ValueError) as error:
                raise RejectedAction("skill_update_failed", detail=str(error)) from error
            self.skill = skills[args["name"]]
            return receipt
        key = arguments_key(args)
        read_key = (name, key)
        self.read_calls += 1
        self.repeated_read_calls += int(read_key in self.reads_at_tick)
        self.reads_at_tick.add(read_key)
        cache = self.query_cache
        reply = cache.measurement_result(name, args, key) if cache is not None else None
        if reply is not None:
            self.geometry_cache_hits += 1
        else:
            reply = cache.planning_result(name, key, args) if cache is not None else None
            if reply is not None:
                self.planning_cache_hits += 1
            else:
                t0 = time.monotonic()
                try:
                    reply = self.query(name, args)
                finally:
                    if name in HEAVY_PLANNING_TOOLS:
                        self._record_heavy_tool_spend(name, time.monotonic() - t0)
                if cache is not None:
                    cache.remember_measurement(name, args, key, reply)
                    cache.remember_planning(name, key, reply, args)
                if name == "preview_motion" and args.get("actions"):
                    self._observe_screen_failure(args["actions"], reply.data if isinstance(reply, ToolResult) else reply)
        if isinstance(reply, ToolResult):
            self.attachments.extend(reply.images)
            return reply.data
        return reply

    def run(self, interface, skills, outcome, trace):
        self.spec, tools, validators = interface
        self.preview_validator = validators.get("preview_motion")
        tools = list(tools)
        validators = dict(validators)
        self.trace = trace
        agent_file = self.output / "attempt_agent.json"
        attempt_agent = json.loads(agent_file.read_text()) if agent_file.is_file() else None
        extra_prev_tools = self._init_previous_attempt(attempt_agent)
        for extra_tool in extra_prev_tools:
            if extra_tool.name not in validators:
                Draft202012Validator.check_schema(extra_tool.schema)
                tools.append(extra_tool)
                validators[extra_tool.name] = Draft202012Validator(extra_tool.schema)
        retry_plan = compact_retry_plan(attempt_agent)
        if (attempt_agent and attempt_agent.get("next_attempt") is not None
                and attempt_agent["next_attempt"].get("decision") == "retry"
                and self.memory is None and self.job.get("memory", True)):
            prior_memory = attempt_agent.get("previous_episode_memory")
            if isinstance(prior_memory, dict) and isinstance(prior_memory.get("note"), str) and prior_memory["note"].strip():
                self.memory = {"tick": prior_memory.get("tick"), "note": prior_memory["note"][:4000],
                               "from_previous_attempt": True}
        read_names = {tool.name for tool in self.spec.read_tools} & validators.keys()
        if READ_QUERY_RESULT.name in validators:
            read_names.add(READ_QUERY_RESULT.name)
        if skills:
            read_names.add("read_skill")
        if "inspect_failed_video" in validators:
            read_names.add("inspect_failed_video")
        self._active_validators = validators
        self._active_read_names = read_names
        warm_up = getattr(self.policy, "warm_up", None)
        if callable(warm_up) and not (self.feedback.terminated or self.feedback.truncated):
            try:
                try:
                    warm_up(tools, has_skills=bool(skills))
                except TypeError:
                    warm_up(tools)
            except Exception:
                pass
        while not (self.feedback.terminated or self.feedback.truncated):
            check_running(self.output, self.deadline)
            if self.ticks >= self.job["max_ticks"]:
                raise RolloutLimit("environment_step_budget")
            defer_obs_images = (
                callable(getattr(self.policy, "wants_observation_images", None))
                and callable(getattr(self.env, "observe_images", None))
            )
            if self._last_plan_tick == self.ticks:
                self.same_tick_turns += 1
            else:
                self._last_plan_tick = self.ticks
                self.same_tick_turns = 1
            observation = self.observe(include_images=not defer_obs_images)
            context = {"task": self.spec.instruction, "observation_spec": self.spec.observation,
                       "observation": observation.state, "feedback": asdict(self.feedback),
                       "native_tick": self.ticks, "episode_memory": self.memory, "active_skill": skill_for_prompt(self.skill),
                       "physical_progress": self.progress.context(), **self.placement_lookahead(observation.state, validators),
                       **self.refresh_recovery(),
                       "evaluator_bound": self.spec.evaluator_bound, "recent_decisions": list(self.history),
                       "rejected_moves_at_current_tick": list(self.failed_moves),
                       "planning_queries_at_current_tick": list(self.plan_results),
                       "remaining_ticks": self.job["max_ticks"] - self.ticks,
                       "remaining_api_calls": (self.job["max_api_calls"] - self.policy.usage["api_calls"]
                                               - self.prior_usage.get("api_calls", 0)),
                       "remaining_wall_seconds": max(0, int(self.deadline - time.monotonic()))}
            if self.same_tick_turns >= 3:
                context["same_tick_planning_turns"] = self.same_tick_turns
            if self.tick_heavy_calls >= 8 or self.tick_heavy_seconds >= 35.0:
                context["planning_budget_at_current_tick"] = {
                    "native_tick": self.ticks,
                    "heavy_calls": self.tick_heavy_calls,
                    "heavy_seconds": round(self.tick_heavy_seconds, 1),
                    "by_tool": dict(self.tick_heavy_by_tool),
                }
            base_drifts = self._articulated_base_drift(observation.state)
            if base_drifts:
                context["articulated_base_drift"] = base_drifts
            repeated_empty = [
                {"tool": t_name, "label": t_label, "empty_or_timeout_calls": cnt}
                for (t_name, t_label), cnt in sorted(self._empty_proposal_streak.items(), key=lambda kv: -kv[1])
                if cnt >= 2
            ]
            if repeated_empty:
                context["repeated_empty_proposals"] = repeated_empty[:4]
            unchanged = self.motion_failures.unchanged_progress()
            if unchanged:
                context["repeated_motion_without_reward_change"] = unchanged
            if self._rejected_candidate_preflights:
                # These are rejected plans at this exact state, never executed actions.
                failures = list(self._rejected_candidate_preflights.values())[-4:]
                context["screened_out_at_current_tick"] = [
                    {k: v for k, v in self._condense_candidate_rejection(None, screen).items()
                     if k not in ("id", "feasible")} for screen in failures
                ]
            repeated = self.motion_failures.warning()
            if repeated:
                context["repeated_motion_failure"] = repeated
            arm_lock = self._single_arm_lock_warning(observation.state)
            if arm_lock is not None:
                context["single_arm_lock_warning"] = arm_lock
            if self.spec.observation.get("navigation") and self.timed_ticks:
                context["stage_budget"] = stage_budget(context, self.timed_ticks, self.policy.usage["api_calls"],
                                                       self.timing_seconds, self.last_action_kind)
            if skills:
                context.update(skill_instructions=AGENT_INSTRUCTIONS, available_skills=skill_catalog(skills),
                               skill_failures=list(self.skill_failures.values())[-8:])
            if retry_plan is not None:
                context["retry_plan"] = retry_plan
            if self._prev_context is not None:
                history = replay_menu(self._prev_context, self._branch_steps, self._replay_rate,
                                      self.deadline - time.monotonic(), self.ticks)
                if history:
                    context["previous_attempt"] = history
                # Keep the original validators as a second line of defense.
                steps = history.get("replayable_steps")
                if self.ticks or steps == []:
                    tools = [t for t in tools if t.name != "replay_previous_steps"]
                elif steps and len(steps) < len(self._branch_steps):
                    for pos, tool in enumerate(tools):
                        if tool.name == "replay_previous_steps":
                            props = tool.schema["properties"]
                            arg = {**props["up_to_step"], "enum": steps}
                            schema = {**tool.schema, "properties": {**props, "up_to_step": arg}}
                            tools[pos] = Tool(tool.name, tool.description, schema)
                            break
            if self.batch_results:
                context["query_results"] = self.batch_results
                previous = self.batch_results[0]["request"]
                context["recent_decisions"] = [r for r in self.history if r["request"] != previous]
            latest = self.policy.usage["api_calls"]
            if self.query_cache is not None:
                fresh = [r for r in (*context["recent_decisions"], *self.batch_results) if r["request"] == latest]
                geometries = self.query_cache.geometry_context(self.ticks, fresh)
                if geometries:
                    context["geometry_at_current_tick"] = geometries
            for key in ("recent_decisions", "query_results"):
                if key in context:
                    context[key] = visible_rows(context[key], self.skill, self.query_cache, self.ticks, latest)
            if self.query_cache is not None:
                context["planning_queries_at_current_tick"] = visible_plans(
                    self.plan_results, (*context["recent_decisions"], *context.get("query_results", ())))
            obs_images = observation.images
            if defer_obs_images:
                try:
                    wants_images = bool(self.policy.wants_observation_images(context, tools))
                except TypeError:
                    wants_images = bool(self.policy.wants_observation_images(context))
                if wants_images:
                    with measure_seconds(self.timing_seconds, "observation"):
                        obs_images = tuple(self.env.observe_images() or ())
            rs = observation.state.get("reward_status") if isinstance(observation.state, dict) else None
            self._last_obs_env_failed = bool(isinstance(rs, dict) and rs.get("env_failed"))
            calls = self.request(context, (*obs_images, *self.attachments), tools)
            request = self.policy.usage["api_calls"]
            self.attachments.clear()
            self.batch_results = []
            batch = len(calls) > 1
            batch_names = [name for name, _ in calls]
            mixed = batch and (not set(batch_names) <= read_names | {MEMORY.name}
                               or batch_names.count(MEMORY.name) > 1
                               or (MEMORY.name in batch_names and MEMORY.name not in validators))
            batch_heavy_calls = 0
            batch_heavy_seconds = 0.0
            raw_pt_cfg = self.job.get("program_tool")
            if isinstance(raw_pt_cfg, dict):
                pt_cfg = normalize_program_tool_config(raw_pt_cfg)
                batch_heavy_max_calls = pt_cfg.max_heavy_tool_calls
                batch_heavy_max_secs = pt_cfg.max_heavy_tool_seconds
            else:
                batch_heavy_max_calls = DEFAULT_MAX_HEAVY_TOOL_CALLS
                batch_heavy_max_secs = DEFAULT_MAX_HEAVY_TOOL_SECONDS
            for index, (name, args) in enumerate(calls):
                check_running(self.output, self.deadline)
                row = {"request": request, "tool": name, "input": args, "before_tick": self.ticks}
                if batch:
                    row["call_index"] = index
                candidate_selection = None
                pre_error = None
                if not mixed and name == "submit_trajectory" and isinstance(args, dict) and "candidates" in args:
                    try:
                        logged_input, candidate_selection = self._prepare_trajectory_submission(args, request)
                        row["input"] = logged_input
                    except RejectedAction as error:
                        pre_error = error
                trace_event(trace, "decision", row)
                try:
                    if mixed:
                        raise RejectedAction("Independent registered reads may share one observation and one "
                                             "memory note. Submit actions, skill updates or termination alone.")
                    if pre_error is not None:
                        raise pre_error
                    if candidate_selection is None:
                        self._validate_tool_args(name, args, validators)
                    is_cached_heavy = (
                        batch and name in HEAVY_PLANNING_TOOLS and self.query_cache is not None
                        and self.query_cache.planning_result(name, arguments_key(args), args) is not None
                    )
                    heavy_exceeded = (
                        batch and name in HEAVY_PLANNING_TOOLS and not is_cached_heavy and batch_heavy_calls >= 1
                        and (
                            (batch_heavy_max_calls is not None and batch_heavy_calls >= batch_heavy_max_calls)
                            or (batch_heavy_max_secs is not None and batch_heavy_seconds >= batch_heavy_max_secs)
                        )
                    )
                    if heavy_exceeded:
                        result = {
                            "budget_exceeded": True,
                            "reason": "turn_planning_budget_exceeded",
                            "tool": name,
                            "batch_heavy_calls": batch_heavy_calls,
                            "batch_heavy_seconds": round(batch_heavy_seconds, 3),
                            "note": "Heavy planning budget for this direct batch was reached; use already-found candidates or switch strategy.",
                        }
                    else:
                        first_image = len(self.attachments)
                        t_call = time.monotonic()
                        try:
                            result = (
                                self.trajectory(row["input"], request, candidate_selection=candidate_selection)
                                if candidate_selection is not None
                                else self.dispatch(name, args, request, skills, outcome)
                            )
                        finally:
                            if batch and name in HEAVY_PLANNING_TOOLS and not is_cached_heavy:
                                batch_heavy_calls += 1
                                batch_heavy_seconds += max(0.0, time.monotonic() - t_call)
                        if batch and len(self.attachments) > first_image:
                            pictures = [replace(image, name=f"Query {index + 1} ({name}): {image.name}")
                                        for image in self.attachments[first_image:]]
                            self.attachments[first_image:] = pictures
                            row["images"] = [image.name for image in pictures]
                except RejectedAction as error:
                    result = error.report()
                serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
                if "scene_collision_geometry_missing" in serialized:
                    self._saw_missing_collision_geometry = True
                model_result = self._record_read_side_effects(
                    name, args, result, serialized, request, index, batch=batch,
                )
                row.update(after_tick=self.ticks, result=result)
                self.record_result("result", row)
                result_view = model_result
                public = {**row, "result": model_result}
                if (self.query_cache is not None and isinstance(result, dict) and "rejected" not in result
                        and ((name == "inspect_geometry" and "bounds" in result)
                             or (name == "fit_functional_feature" and arguments_key(args) in self.query_cache.features))):
                    public["geometry_cached"] = True
                elif (len(serialized) > RECEIPT_LIMIT and name not in ("read_skill", PROGRAM_TOOL)
                      and not (self.query_cache is not None and name in PLANNING_TOOLS)):
                    result_view = compact_action_receipt(result)
                summary = {**public, "result": result_view}
                self.history.append(summary)
                if batch or (name in read_names and len(serialized) > RECEIPT_LIMIT):
                    self.batch_results.append(public)


def _run_episode(environment, policy, job, output, deadline, *, resume=None, resume_hooks=None):
    episode = Episode(environment, policy, job, output, deadline)
    outcome = {"status": "running"}
    stage = "configuration"
    bound = job.get("instruction") is None
    try:
        check_running(output, deadline)
        modes = capability_request(environment, job)
        skills = load_skills(job.get("skills_directory"))
        configure_tools = getattr(environment, "configure_tools", None)
        if configure_tools is not None:
            configure_tools([k for k, mode in modes.items() if mode])
        if resume is None:
            stage = "scene_reset"
            reset_args = {"deadline": deadline}
            if accepts_instruction(environment):
                reset_args["instruction"] = job.get("instruction")
            episode.feedback = environment.reset(job["seed"], **reset_args)
        else:
            stage = "prefix_replay"
            if resume_hooks is None and callable(DEFAULT_RESUME_HOOKS_FACTORY):
                resume_hooks = DEFAULT_RESUME_HOOKS_FACTORY()
            if not isinstance(resume_hooks, dict):
                raise RuntimeError("resume requires environment-supplied resume_hooks")
            source, tick = resume
            prefix = resume_hooks["resume_boundary"](source, tick, job)
            episode.prior_usage = prefix["prefix_model_usage"]
            outcome.update(mode="resume", resume={"source": str(source),
                                                  **{key: value for key, value in prefix.items() if key != "memory"}})
            if (episode.prior_usage["api_calls"] >= job["max_api_calls"]
                    or episode.prior_usage["reported_tokens"] >= job["max_reported_tokens"]):
                raise RolloutLimit("original_policy_budget_exhausted_at_resume_boundary")
            started = time.monotonic()
            proof = resume_hooks["replay_controls"](environment, source, job, output, deadline, at_tick=tick)
            outcome["resume"].update(verification=proof, replay_seconds=time.monotonic() - started)
            episode.ticks = proof["applied_ticks"]
            if proof["status"] != "finished":
                raise ValueError(proof["reason"])
            episode.restore_progress(source, tick, resume_hooks=resume_hooks)
            episode.memory = prefix["memory"]
            episode.feedback = Feedback(details={"resumed_at_tick": tick,
                                                  "scope": "measured_replay_boundary_with_fresh_planning_state"})
        stage = "interface"
        if not (episode.feedback.terminated or episode.feedback.truncated) or job.get("instruction") is not None:
            interface = prepare_interface(environment, job, output, modes, skills)
            create_audit = getattr(environment, "create_gripper_audit", None)
            if callable(create_audit):
                episode.gripper_audit = create_audit()
                if episode.gripper_audit is not None and resume is not None:
                    episode.gripper_audit.restore(*resume)
            bind_progress = getattr(environment, "bind_physical_progress", None)
            if callable(bind_progress):
                bind_progress(episode.progress)
            sync_progress = getattr(environment, "sync_physical_progress", None)
            if callable(sync_progress):
                sync_progress(episode.progress.context())
            if episode.resumed_placement_queries:
                _restore_placement_queries(environment, episode.resumed_placement_queries, interface[2])
            spec = interface[0]
            bound = spec.evaluator_bound
            outcome.update(instruction=spec.instruction, evaluator_bound=bound)
        if not bound:
            episode.feedback = replace(episode.feedback, success=None)
        if not (episode.feedback.terminated or episode.feedback.truncated):
            stage = "policy_rollout"
            with (output / "decisions.jsonl").open("x", buffering=1) as trace:
                physics_start = _physics_seconds(environment)
                try:
                    episode.run(interface, skills, outcome, trace)
                finally:
                    episode._close_previous_video_readers()
                    physics_end = _physics_seconds(environment)
                    if physics_start is not None and physics_end is not None:
                        episode.timing_seconds["physics_within_action"] = physics_end - physics_start
        outcome.update(status="stopped" if episode.feedback.truncated else "finished", reason=episode.feedback.reason)
    except RolloutLimit as error:
        outcome.update(status="stopped", reason=str(error))
        episode.feedback = Feedback(truncated=True, reason=str(error), details=episode.feedback.details)
    except Exception as error:
        outcome.update(status="failed", reason=str(error), error_type=type(error).__name__, failure_stage=stage)
    finally:
        try:
            recording = environment.finish()
        except Exception as error:
            recording = {"complete": False, "error": f"{type(error).__name__}: {error}"}
    if recording.get("complete") is not True and outcome["status"] == "finished":
        outcome["task_reason"] = outcome["reason"]
        outcome.update(status="failed", reason="incomplete_recording", failure_stage="recording")
    final_reward_status = None
    try:
        inspect_reward = getattr(environment, "inspect_reward_status", None)
        if callable(inspect_reward):
            cand_status = inspect_reward()
            if isinstance(cand_status, dict):
                final_reward_status = cand_status
    except Exception:
        final_reward_status = None
    if final_reward_status is None and isinstance(episode.last_reward_status, dict):
        final_reward_status = episode.last_reward_status
    if episode._replay_choice is not None:
        outcome["replay_choice"] = episode._replay_choice
    if episode.gripper_audit is not None:
        outcome["gripper_cycle_observations"] = episode.gripper_audit.report()
    if final_reward_status is not None:
        outcome["reward_status"] = final_reward_status
    if recording.get("complete") is True:
        boundaries = aligned_boundaries(output, episode._replay_boundaries)
        if boundaries is not None:
            outcome["replay_boundaries"] = boundaries
    feedback, ticks = episode.feedback, episode.ticks
    outcome.update(
        task_success=feedback.success, feedback=asdict(feedback), actions=episode.actions,
        physical_progress=episode.progress.context(),
        acknowledged_ticks=ticks, environment_ticks=recording.get("native_ticks", ticks),
        recording=recording, model_usage=policy.usage,
        timing_seconds={**episode.timing_seconds, "read_tools": episode.query_seconds},
        interaction_metrics={
            "environment_read_calls": episode.read_calls,
            "repeated_environment_reads_at_same_tick": episode.repeated_read_calls,
            "geometry_cache_hits": episode.geometry_cache_hits,
            **({"planning_cache_hits": episode.planning_cache_hits} if episode.planning_cache_hits else {}),
            "policy_calls_per_executed_group": policy.usage["api_calls"] / episode.actions if episode.actions else None,
            "deterministic_checkpoints_passed": episode.deterministic_checkpoints_passed,
            "deterministic_checkpoints_failed": episode.deterministic_checkpoints_failed,
            "program_executions": episode.program_executions,
            "program_subcalls": episode.program_subcalls,
            **({"trajectory_candidates_screened": episode.trajectory_candidates_screened,
                "trajectory_candidate_fallbacks": episode.trajectory_candidate_fallbacks}
               if episode.trajectory_candidates_screened else {}),
        },
        candidate_success=(outcome["status"] == "finished" and feedback.success is True
                           and ticks > 0 and recording.get("complete") is True),
        replay_exact=None, dataset_accepted=False,
    )
    if resume is not None and "resume" in outcome:
        resumed = outcome["resume"]
        prefix_verified = resumed.get("verification", {}).get("status") == "finished"
        outcome.update(new_actions=episode.actions, new_native_ticks=max(0, ticks - outcome["resume"]["prefix_ticks"]),
                       total_actions=(resumed["prefix_actions"] if prefix_verified else 0) + episode.actions)
        current = policy.usage
        prior = resumed["prefix_model_usage"]
        tokens = {key: current.get("tokens", {}).get(key, 0) + prior["tokens"][key] for key in prior["tokens"]}
        outcome["total_model_usage"] = {
            "api_calls": current["api_calls"] + prior["api_calls"], "tokens": tokens,
            "reported_tokens": sum(tokens.values()),
            "unknown_usage_calls": current.get("unknown_usage_calls", 0) + prior["unknown_usage_calls"]}
    return outcome


def run_episode(environment, policy, job, output, deadline, *, resume=None, resume_hooks=None):
    # Kit fast shutdown can terminate the worker inside close().
    report = output / "episode.json"
    outcome = None
    try:
        outcome = _run_episode(environment, policy, job, output, deadline, resume=resume, resume_hooks=resume_hooks)
        write_json(report, outcome)
    finally:
        close_policy = getattr(policy, "close", None)
        if callable(close_policy):
            try:
                close_policy()
            except Exception:
                pass
        try:
            environment.close()
        except Exception as error:
            if outcome is None:
                raise
            if outcome["status"] != "failed":
                outcome["episode_reason"] = outcome["reason"]
                outcome["reason"] = "environment_cleanup_failed"
            outcome.update(cleanup_error=f"{type(error).__name__}: {error}", status="failed",
                           candidate_success=False)
            write_json(report, outcome)
    return outcome
