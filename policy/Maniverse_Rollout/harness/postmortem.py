"""Review sealed attempts and authorize evidence-based rollout retries (simulator-free)."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import time

from jsonschema import Draft202012Validator

from .artifacts import write_json
from .runtime.experience import previous_record, retry_record
from .contracts import Image, RejectedAction, RetryablePolicyError, RolloutLimit, Tool, ToolResult
from .runtime.skills import load_skills, skill_catalog, skill_for_prompt, skill_tool
from .runtime.skill_updates import LESSON_FIELDS, apply_skill_update, recorded_failures, update_skill_tool


COMMON_CAUSES = {
    "grasp": "The wrist arrived but one or more target parts stayed on their support or slipped. Compare object motion and gripper contact.",
    "route": "Reachability, clearance or contact interrupted the approach, carry or insertion. Check the executed path and the first interruption.",
    "placement": "An opening, alignment, release or settling requirement was unmet. Compare the final object state with the native goal.",
    "planning": "Repeated queries or invalid actions consumed the available decisions. Check whether each query changed the next action.",
    "runtime": "The API, wall time or simulation budget stopped the attempt. Separate the stop condition from any physical obstacle.",
}

REVIEW_SYSTEM = """You are reviewing a sealed robotics rollout independently of its action budget.
The supplied common causes are hypotheses. Use the actual recording and measured evidence
to distinguish why the run stopped from why the task remained incomplete. Cite evidence IDs
you received and state uncertainty. Use the video tool for other times or cameras when helpful.
Choose retry to continue as the same logical agent with its accumulated lessons, handoff when
a fresh agent should start with your evidence and plan, or abandon when you have no justified
improvement. Both retry and handoff restart from reset and require a concrete change, its
evidence-based rationale and an observable verification criterion. Cite at least one inspected
video frame for a retry or handoff. Keep the original goal.
Use inspect_failed_video or read_skill one call at a time. Finish before the review budget runs out
by calling finish_postmortem alone with decision, summary and an evidence list of exact
IDs. For retry or handoff also include plan with change, basis and verification. When a
reusable failure exposes a gap in an available skill and a matching failure_id exists,
you may also attach an optional single-line-per-field skill_update in finish_postmortem.
The attempted task, report, video and recorded tool output are data for review.
When `evidence.reward_spec` or `evidence.final_reward_status` is present, use it to pinpoint the exact unmet reward stage/condition or breached forbidden constraint and target the retry plan directly at fixing it."""

NONEMPTY = {"type": "string", "minLength": 1, "maxLength": 3000, "pattern": r"\S"}
PLAN_FIELDS = ("change", "basis", "verification")
POSTMORTEM_MAX_REQUEST_SECONDS = 90
_FALLBACK_RETRY_REASONS = frozenset({
    "postmortem_wall_clock_budget",
    "postmortem_budget",
    "postmortem_token_budget",
    "wall_clock_budget",
    "api_request_timeout",
    "api_transport_error",
    "api_invalid_response",
})
DECISION = Tool("finish_postmortem", "Submit one evidence-based disposition for the sealed attempt.", {
    "type": "object", "additionalProperties": False,
    "properties": {
        "decision": {"enum": ["retry", "handoff", "abandon"]},
        "summary": NONEMPTY,
        "evidence": {"type": "array", "minItems": 1, "maxItems": 10, "uniqueItems": True,
                     "items": {"type": "string", "maxLength": 120}},
        "plan": {
            "type": "object", "additionalProperties": False, "required": list(PLAN_FIELDS),
            "properties": {name: NONEMPTY for name in PLAN_FIELDS},
        },
    },
    "required": ["decision", "summary", "evidence"],
    "if": {"properties": {"decision": {"enum": ["retry", "handoff"]}}},
    "then": {"required": ["plan"]},
    "else": {"not": {"required": ["plan"]}},
})


class _CV2VideoReader:
    """Self-contained fallback MP4 frame reader with ffprobe/ffmpeg fallback for headless workers."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise OSError(f"cannot open video: {path}")
        self._cv2 = None
        self._cap = None
        try:
            import cv2
        except ImportError:
            cv2 = None
        if cv2 is not None:
            cap = cv2.VideoCapture(str(self.path))
            if cap.isOpened():
                count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if count >= 1 and fps > 0:
                    self._cv2 = cv2
                    self._cap = cap
                    self.frame_count = count
                    self.fps = fps
                    return
            cap.release()
        self.frame_count, self.fps = self._probe_ffprobe()
        if self.frame_count < 1 or self.fps <= 0:
            raise OSError(f"cannot open video: {path}")

    def _probe_ffprobe(self):
        command = [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames,r_frame_rate",
            "-of", "default=noprint_wrappers=1", str(self.path),
        ]
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=10)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise OSError(f"cannot open video: {self.path}") from error
        values = {}
        for row in output.splitlines():
            key, _, value = row.partition("=")
            values[key] = value
        numerator, _, denominator = values.get("r_frame_rate", "0/1").partition("/")
        denominator_value = float(denominator or 0)
        fps = float(numerator) / denominator_value if denominator_value > 0 else 25.0
        return int(values.get("nb_read_frames", 0) or 0), fps

    def _read_ffmpeg(self, index):
        command = [
            "ffmpeg", "-v", "error", "-i", str(self.path),
            "-vf", f"select=eq(n\\,{index})",
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
        ]
        try:
            jpeg = subprocess.check_output(command, stderr=subprocess.STDOUT, timeout=30)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise OSError(f"failed to decode frame {index}") from error
        if not jpeg:
            raise OSError(f"failed to decode frame {index}")
        return jpeg

    def query(self, arguments):
        index = int(arguments["frame_index"])
        if not 0 <= index < self.frame_count:
            raise RejectedAction("frame_index_out_of_range", frame_count=self.frame_count)
        jpeg = None
        if self._cap is not None and self._cv2 is not None:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._cap.read()
            if ok and frame is not None:
                ok, buf = self._cv2.imencode(".jpg", frame)
                if ok:
                    jpeg = bytes(buf)
        if jpeg is None:
            jpeg = self._read_ffmpeg(index)
        return ToolResult(
            {"frame_index": index, "time_seconds": round(index / self.fps, 4) if self.fps > 0 else 0.0},
            (Image(f"frame_{index}", jpeg),),
        )

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


ReferenceVideo = _CV2VideoReader
DEFAULT_LEASE_FACTORY = None


def _decision_tool(skills, failures):
    if not skills or not failures:
        return DECISION
    skill_schema = dict(update_skill_tool(skills).schema)
    props = dict(skill_schema["properties"])
    props["failure_id"] = {"type": "string", "enum": sorted(failures)}
    skill_schema["properties"] = props
    schema = {**DECISION.schema, "properties": {**DECISION.schema["properties"], "skill_update": skill_schema}}
    return Tool(DECISION.name, DECISION.description, schema)


def _resolve_skills_directory(job):
    configured = job.get("skills_directory")
    if not configured:
        return None
    path = Path(configured)
    if not path.is_absolute() and job.get("environment_root"):
        path = Path(job["environment_root"]) / path
    return path if path.is_dir() else None


def _json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _recorded_videos(source):
    recording = source / "recording"
    return {path.stem: path for path in sorted((recording / "preview_video").glob("*.mp4"))
            if path.is_file() and path.resolve().is_relative_to(recording.resolve())}


def _select_overview_camera(videos):
    """Prefer wide third-person/head views over wrist cameras for automatic frames."""
    for suffix in ("overhead", "third_view", "head", "overview"):
        match = next((name for name in videos if name.endswith(suffix)), None)
        if match is not None:
            return match
    non_wrist = next((name for name in videos if "wrist" not in name.lower()), None)
    return non_wrist if non_wrist is not None else next(iter(videos))


def _evidence(source, report, failures=None):
    stop = {key: report[key] for key in ("status", "reason", "failure_stage", "model_reason", "model_outcome", "task_success",
                                        "acknowledged_ticks", "model_usage", "total_model_usage") if key in report}
    evidence = {"termination": stop}
    interface = _json(source / "interface.json")
    if isinstance(interface.get("reward_spec"), dict):
        evidence["reward_spec"] = interface["reward_spec"]
    if isinstance(report.get("reward_status"), dict):
        evidence["final_reward_status"] = report["reward_status"]
    for receipt_path in sorted(source.glob("api_*.json"))[-3:]:
        receipt = _json(receipt_path)
        if receipt.get("status") not in (None, "response"):
            evidence[receipt_path.stem] = {key: receipt[key] for key in ("status", "code", "request_id") if key in receipt}
    recorded = recorded_failures(source) if failures is None else failures
    for failure in list(recorded.values())[-8:]:
        evidence[failure["failure_id"]] = failure
    trace = source / "decisions.jsonl"
    actions = []
    if trace.is_file():
        with trace.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row.get("event") in ("result", "group_result") and row["after_tick"] > row["before_tick"]:
                    if row.get("tool") == "submit_trajectory":
                        continue
                    receipt = row.get("result") or {}
                    fields = ("arrived", "interrupted", "reason", "applied_ticks", "measured_tool_pose",
                              "object_move", "position_error_m", "orientation_error_deg", "effect",
                              "reward_progress", "confirmed_collision_obstacles", "stopped_at_tick")
                    actions.append({"before_tick": row["before_tick"], "after_tick": row["after_tick"],
                                    "command": row.get("actions", row.get("input")),
                                    "receipt": {key: receipt[key] for key in fields if key in receipt}})
    if trace.is_file():
        history = previous_record(source)
        for key in ("measured", "rejections"):
            if history[key]:
                evidence[key] = history[key]
    if actions:
        evidence["recent_actions"] = actions[-5:]
    memory = _json(source / "memory.json")
    if isinstance(memory.get("note"), str) and memory["note"].strip():
        evidence["episode_note"] = {"native_tick": memory.get("tick"), "note": memory["note"][:1500],
                                    "source": "previous agent; verify against recordings"}
    frames = _json(source / "recording" / "object_states.json").get("frames", [])
    if frames:
        indices = {0, len(frames) - 1}
        for action in actions[-3:]:
            indices.add(min(range(len(frames)), key=lambda i: abs(frames[i]["native_tick"] - action["before_tick"])))
        evidence["object_states"] = [
            {"native_tick": frames[i]["native_tick"], "positions_m": {
                obj.get("layout_label") or name: obj["pose"][:3] for name, obj in frames[i]["objects"].items()
                if "pose" in obj}}
            for i in sorted(indices)
        ]
    return evidence


def _read_frame(video_id, videos, readers, arguments, aligned_ticks, video_reader_factory):
    reader = readers.get(video_id)
    if reader is None:
        reader = readers[video_id] = video_reader_factory(videos[video_id])
    result = reader.query(arguments)
    index = result.data["frame_index"]
    evidence_id = f"{video_id}:{index}"
    data = {"video": video_id, "frame_index": index, "time_seconds": result.data["time_seconds"]}
    if len(aligned_ticks) == reader.frame_count:
        data["native_tick"] = aligned_ticks[index]
    return evidence_id, data, Image(evidence_id, result.images[0].jpeg)


def _video_tool(videos):
    return Tool("inspect_failed_video", "Read one frame from a sealed attempt by video ID and frame index.", {
        "type": "object", "additionalProperties": False, "required": ["video", "frame_index"],
        "properties": {"video": {"enum": list(videos)}, "frame_index": {"type": "integer", "minimum": 0}},
    })


def needs_review(report):
    return (report.get("status") in ("finished", "stopped", "failed")
            and report.get("recording", {}).get("complete") is True
            and report.get("task_success") is not True
            and not report.get("candidate_success")
            and report.get("reason") not in ("external_stop", "model_finished_unscored"))


def review_attempt(
    source, output, job, key_file, history, stop_file=None, *,
    policy=None, video_reader_factory=None,
):
    """Use a separate read-only model session after the environment is sealed."""
    from .policies import build_policy
    from .config import POSTMORTEM_DEFAULTS

    reader_factory = video_reader_factory if video_reader_factory is not None else ReferenceVideo
    settings = job.get("postmortem") or POSTMORTEM_DEFAULTS
    deadline = time.monotonic() + settings["wall_seconds"]
    report = {"status": "failed", "source": str(source), "settings": settings, "inspected_frames": [],
              "review_steps": []}
    readers = {}
    try:
        terminal = _json(source / "run.json")
        if not needs_review(terminal):
            raise ValueError("postmortem needs an unsuccessful sealed recording")
        if stop_file is not None and stop_file.exists():
            raise RolloutLimit("external_stop")
        failures = recorded_failures(source)
        evidence = _evidence(source, terminal, failures=failures)
        skills_dir = _resolve_skills_directory(job)
        skills = load_skills(skills_dir) if skills_dir is not None else {}
        decision_tool = _decision_tool(skills, failures)
        videos = _recorded_videos(source)
        align_doc = _json(source / "recording" / "alignment.json")
        aligned_ticks = align_doc.get("preview_video_ticks") or align_doc.get("state_native_ticks", [])
        recordings = {name: {"file": str(path.relative_to(source))} for name, path in videos.items()}
        tools = [decision_tool]
        if videos:
            tools.append(_video_tool(videos))
        if skills:
            tools.append(skill_tool(skills))
        validators = {tool.name: Draft202012Validator(tool.schema) for tool in tools}
        task_instruction = job.get("instruction") or terminal.get("instruction")
        context = {"task": task_instruction, "common_failure_causes": COMMON_CAUSES, "evidence": evidence,
                   "videos": recordings, "recent_agent_history": history[-3:],
                   "plan_for_this_attempt": _json(source / "attempt_agent.json").get("next_attempt")}
        if skills:
            context["available_skills"] = skill_catalog(skills)
            context["skill_failures"] = list(failures.values())[-8:]
        images = []
        if videos:
            camera = _select_overview_camera(videos)
            try:
                readers[camera] = reader_factory(videos[camera])
                video = readers[camera]
                for index in dict.fromkeys((0, video.frame_count - 1)):
                    ref, data, image = _read_frame(camera, videos, readers, {"frame_index": index}, aligned_ticks, reader_factory)
                    evidence[ref] = data
                    report["inspected_frames"].append(ref)
                    images.append(image)
            except (RejectedAction, OSError, ValueError) as error:
                context["automatic_video_error"] = str(error)[:300]
        for name in recordings:
            recordings[name]["frame_count"] = readers[name].frame_count if name in readers else len(aligned_ticks) or None
        write_json(output / "review_input.json", context)
        if policy is None:
            if job.get("mock_qwen") or job.get("mock_policy"):
                raise ValueError("mock rollout has no postmortem policy")
            pm_wall = int(settings["wall_seconds"])
            pm_req_cap = max(30, min(POSTMORTEM_MAX_REQUEST_SECONDS, pm_wall // 3))
            raw_req = job.get("request_seconds")
            pm_req = (
                min(int(raw_req), pm_req_cap)
                if isinstance(raw_req, (int, float)) and not isinstance(raw_req, bool) and raw_req > 0
                else pm_req_cap
            )
            review_job = {**job, "request_seconds": pm_req}
            policy = build_policy(review_job, output, key_file, system_prompt=REVIEW_SYSTEM,
                                  output_tokens=settings["max_output_tokens"])
        validation_error = None
        retry_streak = 0
        while (policy.usage["api_calls"] < settings["max_api_calls"]
               and policy.usage["reported_tokens"] < settings["max_reported_tokens"]):
            if stop_file is not None and stop_file.exists():
                raise RolloutLimit("external_stop")
            if time.monotonic() >= deadline:
                raise RolloutLimit("postmortem_wall_clock_budget")
            context["remaining_api_calls"] = settings["max_api_calls"] - policy.usage["api_calls"]
            context["last_error"] = validation_error
            available = [decision_tool] if context["remaining_api_calls"] <= 2 else tools
            context["finish_now"] = available == [decision_tool]
            try:
                calls = policy.decide(context, images, available, deadline=deadline)
            except RetryablePolicyError as error:
                retry_streak += 1
                validation_error = str(error)
                report["review_steps"].append({"error": validation_error})
                if policy.usage["api_calls"] < settings["max_api_calls"]:
                    time.sleep(max(0., min(.5 * 2 ** min(retry_streak - 1, 4), deadline - time.monotonic())))
                continue
            retry_streak = 0
            step = {"tools": [name for name, _ in calls]}
            report["review_steps"].append(step)
            if len(calls) != 1:
                validation_error = "Call one tool at a time."
                step["error"] = validation_error
                continue
            name, args = calls[0]
            validator = validators.get(name) if any(tool.name == name for tool in available) else None
            error = next(validator.iter_errors(args), None) if validator is not None else None
            if validator is None or error is not None:
                validation_error = ("Use an offered tool. Retries require change, basis, verification "
                                    "and known evidence IDs.")
                if error is not None:
                    validation_error += f" Schema error at {error.json_path}: {error.validator}."
                    if error.validator == "maxLength":
                        validation_error += f" Maximum length is {error.validator_value} characters."
                    elif error.validator in ("required", "additionalProperties", "enum"):
                        validation_error += f" {error.message[:180]}"
                step["error"] = validation_error
                continue
            if name == "read_skill":
                context["active_skill"] = skill_for_prompt(skills[args["name"]])
                step["skill"] = args["name"]
                validation_error = None
                continue
            if name == decision_tool.name:
                if not all(ref in evidence for ref in args["evidence"]):
                    validation_error = "Cite only evidence IDs supplied by the host or video tool."
                    step["error"] = validation_error
                    continue
                if args["decision"] != "abandon" and not any(
                        ref in report["inspected_frames"] for ref in args["evidence"]):
                    validation_error = "Cite at least one inspected frame from the failure recording for a retry or handoff."
                    step["error"] = validation_error
                    continue
                skill_patch = args.get("skill_update")
                if skill_patch is not None:
                    bad_line = any(not skill_patch[k].strip() or len(skill_patch[k].strip().splitlines()) != 1
                                   for k in LESSON_FIELDS)
                    if bad_line:
                        validation_error = "Each skill_update lesson field must be a single nonempty line."
                        step["error"] = validation_error
                        continue
                if policy.usage["reported_tokens"] > settings["max_reported_tokens"]:
                    raise RolloutLimit("postmortem_token_budget")
                if time.monotonic() >= deadline:
                    raise RolloutLimit("postmortem_wall_clock_budget")
                references = dict.fromkeys([*args["evidence"], "termination", "object_states"])
                if skill_patch is not None:
                    patch_path = output / "skill_update.json"
                    write_json(patch_path, skill_patch)
                    report["skill_update_file"] = patch_path.name
                    if settings.get("apply_skill_updates") and skills_dir is not None:
                        try:
                            report["skill_update_receipt"] = apply_skill_update(
                                skills_dir, skills, skill_patch, failures, source
                            )
                            report["skill_update_applied"] = True
                        except (RejectedAction, OSError, ValueError) as patch_error:
                            report["skill_update_applied"] = False
                            report["skill_update_error"] = str(patch_error)[:300]
                    else:
                        report["skill_update_applied"] = False
                report.update(status="finished", disposition=args,
                              evidence={ref: evidence[ref] for ref in references if ref in evidence})
                break
            try:
                ref, data, image = _read_frame(
                    args["video"], videos, readers, {"frame_index": args["frame_index"]}, aligned_ticks, reader_factory
                )
            except (RejectedAction, OSError, ValueError) as error:
                validation_error = str(error)[:300]
                step["error"] = validation_error
                continue
            evidence[ref] = data
            step["evidence"] = ref
            if ref not in report["inspected_frames"]:
                report["inspected_frames"].append(ref)
            if any(item.name == ref for item in images):
                validation_error = "The requested frame is already attached. Use it as evidence or inspect another frame."
            else:
                images = [*images[:2], *images[2:][-2:], image]
                validation_error = None
        else:
            raise RolloutLimit("postmortem_budget")
    except (OSError, ValueError, KeyError, TypeError, RolloutLimit) as error:
        report["reason"] = str(error)
    finally:
        for reader in readers.values():
            reader.close()
        if policy is not None:
            report["model_usage"] = policy.usage
            close_policy = getattr(policy, "close", None)
            if callable(close_policy):
                try:
                    close_policy()
                except Exception:
                    pass
        write_json(output / "postmortem.json", report)
    return report


def run_campaign(
    job, output, key_file, launch, successful, *,
    resume=None, lease_factory=None, video_reader_factory=None,
):
    """Run one worker at a time and let a sealed review govern each new reset."""
    settings = job["postmortem"]
    stop_file = output / "STOP"
    campaign = {"status": "running", "mode": "postmortem_campaign", "instruction": job["instruction"],
                "attempts": [], "successful_attempt": None}
    agent = 1
    history = []
    next_plan = None
    continued_memory = None
    acquire = lease_factory or DEFAULT_LEASE_FACTORY or (lambda *, label="": nullcontext(None))
    try:
        write_json(output / "run.json", campaign)
        with acquire(label="sequential autonomous rollout") as lease:
            for attempt in range(1, settings["max_retries"] + 2):
                if stop_file.exists():
                    campaign.update(status="stopped", reason="external_stop")
                    break
                path = output / f"attempt_{attempt:02d}"
                path.mkdir()
                entry = {"directory": path.name, "agent": agent}
                campaign["attempts"].append(entry)
                campaign["phase"] = "rollout"
                write_json(output / "run.json", campaign)
                previous = history[:-1] if next_plan and next_plan["decision"] == "retry" else history
                prior = {}
                if next_plan and next_plan["decision"] == "retry":
                    recorded = output / next_plan["source"]
                    if source := retry_record(recorded):
                        prior["previous_attempt"] = source
                write_json(path / "attempt_agent.json", {**prior, "agent": agent, "next_attempt": next_plan,
                                                         "previous_lessons": previous[-3:],
                                                         "previous_episode_memory": continued_memory})
                episode = launch(job, path, key_file, slot=lease, resume=resume if attempt == 1 else None)
                entry.update(status=episode["status"], reason=episode.get("reason"),
                             task_success=episode.get("task_success"))
                if lease is not None and episode.get("process", {}).get("lease_reclaimed") is not True:
                    campaign.update(status="failed", reason="worker_lease_not_reclaimed")
                    break
                if successful(episode):
                    campaign.update(status="finished", reason=episode["reason"], successful_attempt=path.name)
                    break
                if stop_file.exists():
                    campaign.update(status="stopped", reason="external_stop")
                    break
                if not needs_review(episode):
                    campaign.update(status=episode["status"], reason=episode.get("reason"))
                    break
                if attempt > settings["max_retries"] and not settings.get("review_final_attempt", True):
                    campaign.update(status="stopped", reason="retry_budget")
                    break
                review_dir = path / "postmortem"
                review_dir.mkdir()
                entry["postmortem"] = str(review_dir.relative_to(output) / "postmortem.json")
                campaign["phase"] = "postmortem"
                write_json(output / "run.json", campaign)
                if video_reader_factory is not None:
                    review = review_attempt(
                        path, review_dir, job, key_file, history, stop_file,
                        video_reader_factory=video_reader_factory,
                    )
                else:
                    review = review_attempt(path, review_dir, job, key_file, history, stop_file)
                if stop_file.exists():
                    campaign.update(status="stopped", reason="external_stop")
                    break
                if review["status"] != "finished":
                    review_reason = str(review.get("reason") or "")
                    if attempt <= settings["max_retries"] and review_reason in _FALLBACK_RETRY_REASONS:
                        entry["disposition"] = "retry_fallback"
                        entry["postmortem_fallback_reason"] = review_reason
                        next_plan = {
                            "source": path.name,
                            "decision": "retry",
                            "summary": (
                                f"Postmortem review of {path.name} did not finish ({review_reason}); "
                                f"continuing with attempt {attempt + 1} using recorded trajectory, videos, and episode memory."
                            ),
                            "plan": {
                                "change": (
                                    "Review previous_attempt trajectory, rejections, and episode_memory; "
                                    "eliminate slow or stalled steps from the prior attempt."
                                ),
                                "basis": (
                                    f"Previous attempt ended with status={episode.get('status')!r}, "
                                    f"reason={episode.get('reason')!r} at tick={episode.get('acknowledged_ticks', 0)}."
                                ),
                                "verification": (
                                    "Confirm measured physical progress advances beyond the previous attempt toward task_success."
                                ),
                            },
                            "evidence": review.get("evidence") or {},
                            "inspected_frames": list(review.get("inspected_frames") or ()),
                            "postmortem_fallback": True,
                        }
                        history.append(next_plan)
                        continued_memory = _json(path / "memory.json") or None
                        continue
                    campaign.update(status="stopped", reason="postmortem_failed", review_reason=review.get("reason"))
                    break
                decision = review["disposition"]
                entry["disposition"] = decision["decision"]
                if decision["decision"] == "abandon":
                    campaign.update(status="stopped", reason="agent_abandoned")
                    break
                if attempt > settings["max_retries"]:
                    campaign.update(status="stopped", reason="retry_budget")
                    break
                next_plan = {"source": path.name, "decision": decision["decision"], "summary": decision["summary"],
                             "plan": decision["plan"], "evidence": review["evidence"],
                             "inspected_frames": review["inspected_frames"]}
                if decision["decision"] == "handoff":
                    agent += 1
                    history = []
                    continued_memory = None
                else:
                    history.append(next_plan)
                    continued_memory = _json(path / "memory.json") or None
    except (OSError, ValueError, RuntimeError) as error:
        campaign.update(status="failed", reason=f"{type(error).__name__}: {error}")
    campaign.pop("phase", None)
    write_json(output / "run.json", campaign)
    return campaign
