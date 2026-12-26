"""Keep recorded outcomes separate from suggestions for the next attempt."""
import json
import math
from collections import deque
from pathlib import Path


def verified_parent(source, run):
    """Return the source and cutoff of a CLI resume or an independently verified live prefix."""
    if run.get("resume"):
        resume = run["resume"]
        return resume.get("source"), resume.get("prefix_ticks", 0)
    path = source / "prefix_verification.json"
    if not path.is_file() or run.get("reason") == "prefix_verification_failed":
        return None, 0
    proof = json.loads(path.read_text())
    tick = proof.get("target_tick")
    objects = proof.get("object_state_verification") or {}
    if (proof.get("status") != "finished" or proof.get("all_commands_matched") is not True
            or type(tick) is not int or tick <= 0 or proof.get("applied_ticks") != tick
            or tick > run.get("environment_ticks", tick)
            or proof.get("same_sampled_robot_states") is not True
            or objects.get("status") != "compared" or objects.get("same_sampled_object_states") is not True):
        return None, 0
    parent = proof.get("source")
    if not isinstance(parent, str) or not parent:
        return None, 0
    return parent, tick


def history_segments(source, end_tick=None):
    """Oldest first. Half-open action starts prevent counting the replay command twice."""
    segments = []
    seen = set()
    while source is not None:
        source = Path(source).resolve()
        if source in seen:
            raise ValueError("Cyclic replay history")
        seen.add(source)
        path = source / "run.json"
        run = json.loads(path.read_text()) if path.is_file() else {}
        parent, prefix = verified_parent(source, run)
        if end_tick is None or prefix < end_tick:
            segments.append((source, prefix, end_tick))
        if not parent or prefix <= 0:
            break
        source = Path(parent)
        end_tick = prefix if end_tick is None else min(end_tick, prefix)
    return reversed(segments)


def previous_record(source):
    """Index physical action boundaries once, excluding duplicate submit receipts."""
    steps = []
    measured = deque(maxlen=8)
    rejected = deque(maxlen=8)
    for owner, prefix, cutoff in history_segments(source):
        path = owner / "decisions.jsonl"
        if not path.is_file() and owner == source.resolve():
            continue
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("result"), dict):
                    continue
                result = row["result"]
                before, after = row.get("before_tick"), row.get("after_tick")
                if type(before) is not int or type(after) is not int or not 0 <= before <= after:
                    continue
                if before < prefix or (cutoff is not None and (before >= cutoff or after > cutoff)):
                    continue
                if row.get("event") == "group_result":
                    commands = row["actions"]
                elif row.get("event") == "result" and row.get("tool") == "move":
                    commands = [row["input"]]
                elif row.get("event") == "result" and row.get("tool") == "propose_support_motion":
                    # Retain the measured inputs, independently of predicted gains or friction mixing.
                    geometry = result.get("geometry")
                    if isinstance(geometry, dict) and "overhang_m" in geometry:
                        materials = result.get("friction") or {}
                        measured.append({
                            "native_tick": before, "label": result.get("label"),
                            "support_label": result.get("support_label"),
                            "geometry": {k: geometry[k] for k in (
                                "overhang_m", "beyond_trim_m", "thickness_m", "roof_height_m",
                                "side_space_m", "edge_frame_env") if k in geometry},
                            "friction": {k: materials[k] for k in (
                                "source", "target", "support", "jaws") if k in materials},
                        })
                    continue
                else:
                    continue
                if result.get("rejected"):
                    rejected.append({"native_tick": before, "reason": str(result["rejected"])[:180],
                                     **{k: result[k] for k in ("arm", "link", "obstacle", "stage") if k in result}})
                if after <= before:
                    continue
                receipt = {k: result[k] for k in ("arrived", "interrupted", "effect", "settled_hold_ticks_skipped",
                           "confirmed_collision_pairs", "confirmed_collision_obstacles", "reward_progress") if k in result}
                error = result.get("position_error_m")
                if isinstance(error, (int, float)):
                    receipt["position_error_mm"] = round(error * 1000, 2)
                if "effect" in receipt or "confirmed_collision_obstacles" in receipt or receipt.get("interrupted"):
                    measured.append({"after_tick": after, **receipt})
                steps.append({"step": len(steps) + 1, "before_tick": before, "after_tick": after,
                              "command": commands, "receipt": receipt})
    return {"source_dir": str(source.resolve()), "trajectory": steps,
            "measured": list(measured), "rejections": list(rejected)}


def replay_menu(previous, points, rate, remaining, tick):
    """Expose affordable, measured options only until the first command changes state."""
    if tick:
        return {k: previous[k] for k in ("videos", "measured", "rejections") if previous.get(k)}
    if not points:
        return previous
    budget = max(0., remaining / 2)
    choices = {i: p["after_tick"] for i, p in points.items()
               if not rate or p["after_tick"] * rate <= budget}
    view = {**previous, "replayable_steps": list(choices), "replayable_max_step": max(choices, default=0),
            "replay_budget_seconds": round(budget, 2)}
    preferred = view.get("recommended_step")
    if preferred not in choices:
        view.pop("recommended_step", None)
    # Summarize the low-cost, high-progress and latest alternatives without
    # renumbering action indices or sending another full history.
    samples = []
    for i in dict.fromkeys((min(choices, default=None), preferred, max(choices, default=None))):
        if i is None or i not in choices:
            continue
        row = {"step": i, "tick": choices[i]}
        if rate:
            row["estimated_seconds"] = round(choices[i] * rate, 2)
        receipt = previous["trajectory"][i - 1].get("receipt")
        progress = receipt.get("reward_progress") if isinstance(receipt, dict) else None
        if isinstance(progress, dict):
            row["progress"] = {k: progress[k] for k in (
                "completed_check_stages", "completed_final_checks", "current_stage_passed",
                "current_stage_total") if type(progress.get(k)) is int}
        samples.append(row)
    view["boundary_examples"] = samples
    return view


def replay_seconds_per_tick(source):
    """Estimate physical work from a previous measured prefix or local motion."""
    try:
        run = json.loads((source / "run.json").read_text())
        path = source / "prefix_verification.json"
        proof = json.loads(path.read_text()) if path.is_file() else {}
        reused = proof.get("applied_ticks", 0)
        seconds = proof.get("replay_seconds")
        if type(reused) is int and reused > 0 and type(seconds) in (int, float) and 0 < seconds < math.inf:
            return seconds / reused
        ticks = run.get("environment_ticks", 0) - reused
        seconds = (run.get("timing_seconds") or {}).get("physics_within_action")
        if type(ticks) is int and ticks > 0 and type(seconds) in (int, float) and 0 < seconds < math.inf:
            return seconds / ticks
    except (OSError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    return None


def retry_record(attempt):
    """Select an intact recording for inline retry, excluding the first bad sample."""
    source = attempt
    hint = {}
    try:
        run = json.loads((attempt / "run.json").read_text())
        proof_file = attempt / "prefix_verification.json"
        proof = json.loads(proof_file.read_text()) if proof_file.is_file() else {}
        if proof.get("status") == "failed" or run.get("reason") == "prefix_verification_failed":
            previous = json.loads((attempt / "attempt_agent.json").read_text())["previous_attempt"]
            if not previous.get("source_dir") or previous["source_dir"] != proof.get("source"):
                return None
            source = Path(previous["source_dir"]).resolve()
            mismatch = proof.get("first_mismatch_tick")
            if type(mismatch) is int:
                limit = mismatch - 1
            elif "timeout" in str(proof.get("reason", "")).lower() or "wall_clock_budget" in str(proof.get("reason", "")):
                limit = proof.get("applied_ticks")
            else:
                return None
            limit = min(limit, previous.get("max_replay_tick", limit))
            if type(limit) is not int or limit <= 0:
                return None
            hint["max_replay_tick"] = limit
            run = json.loads((source / "run.json").read_text())
        if ((run.get("recording") or {}).get("complete") is not True
                or run.get("reason") == "prefix_verification_failed"
                or not (source / "recording/manifest.json").is_file()):
            return None
        return {"source_dir": str(source.resolve()), **hint}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def aligned_boundaries(output, boundaries):
    """Index only sampled action boundaries. The native host still verifies the controls."""
    path = output / "recording" / "alignment.json"
    if not path.is_file():
        return None
    try:
        ticks = set(json.loads(path.read_text())["state_native_ticks"])
    except (KeyError, TypeError, ValueError, OSError):
        return []
    return [row for row in boundaries if row["before_tick"] in ticks and row["after_tick"] in ticks]


def stage_budget(context, ticks, decisions, timing, last_kind):
    """Estimate affordable motion at the current rate without altering any hard limit."""
    motion = timing.get("environment_action", 0.)
    if ticks <= 0 or motion <= 0 or decisions <= 0:
        return {}
    seconds = (timing.get("policy_plan", 0.) + timing.get("policy_checkpoint", 0.)) / decisions
    left = max(0., context["remaining_wall_seconds"] - seconds)
    return {"last_action_kind": last_kind, "mean_decision_seconds": round(seconds, 2),
            "wall_limited_ticks_after_next_decision": min(context["remaining_ticks"], int(left * ticks / motion)),
            "scope": "Estimate at observed rates. Reserve time for further decisions, checks and release."}
