"""Keep recorded outcomes separate from suggestions for the next attempt."""
import json
from collections import deque
from pathlib import Path

from ..artifacts import sha256


def source_identity(source):
    """Bind a retry to the exact recorded lineage, trace and manifest it used."""
    return {name: sha256(source / name) for name in ("run.json", "decisions.jsonl", "recording/manifest.json")}


def verified_live_prefix(source, run):
    """Bind an online retry to its verified physical replay and parent action trace."""
    prefix = run.get("live_prefix")
    if prefix is None:
        return None
    if not isinstance(prefix, dict) or run.get("resume"):
        raise ValueError("Ambiguous recorded prefix")
    parent = Path(prefix["source"]).resolve()
    proof_path = source / "prefix_verification.json"
    proof = json.loads(proof_path.read_text())
    if sha256(proof_path) != prefix["proof_sha256"] or proof.get("source_identity") != source_identity(parent):
        raise ValueError("Live replay source or verification receipt changed")
    tick, actions = prefix["prefix_ticks"], prefix["prefix_actions"]
    if (type(tick) is not int or tick < 1 or type(actions) is not int or actions < 1
            or proof.get("status") != "finished" or proof.get("source") != str(parent)
            or proof.get("applied_ticks") != tick or proof.get("target_tick") != tick
            or proof.get("prefix_actions") != actions or proof.get("all_commands_matched") is not True
            or proof["object_state_verification"].get("same_sampled_object_states") is not True
            or (proof.get("robot_states_available") is not False and proof.get("same_sampled_robot_states") is not True)):
        raise ValueError("Live replay did not verify the requested action boundary")
    with (source / "decisions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") not in ("result", "group_result") or row["after_tick"] == row["before_tick"]:
                continue
            result = row["result"]
            if (row.get("tool") == "replay_previous_steps" and row.get("request") == prefix["request"]
                    and row["before_tick"] == 0 and row["after_tick"] == tick
                    and row["input"].get("up_to_step") == actions
                    and result.get("applied_ticks") == tick and result.get("replayed_steps") == actions
                    and result.get("prefix_verification", {}).get("status") == "finished"):
                return prefix
            break
    raise ValueError("Missing matching live replay action receipt")


def history_segments(source, end_tick=None):
    """Visit each source once, excluding actions after a branch and duplicated prefix receipts."""
    chain, seen = [], set()
    while True:
        source = source.resolve()
        if source in seen:
            raise ValueError("Cycle in replay ancestry")
        seen.add(source)
        report = source / "run.json"
        run = json.loads(report.read_text()) if end_tick is not None or report.is_file() else {}
        inherited = verified_live_prefix(source, run) or run.get("resume") or {}
        prefix = inherited.get("prefix_ticks", 0)
        if end_tick is None or prefix < end_tick:
            chain.append((source, prefix, end_tick))
        if prefix == 0:
            return chain[::-1]
        if (type(prefix) is not int or prefix < 0
                or inherited.get("verification", {}).get("status", "finished") != "finished"):
            raise ValueError("Invalid or unverified recorded resume prefix")
        source = Path(inherited["source"])
        end_tick = prefix if end_tick is None else min(end_tick, prefix)


def step_index(trajectory):
    """Compact lookup for the first planning turn; detailed commands stay local."""
    rows = []
    for i, step in enumerate(trajectory, 1):
        commands = step.get("command")
        if not isinstance(commands, list):
            commands = [commands]
        rows.append({"step": i, "after_tick": step["after_tick"],
                     "kinds": [c["kind"] for c in commands if isinstance(c, dict) and "kind" in c]})
    return rows


def previous_record(source):
    """Index physical action boundaries once, excluding duplicate submit receipts."""
    steps = []
    measured = deque(maxlen=8)
    rejected = deque(maxlen=8)
    for owner, prefix, cutoff in history_segments(source):
        path = owner / "decisions.jsonl"
        if not path.is_file() and cutoff is None:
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
                if cutoff is not None and before >= cutoff:
                    break
                if before < prefix or (cutoff is not None and after > cutoff):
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
                           "confirmed_collision_pairs", "confirmed_collision_obstacles") if k in result}
                error = result.get("position_error_m")
                if isinstance(error, (int, float)):
                    receipt["position_error_mm"] = round(error * 1000, 2)
                if "effect" in receipt or "confirmed_collision_obstacles" in receipt or receipt.get("interrupted"):
                    measured.append({"after_tick": after, **receipt})
                steps.append({"step": len(steps) + 1, "before_tick": before, "after_tick": after,
                              "command": commands, "receipt": receipt})
    return {"source_dir": str(source.resolve()), "trajectory": steps,
            "measured": list(measured), "rejections": list(rejected)}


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
