"""Keep recorded outcomes separate from suggestions for the next attempt."""
import json
from collections import deque


def previous_record(source):
    """Index physical action boundaries once, excluding duplicate submit receipts."""
    path = source / "decisions.jsonl"
    steps = []
    measured = deque(maxlen=8)
    rejected = deque(maxlen=8)
    if path.is_file():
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
