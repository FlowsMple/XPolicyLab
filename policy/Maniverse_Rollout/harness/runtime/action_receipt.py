"""Bound the policy view of long action reports while preserving terminal measurements."""
import json
import math


RECEIPT_LIMIT = 6000
_FIRST = (
    "pending_discarded", "pending_discard_reason", "pending_preflight", "checkpoint", "effect",
    "reward_progress",
    "expectation_for_next_observation", "settled_hold_ticks_skipped", "confirmed_collision_pairs",
    "interrupted", "rejected", "failed_stage", "reason", "arrived", "released", "detached",
    "contact_confirmed", "independent_lift_confirmed", "joint", "target", "position", "initial",
    "at_joint_limit", "joint_lower", "joint_upper", "measured_increment", "commanded_delta",
    "opposite_direction_detected", "contact_lost_during_arc", "reached_joint_limit",
    "partial_arc_limit", "settled_early", "contact_settled",
    "arm", "label", "applied_ticks",
    "relative_pose", "relative_poses", "joint_replan", "frame", "measured_translation_m", "measured_rotation_vector_rad",
    "measured_tool_pose", "measured_opening", "measured_release_opening", "object_lift_m",
    "loaded_fingers", "remaining_finger_contacts", "supporting_actors", "recovery", "rejection",
    "arms", "position_error_m", "orientation_error_deg", "contact_after_retreat", "contact_close", "observed_contacts",
)


def resolved_pose_actions(actions, report):
    """Use each recorded absolute goal for progress tracking and route recovery after a jog."""
    resolved = []
    arms = report.get("arms")
    for action in actions:
        if action.get("kind") == "pose" and "relative_pose" in action and isinstance(action.get("arm"), str):
            arm = action["arm"]
            correction = report.get("relative_pose") if len(actions) == 1 else None
            if correction is None and isinstance(arms, dict) and isinstance(arms.get(arm), dict):
                correction = arms[arm].get("relative_pose")
            if correction is None and isinstance(report.get("relative_poses"), dict):
                correction = report["relative_poses"].get(arm)
            target = correction.get("target_tool_pose") if isinstance(correction, dict) else None
            if (isinstance(target, list) and len(target) == 7
                    and all(type(value) in (int, float) and math.isfinite(value) for value in target)):
                action = {key: value for key, value in action.items() if key != "relative_pose"}
                action["pose"] = target
        resolved.append(action)
    return resolved


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _bounded(value, budget):
    if _size(value) <= budget:
        return value
    if isinstance(value, str):
        # A JSON escape can use up to six characters even with ensure_ascii=False.
        prefix = value[:max(0, budget - 3)]
        while _size(prefix + "…") > budget:
            prefix = prefix[:len(prefix) // 2]
        return prefix + "…"
    if isinstance(value, list):
        # Long motion histories run in chronological order. Keep the final sample.
        return {"count": len(value), "last": _bounded(value[-1], budget - 32)} if budget >= 96 else {"count": len(value)}
    if isinstance(value, dict):
        result = {"summary_truncated": True}
        keys = [k for k in _FIRST if k in value]
        keys += [k for k in value if k not in _FIRST and k != "stages"]
        if "stages" in value:
            keys.append("stages")
        for key in keys:
            if key == "summary_truncated":
                continue
            room = budget - _size(result) - _size(key) - 4
            if room < 64:
                continue
            # Reserve space for several independent outcomes, including recovery instructions.
            cap = 850 if key in ("arms", "relative_poses", "recovery", "rejection", "effect", "pending_preflight") else 420
            result[key] = _bounded(value[key], min(room, cap))
        return result
    return "value exceeds summary budget"


def compact_action_receipt(receipt):
    """Return complete short reports or bounded JSON with space for each executed group."""
    if _size(receipt) <= RECEIPT_LIMIT:
        return receipt
    groups = receipt.get("groups") if isinstance(receipt, dict) else None
    if not isinstance(groups, list) or not 1 <= len(groups) <= 8:
        return _bounded(receipt, RECEIPT_LIMIT)
    envelope = {key: value for key, value in receipt.items() if key != "groups"}
    env_cap = 1400 if len(groups) <= 2 else 900
    result = dict(_bounded(envelope, env_cap), summary_truncated=True)
    per_group = max(256, (RECEIPT_LIMIT - _size(result) - 32) // len(groups))
    result["groups"] = [_bounded(group, per_group) for group in groups]
    return result
