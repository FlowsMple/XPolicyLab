"""Model-facing action groups, derived from the active environment's action schema."""
import math

from jsonschema import Draft202012Validator

from ..contracts import RejectedAction, Tool
from .progress import measured_grasp_contact


CHECKPOINT = Tool("checkpoint_decision", "Review the intermediate observation and the pending group.", {
    "type": "object", "properties": {"decision": {"enum": ["CONTINUE", "REPLAN"]},
        "reason": {"type": "string", "minLength": 2, "maxLength": 500,
                   "description": "State what you observed and how it compares to the first group's expectation."},
        "evidence_path": {"type": "string", "maxLength": 500,
                          "description": "Required for CONTINUE. JSON Pointer to a specific current measurement "
                                         "or image name, for example /execution/arrived or /image_names/0."}},
    "required": ["decision", "reason"], "additionalProperties": False,
})

GATE_SCHEMA = {
    "type": "object",
    "description": (
        "Optional fail-closed server-side deterministic gate on a non-final group. "
        "When all enabled predicates are confirmed by the execution receipt, physical_progress, "
        "and live observation, the next group proceeds without an LLM checkpoint call."
    ),
    "properties": {
        "require_arrived": {
            "type": "boolean",
            "default": True,
            "description": (
                "Require confirmed arrival for the group (default true; also passes on completed "
                "hand/gripper preshapes, touch with contact_confirmed=true, and disengage with "
                "detached=true). Never pass require_arrived=false without another enabled predicate."
            ),
        },
        "require_holding": {
            "type": "string",
            "minLength": 1,
            "maxLength": 200,
            "description": "Object label that must have confirmed holding/grasp contact.",
        },
        "require_holding_arm": {
            "type": "string",
            "minLength": 1,
            "maxLength": 100,
            "description": "Optional arm name qualifying require_holding, require_two_jaw_contact, or require_independent_lift.",
        },
        "require_two_jaw_contact": {
            "type": "boolean",
            "description": "Require confirmed two-finger or opposed grasp contact.",
        },
        "require_independent_lift": {
            "type": "boolean",
            "description": "Require confirmed independent lift.",
        },
        "require_supported": {
            "type": "string",
            "minLength": 1,
            "maxLength": 200,
            "description": "Object label that must have confirmed external support.",
        },
        "max_position_error_m": {
            "type": "number",
            "minimum": 0,
            "description": "Maximum allowed measured position_error_m.",
        },
        "max_orientation_error_deg": {
            "type": "number",
            "minimum": 0,
            "description": "Maximum allowed measured orientation_error_deg.",
        },
        "on_fail": {
            "type": "string",
            "enum": ["replan", "checkpoint"],
            "default": "replan",
            "description": "Action when any gate predicate fails: discard pending group ('replan', default) "
                           "or fall back to LLM checkpoint review ('checkpoint').",
        },
    },
    "additionalProperties": False,
}

_GATE_VALIDATOR = Draft202012Validator(GATE_SCHEMA)
_CONFIRMED_SUPPORT_STATUSES = frozenset({"confirmed_after_release", "bearing_contact"})
_UNSUPPORTED_STATUSES = frozenset({"absent", "disturbed"})


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _nonempty_str(value):
    return value if isinstance(value, str) and value.strip() else None


def _finite_nonneg(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _distinct_names(value):
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) and item.strip() for item in value):
        return sorted(set(value))
    return None


def _obs_state(observation):
    if hasattr(observation, "state") and isinstance(observation.state, dict):
        return observation.state
    return _mapping(observation)


def _has_active_gate_predicate(gate):
    return (
        gate.get("require_arrived", True) is True
        or bool(_nonempty_str(gate.get("require_holding")))
        or bool(_nonempty_str(gate.get("require_holding_arm")))
        or gate.get("require_two_jaw_contact") is True
        or gate.get("require_independent_lift") is True
        or bool(_nonempty_str(gate.get("require_supported")))
        or "max_position_error_m" in gate
        or "max_orientation_error_deg" in gate
    )


def _receipt_two_jaw_state(report):
    """Return True if confirmed, False if explicitly contradicted, None if unmeasured."""
    if not isinstance(report, dict):
        return None
    if report.get("released") is True or report.get("detached") is True:
        return False
    contact = measured_grasp_contact(report)
    if contact is not None:
        return contact
    for key in ("loaded_fingers", "contact_fingers", "remaining_finger_contacts"):
        if key in report:
            names = _distinct_names(report[key])
            if names is not None:
                return len(names) >= 2
            return False
    guard = _mapping(report.get("carry_guard"))
    if "loaded_fingers" in guard:
        names = _distinct_names(guard["loaded_fingers"])
        if names is not None:
            return len(names) >= 2
        return False
    if report.get("opposed_load_confirmed") is True:
        return True
    if report.get("opposed_load_confirmed") is False:
        return False
    if (report.get("grasp_confirmed") is True
            or report.get("handover_receiver_grip_confirmed") is True
            or report.get("handover_receiver_group_grip_confirmed") is True):
        return True
    return None


def _check_arrived(exec_map, prog_map, actions=None):
    if exec_map.get("arrived") is False:
        return False, "execution reported arrived=False"
    arms = exec_map.get("arms")
    if isinstance(arms, dict):
        for arm_name, sub in arms.items():
            if isinstance(sub, dict) and sub.get("arrived") is False:
                return False, f"arm {arm_name!r} reported arrived=False"
    action_kinds = [
        a.get("kind") for a in (actions or ())
        if isinstance(a, dict) and isinstance(a.get("kind"), str)
    ]
    all_touch = bool(action_kinds) and all(k == "touch" for k in action_kinds)
    all_hand_or_gripper = bool(action_kinds) and all(k in ("hand", "gripper") for k in action_kinds)
    all_disengage = bool(action_kinds) and all(k == "disengage" for k in action_kinds)

    # Touch actions deliberately stop contact_approach early when contact is confirmed.
    if all_touch or "contact_confirmed" in exec_map:
        if exec_map.get("contact_confirmed") is True:
            return True, None
        if exec_map.get("contact_confirmed") is False:
            return False, "touch did not confirm contact"

    # Disengage actions report detached=True rather than arrived=True.
    if all_disengage:
        if exec_map.get("detached") is True:
            return True, None
        if exec_map.get("detached") is False:
            return False, "disengage did not confirm detachment"

    stages = exec_map.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if isinstance(stage, dict) and _mapping(stage.get("result")).get("arrived") is False:
                return False, f"stage {stage.get('stage')!r} reported arrived=False"
    if exec_map.get("arrived") is True:
        return True, None
    if isinstance(arms, dict) and arms and all(isinstance(sub, dict) and sub.get("arrived") is True for sub in arms.values()):
        return True, None
    if isinstance(stages, list) and stages:
        stage_arrivals = [
            _mapping(stage.get("result")).get("arrived")
            for stage in stages
            if isinstance(stage, dict) and "arrived" in _mapping(stage.get("result"))
        ]
        if stage_arrivals and all(flag is True for flag in stage_arrivals):
            return True, None
    # Hand preshape and gripper-only groups omit `arrived` upon clean completion; verify positive execution evidence.
    if all_hand_or_gripper:
        if isinstance(arms, dict) and arms:
            arm_ok = all(
                isinstance(sub, dict)
                and not sub.get("rejected")
                and not sub.get("interrupted")
                and (
                    (type(sub.get("applied_ticks")) is int and sub["applied_ticks"] > 0)
                    or "measured_opening_normalized" in sub
                    or "measured_opening" in sub
                    or "target_closure" in sub
                    or "preshape" in sub
                )
                for sub in arms.values()
            )
            if arm_ok:
                return True, None
        elif (
            (type(exec_map.get("applied_ticks")) is int and exec_map["applied_ticks"] > 0)
            or "measured_opening_normalized" in exec_map
            or "measured_opening" in exec_map
            or "target_closure" in exec_map
            or "preshape" in exec_map
        ):
            return True, None
    elif (
        "preshape" in exec_map
        and ("measured_opening_normalized" in exec_map or "target_closure" in exec_map)
        and type(exec_map.get("applied_ticks")) is int
        and exec_map["applied_ticks"] > 0
    ):
        return True, None
    last_group = _mapping(prog_map.get("last_group"))
    if last_group.get("status") not in ("rejected", "interrupted"):
        lg_arms = last_group.get("arms")
        if (isinstance(lg_arms, dict) and lg_arms
                and all(isinstance(entry, dict) and entry.get("arrived") is True for entry in lg_arms.values())):
            return True, None
    return False, "missing confirmed arrival evidence"


def _obs_held_map(obs_map):
    summary = _mapping(obs_map.get("active_contacts_summary"))
    if isinstance(summary.get("held"), dict):
        return summary["held"], True
    if isinstance(obs_map.get("held"), dict):
        return obs_map["held"], True
    return {}, False


def _arm_matches(observed_arm, arm_filter):
    if arm_filter is None:
        return True
    return observed_arm == arm_filter


def _label_matches(observed_label, label_filter):
    if label_filter is None:
        return True
    return observed_label == label_filter


def _receipt_label_matches(receipt_label, label_filter, arm_name, obs_map):
    if _label_matches(receipt_label, label_filter):
        return True
    if _nonempty_str(receipt_label) is not None or label_filter is None or not _nonempty_str(arm_name):
        return False
    obs_held, has_obs_held = _obs_held_map(obs_map)
    return has_obs_held and obs_held.get(arm_name) == label_filter


def _confirmed_now(fact, obs_map):
    tick = obs_map.get("native_tick")
    return fact.get("status") == "confirmed" and (tick is None or fact.get("native_tick") == tick)


def _check_holding(label, arm_filter, exec_map, prog_map, obs_map):
    contradicted_arms = set()
    contradicted_all = False

    def mark_contradicted(arm_name):
        nonlocal contradicted_all
        if arm_name:
            contradicted_arms.add(arm_name)
        else:
            contradicted_all = True

    exec_arm = _nonempty_str(exec_map.get("arm"))
    if (exec_map.get("released") is True or exec_map.get("detached") is True) and (
        label is None or exec_map.get("label") in (None, label)
    ):
        mark_contradicted(exec_arm)

    obs_held, has_obs_held = _obs_held_map(obs_map)
    if has_obs_held:
        if arm_filter is not None and label is not None:
            if obs_held.get(arm_filter) != label:
                return False, f"observation held does not confirm {arm_filter!r} holding {label!r}"
        elif arm_filter is not None:
            if not _nonempty_str(obs_held.get(arm_filter)):
                return False, f"observation held does not confirm arm {arm_filter!r} holding an object"
        elif label is not None:
            if label not in obs_held.values():
                return False, f"observation held does not confirm holding {label!r}"

    if _receipt_label_matches(exec_map.get("label"), label, exec_arm, obs_map) and _receipt_two_jaw_state(exec_map) is False:
        mark_contradicted(exec_arm)
    cc = _mapping(exec_map.get("contact_close"))
    cc_arm = _nonempty_str(cc.get("arm"))
    if cc and _receipt_label_matches(cc.get("label"), label, cc_arm, obs_map) and _receipt_two_jaw_state(cc) is False:
        mark_contradicted(cc_arm)
    exec_arms = _mapping(exec_map.get("arms"))
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict):
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if _receipt_label_matches(sub_label, label, arm_name, obs_map) and _receipt_two_jaw_state(sub) is False:
            mark_contradicted(arm_name)

    objects = _mapping(prog_map.get("objects"))

    def prog_contradicts_pair(obj_label, arm_name):
        if not obj_label or not arm_name:
            return False
        grip = _mapping(_mapping(_mapping(objects.get(obj_label)).get("arms")).get(arm_name))
        tfc = _mapping(grip.get("two_finger_contact")).get("status")
        lift = _mapping(grip.get("independent_lift"))
        return tfc == "absent" and not _confirmed_now(lift, obs_map)

    if label is not None:
        for arm_name in _mapping(_mapping(objects.get(label)).get("arms")):
            if prog_contradicts_pair(label, arm_name):
                contradicted_arms.add(arm_name)

    if contradicted_all:
        return False, "execution receipt contradicts confirmed hold"
    if arm_filter is not None and arm_filter in contradicted_arms:
        return False, f"arm {arm_filter!r} hold contradicted by receipt or physical_progress"

    target_objects = (
        [(label, _mapping(objects.get(label)))]
        if label is not None
        else [(name, _mapping(obj)) for name, obj in objects.items()]
    )

    # Positive confirmations (excluding any contradicted arm or absent (object, arm) pair).
    for obj_name, obj in target_objects:
        arms = _mapping(obj.get("arms"))
        target_arms = (
            [(arm_filter, _mapping(arms.get(arm_filter)))]
            if arm_filter is not None
            else [(a, _mapping(g)) for a, g in arms.items()]
        )
        for arm_name, grip in target_arms:
            if arm_name in contradicted_arms or prog_contradicts_pair(obj_name, arm_name):
                continue
            contact = _mapping(grip.get("two_finger_contact"))
            lift = _mapping(grip.get("independent_lift"))
            if _confirmed_now(contact, obs_map) or (_confirmed_now(lift, obs_map) and contact.get("status") != "absent"):
                return True, None

    if (_receipt_label_matches(exec_map.get("label"), label, exec_arm, obs_map)
            and _arm_matches(exec_arm, arm_filter)
            and exec_arm not in contradicted_arms
            and not prog_contradicts_pair(label or _nonempty_str(exec_map.get("label")), exec_arm)):
        if _receipt_two_jaw_state(exec_map) is True or exec_map.get("independent_lift_confirmed") is True:
            return True, None
    if (cc and _receipt_label_matches(cc.get("label"), label, cc_arm, obs_map)
            and _arm_matches(cc_arm, arm_filter)
            and cc_arm not in contradicted_arms
            and not prog_contradicts_pair(label or _nonempty_str(cc.get("label")), cc_arm)):
        if _receipt_two_jaw_state(cc) is True:
            return True, None
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict) or not _arm_matches(arm_name, arm_filter) or arm_name in contradicted_arms:
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if (_receipt_label_matches(sub_label, label, arm_name, obs_map)
                and not prog_contradicts_pair(label or _nonempty_str(sub_label), arm_name)):
            if _receipt_two_jaw_state(sub) is True or sub.get("independent_lift_confirmed") is True:
                return True, None
    tls = _mapping(exec_map.get("transfer_load_sample"))
    if isinstance(tls.get("arms"), dict):
        for arm_name, flist in tls["arms"].items():
            if (not _receipt_label_matches(exec_map.get("label"), label, arm_name, obs_map)
                    or not _arm_matches(arm_name, arm_filter) or arm_name in contradicted_arms
                    or prog_contradicts_pair(label or _nonempty_str(exec_map.get("label")), arm_name)):
                continue
            names = _distinct_names(flist)
            if names is not None and len(names) >= 2:
                return True, None
    if has_obs_held:
        for arm_name, held_label in obs_held.items():
            if (arm_name in contradicted_arms or not _arm_matches(arm_name, arm_filter)
                    or prog_contradicts_pair(_nonempty_str(held_label), arm_name)):
                continue
            if (label is not None and held_label == label) or (label is None and _nonempty_str(held_label)):
                return True, None

    target_desc = f"{label!r}" if label is not None else "any object"
    arm_desc = f" on arm {arm_filter!r}" if arm_filter is not None else ""
    return False, f"missing confirmed hold evidence for {target_desc}{arm_desc}"


def _check_two_jaw_contact(label_filter, arm_filter, exec_map, prog_map, obs_map):
    contradicted_arms = set()
    contradicted_all = False

    def mark_contradicted(arm_name):
        nonlocal contradicted_all
        if arm_name:
            contradicted_arms.add(arm_name)
        else:
            contradicted_all = True

    exec_arm = _nonempty_str(exec_map.get("arm"))
    if _receipt_label_matches(exec_map.get("label"), label_filter, exec_arm, obs_map) and _receipt_two_jaw_state(exec_map) is False:
        mark_contradicted(exec_arm)
    cc = _mapping(exec_map.get("contact_close"))
    cc_arm = _nonempty_str(cc.get("arm"))
    if cc and _receipt_label_matches(cc.get("label"), label_filter, cc_arm, obs_map) and _receipt_two_jaw_state(cc) is False:
        mark_contradicted(cc_arm)
    exec_arms = _mapping(exec_map.get("arms"))
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict):
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if _receipt_label_matches(sub_label, label_filter, arm_name, obs_map) and _receipt_two_jaw_state(sub) is False:
            mark_contradicted(arm_name)

    objects = _mapping(prog_map.get("objects"))

    def prog_absent_pair(obj_label, arm_name):
        if not obj_label or not arm_name:
            return False
        grip = _mapping(_mapping(_mapping(objects.get(obj_label)).get("arms")).get(arm_name))
        return _mapping(grip.get("two_finger_contact")).get("status") == "absent"

    if label_filter is not None:
        for arm_name in _mapping(_mapping(objects.get(label_filter)).get("arms")):
            if prog_absent_pair(label_filter, arm_name):
                contradicted_arms.add(arm_name)

    if contradicted_all:
        return False, "execution receipt indicates two-jaw contact missing"
    if arm_filter is not None and arm_filter in contradicted_arms:
        return False, f"arm {arm_filter!r} two-jaw contact missing or absent"

    if (_receipt_label_matches(exec_map.get("label"), label_filter, exec_arm, obs_map)
            and _arm_matches(exec_arm, arm_filter)
            and exec_arm not in contradicted_arms
            and not prog_absent_pair(label_filter or _nonempty_str(exec_map.get("label")), exec_arm)
            and _receipt_two_jaw_state(exec_map) is True):
        return True, None
    if (cc and _receipt_label_matches(cc.get("label"), label_filter, cc_arm, obs_map)
            and _arm_matches(cc_arm, arm_filter)
            and cc_arm not in contradicted_arms
            and not prog_absent_pair(label_filter or _nonempty_str(cc.get("label")), cc_arm)
            and _receipt_two_jaw_state(cc) is True):
        return True, None
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict) or not _arm_matches(arm_name, arm_filter) or arm_name in contradicted_arms:
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if (_receipt_label_matches(sub_label, label_filter, arm_name, obs_map)
                and not prog_absent_pair(label_filter or _nonempty_str(sub_label), arm_name)
                and _receipt_two_jaw_state(sub) is True):
            return True, None
    tls = _mapping(exec_map.get("transfer_load_sample"))
    if isinstance(tls.get("arms"), dict):
        for arm_name, flist in tls["arms"].items():
            if (not _receipt_label_matches(exec_map.get("label"), label_filter, arm_name, obs_map)
                    or not _arm_matches(arm_name, arm_filter) or arm_name in contradicted_arms
                    or prog_absent_pair(label_filter or _nonempty_str(exec_map.get("label")), arm_name)):
                continue
            names = _distinct_names(flist)
            if names is not None and len(names) >= 2:
                return True, None
    target_objects = (
        [(label_filter, _mapping(objects.get(label_filter)))]
        if label_filter is not None
        else [(name, _mapping(obj)) for name, obj in objects.items()]
    )
    for _, obj in target_objects:
        arms = _mapping(obj.get("arms"))
        target_arms = (
            [(arm_filter, _mapping(arms.get(arm_filter)))]
            if arm_filter is not None
            else [(a, _mapping(g)) for a, g in arms.items()]
        )
        for arm_name, grip in target_arms:
            if arm_name in contradicted_arms:
                continue
            if _confirmed_now(_mapping(grip.get("two_finger_contact")), obs_map):
                return True, None
    return False, "missing confirmed two-jaw contact evidence"


def _check_independent_lift(label_filter, arm_filter, exec_map, prog_map, obs_map):
    contradicted_arms = set()
    contradicted_all = False

    def mark_contradicted(arm_name):
        nonlocal contradicted_all
        if arm_name:
            contradicted_arms.add(arm_name)
        else:
            contradicted_all = True

    exec_arm = _nonempty_str(exec_map.get("arm"))
    if (exec_map.get("independent_lift_confirmed") is False
            and (label_filter is None or exec_map.get("label") in (None, label_filter))):
        mark_contradicted(exec_arm)
    if (exec_map.get("released") is True or exec_map.get("detached") is True) and (
        label_filter is None or exec_map.get("label") in (None, label_filter)
    ):
        mark_contradicted(exec_arm)
    exec_arms = _mapping(exec_map.get("arms"))
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict):
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if _receipt_label_matches(sub_label, label_filter, arm_name, obs_map) and (
            sub.get("independent_lift_confirmed") is False
            or sub.get("released") is True
            or sub.get("detached") is True
        ):
            mark_contradicted(arm_name)

    objects = _mapping(prog_map.get("objects"))

    def prog_absent_pair(obj_label, arm_name):
        if not obj_label or not arm_name:
            return False
        grip = _mapping(_mapping(_mapping(objects.get(obj_label)).get("arms")).get(arm_name))
        return _mapping(grip.get("independent_lift")).get("status") == "absent"

    if label_filter is not None:
        for arm_name in _mapping(_mapping(objects.get(label_filter)).get("arms")):
            if prog_absent_pair(label_filter, arm_name):
                contradicted_arms.add(arm_name)

    if contradicted_all:
        return False, "execution reported independent_lift not confirmed"
    if arm_filter is not None and arm_filter in contradicted_arms:
        return False, f"arm {arm_filter!r} independent_lift absent or contradicted"

    if (_receipt_label_matches(exec_map.get("label"), label_filter, exec_arm, obs_map)
            and _arm_matches(exec_arm, arm_filter)
            and exec_arm not in contradicted_arms
            and not prog_absent_pair(label_filter or _nonempty_str(exec_map.get("label")), exec_arm)
            and exec_map.get("independent_lift_confirmed") is True):
        return True, None
    for arm_name, sub in exec_arms.items():
        if not isinstance(sub, dict) or not _arm_matches(arm_name, arm_filter) or arm_name in contradicted_arms:
            continue
        sub_label = sub.get("label") or exec_map.get("label")
        if (_receipt_label_matches(sub_label, label_filter, arm_name, obs_map)
                and not prog_absent_pair(label_filter or _nonempty_str(sub_label), arm_name)
                and sub.get("independent_lift_confirmed") is True):
            return True, None
    target_objects = (
        [(label_filter, _mapping(objects.get(label_filter)))]
        if label_filter is not None
        else [(name, _mapping(obj)) for name, obj in objects.items()]
    )
    for _, obj in target_objects:
        arms = _mapping(obj.get("arms"))
        target_arms = (
            [(arm_filter, _mapping(arms.get(arm_filter)))]
            if arm_filter is not None
            else [(a, _mapping(g)) for a, g in arms.items()]
        )
        for arm_name, grip in target_arms:
            if arm_name in contradicted_arms:
                continue
            if _confirmed_now(_mapping(grip.get("independent_lift")), obs_map):
                return True, None
    return False, "missing confirmed independent lift evidence"


def _grasp_pairs(execution, progress, observation):
    """Enumerate actual (arm, object) bindings, never a product of unrelated observations."""
    held, observed = _obs_held_map(observation)
    if observed:
        yield from held.items()
        return
    for label, obj in _mapping(progress.get("objects")).items():
        for arm in _mapping(_mapping(obj).get("arms")):
            yield arm, label
    for receipt in (execution, _mapping(execution.get("contact_close"))):
        yield receipt.get("arm"), receipt.get("label")
    for arm, receipt in _mapping(execution.get("arms")).items():
        yield arm, _mapping(receipt).get("label") or execution.get("label")
    for arm in _mapping(_mapping(execution.get("transfer_load_sample")).get("arms")):
        yield arm, execution.get("label")


def _execution_has_labels(execution):
    if _nonempty_str(execution.get("label")) or _nonempty_str(_mapping(execution.get("contact_close")).get("label")):
        return True
    return any(
        isinstance(sub, dict) and _nonempty_str(sub.get("label"))
        for sub in _mapping(execution.get("arms")).values()
    )


def _execution_arms(execution):
    arms = []
    for candidate in (execution.get("arm"), _mapping(execution.get("contact_close")).get("arm")):
        arm_name = _nonempty_str(candidate)
        if arm_name and arm_name not in arms:
            arms.append(arm_name)
    for mapping in (_mapping(execution.get("arms")), _mapping(_mapping(execution.get("transfer_load_sample")).get("arms"))):
        for arm_name in mapping:
            if _nonempty_str(arm_name) and arm_name not in arms:
                arms.append(arm_name)
    return arms


def _same_grasp(checks, label, arm, execution, progress, observation):
    for candidate_arm, target in _grasp_pairs(execution, progress, observation):
        if not _nonempty_str(candidate_arm) or not _nonempty_str(target):
            continue
        if not _arm_matches(candidate_arm, arm) or not _label_matches(target, label):
            continue
        if all(check(target, candidate_arm, execution, progress, observation)[0] for check in checks):
            return True
    _, observed = _obs_held_map(observation)
    if label is None and not observed and not _execution_has_labels(execution):
        exec_arms = _execution_arms(execution)
        if exec_arms:
            for candidate_arm in exec_arms:
                if _arm_matches(candidate_arm, arm) and all(
                    check(None, candidate_arm, execution, {}, observation)[0] for check in checks
                ):
                    return True
        elif arm is None and all(check(None, None, execution, {}, observation)[0] for check in checks):
            return True
    return False


_NON_CLOSING_HAND_PRESHAPES = frozenset({
    "open",
    "relaxed",
    "relaxed_open",
    "flat",
    "palm",
    "flat_palm",
    "fingertip",
    "point",
    "poke",
    "push_point",
})


_HAND_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _default_finger_closes(action, execution):
    # The adapter rounds target_closure in receipts. Compare explicit commands at full precision.
    closure = action.get("closure")
    if _finite_nonneg(closure):
        return closure > 0.5
    opening = action.get("opening")
    if _finite_nonneg(opening):
        return opening < 0.5

    # For implicit targets, only use this arm's resolved closure.
    arm = action.get("arm")
    receipt = _mapping(_mapping(execution.get("arms")).get(arm))
    if not receipt and arm and execution.get("arm") == arm:
        receipt = execution
    closure = receipt.get("target_closure")
    if _finite_nonneg(closure):
        return closure > 0.5
    preshape = _nonempty_str(action.get("preshape"))
    key = preshape.strip().lower().replace("-", "_").replace(" ", "_") if preshape else ""
    return bool(key) and key not in _NON_CLOSING_HAND_PRESHAPES


def _closes_hand(action, execution):
    if not isinstance(action, dict) or action.get("kind") not in ("gripper", "hand"):
        return False
    closing = _default_finger_closes(action, execution)
    if not action.get("fingers"):
        return closing

    # Per-finger targets override the global value, even for an explicitly open hand.
    overrides = {str(k).strip().lower(): v for k, v in _mapping(action.get("fingers")).items()}
    return any(
        overrides[name] > 0.5 if _finite_nonneg(overrides.get(name)) else closing
        for name in _HAND_FINGERS
    )


def _check_supported(label, exec_map, prog_map, obs_map):
    pg = _mapping(exec_map.get("placement_guard"))
    if pg.get("stable") is False:
        for anomaly in pg.get("anomalies") or ():
            if isinstance(anomaly, dict) and anomaly.get("label") == label:
                return False, f"placement_guard anomaly for {label!r}: {anomaly.get('reason')}"
    if exec_map.get("label") == label:
        if exec_map.get("supporting_actors") == [] or exec_map.get("contact_after_retreat") == []:
            return False, f"execution reported no supporting contacts for {label!r}"
        if exec_map.get("independent_lift_confirmed") is True:
            return False, f"execution reported independent lift (unsupported) for {label!r}"

    obj_prog = _mapping(_mapping(prog_map.get("objects")).get(label))
    support_status = _mapping(obj_prog.get("support")).get("status")
    if support_status in _UNSUPPORTED_STATUSES:
        return False, f"physical_progress reports support={support_status} for {label!r}"
    if support_status in _CONFIRMED_SUPPORT_STATUSES:
        return True, None

    if exec_map.get("label") == label:
        for field in ("contact_after_retreat", "supporting_actors"):
            if _distinct_names(exec_map.get(field)):
                return True, None
        if exec_map.get("released") is True:
            reference = _mapping(exec_map.get("placement_reference"))
            if _distinct_names(reference.get("support_actors", exec_map.get("contact_before_release"))):
                return True, None
        if exec_map.get("detached") is True and _distinct_names(exec_map.get("support_contacts")):
            return True, None

    if _mapping(_mapping(obs_map.get("objects")).get(label)).get("supported") is True:
        return True, None
    supported_list = obs_map.get("supported_objects")
    if isinstance(supported_list, (list, tuple)) and label in supported_list:
        return True, None
    return False, f"missing confirmed external support evidence for {label!r}"


def _extract_error_values(exec_map, field):
    if field in exec_map:
        value = exec_map[field]
        if _finite_nonneg(value):
            return [float(value)], None
        return None, f"invalid {field}: {value!r}"
    arms = exec_map.get("arms")
    if isinstance(arms, dict) and arms:
        values = []
        for arm_name, sub in arms.items():
            if not isinstance(sub, dict) or field not in sub:
                return None, f"missing {field} for arm {arm_name!r}"
            value = sub[field]
            if not _finite_nonneg(value):
                return None, f"invalid {field} for arm {arm_name!r}: {value!r}"
            values.append(float(value))
        return values, None
    stages = exec_map.get("stages")
    if isinstance(stages, list):
        for stage in reversed(stages):
            if not isinstance(stage, dict):
                continue
            result = _mapping(stage.get("result"))
            if field in result:
                value = result[field]
                if _finite_nonneg(value):
                    return [float(value)], None
                return None, f"invalid {field} in stage {stage.get('stage')!r}: {value!r}"
    return None, f"missing measured {field}"


def _arm_has_measured_contact(arm, exec_map, prog_map, obs_map) -> bool:
    """Return True when execution, progress, or live observation confirms physical object contact on ``arm``."""
    if exec_map.get("contact_confirmed") is True and _arm_matches(exec_map.get("arm"), arm):
        return True
    obs_contacts = exec_map.get("observed_contacts")
    if isinstance(obs_contacts, list):
        for row in obs_contacts:
            if isinstance(row, dict) and (arm is None or row.get("arm") == arm):
                return True
    summary = _mapping(obs_map.get("active_contacts_summary"))
    arm_contacts = _mapping(summary.get("arm_contacts"))
    if arm is not None and isinstance(arm_contacts.get(arm), list) and len(arm_contacts[arm]) > 0:
        return True
    for obj in _mapping(prog_map.get("objects")).values():
        arm_state = _mapping(_mapping(obj).get("arms")).get(arm) if arm is not None else None
        if _confirmed_now(_mapping(_mapping(arm_state).get("two_finger_contact")), obs_map):
            return True
    return False


def evaluate_deterministic_gate(gate, execution, progress, observation, *, actions=None, next_actions=None) -> dict:
    """Evaluate a deterministic group gate fail-closed against execution, progress, and observation."""
    if not isinstance(gate, dict):
        return {
            "passed": False,
            "decision": "REPLAN",
            "mode": "deterministic_gate",
            "checked": [],
            "failures": ["invalid_gate: gate must be an object"],
            "reason": "Deterministic gate failed: gate must be an object.",
        }
    exec_map = _mapping(execution)
    prog_map = _mapping(progress)
    obs_map = _obs_state(observation)
    checked = []
    failures = []

    rejected = _nonempty_str(exec_map.get("rejected"))
    if rejected:
        failures.append(f"execution_rejected: {rejected}")
    interrupted = _nonempty_str(exec_map.get("interrupted"))
    if interrupted:
        failures.append(f"execution_interrupted: {interrupted}")

    if "require_arrived" in gate and type(gate["require_arrived"]) is not bool:
        checked.append("require_arrived")
        failures.append("require_arrived: must be boolean")
    elif gate.get("require_arrived", True) is True:
        checked.append("require_arrived")
        ok, detail = _check_arrived(exec_map, prog_map, actions=actions)
        if not ok:
            failures.append(f"require_arrived: {detail}")

    has_holding = "require_holding" in gate
    has_holding_arm = "require_holding_arm" in gate
    holding_label = _nonempty_str(gate.get("require_holding")) if has_holding else None
    holding_arm = _nonempty_str(gate.get("require_holding_arm")) if has_holding_arm else None
    if has_holding_arm and holding_arm is None:
        checked.append("require_holding_arm")
        failures.append("require_holding_arm: must be a nonempty string")
    if has_holding:
        checked.append("require_holding")
        if has_holding_arm and holding_arm is not None:
            checked.append("require_holding_arm")
        if holding_label is None:
            failures.append("require_holding: must be a nonempty object label")
        elif not has_holding_arm or holding_arm is not None:
            ok, detail = _check_holding(holding_label, holding_arm, exec_map, prog_map, obs_map)
            if not ok:
                failures.append(f"require_holding: {detail}")
    elif has_holding_arm and holding_arm is not None:
        checked.append("require_holding_arm")
        if gate.get("require_two_jaw_contact") is not True and gate.get("require_independent_lift") is not True:
            ok, detail = _check_holding(None, holding_arm, exec_map, prog_map, obs_map)
            if not ok:
                failures.append(f"require_holding_arm: {detail}")

    if "require_two_jaw_contact" in gate and type(gate["require_two_jaw_contact"]) is not bool:
        checked.append("require_two_jaw_contact")
        failures.append("require_two_jaw_contact: must be boolean")
    elif gate.get("require_two_jaw_contact") is True:
        checked.append("require_two_jaw_contact")
        if not has_holding_arm or holding_arm is not None:
            ok, detail = _check_two_jaw_contact(holding_label, holding_arm, exec_map, prog_map, obs_map)
            if not ok:
                failures.append(f"require_two_jaw_contact: {detail}")

    if "require_independent_lift" in gate and type(gate["require_independent_lift"]) is not bool:
        checked.append("require_independent_lift")
        failures.append("require_independent_lift: must be boolean")
    elif gate.get("require_independent_lift") is True:
        checked.append("require_independent_lift")
        if not has_holding_arm or holding_arm is not None:
            ok, detail = _check_independent_lift(holding_label, holding_arm, exec_map, prog_map, obs_map)
            if not ok:
                failures.append(f"require_independent_lift: {detail}")

    grasp_checks = []
    if holding_label:
        grasp_checks.append(_check_holding)
    if gate.get("require_two_jaw_contact") is True:
        grasp_checks.append(_check_two_jaw_contact)
    if gate.get("require_independent_lift") is True:
        grasp_checks.append(_check_independent_lift)
    held, observed = _obs_held_map(obs_map)
    # Unscoped single predicates can still use legacy receipts without arm/object fields.
    if (len(grasp_checks) > 1 or (observed and grasp_checks)) and not _same_grasp(
        grasp_checks, holding_label, holding_arm, exec_map, prog_map, obs_map,
    ):
        failures.append("grasp: required evidence does not agree on the same arm and object")

    if "require_supported" in gate:
        checked.append("require_supported")
        support_label = _nonempty_str(gate.get("require_supported"))
        if support_label is None:
            failures.append("require_supported: must be a nonempty object label")
        else:
            ok, detail = _check_supported(support_label, exec_map, prog_map, obs_map)
            if not ok:
                failures.append(f"require_supported: {detail}")

    for pred_name, field_name in (
        ("max_position_error_m", "position_error_m"),
        ("max_orientation_error_deg", "orientation_error_deg"),
    ):
        if pred_name in gate:
            checked.append(pred_name)
            limit = gate[pred_name]
            if not _finite_nonneg(limit):
                failures.append(f"{pred_name}: limit must be a finite non-negative number")
            else:
                values, err = _extract_error_values(exec_map, field_name)
                if err is not None:
                    failures.append(f"{pred_name}: {err}")
                else:
                    worst = max(values)
                    if worst > float(limit):
                        failures.append(f"{pred_name}: measured {worst:.6g} exceeds limit {float(limit):.6g}")

    # Empty homing and preshape transitions are allowed. Manipulation needs contact on each closing arm.
    if (isinstance(actions, list) and isinstance(next_actions, list)
            and any(isinstance(a, dict) and a.get("kind") not in ("home", "hand", "gripper") for a in next_actions)):
        for action in actions:
            if not _closes_hand(action, exec_map):
                continue
            arm_name = _nonempty_str(action.get("arm"))
            checked.append("closing_gripper_contact")
            action_label = _nonempty_str(action.get("contact_label"))
            applies = holding_arm == arm_name or (
                holding_arm is None and (not action_label or not holding_label or action_label == holding_label)
            )
            label = action_label or (holding_label if applies else None)
            if not arm_name or (observed and (not _nonempty_str(held.get(arm_name))
                                              or not _label_matches(held[arm_name], label))):
                confirmed = False
            elif applies and grasp_checks:
                confirmed = (not holding_label or not label or label == holding_label) and _same_grasp(
                    grasp_checks, label, arm_name, exec_map, prog_map, obs_map,
                )
            elif label or (applies and has_holding_arm):
                confirmed, _ = _check_holding(label, arm_name, exec_map, prog_map, obs_map)
            else:
                confirmed = (
                    _check_holding(held[arm_name], arm_name, exec_map, prog_map, obs_map)[0]
                    if observed
                    else _arm_has_measured_contact(arm_name, exec_map, prog_map, obs_map)
                )
            if not confirmed:
                failures.append(
                    f"closing_gripper_contact: {arm_name or 'gripper'} closed "
                    "with no measured object contact before next motion group"
                )

    if not checked:
        failures.append("no_predicates_checked: gate must specify at least one active predicate")

    passed = not failures
    decision = "CONTINUE" if passed else "REPLAN"
    reason = (
        f"Deterministic gate passed ({', '.join(checked)})."
        if passed
        else "Deterministic gate failed: " + "; ".join(failures)
    )
    return {
        "passed": passed,
        "decision": decision,
        "mode": "deterministic_gate",
        "checked": checked,
        "failures": failures,
        "reason": reason[:500],
    }


def checkpoint_verdict(args, context):
    """Require an identifiable current observation before releasing the pending action."""
    if sum(char.isalnum() for char in args["reason"]) < 2:
        return {"decision": "REPLAN", "reason": "The checkpoint did not describe its observed evidence."}
    if args["decision"] == "REPLAN":
        return args
    pointer = args.get("evidence_path", "")
    parts = pointer.split("/")
    if (len(parts) >= 3 and not parts[0] and parts[1] in
            {"observation", "execution", "feedback", "physical_progress", "image_names"}):
        value = context
        for token in parts[1:]:
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif (isinstance(value, list) and key.isascii() and key.isdecimal()
                  and str(int(key)) == key and int(key) < len(value)):
                value = value[int(key)]
            else:
                break
        else:
            if value is not None and not isinstance(value, dict):
                return args
    return {"decision": "REPLAN",
            "reason": "The checkpoint did not identify a current measurement or image supporting CONTINUE."}


def action_group_schema(command, limit, solo_action_schemas):
    group = {"type": "array", "minItems": 1, "maxItems": limit, "items": command}
    if solo_action_schemas:
        group.update({"if": {"contains": {"anyOf": list(solo_action_schemas)}}, "then": {"maxItems": 1}})
    return group


MAX_TRAJECTORY_GROUPS = 8
MAX_TRAJECTORY_CANDIDATES = 6


def trajectory_tool(spec, memory):
    solo = getattr(spec, "solo_action_schemas", ())
    commands = action_group_schema(spec.action.schema, 2 if spec.simultaneous_key else 1, solo)
    commands["description"] = f"Action command(s) matching `{spec.action.name}`."
    if spec.simultaneous_key:
        commands["description"] += f" Up to two simultaneous commands with distinct {spec.simultaneous_key} values."
        if solo:
            commands["description"] += " A single-action operation must occupy its own group."
    group = {"type": "object", "properties": {"actions": commands,
             "checkpoint": {"type": "boolean", "description": "Legacy field. Review occurs automatically between groups."},
             "expectation": {"type": "string", "maxLength": 500},
             "gate": GATE_SCHEMA}, "required": ["actions"],
             "additionalProperties": False}
    groups_schema = {"type": "array", "items": group, "minItems": 1, "maxItems": MAX_TRAJECTORY_GROUPS}
    candidate_schema = {
        "type": "object",
        "properties": {
            "id": {
                "type": "string",
                "minLength": 1,
                "maxLength": 64,
                "description": "Distinct candidate label, e.g. direct, high_clearance, or alt_grasp.",
            },
            "groups": groups_schema,
        },
        "required": ["id", "groups"],
        "additionalProperties": False,
    }
    fields = {
        "groups": groups_schema,
        "candidates": {
            "type": "array",
            "items": candidate_schema,
            "minItems": 1,
            "maxItems": MAX_TRAJECTORY_CANDIDATES,
            "description": (
                "Ordered fallback trajectory candidates screened in order without advancing physics; "
                "the first feasible candidate executes immediately in this same call. Mutually exclusive with groups."
            ),
        },
    }
    if memory:
        fields["memory"] = {"type": "string", "maxLength": 4000,
                            "description": "Replace the episode note using the pre-action observation."}
    return Tool("submit_trajectory", "Submit alone. Plan one or more action groups via groups, or provide "
                "ordered fallback plans via candidates (mutually exclusive with groups) so the server screens "
                "candidates dry-run and immediately executes the first feasible plan in the same call. For two "
                "groups without a gate, provide a visible expectation on the first group only. For gated "
                "multi-group plans (2–8 groups), attach a fail-closed deterministic gate on every non-final "
                "group (an optional expectation on the final group is returned with the next observation). "
                "A single group may include an expectation to review in the next observation. Use a single "
                "group when later targets need new measurements or fresh candidate IDs.",
                {"type": "object", "properties": fields,
                 "oneOf": [{"required": ["groups"]}, {"required": ["candidates"]}],
                 "additionalProperties": False})


def validate_groups(groups, simultaneous_key, solo_action_schemas=()):
    if not isinstance(groups, list) or not 1 <= len(groups) <= MAX_TRAJECTORY_GROUPS:
        raise RejectedAction(f"Trajectory requires between 1 and {MAX_TRAJECTORY_GROUPS} groups.")
    solo = Draft202012Validator({"anyOf": list(solo_action_schemas)}) if solo_action_schemas else None
    last_index = len(groups) - 1
    for index, group in enumerate(groups):
        if not isinstance(group, dict) or not isinstance(group.get("actions"), list) or not group["actions"]:
            raise RejectedAction("Each trajectory group requires a nonempty actions list.", group=index + 1)
        is_last = index == last_index
        has_gate = "gate" in group
        if has_gate:
            if len(groups) < 2 or is_last:
                raise RejectedAction("Provide gate on a non-final group of a multi-group trajectory only.")
            gate = group["gate"]
            if not isinstance(gate, dict) or not _GATE_VALIDATOR.is_valid(gate):
                raise RejectedAction("Invalid deterministic gate specification.")
            for field in ("require_holding", "require_holding_arm", "require_supported"):
                if field in gate and _nonempty_str(gate[field]) is None:
                    raise RejectedAction(f"Gate field {field} must be a nonempty string.")
            for field in ("max_position_error_m", "max_orientation_error_deg"):
                if field in gate and not _finite_nonneg(gate[field]):
                    raise RejectedAction(f"Gate field {field} must be a finite non-negative number.")
            if not _has_active_gate_predicate(gate):
                raise RejectedAction("Deterministic gate must enable at least one check.")
        has_expectation = bool(group.get("expectation", "").strip())
        if len(groups) == 2:
            if index == 0 and not has_expectation and not has_gate:
                raise RejectedAction("Provide a nonempty observable expectation on the first of two groups only.")
            if index == 1 and has_expectation and "gate" not in groups[0]:
                raise RejectedAction("Provide a nonempty observable expectation on the first of two groups only.")
        elif len(groups) >= 3:
            if not is_last and not has_gate:
                raise RejectedAction(
                    "Trajectories with more than two groups require a deterministic gate on every non-final group.",
                    group=index + 1,
                )
        if len(group["actions"]) > 1:
            ids = [action.get(simultaneous_key) for action in group["actions"]]
            if None in ids or ids[0] == ids[1]:
                raise RejectedAction(f"Simultaneous commands require distinct {simultaneous_key} values.")
            if solo and any(solo.is_valid(action) for action in group["actions"]):
                raise RejectedAction("Single-action operation must occupy its own group.", group=index + 1)


def validate_trajectory_plan(plan, simultaneous_key, solo_action_schemas=()):
    """Validate either a direct ``groups`` trajectory or a ``candidates`` fallback list."""
    if not isinstance(plan, dict):
        raise RejectedAction("Trajectory submission must be an object.")
    has_groups = "groups" in plan
    has_candidates = "candidates" in plan
    if has_groups == has_candidates:
        raise RejectedAction("Specify either groups or candidates, not both.")
    if has_groups:
        validate_groups(plan["groups"], simultaneous_key, solo_action_schemas)
        return
    candidates = plan["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= MAX_TRAJECTORY_CANDIDATES:
        raise RejectedAction(f"Trajectory candidates requires between 1 and {MAX_TRAJECTORY_CANDIDATES} entries.")
    seen_ids = set()
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise RejectedAction("Each trajectory candidate must be an object.", candidate_index=index)
        cid = _nonempty_str(candidate.get("id"))
        if cid is None or len(candidate["id"]) > 64:
            raise RejectedAction("Each trajectory candidate requires a nonempty id up to 64 characters.",
                                 candidate_index=index)
        if cid in seen_ids:
            raise RejectedAction("Trajectory candidate ids must be distinct.", id=cid, candidate_index=index)
        seen_ids.add(cid)
        try:
            validate_groups(candidate.get("groups"), simultaneous_key, solo_action_schemas)
        except RejectedAction as error:
            details = dict(error.details)
            details.setdefault("candidate_id", cid)
            details.setdefault("candidate_index", index)
            raise RejectedAction(str(error), **details) from error
