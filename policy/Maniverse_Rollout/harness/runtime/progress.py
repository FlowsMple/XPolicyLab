"""Physical evidence from policy-visible actions and native execution reports."""
from collections import deque
from copy import deepcopy
from math import isfinite


_GRIP_LOSS = {"articulated_carry_contact_lost", "carry_grip_load_lost", "two_finger_contact_missing",
              "grasp_contact_unconfirmed"}
_PREGRASP_FAILURES = frozenset({"object_moved_during_pregrasp", "unexpected_pick_contact"})
_PERSISTENT_STALL_KINDS = frozenset({"articulate", "pick", "place"})
_SUPPORT_LOSS = {"support_contact_lost", "support_lost_on_release", "support_lost_on_retreat"}
GRASP_FAILURES = frozenset(_GRIP_LOSS | {"object_did_not_follow_lift", "object_slip", "payload_still_supported"})
_ARTICULATION_FAILURES = frozenset({
    "joint_progress_mismatch", "hand_contact_on_moving_link_required",
    "joint_limit_reached", "no_joint_progress",
    "joint_moved_away_from_target", "contact_lost_during_arc",
})
_DISENGAGE_FAILURES = frozenset({
    "new_robot_contact", "object_or_joint_drift", "disengage_no_contact_with_object",
    "holding_arm_or_grasp_drift", "holding_arm_contact_lost",
})
_PASSIVE_SLIP = "passive_object_slip"
_LIFT_CONTACT = {"payload_contact_with_other_arm", "payload_contact_during_lift"}
_STOPS = {"step_limit", "environment_terminated", "environment_step_budget", "external_stop",
          "wall_clock_budget"}
_EVALUATOR_REASONS = {"native_task_success", "native_task_failure"}
_POSES = ("pose", "object_pose", "target_pose")
_VECTORS = ("approach_offset_m", "support_normal_env")
_COLLISION_FIELDS = ("arm", "other", "other_arm", "link", "links", "other_link", "body", "payload_box",
                     "obstacle", "obstacle_link", "other_actor", "actor")
_UNKNOWN_FACT = {"status": "unknown"}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _name(value):
    return value if isinstance(value, str) and value else None


def _names(value):
    if isinstance(value, (tuple, list)) and all(_name(name) for name in value):
        return sorted(set(value))
    return None


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def interrupted_handover(action, report):
    """Identify an interrupted transfer of load, preserving the two hands' roles."""
    receiver, giver = _name(action.get("holding_arm")), _name(action.get("arm"))
    if (action.get("kind") != "disengage" or not giver or not receiver or giver == receiver
            or receiver != report.get("holding_arm") or not _name(action.get("label"))
            or action["label"] != report.get("label") or report.get("contact_mode") != "held_by_other_arm"
            or report.get("detached") is not False or report.get("failed_stage") not in ("open", "retreat", "withdraw_fingertip")
            or report.get("interrupted") not in ("object_or_joint_drift", "holding_arm_or_grasp_drift",
                                                  "holding_arm_contact_lost")):
        return None
    return {"giver": giver, "receiver": receiver, "label": action["label"], "failed_stage": report["failed_stage"],
            "reason": report["interrupted"], **{key: report[key] for key in (
                "root_translation_m", "root_rotation_deg", "holding_relative_translation_m",
                "holding_relative_rotation_deg", "holding_tool_translation_m", "holding_tool_rotation_deg")
                if _number(report.get(key))}}


def completed_handover(action, report, tick):
    giver, receiver = _name(action.get("arm")), _name(action.get("holding_arm"))
    sample = _mapping(report.get("transfer_load_sample"))
    loads = _mapping(sample.get("arms"))
    return (action.get("kind") == "disengage" and bool(giver and receiver and giver != receiver)
            and action.get("label") == report.get("label") and receiver == report.get("holding_arm")
            and sample.get("native_tick") == tick and report.get("detached") is True and report.get("contacts") == []
            and not report.get("interrupted") and loads.get(giver) == [] and _names(loads.get(receiver)) == ["link7", "link8"]
            and _mapping(sample.get("other_load_bearing_contacts")).get(receiver) == [])


def _pose(value, size):
    if not isinstance(value, (tuple, list)) or len(value) != size or not all(map(_number, value)):
        return None
    result = tuple(round(x, 4) for x in value)
    if size == 7 and next((x for x in result[3:] if x != 0), 1) < 0:
        result = result[:3] + tuple(-x for x in result[3:])
    return result


def _field(report, name):
    value = _name(report.get(name))
    return value if value not in _EVALUATOR_REASONS else None


def _primary(actions, report):
    arm = _name(report.get("arm"))
    if len(actions) == 1:
        return actions[0] if arm in (None, actions[0].get("arm")) else {}
    interactions = [a for a in actions if a.get("kind") in {"pick", "place"}]
    if len(interactions) == 1:
        return interactions[0]
    if arm:
        return next((action for action in actions if action.get("arm") == arm), {})
    return {}


def _key(action, report, primary, candidates):
    arm = _name(action.get("arm"))
    candidate = _mapping(candidates.get(_name(action.get("candidate_id"))))
    if candidate.get("arm", arm) != arm:
        candidate = {}
    key = _mapping(report.get("grasp_keys")).get(arm)
    if action is primary:
        key = key or _mapping(report.get("rejection")).get("grasp_key") or report.get("grasp_key")
    if _name(key) and candidate.get("grasp_key") not in (None, key):
        candidate = {}
    return _name(key) or _name(candidate.get("grasp_key")), candidate


def _label(action, report, key, candidate):
    for label in (report.get("label"), action.get("label"), action.get("carry_label"),
                  action.get("contact_label"), candidate.get("label")):
        if _name(label):
            return label
    if key:
        # Native grasp keys prefix the arm and scene label before grasp geometry.
        arm, _, rest = key.partition("/")
        label, _, geometry = rest.partition("/")
        if arm == action.get("arm") and label != "@env" and geometry:
            return label
    return None


def _route(actions, report, primary, candidates, objects):
    route = []
    for action in actions:
        key, candidate = _key(action, report, primary, candidates)
        if "candidate_id" in action and key is None:
            return None
        if "placement_id" in action and "object_pose" not in action:
            return None
        if "carry_label" in action or action.get("kind") == "place":
            obj = objects.get(_name(action.get("carry_label", action.get("label"))), {})
            grip = obj.get("arms", {}).get(action.get("arm"), {})
            if grip.get("two_finger_contact", {}).get("status") == "confirmed":
                key = key or grip.get("last_measured_grasp_key")
        fields = {f: value for f in _POSES + _VECTORS if (value := _pose(action.get(f), 7 if f in _POSES else 3))}
        if "via_poses" in action:
            waypoints = action["via_poses"]
            if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 2:
                return None
            normalized = tuple(_pose(waypoint, 7) for waypoint in waypoints)
            if None in normalized:
                return None
            fields["via_poses"] = normalized
        for f in ("pregrasp_pose", "tool_pose", "lift_pose"):
            if key and (value := _pose(candidate.get(f), 7)):
                fields[f] = value
        kind = action.get("kind")
        has_target = ((kind == "articulate" and _number(action.get("joint_target")))
                      or (kind == "gripper" and _number(action.get("opening")))
                      or (kind == "hand" and (_name(action.get("preshape")) is not None or _number(action.get("closure"))))
                      or (kind == "disengage" and _name(action.get("label")) is not None))
        if not (key or fields or kind == "home" or has_target):
            return None
        for f in ("kind", "arm", "label", "carry_label", "contact_label", "support_label", "joint", "target",
                  "joint_target", "axis_sign", "test_lift", "opening", "preshape", "closure",
                  "check_opening", "holding_arm"):
            value = action.get(f)
            if _name(value) or _number(value) or type(value) is bool:
                fields[f] = value
        if key:
            fields["grasp_key"] = key
        route.append(tuple(sorted(fields.items())))
    return tuple(sorted(route, key=lambda row: dict(row).get("arm", ""))) if route else None


def _interrupted_stage(report, reason):
    stages = report.get("stages")
    if not reason or not isinstance(stages, list) or not stages:
        return {}, {}
    stage = _mapping(stages[-1])
    result = _mapping(stage.get("result"))
    name = stage.get("stage")
    if name in ("corrected_test_lift", "support_clearance_lift"):
        name = "test_lift"
    if _field(result, "interrupted") == reason and report.get("failed_stage", name) == name:
        return result, _mapping(stage.get("command"))
    return {}, {}


def _sites(report, reason, primary):
    """Resolve collision endpoints or contact pairs without using transient sample IDs."""
    values = set()
    pending = [(report, 0)]
    while pending:
        row, depth = pending.pop()
        if depth < 3:
            for field in ("rejection", "collision", "terminal", "detail", "carry_guard", "unexpected_contact"):
                if nested := _mapping(row.get(field)):
                    pending.append((nested, depth + 1))
        for field in _COLLISION_FIELDS:
            value = row.get(field)
            if _name(value):
                values.add((field, value))
            elif names := _names(value):
                values.update((field, name) for name in names)
    contacts = report.get("observed_contacts", ())
    if isinstance(contacts, (list, tuple)):
        for contact in contacts:
            row = _mapping(contact)
            if primary and row.get("arm") not in (None, primary.get("arm")):
                continue
            pair = tuple(row.get(f) for f in ("arm", "link", "other_actor"))
            if all(_name(value) for value in pair):
                values.add(("observed_contact", " / ".join(pair)))
    sites = tuple(sorted(values))
    physical_site = any(f not in ("arm", "other", "other_arm") for f, _ in sites)
    is_collision = is_collision_reason(reason)
    if not is_collision and reason in ("tracking_deviation", "arrival_mismatch"):
        is_collision = any(f == "observed_contact" for f, _ in sites)
    return sites if physical_site and is_collision else ()


def measured_grasp_contact(report):
    """Only a measurement from the latest physical phase can confirm a grasp."""
    if "post_lift_contacts" in report:
        value = _mapping(report["post_lift_contacts"]).get("is_grasp_contact")
    elif "is_grasp_contact" in report:
        value = report["is_grasp_contact"]
    elif ("object_lift_m" not in report and report.get("failed_stage") != "test_lift"
          and not report.get("interrupted")):
        value = _mapping(report.get("close_result")).get("is_grasp_contact")
    else:
        return None
    return value if type(value) is bool else None


def is_collision_reason(reason):
    return (any(marker in reason for marker in ("collision", "clearance", "obstructed", "unexpected"))
            and not any(marker in reason for marker in ("unavailable", "unknown", "missing", "invalid", "requires")))


class MotionFailures:
    """Retain recent physical failures across decisions until measured progress changes."""

    def __init__(self):
        self._stage = None
        self._recent = deque(maxlen=12)
        self._executed = deque(maxlen=12)

    def update_stage(self, status):
        if not isinstance(status, dict):
            return False
        cur = _mapping(status.get("current_stage"))
        score = _mapping(status.get("score"))
        stage = (status.get("active_phase", cur.get("phase")),
                 status.get("completed_check_stages", 0), status.get("completed_final_checks", 0),
                 cur.get("stage_index", status.get("current_stage_index")),
                 cur.get("passed_count", status.get("current_stage_passed", 0)), score.get("raw"))
        changed = self._stage is not None and self._stage != stage
        if changed:
            self._recent.clear()
            self._executed.clear()
        self._stage = stage
        return changed

    def record_execution(self, actions, report, ticks, candidates):
        """Notice repeated real motions at unchanged measured reward, not preview requests."""
        status = _mapping(report.get("reward_progress"))
        if ticks <= 0 or not actions or not status:
            return
        if any(action.get("kind") == "navigate" for action in actions):
            self._executed.clear()
            return
        if not any(key in status for key in ("current_stage", "current_stage_passed",
                                              "completed_check_stages", "completed_final_checks", "score")):
            return
        action = _primary(actions, report)
        key, candidate = _key(action, report, action, candidates)
        target = _label(action, report, key, candidate)
        if target and action.get("kind"):
            self._executed.append((action.get("kind"), action.get("arm"), target, ticks))

    def unchanged_progress(self):
        if not self._executed:
            return None
        last = self._executed[-1][:3]
        costs = [row[3] for row in self._executed if row[:3] == last]
        if len(costs) < 3:
            return None
        return {"kind": last[0], "arm": last[1], "target": last[2],
                "executions": len(costs), "ticks": sum(costs)}

    def observe(self, actions, report, candidates):
        reason = _field(report, "rejected") or _field(report, "interrupted")
        if not reason and report.get("arrived") is False:
            reason = "arrival_mismatch"
        if not reason:
            if report.get("arrived") is True:
                if any(a.get("kind") == "navigate" for a in actions):
                    self._recent.clear()
                elif self._recent:
                    # A successful move at the same target ends this specific loop.
                    primary = _primary(actions, report)
                    key, candidate = _key(primary, report, primary, candidates)
                    target = _label(primary, report, key, candidate)
                    self._recent = deque(
                        (row for row in self._recent if (row[0], row[1], row[4]) !=
                         (primary.get("arm"), target, primary.get("kind"))), maxlen=self._recent.maxlen,
                    )
            return None
        if reason in _STOPS or reason in ("stale_motion_preview", "candidate_screening_budget_exceeded",
                                           "pending_motion_exceeds_remaining_ticks"):
            return None
        primary = _primary(actions, report)
        arm = _name(report.get("arm")) or _name(primary.get("arm"))
        key, candidate = _key(primary, report, primary, candidates)
        target = _label(primary, report, key, candidate)
        sites = dict(_sites(report, reason, primary))
        obstacle = _name(report.get("obstacle")) or sites.get("obstacle") or sites.get("other_actor")
        self._recent.append((arm, target, obstacle, reason, primary.get("kind")))
        return arm

    def warning(self):
        if not self._recent:
            return None
        latest = self._recent[-1]
        count = self._recent.count(latest)
        if count < 3:
            return None
        arm, target, obstacle, reason, kind = latest
        return {"arm": arm, "target": target, "obstacle": obstacle, "reason": reason, "kind": kind,
                "attempts": count, "window": len(self._recent)}


class PhysicalProgress:
    """Keep the most recent measured facts per object and arm for an episode."""

    def __init__(self):
        self._objects = {}
        self._failures = deque(maxlen=12)
        self._stalls = {}
        self._persistent_streaks = {}
        self._action_seq = 0
        self._grasp_sites = {}
        self._failed_grasps = {}
        self._last_group = None
        self._recovery_options = None

    def failed_grasps(self, arm, label):
        prefix = f"{arm}/{label}/"
        return deepcopy({k: v for k, v in self._failed_grasps.items() if k.startswith(prefix)})

    def observe(self, actions, execution, *, ticks, native_tick, feedback=None, candidates=None):
        """Record a completed action group, including zero-tick rejections.

        `candidates` can supply policy-visible candidate rows keyed by ID for this
        input tick. Only their stable grasp keys and poses persist.
        """
        actions = tuple(action for action in map(_mapping, actions)
                        if _name(action.get("kind")) and (_name(action.get("arm")) or action["kind"] == "navigate"))
        report, candidates = _mapping(execution), _mapping(candidates)
        primary = _primary(actions, report)
        rejected = _field(report, "rejected")
        interrupted = _field(report, "interrupted")
        stage_report, failed_command = _interrupted_stage(report, interrupted)
        if ticks:
            self._recovery_options = None
            if interrupted:
                options = {k: deepcopy(report[k]) for k in (
                    "regrasp_setdown_query", "regrasp_setdown_evidence", "source_support_recovery")
                           if isinstance(report.get(k), dict)}
                if options:
                    self._recovery_options = {"native_tick": native_tick, **options}
        passive = (stage_report or report) if interrupted == _PASSIVE_SLIP else {}
        self._last_group = {"native_tick": native_tick, "applied_ticks": ticks,
                            "status": "unmeasured", "arms": {
                                arm: {"measurement": "unknown"} for action in actions
                                if (arm := _name(action.get("arm")))}}
        if ticks and isinstance(report.get("effect"), dict):
            self._last_group["effect"] = deepcopy(report["effect"])
        if rejected or interrupted:
            field = "rejected" if rejected else "interrupted"
            self._last_group.update(status=field, reason=rejected or interrupted)
        elif report.get("arrived") is False:
            self._last_group.update(status="interrupted", reason="arrival_mismatch")
        stop = _mapping(feedback).get("reason") if isinstance(feedback, dict) else getattr(feedback, "reason", None)
        if stop in _STOPS:
            self._last_group["native_stop"] = stop
        route_report = {**stage_report, **report}
        reason = rejected or interrupted or ("arrival_mismatch" if report.get("arrived") is False else None)
        self._observe_route(actions, passive or route_report, primary, candidates, reason, failed_command, ticks, native_tick)
        self._observe_stall(actions, passive or route_report, primary, reason, ticks, native_tick)
        measured_noop = (not interrupted and primary.get("kind") == "disengage" and report.get("detached") is True
                         and report.get("contacts") == [] and _number(report.get("measured_opening")))
        if rejected or (not ticks and not measured_noop):
            return
        tick = native_tick
        for action in actions:
            arm = _name(action.get("arm"))
            if not arm:
                continue
            arm_report = _mapping(_mapping(report.get("arms")).get(arm))
            if action is primary:
                stage_evidence = {field: stage_report[field] for field in ("carry_guard", "loaded_fingers",
                                  "supporting_actors") if field in stage_report and not passive}
                arm_report = {**stage_evidence, **report, **arm_report}
            key, candidate = _key(action, report, primary, candidates)
            label = _label(action, arm_report, key, candidate)
            group_arm = self._last_group["arms"][arm]
            if arm_report.get("arrived") is True or arm_report.get("arrived") is False:
                group_arm.update(arrived=arm_report["arrived"], measurement="reported")
            if action.get("kind") == "gripper" and _number(action.get("opening")) and action["opening"] >= .85:
                self._invalidate_arm(arm, tick)
            if label:
                group_arm["label"] = label
                if self._observe_object(action, arm_report, label, arm, key, tick):
                    group_arm["measurement"] = "reported"
        passive_arm, passive_label = _name(passive.get("arm")), _name(passive.get("label"))
        if passive_arm and passive_label and passive_arm not in self._last_group["arms"]:
            self._observe_object({}, passive, passive_label, passive_arm, None, tick)
            self._last_group["arms"][passive_arm] = {"label": passive_label, "measurement": "reported", "role": "passive"}
        for anomaly in _mapping(route_report.get("placement_guard")).get("anomalies") or ():
            row = _mapping(anomaly)
            label, reason = _name(row.get("label")), _name(row.get("reason"))
            if label in self._objects and reason in {"placed_support_lost", "placed_object_displaced", "placed_pose_unavailable"}:
                status = {"placed_support_lost": "absent", "placed_object_displaced": "disturbed"}.get(reason, "unknown")
                self._objects[label]["support"] = {"status": status, "native_tick": tick, "reason": reason}
        if self._last_group["status"] == "unmeasured" and any(
                arm["measurement"] == "reported" for arm in self._last_group["arms"].values()):
            self._last_group["status"] = "measured"

    def _invalidate_arm(self, arm, tick):
        for obj in self._objects.values():
            grip = obj["arms"].get(arm)
            if grip and (grip["two_finger_contact"]["status"] == "confirmed"
                         or grip["independent_lift"]["status"] == "confirmed"):
                for field in ("two_finger_contact", "independent_lift"):
                    grip[field] = {"status": "unknown", "native_tick": tick, "reason": "gripper_opening_requested"}

    def _observe_object(self, action, report, label, arm, key, tick):
        obj = self._objects.setdefault(label, {"support": _UNKNOWN_FACT, "arms": {}, "joints": {}})
        grip = obj["arms"].setdefault(arm, {"two_finger_contact": _UNKNOWN_FACT, "independent_lift": _UNKNOWN_FACT})
        changed = False

        def record(dest, field, status, **details):
            nonlocal changed
            dest[field] = {"status": status, "native_tick": tick, **details}
            changed = True

        if key:
            grip["last_attempted_grasp_key"] = key
        reason = _field(report, "interrupted")
        passive_slip = reason == _PASSIVE_SLIP and not action
        slip = reason == "object_slip" or passive_slip
        carried = passive_slip or action.get("carry_label") == label or action.get("kind") == "place"
        measured_key = key
        if not measured_key and carried and grip["two_finger_contact"]["status"] == "confirmed":
            measured_key = grip.get("last_measured_grasp_key")
        if measured_key and measured_key.startswith(f"{arm}/{label}/"):
            if site := _mapping(report.get("proposed_grasp_site")):
                self._grasp_sites[measured_key] = deepcopy(site)
            independent_slip = (passive_slip and report.get("other_load_bearing_contacts") == []
                                and _names(report.get("loaded_fingers")) == ["link7", "link8"])
            if reason in GRASP_FAILURES or independent_slip:
                failure = {"native_tick": tick, "reason": reason}
                if measured_key in self._grasp_sites:
                    failure["proposed_grasp_site"] = self._grasp_sites[measured_key]
                self._failed_grasps[measured_key] = failure
            elif report.get("independent_lift_confirmed") is True:
                self._failed_grasps.pop(measured_key, None)
        guard = _mapping(report.get("carry_guard"))
        fingers = _names(report.get("loaded_fingers", report.get("contact_fingers",
                         report.get("remaining_finger_contacts", guard.get("loaded_fingers")))))
        # An interrupted lift may end after the last contact sample at closure.
        stage, _ = _interrupted_stage(report, reason)
        stage_ticks = stage.get("applied_ticks")
        own_stage = stage if stage.get("arm", arm) == arm else {}
        interrupted_lift = (action.get("kind") == "pick" and report.get("failed_stage") == "test_lift"
                            and reason != "object_slip" and type(stage_ticks) is int and 0 < stage_ticks <= tick)
        if interrupted_lift and "loaded_fingers" not in own_stage:
            if previous := _names(report.get("contact_fingers")):
                grip["last_closure_sample"] = {"fingers": previous, "native_tick": tick - stage_ticks}
            fingers = _names(_mapping(own_stage.get("carry_guard")).get("loaded_fingers"))
            if fingers is None and reason not in _GRIP_LOSS:
                record(grip, "two_finger_contact", "unknown", reason=reason)
                record(grip, "independent_lift", "unknown", reason=reason)
        lift = report.get("object_lift_m")
        if _number(lift) and not interrupted_lift:
            grip["last_measured_lift"] = {"meters": lift, "native_tick": tick}
            changed = True
        if report.get("independent_lift_confirmed") is True and reason not in _GRIP_LOSS | {"object_slip"}:
            record(grip, "independent_lift", "confirmed")
            record(obj, "support", "absent", reason="independent_lift_confirmed")
        giver = _name(report.get("holding_arm"))
        if (action.get("kind") == "pick" and giver and giver != arm and
                (report.get("handover_receiver_group_grip_confirmed") is True or
                 report.get("handover_receiver_grip_confirmed") is True)):
            sample = _mapping(report.get("transfer_load_sample"))
            loads = _mapping(sample.get("arms")) if sample.get("native_tick") == tick else {}
            shared = bool(_names(loads.get(giver))) and _names(loads.get(arm)) == ["link7", "link8"]
            for hand in (arm, giver):
                held = obj["arms"].setdefault(hand, {"two_finger_contact": _UNKNOWN_FACT})
                record(held, "independent_lift", "absent" if shared else "unknown", reason="receiver_grip_at_handover")
        if completed_handover(action, report, tick):
            obj["last_handover"] = {"native_tick": tick, "giver": arm, "receiver": action["holding_arm"],
                                    "status": "giver_detached_and_receiver_alone_loaded"}
            changed = True
        transfer = interrupted_handover(action, report)
        if transfer:
            sample = _mapping(report.get("transfer_load_sample"))
            loads = _mapping(sample.get("arms")) if sample.get("native_tick") == tick else {}
            for hand in (arm, transfer["receiver"]):
                held = obj["arms"].setdefault(hand, {})
                loaded = _names(loads.get(hand))
                if loaded is None or not set(loaded) <= {"link7", "link8"}:
                    record(held, "two_finger_contact", "unknown", reason=reason)
                else:
                    record(held, "two_finger_contact", "confirmed" if len(loaded) == 2 else "absent", fingers=loaded)
                record(held, "independent_lift", "unknown", reason="handover_load_transfer_interrupted")
            self._recovery_options = {"native_tick": tick, "interrupted_handover": transfer}
        if reason in GRASP_FAILURES | _LIFT_CONTACT or passive_slip:
            record(grip, "independent_lift", "unknown" if slip else "absent", reason=reason)
        contact = measured_grasp_contact(report)
        if reason in _GRIP_LOSS:
            record(grip, "two_finger_contact", "absent", reason=reason)
        elif contact is not None:
            extra = {"fingers": fingers} if fingers is not None else {}
            record(grip, "two_finger_contact", "confirmed" if contact else "absent", **extra)
            if not contact:
                record(grip, "independent_lift", "absent", reason="grasp_contact_unconfirmed")
        elif fingers is not None:
            record(grip, "two_finger_contact", "confirmed" if len(fingers) == 2 else "absent", fingers=fingers)
            if len(fingers) < 2:
                record(grip, "independent_lift", "absent", reason="two_finger_contact_missing")
        elif report.get("opposed_load_confirmed") is True:
            record(grip, "two_finger_contact", "confirmed", reason="opposed_load_confirmed")
        elif slip:
            record(grip, "two_finger_contact", "unknown", reason=reason)
        if ((contact is True or (fingers is not None and len(fingers) == 2 and contact is not False))
                and reason not in _GRIP_LOSS and key):
            grip["last_measured_grasp_key"] = key
        if not transfer and reason == "holding_arm_contact_lost" and (holder := _name(report.get("holding_arm"))):
            held = obj["arms"].setdefault(holder, {})
            for field in ("two_finger_contact", "independent_lift"):
                record(held, field, "absent", reason=reason)
        if report.get("released") is True or report.get("detached") is True:
            record(grip, "two_finger_contact", "absent", reason="measured_detachment")
            record(grip, "independent_lift", "absent", reason="measured_detachment")
        if reason in _SUPPORT_LOSS:
            if action.get("kind") == "place" and reason in ("support_lost_on_release", "support_lost_on_retreat"):
                field = "contact_after_release" if reason == "support_lost_on_release" else "contact_after_retreat"
                remaining = _names(report.get(field))
                if remaining:
                    record(obj, "support", "bearing_contact", actors=remaining, label=_name(report.get("support_label")),
                           reason=reason)
                    record(grip, "independent_lift", "absent", reason="bearing_contact")
                else:
                    record(obj, "support", "absent" if remaining == [] else "unknown", reason=reason)
            else:
                record(obj, "support", "absent", reason=reason)
            if reason == "support_lost_on_release" and report.get("released") is not True and fingers is None:
                record(grip, "two_finger_contact", "unknown", reason=reason)
                if obj["support"]["status"] != "bearing_contact":
                    record(grip, "independent_lift", "unknown", reason=reason)
        else:
            placing = action.get("kind") == "place"
            support = _names(report.get("contact_after_retreat", report.get("supporting_actors")))
            if interrupted_lift:
                support = _names(own_stage.get("supporting_actors"))
            reference = _mapping(report.get("placement_reference"))
            if support is None and placing and report.get("released") is True:
                support = _names(reference.get("support_actors", report.get("contact_before_release")))
            if support is None and placing and reason == "support_contact_outside_target":
                support = _names(report.get("contact_before_release"))
            if support is None and report.get("detached") is True:
                support = _names(report.get("support_contacts"))
            if support:
                status = "confirmed_after_release" if placing and report.get("released") is True else "bearing_contact"
                record(obj, "support", status, actors=support, label=_name(report.get("support_label")))
                if grip["independent_lift"]["status"] == "confirmed":
                    record(grip, "independent_lift", "absent", reason="bearing_contact")
            elif support == [] and slip:
                record(obj, "support", "absent", reason="no_measured_supporting_contact")
            elif passive_slip:
                record(obj, "support", "unknown", reason="support_measurement_unavailable")
            elif placing and reason in {"support_contact_unconfirmed", "gripper_release_unconfirmed"}:
                record(obj, "support", "unknown", reason=reason)
        joint = _name(report.get("joint"))
        before = report.get("initial", report.get("joint_initial"))
        after = report.get("position", report.get("joint_observed"))
        if joint and _number(before) and _number(after):
            extra = {"target": report["target"]} if _number(report.get("target")) else {}
            record(obj["joints"], joint, "measured", initial=before, position=after, **extra)
        return changed

    def _observe_stall(self, actions, report, primary, reason, ticks, tick):
        """Track consecutive non-progressing failures by general (kind, arm, label, joint) pattern."""
        if ticks or report.get("detached") is True:
            self._action_seq += 1
        if reason == _PASSIVE_SLIP:
            return
        if not reason:
            if ticks or report.get("detached") is True or report.get("arrived") is True:
                if ticks and report.get("arrived") is True and any(a.get("kind") == "navigate" for a in actions):
                    self._stalls.clear()
                    self._persistent_streaks.clear()
                    return
                for action in actions:
                    kind = _name(action.get("kind"))
                    arm = _name(action.get("arm"))
                    if not kind or not arm:
                        continue
                    label = (_name(action.get("label")) or _name(action.get("carry_label"))
                             or _name(action.get("contact_label")) or _name(report.get("label")))
                    joint = _name(action.get("joint")) or _name(report.get("joint"))
                    self._stalls.pop((kind, arm, label, joint), None)
                    if kind == "hand":
                        for k in [k for k in self._stalls if k[0] == "hand" and k[1] == arm]:
                            self._stalls.pop(k, None)
                    elif kind == "disengage" and report.get("detached") is True:
                        for k in [k for k in self._stalls if k[1] == arm]:
                            self._stalls.pop(k, None)
                        for pk in [pk for pk in self._persistent_streaks if pk[0] == "pose" and pk[1] == arm]:
                            self._persistent_streaks.pop(pk, None)
                    elif kind == "gripper" and _number(action.get("opening")) and action["opening"] >= .85:
                        for k in [k for k in self._stalls if k[0] == "pose" and k[1] == arm]:
                            self._stalls.pop(k, None)
                        for pk in [pk for pk in self._persistent_streaks if pk[0] == "pose" and pk[1] == arm]:
                            self._persistent_streaks.pop(pk, None)
                    elif kind == "touch" and ticks:
                        # Touch is a setup step before articulate; clear only touch/hand/disengage stalls,
                        # never articulate or pick stalls.
                        for k in [k for k in self._stalls if k[1] == arm and k[0] in ("touch", "hand", "disengage")]:
                            self._stalls.pop(k, None)
                    elif kind in ("pick", "place", "articulate", "home") and ticks:
                        for k in [k for k in self._stalls if k[1] == arm]:
                            self._stalls.pop(k, None)
                        if kind in _PERSISTENT_STALL_KINDS:
                            for pk in [pk for pk in self._persistent_streaks
                                       if pk[1] == arm and (label is None or pk[2] in (None, label))]:
                                self._persistent_streaks.pop(pk, None)
                    elif kind == "pose" and ticks:
                        for k in [k for k in self._stalls if k[1] == arm and k[0] in ("hand", "disengage")]:
                            self._stalls.pop(k, None)
                        for pk in [pk for pk in self._persistent_streaks
                                   if pk[0] == "pose" and pk[1] == arm
                                   and "object_slip" not in self._persistent_streaks[pk].get("reasons", ())]:
                            self._persistent_streaks.pop(pk, None)
            return
        kind = _name(primary.get("kind"))
        arm = _name(primary.get("arm"))
        if not kind or not arm:
            return
        rejection = _mapping(report.get("rejection"))
        code = _field(rejection, "rejected") or reason
        label = (_name(report.get("label")) or _name(primary.get("label"))
                 or _name(primary.get("carry_label")) or _name(primary.get("contact_label")))
        joint = _name(report.get("joint")) or _name(primary.get("joint"))
        sig = (kind, arm, label, joint)
        old = self._stalls.get(sig)
        reasons = list(old["reasons"]) if old else []
        attempts = (old["attempts"] + 1) if old else 1
        if kind in _PERSISTENT_STALL_KINDS or (kind == "pose" and code in ("object_slip", "arrival_mismatch")):
            pkey = (kind, arm, label)
            p_old = self._persistent_streaks.get(pkey)
            p_reasons = list(p_old["reasons"]) if p_old else []
            for r in reasons:
                if r not in p_reasons:
                    p_reasons.append(r)
            if code and code not in p_reasons:
                p_reasons.append(code)
            p_reasons = p_reasons[-4:]
            p_attempts = (p_old["attempts"] + 1) if p_old else 1
            self._persistent_streaks[pkey] = {"attempts": p_attempts, "reasons": p_reasons}
            if len(self._persistent_streaks) > 12:
                self._persistent_streaks.pop(next(iter(self._persistent_streaks)), None)
            attempts = max(attempts, p_attempts)
            reasons = p_reasons
        elif code and code not in reasons:
            reasons.append(code)
            reasons = reasons[-4:]
        entry = {
            "kind": kind,
            "arm": arm,
            "attempts": attempts,
            "reasons": reasons,
            "last_reason": code,
            "last_native_tick": tick,
            "last_applied_ticks": ticks,
            "last_action_seq": self._action_seq,
        }
        if label:
            entry["label"] = label
        if joint:
            entry["joint"] = joint
        stage = _name(report.get("failed_stage")) or _name(rejection.get("stage")) or _name(report.get("stage"))
        if stage:
            entry["failed_stage"] = stage
        if kind == "pose" and code == "arrival_mismatch" and _number(report.get("position_error_m")):
            entry["last_position_error_m"] = round(float(report["position_error_m"]), 4)
        if kind == "articulate":
            before = report.get("initial", report.get("joint_initial"))
            after = report.get("position", report.get("joint_observed"))
            target = report.get("target", primary.get("joint_target"))
            if _number(before) and _number(after):
                entry["last_initial"] = before
                entry["last_position"] = after
                entry["zero_progress"] = abs(after - before) < 0.015
            if _number(target):
                entry["last_target"] = target
            at_limit = report.get("at_joint_limit")
            if type(at_limit) is bool or _name(at_limit):
                entry["at_joint_limit"] = at_limit
            for flag_k in ("opposite_direction_detected", "contact_lost_during_arc"):
                if report.get(flag_k) is True:
                    entry[flag_k] = True
            for lim_k in ("joint_lower", "joint_upper"):
                if _number(report.get(lim_k)):
                    entry[lim_k] = report[lim_k]
        self._stalls[sig] = entry
        if len(self._stalls) > 8:
            oldest = min(self._stalls, key=lambda k: self._stalls[k]["last_native_tick"])
            self._stalls.pop(oldest, None)

    def _observe_route(self, actions, report, primary, candidates, reason, failed_command, ticks, tick):
        passive_slip = reason == _PASSIVE_SLIP
        route = None if passive_slip else _route(actions, report, primary, candidates, self._objects)
        if not reason:
            if route and (ticks or report.get("detached") is True) and any(
                    report.get(field) is True for field in ("arrived", "released", "detached", "independent_lift_confirmed")):
                self._failures = deque((row for row in self._failures if row["route"] != route), maxlen=12)
            return
        rejection = _mapping(report.get("rejection"))
        reason = _field(rejection, "rejected") or reason
        stage = _name(report.get("failed_stage")) or _name(rejection.get("stage")) or _name(report.get("stage"))
        sites = _sites(report, reason, primary)
        if (not sites and not is_collision_reason(reason) and not passive_slip
                and reason not in GRASP_FAILURES | _PREGRASP_FAILURES | _LIFT_CONTACT | _SUPPORT_LOSS | _ARTICULATION_FAILURES | _DISENGAGE_FAILURES):
            return
        failed_arm = _name(report.get("arm")) or _name(rejection.get("arm")) or _name(primary.get("arm"))
        stage_pose = _pose(failed_command.get("pose"), 7)
        key_eligible = bool(sites or reason in GRASP_FAILURES | _PREGRASP_FAILURES | _ARTICULATION_FAILURES | _DISENGAGE_FAILURES)
        key = (route, reason, stage, stage_pose, sites, failed_arm) if route and key_eligible else None
        old = next((row for row in self._failures if key is not None and row["key"] == key), None)
        if old:
            self._failures.remove(old)
        failure = {"key": key, "route": route, "reason": reason, "stage": stage, "arm": failed_arm,
                   "collision_sites": sites, "attempts": old["attempts"] + 1 if old else 1,
                   "last_native_tick": tick, "last_applied_ticks": ticks}
        if stage_pose and not passive_slip:
            failure["failed_stage_pose"] = stage_pose
        label = _name(report.get("label")) or _name(primary.get("label")) or _name(primary.get("carry_label"))
        if label:
            failure["label"] = label
        if passive_slip:
            for field in ("translation_m", "rotation_deg"):
                if _number(report.get(field)):
                    failure[field] = report[field]
            if (support := _names(report.get("supporting_actors"))) is not None:
                failure["supporting_actors"] = support
        self._failures.append(failure)

    def context(self):
        """Return a serializable snapshot that cannot mutate the evidence ledger."""
        repeated = []
        recent = []
        for row in reversed(self._failures):
            entry = {key: value for key, value in row.items() if key not in {"key", "route"}}
            if row["route"]:
                entry["route"] = [dict(action) for action in row["route"]]
            else:
                entry["route_identity"] = "unknown"
            if row["reason"] in GRASP_FAILURES:
                entry["recovery"] = ("Recheck contact, lift, and support at the current pose. Choose a different grasp "
                                     "or departure direction for the next attempt.")
            elif row["reason"] == _PASSIVE_SLIP:
                entry["recovery"] = ("Recheck the idle arm's grip and support. Stabilize the object or use a different "
                                     "approach with the moving arm.")
            elif row["reason"] in _SUPPORT_LOSS:
                entry["recovery"] = "Recheck load-bearing contact at the current pose before releasing or retreating."
            elif row["reason"] in _ARTICULATION_FAILURES:
                entry["recovery"] = ("Check measured joint position against its limits. If already at/near the limit "
                                     "or motion was near zero, disengage or re-contact on the moving link instead of repeating articulate.")
            elif row["reason"] in _DISENGAGE_FAILURES:
                entry["recovery"] = ("Inspect active contacts before repeating disengage. Adjust hand posture or retreat "
                                     "along a screened collision-free direction.")
            else:
                entry["recovery"] = ("Keep any verified hold or placement. Recheck clearance at the current pose and "
                                     "approach via a different waypoint or use a different grasp.")
            (repeated if row["attempts"] > 1 else recent).append(entry)
        result = {"objects": self._objects, "last_group": self._last_group,
                  "recent_failures": recent[:4], "repeated_failures": repeated[:4]}
        stalls = []
        for row in sorted(self._stalls.values(), key=lambda r: (r["last_native_tick"], r["attempts"]), reverse=True):
            if row["attempts"] < 2:
                continue
            if self._action_seq - row.get("last_action_seq", self._action_seq) > 2:
                continue
            item = {k: v for k, v in row.items() if k != "last_action_seq"}
            if row["kind"] == "articulate":
                item["recovery"] = (
                    "Repeated articulate stall on this object/joint. Compare last_position against declared joint limits; "
                    "if already at/near limit or zero_progress is true, stop retrying top-edge/friction contacts—engage "
                    "a positive driving face (under-lip scoop/hook or opposed side pinch), brace an unfixed base with "
                    "the opposite arm, or swap arms."
                )
            elif row["kind"] == "pick":
                item["recovery"] = (
                    "Repeated pick failure on this object. Stop retrying similar grasp sites or preshapes; switch "
                    "approach direction, contact region, or preshape (e.g. under-lip scoop/hook or lateral pinch), "
                    "brace an unfixed base with the opposite arm, or swap arms."
                )
            elif row["kind"] == "disengage":
                item["recovery"] = (
                    "Repeated disengage stall. Stop repeating identical disengage; inspect contacts, adjust hand posture, "
                    "or retreat along a screened collision-free path."
                )
            elif row["kind"] == "hand":
                item["recovery"] = (
                    "Repeated in-place hand preshape collision. Move the wrist slightly clear of nearby surfaces "
                    "before changing preshape."
                )
            elif row["kind"] == "home":
                item["recovery"] = (
                    "Repeated home failure near contact. Clear active contact via disengage or a short "
                    "collision-free retreat waypoint before calling home."
                )
            elif row["kind"] == "pose" and row.get("last_reason") == "object_slip":
                item["recovery"] = (
                    "Repeated object_slip while carrying or rotating this object. Stop attempting large in-air "
                    "rotations with this grip; set the object down gently (or onto its side on open support), "
                    "release, and regrasp a balanced body/rim site or switch arms."
                )
            elif row["kind"] == "pose" and row.get("last_reason") == "arrival_mismatch":
                item["recovery"] = (
                    "Repeated arrival_mismatch on pose moves. Check position_error_m and contacts: if the wrist "
                    "settled within ~5–15 mm (payload gravity sag or compliant contact), proceed directly to the "
                    "next action instead of retrying the same pose; otherwise clear contact or choose a less "
                    "constrained waypoint/arm."
                )
            else:
                item["recovery"] = (
                    "Repeated failure on the same action pattern. Inspect contacts and current state, then change arm, "
                    "approach, or strategy."
                )
            stalls.append(item)
            if len(stalls) >= 3:
                break
        if stalls:
            result["action_stalls"] = stalls
        if self._recovery_options:
            result["recovery_at_current_tick"] = self._recovery_options
        return deepcopy(result)
