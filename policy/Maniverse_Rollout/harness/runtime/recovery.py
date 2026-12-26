"""Read-only recovery work due at the next observed decision boundary."""
import math

from .progress import GRASP_FAILURES, completed_handover, interrupted_handover, is_collision_reason


_GOAL_FIELDS = ("placement_id", "goal_object_pose", "approach_offset_m", "support_label")
_CAUSE_FIELDS = ("arm", "label", "link", "links", "other_arm", "other_link", "obstacle", "path_tick", "path_sample",
                 "clearance_mm", "normal_from_link_to_obstacle", "normal_frame", "failed_stage", "rotation_deg",
                 "translation_m", "loaded_fingers", "supporting_actors", "position", "joint", "target")
PUSH_ARC_STOPS = frozenset({"native_path_leaves_joint_arc", "planner_found_no_path", "trajectory_optimization_failed",
                            "push_prefix_insufficient_progress"})
SOURCE_GRAVITY_METRICS = ("contact_line_nm", "jaw_axis_nm", "total_nm")
_GRASP_PREREQUISITE_STATUSES = frozenset({
    "await_safe_setdown",
    "await_detachment",
    "await_open_gripper",
    "await_supported_recovery_choice",
    "await_stable_transfer",
    "await_wrist_clearance",
})
_GRASP_TERMINAL_REASONS = frozenset({
    "target_out_of_arm_reach",
})
_NON_ROUTE_RECOVERY_KINDS = frozenset({"hand", "gripper", "disengage", "navigate"})
_NON_ROUTE_RECOVERY_REASONS = frozenset({"unexpected_pick_contact", "placement_terminal_hand_collision"})


def source_gravity_metrics(row):
    if not isinstance(row, dict):
        return {}
    return {key: row[key] for key in SOURCE_GRAVITY_METRICS if key in row
            and type(row[key]) in (float, int) and math.isfinite(row[key]) and row[key] >= 0}


def _pickup_gravity_moments(report, before, after):
    """Keep the executed pickup's predicted source and measured closure separate."""
    evidence = {}
    predicted = report.get("predicted_gravity_moment")
    if isinstance(predicted, dict) and (moments := source_gravity_metrics(predicted.get("source"))):
        evidence["predicted_source"] = {"native_tick": before, "moments": moments}
        if isinstance(predicted.get("scope"), str):
            evidence["predicted_source"]["scope"] = predicted["scope"]
    measured = report.get("measured_gravity_moments")
    close = measured.get("close") if isinstance(measured, dict) else None
    if moments := source_gravity_metrics(close):
        evidence["measured_close"] = {"moments": moments}
        if isinstance(close.get("scope"), str):
            evidence["measured_close"]["scope"] = close["scope"]
        stages = report.get("stages")
        end = before
        for stage in stages if isinstance(stages, list) else ():
            count = stage.get("ticks") if isinstance(stage, dict) else None
            if type(count) is not int or count < 0 or end + count > after:
                break
            end += count
            if stage.get("stage") == "close":
                if count:
                    evidence["measured_close"]["native_tick"] = end
                break
    return evidence


def grasp_query_origin(tool, args, tick, previous=None):
    # A physical pickup can appear under several different delivery goals.
    # The shared candidate ID alone cannot distinguish the intended destination.
    if tool not in ("propose_grasp", "propose_edge_grasp"):
        return previous
    args = dict(args)
    ambiguous = bool(previous and (previous.get("goal_ambiguous") or any(
        previous["input"].get(field) != args.get(field) for field in _GOAL_FIELDS)))
    if ambiguous:
        args = {k: v for k, v in args.items() if k not in _GOAL_FIELDS}
    return {"tool": tool, "input": args, "native_tick": tick, "goal_ambiguous": ambiguous}


def conditional_pickup_goals(result, args, tick):
    """Associate a donor pickup with the actual conditional routes returned for it."""
    if not isinstance(args, dict) or result.get("native_tick") != tick:
        return {}
    destinations = {}
    label, support = args.get("label"), args.get("support_label")
    if not label or not support:
        return destinations
    for route in result.get("handover_options", ()):
        giver, receiver, placement = (route.get(k) for k in ("giver", "receiver", "placement_id"))
        if not giver or not receiver or giver == receiver or not placement:
            continue
        for fit in route.get("conditional_exchanges", ()):
            query = fit.get("handover_query_after_pick") or {}
            identity = (label, giver, receiver, placement, fit.get("receiver_grasp_key"))
            if (not identity[-1] or tuple(query.get(k) for k in (
                    "label", "giver", "receiver", "placement_id", "preferred_receiver_grasp_key")) != identity):
                continue
            donor, key = fit.get("giver_pickup_id"), fit.get("giver_grasp_key")
            if donor and key and donor in route.get("giver_pickup_ids", ()):
                destinations.setdefault((giver, donor, key), set()).add(placement)
    return destinations


def push_fallback_collision(report, reason):
    """Retain the matching physical rejection from an articulated push's fallback attempts."""
    reported_collision = is_collision_reason(reason)
    if not reported_collision and reason not in PUSH_ARC_STOPS:
        return None
    recoveries = report.get("push_recoveries")
    if isinstance(recoveries, (list, tuple)) and recoveries:
        last = recoveries[-1]
        if (isinstance(last, dict) and last.get("confirmed") is False
                and last.get("interrupted") == reason and reported_collision):
            failure = last.get("rejection")
            if isinstance(failure, dict) and failure.get("rejected") == reason:
                return failure
    rows = report.get("push_arc_fallbacks")
    for row in reversed(rows if isinstance(rows, (list, tuple)) else ()):
        failure = row.get("rejection") if isinstance(row, dict) else None
        nested = failure.get("rejected") if isinstance(failure, dict) else None
        if isinstance(nested, str) and (nested == reason if reported_collision else is_collision_reason(nested)):
            return failure
    return None


def _outcome(report):
    reason = report.get("interrupted") or report.get("rejected")
    if not isinstance(reason, str):
        return None, {}
    stages = report.get("stages") or []
    stage = stages[-1].get("result") if stages and isinstance(stages[-1], dict) else None
    details = dict(report)
    if isinstance(stage, dict) and reason in (stage.get("interrupted"), stage.get("rejected")):
        details.update(stage)
    rejection = details.get("rejection")
    if isinstance(rejection, dict):
        details.update(rejection)
        reason = rejection.get("rejected") or reason
    collision = details.get("collision") or details.get("unexpected_contact")
    if isinstance(collision, dict):
        details = {**collision, **details}
    if not any(details.get(key) is not None for key in ("link", "links", "obstacle", "path_sample", "path_tick")):
        if fallback := push_fallback_collision(report, reason):
            reason = fallback["rejected"]
            details.update({key: value for key, value in fallback.items() if details.get(key) is None})
    return reason, {k: details[k] for k in _CAUSE_FIELDS if k in details}


def _object(action):
    return action.get("label") or action.get("carry_label") or action.get("contact_label")


def touch_push_goal(action, report, candidate, before):
    if (action.get("kind") != "touch" or candidate.get("contact_mode") != "push"
            or not (report.get("contact_mode") == "push" or report.get("rejected") == "push_requires_free_gripper")):
        return None
    source = candidate.get("source_query") or {}
    args = source.get("input") or {}
    if (source.get("tool") != "propose_edge_grasp" or source.get("native_tick") != before
            or args.get("contact_mode") != "push" or args.get("arm") != action.get("arm")
            or not all(isinstance(args.get(k), str) for k in ("arm", "label", "joint"))
            or type(args.get("joint_target")) not in (int, float) or not math.isfinite(args["joint_target"])
            or any(candidate.get(k) != args[k] for k in ("label", "joint", "joint_target"))):
        return None
    return {k: args[k] for k in ("arm", "label", "joint", "joint_target")}


def unexpected_push_stop(action, report, setup_goal=None):
    """Keep the native pad monitor's contact evidence bound to its joint operation."""
    reason = report.get("interrupted") or report.get("rejected")
    if action.get("kind") == "touch" and setup_goal and reason == "push_requires_free_gripper":
        intent, contact = setup_goal, report.get("evidence")
    elif action.get("kind") == "touch" and setup_goal and reason == "unexpected_push_contact":
        intent, contact = setup_goal, report.get("contact")
    elif (reason == "unexpected_push_contact" and action.get("kind") == "articulate"
          and all(isinstance(action.get(k), str) for k in ("arm", "label", "joint"))
          and report.get("joint") == action["joint"] and report.get("target") == action.get("joint_target")):
        intent, contact = action, report.get("push_contact")
    else:
        return None
    if (not all(isinstance(intent.get(key), str) and intent[key] for key in ("arm", "label", "joint"))
            or intent["arm"] != action.get("arm") or type(intent.get("joint_target")) not in (int, float)
            or not math.isfinite(intent["joint_target"]) or not isinstance(contact, dict)
            or (reason == "unexpected_push_contact" and contact.get("confirmed") is not False)
            or type(contact.get("loaded")) is not bool):
        return None
    measured = contact.get("measured_joint_position")
    final = measured if setup_goal else report.get("position")
    wrong, finger = contact.get("unexpected_contacts"), contact.get("expected_finger")
    if (not isinstance(wrong, list) or not all(isinstance(actor, str) and actor for actor in wrong)
            or not (wrong or contact.get("loaded") is True) or not isinstance(finger, str) or not finger
            or not all(type(v) in (int, float) and math.isfinite(v) for v in (measured, final))
            or not math.isclose(measured, final, abs_tol=1e-6)):
        return None
    return {"reason": reason, "arm": intent["arm"], "label": intent["label"],
            "joint": intent["joint"], "target": intent["joint_target"], "position": measured,
            "expected_finger": finger, "unexpected_contacts": list(wrong), "expected_finger_loaded": contact.get("loaded")}


def unloaded_push_pad(push):
    """Recognize the exact current pad's clean zero-load near-contact evidence."""
    if not isinstance(push, dict):
        return False
    separation = push.get("pad_separation_m")
    return (push.get("confirmed") is False and push.get("loaded") is False
            and push.get("nearby_distal_pad") is True and push.get("expected_finger") in ("link7", "link8")
            and push.get("unexpected_contacts") == [] and push.get("inward_impulse_Ns") == 0
            and type(separation) in (int, float) and -.001 <= separation <= .0015)


def partial_push_rejection(action, report):
    """Recognize a measured push that advanced the joint before exhausting its reachable arc."""
    reason = report.get("interrupted")
    if action.get("kind") != "articulate" or reason not in PUSH_ARC_STOPS | {"no_ik_solution"}:
        return None
    push = report.get("push_contact")
    near = isinstance(push, dict) and reason == "push_prefix_insufficient_progress" and unloaded_push_pad(push)
    if not isinstance(push, dict) or not (near or (push.get("confirmed") is True and push.get("loaded") is True)):
        return None
    initial, position, target = (report.get(k) for k in ("initial", "position", "target"))
    measured = push.get("measured_joint_position")
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (initial, position, target, measured)):
        return None
    if (not all(isinstance(action.get(k), str) for k in ("arm", "label", "joint"))
            or report.get("joint") != action["joint"] or target != action.get("joint_target")
            or not math.isclose(measured, position, abs_tol=1e-6) or (position-initial)*(target-position) <= 0):
        return None
    return {"reason": reason, "arm": action["arm"], "label": action["label"], "joint": action["joint"],
            "initial": initial, "position": position, "target": target,
            **({"pad_state": "unloaded_nearby_pad", "pad_separation_m": push["pad_separation_m"]} if near else {})}


def _slipped_carry_start(primary, report, arm, label, before, after):
    command, result = primary, report
    stage_ticks = after - before
    if primary.get("kind") in ("pick", "place"):
        stages = report.get("stages") or []
        if not stages or not isinstance(stages[-1], dict):
            return None
        stage = stages[-1]
        command, result = stage.get("command"), stage.get("result")
        stage_ticks = stage.get("ticks")
    if (not isinstance(command, dict) or not isinstance(result, dict)
            or command.get("kind") != "pose" or command.get("carry_label") != label
            or "support_label" in command or "contact_label" in command
            or result.get("interrupted") != "object_slip" or result.get("arm") != arm
            or result.get("label") != label):
        return None
    ticks = result.get("applied_ticks")
    if type(ticks) is not int or type(stage_ticks) is not int or ticks != stage_ticks or not 0 < ticks <= after - before:
        return None
    return after - ticks


def _failed_supported_withdrawal(action, report, tick):
    if (action.get("kind") != "disengage" or "holding_arm" in action
            or report.get("contact_mode") != "supported_single_fingertip"
            or report.get("interrupted") != "object_or_joint_drift"
            or report.get("failed_stage") != "withdraw_fingertip" or report.get("detached") is not False):
        return None
    rows, support = report.get("contacts"), report.get("support_contacts")
    if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
            or not isinstance(support, list) or len(support) != 1 or not isinstance(support[0], str)):
        return None
    tip = rows[0]
    if tip.get("link") not in ("link7", "link8") or not isinstance(tip.get("object_body"), str):
        return None
    return {"native_tick": tick, "supporting_actor": support[0], "contact_link": tip["link"],
            "contact_body": tip["object_body"], "reason": "object_or_joint_drift",
            **{key: report[key] for key in ("root_translation_m", "root_rotation_deg")
               if type(report.get(key)) in (int, float) and math.isfinite(report[key])}}


class RecoveryQueue:
    """Retain the object or blocked goal, expiring actionable options after motion."""

    def __init__(self):
        self.route = None
        self.grasps = {}
        self.sources = {}
        self.current = {}
        self.handover_destinations = {}
        self._exhausted_route_keys = set()
        self.tick = None

    def remember_handover(self, args, result, tick):
        query = result.get("receiver_query")
        key = result.get("receiver_grasp_key")
        if (result.get("native_tick") != tick or not isinstance(args, dict) or not isinstance(query, dict)
                or not isinstance(key, str) or not key or query.get("preferred_grasp_key") != key
                or not all(isinstance(args.get(k), str) and args[k] for k in ("label", "giver", "receiver"))
                or (query.get("label"), query.get("holding_arm"), query.get("arm")) !=
                   (args["label"], args["giver"], args["receiver"])):
            return
        identity = (args["label"], args["giver"], args["receiver"], key)
        target = {k: v for k, v in args.items() if k in _GOAL_FIELDS}
        if identity in self.handover_destinations and self.handover_destinations[identity] != target:
            target = None  # The executed pickup does not identify which of the two destinations was intended.
        self.handover_destinations[identity] = target

    def observe(self, actions, report, before, after, visible):
        if self.tick != after:
            self.current.clear()
            self._exhausted_route_keys.clear()
            self.tick = after
        reason, evidence = _outcome(report)
        active = [a for a in actions if isinstance(a.get("arm"), str)]
        contact_arm = evidence.get("arm")
        matching = [a for a in active if a["arm"] == contact_arm] if contact_arm else active
        primary = (matching[0] if len(matching) == 1 else
                   next((a for a in matching if a.get("kind") in ("pick", "place", "articulate")), {}))
        arm = contact_arm or primary.get("arm")
        label = evidence.get("label") or report.get("label") or _object(primary)
        candidate = visible.get(primary.get("candidate_id"), {})
        label = label or candidate.get("label")
        grasp_key = report.get("grasp_key") or candidate.get("grasp_key")
        if not label and arm and isinstance(grasp_key, str) and grasp_key.startswith(arm + "/"):
            parts = grasp_key.split("/", 2)
            label = parts[1] if len(parts) == 3 else None
        if primary.get("kind") == "pick" and arm and label and before < after:
            self.sources[arm, label] = {k: v for k, v in {
                "grasp_key": grasp_key, "source_query": candidate.get("source_query"),
                "proposed_grasp_site": report.get("proposed_grasp_site")}.items() if v is not None}
            if moments := _pickup_gravity_moments(report, before, after):
                self.sources[arm, label]["source_gravity_moments"] = moments
            if not reason and (report.get("handover_receiver_group_grip_confirmed") is True
                               or report.get("handover_receiver_grip_confirmed") is True):
                self.sources[arm, label]["received_from"] = report.get("holding_arm") or candidate.get("holding_arm")
        if label and not reason and report.get("independent_lift_confirmed") is True:
            self.grasps.pop(label, None)
            self.current.pop(("grasp", label), None)
            self.handover_destinations = {k: v for k, v in self.handover_destinations.items() if k[0] != label}
        pending = self.grasps.get(label, {})
        if (before < after and pending.get("giver") == primary.get("arm")
                and pending.get("arm") == primary.get("holding_arm") and completed_handover(primary, report, after)):
            self.grasps.pop(label, None)
            self.current.pop(("grasp", label), None)
        if not reason and before < after:
            arm_reports = report.get("arms", {})
            for action in active:
                carried = action.get("carry_label")
                measured = arm_reports.get(action["arm"], {})
                if carried and measured.get("label") == carried and measured.get("independent_lift_confirmed") is True:
                    self.grasps.pop(carried, None)
                    self.current.pop(("grasp", carried), None)
        if before < after:
            if any(a.get("kind") == "navigate" for a in actions):
                # Base locomotion changes the entire arm workspace; retire older
                # arm-workspace recovery records. Any slip caused by this very
                # navigation is freshly registered below.
                self.route = None
                self.current.pop(("route", None), None)
                for stale_label in list(self.grasps):
                    self.grasps.pop(stale_label, None)
                    self.current.pop(("grasp", stale_label), None)
            # A clearance/disengagement can make a previously loaded push arm available.
            if self.route:
                retry_actions = [a for a in active if a["arm"] == self.route["evidence"].get("arm")]
                if not self.route.get("deferred") or any(
                        a.get("kind") not in ("disengage", "pose", "gripper", "home")
                        or _object(a) not in (None, self.route["evidence"].get("label")) for a in retry_actions):
                    self.route = None
                elif retry_actions:
                    self.route["due"] = True
            for item_label, item in list(self.grasps.items()):
                last_status = item.get("last_status")
                awaiting_prereq = last_status is None or last_status in _GRASP_PREREQUISITE_STATUSES
                relevant = {item["arm"], *item.get("observed_arms", ())}
                targeted_self = label == item_label or any(_object(a) == item_label for a in active)
                targeted_other = any(
                    (_object(a) not in (None, item_label))
                    or (a.get("carry_label") not in (None, item_label))
                    for a in active
                )
                if not awaiting_prereq and not targeted_self and targeted_other:
                    self.grasps.pop(item_label, None)
                    self.current.pop(("grasp", item_label), None)
                    continue
                if awaiting_prereq:
                    if any(a["arm"] in relevant for a in active) or targeted_self:
                        item["due"] = True
                else:
                    blocked_arms = set(item.get("observed_arms", ()))
                    if targeted_self or any(a["arm"] in blocked_arms for a in active):
                        item["due"] = True
            pending = self.grasps.get(label)
            if (len(active) == 1 and pending and primary.get("arm") == pending["arm"]
                    and primary.get("label") == label):
                withdrawal = _failed_supported_withdrawal(primary, report, after)
                if withdrawal:
                    pending["supported_withdrawal"] = withdrawal

        collision = bool(reason and is_collision_reason(reason))
        partial_push = partial_push_rejection(primary, report) if before < after and len(active) == 1 else None
        setup_goal = touch_push_goal(primary, report, candidate, before) if len(active) == 1 else None
        contact_stop = unexpected_push_stop(primary, report, setup_goal) if len(active) == 1 else None
        blocked_closure = (collision and before < after and primary.get("kind") == "pick" and primary.get("test_lift") is not False
                           and evidence.get("failed_stage") == "close" and candidate.get("lift_pose") is not None
                           and bool(arm and label and grasp_key))
        non_route_only = (
            not partial_push and not contact_stop
            and (
                all(a.get("kind") in _NON_ROUTE_RECOVERY_KINDS for a in active)
                or reason in _NON_ROUTE_RECOVERY_REASONS
            )
        )
        if (collision or partial_push or contact_stop) and active and not blocked_closure and not non_route_only:
            cause = contact_stop or ({**evidence, "reason": reason} if collision else partial_push)
            if arm:
                cause.setdefault("arm", arm)
            if label:
                cause.setdefault("label", label)
            # Repeated zero-tick rejections do not spend planning time on the same routes or
            # re-run exhausted route comparisons for the same (arm, label, reason) at this tick.
            route_key = (cause.get("arm"), cause.get("label"), cause.get("reason"))
            same_tick_exhausted = (
                before == after and not partial_push and not contact_stop
                and route_key in self._exhausted_route_keys
            )
            if not same_tick_exhausted and not (
                self.route and self.route["failed_tick"] == after and self.route["actions"] == actions
                and self.route["evidence"] == cause
            ):
                push = report.get("push_contact")
                deferred = bool(contact_stop or (primary.get("kind") == "articulate" and isinstance(push, dict)
                                and (push.get("loaded") is True or unloaded_push_pad(push))))
                self.route = {"due": True, "deferred": deferred, "actions": actions, "report": report,
                              "failed_tick": after, "evidence": cause}
                if setup_goal:
                    self.route["push_setup_goal"] = setup_goal
                self.current.pop(("route", None), None)
        articulated_pick = (
            primary.get("kind") == "pick"
            and (primary.get("test_lift") is False or bool(candidate.get("joint")) or bool(report.get("joint")))
        )
        if (before < after and arm and label and not articulated_pick
                and (blocked_closure or reason in GRASP_FAILURES | {"passive_object_slip"})):
            origin = self.sources.get((arm, label), {})
            pending = {**origin, "due": True, "arm": arm, "label": label, "failed_tick": after,
                       "reason": reason, "evidence": evidence}
            if grasp_key is not None and origin.get("grasp_key") != grasp_key:
                pending.pop("source_gravity_moments", None)
            if origin.get("source_query", {}).get("goal_ambiguous"):
                pending["goal_requires_refresh"] = True
            if isinstance(report.get("regrasp_setdown_query"), dict):
                pending["regrasp_setdown_query"] = report["regrasp_setdown_query"]
            if reason == "object_slip":
                start = _slipped_carry_start(primary, report, arm, label, before, after)
                if start is not None:
                    pending.update(carry_start_tick=start, target_support=report.get("support_label"))
            self.grasps[label] = pending
        if before < after and (transfer := interrupted_handover(primary, report)):
            receiver, giver = transfer["receiver"], transfer["giver"]
            source = self.sources.get((receiver, label), {})
            if source.get("received_from") != giver:
                source = {}
            key = source.get("grasp_key")
            goal = self.handover_destinations.get((label, giver, receiver, key))
            inputs = {"arm": receiver, "label": label, **(goal or {})}
            pending = {"arm": receiver, "label": label, "due": True, "failed_tick": after,
                       "reason": "handover_load_transfer_interrupted", "evidence": transfer,
                       "giver": giver, "observed_arms": [giver, receiver],
                       "goal_requires_refresh": not bool(goal), "grasp_key": key,
                       "source_query": {"tool": (source.get("source_query") or {}).get("tool"),
                                        "input": inputs, "native_tick": after}}
            if source.get("proposed_grasp_site"):
                pending["proposed_grasp_site"] = source["proposed_grasp_site"]
            self.grasps[label] = pending

    def new_worker(self):
        """The resumed scene has a fresh placement registry and no previous query IDs."""
        self.current.clear()
        self.handover_destinations.clear()
        self._exhausted_route_keys.clear()
        for pending in [*self.sources.values(), *self.grasps.values()]:
            query = pending.get("source_query")
            if query and "placement_id" in query["input"]:
                pending["source_query"] = {**query, "input": {k: v for k, v in query["input"].items()
                                                           if k not in _GOAL_FIELDS}, "goal_ambiguous": True}
                pending["goal_requires_refresh"] = True
        if self.route:
            self.route["due"] = True
        for pending in self.grasps.values():
            pending["due"] = True

    def comparisons(self, compare, remaining_ticks):
        for kind, key, pending in [("route", None, self.route),
                                   *(("grasp", label, item) for label, item in list(self.grasps.items()))]:
            if not pending or not pending.get("due"):
                continue
            pending["due"] = False
            result = compare(kind, pending, remaining_ticks=remaining_ticks)
            if not isinstance(result, dict):
                result = {"status": "comparison_unavailable", "reason": "no_supported_recovery_query"}
            retired = False
            if kind == "route":
                pending["deferred"] = result.get("retry_after_state_change") is True
                if (result.get("status") in ("no_feasible_route", "comparison_unavailable")
                        and not pending["deferred"]):
                    ev = pending.get("evidence") or {}
                    self._exhausted_route_keys.add((ev.get("arm"), ev.get("label"), ev.get("reason")))
                if result.get("status") == "comparison_unavailable" and not pending["deferred"]:
                    self.route = None
                    self.current.pop((kind, key), None)
                    retired = True
            else:
                status = result.get("status")
                pending["last_status"] = status
                observed_arms = sorted({*result.get("touching_arms", ()), *result.get("blocked_arms", {})})
                if status not in _GRASP_PREREQUISITE_STATUSES:
                    pending["full_probes"] = pending.get("full_probes", 0) + 1
                # Cap re-probing on permanently blocked arms to avoid repeating costly multi-page comparisons.
                pending["observed_arms"] = (
                    observed_arms
                    if status in _GRASP_PREREQUISITE_STATUSES or pending.get("full_probes", 0) < 2
                    else []
                )
                if ((status == "unavailable" and result.get("reason") in _GRASP_TERMINAL_REASONS)
                        or status in ("insufficient_alternatives", "comparison_unavailable")):
                    self.grasps.pop(key, None)
                    self.current.pop((kind, key), None)
                    retired = True
            entry = {"kind": kind, "native_tick": self.tick, "failed_tick": pending["failed_tick"],
                     "cause": pending["evidence"], "comparison": result}
            if kind == "grasp":
                entry.update(arm=pending["arm"], label=key, reason=pending["reason"])
                if pending.get("goal_requires_refresh"):
                    entry["goal_requires_refresh"] = True
            # Retire the expensive probe independently of evidence valid at this tick.
            actionable = (kind == "grasp" and result.get("status") == "insufficient_alternatives"
                          and (result.get("options") or result.get("pickup_only_options")))
            if not retired or actionable:
                self.current[kind, key] = entry
            yield entry
