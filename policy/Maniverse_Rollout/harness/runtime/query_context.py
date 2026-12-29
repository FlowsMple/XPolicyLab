"""Current-tick RoboDojo measurements and model-facing planning receipts."""
from collections import OrderedDict
from copy import deepcopy
import json

from ..contracts import RejectedAction, Tool, ToolResult
from .skills import skill_for_prompt
from .transfer_budget import compare_transfer_budget


PLANNING_TOOLS = {
    "propose_grasp", "propose_edge_grasp", "propose_hand_grasp", "compute_hand_grasp",
    "plan_pick_and_place", "propose_placement", "propose_functional_transfer",
    "propose_handover", "compute_grasp", "assess_grasp", "preview_motion",
    "object_move_target", "propose_support_motion",
}
_CACHEABLE_PLANNING_TOOLS = {
    "propose_grasp", "propose_edge_grasp", "propose_hand_grasp", "compute_hand_grasp",
    "plan_pick_and_place", "propose_placement", "propose_functional_transfer",
    "compute_grasp", "assess_grasp", "preview_motion", "object_move_target",
    "propose_support_motion", "propose_base_pose", "plan_navigation",
}
READ_QUERY_RESULT = Tool("read_query_result", "Read the complete original planning result for a result_id "
                         "shown at the current native tick. This does not rerun the planner.", {
    "type": "object", "properties": {"result_id": {"type": "string"}},
    "required": ["result_id"], "additionalProperties": False,
})

_GEOMETRY_FLAGS = {
    "include_joint_frames": "joint_frames", "include_collision_bounds": "collision_bounds",
    "include_functional_poses": "functional_poses",
}
_FEATURE_FIELDS = ("camera", "kind", "roi", "center_env_m", "normal_env", "radius_m")
_FEATURE_LIMIT = 8  # Each retained fit also owns a JPEG overlay.


def arguments_key(args):
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


class CurrentTickQueries:
    def __init__(self):
        self.geometry = {}
        self.features = OrderedDict()
        self.full_results = {}
        self.planning_cache = {}

    def clear(self):
        self.geometry.clear()
        self.features.clear()
        self.full_results.clear()
        self.planning_cache.clear()

    def planning_result(self, name, key, args=None):
        if name not in _CACHEABLE_PLANNING_TOOLS:
            return None
        if name in ("plan_navigation", "propose_base_pose") and args and args.get("rebake_navmesh"):
            return None
        cached = self.planning_cache.get((name, key))
        return deepcopy(cached) if cached is not None else None

    def remember_planning(self, name, key, result, args=None):
        if name not in _CACHEABLE_PLANNING_TOOLS or not isinstance(result, dict):
            return
        if name in ("plan_navigation", "propose_base_pose") and args and args.get("rebake_navmesh"):
            for cache_key in list(self.planning_cache):
                if cache_key[0] in ("plan_navigation", "propose_base_pose"):
                    del self.planning_cache[cache_key]
            return
        if "rejected" in result or "error" in result:
            return
        self.planning_cache[(name, key)] = deepcopy(result)

    def measurement_result(self, name, args, key):
        if name == "fit_functional_feature":
            result = self.features.get(key)
            if result is not None:
                self.features.move_to_end(key)
            return result
        if name != "inspect_geometry":
            return None
        data = self.geometry.get(args.get("label"))
        if data is None or args.keys() - {"label", *_GEOMETRY_FLAGS}:
            return None
        requested = {field for flag, field in _GEOMETRY_FLAGS.items() if args.get(flag)}
        if not requested <= data.keys():
            return None
        omitted = set(_GEOMETRY_FLAGS.values()) - requested
        return {k: v for k, v in data.items() if k not in omitted}

    def remember_measurement(self, name, args, key, result):
        if name == "fit_functional_feature" and isinstance(result, ToolResult):
            if "rejected" not in result.data and all(field in result.data for field in _FEATURE_FIELDS):
                self.features[key] = result
                if len(self.features) > _FEATURE_LIMIT:
                    self.features.popitem(last=False)
            return
        if (name != "inspect_geometry" or not isinstance(result, dict) or "bounds" not in result or "rejected" in result
                or args.keys() - {"label", *_GEOMETRY_FLAGS}):
            return
        self.geometry.setdefault(args["label"], {}).update(result)

    def geometry_context(self, tick, fresh_rows):
        fresh_fields = {}
        fresh_features = set()
        for row in fresh_rows:
            if row["tool"] == "inspect_geometry" and isinstance(row["result"], dict):
                fresh_fields.setdefault(row["input"].get("label"), set()).update(row["result"])
            elif row["tool"] == "fit_functional_feature" and row.get("geometry_cached"):
                fresh_features.add(arguments_key(row["input"]))
        measurements = {}
        for label, data in self.geometry.items():
            remaining = data.keys() - fresh_fields.get(label, set())
            if not remaining:
                continue
            # Keep poses and joint measurements in reach after the short decision
            # history rolls over. Large collider/link arrays stay available via
            # the same inspect_geometry call, served from the unchanged frame.
            values = {k: data[k] for k in ("bounds", "scale", "functional_poses", "joint_frames", "joints")
                      if k in remaining and len(json.dumps(data[k], ensure_ascii=False)) <= 2500}
            measurements[label] = {"available_fields": sorted(data), **values}
        context = {}
        if measurements:
            context.update(objects=measurements, details="Use inspect_geometry for full cached fields.")
        features = []
        for key, result in self.features.items():
            if key in fresh_features:
                continue
            data = result.data
            summary = {field: data[field] for field in (*_FEATURE_FIELDS, "depth_source") if field in data}
            evidence = data.get("evidence", {})
            summary["evidence"] = {k: evidence[k] for k in ("rim_rms_m", "rim_pixel_footprint_m", "rim_coverage")
                                   if k in evidence}
            features.append(summary)
        if features:
            context["functional_features"] = features
        return {"native_tick": tick, **context} if context else None

    def planning_receipt(self, result_id, result, serialized, evidence, tick):
        # The adapter can revisit and update its planner caches without advancing
        # physics. Keep exactly the response that was written to the trace.
        self.full_results[result_id] = serialized
        summary = {**evidence, "native_tick": result.get("native_tick", tick), "result_id": result_id}
        for key, value in result.items():
            if (key.endswith(("_scope", "_rejections", "_offset", "_query", "_action"))
                    or key in ("accepted", "reason", "rejected", "rejection", "scope", "next", "grasp_method",
                               "entry_tool_pose", "tool_pose", "arm", "label", "point_env_m", "support_normal_env",
                               "strategy", "preshape", "feasible", "rejected_summary", "screened_count",
                               "object_dims_m", "object_center_env_m", "grasp", "placement", "pick_action", "place_action",
                               "support_label", "placement_id", "placement_pose", "approach_offset_m",
                               "grasp_candidate", "estimated_motion_ticks", "execution_mode",
                               "ready_submit_trajectory", "ready_submit_trajectory_candidates",
                               "best_partial_progress", "time_budget_exhausted",
                               "joints_outside_assembly_tolerance")
                    or (key == "search" and not result.get("candidates"))):
                summary[key] = value
        fields = ("candidate_id", "grasp_key", "placement_id", "id", "input_index", "feasible", "actions",
                  "motion_ticks", "estimated_motion_ticks", "arm", "label", "holding_arm", "annotation_index", "flipped",
                  "contact_mode", "strategy", "preshape", "delivery_feasible", "joint", "joint_target", "width_mm",
                  "rejected", "rejection", "pickup_closure_rejection", "previous_failure",
                  "prior_failed_grasp_comparison", "scope", "contact_prediction_scope",
                  "predicted_contact_bodies", "previewed_joint_position", "insertion_status",
                  "entry_starts_outside_sampled_slot", "object_pose", "approach_offset_m",
                  "terminal_hand_clearance")
        if "preview_motion_input" in result and "geometry" in result:
            summary.update({k: result[k] for k in ("geometry", "friction", "support_label", "opening",
                                                   "preview_motion_input", "mass_kg", "filtered") if k in result})
            fields += ("kind", "expected_link", "contact_env_m", "contact_tool_m", "clearance_lower_bound_m",
                       "estimate", "steps", "retreat_env", "push_env")
        for key in ("candidate", "candidates", "partial_candidates", "pickup_only_candidates"):
            rows = result.get(key)
            if key == "candidate" and isinstance(rows, dict):
                summary[key] = {k: rows[k] for k in fields if k in rows}
            elif isinstance(rows, list):
                # Some existing planning evidence adds checks to these rows.
                prior = {r["candidate_id"]: r for r in evidence.get(key, ())
                         if isinstance(r, dict) and "candidate_id" in r}
                summary[key] = [{**prior.get(r.get("candidate_id"), {}), **{k: r[k] for k in fields if k in r}}
                                for r in rows if isinstance(r, dict)]
        return summary

    def read(self, result_id):
        if result_id not in self.full_results:
            raise RejectedAction("unknown_or_stale_query_result", result_id=result_id)
        return json.loads(self.full_results[result_id])


def visible_rows(rows, skill, geometry, tick, latest_request):
    visible = []
    for row in rows:
        result = row["result"]
        if (row["tool"] == "read_skill" and isinstance(result, dict) and skill
                and result.get("sha256") == skill["sha256"] and result.get("name") == skill["name"]):
            row = {**row, "result": {"see": "active_skill", "name": skill["name"], "sha256": skill["sha256"]}}
        elif row["tool"] == "read_skill" and isinstance(result, dict):
            row = {**row, "result": skill_for_prompt(result)}
        if geometry and row.get("geometry_cached"):
            row = {k: v for k, v in row.items() if k != "geometry_cached"}
            if row["request"] != latest_request or row["before_tick"] != tick:
                row["result"] = {"previously_inspected_at_tick": row["before_tick"]}
                if row["tool"] == "inspect_geometry":
                    row["result"]["label"] = row["input"]["label"]
        visible.append(row)
    return visible


def visible_plans(plans, rows):
    """Include supplementary evidence once, then retain the full summary when its receipt rolls out."""
    shown = {(r["request"], r.get("call_index", 0)): r["result"] for r in rows
             if r["tool"] in PLANNING_TOOLS and isinstance(r["result"], dict)}
    visible = []
    identity = {"tool", "input", "request", "call_index"}
    for plan in plans:
        result = shown.get((plan["request"], plan.get("call_index", 0)))
        if result is None:
            visible.append(plan)
            continue
        extra = {k: v for k, v in plan.items() if k not in identity and (k not in result or result[k] != v)}
        if extra:
            visible.append({**{k: v for k, v in plan.items() if k in identity}, **extra})
    return visible


def planning_evidence(name, result, *, remaining_ticks=None, query=None, native_timing=None, transfer_observations=()):
    """Keep actionable proposals available while the observed world stays at this tick."""
    def grasp_costs(rows):
        costs = []
        for row in rows[:3]:
            if not isinstance(row, dict) or not isinstance(row.get("candidate_id"), str):
                continue
            stages = row.get("preview_arm_motion_ticks")
            if not isinstance(stages, dict) or not stages or not all(type(t) is int and t >= 0 for t in stages.values()):
                continue
            costs.append({**{k: row[k] for k in ("candidate_id", "grasp_key", "prior_failed_grasp_comparison",
                                                 "source_gravity_lever_about_jaw_m", "sampled_gravity_lever_about_jaw_m")
                             if k in row}, "preview_arm_motion_ticks": stages, "total_preview_arm_ticks": sum(stages.values())})
        return costs

    keys = ("reachability", "planning_rejections", "rejections", "next_offset", "next_source_offset", "next_seed_offset",
            "rejected", "bottom_axis_alignment", "time_budget_exhausted")
    evidence = {key: result[key] for key in keys if key in result}
    if result.get("rejected") == "scene_collision_geometry_missing" and "obstacle" in result:
        evidence["obstacle"] = result["obstacle"]
    if isinstance(result.get("landing_family_comparison"), dict):
        evidence["landing_family_comparison"] = result["landing_family_comparison"]
    cost = compare_transfer_budget(name, result, remaining_ticks=remaining_ticks, query=query,
                                   native_timing=native_timing, observations=transfer_observations)
    if cost is not None:
        evidence["transfer_budget"] = cost
    if name == "propose_placement" and isinstance(result.get("entry_motion_preview_input"), dict):
        evidence["entry_motion_preview_input"] = result["entry_motion_preview_input"]
    if name == "object_move_target" and isinstance(query, dict) and result.get("entry_tool_pose"):
        evidence["entry_motion_preview_input"] = {"actions": [{"arm": query["arm"], "kind": "pose",
            "carry_label": query["label"], "pose": result["entry_tool_pose"]}]}
    if name == "propose_placement" and isinstance(result.get("held_landing_comparison"), dict):
        evidence["held_landing_comparison"] = result["held_landing_comparison"]
    if name == "propose_edge_grasp" and result.get("cross_page_preview"):
        evidence["cross_page_preview"] = result["cross_page_preview"]
    if name == "propose_support_motion":
        evidence.update({key: result[key] for key in ("geometry", "friction", "preview_motion_input") if key in result})
    if name == "preview_motion":
        evidence.update({key: result[key] for key in ("feasible", "motion_ticks", "rejection") if key in result})
        if "recommended_candidate_id" in result:
            evidence["recommended_candidate_id"] = result["recommended_candidate_id"]
            evidence["motion_options"] = [
                {key: row[key] for key in ("id", "submitted_id", "input_index", "feasible", "motion_ticks", "rejection", "actions") if key in row}
                for row in result.get("candidates", [])[:4] if isinstance(row, dict)]
    if name == "assess_grasp":
        evidence.update({key: result[key] for key in ("accepted", "width_mm", "width_measured",
                                                       "aperture", "rejection", "kinematic_screened")
                         if key in result})
    if name in ("compute_hand_grasp", "compute_grasp"):
        evidence.update({key: result[key] for key in (
            "feasible", "arm", "label", "preshape", "candidate_id", "grasp_key",
            "computed_pregrasp_pose", "computed_grasp_pose",
            "pregrasp_pose", "tool_pose", "lift_pose", "rejected_summary",
        ) if key in result})
        cand = result.get("candidate")
        if isinstance(cand, dict):
            compact_cand = {
                k: cand[k]
                for k in ("candidate_id", "grasp_key", "arm", "label", "preshape",
                          "pregrasp_pose", "tool_pose", "lift_pose")
                if k in cand
            }
            if compact_cand:
                evidence["candidate"] = compact_cand
    if name == "plan_pick_and_place":
        evidence.update({key: result[key] for key in (
            "feasible", "arm", "label", "support_label", "placement_id", "placement_pose",
            "approach_offset_m", "estimated_motion_ticks", "execution_mode", "best_partial_progress",
            "grasp_rejections", "transport_rejections", "place_rejections", "time_budget_exhausted",
            "ready_submit_trajectory", "recommended_pre_action",
        ) if key in result})
        gc = result.get("grasp_candidate")
        if isinstance(gc, dict):
            evidence["grasp_candidate"] = {
                k: gc[k] for k in ("candidate_id", "grasp_key", "arm", "label", "width_mm")
                if k in gc
            }
    candidates = result.get("candidates")
    if (name == "propose_edge_grasp" and isinstance(query, dict) and query.get("include_open_standoff")
            and isinstance(query.get("arm"), str) and isinstance(query.get("label"), str)):
        waypoints = []
        for row in [result, *(candidates if isinstance(candidates, list) else ())]:
            node = row.get("open_standoff") if isinstance(row, dict) else None
            if not isinstance(node, dict) or node.get("available") is not True or not node.get("pose"):
                continue
            waypoints.append({"arm": query["arm"], "label": query["label"], "native_tick": result.get("native_tick"),
                              **{k: query[k] for k in ("joint", "joint_target") if k in query},
                              **{k: node[k] for k in ("pose", "planned_ticks", "scope") if k in node},
                              **({"grasp_key": row["grasp_key"]} if "grasp_key" in row else {})})
        if waypoints:
            evidence["empty_arm_waypoints"] = waypoints[:2]
    if isinstance(candidates, list):
        evidence["candidate_ids"] = [c["candidate_id"] for c in candidates if isinstance(c, dict) and "candidate_id" in c]
        if costs := grasp_costs(candidates):
            evidence["candidate_arm_costs"] = costs
        arcs = [{"candidate_id": row["candidate_id"],
                 "previewed_joint_position": row["future_path_preview"]["previewed_joint_position"]}
                for row in candidates[:3] if isinstance(row, dict) and "candidate_id" in row
                and isinstance(row.get("future_path_preview"), dict)
                and "previewed_joint_position" in row["future_path_preview"]]
        if arcs:
            evidence["checked_push_previews"] = arcs
    for group in ("partial_candidates", "pickup_only_candidates"):
        rows = result.get(group)
        if not isinstance(rows, list) or not rows:
            continue
        saved = []
        for row in rows[:3]:
            if not isinstance(row, dict) or "candidate_id" not in row:
                continue
            item = {key: row[key] for key in ("candidate_id", "grasp_key") if key in row}
            if group == "pickup_only_candidates" and (cost := grasp_costs([row])):
                item.update(cost[0])
            preview = row.get("joint_preview")
            if isinstance(preview, dict) and "previewed_joint_position" in preview:
                item["previewed_joint_position"] = preview["previewed_joint_position"]
            saved.append(item)
        if saved:
            evidence[group] = saved
    alignment = result.get("alignment_geometry")
    support = candidates if name == "propose_placement" else None
    if isinstance(alignment, dict):
        support = alignment.get("support_proposals", support)
    if isinstance(support, list):
        poses = []
        for row in support:
            if (not isinstance(row, dict) or "object_pose" not in row or "approach_offset_m" not in row
                    or row.get("insertion_status", "sampled_slot_insertion") != "sampled_slot_insertion"):
                continue
            hand = row.get("terminal_hand_clearance")
            if isinstance(hand, dict) and not (hand.get("opening_clear") or hand.get("partial_opening_clear")):
                continue
            pose = {key: row[key] for key in ("placement_id", "object_pose", "approach_offset_m", "insertion_status",
                                              "bottom_feature_inside_slot_and_object_footprint") if key in row}
            if isinstance(hand, dict):
                pose["terminal_hand_clearance"] = {key: hand[key] for key in
                    ("closed_clear", "opening_clear", "partial_opening_clear", "partial_fraction_to_open") if key in hand}
            poses.append(pose)
            if len(poses) == 3:
                break
        if isinstance(result.get("terminal_checks"), dict):
            evidence["terminal_checks"] = result["terminal_checks"]
        if poses:
            evidence["support_proposals"] = poses
    if name == "propose_handover":
        for field in ("giver_tool_pose", "giver_clearance_pose", "receiver_pregrasp_pose", "receiver_query", "giver_motion_required",
                      "receiver_grasp_key", "receiver_pick", "delivery_scope", "preview_arm_motion_ticks", "paired_preview", "coupled_exchange_offset",
                      "native_exchange_phase_rejections", "alternative_receiver_previews", "verified_exchange_prefix", "exchange_gravity_preview",
                      "continuation_queries", "handover_motion_budget", "stationary_budget_comparison", "giver_support_evidence"):
            if field in result:
                evidence[field] = result[field]
    if name == "propose_functional_transfer":
        if isinstance(result.get("measured_holder"), dict):
            evidence["measured_holder"] = result["measured_holder"]
        if result.get("direct_place_options"):
            evidence["direct_place_options"] = result["direct_place_options"][:4]
        options = []
        for option in result.get("options", [])[:4]:
            ids = [candidate["candidate_id"] for candidate in option.get("candidates", []) if "candidate_id" in candidate]
            row = {key: option[key] for key in ("arm", "placement_index", "next_grasp_offset") if key in option}
            row["candidate_ids"] = ids
            if costs := grasp_costs(option.get("candidates", [])):
                row["candidate_arm_costs"] = costs
            pickups = [c["candidate_id"] for c in option.get("pickup_only_candidates", []) if "candidate_id" in c]
            if pickups:
                row["pickup_only_ids"] = pickups
                if costs := grasp_costs(option["pickup_only_candidates"]):
                    row["pickup_only_arm_costs"] = costs
            if ids:
                row.update({key: option["placement"][key] for key in ("object_pose", "approach_offset_m")})
                if "placement_id" in option["placement"]:
                    row["placement_id"] = option["placement"]["placement_id"]
            options.append(row)
        evidence.update(options=options, next_placement_offset=result.get("next_placement_offset"))
        if isinstance(result.get("blocking_arm_clearance"), dict):
            evidence["blocking_arm_clearance"] = result["blocking_arm_clearance"]
        source_cursors = result.get("source_grasp_cursors")
        if isinstance(source_cursors, dict) and source_cursors:
            evidence["source_grasp_cursors"] = {arm: pages[:2] for arm, pages in source_cursors.items()
                                                 if isinstance(pages, list)}
        sources = result.get("handover_source_grasps")
        if isinstance(sources, dict) and sources:
            evidence["handover_source_grasps"] = {
                arm: [{key: grip[key] for key in ("candidate_id", "grasp_key", "gravity_moment",
                                                   "preview_arm_motion_ticks", "previous_failure") if key in grip}
                      for grip in grips[:2]] for arm, grips in sources.items()
            }
        if result.get("handover_options"):
            evidence["handover_options"] = result["handover_options"][:4]
    return evidence
