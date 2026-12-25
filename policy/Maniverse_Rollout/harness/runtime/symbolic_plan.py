"""Object-anchor-relative symbolic plan extraction and fail-closed schema validation.

Extracts a verified successful episode (``decisions.jsonl`` + optional
``recording/object_states.json`` + ``episode.json``) into a compact,
robot-executable symbolic plan whose grasp and placement targets are anchored
in object-local / support-local frames. When replayed on a new episode with
perturbed object poses, ``FlashReplayPolicy`` adapts every pose to the live
``scene_summary`` and runs with 0 LLM calls, falling back seamlessly to the
base LLM policy on any rejection, interruption, or missing anchor.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .action_receipt import resolved_pose_actions

SCHEMA_VERSION = "1.0"
SUPPORTED_STEP_KINDS = frozenset({
    "pick", "touch", "place", "pose", "articulate", "disengage",
    "gripper", "hand", "home", "clamp", "navigate",
})
_CANDIDATE_QUERY_TOOLS = frozenset({
    "propose_grasp", "propose_edge_grasp", "compute_grasp", "assess_grasp",
    "propose_hand_grasp", "compute_hand_grasp", "plan_pick_and_place",
    "propose_functional_transfer",
})


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_finite_seq(value: Any, length: int) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == length
        and all(type(v) in (int, float) and math.isfinite(float(v)) for v in value)
    )


def _quat_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _rot_to_quat_wxyz(mat: np.ndarray) -> list[float]:
    m = np.asarray(mat, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm > 1e-12:
        q /= norm
    for v in q:
        if abs(float(v)) > 1e-9:
            if v < 0.0:
                q = -q
            break
    return [round(float(v), 7) for v in q]


def pose_to_matrix(pose7: list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(pose7, dtype=np.float64).reshape(7)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_to_rot(arr[3:])
    mat[:3, 3] = arr[:3]
    return mat


def matrix_to_pose(mat: np.ndarray) -> list[float]:
    m = np.asarray(mat, dtype=np.float64)
    pos = [round(float(v), 6) for v in m[:3, 3]]
    quat = _rot_to_quat_wxyz(m[:3, :3])
    return pos + quat


def relative_pose(parent_pose7: list[float], child_pose7: list[float]) -> list[float]:
    t_parent = pose_to_matrix(parent_pose7)
    t_child = pose_to_matrix(child_pose7)
    t_rel = np.linalg.inv(t_parent) @ t_child
    return matrix_to_pose(t_rel)


def apply_relative_pose(parent_pose7: list[float], rel_pose7: list[float]) -> list[float]:
    t_parent = pose_to_matrix(parent_pose7)
    t_rel = pose_to_matrix(rel_pose7)
    return matrix_to_pose(t_parent @ t_rel)


def world_to_local_point(obj_pose7: list[float], point3: list[float]) -> list[float]:
    t_obj = pose_to_matrix(obj_pose7)
    p_local = t_obj[:3, :3].T @ (np.asarray(point3, dtype=np.float64) - t_obj[:3, 3])
    return [round(float(v), 6) for v in p_local]


def world_to_local_vec(obj_pose7: list[float], vec3: list[float]) -> list[float]:
    t_obj = pose_to_matrix(obj_pose7)
    v_local = t_obj[:3, :3].T @ np.asarray(vec3, dtype=np.float64)
    norm = float(np.linalg.norm(v_local))
    if norm > 1e-12:
        v_local /= norm
    return [round(float(v), 6) for v in v_local]


def _load_object_pose_timeline(ep_dir: Path) -> list[tuple[int, dict[str, list[float]]]]:
    """Load sorted ``(native_tick, {label: pose7})`` snapshots from ``recording/object_states.json``."""
    ost_path = ep_dir / "recording" / "object_states.json"
    if not ost_path.is_file():
        return []
    try:
        doc = json.loads(ost_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw_frames = doc.get("frames") if isinstance(doc, dict) else (doc if isinstance(doc, list) else None)
    if not isinstance(raw_frames, list):
        return []
    timeline: list[tuple[int, dict[str, list[float]]]] = []
    for idx, frame in enumerate(raw_frames):
        if not isinstance(frame, dict):
            continue
        tick = frame.get("native_tick", frame.get("tick", idx))
        if type(tick) is not int:
            continue
        objs = frame.get("objects")
        if not isinstance(objs, dict):
            continue
        poses: dict[str, list[float]] = {}
        for inst_name, row in objs.items():
            if not isinstance(row, dict):
                continue
            pose = row.get("pose")
            if not _is_finite_seq(pose, 7):
                continue
            p_list = [float(v) for v in pose]
            label = row.get("layout_label") or row.get("label")
            if isinstance(label, str) and label.strip():
                poses[label.strip()] = p_list
            if isinstance(inst_name, str) and inst_name.strip():
                poses.setdefault(inst_name.strip(), p_list)
        if poses:
            timeline.append((tick, poses))
    timeline.sort(key=lambda item: item[0])
    return timeline


def _pose_at_tick(timeline: list[tuple[int, dict[str, list[float]]]], tick: int, label: str | None) -> list[float] | None:
    if not label or not timeline:
        return None
    best: dict[str, list[float]] | None = None
    for f_tick, poses in timeline:
        if f_tick <= tick:
            best = poses
        else:
            break
    if best is None:
        best = timeline[0][1]
    return best.get(label)


def _harvest_candidate_meta(
    result: dict[str, Any],
    tool: str,
    args: dict[str, Any],
    candidates_by_id: dict[str, dict[str, Any]],
    placements_by_id: dict[str, dict[str, Any]],
) -> None:
    if not isinstance(result, dict) or "rejected" in result:
        return
    if tool == "propose_placement":
        for field in ("candidates", "support_proposals"):
            rows = result.get(field)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("placement_id"), str):
                    placements_by_id[row["placement_id"]] = {
                        **row,
                        "label": row.get("label") or args.get("label"),
                        "support_label": row.get("support_label") or args.get("support_label"),
                    }
        return

    if tool == "plan_pick_and_place" and isinstance(result.get("placement_id"), str):
        pid = result["placement_id"]
        placements_by_id[pid] = {
            "placement_id": pid,
            "label": result.get("label") or args.get("label"),
            "support_label": result.get("support_label") or args.get("support_label"),
            **({"object_pose": result["placement_pose"]} if _is_finite_seq(result.get("placement_pose"), 7) else {}),
            **({"approach_offset_m": result["approach_offset_m"]} if _is_finite_seq(result.get("approach_offset_m"), 3) else {}),
        }
    elif tool == "propose_functional_transfer" and isinstance(result.get("options"), list):
        for opt in result["options"]:
            if not isinstance(opt, dict):
                continue
            pl = opt.get("placement")
            if isinstance(pl, dict) and isinstance(pl.get("placement_id"), str):
                placements_by_id[pl["placement_id"]] = {
                    **pl,
                    "label": pl.get("label") or args.get("label"),
                    "support_label": pl.get("support_label") or args.get("support_label"),
                }

    rows: list[dict[str, Any]] = []
    if isinstance(result.get("candidate_id"), str):
        rows.append(result)
    for k in ("candidate", "grasp_candidate", "grasp"):
        val = result.get(k)
        if isinstance(val, dict) and isinstance(val.get("candidate_id"), str):
            rows.append(val)
    for k in ("candidates", "pickup_only_candidates", "partial_candidates", "options"):
        val = result.get(k)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    if isinstance(item.get("candidate_id"), str):
                        rows.append(item)
                    for sub_k in ("candidates", "pickup_only_candidates"):
                        sub = item.get(sub_k)
                        if isinstance(sub, list):
                            rows.extend(r for r in sub if isinstance(r, dict) and isinstance(r.get("candidate_id"), str))
    for row in rows:
        cid = row["candidate_id"]
        candidates_by_id[cid] = {
            "source_tool": tool,
            "source_input": dict(args),
            **row,
        }


def _execution_succeeded(res: Any) -> bool:
    if not isinstance(res, dict):
        return False
    if res.get("rejected") or res.get("error"):
        return False
    if res.get("interrupted"):
        return False
    if res.get("arrived") is False and res.get("contact_confirmed") is not True:
        return False
    return True


def _planar_yaw_from_quat(quat_wxyz: list[float] | tuple[float, ...]) -> float:
    w, x, y, z = [float(v) for v in quat_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _upright_pose7(x: float, y: float, z: float, yaw_rad: float) -> list[float]:
    half = 0.5 * float(yaw_rad)
    return [
        round(float(x), 6),
        round(float(y), 6),
        round(float(z), 6),
        round(math.cos(half), 7),
        0.0,
        0.0,
        round(math.sin(half), 7),
    ]


def _navigate_target_pose7(action: dict[str, Any], execution: Any = None) -> list[float] | None:
    """Resolve an absolute 7D target base pose from a navigate action (returns None for relative/key_point)."""
    if _is_finite_seq(action.get("target_pose"), 7):
        raw = [float(v) for v in action["target_pose"]]
        return _upright_pose7(raw[0], raw[1], raw[2], _planar_yaw_from_quat(raw[3:]))
    if _is_finite_seq(action.get("target_xy_yaw"), 3):
        x, y, yaw = [float(v) for v in action["target_xy_yaw"]]
        z = 0.0
        if isinstance(execution, dict):
            for key in ("target_base_pose", "measured_base_pose"):
                val = execution.get(key)
                if _is_finite_seq(val, 7):
                    z = float(val[2])
                    break
        return _upright_pose7(x, y, z, yaw)
    return None


def _match_nav_anchor(
    target_pose7: list[float],
    nav_anchors: list[tuple[list[float], str]],
) -> str | None:
    t_yaw = _planar_yaw_from_quat(target_pose7[3:])
    for cand_pose, label in reversed(nav_anchors):
        dx = float(cand_pose[0]) - float(target_pose7[0])
        dy = float(cand_pose[1]) - float(target_pose7[1])
        if math.hypot(dx, dy) > 0.03:
            continue
        c_yaw = _planar_yaw_from_quat(cand_pose[3:])
        dyaw = abs(math.atan2(math.sin(c_yaw - t_yaw), math.cos(c_yaw - t_yaw)))
        if math.degrees(dyaw) <= 5.0:
            return label
    return None


def _build_symbolic_step(
    action: dict[str, Any],
    *,
    before_tick: int,
    candidates_by_id: dict[str, dict[str, Any]],
    placements_by_id: dict[str, dict[str, Any]],
    timeline: list[tuple[int, dict[str, list[float]]]],
    nav_anchors: list[tuple[list[float], str]] | None = None,
    execution: Any = None,
) -> dict[str, Any] | None:
    kind = action.get("kind")
    if not isinstance(kind, str) or kind not in SUPPORTED_STEP_KINDS:
        return None
    arm = action.get("arm")

    if kind in ("pick", "touch", "clamp") and isinstance(action.get("candidate_id"), str):
        cid = action["candidate_id"]
        meta = candidates_by_id.get(cid) or {}
        src_tool = str(meta.get("source_tool") or "")
        src_in = meta.get("source_input") if isinstance(meta.get("source_input"), dict) else {}
        label = meta.get("label") or src_in.get("label") or action.get("label")
        is_hand = (
            src_tool in ("propose_hand_grasp", "compute_hand_grasp")
            or "preshape" in meta
            or "preshape" in action
            or (kind == "touch" and src_tool != "propose_edge_grasp")
        )
        step: dict[str, Any] = {
            "kind": kind,
            "arm": arm or meta.get("arm") or src_in.get("arm"),
            "label": label,
            "grasp_backend": "hand" if is_hand else "rigid",
        }
        if src_tool:
            step["source_tool"] = src_tool
        # Preserve auxiliary move flags (e.g. body, closure, approach_m, test_lift)
        for extra_k in ("body", "contact_body", "closure", "preshape", "approach_m", "lift_m",
                        "test_lift", "confirm_collision"):
            if extra_k in action:
                step[extra_k] = action[extra_k]
        if meta.get("grasp_key"):
            step["grasp_key"] = meta["grasp_key"]
        if meta.get("strategy") or src_in.get("strategy"):
            step["strategy"] = meta.get("strategy") or src_in.get("strategy")
        if meta.get("preshape") and "preshape" not in step:
            step["preshape"] = meta["preshape"]
        if src_in.get("body") and "body" not in step:
            step["body"] = src_in["body"]
        for meta_k in ("joint", "joint_target", "contact_mode", "axis_sign"):
            val = meta.get(meta_k)
            if val is None:
                val = src_in.get(meta_k)
            if val is not None:
                step[meta_k] = val
        if _is_finite_number(src_in.get("approach_m")) and "query_approach_m" not in step:
            step["query_approach_m"] = float(src_in["approach_m"])
        if _is_finite_number(src_in.get("lift_m")) and "query_lift_m" not in step:
            step["query_lift_m"] = float(src_in["lift_m"])

        obj_pose = _pose_at_tick(timeline, before_tick, label)
        if is_hand:
            if src_tool == "compute_hand_grasp":
                fmode = src_in.get("frame", "object" if label else "env")
                pt = src_in.get("point_m")
                fa = src_in.get("finger_axis")
                pn = src_in.get("palm_normal")
                if _is_finite_seq(pt, 3) and _is_finite_seq(fa, 3) and _is_finite_seq(pn, 3):
                    if fmode == "object":
                        step["local_point_m"] = [round(float(v), 6) for v in pt]
                        step["local_finger_axis"] = [round(float(v), 6) for v in fa]
                        step["local_palm_normal"] = [round(float(v), 6) for v in pn]
                    elif obj_pose is not None:
                        step["local_point_m"] = world_to_local_point(obj_pose, list(pt))
                        step["local_finger_axis"] = world_to_local_vec(obj_pose, list(fa))
                        step["local_palm_normal"] = world_to_local_vec(obj_pose, list(pn))
            elif obj_pose is not None:
                pt = meta.get("point_env_m") or meta.get("working_point_env_m")
                fa = meta.get("finger_axis_env")
                pn = meta.get("palm_normal_env")
                if _is_finite_seq(pt, 3) and _is_finite_seq(fa, 3) and _is_finite_seq(pn, 3):
                    step["local_point_m"] = world_to_local_point(obj_pose, list(pt))
                    step["local_finger_axis"] = world_to_local_vec(obj_pose, list(fa))
                    step["local_palm_normal"] = world_to_local_vec(obj_pose, list(pn))
            tool_pose = meta.get("tool_pose") or meta.get("grasp_pose")
            if _is_finite_seq(tool_pose, 7):
                step["world_tool_pose"] = [round(float(v), 6) for v in tool_pose]
                if obj_pose is not None:
                    step["relative_tool_pose"] = relative_pose(obj_pose, list(tool_pose))
        else:
            wp = meta.get("working_point_env_m") or meta.get("grasp_reference_env_m")
            tax = meta.get("tool_axis_env")
            jax = meta.get("jaw_axis_env")
            if _is_finite_seq(wp, 3) and _is_finite_seq(tax, 3) and _is_finite_seq(jax, 3) and obj_pose is not None:
                step["local_point_m"] = world_to_local_point(obj_pose, list(wp))
                step["local_tool_axis"] = world_to_local_vec(obj_pose, list(tax))
                step["local_jaw_axis"] = world_to_local_vec(obj_pose, list(jax))
            elif src_tool in ("compute_grasp", "assess_grasp") and src_in.get("frame") == "object":
                pt = src_in.get("point_m")
                ta = src_in.get("tool_axis")
                ja = src_in.get("jaw_axis")
                if _is_finite_seq(pt, 3) and _is_finite_seq(ta, 3) and _is_finite_seq(ja, 3):
                    step["local_point_m"] = [round(float(v), 6) for v in pt]
                    step["local_tool_axis"] = [round(float(v), 6) for v in ta]
                    step["local_jaw_axis"] = [round(float(v), 6) for v in ja]
            tool_pose = meta.get("tool_pose") or meta.get("grasp_pose")
            if _is_finite_seq(tool_pose, 7):
                step["world_tool_pose"] = [round(float(v), 6) for v in tool_pose]
                if obj_pose is not None:
                    step["relative_tool_pose"] = relative_pose(obj_pose, list(tool_pose))
        return step

    if kind == "place":
        step = {k: v for k, v in action.items() if k != "placement_id"}
        pid = action.get("placement_id")
        if pid and pid in placements_by_id:
            pm = placements_by_id[pid]
            if "object_pose" not in step and _is_finite_seq(pm.get("object_pose"), 7):
                step["object_pose"] = [round(float(v), 6) for v in pm["object_pose"]]
            if "support_label" not in step and pm.get("support_label"):
                step["support_label"] = pm["support_label"]
            if "approach_offset_m" not in step and _is_finite_seq(pm.get("approach_offset_m"), 3):
                step["approach_offset_m"] = [round(float(v), 6) for v in pm["approach_offset_m"]]
        sup = step.get("support_label")
        goal_pose = step.get("object_pose")
        if isinstance(sup, str) and sup and _is_finite_seq(goal_pose, 7):
            sup_pose = _pose_at_tick(timeline, before_tick, sup)
            if sup_pose is not None:
                step["relative_object_pose"] = relative_pose(sup_pose, list(goal_pose))
        return step

    if kind == "pose":
        if "candidate_id" in action:
            # Candidate-bound pregrasp pose: skip emitting stale candidate_id directly;
            # replay will plan pose via fresh grasp query or fall back if standalone.
            cid = action["candidate_id"]
            meta = candidates_by_id.get(cid) or {}
            pre = meta.get("pregrasp_pose")
            if not _is_finite_seq(pre, 7):
                return None
            step = {k: v for k, v in action.items() if k != "candidate_id"}
            step["pose"] = [round(float(v), 6) for v in pre]
            label = meta.get("label") or (meta.get("source_input") or {}).get("label")
            if label:
                obj_pose = _pose_at_tick(timeline, before_tick, label)
                if obj_pose is not None:
                    step["anchor_label"] = label
                    step["relative_tool_pose"] = relative_pose(obj_pose, list(pre))
            return step
        return dict(action)

    if kind == "navigate":
        step = dict(action)
        tpose7 = _navigate_target_pose7(action, execution)
        if tpose7 is not None:
            step["target_pose"] = tpose7
            step.pop("target_xy_yaw", None)
            matched = _match_nav_anchor(tpose7, nav_anchors or [])
            if matched:
                anc_pose = _pose_at_tick(timeline, before_tick, matched)
                if anc_pose is not None:
                    step["anchor_label"] = matched
                    step["relative_base_pose"] = relative_pose(anc_pose, tpose7)
        return step

    # Direct symbolic primitives: articulate, disengage, gripper, hand, home, etc.
    return dict(action)


def validate_symbolic_plan(doc: Any) -> dict[str, Any]:
    """Validate a symbolic plan document fail-closed."""
    if not isinstance(doc, dict):
        raise ValueError("symbolic_plan must be a JSON object")
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported symbolic_plan schema_version: {doc.get('schema_version')!r} (expected {SCHEMA_VERSION!r})"
        )
    steps = doc.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("symbolic_plan.steps must be a non-empty list")
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"symbolic_plan.steps[{idx}] must be an object")
        kind = step.get("kind")
        if not isinstance(kind, str) or kind not in SUPPORTED_STEP_KINDS:
            raise ValueError(f"symbolic_plan.steps[{idx}].kind={kind!r} is unsupported")
        if kind == "pose" and not _is_finite_seq(step.get("pose"), 7):
            raise ValueError(f"symbolic_plan.steps[{idx}] (pose) requires a finite 7D pose")
        if kind == "place" and not isinstance(step.get("label"), str):
            raise ValueError(f"symbolic_plan.steps[{idx}] (place) requires a string label")
    return doc


def load_symbolic_plan(path_or_doc: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a symbolic plan from a JSON path or mapping."""
    if isinstance(path_or_doc, dict):
        return validate_symbolic_plan(path_or_doc)
    path = Path(path_or_doc).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"symbolic_plan file not found: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    return validate_symbolic_plan(doc)


def extract_symbolic_plan(
    episode_dir: str | Path,
    *,
    require_success: bool = True,
) -> dict[str, Any]:
    """Extract an object-anchor-relative symbolic plan from a completed episode directory."""
    ep_dir = Path(episode_dir).expanduser().resolve()
    ep_json_path = ep_dir / "episode.json"
    ep_doc: dict[str, Any] = {}
    if ep_json_path.is_file():
        ep_doc = json.loads(ep_json_path.read_text(encoding="utf-8"))
        if require_success and ep_doc.get("task_success") is not True:
            raise ValueError(
                f"cannot extract symbolic plan from unsuccessful episode {ep_dir} "
                f"(task_success={ep_doc.get('task_success')!r})"
            )
    elif require_success:
        raise FileNotFoundError(f"episode.json not found in {ep_dir}")

    decisions_path = ep_dir / "decisions.jsonl"
    if not decisions_path.is_file():
        raise FileNotFoundError(f"decisions.jsonl not found in {ep_dir}")

    timeline = _load_object_pose_timeline(ep_dir)
    candidates_by_id: dict[str, dict[str, Any]] = {}
    placements_by_id: dict[str, dict[str, Any]] = {}
    nav_anchors: list[tuple[list[float], str]] = []
    raw_steps: list[tuple[int, dict[str, Any]]] = []

    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        event = row.get("event")
        tool = row.get("tool")
        if event == "result" and tool in (*_CANDIDATE_QUERY_TOOLS, "propose_placement"):
            _harvest_candidate_meta(
                row.get("result") or {},
                str(tool),
                row.get("input") or {},
                candidates_by_id,
                placements_by_id,
            )
            continue
        if event == "result" and tool == "propose_base_pose":
            res_doc = row.get("result") or {}
            inp_doc = row.get("input") or {}
            if isinstance(res_doc, dict) and "rejected" not in res_doc:
                lbl = res_doc.get("label") or (inp_doc.get("label") if isinstance(inp_doc, dict) else None)
                cands = res_doc.get("candidates")
                if isinstance(lbl, str) and lbl and isinstance(cands, list):
                    for cand in cands:
                        if isinstance(cand, dict) and _is_finite_seq(cand.get("base_pose"), 7):
                            nav_anchors.append(([float(v) for v in cand["base_pose"]], lbl))
            continue

        if event == "group_result":
            before = int(row.get("before_tick") or 0)
            after = int(row.get("after_tick") or 0)
            res = row.get("result")
            if after <= before or not _execution_succeeded(res):
                continue
            actions = resolved_pose_actions(row.get("actions") or [], res)
            for act in actions:
                step = _build_symbolic_step(
                    act,
                    before_tick=before,
                    candidates_by_id=candidates_by_id,
                    placements_by_id=placements_by_id,
                    timeline=timeline,
                    nav_anchors=nav_anchors,
                    execution=res,
                )
                if step is not None:
                    raw_steps.append((before, step))
            candidates_by_id.clear()
            nav_anchors.clear()
        elif event == "result" and tool == "move":
            before = int(row.get("before_tick") or 0)
            after = int(row.get("after_tick") or 0)
            res = row.get("result")
            if after <= before or not _execution_succeeded(res):
                continue
            inp = row.get("input")
            if not isinstance(inp, dict):
                continue
            actions = resolved_pose_actions([inp], res)
            for act in actions:
                step = _build_symbolic_step(
                    act,
                    before_tick=before,
                    candidates_by_id=candidates_by_id,
                    placements_by_id=placements_by_id,
                    timeline=timeline,
                    nav_anchors=nav_anchors,
                    execution=res,
                )
                if step is not None:
                    raw_steps.append((before, step))
            candidates_by_id.clear()
            nav_anchors.clear()

    # Post-pass: anchor `pose` steps to relevant object/support frames (handles both
    # pick->place transit poses and multi-group raw_pose_chain from plan_pick_and_place).
    def _anchor_pose_step(step_dict: dict[str, Any], tick: int, anchor: str | None) -> dict[str, Any]:
        if not anchor or not _is_finite_seq(step_dict.get("pose"), 7):
            return step_dict
        anc_pose = _pose_at_tick(timeline, tick, anchor)
        if anc_pose is None:
            return step_dict
        anchored = {
            **step_dict,
            "anchor_label": anchor,
            "relative_tool_pose": relative_pose(anc_pose, list(step_dict["pose"])),
        }
        via = step_dict.get("via_poses")
        if isinstance(via, list) and via and all(_is_finite_seq(wp, 7) for wp in via):
            anchored["relative_via_poses"] = [relative_pose(anc_pose, list(wp)) for wp in via]
        return anchored

    steps: list[dict[str, Any]] = []
    for idx, (before, step) in enumerate(raw_steps):
        if step.get("kind") == "pose" and "anchor_label" not in step and _is_finite_seq(step.get("pose"), 7):
            arm = step.get("arm")
            if isinstance(step.get("support_label"), str) and step["support_label"]:
                step = _anchor_pose_step(step, before, step["support_label"])
            elif isinstance(step.get("carry_label"), str) and step["carry_label"]:
                carry = step["carry_label"]
                prev_step = raw_steps[idx - 1][1] if idx > 0 else {}
                prev_opening = prev_step.get("opening")
                prev_closure = prev_step.get("closure")
                just_closed = (
                    prev_step.get("arm") == arm
                    and prev_step.get("kind") in ("gripper", "hand")
                    and (
                        (_is_finite_number(prev_opening) and float(prev_opening) <= 0.5)
                        or (_is_finite_number(prev_closure) and float(prev_closure) >= 0.5)
                    )
                )
                if just_closed and _pose_at_tick(timeline, before, carry) is not None:
                    step = _anchor_pose_step(step, before, carry)
                else:
                    dest_sup = None
                    for _next_before, nxt in raw_steps[idx + 1 :]:
                        if nxt.get("kind") == "place" and nxt.get("label") == carry and nxt.get("support_label"):
                            dest_sup = str(nxt["support_label"])
                            break
                        if nxt.get("kind") == "pose" and nxt.get("carry_label") == carry and nxt.get("support_label"):
                            dest_sup = str(nxt["support_label"])
                            break
                    if dest_sup:
                        step = _anchor_pose_step(step, before, dest_sup)
            else:
                # Pre-grasp approach/grasp poses before close/lift on same arm -> anchor to target object.
                anchor_target = None
                for _next_before, nxt in raw_steps[idx + 1 : idx + 4]:
                    if arm and nxt.get("arm") != arm:
                        continue
                    if nxt.get("kind") == "gripper" and _is_finite_number(nxt.get("opening")) and float(nxt["opening"]) <= 0.5:
                        if isinstance(nxt.get("contact_label"), str) and nxt["contact_label"]:
                            anchor_target = nxt["contact_label"]
                            break
                    if nxt.get("kind") == "pose" and isinstance(nxt.get("carry_label"), str) and nxt["carry_label"]:
                        anchor_target = nxt["carry_label"]
                        break
                    if nxt.get("kind") in ("pick", "touch", "clamp") and isinstance(nxt.get("label"), str) and nxt["label"]:
                        anchor_target = nxt["label"]
                        break
                    if nxt.get("kind") not in ("pose", "gripper", "hand"):
                        break
                if anchor_target is None and idx >= 1:
                    # Post-release retreat pose right after gripper open -> anchor to preceding support_label.
                    prev_step = raw_steps[idx - 1][1]
                    if (
                        (not arm or prev_step.get("arm") == arm)
                        and prev_step.get("kind") == "gripper"
                        and _is_finite_number(prev_step.get("opening"))
                        and float(prev_step["opening"]) >= 0.5
                    ):
                        for _prev_before, earlier in reversed(raw_steps[max(0, idx - 3) : idx - 1]):
                            if arm and earlier.get("arm") != arm:
                                continue
                            if isinstance(earlier.get("support_label"), str) and earlier["support_label"]:
                                anchor_target = earlier["support_label"]
                                break
                if anchor_target:
                    step = _anchor_pose_step(step, before, anchor_target)
        elif step.get("kind") == "navigate" and "anchor_label" not in step and _is_finite_seq(step.get("target_pose"), 7):
            # Anchor absolute navigate steps to the immediately following manipulation target/support.
            nav_anchor = None
            for _next_before, nxt in raw_steps[idx + 1 : idx + 5]:
                if nxt.get("kind") == "navigate":
                    break
                for key in ("support_label", "label", "anchor_label", "carry_label"):
                    val = nxt.get(key)
                    if isinstance(val, str) and val:
                        nav_anchor = val
                        break
                if nav_anchor:
                    break
            if nav_anchor:
                anc_pose = _pose_at_tick(timeline, before, nav_anchor)
                if anc_pose is not None:
                    step = {
                        **step,
                        "anchor_label": nav_anchor,
                        "relative_base_pose": relative_pose(anc_pose, list(step["target_pose"])),
                    }
        steps.append(step)

    plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_episode": str(ep_dir),
        "instruction": str(ep_doc.get("instruction") or ""),
        "source_ticks": int(ep_doc.get("acknowledged_ticks") or 0),
        "steps": steps,
    }
    return validate_symbolic_plan(plan)
