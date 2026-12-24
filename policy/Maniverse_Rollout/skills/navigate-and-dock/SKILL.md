---
name: navigate-and-dock
description: 开放环境中目标超出双臂可达范围或被遮挡时，规划无碰底盘路径并停靠到适合双臂操作的站位。适用于移动底盘机器人（如 pi_piper_x）跨区域取放、换视角或微调站位。
---

# 底盘导航与停靠选位

先从当前观测确认 `base_pose`、`base_xy_yaw` 以及 `observation_spec.navigation`（底盘前向轴、安全半径和可选 `key_points`）。目标已经在双臂可达范围内时，优先直接调节机械臂和共用升降轴 `left_joint`，避免不必要的底盘移动。

## 移动前准备

移动底盘前，先确认双臂与周围桌面、家具或货架留有净空。若手臂正伸在狭窄开口内，先撤出或回到安全的 `home` 姿态再导航。若手中正持有物体，移动前确认双指已稳定承重，避免高速急转导致载荷滑移；一旦导航因 `object_slip` 中断，先核对持物状态和接触再决定原地重抓或缩短单次移动。

## 选站位与预检路径

靠近某个物体或工作台前，先调用 `propose_base_pose`（传入目标 `label` 或 `target_point_env_m`）。该工具会结合物理底盘半径、场景障碍物投影、NavMesh 可达性与机械臂肩部可达半径筛选停靠候选（对宽肩双臂机器人默认自动采样肩部对齐侧偏站位 `align_shoulder=true`），优先返回 `arm_reachable=true` / `in_comfort_reach=true` 的站位，同时给出 `preferred_arm`、`recommended_lift_position_m` 与可直接提交的 `submittable_action`。

已有明确目标位姿、房间 `key_point` 或局部小步微调（`relative_xy_yaw`）时，先调用 `plan_navigation` 预检是否可行、路径长度与预计步数，再提交 `move(kind="navigate", ...)`。导航动作必须单独占用一个动作组，不能与机械臂动作同组并行。对于 ≤ 0.50 m 的无遮挡短距微调或原地转向，可按需使用 `relative_xy_yaw` 搭配 `direct=true`。

## 到达后复核与重规划

每次 `navigate` 结束后，先核对回执中的 `arrived`、`position_error_m`、`yaw_error_deg` 以及新观测的 `base_pose` 与相机图像。底盘移动会改变所有物体相对机器人的可达性，移动前生成的 `candidate_id` 和抓取/放置规划会立即失效，停靠到位后必须重新查询 `inspect_scene`、`propose_grasp` 或 `propose_placement`。

若遇 `navmesh_no_path_found` 或 `navmesh_target_outside_projection_tolerance`，检查目标是否落入桌子或墙体内部，增大 `standoff_m` 或改用 `propose_base_pose` 重新采样可通行停靠点。若遇 `navigation_unexpected_contact` 或 `base_tilt_exceeded`，先观察接触连杆与障碍物，收回外伸机械臂并换一条留有更大净空的路线。
