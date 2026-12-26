---
name: navigate-and-dock
description: 开放环境中目标超出双臂可达范围、被障碍遮挡或需要调整站位时，规划无碰底盘路径并停靠到适合操作的站位。适用于移动底盘机器人（如 pi_x5 / pi_x5_mobile）跨区域取放、换视角、避让障碍或局部微调。
---

# 底盘导航与停靠选位

先从当前观测确认 `base_pose`、`base_xy_yaw` 以及 `observation_spec.navigation`（`drive_model`、`lateral` 是否支持全向横移、`turn_in_place`、`nav_radius_m`、`upper_body_width_m`、`max_direct_distance_m` 与可选 `key_points`）。目标已经在双臂可达范围内时，优先直接调节机械臂和共用升降轴 `left_joint`，避免不必要的底盘移动。

## 移动前准备

移动双臂底盘（如 `pi_x5`）的上身肩宽/托台（约 0.84 m）及回位态外伸双臂（约 0.55 m）均大于底盘导航半径 `nav_radius_m`。移动底盘前，先确认双臂与桌面、椅背、货架或门框留有净空：若手臂伸在开口、桌斗或窄隙内，先撤出并回到安全 `home` 姿态，必要时调整 `left_joint` 高度使双臂避开低矮家具沿口。若手中持有悬空物体，移动前确认夹爪稳定承重并尽量减小悬臂外伸；若需要移开挡路的落地重物（如椅子、推车或落地箱），直接抓稳其坚固边沿后用 `navigate` 贴地拖离即可（落地支撑拖拽会自动启用抓持防脱手监护，无需强行悬空抬离地面），放开后再以 `rebake_navmesh=true` 重规划停靠。一旦因 `object_slip` 中断，先核对持物位姿与接触，再决定原地重抓、先放稳载荷或缩短单次移动步距。

## 选站位（`propose_base_pose`）

靠近目标物体或工作台前，先调用 `propose_base_pose`（传入 `label` 或 `target_point_env_m`，并携带当前 `native_tick`）。该工具综合底盘与托台物理包络、障碍物投影、NavMesh 可达性、头相机视线遮挡与双臂肩部可达半径筛选停靠候选（宽肩双臂机器人默认采样肩部对齐侧偏 `align_shoulder=true`）：
- 目标位于桌面深处、边缘或凹槽内时，传入预期抓取腕点 `wrist_point_env_m` 以更准确估算肩距和 `recommended_lift_position_m`。优先停靠在距离目标**最近的桌边**（尤其是需要推至台沿悬挑的宽薄扁平件）；若最近桌边正前方仅被可移动家具（如椅子、矮凳或小推车）阻挡，优先先将其推开或贴地拖离再以 `rebake_navmesh=true` 就近停靠，切忌耗费数千步绕行到目标深入桌内（> 0.45 m）难以探及背面的远边。特别注意带升降托台（`left_joint` / `support_area`）的移动双臂底盘：在高升降位贴近桌下椅子或低矮家具停靠时虽然移动本身无碰，但下探桌面降低 `left_joint` 时宽大的 `support_area` 会撞上椅背/家具顶面——操作前先将邻近桌边的可移动椅子拉离或错开其投影区，确保 `support_area` 垂直下降有净空。
- 同一工作台需兼顾取物与放置两处目标时，传入 `secondary_label` 或 `secondary_target_point_env_m` 筛选联合可达站位。
- 面向铰接门/抽屉或周围障碍紧凑时，用 `clearance_margin_m` 预留门扇摆动与回转净空，或用 `approach_angles_deg`、`facing_offset_rad`、`standoff_m` 指定无遮挡进场方向。
- 优先选择 `arm_reachable=true`、`in_comfort_reach=true` 且 `line_of_sight_clear=true` 的候选，结合 `preferred_arm`、`recommended_lift_position_m` 与 `submittable_action` 提交移动。

## 路径预检与执行（`plan_navigation`）

已有明确位姿、`key_point` 或局部小步微调（`relative_xy_yaw`）时，先调用 `plan_navigation` 预检可行性、路径长度与预计步数，再提交 `move(kind="navigate", ...)`。导航动作必须单独占用一个动作组，不能与机械臂动作同组并行；注意 **`position_tolerance_m`、`yaw_tolerance_deg` 和 `turn_in_place_threshold_deg` 仅属于 `move(kind="navigate", ...)` / `submit_trajectory` 的参数，切勿传给只读工具 `plan_navigation(...)`**（否则会被 schema 拒回）。当 `propose_base_pose` 显示目标当前超出可达范围需先停靠时，直接先执行 `navigate` 到位再查询 `propose_grasp` / `propose_edge_grasp`，避免停靠前空查抓取候选（底盘移动后旧 `candidate_id` 也会失效）。

对于 ≤ 0.50 m 的无遮挡短距微调或原地转向，可使用 `relative_xy_yaw` 搭配 `direct=true`：当 `lateral=true`（如三全向轮）时会平滑横移而不会原地大幅甩肩，且 `plan_navigation` 会预检直行段障碍净空；若报 `direct_path_obstacle_collision`，先向开阔侧退离或改用 `direct=false`（NavMesh）。注意：**长距离移动或绕家具转角时，优先一次提交单段 NavMesh（`direct=false`），切忌把整段路拆成 3–4 个默认严格容差（`0.03 m` / `3°`）的短距 `direct=true` 连续跳跃**（每段末端收敛都要消耗 250–700 物理步，极易耗尽步数预算）；若确需中间过渡路点，请仅在执行动作 `move(kind="navigate")` / `submit_trajectory` 中给中间段设置宽松容差（如 `position_tolerance_m=0.10–0.15`、`yaw_tolerance_deg=12–15`，切勿传给 `plan_navigation`），仅在最终操作停靠点使用严格容差。如果刚刚推开椅子/箱子等可移动障碍或打开门扇，大障碍位移后系统会自动触发 NavMesh 重烘焙，也可显式传入 `rebake_navmesh=true` 强制刷新后再规划。

## 到达后复核与异常恢复

每次 `navigate` 结束后，先核对回执中的 `arrived`、`position_error_m`、`yaw_error_deg` 以及新观测的 `base_pose` 与相机图像。底盘移动会改变所有物体相对机器人的可达性，移动前生成的 `candidate_id` 与抓取/放置规划会立即失效，停靠到位后必须重新查询 `inspect_scene`、`propose_grasp` 或 `propose_placement`。

- `navmesh_no_path_found` / `navmesh_target_outside_projection_tolerance`：检查目标是否落入障碍内部或通道被可移动障碍阻挡；不要连续盲扫 10+ 个相邻 XY 坐标，先读取首次拒回中的 `projected_endpoint_env` 确认可行走区边界，适度放宽 `target_projection_tolerance_m`（如 `0.5–1.0`）或增大 `max_standoff_m`、改用 `propose_base_pose` 换侧停靠，或先移开阻挡物并以 `rebake_navmesh=true` 重规划。
- `direct_move_exceeds_limit` / `direct_path_obstacle_collision`：改用 `direct=false` 走 NavMesh，或先向开阔方向小步退离再调整。
- `navigation_unexpected_contact` / `base_tilt_exceeded`：核对碰撞连杆与障碍物，收回外伸机械臂、调开 `left_joint` 高度并换留有更大净空的路线。
- `navigation_arrival_mismatch` / `navigation_path_incomplete`：对照实测 `base_pose` 与目标误差，拆短路段或补一次短距微调；若持续受阻，检查周边低矮障碍并重新调用 `propose_base_pose` 换站位。
