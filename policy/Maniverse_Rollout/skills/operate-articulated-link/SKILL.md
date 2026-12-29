---
name: operate-articulated-link
description: 推、拉、转动有约束的部件时，根据实测关节进度调整接触。在另一手带载通过开口时，检查活动件的扫掠范围和回弹。
---

# 操作活动连杆

先读取当前关节位置、范围和活动连杆的位置。环境提供关节帧时，检查轴、支点和两端的连杆。用离支点有一定距离、两指能靠近且不会被夹住的位置建立接触。对薄边可从两侧夹持，在可达范围内也可用指垫推面。

夹持连杆时检查两指实际加载的连杆。夹持方向或接触尚未验证时，先试一小段，再从实测关节位置判断前进方向。若物体基座未固定且在接触或推进中随手滑移（或观测到 `articulated_base_drift`），先用空闲另一手压稳基座（如向下稳定触压箱顶/底座），再操作活动连杆；对左右对称的活动件优先就近分配双臂，并将同一物体上已验证成功的接触策略复用到其余对称件。向外翻开贴壁锁扣、翻片或盒盖时，确保接触落在能提供正驱动力的位置（如下沿内侧钩铲或跨连杆两侧对夹），切忌只压在顶面靠摩擦外拉导致打滑（`joint_progress_mismatch`）。**合拢大角度张开（≥ 60°）的铰接门板、盖板或竖直翻盖时，直接跳过 `propose_edge_grasp` 与双指 `articulate`（避免反复耗损在 `moving_link_lacks_thin_push_surface`、`pregrasp/scene_path_collision` 或 `two_loaded_fingertips_on_moving_link_required`），且切忌垂直向下硬压顶沿；直接闭合空爪（`opening=0`）经 `preview_motion` 预检后，用 `pose(contact_label=...)` 从门板/翻盖外背面沿闭合切线弧扫推，接近合拢（< 45°）后再用一记短距垂直轻压压严就位。**连续 1–2 次零进度或极小进度失败后，立即更换接触面、手型、双臂扶稳或换臂，不要重复同一顶面触碰。注意：平行夹爪闭合 `gripper(contact_label=...)` 仅接受可搬运刚体标签，操作铰接家具/连杆闭合时不要传入铰接物体标签（改用不带 `contact_label` 的闭合或 `pick`/`touch`）。观察夹指在接近行程终点时是否仍有撤出的空间。

一手操作活动件、另一手带载时，检查活动件从起点到终点扫过的空间。若它会碰到另一手的载荷，先将载荷停在这段范围外。减小推力时若关节会回弹到通道内，可让操作手维持实测开度，同时给它留出撤离路线。期间若动作被制动，复测持物手的双指接触和载荷相对腕部的位姿。等载荷尾端越过活动件的扫掠范围，再逐步撤去支撑开口的手，复测关节和载荷位置。

需要搬运整件物体时，在部件稳定后选择能支撑整体重量的抓点，重新试提。

托架或台面已经独立承重时，可用 `disengage` 分段松开夹持，检查实测开度和关节漂移。如果单个指垫推面后仍有载荷，使用同一动作并传入臂、物体和关节名。它会保持张口沿实测接触法线退开。若 `disengage` 返回 `disengage_requires_supported_object` 或 `disengage_requires_physical_object`（说明目标为固定件或当前已无承载接触），不要重复 `disengage`，直接张开夹爪或沿短距无碰 `pose` 撤离。确认脱离接触后再张爪或回位，并重测关节位置。

有边缘抓取工具时，把实测关节名称和最终目标传入 `propose_edge_grasp`，选择预览覆盖所需行程的接触点。双臂机器人操作铰接门、盖或抽屉时，优先选用位于合页/开启弧同侧的近侧机械臂，避免远侧臂跨中线勉强拉拽而让近侧臂长期空置（同时便于另一臂并行衔接后续取放）。已验证的 push 候选直接交给 `move(kind=touch)`；它会在接近前闭合空爪。若 `propose_edge_grasp(contact_mode="push")` 返回 `moving_link_lacks_thin_push_surface`，立即改用夹持/夹拢模式（省略 `contact_mode="push"`）或经 `preview_motion` 预检的闭合夹爪原始 `pose` 轻推活动件外表面，不要重复查询 `push`。确认推面接触后，向 `articulate` 一次提交最终关节目标，控制器会分段执行、复测和缩短受阻的运动。已达到目标容差时转入下一项任务。

如果两片活动部件快要合拢，可从外侧检查是否有一对相向表面落在夹爪行程内。有 `clamp` 时，可用这个接触模式筛选会把关节压向目标端点的夹法。逐段夹合后，复测关节和两侧实际载荷，再决定能否把整件物体提起。

若当前机器人为多指灵巧手（`observation` 包含 `hand_geometry`），把实测 `joint` 与 `joint_target` 传入 `propose_hand_grasp`（支持 `push_point`、`flat_palm`、`hook`、`scoop`、`precision_pinch`、`tripod_pinch`、`power_wrap`）。向内按压/推关可用 `push_point`/`flat_palm` + `touch`，向外翻开贴壁卡扣/盒盖优先选用能钩住下沿或夹住两侧的 `scoop`/`hook`/`tripod_pinch`/`precision_pinch`，必要时先用另一手稳住未固定基座；随后统一交给 `move(kind="articulate", ...)` 完成分段驱动；结束后用 `move(kind="disengage", label=..., joint=...)` 安全松指并沿法线撤离。
