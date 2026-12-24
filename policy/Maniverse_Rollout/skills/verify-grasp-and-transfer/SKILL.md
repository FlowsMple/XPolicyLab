---
name: verify-grasp-and-transfer
description: 抓取、搬运或交接时，用动作前后的观测判断夹持是否可靠。适用于夹爪已闭合但承重不清，或多个部件需要一起随动的情况。
---

# 确认抓取与交接

选择两侧夹指都能接触到的部位。若当前机器人为多指灵巧手（`observation` 包含 `hand_geometry`），先阅读 `dexterous-hand-manipulation` 技能，使用 `propose_hand_grasp` / `compute_hand_grasp` 与 `move(kind="pick")` 或 `move(kind="hand", preshape=..., contact_label=...)` 完成柔顺逐指闭合，并以对向指组载荷（`is_grasp_contact=true`、无其他承重接触）及试提位移作为夹持确认依据。考虑下一步操作需要露出哪一端，以及手腕、载荷与周围物体是否有通行空间。若另一只手正在承托物体，先维持承托。

两个抓姿都能到达时，可比较 `gravity_moment.source.contact_line_nm`。它估计重力使物体绕两处接触点连线转动的力矩。夹指名义轴与实际接触连线可以有夹角，即使 `jaw_axis_nm` 很小，物体仍可能在指间翻转。有目标姿态时也检查目标端的力矩。把力矩、已预检的搬运路径和步数一起比较，最后用两指实测接触与试提确认。

在进场前尽量检查抓点、通往目标的路线和落点。搬运规划被拒且物理步数为零时，物体仍由双指稳定夹持就先调整路线或检查另一只手可接应的位置。需要放回换抓时，确认支撑面承重后松手，观察物体是否稳定，再从新抓点进场。放置、摆正和交接也要按各自的目标检查松手结果。

闭爪后观察物体和夹指的相对位置。指令允许抬起时，先做小幅试提，在同一固定视角比较物体和夹爪是否一起移动。腕部相机也会随手移动，可用桌面或另一视角作参照。若物体仍在原处、发生滑移或转动，先让物体落稳，再按最新姿态调整抓点。

试提后检查 `supporting_actors`。物体的一端可能随夹指上升，另一端仍靠在原支撑上。出现这种情况时先恢复稳定承托，再结合实测质心、接触位置和可用进场方向选择新抓点。报告中的 `independent_lift_confirmed` 表示该次试提结束时两指仍有载荷，且没有测到其他物体承重或阻挡。

若首次接触前组件已抖动，先记录双手静止时各件的相对位姿，再与闭爪、试提后的变化比较。腕部只移动少许而部件突然弹离时，保存该段的实测开度和接触对，再分别检验夹紧量和支撑是否稳定。

薄件叠在一起、彼此能滑动时，可从有净空的外露边缘进场，让下指平托底件、上指轻压顶件。先在支撑面上测各件的相对位置和转角，闭爪后立即复测。若夹合改变了装配关系，趁底件仍受托时松开重对齐。试提时同时看手腕、各件中心和远端的位移。仅近角翘起、底件落后或仅顶件随腕时，先恢复承托，再选择指面接触更充分、靠近质心的抓点。双臂共用升降轴时，首次带载横移可先保持已验证的升降高度，选择速度连续的路径。横移或倾转后，再核对两指各自接触哪件以及组件有无相对滑移。

滑移后，从 `physical_progress` 查看哪只手的夹持或独立抬升需要重新确认。重新筛选时比较 `grasp_key` 和 `prior_failed_grasp_comparison`。即使选中了新的候选编号，夹指仍可能落在先前打滑的同一区域。优先比较另一个受力位置或另一只可达的手，并保留已获实测承托的其他物体。

需要交接时，先让接手方接近可夹持的部位，给两只手各留一条撤离路径。接手方闭爪后，从当前观测确认它已经承托物体，再逐步松开交出方。物体随交出方移动时，恢复承托并重新观察。夹爪开合指令本身只能说明发出了什么命令。

已获得 `placement_id` 时，抓取筛选和交接都用它指定落点与进场方向，省略显式目标位姿和偏移。没有编号时，根据工具参数传入完整的目标位姿和对应的 `approach_offset_m`。当前手臂规划不到目的地时，使用 propose_handover 搜索共同工作区，或者在两手都可达的支撑面上暂放和重抓。交接方到位后，用新的物体姿态重新筛选接手方的抓法。

候选中的 `preview_arm_motion_ticks` 给出各段机械臂规划的原生步数。比较抓法时同时考虑载荷、进场方向和剩余步数，并为夹爪动作、到位误差、释放和回位留出时间。

交接方案给出 `giver_clearance_pose` 时，把这个撤腕目标与接手方抓法一起记下。接手方承重、交出方脱离后，让空手走经过当前碰撞检查的路径到这个位置，再根据实际双臂姿态检查搬运路径。

整件铰接物体试提时，比较不同连杆上的首触面和接触线重力矩。`next_offset` 在当前候选池翻页；同一池反复给出已滑移的接触时，用 `next_source_offset` 开新池并将页内偏移归零。物体仍压在原支撑上时，用 `regrasp_setdown_query` 检查放回路径，再松手换抓。

需要交接时，先执行与实际夹持重新匹配的方案。`verified_exchange_prefix` 只验证到中间位置；保留后续路段的拒绝信息。终点接手路线给出的 `preferred_receiver_grasp_key` 可用于重查相同放置点。`receiver_pick` 保持交出臂原位，接手实测承重后再撤腕并检查交付路径。

### 失败修订 `terminal`

- **适用条件** 任务要求搬运一件由多个部件组成的物体。闭爪后手腕完成短试提，待搬组件仍留在原支撑上。
- **原因判断** 试提回执确认手腕到位。组件各部分的实测高度没有随腕上升，腕部图像中指尖分列两侧也不足以确认已夹住。
- **修正动作** 空提后先确认各部件仍稳定受支撑。若需要松爪来纠正对位，可在源位张开、退出，并根据实测偏差改变抓点、闭合轴或进场深度。若同一抓法重复空提，先查清接触位置或进场净空，再决定下一次动作。
- **验证方法** 松手后复测物体有无滑动、倾倒或散开。换抓后比较试提前后手腕及各部件在同一坐标系下的位移，确认各部件共同随动且保持装配关系，再继续搬运。
- **失败证据** {"run": "/home/asus/workspace/WeDojo/outputs/scene_00006_fixed_policy_h1dt7ayn/retry_02/agent", "failure_id": "terminal", "tool": "run.json", "tick": 1110, "reason": "model_ended_attempt", "model_reason": "The left wrist reached the tilted short-end grasp pose and the fingers closed with the case between their traces in the wrist camera. In the subsequent 12.05 mm test lift, measured case-base and lid heights changed by less than 0.001 mm. Both remained on the table. Seven deeper or differently angled approaches were rejected before execution. The fingers were reopened after confirming the empty test lift. No supported transport or insertion was achieved."}
