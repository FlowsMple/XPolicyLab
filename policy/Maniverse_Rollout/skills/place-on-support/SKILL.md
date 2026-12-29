---
name: place-on-support
description: 叠放、悬挂或放入支座时，判断物体是否已经获得支撑，以及松手后是否稳定。
---

# 建立支撑后释放

从当前画面找出哪个表面、支点或挂钩将承受物体重量。悬挂时选能分辨挂件是否越过支点的视角。叠放时同时观察下层支撑和上层物体的边缘。正面投影重叠时，可借另一视角判断前后关系。

缓慢接近预计的承托位置。在能看到承托关系的位置逐渐松开夹爪，观察物体有无下落、倾倒或随手移动。出现这些迹象时，条件允许就重新承托、调整落点。稳定后，沿不会勾带物体的方向撤手。**特别注意上宽下窄的锥形或阔口器皿（如杯、碗、壶等，若顶沿外径大于全张夹爪间距）**：若从侧面夹持较窄的下半身落位，松爪（`opening=1.0`）后**切忌竖直向上（`+Z`）直接抽腕**（张开的夹指会卡住更宽的上沿并将已放稳的器皿重新带起，反复触发 `object_slip`）；应先沿夹爪自身 `-tool_axis`（退离器皿侧面的水平方向）平移完全撤出器皿外径，再竖直抬腕（或预先通过手柄/顶沿抓取，使 `+Z` 撤腕无阻挡）。

在撤手后的新观测中再次检查支撑。场景里已有摆放好的物体时，一并确认刚才的操作是否挤动了它们，再决定下一步。

撤腕被拦住时，可向 `preview_motion` 一次提交 2 至 4 条 `candidates`。对同一个最终腕位，分别检查直达和经过不同中间腕位的路线，用 `via_poses` 指定中间点。注意 `move(kind="pose")` 传入 `via_poses` 时不能同时携带 `support_label`、`contact_label` 或 `candidate_id`；如需经中间位再落到支撑面，应拆成两个顺序动作组（先无 `support_label` 走到中间位，再执行 `place` 或带 `support_label` 的落位）。结合被挡连杆、物体、预计步数选择通过检查的路线。搬运滑移后，如果执行报告给出 `source_support_recovery.clearance_action`，可将沿原支撑法线撤离的动作和其他方向一同预检，并在移动后复测夹持与支撑。

有具名功能帧时，可用 object_move_target 的 functional_target 计算目标物体姿态。若有 propose_placement，可用这个姿态和允许的调整范围寻找接近承托面的落点与进入方向。候选有 placement_id 时，可用它筛选抓法、计算移动目标并交给 place；否则一起使用该候选的物体姿态和进入偏移。编号只表示已采样的几何意图，仍需检查运动、真实支撑与释放；重新开始运行后需重新查询。

夹持变化后，按实测物体相对工具的姿态重查进场。收到 `entry_motion_preview_input` 时可交给 `preview_motion`。终点腕部或张爪空间不足时，在任务允许的平面偏移内用 `lateral_adjust_m` 比较落点。已有 `recommended_place_action` 时，执行后复测支撑、释放和撤腕。

若放入凹槽、卡位、深杯、窄容器或沿薄壁/杯沿对夹后 `place` 报 `placement_terminal_hand_collision`（包括 `closed_clear=true` 但 `opening_clear=false`：张爪时内侧夹指撞到中空器壁、槽壁或支承面），不要原地反复微调同类 `place`：优先调整物体平面转角、`lateral_adjust_m` 或改抓外侧实体高处使夹指高于槽沿；对于可安全短距下落的刚体，也可改用 `pose(carry_label=...)` 将物体正对目标支承面/槽口上方 1–2 cm 停稳（若下放末段仅触及预期支承面且诊断建议 `confirm_collision=true`，可停在上方 1–2 cm 或按提示带 `confirm_collision=true` 重提同一动作），随后直接张爪（`gripper`/`hand` open）释放并竖直撤腕再复测稳态。对于上方有顶板或层板遮挡的低净空柜格/隔层，切忌自上而下垂直落位（腕部和夹指易撞顶板触发 `placement_terminal_hand_collision` / `finger_fixture_collision`）：优先采用侧向或后部抓取并配合水平前向进场姿态（`approach_offset_m` 沿敞开开口方向而非纯 `+Z`），使持物手水平进出隔层。

若使用多指灵巧手，释放阶段优先通过 `place` 或 `move(kind="hand", preshape="open")` 分段展开五指；如手指贴靠碗沿或狭窄槽位，先执行 `move(kind="disengage", label=...)` 沿接触外法线撤离，确认无勾带后再回位。
