---
name: dexterous-hand-manipulation
description: 多指灵巧手（如 tianji_wujihand2）的抓取、捏取、包络、铲滑、推拉铰接件与柔顺闭合操作规范。当 observation 包含 hand_geometry 或末端为灵巧手时必读。
---

# 多指灵巧手通用操作规范

## 1. 读取已标定的手部几何，禁止空中盲测

当观测中包含 `observation.hand_geometry` 和 `state.hand_state` 时，系统已经提供基于 URDF 精确标定的手腕到掌心、捏合点、包络中心与指尖的偏移，以及各指组（`thumb`、`index`、`middle`、`ring`、`pinky`）的实时闭合度。

- **严禁**在空中反复移动手腕或调用 `camera_geometry` 去反推指尖位置。
- 优先调用 `propose_hand_grasp`（按物体几何和任务自动筛选候选）或 `compute_hand_grasp`（指定目标作用点、`finger_axis`、`palm_normal` 和 `preshape`），拿到已通过 IK 和桌面净空预检的 `candidate_id`。注意：`compute_hand_grasp` 若未绑定场景 `label`，其候选仅适用于 `move(kind="pose", candidate_id=...)` 定位，需绑定 `label`（或使用 `propose_hand_grasp`）才可直接执行带接触确认的 `pick` / `touch`。
- 需要直接微调手掌、捏合点或指尖位置时，使用 `move(kind="pose", grasp_center_pose=..., grasp_center_mode=...)`，系统会自动换算腕部目标位姿，无需手算 14–31 cm 的腕指偏移。

## 2. 按物体形态与任务选择预塑形（Preshape）

灵巧手支持 10 种协同预塑形：`open`、`relaxed_open`、`power_wrap`、`precision_pinch`、`tripod_pinch`、`lateral_pinch`、`hook`、`scoop`、`point`、`flat_palm`。不同任务必须匹配对应的手型：

- **细小/薄片/紧凑台面小件（高度 ≤ 6.5 cm 或短边 ≤ 7.5 cm，或相邻间距 < 3 cm，以及靠近台沿/落差边缘的小件）与密集托盘小件**：**严禁**使用水平侧扫 `power_wrap`（无论来自 `propose_hand_grasp(strategy="auto"/"power_wrap")` 还是手动构造 `move(kind="hand", preshape="power_wrap")` / 四指侧包——水平侧扫极易把轻小件或邻件扫飞、滚落台沿跌入不可达区）。必须显式调用俯视 `propose_hand_grasp(strategy="precision_pinch")` 或 `strategy="tripod_pinch"`（无名指与小指收拢避开桌面与邻件），当多个小件紧密排列在托盘/台面时，**强制从最外侧最暴露的物体开始逐个取起**，使捏合轴对齐开阔间隙；若 `compliant_close` 报 `scene_path_collision` 撞及相邻物体，立即将捏合轴旋转 90° 对准空隙，或先取走阻挡邻件腾出净空，不要原地重复宽抓或退回侧扫 `power_wrap`。
- **紧贴桌面的超薄物体（无法直接捏起）**：使用外源灵巧操作（Extrinsic Dexterity）——调用 `propose_hand_grasp(strategy="scoop")`，用 `move(kind="touch", candidate_id=...)` 贴靠物体侧缘，小步拖滑至台面边缘或靠住稳定参照物后再换 `precision_pinch` / `lateral_pinch` 捏起。切忌手掌平拍或盲目向下压桌。
- **宽口径中空容器（碗、盘、大口杯，宽度接近或大于手掌张距）**：不要试图从两侧横跨整个容器。调用 `propose_hand_grasp(strategy="rim_pinch")`（或 `strategy="auto"` 自动触发），用 `precision_pinch` / `tripod_pinch` 从近侧器沿内外对夹并试提。
- **中大型柱体/盒体（高度 > 6.5 cm 且周边开阔的水瓶、罐、杯身、纸盒、工具柄）**：调用 `propose_hand_grasp(strategy="power_wrap")` 或 `strategy="tripod_pinch"`，侧向或斜向接近使掌心朝向物体质心，再包络闭合；若周边紧凑或物体较轻矮，改用俯视 `tripod_pinch`/`precision_pinch` 防侧扫碰翻。
- **铰接部件（门、抽屉、翻盖、开关、旋钮、锁扣/拨片）**：把实测 `joint` 和 `joint_target` 传入 `propose_hand_grasp`：
  - 按压按钮或向内推关抽屉/门/盖：优先选 `push_point`（食指伸直、其余四指握拳防蹭碰）或 `flat_palm`，先执行 `move(kind="touch", candidate_id=...)` 建立确认受力，再调用 `move(kind="articulate", label=..., joint=..., joint_target=...)` 推进。
  - **向外掀开/拨开贴壁锁扣、薄型翻片、卡扣或解锁后的铰接盒盖**：切忌依赖单指或张开手掌在顶面反复 `touch` 靠摩擦外拉（指尖停在顶面极易打滑，仅产生极小关节位移并反复触发 `joint_progress_mismatch`）。对于贴壁卡扣/翻片，优先通过 `propose_hand_grasp` / `compute_hand_grasp` 寻找**下沿铲钩（`scoop`/`hook` 伸入下沿/间隙内侧驱动面）**或**跨侧宽对捏（`tripod_pinch`/`precision_pinch` 夹持连杆两侧面并柔顺闭合）**；**对于已解锁的铰接盒盖，若顶面张手 `touch` 连续 1–2 次出现 `joint_progress_mismatch`，立即停止重复顶面 `touch`，切换为对把手或前沿下缘实施柔顺 `power_wrap` / `hook` / `scoop` 向上掀提（`pick` 跳过试提或下沿 `touch` + `articulate`），同时用空闲另一手（`flat_palm`/向下稳定 `touch`）压稳未固定的轻质盒体基座**。`contact_mode="push"` 走 `kind="touch"`，`contact_mode="grasp"` 走 `kind="pick"`（铰接目标自动跳过试提），确认有效受力后再 `kind="articulate"`。
  - **尽早切换策略与复用已验证抓法**：若同一预塑形/进场方向连续 1–2 次出现 `grasp_contact_unconfirmed`、`hand_contact_on_moving_link_required` 或单次 `articulate` 进度 `< 0.05 rad`，立即用 `disengage(check_opening=false)` 或短距无碰撤腕 + `hand(preshape="open")` 脱离并切换手型（如下沿 `scoop`/`hook` 与侧向对捏互换）、加另一手扶稳基座或换臂，不要原地重复顶面触碰；对同一物体上已验证有效的下沿/对捏策略，操作其余对称活动件时优先直接复用该有效策略而非改回顶面单指点触。不要在单回合并行堆砌大量 `compute_hand_grasp` 查询（在 `execute_program` 中逐个筛查，命中 1–2 个可行候选即 `break`）。

## 3. 柔顺逐指闭合与手型控制

- 抓取刚体时，优先使用 `move(kind="pick", candidate_id=...)`：它会自动完成“张开预塑形（收拢无关手指）→ 预抓位 → 目标免碰撞接近 → 柔顺逐指闭合 → 试提验证”整套闭环。
- 需要手动闭合手指夹持物体时，**必须**使用 `move(kind="hand", preshape=..., closure=0.92, contact_label="<物体标签>")`（不要用不带 `contact_label` 的 `opening=0` 一次性猛扣）。柔顺闭合会分阶段增大闭合度，并监测 Newton 各指组接触冲量：先触及物体的指组会自动锁位并仅加温和预紧力，防止轻质物体被手指弹飞或拨偏。
- 需要单指微调（例如微收拇指或伸直食指）时，可传 `fingers={"thumb": ..., "index": ..., "middle": ..., "ring": ..., "pinky": ...}`。
- 释放或张手时使用 `move(kind="hand", preshape="open")`，避免使用极端负角导致手指过度后仰碰触周围障碍。

## 4. 多指接触确认、搬运、放置与安全撤手

- **抓取确认**：通过 `pick`、`touch` 或 `move(kind="hand", contact_label=...)` 的返回报告检查多指接触分类结果（只要 `is_grasp_contact=true` 即存在对向指组受力，如 `thumb` 与 `index`/`middle`/`palm`，且 `other_load_bearing_contacts` 为空，即可视为有效夹持；不必强求恰好 2 根手指连杆）。如需排查具体连杆受力明细或物体位移，可调用 `inspect_contacts` 查看 `before`/`after` 中的 `contacts`、`object_in_tool` 与 `measured_opening_normalized`。
- **端到端放置规划与路线预演**：需要把物体放到目标支撑面或窄槽（`strategy="insert_upright"`）时，可直接调用 `propose_functional_transfer` 联合筛选支撑落点与双臂 `propose_hand_grasp` 交付候选；持物后调用 `propose_placement` 会自动基于手部球体检查终端合手/张手净空（`terminal_hand_clearance`）并返回 `entry_motion_preview_input`。需要绕障或比较 2–4 条候选路线时，使用 `preview_motion` 与 `move(kind="pose"|"home", via_poses=[...])` 在零物理步下完成预检。
- **带载搬运与放置**：搬运时传入 `carry_label` 启用载荷凸体绕障与防滑移监测；放置时优先用 `move(kind="place", ...)`（它会自动检查终端手部净空、承托、分阶段张手释放并安全上撤）。若放入带隔墙的窄格/深槽/容器时 `place` 报 `placement_terminal_hand_collision`（手指在全深度处撞击槽壁或盒沿），不要原地反复尝试全深度 `place`——对于可安全短距下落的紧凑刚体，直接用 `move(kind="pose", carry_label=...)` 将物体正对槽口中心悬停在槽沿上方 1–3 cm 处停稳，再用 `move(kind="hand", preshape="open")` 展开五指使其垂直落入槽内并复测稳态。如果物体已就位但某几根手指仍贴靠或挂在容器边缘，调用 `move(kind="disengage", label=...)` 分段松指并沿接触外法线撤腕，再张手回位，避免把已摆好的物体勾歪。
- **双臂协同稳定与对称分工**：面对无固定底座、易滑动或高重心的对象（如未固定的便携盒/箱体锁扣、轻质抽屉、开盖、叠放轻碗、插装），切忌全程只用单臂反复跨侧施力而让另一臂长期空置（易将未固定基座推离可达范围）。在单手触碰导致基座移位前（或观测到 `articulated_base_drift` 时立即），先用空闲辅助臂的 `flat_palm` 或向下稳定 `touch` 压稳基座/箱顶，使主操作臂的施力真正转化为关节转动而非把整箱推走；对分布在左右两侧的对称活动件，也可按就近侧分工操作并在换侧时由对侧臂稳定基座，待动作稳定后再依次撤离。
