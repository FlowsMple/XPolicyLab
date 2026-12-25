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

- **细小/薄片/低矮物体（高度 ≤ 3.2 cm，如浅碟、卡片、笔、勺、薄盖）**：优先 `precision_pinch`（拇指+食指对指捏合，无名指与小指自动收拢以避开桌面）或 `lateral_pinch`；直接调用 `propose_hand_grasp(strategy="auto")` 或 `strategy="precision_pinch"` 后用 `move(kind="pick", candidate_id=...)`。
- **紧贴桌面的超薄物体（无法直接捏起）**：使用外源灵巧操作（Extrinsic Dexterity）——调用 `propose_hand_grasp(strategy="scoop")`，用 `move(kind="touch", candidate_id=...)` 贴靠物体侧缘，小步拖滑至台面边缘或靠住稳定参照物后再换 `precision_pinch` / `lateral_pinch` 捏起。切忌手掌平拍或盲目向下压桌。
- **宽口径中空容器（碗、盘、大口杯，宽度接近或大于手掌张距）**：不要试图从两侧横跨整个容器。调用 `propose_hand_grasp(strategy="rim_pinch")`（或 `strategy="auto"` 自动触发），用 `precision_pinch` / `tripod_pinch` 从近侧器沿内外对夹并试提。
- **中大型柱体/盒体（水瓶、罐、杯身、纸盒、工具柄）**：调用 `propose_hand_grasp(strategy="power_wrap")` 或 `strategy="tripod_pinch"`，侧向或斜向接近使掌心朝向物体质心，再包络闭合。
- **铰接部件（门、抽屉、翻盖、开关、旋钮、锁扣/拨片）**：把实测 `joint` 和 `joint_target` 传入 `propose_hand_grasp`：
  - 按压按钮、推关抽屉/门/盖，或拨动小型薄片/低阻尼铰接件（如开关、拨片、锁扣）：优先选 `push_point`（食指伸直、其余四指握拳防蹭碰）或 `flat_palm`，先执行 `move(kind="touch", candidate_id=...)` 建立确认受力，再调用 `move(kind="articulate", label=..., joint=..., joint_target=...)` 推进；对薄型小拨件优先单侧推拨，避免反复 `pick` 引发捏持接触误报或回弹。
  - 拉开抽屉、掀开盒盖、拧转旋钮：选 `hook`、`precision_pinch` 或 `power_wrap`，`contact_mode="push"` 候选走 `kind="touch"`，`contact_mode="grasp"` 候选走 `kind="pick"`（铰接目标自动跳过试提），确认受力后再 `kind="articulate"`。

## 3. 柔顺逐指闭合与手型控制

- 抓取刚体时，优先使用 `move(kind="pick", candidate_id=...)`：它会自动完成“张开预塑形（收拢无关手指）→ 预抓位 → 目标免碰撞接近 → 柔顺逐指闭合 → 试提验证”整套闭环。
- 需要手动闭合手指夹持物体时，**必须**使用 `move(kind="hand", preshape=..., closure=0.92, contact_label="<物体标签>")`（不要用不带 `contact_label` 的 `opening=0` 一次性猛扣）。柔顺闭合会分阶段增大闭合度，并监测 Newton 各指组接触冲量：先触及物体的指组会自动锁位并仅加温和预紧力，防止轻质物体被手指弹飞或拨偏。
- 需要单指微调（例如微收拇指或伸直食指）时，可传 `fingers={"thumb": ..., "index": ..., "middle": ..., "ring": ..., "pinky": ...}`。
- 释放或张手时使用 `move(kind="hand", preshape="open")`，避免使用极端负角导致手指过度后仰碰触周围障碍。

## 4. 多指接触确认、搬运、放置与安全撤手

- **抓取确认**：通过 `pick`、`touch` 或 `move(kind="hand", contact_label=...)` 的返回报告检查多指接触分类结果（只要 `is_grasp_contact=true` 即存在对向指组受力，如 `thumb` 与 `index`/`middle`/`palm`，且 `other_load_bearing_contacts` 为空，即可视为有效夹持；不必强求恰好 2 根手指连杆）。如需排查具体连杆受力明细或物体位移，可调用 `inspect_contacts` 查看 `before`/`after` 中的 `contacts`、`object_in_tool` 与 `measured_opening_normalized`。
- **端到端放置规划与路线预演**：需要把物体放到目标支撑面或窄槽（`strategy="insert_upright"`）时，可直接调用 `propose_functional_transfer` 联合筛选支撑落点与双臂 `propose_hand_grasp` 交付候选；持物后调用 `propose_placement` 会自动基于手部球体检查终端合手/张手净空（`terminal_hand_clearance`）并返回 `entry_motion_preview_input`。需要绕障或比较 2–4 条候选路线时，使用 `preview_motion` 与 `move(kind="pose"|"home", via_poses=[...])` 在零物理步下完成预检。
- **带载搬运与放置**：搬运时传入 `carry_label` 启用载荷凸体绕障与防滑移监测；放置时优先用 `move(kind="place", ...)`（它会自动检查终端手部净空、承托、分阶段张手释放并安全上撤）。如果物体已就位但某几根手指仍贴靠或挂在容器边缘，调用 `move(kind="disengage", label=...)` 分段松指并沿接触外法线撤腕，再张手回位，避免把已摆好的物体勾歪。
- **双臂协同稳定**：面对无固定底座、易滑动或高重心的对象（如推拉轻质抽屉、开盖、叠放轻碗、插装），先用辅助臂的 `flat_palm` 或 `power_wrap` 扶稳基座，再由主操作臂完成捏取、推拉或对齐，任务确认稳定后再依次脱离。
