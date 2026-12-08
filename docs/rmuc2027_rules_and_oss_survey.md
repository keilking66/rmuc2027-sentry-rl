# RMUC 2027 V1.0.0 Rules & Open-Source RoboMaster Decision/RL Survey

> **Primary Rule Source**: `rmuc2027_rule_manual_v1.0.0_20261015.pdf` (downloaded from `keilking66/RMUC2027-map` release `v1.0.0` to `/home/zwz666/rmuc2027_sentry_rl/assets/rmuc2027/rmuc2027_rule_manual_v1.0.0_20261015.pdf`).

---

## 1. Open-Source RoboMaster Decision / RL / Simulation Survey

### 1.1 Representative Repositories

| Repository | Stars | Stack / Paradigm | Key Architectural Pattern |
| :--- | ---: | :--- | :--- |
| [SMBU-PolarBear-Robotics-Team/pb2025_sentry_nav](https://github.com/SMBU-PolarBear-Robotics-Team/pb2025_sentry_nav) | 474 | ROS 2 Humble, Nav2, Point-LIO, Gazebo | **Sim2Real Nav2 Stack**: Standard 2.5D/3D LiDAR SLAM + Nav2 costmap/controller pipeline for RMUC sentry navigation. |
| [SMBU-PolarBear-Robotics-Team/pb2025_sentry_behavior](https://github.com/SMBU-PolarBear-Robotics-Team/pb2025_sentry_behavior) | 47 | ROS 2, BehaviorTree.CPP 4.6, BehaviorTree.ROS2 | **Layered Nav2 + BT**: Reactive behavior tree plugins dispatching high-level tactical goals (patrol, buff capture, supply retreat, posture) to Nav2 and referee topics. |
| [Critical-HIT-hitsz/RMUA2022](https://github.com/Critical-HIT-hitsz/RMUA2022) | 171 | ROS, C++, FSM/BT + Planning | **Full-Stack AI Challenge**: Modular perception, localization, and tactical decision-making for 2v2 autonomous ground combat. |
| [DRL-CASIA/RMAI2020-Decision](https://github.com/DRL-CASIA/RMAI2020-Decision) | 113 | Python, Deep RL, Gym-style Sim | **Hierarchical RL + Tactical Sim**: Trains high-level combat/exploration policies in a fast 2D/2.5D abstraction before deploying to real robot controllers. |
| [HITSZcjh/rmua_rl](https://github.com/HITSZcjh/rmua_rl) | 67 | Python, CUDA Sim, `rsl_rl`, DiffPhys, ROS/Docker | **GPU-Vectorized RL (`rsl_rl`)**: Custom CUDA physics environment + differentiable physics / PPO training with ROS/Docker sim2real deployment (RMUA 2026 1st place). |
| [Astrorix/TARS_GO-Decision](https://github.com/Astrorix/TARS_GO-Decision) / [TARS-Go-Nav/tars_sentry_decision](https://github.com/TARS-Go-Nav/tars_sentry_decision) | 32 / 7 | ROS / ROS 2, BT / FSM | **Tactical Decision Layer**: Separates referee-state parsing, target selection, and waypoint execution. |
| [QDU-VRobot/rm_behavior](https://github.com/QDU-VRobot/rm_behavior) / [Rui-li023/rm_decision](https://github.com/Rui-li023/rm_decision) | 3 / 4 | ROS 2, BehaviorTree.CPP, Gazebo | **Modular Sentry BT**: Blackboard-driven condition/action nodes for HP/ammo/buff-aware sentry behavior. |
| [luo-li-ba-suo/RMUA-Decision-RL](https://github.com/luo-li-ba-suo/RMUA-Decision-RL) / [gongpx20069/ICRA2020_RM_decision-making](https://github.com/gongpx20069/ICRA2020_RM_decision-making) | 3 / 4 | OpenAI Gym, RL | **Lightweight Gym Tactical Sim**: Fast 2D grid/continuous tactical environments for rapid policy iteration without full 3D rendering overhead. |

### 1.2 Architectural Takeaways for RMUC 2027 Sentry RL
1. **Hierarchical Decoupling (Tactical RL → Nav2/Controller)**: High-performing teams avoid end-to-end raw-velocity RL for full-field combat. Instead, a **high-level tactical policy** (RL or hybrid RL+BT) selects macro-actions (target zone/waypoint, posture, attack/retreat, ammo/HP exchange) while **Nav2 + local planner + auto-aim gimbal** handle low-level motion and aiming.
2. **Fast 2.5D/Vectorized Tactical Simulation**: Full Gazebo/Isaac rendering is too slow for multi-agent RL self-play. Following `HITSZcjh/rmua_rl` and `DRL-CASIA/RMAI2020-Decision`, training in a fast vectorized 2.5D tactical simulator (encoding exact RMUC 2027 elevation/tunnel geometry, LoS, buff zones, and referee mechanics) and validating in Isaac/Gazebo yields orders-of-magnitude faster iteration.
3. **Safety Shield / BT Wrapper**: Wrapping the learned RL policy with a lightweight rule-based safety shield (e.g., hard restricted-zone avoidance, heat/speed-limit guards, forced retreat on critical HP) prevents disqualifying penalties (R56/R57/R64).

---

## 2. RMUC 2027 V1.0.0 Exact Rules: Merged Hero–Engineer Unit ("重装机器人" / Heavy Robot)

In RMUC 2027 (§1.2, p. 13), the previous **Hero** and **Engineer** robots are merged into a single **Heavy Robot (重装机器人)**.

### 2.1 Role, Assembly ("科技核心-能量单元"), and Timing Windows (§3.1.1, §5.4.3, §5.7.1)
- **Energy Unit Assembly (formerly Mining/兑矿)**: Instead of ore mining, the Heavy Robot acquires and assembles **Energy Units (能量单元)** onto the **Tech Core (科技核心)** at the Assembly Zone (`装配区增益点`) across **Levels 1–4** (§5.4.3, Table 5-10, pp. 81–88):
  - **Level 1**: Insert along `-x` by `100 mm` (no translation/rotation).
  - **Level 2**: Insert + translate `+100 mm` along `z` (no rotation).
  - **Level 3**: Insert + translate `+100 mm` along `z` + rotate `90°` around P-axis + rotate around Q-axis (`±90°`, `5°` precision, hold `0.3–0.5 s`).
  - **Level 4**: Dual Tech Core assembly (opponent's Tech Core temporarily moves within `y - y' ≤ 400 mm`); must complete within **45 s** after Tech Core arrives, with each step mirrored on the second core within **5 s**.
  - **Failure / Abort**: Leaving the Assembly Zone RFID card for **>15 s** aborts and recycles the unit; dying while holding/assembling aborts immediately (chassis/gimbal stay powered for **15 s** to disengage).
- **Early-Game Defense Buff (§5.7.1, p. 108)**: During the **first 3 minutes (0–180 s)** and **before** successfully installing the modular 42mm launcher, the Heavy Robot has a **50% Defense Buff**.
- **Modular 42mm Launcher Unlock & Installation (§3.1.1, §5.7.1, pp. 22–23, 108)**:
  - The modular 42mm launcher starts on the **Workbench (工作台)** in the Supply Zone; it is unpowered until unlocked.
  - **Unlock Conditions** (either suffices):
    1. Complete **Level 3 Assembly (完成三级装配)**; OR
    2. Match time reaches:
       $$t_{\text{unlock}} = 300 - \frac{M}{50} - \frac{2N}{3}\ \text{seconds}$$
       where $M$ is the max historical deficit `(Enemy Base HP - Own Base HP)` and $N$ is the max historical deficit `(Enemy Control - Own Control)`.
  - **Installation**: Only permitted at the **Workbench (工作台)** (can also split/merge sub-robots there). Considered "successfully installed" once **1 referee-detected 42mm projectile** is fired (that calibration shot incurs 0 heat, 0 speed check, 0 damage).

### 2.2 Heavy Robot Stats & Damage (§5.1.1, §5.5.2 Table 5-16, pp. 65, 91–92)
- Does **not** use the standard XP/level system; stats scale strictly with assembly/installation stage:

| Stage | Max HP | Chassis Power | 42mm Heat Limit | Heat Cooling | Max Muzzle Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Start (Default) | 400 | 50 W | — | — | — |
| After Level 1 Assembly | 450 | 50 W | — | — | — |
| After Level 2 Assembly | 500 | 50 W | — | — | — |
| After Level 3 Assembly **or** 42mm Installed | **600** | 50 W | **300** | **100 / s** | **16.5 m/s** |

- **42mm Damage (Table 5-2, p. 65)**: **200** base damage to Robot, Base, and Outpost armor (`+100` heat per shot; `200 ms` min armor detection interval). If the Heavy Robot does not fire 42mm for **4 consecutive seconds**, enemy armor shields 42mm damage until it fires again (§5.1.1, p. 65).
- **Pre-loaded Ammo**: May pre-load 42mm/17mm in the 3-min prep phase; initial allowed ammo is **0** (must exchange via buff zones or remote exchange).

---

## 3. RMUC 2027 V1.0.0 Exact Rules: Sentry Robot ("哨兵机器人")

### 3.1 Core Specs: Autonomous vs. Semi-Autonomous (§3.1.3 Table 3-6, pp. 25–26)
Before the 15 s self-check, the Commander chooses **Autonomous (自动)** (default) or **Semi-Autonomous (半自动)**:

| Parameter | Autonomous Sentry (自动哨兵) | Semi-Autonomous Sentry (半自动哨兵) |
| :--- | :---: | :---: |
| Initial / Max HP | **400** | **200** |
| 17mm Heat Limit | **260** | **100** |
| Heat Cooling Rate | **30 / s** | **10 / s** |
| Chassis Power Limit | **100 W** | **60 W** |
| 17mm Max Speed / Base Damage | **25 m/s** / **20 dmg** (`+10` heat/shot, `50 ms` min interval) | Same |
| Initial Allowed Ammo | **300** (17mm) | **300** (17mm) |
| Multi-Robot Comms | Can send to all teammates; can **only receive from Radar** | Same |
| Commander Intervention Cost | **50 Gold** per command (minimap ping, ammo/HP/respawn, posture) | **0 Gold** |

### 3.2 Autonomous Decision & Posture System (§5.7.2 Table 5-28, pp. 108–110)
- **Autonomous Server Actions**: Sentry can autonomously send referee requests to exchange allowed ammo, remote-exchange ammo/HP, confirm respawn, buy instant respawn, and switch posture.
- **Posture System (姿态系统)**: Starts in **Move Posture (移动姿态)**. Switching has a **5 s cooldown**. If cumulative time in a single posture exceeds **3 minutes (180 s)**, its effect degrades. Each posture also has a **Reinforced (强化)** mode capped at **15 s cumulative per posture per match**:

| Posture | Reinforced Effect (max 15 s/match) | Default Effect (≤ 3 min) | Degraded Effect (> 3 min) |
| :--- | :--- | :--- | :--- |
| **Attack (进攻)** | Heat stays `0` (shots add 0 heat), Power `×1/2`, `+25%` Vuln | `3×` Heat Cooling, Power `×1/2`, `+25%` Vuln | `2×` Heat Cooling, Power `×1/2`, `+25%` Vuln |
| **Defense (防御)** | `99%` Defense Buff, Power `×1/2`, Cooling `×1/3` | `50%` Defense Buff, Power `×1/2`, Cooling `×1/3` | `25%` Defense Buff, Power `×1/2`, Cooling `×1/3` |
| **Move (移动)** | Power limit `200 W`, `+25%` Vuln, Cooling `×1/3` | `1.5×` Power Buff, `+25%` Vuln, Cooling `×1/3` | `1.2×` Power Buff, `+25%` Vuln, Cooling `×1/3` |

*(Note: Posture attenuation multipliers apply **after** additive/max buff calculations, rounded to integers.)*

### 3.3 Battlefield Control, Buff Zones, Outpost, Base & Restricted Zones (§5.3, §5.6, §7.2)
- **Battlefield Control Mechanism (§5.6.2, Tables 5-20 & 5-21, pp. 96–97)**:
  - Each side has two **Positions (阵地)**:
    - **Outpost Position (前哨阵地)** = `Outpost Buff Point` + `Central Highland Buff Point (中央高地增益点)` (supports Temporary & Full Control).
    - **Base Position (基地阵地)** = `Base Buff Point` + `Fortress Buff Point (堡垒增益点)` (supports Temporary Control; Full Control only by initial owner).
  - **Capture Logic**: Continuously activating any buff point in an enemy-controlled position for **5 s** converts it to own Temporary Control (progress decays at the same rate if vacated; pauses if contested by both sides). Destroying the Outpost flips Outpost Position control and **rebuilds** the Outpost for the capturer with **500 HP** (§5.6.1, p. 94).
  - **Control Score Rate**: Controlling **both Outpost Positions** grants **+1 Control/s**; controlling **both Base Positions** grants **+3 Control/s**.
- **Base & Outpost (§5.6.1, p. 94–95)**:
  - **Base HP = 10,000**; **Outpost HP = 1,000** (rotates at `0.8π rad/s` until first destroyed, enemy base armor opens, or 3 min elapsed).
  - While own Outpost Position is **Fully Controlled**, own Base has **100% Defense Buff** (invulnerable to normal damage).
  - **Logistics Degradation**: As Base loses $\Delta$ HP, $\lambda = 1 - \Delta / 20000$ scales respawn time ($x/\lambda$), supply healing ($x\lambda$), remote heal ($x\lambda$), comm bandwidth ($x\lambda$), and FPV resolution ($x\lambda^2$).
- **Activatable Buff Zones for Sentry (§3.1.3, §5.6.4, pp. 26, 102–107)**:
  - Base (`50%` Def, ammo exchange, clears Weakness), Central Highland (also Terrain Crossing), Terrain Crossing (Road / Highland / Tunnel — replaces 2026 fly-slope), High Ground (`制高点`), Outpost (`50%` of Supply heal rate when fully controlled), Supply (`10%` Max HP/s; `25%` Max HP/s after 4 min when out of combat), and Fortress (`堡垒`, e.g., `+75/s` heat cooling for own side; enemy fortress inflicts `75%` vulnerability).
  - Same-type buffs take the **maximum** (do not stack); RFID deactivation has a **2 s** lag.
- **Restricted Zones (§7.2 Table 7-4, R56–R64, pp. 133–134)**:
  - **Base Restricted Zone (双方禁区)** — R56: Yellow card at `>3 s`, then every `10 s`.
  - **Supply & Assembly Restricted Zones (单方禁区)** — R57: Yellow card at `>3 s`, then every `5 s`; dead/offline robot inside `>20 s` risks match forfeit.
  - **Dart Launch Station Restricted Zone (双方禁区)** — R64: Immediate **Red card**.
