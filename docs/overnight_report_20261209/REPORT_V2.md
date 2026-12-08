# RMUC 2027 2.5D 分层哨兵 PPO V2 最终评估报告

- **综合最优模型**：`seedB_4227`
- **TorchScript 部署导出**：`outputs/v2_final_export/sentry_policy_2027.ts.pt`

## 1. 200 局留出评估总览（50 局 × 4 种对手风格）

| 模型 | 评估条件 | 综合胜率 | 存活率 | 平均回报 | 控制差 | 兑矿差 | 禁区违规 |
|---|---|---:|---:|---:|---:|---:|---:|
| `seedA_2027` | Nominal | 95.5% | 95.5% | 13.22 | +32.42 | +0.00 | 0 |
| `seedA_2027` | Domain Rand | 96.0% | 96.0% | 13.82 | +37.35 | +0.00 | 0 |
| `seedB_4227` | Nominal | 97.5% | 98.0% | 15.17 | +46.54 | +0.00 | 0 |
| `seedB_4227` | Domain Rand | 96.0% | 97.5% | 15.49 | +50.20 | +0.00 | 0 |

## 2. Seed A vs Seed B 40 局正面交锋（蓝/红各 20 局）

- **Seed A 胜**：`27` (67.5%)
- **Seed B 胜**：`13` (32.5%)
- **平局**：`0`
- **平均控制分差（Seed A - Seed B）**：`+8.91`

## 3. 重装机器人三阶段战术动作分布（`seedB_4227`）

| 阶段 | 采样步数 | Top-1 动作 | Top-2 动作 | Top-3 动作 |
|---|---:|---|---|---|
| `mining` | 11634 | `HOLD_TUNNEL_CHOKE` (68.2%) | `CONTEST_CENTRAL_BUFF` (13.0%) | `SWITCH_POSTURE_DEFENSE` (12.4%) |
| `mounting_barrel` | 1253 | `HOLD_TUNNEL_CHOKE` (53.7%) | `HARASS_ENEMY_MINER` (40.8%) | `ESCORT_MINING_ROUTE` (5.5%) |
| `combat` | 14641 | `DEFEND_OUTPOST` (25.0%) | `ESCORT_MINING_ROUTE` (23.3%) | `SWITCH_POSTURE_DEFENSE` (17.8%) |

## 4. 可视化产出

- 学习曲线：`docs/overnight_report_20261209/v2_learning_curves.png`
- 三阶段动作分布：`docs/overnight_report_20261209/v2_phase_action_distribution.png`
- 2.5D 场地轨迹回放：`docs/overnight_report_20261209/v2_trajectory_replays.png`
