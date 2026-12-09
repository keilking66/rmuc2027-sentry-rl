# RMUC 2027 2.5D 分层哨兵 V3 联赛自博弈评估报告

- **训练规模**：`3,000,000` 步（2 Hz 高层决策 ≈ 416.7 小时 2027 比赛时长，50% 冻结 V2 双冠军 + 滚动 PFSP 联赛 / 50% 6 种脚本对手，含重装往返取矿交互 + 域随机化 + 0.015 传感器观测噪声）
- **TorchScript 部署模型**：`outputs/v3_final_export/sentry_policy_2027_v3.ts.pt`（CPU 单次推理耗时 `0.028 ms`，禁区安全护盾已校验）

## 1. V3 vs V2 在升级后交互环境下的综合对比（各 120 局留出，6 种对手 × 20 局）

| 模型 | 评估条件 | 综合胜率 | 存活率 | 平均回报 | 控制差 | 兑矿/装配差 | 禁区违规 |
|---|---|---:|---:|---:|---:|---:|---:|
| **V3 联赛冠军** | 标称环境 (Nominal) | **89.2%** | 87.5% | 16.32 | +41.60 | +0.08 | 0 |
| **V3 联赛冠军** | 域随机化 + 观测噪声 | **96.7%** | 83.3% | 15.92 | +49.45 | +0.02 | 0 |
| V2 `seedB_4227` | 标称环境 (Nominal) | 93.3% | 75.0% | 12.59 | +49.80 | +0.00 | 0 |
| V2 `seedB_4227` | 域随机化 + 观测噪声 | 96.7% | 69.2% | 14.07 | +62.76 | -0.02 | 0 |

## 2. 联赛正面交锋（域随机化 + 观测噪声，各 40 局红蓝互换）

- **V3 vs V2 `seedA_2027`**：V3 胜 `23/40` (**57.5%**)，控制差 `-70.23`，兑矿差 `+0.00`
- **V3 vs V2 `seedB_4227`**：V3 胜 `19/40` (**47.5%**)，控制差 `-39.72`，兑矿差 `+0.00`

## 3. 重装机器人三阶段战术动作分布（V3，域随机化 + 噪声）

| 阶段 | 采样步数 | Top-1 动作 | Top-2 动作 | Top-3 动作 |
|---|---:|---|---|---|
| `mining` | 25265 | `RETREAT_TO_SUPPLY` (49.6%) | `SWITCH_POSTURE_DEFENSE` (20.7%) | `SWITCH_POSTURE_ATTACK` (19.3%) |
| `mounting_barrel` | 505 | `RETREAT_TO_SUPPLY` (88.5%) | `HOLD_TUNNEL_CHOKE` (9.3%) | `SWITCH_POSTURE_DEFENSE` (1.4%) |
| `combat` | 1607 | `SWITCH_POSTURE_DEFENSE` (56.3%) | `RETREAT_TO_SUPPLY` (41.0%) | `SUPPORT_ALLY` (1.1%) |

## 4. 可视化产出

- 训练曲线：`docs/v3_league_report_20261209/v3_learning_curves.png`
- V2 vs V3 分风格对比：`docs/v3_league_report_20261209/v3_league_comparison.png`
- 三阶段动作分布：`docs/v3_league_report_20261209/v3_phase_action_distribution.png`
- 2.5D 轨迹回放：`docs/v3_league_report_20261209/v3_trajectory_replays.png`
