# RMUC 2027 哨兵强化学习决策框架（V13.3）

面向 **RoboMaster 2027 超级对抗赛（RMUC 2027）** 的 2.5D 高保真战场仿真、自博弈 PPO 训练与实车单模型部署框架。

当前已交付生产模型为 **`V13.3`** 单一 CPU TorchScript 神经网络（`float32[1, 192] → float32[1, 14]`），单次推理 `< 0.5 ms`，**无需更换模型即可通过 `obs[160:192]` 赛前切换 5 套开局战术**。

---

## 快速导航（实车部署）

| 文件 | 说明 |
| :--- | :--- |
| [`releases/v13_3/sentry_policy_2027_v13_3_imca_openings.ts.pt`](releases/v13_3/sentry_policy_2027_v13_3_imca_openings.ts.pt) | **V13.3 正式交付单模型**（`496 KiB`，红蓝通用，SHA-256 前 16 位 `c4a4c67b568b5792`，PPO 峰值 `117.59` / 校准版 `107.37`） |
| [`docs/V13_3_哨兵实车部署与接口约定说明书.md`](docs/V13_3_哨兵实车部署与接口约定说明书.md) | 完整 192 维观测、14 维输出解码、`goal_hysteresis_margin=0.30`、电控安全门控与 `27sentry_ws` 接口约定 |
| [`releases/v13_3/v13_3_gate2_seed2090.json`](releases/v13_3/v13_3_gate2_seed2090.json) | Gate 2 标准 10 局（`base_seed=2090`）+ 强制 `seed=2095` 镜像审计报告（**11/11 ALL PASS**，冻结率 **`0.43%`**） |
| [`releases/v13_3/v13_3_gate2.json`](releases/v13_3/v13_3_gate2.json) | Gate 2 留出 10 局（`base_seed=990000`）+ 强制 `seed=2095` 镜像审计报告（**11/11 ALL PASS**，冻结率 **`0.00%`**） |
| [`releases/v13_3/v13_3_opening_calibration.json`](releases/v13_3/v13_3_opening_calibration.json) | 5 套赛前开局分化与 25 局综合验证报告（**5/5 PASS**，`open_acc=99.5%`，`lowSafe=0.88`，TS 误差 `0.00e+00`） |
| [`releases/v13_3/SHA256SUMS.txt`](releases/v13_3/SHA256SUMS.txt) | 交付文件 SHA-256 校验清单 |
| [`docs/ai/PROJECT_HANDOFF.md`](docs/ai/PROJECT_HANDOFF.md) | 项目演进、验收记录与后续待办交接入口 |

### 单模型 5 套赛前开局（零接口改动）

仅需在开局前通过 `obs[160:192]` 写入对应预设任务编码（详见部署说明书），同一模型自动执行 5 条不同战术路线，且全开局在中后期均支持主动协同拆前哨与冲家：

| 预设名 | 核心战术定位 | 适用对手 |
| :--- | :--- | :--- |
| `central_control` | 稳健抢夺中央高地、控中换血、中后期顺手拆前哨并协同冲家 | 强队 / 淘汰赛默认 |
| `rush_outpost` | 12 s 落位己方半区 5–6 m 吊射位（80% 命中）强拆敌方前哨站破盾 | 需快速破盾局 |
| `defend_counter` | 满血守己方前哨站防反、保血保控图、抓敌前压破绽 | 敌强突 / 保守局 |
| `anti_heavy` | 穿中切入敌中央高地下方持续压制敌方重装机器人 | 敌重装核心阵容 |
| `blitz_base` | 穿狗洞 ~19 s 直插敌基地侧翼纯平地秒杀后场与未装炮管重装 | 中弱队 / 快攻炸鱼 |

---

## 核心架构特性

- **25 Hz 物理 / 2 Hz 决策分层仿真**：
  - 底层 25 Hz（`dt=0.04 s`）完整模拟 RMUC 2027 官方 3D CAD 地形、2.5D 视线遮挡、实测 9.0 m 弹道曲线（未开陀螺 `0.5~5.0 m` 静止 `96~98%`、小陀螺 `0.5~3.0 m` `60%/55%` 后线性衰减、远程静止中幅加成、`≥6.0 m` 再降 `3%`、哨兵 `3.0 m` 内打不到前哨、重装吊射降 `10%`、近距平射基地对齐 `96~98%`）、热量锁枪、虚弱态、浮动开符耗时、飞镖致盲、经济与复活/预买血机制。
  - 顶层 2 Hz（`decision_dt=0.5 s`）支持掉血/击杀/雷达指令事件中断，模型接口严格冻结为 `192 → 14`。
- **`27sentry_ws` 实车 2D 导航动力学与零顿挫过洞对齐**：
  - 移植实车弯道曲率与反向制动速度剖面、`PassageRoute` 狗洞中轴线引导（3 格 0.15 m 折叠车体裕量 + 强制横向入口对中 + 制动包络无过冲横向控制 + 无遮挡出口退洞）、反折返换路记忆、`68.7 ms` 传输延迟与 `tau_xy=[0.0999, 0.1937] s` 四全向驱动响应。
  - 全兵种碰撞体积与物理属性与 RMUC/RMUL 2027 制作规范对齐（含重装未装/已装 42 mm 炮管双状态与战亡车体复活前实体占位/挡弹）。
- **严格零泄漏与安全门禁**：
  - 断联状态下观测与执行层全掩码零真值泄漏；严禁 `≥20°` 陡坡、禁区与越阶/洞内开火；全量行为门禁 Gate 2 在 `2090` 与 `990000` 双种子集上均 **11/11 ALL PASS**。

---

## 仓库目录结构

```text
.
├── releases/v13_3/           # V13.3 正式交付单模型、双种子集 Gate 2 / 开局校准报告与 SHA256SUMS
├── releases/v13_2/           # V13.2 历史回滚基线归档
├── releases/v13_1/           # V13.1 历史回滚基线归档
├── docs/                     # 部署说明书（最新 V13.3）、规则调研与 docs/ai/PROJECT_HANDOFF.md
├── src/rmuc2027_sim/         # 核心仿真器 env.py、2.5D 地图、NPC、sentry27_nav、deploy_adapter、PPO
├── scripts/                  # 训练、5 开局 KL 校准、Gate 2 审计、HTML/MP4 回放渲染脚本
├── tests/                    # 297 项功能与规则回归单元测试
└── assets/rmuc2027/          # 场地语义配置（大型 CAD 网格与官方 PDF 规则手册不入库）
```

---

## 常用命令

### 1. 运行全量功能与规则回归测试（297 项）

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q -k "not test_real_arena_step_throughput_benchmark"
```

### 2. 校验交付模型哈希

```bash
sha256sum -c releases/v13_3/SHA256SUMS.txt
```

### 3. 运行 Gate 2 完整行为审计（10 局 + 强制 `seed=2095` 镜像）

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_v9_behavior_gate.py \
  --v13-1 --base-seed 2090 \
  --model releases/v13_3/sentry_policy_2027_v13_3_imca_openings.ts.pt \
  --episodes 10 \
  --out outputs/v13_3_gate2_check.json
```

### 4. 渲染交互式 HTML / 2x MP4 实战回放

```bash
PYTHONPATH=src .venv/bin/python scripts/render_v8_replay_html.py \
  --v13-1 --seed 2095 --preset blitz_base \
  --model releases/v13_3/sentry_policy_2027_v13_3_imca_openings.ts.pt \
  --opponent rush \
  --out outputs/replay_seed2095_blitz_base.html
```
