# RMUC 2027 V8 马拉松中期 4 路并行审计与后置修复清单

核对日期：2026-12-13（Asia/Shanghai）。项目：`/home/zwz666/rmuc2027_sentry_rl`。
状态：V8 `>=18h` 马拉松训练（`rmuc2027-v8-marathon-20261213.service`）运行中，**训练期间保持 `src/rmuc2027_sim/` 源码冻结不改**，所有核心引擎与适配器修复统一在 Stage 4 收官与独立验收后集中实施并回归。

## 1. 训练中途结论（无致命缺陷）

- **104 次已记录评估全部 `viol = 0`**，V8 核心真实物理、§5.4 金币买弹经济、堡垒储备弹、Option A 无通信屏蔽在当前 `MatchConfig.v8_realistic()` 固定配置下 **0 项中断级致命缺陷**。
- **Stage 3 → Stage 4 过渡预审通过**：运行中进程（PID `2000615`，提交 `21a592d`）已完整加载 `v8_s1_warm`、`v8_s1_scratch`、`v8_s2_bal`、`v8_s2_nc`、`v8_s3_r1`，Stage 4 在 Stage 3 子进程退出释放内存后于单进程执行，预计峰值内存仅 **~350–450 MiB**（无 OOM 风险），预计耗时 **7–20 分钟**。
- **Stage 4 内置评估方法学盲区（已由独立验收脚本 `scripts/eval_v8_independent_acceptance.py` 补齐）**：
  1. 仅评估蓝方单边（未测红方换边、`sign=-1` 与 `red_sentry_can_cross_steps` 地形非对称）；
  2. `frozen_list[-4:]` 截断同代对手池并引入 25% 自镜像偏置，且未纳入 `stage3_polish_r2_partial_pre_oom`（108.75 / `rnd_acc=84.6%` / `ctrl=+234.9`）；
  3. 仅评估 `.pt` 而未在闭环中验证 `.ts.pt` + `SentryPolicyAdapter`，且未开启域随机化/观测噪声，单线程 `threads=1` 端到端 `infer()` 延迟未测；
  4. 若 Stage 4 决赛选出非 `global_running_best` 候选，未同步更新 `champion_meta.json`。

## 2. Stage 4 收官后集中修复清单 — 部署与 Sim2Real 一致性（高优先）

目标文件：`src/rmuc2027_sim/deploy_adapter.py`、`src/rmuc2027_sim/semantic_queue.py`，配套新增 `tests/test_v8_deploy_parity.py`。

1. **`HARASS_ENEMY_MINER` 缺省与禁区重定向偏差（1.98–6.30 m）**（`deploy_adapter.py:357-362` vs `env.py:1553-1575`）：
   - 缺省或 `enemy_he_xy=None` 时改对齐至敌方 `resource_pickup`（而非 `enemy_outpost`）；
   - `enemy_he_xy` 落入禁区时先重定向至敌方 `resource_pickup` 并标记 `safety_shield_applied=True`。
2. **安全护盾与偏置叠加顺序对齐**（`deploy_adapter.py:378-386` vs `env.py:1591, 1626-1633`）：
   - 先对原始目标执行安全护盾，再清洗非有限值（`NaN/Inf -> 0.0`）并裁剪 `offset_norm` 至 `[-1, 1]`，叠加偏置后吸附可达点（含零偏置落入障碍物时的可达吸附），最后二次护盾；返回裁剪后的 `offset_norm`（含姿态动作统一保留该键）。
3. **V8 `with_central_obstacle_los_height(2.2)` 缺失**（`deploy_adapter.py:207-208`）：
   - 当 `config.enforce_central_obstacle_los_height=True` 且为 `ArenaMap25D` 时自动套用 `with_central_obstacle_los_height(...)`，避免实车/ROS2 视线查询穿透中央障碍。
4. **131 维 TorchScript 加载与 `semantic_schema` 校验**（`deploy_adapter.py:131-153, 214-248`）：
   - `torch.jit.load` 成功后禁止回落到 `torch.load(..., weights_only=True)`（避免误导报错）；支持 `obs_dim=None` 自动探测 `131/99`；
   - 加载 `.pt` 及导出 `.ts.pt`（写入 `_extra_files["semantic_schema.json"]`）时强制调用 `validate_semantic_schema`，并核验 `act_dim == NUM_ACTIONS`。
5. **无通信本地回退与 `context=None` 容错**（`deploy_adapter.py:356-367, 401-423`）：
   - 安全处理 `ctx[key] is None`；`infer_with_semantic_context` 在 `semantic_context is None` 时回退至 `DEFAULT_FALLBACK_CONTEXT`；提供与 `env.py:3488-3547` 一致的 Option A 断联观测屏蔽辅助函数。
6. **JSON 队列严格校验**（`semantic_queue.py:795-830`）：
   - 拒绝未知顶层键（防止 `"fall_back"` 等拼写错误静默失效）、校验 `queue_id` 类型与可选 `semantic_schema` / `evidence.key` 白名单。

## 3. V8.1 / V9 仿真规则与测试补强清单（收官后处理）

1. **跨配置非哨兵 A* 缓存键缺陷**（`env.py:1496-1520`）：`_rmuc_astar_bucket_cache` 键补入 `self.config.fix_non_sentry_navigation` 并加容量上限；清理死代码 `_ASTAR_CACHE`（`env.py:30`）及修复 `tests/test_navigation_regression.py:195` 的清缓存调用。
2. **远程买弹边界条件**（`env.py:2415-2476, 2743, 3030`）：6 s 读条期间受击打断、主动开火/过热脱战判定、进增益区与在途远程买弹去重。
3. **重装 4 级拼装可达性**（`env.py:2048`）：当前达 L3 即转 `MOUNTING_BARREL`，导致 L4（`+40G/10s` 与 50% 防御）常规对局不可达，V8.1/V9 明确策略后调整。
4. **断联轻微证据泄漏**（`semantic_queue.py:882`、`env.py:1758-1762`）：无通信时按本地视觉门控 `enemy_heavy.combat` 证据与 `PHASE_CHANGE` 中断。
5. **`tests/test_v8_physics.py` 补全**：补齐 17mm/42mm 队购弹上限、远程买弹阵亡不退款/受击阻塞、堡垒重装 42mm 储备弹消耗、无通信加噪零泄漏、红方断联对称性与真实 CAD 冷/热缓存确定性回归测试。

## 4. 已提前构建的独立后置工具链

以下独立脚本均未修改 `src/rmuc2027_sim/` 或 `train_v8_marathon.py`，待 Stage 4 结束后立即执行：
- `scripts/eval_v8_independent_acceptance.py`：低内存单进程（`<=450 MiB`）独立留出验收（`.pt` vs `.ts.pt` 数值+轨迹一致性、双视图缓存隔离、蓝红换边 Wilson 95% CI、DR+噪声、单线程 CPU 延迟分位数、经济/堡垒/吊射统计与 SHA-256 清单）。
- `scripts/render_v8_replay_html.py`：自包含 V8 交互式 HTML 语义回放页（内嵌真实 2.5D CAD 底图与完整经济/拼装/堡垒/基地开花/大符 HUD）。
- `scripts/render_v6_demo_video.py`（已升级）：修复基地摧毁判胜逻辑，支持 V8 神经对手与完整经济/基地开花 1080p MP4 渲染。
