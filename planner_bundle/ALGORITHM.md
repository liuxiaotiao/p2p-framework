# 算法说明

## 1. 问题

一个 MoE 模型（例：GLM-4.7-Flash，47 层，第 1 层 dense，其余 64 专家 top-4）切成两段，分布到一批异构 GPU
节点（A30 / RTX6000 / T4）上服务：

* **前段**：第 1 … L₀ 层，**所有任务共用**，装全部专家（`--front-full`）或各任务驻留集的并集。前段出口
  顺带做任务识别（看第 2–3 层的路由统计）。
* **后段**：第 L₀+1 … L 层，**按任务**建（gsm8k / mbpp / no_robots…），只装该任务常用的专家
  （每层覆盖 90% 激活量的最少专家集），所以比完整模型小很多。
* **通道** = 一条前段 + 一条后段。一段可以跨几台节点（链），每台放一段连续的层；**一台节点只属于一条段**。
* 在线流程：请求**盲绑**任意空闲前段 → 前段出口识别任务 → 派给该任务任意空闲后段 →
  每生成一个 token：前段计算 → 前段尾 → 后段头（正向一跳）→ 后段计算 → 后段尾 → 前段头（回环一跳）。

每 token 时延 `t50(f, b) = T_front(f) + w(f.tail → b.head) + T_back(b) + d_loop(b.tail → f.head)`，
`T_seg = Σ 每台层数 × 该台 ms/层 + 段内各跳`。

目标（多前段模式）：**在显存约束下建尽量多的通道，且同一任务的任意「前段 × 后段」组合 t50 接近**
（这样盲绑不吃亏，「零后悔、任意组合」）。终审口径：每个任务内 t50 的极差 ÷ 全体中位 ≤ η。

## 2. 输入（`examples/task_deploy.py` 第 1–3 节）

| 输入 | 来源 | 用途 |
|---|---|---|
| 模型结构 | `glm47flash/config.json` → `hf_config.model_spec_from_hf` | 每层权重、专家大小、KV 口径、dense 层 |
| 驻留集 | `glm47flash/glm47_expert_sets_90_union.json`（或从激活 CSV 按覆盖率取） | 后段每层装哪些专家 → 每层 GB |
| 激活画像 | `task_glm47/*_expert_activation.csv` | p(L₀)（前 L₀ 层能否识别任务）、实际覆盖率 |
| 拓扑 | `--topo`（默认 `<data>/topo_fabric_mbps.json`）→ `from_data.load_topology` | 节点型号/显存；每对单向 p50 = 传播时延 + hidden 载荷/带宽 |
| 逐层耗时 | `--layer-times`（vLLM 实测）或 `--theory-times`（compute_capacity 反比） | 每台 ms/层；`--topo` 时按 **GPU 型号**套 |
| 显存 | `--measured-mem` | 每台可用 = (整卡 − 固定开销 − 激活 − 余量 − KV 预留) ÷ 分配开销比 |

## 3. 原语：放一条段（`solver.py`、`exact.py`、`types.py`）

* `SegmentSpec`：层区间、每层 GB、KV、首尾额外（词嵌入 / 输出头）、头尾节点约束。
* `Objective.score` =
  `计算 + 段内跳` （或求靠近目标时 `|delay − target|`）
  `+ μ·Σ(−log 可用率)` （μ=40；所有节点可用率 0.95 时每多一台 ≈ +2ms，偏好少节点）
  `+ 0.2·抖动 + ν·占用租金节点数 + γ·占用好节点数 + w_end·(入口接入代价 + 出口回环代价)`。
* `deploy_path`（beam，默认）：逐台扩展节点链，每步保留 12 个半成品（前段 16），候选按 `prune_topk=10`
  预剪；链长 ≤ `hops_min + max_hops_slack(=1)`。**会漏解**：剩下多是小卡、或出口受限时返回 None。
* `exact_path`（精确）：枚举所有长度 ≤ 上限的有序节点链，逐链 DP 切层（显存约束下计算最小），
  同一目标函数取最小。池子小时几秒内。
* `rebalance_splits`：链不变、时延不变，重切层让最紧那台剩得最多（`--balance-memory`）。

## 4. 主流程：多前段（默认，`pipeline._plan_once`）

| 步 | 做什么 | 关键代码 |
|---|---|---|
| L₀ | 选前段切点（GLM 固定 `--l0 3`：dense + 2 个 MoE 层，选择器要第 2–3 层） | `memory.choose_l0` |
| Step 1 | **估条数**：节点按型号分档；枚举每种段的「形态」（用哪几档各几台），**只保留最少台数的形态**（`--form-extra-nodes` 可放宽）；整数配平 DFS 求真能建出的条数 `N_slots`（显存上界 `N_max` 只作参考） | `capacity.estimate_capacity_by_tier`、`_exact_slot_packing` |
| Step 2 | `N_work = ⌊θ·N_slots⌋`；按任务权重 λ 最大余数法分配额；公平比；影子租金（给前段预留节点，单前段模式） | `pipeline` 396–460、`largest_remainder` |
| Step 3 | **建后段**：按「公平比最低的池先建」逐池建满配额（单前段 / `--build-interleave` 时按轮次交错）；每条从当前空闲池 `deploy_path`（`--exact-fallback`：beam 建不出时用 `exact_path` 再试）；跳数质量下限 | `pipeline` 462–640 |
| Step 3·收紧 | 每个任务一组：目标区间 = 组内中位 × (1 ± (β−1))，β=1.3；**区间外**的段（偏快和偏慢）拆掉，连同空闲节点重建；按 (最坏偏离, 偏离和) 字典序验收，变差整轮回退；先做间隙检测给慢尾诊断 | `tighten.tighten_lex`、`band_from_median` |
| （可选）混编 | 见 §6 | `mix.rebalance_mix` |
| 冻结 | 后段定死，入口集 H = 各后段的头节点 | |
| Step 4 | **公共中值域**：候选出口 = 能装下前段的空闲节点；每个出口到所有入口的单向时延区间 [lo, hi]；找宽 W 的窗，使完全落在窗里的出口最多（人口）。W 取满足「人口 ≥ 后段条数 + 备胎」的最小值，且 W ≤ η·中位 T、窗右端 ≤ w_cap。人口不够 → 反馈：4→3 剔除异类入口（重建那条后段换入口）、4→2 降一条通道；都用尽则失败 | `common_band.*`、`pipeline` 836–990 |
| Step 5 | **建前段，故意超建** κ_over=30%，出口必须在 Q_F^out 里；前段之间也收紧一次 | `pipeline` 992–1035 |
| Step 6 | **回环裁剪**：每条前段的 D(f) = 各后段出口回到它的 p50 中位；过抖动闸；升序取与后段同样多（+备胎）的条数，其余成备胎 | `loop_trim.*` |
| 终审 | 前段 × 后段全网格，`t50` 如 §1；每任务极差 ÷ 全体中位 ≤ η → 通过；**不通过只报告，方案照常输出** | `pipeline._audit` |
| 显存均衡 / 清单 | 重切层留 KV 空间；写部署清单（每台的层与专家、组合矩阵） | `exact.rebalance_splits`、`manifest.build_manifest` |

## 5. 另外两种模式

* **单前段**（`--single-front`）：只建一条前段放一台，所有通道共用（`slots = 后段条数`）。Step 3 按轮次交错建、
  按轮次分组收紧（第 k 组 = 各任务的第 k 条），收紧用精确放置；不做 Step 4–6；最后从剩下节点里按同一
  目标函数（端点项 = 到所有后段的正向与回环平均）挑前段。若后段把节点用光，硬保留影子租金那台重跑一次。
* **前段优先**（`--front-first`，隐含单前段）：先按计算挑最快的节点当前段；再每轮为每个任务挑离前段最近的
  空闲节点做首节点，从首节点精确建链（目标含链尾 → 前段的回环）；之后同样按轮次收紧。

## 6. 本轮新增（未进主仓库提交）

| 选项 | 位置 | 作用 |
|---|---|---|
| `--topo` | `task_deploy` | 换拓扑；实测表按 GPU 型号套（`by_gpu_type`） |
| `--exact-fallback` | `pipeline` Step 3 / Step 5 | beam 建不出时用 `exact_path` 再试（默认关） |
| `--balance-global` | `pipeline` 收紧 | 全部后段一组收紧（实测无效果，原因见 ISSUES §3） |
| `--balance-mix` | `mix.py` | 只在后段已占节点之间：①削峰（最慢 × 较快合并池、精确二分，较慢的变快就采纳）②拉平（不超过全体最慢，逐对缩小差值）。A30 会被拆出来与慢卡混编 |
| `--balance-mix-tasks` / `--mix-slack` | `mix.py` 第 3 步 | 任务间拉平：平均最慢的任务的慢链 × 最快任务的快链，再借最多 2 台空闲节点重分；单条不超过最慢 × (1+slack) |
| `--form-extra-nodes` | `capacity.enumerate_forms` | Step 1 也算多 k 台的形态（三机后段），慢卡才会被用来多建通道；配平 DFS 加了记忆化 |

另：原仓库的手写方案（Petals 转换）已支持各链 L₀ 不同，协调器派发时只配「后段起点 = 前段末层 + 1」的组合
（`deploy/manual.py`、`runtime/coordinator.py`，不在本快照里）。

## 7. 参数（`task_deploy` 实际用的值；括号里是 `PlannerConfig` 的默认）

| 参数 | 值 | 含义 |
|---|---|---|
| θ `--theta` | 1.0 (0.8) | 条数折扣 |
| η `--eta` | 0.15 (0.12)；sim64 用 0.5 | 终审与 Step 4 的均匀性阈值 |
| β | 1.3 (1.25) | 收紧区间 = 中位 ± (β−1) |
| κ_over | 0.3 | Step 5 前段超建比例 |
| n_standby | 0 (1) | 目标备胎前段数 |
| w_cap `--w-cap` / ρ_w | ρ_w × 典型跳（1.5×）；sim64 用 12ms | 出口带右端上限 |
| J_cap | 25ms | 抖动闸 |
| μ / jitter_w / ν / γ | 40 / 0.2 / 15 / 25 | 目标函数权重 |
| endpoint_w | 1.0；我们的方案都用 `--endpoint-w 0` | 端点项权重 |
| beam_width / 前段 / prune_topk | 12 / 16 / 10 | beam |
| max_hops_slack | 1 | 链长上限 = 最少台数 + 1 |
| k_probe / k_audit / k_gate | 8 / 16 / 32 | 每对采样次数（合成拓扑是确定值，无抖动） |
