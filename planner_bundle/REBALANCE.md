# 后段再平衡（只动后段）

本文只讲 Step 3 建完后段之后、「后段 cluster 冻结」之前，对**后段**做的再平衡；前段（Step 5 的
前段收紧）、公共带、回环裁剪都不在内。代码与主仓库一致（`p2pmoe/planner/tighten.py`、`mix.py`、
`exact.py`，编排在 `pipeline.py` 第 641–728 行）。

```
Step 3  逐条建后段（beam deploy_path，瓶颈池优先）
   │
   ├─ A. 两轮筛（文档 II.2，默认就有）      tighten.py
   │     ① 间隙检测（只诊断、记日志）
   │     ② 字典序收紧 tighten_lex：区间外两头都拆、区间内不动
   │        分组：按 task（默认）/ 按轮次 / 全体一组
   │
   ├─ B. 混编（--balance-mix，文档里没有）   mix.py 阶段 1、2
   │     ① 削峰  ② 拉平      —— 只在已被后段占用的节点之间重分
   │
   └─ C. 任务间拉平（--balance-mix-tasks）  mix.py 阶段 3（隐含 B）
         可从空闲池借最多 2 台
   ▼
后段 cluster 冻结 → 事实入口集 H → Step 4
```

---

## 1. 记号

* 一条后段 = 有序节点链 + 每台承载的层区间。**段时延** `delay_ms` = Σ 层计算（每台 ms/层 × 层数）
  \+ 段内相邻跳的 p50。sim64 里一跳单向 ~1.4–3ms，计算才是主项（vLLM：A30 0.35、RTX6000 2.0、
  T4 3.4 ms/层）。
* `spec`：每个 task 一份，规定层范围（L₀+1..L）和逐层显存（裁剪后的专家集 + KV）。不同 task
  显存不同（GLM：gsm8k 后段 ~37.8GB，mbpp / no_robots ~43–44GB）。
* `free`：当前没被任何段占用的节点。
* `Objective.score`：段的评分 = 时延 + μ·Σ(−log 可用率) + 0.2·抖动 + 租金 + 好节点项 + 端点项。
  sim64 里可用率都是 1、端点权重 0，所以评分 ≈ 时延。
* 两个放置器：
  * `deploy_path`（beam，`solver.py`）：默认用；池子里多是小卡时会漏解。
  * `exact_path`（`exact.py`）：给定节点池，枚举长度 ≤ ⌈驻留量 / 最大单机⌉ + hop_slack 的所有有序链，
    每条链 DP 切层，取评分最小者。**它从池里挑链，不一定用完池里的节点。**

---

## 2. A：两轮筛（tighten_lex）

### 2.1 分组

| 配置 | 组 | 每组目标区间 |
|---|---|---|
| 默认 | 每个 task 一组 | 组内中位 ± β |
| `--balance-by-round`（单前段自动开） | 第 k 组 = 各 task 的第 k 条 | 同上；组内各段用各自 task 的 spec 重建 |
| `--balance-global` | 全部后段一组 | 同上 |

组按顺序处理，前一组收紧后的 `free` 传给下一组。

### 2.2 间隙检测（`detect_gap_robust`）

排序后找最大相邻间隙 g\*；同时满足 ① g\*/中位 > θ₁（0.35）② 尾均值 > 主体均值 + k·主体标准差（k=1.5）
才判定为「慢尾」。**当前实现只调用 `blame_slow_tail` 记诊断日志**（哪一跳 / 哪台节点拖慢），
不剔除、不单独抢救 —— 慢尾照样进下面的收紧。文档 II.2.1 要求的「消跳抢救 / 剔除并上报缺口」没做。

### 2.3 目标区间（`band_from_median`）

`[a, b] = [m − m(β−1), m + m(β−1)]`，m = 组内段时延中位。`task_deploy` 固定 β = 1.3 → 中位 ±30%（`PlannerConfig` 默认 1.25）。

> 文档前后不一致：II.2.2 正文说「以中位为中心、按 β 定宽」，算例 C.2 用的却是 `[T_low, β·T_low]`
> （[41.5, 51.9]）。代码取前者。

### 2.4 算法

```
prev = (D_max, D_Σ)            # D = 各段到区间的距离；区间内为 0
for step in 1..8:                                  # tighten_max_steps
    fast = {段时延 < a};  slow = {段时延 > b}
    if 两者都空: break
    pool = free ∪ nodes(fast ∪ slow)              # 区间内的段不动（局部性）
    # 先富后贫：fast 按「占好节点（最大显存档）数」降序先重建
    for i in fast:  new[i] = 放置(spec_i, pool, 目标=|时延 − a| + γ·好节点数)
    # 慢者纯求快
    for i in slow（按时延降序）: new[i] = 放置(spec_i, pool, 目标=时延)
        # 放置失败：原段节点还都在 pool 里就退回原段，否则整轮作废
    cand_key = (D_max, D_Σ)(新段集)
    if cand_key ≤_lex prev: 提交；free = pool 剩余；改进 < 0.5ms 则停
    else: 回退并**停止**（不再试下一轮）
```

放置器：默认 beam；`--tighten-exact` 或单前段时用 `exact_path`。

性质（文档 III.4）：字典序单调（最坏偏离不增）、最多 8 轮、只碰区间外的段和空闲节点。

### 2.5 为什么在异构算力下拉不平

* 多数后段是 A30 双机（vLLM ~17ms）→ 中位 ~17ms → 区间 ~11.9–22.1ms，**A30 段都在区间内，不拆**。
* 区间外的慢段（含 RTX6000 / T4，~50–130ms）重建时，pool = 空闲节点 + 慢段自己的节点，里面没有 A30 → 拉不回来。
* 文档里「过快者拆掉、交出大卡」的杠杆，前提是快段在区间**下方**；以中位为中心时快段恰好是多数，成了中位本身。
* 第一次回退就整体停止。
* 换分组也没用：

| vLLM 多前段，20 拓扑中位 | 全体后段极差 | 每 token 中位 / 最慢 |
|---|---|---|
| 按 task 收紧（默认） | 447% | 33.3 / 134ms |
| `--balance-global` | 448% | 32.7 / 144ms |

---

## 3. B：混编 `rebalance_mix` 阶段 1–2

### 3.1 范围

* 输入：两轮筛之后的**全部**后段（不分 task），每条带自己的 spec。
* 阶段 1–2 只在这些段**已占用的节点**之间重分；空闲节点不碰（留给 Step 4–5 的前段）。
* 评分用 `Objective(mu, jitter)`：不含租金、端点项。
* 重分出来的链没用上的节点，由 pipeline 统一放回 `free`：
  `free = (info.free ∪ 原后段节点) − 新后段节点`。

### 3.2 基本操作：一对重分 `resplit(i, j, cap, extra, score)`

```
pool = nodes(i) ∪ nodes(j) ∪ extra                 # 通常 4–6 台
for 每个非平凡二分 (S_i, S_j) of pool:              # 2^|pool| − 2 个
    if Σ可用显存(S_i) < 段 i 驻留  or  Σ(S_j) < 段 j 驻留: 跳过
    a = exact_path(spec_i, S_i);  b = exact_path(spec_j, S_j)    # 带缓存 (spec, 子集)
    if a 或 b 无解: 跳过
    hi, lo = max/min(a, b 的时延)
    键：
      cap=None（削峰）       → (hi, hi+lo)            最小化两者中较慢的
      cap=T（拉平）          → hi ≤ T 时 (hi−lo, hi)   最小化差值
      score 给定（任务间）    → hi ≤ cap 时 score(a,b)
取键最小的 (a, b)
```

一对重分是**精确**的（在这两条段的节点并集上）；但整体是两两贪心。

### 3.3 阶段 1：削峰

```
repeat（最多 8n 轮）:
    按时延排序
    for s 从最慢往下:
        for f 从最快往上，且 f 比 s 快 > eps(0.3ms):
            got = resplit(s, f, cap=None)
            if got 的 hi < s 的时延 − eps:  采纳（替换 s、f）；重新开始
    一轮没有采纳 → 结束
T = 全体最慢
```

采纳条件保证**全体最慢值只降不升**。

### 3.4 阶段 2：拉平

```
repeat（最多 8n 轮）:
    for s 从最慢往下:
        for f 从最快往上，gap = s − f > eps:
            got = resplit(s, f, cap=T)
            if got 的 (hi − lo) < gap − eps:  采纳；重新开始
```

两者都不超过 T、且这一对的差变小就采纳。快段因此分到慢卡的层、变慢 —— 这是混编的代价
（单条通道吞吐下降）。

### 3.5 物理上限（vLLM）

GLM 后段 ~43GB，一台 A30 可用 ~22.3GB → 只放半条。链上只要有 RTX6000，就至少 ~20 层 × 2.0ms
≈ 50ms。所以混编后仍是两档：A30 双机 ~17ms、A30 + RTX6000 ~51ms；再往中间拉只会把 17ms 段变
51ms，最慢值不降，阶段 2 的 cap=T 会拒绝。

---

## 4. C：任务间拉平（阶段 3，`--balance-mix-tasks`）

动机：阶段 1–2 只看单条链，vLLM 下慢链全落到 gsm8k —— 只有 gsm8k 的半条后段（~18.9GB）放得进
一台 RTX6000（可用 ~20.6GB），mbpp / no_robots 的半条（~21.6–22GB）放不进，「A30 + RTX6000」只可能给 gsm8k。

```
T3 = T × (1 + slack)                          # slack = 0.15（--mix-slack）
reserve = ⌈(1+κ_over)·N_B⌉ + n_standby + 2    # 空闲节点至少留给前段
repeat（最多 8n 轮）:
    m_u = 各 task 后段平均时延；cur = max m − min m
    hi_u = 均值最高的 task
    for lo_u 按均值升序（≠ hi_u）:
      for s ∈ hi_u 的段（时延降序）:
        for f ∈ lo_u 的段（时延升序，且比 s 快 > eps）:
            extra = 空闲池里最快的 min(2, |free| − reserve) 台（按 ms/层，再按显存大）
            got = resplit(s, f, cap=T3, extra, score=(换上后的 task 均值极差, hi))
            if 新极差 < cur − eps: 采纳；更新 free（借走的扣掉、腾出的放回）；重新开始
```

典型结果：mbpp / no_robots 组成 A30 + 两段 RTX6000 的三机链，gsm8k 换回 A30 双机。

---

## 5. 实验结果（sim64，20 个 64 节点拓扑，GLM-4.7-Flash，多前段）

| 20 拓扑中位 | 后段最慢 | 全体后段极差 | 每 token 中位 / 最慢 | 各任务后段均值差 |
|---|---|---|---|---|
| vLLM，默认（按 task 收紧） | 92.9ms | 447% | 33.3 / 134ms | 33.7ms |
| vLLM，`--balance-global` | — | 448% | 32.7 / 144ms | — |
| vLLM，+ 混编 | 50.9ms | 183% | 34.7 / 109ms | 27.2ms |
| vLLM，+ 混编 + 任务间拉平 | 56.9ms | — | 35.8 / 107ms | 3.0ms |
| 理论值，默认 | 22.8ms | 35% | 26.2 / 69ms | 2.6ms |
| 理论值，+ 混编 | 19.1ms | 10% | 26.6 / 73ms | 1.1ms |
| 理论值，+ 混编 + 任务间拉平 | — | — | — | 0.3ms |

vLLM 慢段（>30ms）分布 gsm8k / mbpp / no_robots：默认 58/91 · 0/83 · 1/75；混编 79/91 · 1/82 · 1/75；
任务间拉平 37/91 · 23/83 · 21/75。每 token 中位按 task：66.5/31.9/32.1 → 65.0/33.0/33.1 → 38.0/35.3/36.5ms。

通道间 TPOT 的 CV（vLLM，规划器估计）：默认 0.60，混编 0.35，混编 + 任务间拉平 0.37；
事后去掉 >30ms 的后段 → 0.03（吞吐 −19%）。

单前段 + 三机形态 + 混编（`--single-front --form-extra-nodes 1 --balance-mix`）：vLLM 每 token
中位 / 最慢 83.0 / 113ms，纯慢卡链 214 → 51，CV 0.14。

耗时：任务间拉平 vLLM ~30s/份；单前段 + 三机 + 混编 40–120s/份。

---

## 5b. 对照组：真集群 15 台，后段不做再平衡（`--no-back-rebalance`）

GLM-4.7-Flash vLLM 实测，对照 `glm47flash/plan_glm47_vllm_1f.json` / `_ff.json`（仓库主目录，REPRODUCE §5.31）：

| | 1f 再平衡 | 1f 对照 | ff（再平衡 = 对照，逐字节相同） |
|---|---|---|---|
| 第 2 组后段 | mbpp1 N08+N10+N09 36.5、gsm8k1 N12+N01 61.6 | mbpp1 N08+N09 28.3、gsm8k1 N01+N12 63.2 | mbpp1 61.1、gsm8k1 59.8 |
| 每 token 均值 / CV / 最慢 | 36.0 / 0.37 / 61.6 | 34.8 / 0.41 / 63.2 | 34.9 / 0.60 / 61.1 |
| 吞吐 Σ1000/t50 | 153 | 161 | 201 |
| 节点 | 12 | 11 | 12 |

1f 第 2 组只有两条（15.8 / 54.0ms），中位 34.9 → 区间 [24.4, 45.4]，两条都在区间外：快的 mbpp1 按「贴近下沿」重建，
被故意塞进一台 RTX6000 放 1 层（+8.1ms），换 gsm8k1 快 1.7ms。ff 两组都在区间内，0 轮提交。
这正是 §2.5 / §6.8 的问题：区间以中位为中心时，收紧要么不动，要么靠把快段变慢来「拉齐」。

## 6. 已知局限 / 可讨论的点

1. **两两贪心**：每次只动两条段，首次改进就采纳（first-improvement），结果依赖遍历顺序；不能做三条以上的
   联合交换（例：拿两条 A30 段的四台 A30 去救三条慢段）。
2. **评分与验收不一致**：`exact_path` 按 `Objective.score` 选链，`resplit` 按时延验收；sim64 里两者几乎相同，
   有可用率 / 抖动差异时会分叉。
3. **不看接口**：重分会换掉后段的 head / tail，直接改变 Step 4 的入口集 H 和回环；混编里不算端点项。
4. **阶段 1–2 不用空闲节点**：空闲的 RTX6000 / T4 只在阶段 3 里最多借 2 台；三机形态（`--form-extra-nodes`）
   是另一条路。
5. **目标只有 max 和 pair gap**：没有显式权衡吞吐（快段变慢就是吞吐损失）；两档结构下更合理的目标可能是
   「分档后档内均匀」或「最慢 ≤ 上限时最大化通道数」。
6. **两轮筛与混编职责重叠**：tighten_lex 在异构算力下基本不起作用，混编实际上替代了它；可考虑合并成一个
   全局步骤（例：按各卡每层速度做层份额的整数规划 / 匹配，目标 = min max 时延 + λ·吞吐）。
7. **间隙检测只诊断**：文档 II.2.1 的「消跳抢救 / 剔除」没做。
8. **目标区间以中位为中心**：快段是多数时永远在区间内；改成以下界或「最慢可达值」为锚，tighten_lex 才会去拆快段。
9. **任务间拉平只看均值**：没有看各 task 内部的分布，也没有按 λ_u 加权。

---

## 7. 参数与命令

| 参数 | 默认 | 位置 |
|---|---|---|
| `beta` | task_deploy 固定 1.3（区间 = 中位 ±30%）；`PlannerConfig` 默认 1.25 | `PlannerConfig` |
| `back_rebalance` | 开；`--no-back-rebalance` 关掉 A、B、C 全部（对照组） | `pipeline.py` |
| `gap_theta1` / `gap_k` | 0.35 / 1.5 | 间隙检测 |
| `tighten_max_steps` / `tighten_eps_ms` | 8 / 0.5ms | tighten_lex |
| `good_gamma_ms` | 25（收紧时快段的好节点罚） | tighten_lex |
| `tighten_exact` | 关（单前段自动开） | 重建用 exact_path |
| `balance_by_round` / `balance_global` | 关 | 分组 |
| `balance_mix` | 关 | 阶段 1–2 |
| `balance_mix_tasks` / `mix_slack` | 关 / 0.15 | 阶段 3 |
| `eps_ms`（mix 内部） | 0.3ms | 采纳阈值 |
| `max_rounds`（mix 内部） | 8n | 每阶段上限 |
| `max_hops_slack` | 1 | 链长上限 = 最少台数 + 1 |

```bash
# 在 planner_bundle 根目录
PYTHONDONTWRITEBYTECODE=1 python3 examples/task_deploy.py ...（见 run_example.sh 的参数）--balance-mix
#   --balance-mix-tasks [--mix-slack 0.15]   任务间拉平
#   --balance-global / --balance-by-round    两轮筛分组
#   --tighten-exact                          收紧用精确放置
```

测试：`tests/test_sim_topo.py` 的 `test_balance_mix_pulls_all_backs_together_on_topo12`（topo12 上混编后条数不变、最慢不升、极差缩到原来一半以下）与 `test_balance_mix_tasks_spreads_slow_chains_across_tasks`（任务间均值差缩到混编的一半以下）。
