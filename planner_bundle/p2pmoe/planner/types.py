"""核心数据结构 —— 对应方案文档第〇部分（记号与术语）与 I.2（形式化）。

单位约定
--------
* 延迟：毫秒 (ms)
* 内存：十进制 GB (1e9 字节)。附录 C 的算例即按此口径，例如
  ctx=4096 时每层 KV = 4096 × 2 × 4096 × 2 B = 67.1 MB = 0.067 GB。
* 配对代价：一律为 k 次采样的分位数量 (p50 / p95)，见第〇部分「分位数记号」。

段 (Segment) 的定义见第〇部分：承载连续层区间的有序节点链，允许单节点成段
(s_min = 1)。段有入口 head(π) 与出口 tail(π)；单节点段两者同一。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

if TYPE_CHECKING:  # 只用于标注，避免与 experts.py 形成顶层循环依赖
    from .experts import ExpertPlacement

__all__ = [
    "Node",
    "ModelSpec",
    "TaskProfile",
    "SegmentSpec",
    "Segment",
    "Objective",
    "PlannerConfig",
]


# --------------------------------------------------------------------------- #
# 节点与模型
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Node:
    """一台分散 GPU 节点。

    分散环境下节点之间没有机房/共享上联的结构，唯一的结构性差异来自
    (a) 内存档位 M_v，(b) 接入质量（由 NetworkOracle 实测体现），
    (c) 可用率 r_v（churn 频繁，进求解器评分一等项，见 II.1）。
    """

    id: str
    tier: str
    mem_gb: float
    ms_per_layer: float
    """每层每 token 的计算耗时。等价于算力 H_v 的倒数形式；
    注意 c_l = attention + top-k 专家 FFN 与 task 无关（I.1.1 关键澄清）。"""
    reserve_gb: float = 1.0
    avail: float = 0.99
    """r_v，可用率。churn 越频繁越低。"""

    @property
    def usable_gb(self) -> float:
        """M_v − 预留。所有内存判据都以此为准（I.2.2）。"""
        return self.mem_gb - self.reserve_gb


@dataclass(frozen=True)
class ModelSpec:
    """MoE 模型的静态形状。"""

    n_layers: int
    d_model: int
    n_experts: int
    top_k: int
    base_gb_per_layer: float
    """每层非专家部分（attention + norm + router）的权重量。"""
    expert_gb: float
    """单个专家的权重量。"""
    ctx_max: int
    kv_bytes_per_elem: int = 2
    """fp16 = 2 bytes。KV 存 K/V 各一份，公式里另有一个 ×2。"""
    kv_dim: int | None = None
    """K/V 投影的输出维度。None 表示等于 d_model（多头注意力 MHA）。

    **真实模型几乎都用 GQA，这一项不能省。** 文档 I.2.2 的公式
    kv = |S| × ctx × 2 × d_model × 2 bytes 隐含了 MHA（KV 维 = d_model）。
    Qwen3-30B-A3B 是 4 个 KV 头 × head_dim 128 = 512，而 d_model 是 2048 ——
    按 d_model 算会把 KV 高估 4 倍，直接影响可行性判断与跳数下界。
    """

    embed_gb: float = 0.0
    """词嵌入表的大小，前段 head 那台要多装它。默认 0 = 旧口径（不计）；
    `task_deploy --measured-mem` 时按 vocab × d_model × dtype 填上。"""
    lm_head_gb: float = 0.0
    """输出头 + 最终 norm，后段 tail 那台要多装它。默认 0 = 旧口径（不计）。"""
    dense_layer_gb: tuple[tuple[int, float], ...] = ()
    """没有路由专家的层：((层号 1-based, 这一层的权重 GB), …)。GLM-4.7-Flash 的第 1 层是普通
    SwiGLU（checkpoint 第 0 层，`first_k_dense_replace=1`）。这些层的权重与驻留专家数无关，
    `layer_gb` 直接返回这里的值。默认空 = 每层都是 MoE（Qwen 系），行为不变。"""

    @property
    def dense_layers(self) -> frozenset[int]:
        return frozenset(l for l, _ in self.dense_layer_gb)

    def layer_gb(self, layer: int, n_resident_experts: int) -> float:
        """第 layer 层（1-based）驻留 n 个专家时的权重量；dense 层与 n 无关。"""
        for l, gb in self.dense_layer_gb:
            if l == layer:
                return gb
        return self.weight_gb_per_layer(n_resident_experts)

    @property
    def kv_gb_per_layer(self) -> float:
        """kv(S, ctx) / |S| —— 每层的 KV 上限占用（I.2.2，按 GQA 修正）。"""
        d = self.kv_dim if self.kv_dim else self.d_model
        return self.ctx_max * 2 * d * self.kv_bytes_per_elem / 1e9

    def kv_gb(self, n_layers: int) -> float:
        return n_layers * self.kv_gb_per_layer

    def weight_gb_per_layer(self, n_resident_experts: int) -> float:
        """驻留 n 个专家时每层的权重量。

        n 对前段取全 task 并集，对后段取 task 专用集 n_{u,l}。
        """
        return self.base_gb_per_layer + n_resident_experts * self.expert_gb


@dataclass(frozen=True)
class TaskProfile:
    """一类 task 的画像。

    唯一给定的流量信息是占比 λ_u —— 不给到达率、不给平均占用时长
    （I.1.1、II.7 开头）。
    """

    name: str
    lam: float
    experts_per_layer: int | Sequence[int]
    """n_{u,l}，**基数**。给标量表示逐层同质；给序列表示逐层异构（索引 0 对应 layer 1）。

    只给基数足够算内存，但不足以做可检性（III.7.3）、池合并（III.7.4）、
    前段并集与在线 miss 检出 —— 那些需要 placement 里的专家**身份**。
    """
    placement: "ExpertPlacement | None" = None
    """逐层驻留专家集（身份）。给了它，experts_per_layer 就只是缓存，一切以它为准。"""

    def n_experts_at(self, layer: int) -> int:
        if self.placement is not None:
            return self.placement.size_at(layer)
        if isinstance(self.experts_per_layer, int):
            return self.experts_per_layer
        return self.experts_per_layer[layer - 1]

    def experts_at(self, layer: int) -> frozenset[int]:
        """该层要驻留哪些专家（身份）。没有 placement 时抛错 —— 与其返回一个
        编出来的集合，不如让调用方知道这份画像里没有身份信息。"""
        if self.placement is None:
            raise ValueError(
                f"task {self.name} 只有专家基数没有身份；"
                f"请用 experts.build_placement() 从回放画像构造 placement"
            )
        return self.placement.at(layer)

    def resident_experts(self, lo: int, hi: int) -> int:
        """层区间 [lo, hi] 上的平均驻留专家数（用于粗估）。"""
        vals = [self.n_experts_at(l) for l in range(lo, hi + 1)]
        return sum(vals) / len(vals) if vals else 0.0


# --------------------------------------------------------------------------- #
# 段的规格与结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentSpec:
    """deploy_path 的输入规格。前后段共用求解器，差异全部收进本结构（II.1 表）。"""

    kind: str
    """"front" | "back" """
    task: str | None
    layer_lo: int
    layer_hi: int
    gb_per_layer: Callable[[int], float]
    """逐层权重形状 mem_F(l) 或 mem_u(l)。"""
    kv_gb_per_layer: float
    ms_per_layer_scale: float = 1.0
    tail_allowed: frozenset[str] | None = None
    """Q_F^out。None 表示不设资格约束（后段主线，Step 3 自由构造）。"""
    head_allowed: frozenset[str] | None = None
    """Q_F^in 主线不设约束，改由回环裁剪择优（II.4 Step 6）。"""
    head_extra_gb: float = 0.0
    """承载本段第一层的那台额外要装的（前段：词嵌入）。"""
    tail_extra_gb: float = 0.0
    """承载本段最后一层的那台额外要装的（后段：输出头 + 最终 norm）。"""
    max_nodes: int | None = None
    """本段最多用几台节点。None = 只受链长上限（hop_slack）约束；前段设 1 即「前段必须单节点」
    （PlannerConfig.front_max_nodes / task_deploy --front-max-nodes）。"""

    @property
    def n_layers(self) -> int:
        return self.layer_hi - self.layer_lo + 1

    def resident_gb(self, lo: int, hi: int) -> float:
        """层区间 [lo, hi] 在一个节点上的总驻留量（权重 + KV）。

        KV 显式入判据 —— 16GB 档节点上 KV 常与权重同量级，遗漏会使可行性
        判断系统性偏乐观（I.2.2）。
        """
        w = sum(self.gb_per_layer(l) for l in range(lo, hi + 1))
        if lo == self.layer_lo:
            w += self.head_extra_gb
        if hi == self.layer_hi:
            w += self.tail_extra_gb
        return w + (hi - lo + 1) * self.kv_gb_per_layer

    def total_gb(self) -> float:
        return self.resident_gb(self.layer_lo, self.layer_hi)

    def tail_ok(self, node_id: str) -> bool:
        return self.tail_allowed is None or node_id in self.tail_allowed

    def head_ok(self, node_id: str) -> bool:
        return self.head_allowed is None or node_id in self.head_allowed


@dataclass(frozen=True)
class Segment:
    """一条建成的段。"""

    kind: str
    task: str | None
    nodes: tuple[str, ...]
    splits: tuple[tuple[int, int], ...]
    """与 nodes 一一对应的层区间 (lo, hi)，闭区间、1-based。"""
    compute_ms: float
    hop_ms: float
    """段内跳的 p50 代价之和。单节点段为 0。"""
    jitter_ms: float = 0.0
    """段内跳的 (p95 − p50) 之和，仅用于诊断。"""

    @property
    def delay_ms(self) -> float:
        """T_π = Σ_层 c_l/H_v + Σ_相邻跳 h(v,v′)  （I.2.1）"""
        return self.compute_ms + self.hop_ms

    @property
    def hops(self) -> int:
        """hops(π) = |nodes(π)| − 1（第〇部分）。"""
        return len(self.nodes) - 1

    @property
    def head(self) -> str:
        return self.nodes[0]

    @property
    def tail(self) -> str:
        return self.nodes[-1]

    def label(self) -> str:
        who = self.task or "F"
        return f"{who}[{'+'.join(self.nodes)}]"


# --------------------------------------------------------------------------- #
# 求解目标与全局配置
# --------------------------------------------------------------------------- #
@dataclass
class Objective:
    """beam 求解器的评分函数（II.1 表「评分」行）。

    主项在两种模式间切换：
    * target_ms is None  → 纯求快（Step 3/5 的初建、以及 tighten 的「拆慢者」）
    * target_ms 给定     → 求靠近目标（tighten 的「拆快者」，见 II.2.2）

    stability 项 μ·Σ(−log r_v) 在分散环境下升为一等（II.1 三点差异之三）：
    churn 频繁时，可用率低的节点即使快也不值。
    """

    mu_ms: float = 40.0
    """稳定性权重。量纲是「每 nat 不可用率折算多少 ms」，默认取一跳量级。"""
    jitter_w: float = 0.2
    """抖动软罚系数（硬屏蔽由 J_cap 在测量层完成）。"""
    rent_nu_ms: float = 0.0
    """影子租金 ν：后段占用前段高潜节点 R_F 的每节点罚（II.4「影子租金」）。"""
    rent_nodes: frozenset[str] = frozenset()
    good_gamma_ms: float = 0.0
    """γ：tighten 拆快者时，鼓励其交出大内存好节点。"""
    good_nodes: frozenset[str] = frozenset()
    target_ms: float | None = None

    head_cost: Mapping[str, float] | None = None
    """δ̂_in(v)：若 v 做本段入口，正向接口 w 里由 v 贡献的那一份（实测代理）。"""
    tail_cost: Mapping[str, float] | None = None
    """δ̂_out(v)：若 v 做本段出口，回环 d_loop 里由 v 贡献的那一份（实测代理）。"""
    endpoint_w: float = 0.0
    """端点项权重。见下方 [端点项] 说明；置 0 即退回文档的原始目标函数。

    [端点项 —— 对文档目标函数的一处补正]

    I.2.1 的延迟模型是 T = T_F(f) + w(f,b) + T_B(b) + d_loop(b,f)。文档的
    Step 3 只优化 T_B，把 w 与 d_loop 完全留给后面的步骤。但 w 依赖 head(b)、
    d_loop 依赖 tail(b) —— Step 3 在自由构造后段时，其实已经把这两项的一半
    定死了，却没有把它们计入代价。

    后果在实测中很直接：Step 3 挑出的入口若落在接入质量差的节点上，它的
    in-access 会作为一个公共加项抬高**所有**候选出口对该入口的 ŵ，于是
    公共带被整体压缩，Step 4 无论怎么滑窗都凑不出人口。文档给的补救是
    Step 4→3 的异类入口诊断，但那一次只能换掉一个入口，且要求跃升足够显著。

    权重取 1.0 不是调参：head 的 in-access 被每个组合的每个 token 各付一次，
    它进总延迟的系数就是 1。这一项把「后段自由构造」从对接口完全无知，变成
    对接口的可测部分负责，同时不引入任何对网络结构的假设 —— δ̂ 是实测中位数，
    与 II.3.1(a) 的「纯实测驱动」一致。
    """

    def score(
        self,
        compute_ms: float,
        hop_ms: float,
        jitter_ms: float,
        nodes: Sequence[str],
        node_map: Mapping[str, Node],
        *,
        partial: bool = False,
    ) -> float:
        """partial=True 时用于 beam 前缀剪枝：对 target 模式取可容许的下界
        max(0, delay − target)，避免前缀过早被判为「偏离目标」。"""
        import math

        delay = compute_ms + hop_ms
        if self.target_ms is None:
            main = delay
        elif partial:
            main = max(0.0, delay - self.target_ms)
        else:
            main = abs(delay - self.target_ms)

        stab = self.mu_ms * sum(
            -math.log(max(node_map[v].avail, 1e-6)) for v in nodes
        )
        rent = self.rent_nu_ms * len(set(nodes) & self.rent_nodes)
        good = self.good_gamma_ms * len(set(nodes) & self.good_nodes)

        endpoint = 0.0
        if self.endpoint_w and nodes:
            if self.head_cost is not None:
                endpoint += self.head_cost.get(nodes[0], 0.0)
            if self.tail_cost is not None and not partial:
                # 出口只有在段放完时才确定，前缀阶段不计（否则不是下界）
                endpoint += self.tail_cost.get(nodes[-1], 0.0)
            endpoint *= self.endpoint_w

        return main + stab + self.jitter_w * jitter_ms + rent + good + endpoint


@dataclass
class PlannerConfig:
    """全流程超参。带 [启发式] 标记的项在文档 §III.9「诚实定位」中被明确列为
    无理论依据、需按实际校准的经验值。"""

    # --- 目标与闸 (I.2.3) ---
    eta: float = 0.12
    """相对均匀性目标 η。建议 10%~15%。"""
    beta: float = 1.25
    """目标区间对中位/下界的倍率。文档称其为「全局唯一需人工拍板的延迟政策」。"""
    j_cap_ms: float = 25.0
    """抖动上限 J_cap（p95 − p50）。超过者链路硬屏蔽。"""
    w_cap_ms: float | None = None
    """正向接口 p50 闸。None 表示由比例锚 ρ_w × 典型跳 p50 自动推定。"""
    rho_w: float = 1.5
    """w_cap 的比例锚倍率（分散环境建议 1~1.5）。"""
    w_cap95_ms: float | None = None
    t_cap95_ms: float | None = None

    # --- 采样 ---
    k_probe: int = 8
    """常规探测采样次数，文档要求 k ≥ 8。"""
    k_audit: int = 16
    """终审网格加密实测，文档要求 k ≥ 16。"""
    k_gate: int = 32
    """闸门（尾闸 / 抖动闸）判定用的采样数。

    **不能沿用 k_probe。** 文档统一写「k ≥ 8」，但 p50 与 p95 对样本量的需求
    差一个量级：中位数在 k=8 时已经相当稳，而 p95 在 k=8 时几乎就是「8 个样本
    的最大值」—— 对指数尾它的期望是 scale·H₈ ≈ 2.72·scale，而真值是
    scale·ln20 ≈ 3.00·scale，**系统性偏低**，且方差极大。

    后果是可复现的：用 k=8 过闸放行的链路，到终审用 k=16 复测就超 J_cap。
    实测中这是终审失败的首要原因，且它是测量方法的问题，不是放置的问题。
    取 k_gate = 32 让闸门判定站得住；p50 仍用 k_probe 采，探测预算只在闸门上多花。
    """

    # --- 求解器 ---
    beam_width: int = 12
    beam_width_front: int = 16
    prune_topk: int = 10
    """预剪枝 N*(v)：按 (M_v, 接入偏移 δ̂_v, 可用率 r_v) 取前 K。"""

    # --- 容量 (II.7) [启发式] ---
    theta: float = 0.8
    """折扣系数。§III.9 明确标注：0.8 是初值、无理论依据，经验区间 0.7–0.85。"""
    kappa_over: float = 0.3
    """前段超建系数 κ_over。"""
    n_standby: int = 1
    """备胎条数（Step 6 落选者转备胎）。"""
    exhaustive_short: bool = False
    """求解器在 beam 之外再精确枚举 0 跳、1 跳放置（solver.deploy_path）。

    beam 会截断：前面的部分路径把 beam 占满，真正可行的单节点放置可能根本没被
    展开 —— Qwen3-30B-A3B 的 L₀=8 规划里，N09 一台就装得下 10GB 的前段，
    beam=16 却返回「无可行放置」，整个规划因此失败。

    默认关：打开后 Qwen3-Next 在 L₀=11 下的方案会变（一台 T4 被选成前段，终审
    从 6.1% 变成 49.4%）。所以只在新模型 / 新规划上按需打开。"""
    beam_legacy: bool = False
    """用修复前的 beam（完整解与半成品同榜截断、不剪枝）。默认关 —— 新 beam 让完整解
    不参与截断，并用当前最好的完整解剪掉补完也赢不了的半成品（solver.deploy_path）。

    新 beam 会改变部分旧场景的方案：Qwen3-Next 的 L₀=11 下主流程多建一条通道，
    但一台 T4 被选成前段，终审从 6.1% 变成 49.7%（与开 exhaustive_short 的效果相同）。
    要复现修复前的方案就打开它。"""
    build_order: str = "bottleneck"
    """Step 3 各池建后段的先后（文档没规定，只说「逐条 deploy_path」）：

    * ``bottleneck``（默认）：瓶颈池优先 —— 按 Step 2 的公平比从低到高建，并列时
      形态少（受约束）的先、λ 大的先。与文档 II.7.3「下一条链加给瓶颈池」同一思路：
      分得最少的池先挑节点，免得它只能捡别人剩下的（之前 no_robots 总是最后建、
      总落到最慢的那几台上，通道比别的慢一截）；
    * ``constrained``：受约束者优先 —— 形态最少的池先建，并列时 λ 大的先。
      2026-10-27 之前的默认；原样重出旧方案时用它（task_deploy --build-order constrained）。"""
    build_interleave: bool = False
    """Step 3 按轮次交错建段：每个池先各建第 1 条，再各建第 2 条……（池的先后仍按 build_order）。
    默认关 = 一个池建满配额再建下一个。打开后配额多的池的第 2 条不会抢在别的池第 1 条之前挑节点
    （task_deploy --build-interleave）。"""
    front_first: bool = False
    """单前段的「先定前段」版本（task_deploy --front-first，隐含 single_front）：

    1. 先按计算定唯一的前段：能单台装下第 1..L₀ 层的节点里，前段计算时延最小的那台
       （并列时取到全体节点单向时延均值最小的）；
    2. 围绕这台前段按轮次（组）选后段首节点：第 1 轮各 task 各选一个、第 2 轮各选一个 ……，
       取前段出口 → 首节点的正向时延最小的空闲节点（并列时内存大、每层快的优先）；
    3. 再按轮次从每个首节点往下建链：deploy_path（beam）固定首节点，目标函数照旧，
       端点项只计链尾 → 前段入口的回环；
    4. 之后照原来的流程：按组收紧（再平衡）、终审。"""
    chain_beam: bool = False
    """front_first 从首节点建链时用 beam（deploy_path）。默认 False = 精确放置（planner/exact.py，
    同一目标函数）：首节点固定后候选链不多，beam 会漏掉可行解（task_deploy --chain-beam）。"""
    balance_by_round: bool = False
    """两轮筛按「轮次」分组，不按 task 分组：所有 task 的第 1 条后段一起收紧，第 2 条一起收紧 ……
    （第 k 条 = 按轮次交错建段时第 k 轮建的那条）。同一组里是不同 task 的段，各用各的驻留集重建。
    single_front 时自动打开（task_deploy --balance-by-round）。"""
    balance_global: bool = False
    """两轮筛**不分组**：全部后段（不论 task、不论轮次）放在一起收紧，目标区间取全体后段时延的
    中位 ± β。与 balance_by_round 二选一，优先于它（task_deploy --balance-global）。"""
    balance_mix: bool = False
    """收紧之后把快卡、慢卡混编进每条后段，拉齐全体后段时延（planner/mix.py）。只在已被后段
    占用的节点之间重分，空闲节点不动（task_deploy --balance-mix）。"""
    balance_mix_tasks: bool = False
    back_rebalance: bool = True
    """False = 对照组：Step 3 建完后段就冻结，不做后段再平衡 —— 跳过两轮筛（间隙诊断 + tighten_lex，
    不论按 task / 按轮次 / 全体分组）和混编；前段的收紧、公共带、回环裁剪照旧（task_deploy --no-back-rebalance）。"""
    """混编之后再做任务间拉平：慢链不再集中到一个任务上（可从空闲池借最多 2 台节点组三机链）；
    隐含 balance_mix（task_deploy --balance-mix-tasks）。"""
    mix_slack: float = 0.15
    """任务间拉平时，单条后段允许比混编后的全体最慢值再慢多少（比例）。"""
    form_extra_nodes: int = 0
    """Step 1 估条数时，段形态除了最少台数的，还算多几台的（task_deploy --form-extra-nodes）。
    默认 0 = 只算最少跳数的形态（原文档口径）。"""
    exact_fallback: bool = False
    """Step 3 逐条建后段时（非 front_first），beam（deploy_path）建不出就再用精确放置
    （planner/exact.py，同一目标函数）试一次。beam 在「只剩小卡、要 4–5 台才放得下」的池子上会漏掉
    可行解：Qwen3-Next 第 3 条 gsm8k 的池子是 N04 + 3 台 RTX6000 + 3 台 T4，beam 返回 None，
    精确放置给出 N12+N10+N11+N04（65.7ms）。Step 5 建前段同理（出口限定在 Q_F^out、剩下的
    出口都是慢卡时 beam 会全剪掉）。默认 False：beam 建得出的方案一字不变，
    建不出的也照旧记缺口（task_deploy --exact-fallback）。"""
    tighten_exact: bool = False
    """两轮筛收紧（tighten_lex）重建段时用精确放置（planner/exact.py：枚举节点链 + 逐链 DP 切层，
    目标函数与 deploy_path 相同），不用 beam。收紧时的候选池很小（区间外的段 + 空闲节点），
    精确解几秒内；beam 在这种池子上会交出「一台 RTX 只放 1 层却占着」的链，害得下一条段
    无处可放、整轮回退（vLLM 单前段方案里 gsm8k 两条 9.8 / 83.5ms 因此没拉平）。
    single_front 时自动打开；默认关 —— 打开会改变已有方案（task_deploy --tighten-exact）。"""
    balance_memory: bool = False
    """建完、出清单之前，每条段在**原来那几台**上重新切层：计算时延不变（同型号每层一样快，
    切法本来就有很多个并列最优），让链上剩余显存最少的那台尽量宽松（task_deploy --balance-memory）。
    默认关 = 已有方案原样复现。给 vLLM 部署时打开：它的 KV cache 用的是权重之外剩下的显存。"""
    single_front: bool = False
    """只建**一条**前段、放在**一台**节点上，所有请求共用（task_deploy --single-front）。

    后段照旧（Step 1–3：分档估上限、按 λ 配额、建段 + 两轮筛收紧，后段之间仍要均衡）；
    Step 4–6（公共中值域、超建前段、回环裁剪）不再需要 —— 只有一条前段，就不存在「多条前段
    与各条后段的组合时延要一致」这个要求。那一条前段在后段建完之后，从剩下的节点里按同一个
    目标函数挑：计算 + 稳定性 + 抖动，外加它到全体后段的正向 / 回环接口的平均代价（端点项）。
    清单里这条前段记 slots = 后段条数：协调器允许它同时服务这么多条请求（各自的 KV 分开）。"""
    front_max_nodes: int | None = None
    """前段最多几台节点（None = 不另设，只受 max_hops_slack 约束）。1 = 前段一律单节点：
    doc I.2.2 说单节点成段是首选、多节点段仅在内存不足时被迫使用 —— 前段 L₀ 层装得进
    单台时，这一项把「为了让出口落进公共带而拆到两台」的解排除掉。"""
    fill_lookahead: bool = True
    """补位配前段时向前看一步：最快的前段会让剩下的节点凑不出下一条通道时，改用能留出
    下一条通道的、显存最小的单台前段（planner/fill.py 的 pick_front）。2026-10-27 之前没有这一步
    （task_deploy --fill-greedy 复现）。"""
    quota_equal: bool = False
    """Step 2 按 task 均分：每个 task 的条数 = ⌊N_work / task 数⌋（N_work 照旧由 Step 1 的
    显存估算 × θ 得到），不按 λ 做最大余额分配。之后 Step 3–6 不变（前后段仍盲绑、任意组合）。
    均分剩下的显存（不够每个 task 再各分一条的那部分）交给 raw_fill（task_deploy --quota-equal）。"""
    raw_fill: bool = False
    """六步流水线之后，用剩下的节点建**原始模型路径**（planner/raw.py）：后段装全部专家，
    进共享池 SHARED_POOL（任何 task 都能用，专属池全忙时溢出过去），前段并入前段池一起盲绑。
    与 fill_idle 二选一（task_deploy --raw-fill）。"""
    fill_idle: bool = False
    """六步流水线之后再跑一轮补位（planner/fill.py）：提拔备胎、用空闲节点加通道、
    剩下的挂到显存最紧的节点旁边分摊。补出来的段不过公共带。

    默认关：不开时结果与文档描述的算法逐字一致。为什么可以开：公共带等几道闸是为
    网络主导环境设计的；实测这个集群每 token 计算约 440ms、逐对单向中位 3ms，
    几毫秒的网络不均匀只占 2% 左右，却让 4–7 台机器闲着。"""

    # --- 两轮筛 (II.2) [启发式] ---
    max_hops_slack: int | None = 1
    """段的跳数相对 III.5.2 的整数下界最多可超出多少。None 表示不限链长。

    两处生效：
    1. **求解器内**（solver.deploy_path 的 hop_slack）：按段的驻留量定链长上限
       ⌈驻留量 / 最大单机可用⌉ + max_hops_slack 台，搜索时就剪掉超长的前缀 ——
       beam 不会再交出一条吃光节点的长链（--beam-legacy 下不生效）；
    2. **建段后**（pipeline Step 3）：仍按剩余池复核一次，超限记入公平比缺口。

    这是一条**质量下限**，不是调参：分散环境下每多一跳即数十毫秒/token，一条
    比下界多 4 跳的段其延迟是主体的三倍，把它放进池子会直接毁掉均匀性目标。
    文档 II.2.1 对慢尾的处置是「救不回则剔除该节点、该段淘汰并上报缺口」——
    但间隙检测需要 ≥3 条同池段才跑得起来，单条池的段没人管。这条下限补上了
    那个缺口：建段时就地判定，超限即当作建不出，记入公平比缺口。

    """
    gap_theta1: float = 0.35
    gap_k: float = 1.5
    tighten_max_steps: int = 8
    tighten_eps_ms: float = 0.5

    # --- 求解器评分 [启发式] ---
    mu_ms: float = 40.0
    jitter_w: float = 0.2
    rent_nu_ms: float = 15.0
    good_gamma_ms: float = 25.0
    endpoint_w: float = 1.0
    """后段端点项的权重（Objective.endpoint_w）。置 0 复现文档的原始目标函数。"""

    seed: int = 0
