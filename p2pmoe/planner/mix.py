"""后段混编：把快卡和慢卡拆开重组进每条后段，让全体后段的时延拉齐（task_deploy --balance-mix）。

为什么收紧（tighten_lex）做不到：它只拆「目标区间外」的段，区间取中位 ± β。多数后段是两台 A30
（~17ms）时中位就是 17ms，A30 段都在区间内不动；区间外的慢段（RTX6000 / T4）重建时空闲池里已经
没有 A30，拉不回来。

这里只在**已经被后段占用的节点**之间重新分配（空闲节点留给前段，Step 4–5 不受影响）：

1. 削峰：反复取最慢的段，与比它快的段（从最快的开始）合并两者的节点，重新一分为二，
   只要两者中较慢的那条变快就采纳。全体最慢值只降不升。
2. 拉平：全体最慢值 T 定下来以后，再对「最慢 × 最快」逐对重分，只要两者都不超过 T、且两者之差
   变小就采纳 —— 快段会被分到慢卡的层，变慢；这正是「混编」的代价。

3. （可选，fair_tasks）任务间拉平：上面两步只看单条链，慢链会集中到某一个任务上 —— vLLM 实测下
   只有 gsm8k 的半条后段（~18.9GB）放得进一台 RTX6000（可用 ~20.6GB），mbpp / no_robots 的半条
   （~21.6–22GB）放不进，于是「A30 + RTX6000」只可能给 gsm8k。这一步取平均时延最高的任务的慢链、
   最低的任务的快链，合并它们的节点**再加上最多 2 台空闲节点**重新二分（mbpp 要三台才放得下：
   A30 + 两段 RTX6000），只要各任务平均时延的极差变小、且两条都不超过 T × (1 + slack) 就采纳。
   空闲节点至少留 reserve 台给前段。

一对的重分是精确的：枚举合并池的所有二分（显存装得下的才试），每一边用 exact_path
（枚举节点链 + DP 切层，同一目标函数）求最优链。池子只有 4–6 台，有缓存，一对几十毫秒。
"""

from __future__ import annotations

from typing import Mapping, Sequence

from .exact import exact_path
from .network import MeasurementCache
from .types import Node, Objective, Segment, SegmentSpec

__all__ = ["rebalance_mix"]


def rebalance_mix(
    segs: Sequence[Segment],
    specs: Sequence[SegmentSpec],
    nodes: Mapping[str, Node],
    net: MeasurementCache,
    objective: Objective,
    *,
    hop_slack: int | None = 1,
    max_rounds: int | None = None,
    eps_ms: float = 0.3,
    free_nodes: set[str] | None = None,
    fair_tasks: bool = False,
    slack: float = 0.15,
    reserve: int = 0,
) -> tuple[list[Segment], dict]:
    segs = list(segs)
    n = len(segs)
    free = set(free_nodes or ())
    if n < 2:
        return segs, {"rounds": 0, "accepted": 0, "free": free}
    cache: dict = {}

    def best(k: int, pool: frozenset) -> Segment | None:
        key = (id(specs[k]), pool)
        if key not in cache:
            cache[key] = exact_path(specs[k], sorted(pool), nodes, net, objective,
                                    hop_slack=hop_slack)
        return cache[key]

    def resplit(i: int, j: int, cap: float | None, extra=(), score=None):
        """合并 i、j 的节点池（再加 extra 台空闲节点）重新二分。cap=None：最小化 max；否则在
        max ≤ cap 下最小化差值；给了 score(a, b) 就按它最小化（任务间拉平用）。"""
        pool = sorted(set(segs[i].nodes) | set(segs[j].nodes) | set(extra))
        need_i, need_j = specs[i].total_gb(), specs[j].total_gb()
        cap_of = {v: nodes[v].usable_gb for v in pool}
        out = None
        for mask in range(1, (1 << len(pool)) - 1):
            si = frozenset(v for b, v in enumerate(pool) if mask >> b & 1)
            sj = frozenset(pool) - si
            if sum(cap_of[v] for v in si) < need_i - 1e-9 or sum(cap_of[v] for v in sj) < need_j - 1e-9:
                continue
            a, b = best(i, si), best(j, sj)
            if a is None or b is None:
                continue
            hi, lo = max(a.delay_ms, b.delay_ms), min(a.delay_ms, b.delay_ms)
            if score is not None:
                if cap is not None and hi > cap + 1e-9:
                    continue
                key = score(a, b)
            elif cap is None:
                key = (round(hi, 6), round(hi + lo, 6))
            else:
                if hi > cap + 1e-9:
                    continue
                key = (round(hi - lo, 6), round(hi, 6))
            if out is None or key < out[0]:
                out = (key, a, b)
        return out

    rounds = accepted = 0
    limit = max_rounds or 8 * n
    # 1. 削峰
    for _ in range(limit):
        rounds += 1
        order = sorted(range(n), key=lambda k: segs[k].delay_ms)
        done = False
        for s in reversed(order):
            for f in order:
                if segs[f].delay_ms >= segs[s].delay_ms - eps_ms:
                    break
                got = resplit(s, f, None)
                if got and got[0][0] < segs[s].delay_ms - eps_ms:
                    segs[s], segs[f] = got[1], got[2]
                    accepted += 1
                    done = True
                    break
            if done:
                break
        if not done:
            break
    T = max(s.delay_ms for s in segs)
    # 2. 拉平（不超过 T）
    for _ in range(limit):
        rounds += 1
        order = sorted(range(n), key=lambda k: segs[k].delay_ms)
        done = False
        for s in reversed(order):
            for f in order:
                gap = segs[s].delay_ms - segs[f].delay_ms
                if gap <= eps_ms:
                    break
                got = resplit(s, f, T)
                if got and got[0][0] < gap - eps_ms:
                    segs[s], segs[f] = got[1], got[2]
                    accepted += 1
                    done = True
                    break
            if done:
                break
        if not done:
            break
    # 3. 任务间拉平（可选）
    n_fair = 0
    if fair_tasks:
        tasks = sorted({sp.task for sp in specs})

        def means(ss):
            out = {}
            for u in tasks:
                d = [x.delay_ms for x, sp in zip(ss, specs) if sp.task == u]
                if d:
                    out[u] = sum(d) / len(d)
            return out

        def spread(ss):
            m = means(ss)
            return max(m.values()) - min(m.values()) if m else 0.0

        T3 = T * (1.0 + slack)
        for _ in range(limit):
            rounds += 1
            m = means(segs)
            if len(m) < 2:
                break
            cur = spread(segs)
            hi_u = max(m, key=m.get)
            lo_us = sorted(m, key=m.get)
            done = False
            slow = sorted((k for k in range(n) if specs[k].task == hi_u),
                          key=lambda k: -segs[k].delay_ms)
            for lo_u in lo_us:
                if lo_u == hi_u:
                    break
                fast = sorted((k for k in range(n) if specs[k].task == lo_u),
                              key=lambda k: segs[k].delay_ms)
                for s in slow:
                    for f in fast:
                        if segs[f].delay_ms >= segs[s].delay_ms - eps_ms:
                            break
                        n_extra = max(0, min(2, len(free) - reserve))
                        extra = sorted(free, key=lambda v: (nodes[v].ms_per_layer,
                                                            -nodes[v].usable_gb, v))[:n_extra]

                        def score(a, b, s=s, f=f):
                            trial = list(segs)
                            trial[s], trial[f] = a, b
                            return (round(spread(trial), 6), round(max(a.delay_ms, b.delay_ms), 6))

                        got = resplit(s, f, T3, extra=extra, score=score)
                        if got and got[0][0] < cur - eps_ms:
                            old = set(segs[s].nodes) | set(segs[f].nodes)
                            segs[s], segs[f] = got[1], got[2]
                            new = set(segs[s].nodes) | set(segs[f].nodes)
                            free = (free - new) | (old - new)
                            accepted += 1
                            n_fair += 1
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
            if not done:
                break
    return segs, {"rounds": rounds, "accepted": accepted, "T": T, "fair": n_fair, "free": free}
