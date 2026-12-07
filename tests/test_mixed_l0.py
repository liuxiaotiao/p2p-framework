"""各链 L₀ 不同的手写方案（Petals 逐链切，GLM 16k_auto：链 C 前段到第 13 层，链 A、B 到第 12 层）。

协调器只把前段配给「起点 = 前段末层 + 1」的后段；L₀ 一致时行为与原来一模一样（队首）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from p2pmoe.planner.manifest import DeploymentManifest
from p2pmoe.runtime.coordinator import SHARED_POOL, Coordinator, RequestRecord


def _seg(sid, role, node, lo, hi, task=None):
    seg = {"role": role, "task": task, "nodes": [node], "splits": [[lo, hi]], "head": node,
           "tail": node, "hops": 0, "compute_ms": 1.0, "hop_ms": 0.0, "delay_ms": 1.0}
    plan = {"node": node, "role": role, "segment": sid, "position": 0, "is_head": True,
            "is_tail": True, "layer_range": [lo, hi], "weight_gb": 1.0, "kv_gb": 0.0,
            "total_gb": 1.0, "layers": [{"layer": l, "experts": [0], "weight_gb": .1,
                                         "kv_gb": 0.0} for l in range(lo, hi + 1)]}
    return seg, plan


def _coord(fronts, backs):
    """fronts: [(sid, 末层)]；backs: [(sid, 起点)]，模型 6 层，后段都进共享池 any。"""
    segs, nodes = {}, []
    for sid, hi in fronts:
        s, p = _seg(sid, "front", "n" + sid, 1, hi)
        segs[sid] = s
        nodes.append(p)
    for sid, lo in backs:
        s, p = _seg(sid, f"back:{SHARED_POOL}", "n" + sid, lo, 6, SHARED_POOL)
        segs[sid] = s
        nodes.append(p)
    man = DeploymentManifest.from_dict({"l0": min(h for _, h in fronts), "model": {},
                                        "segments": segs, "nodes": nodes})
    c = Coordinator(man, baselines={}, priors={SHARED_POOL: 1.0})

    class Pool:
        sent = []

        def send(self, *a, **k):
            self.sent.append(a)
    c.pool = Pool()
    return c


def _rec(c, req, front):
    r = RequestRecord(req=req, true_task="gsm8k", task="gsm8k")
    r.t0 = time.perf_counter()
    r.front = front
    c.records[req] = r
    return r


def test_front_only_takes_a_back_that_starts_right_after_it():
    c = _coord([("F0", 2), ("F1", 3)], [("Bany0", 3), ("Bany1", 4)])
    r = _rec(c, "r1", "F1")
    c._bind(r, SHARED_POOL, rebind=False)
    assert r.back == "Bany1", "F1 到第 3 层，只能接从第 4 层起的 Bany1（队首 Bany0 接不上）"
    r0 = _rec(c, "r0", "F0")
    c._bind(r0, SHARED_POOL, rebind=False)
    assert r0.back == "Bany0"


def test_idle_but_incompatible_backs_mean_waiting_not_a_wrong_pair():
    c = _coord([("F0", 2), ("F1", 3)], [("Bany0", 3), ("Bany1", 4)])
    c._bind(_rec(c, "a", "F1"), SHARED_POOL, rebind=False)         # 占掉 Bany1
    r = _rec(c, "b", "F1")
    c._bind(r, SHARED_POOL, rebind=False)
    assert not r.back and list(c.free_backs[SHARED_POOL]) == ["Bany0"]
    assert any("接不上" in e for e in r.events)
    assert list(c._await_back[SHARED_POOL]) == [r]


def test_a_released_back_goes_to_the_first_waiter_it_fits():
    c = _coord([("F0", 2), ("F1", 3), ("F2", 2)], [("Bany0", 3), ("Bany1", 4)])
    c._bind(_rec(c, "x", "F0"), SHARED_POOL, rebind=False)          # Bany0
    c._bind(_rec(c, "y", "F1"), SHARED_POOL, rebind=False)          # Bany1
    w0 = _rec(c, "w0", "F2")          # 先到，但只接得上 Bany0
    c._bind(w0, SHARED_POOL, rebind=False)
    w1 = _rec(c, "w1", "F1")
    c._bind(w1, SHARED_POOL, rebind=False)
    c._release_back(SHARED_POOL, "Bany1")
    assert w1.back == "Bany1" and not w0.back, "Bany1 只能给 F1 的请求，哪怕它排在后面"
    c._release_back(SHARED_POOL, "Bany0")
    assert w0.back == "Bany0"


def test_uniform_l0_keeps_the_old_queue_order():
    c = _coord([("F0", 2), ("F1", 2)], [("Bany0", 3), ("Bany1", 3)])
    r = _rec(c, "r", "F1")
    c._bind(r, SHARED_POOL, rebind=False)
    assert r.back == "Bany0", "L₀ 一致时就是队首，和原来一样"
    a = _rec(c, "a", "F0")
    c._bind(a, SHARED_POOL, rebind=False)
    b = _rec(c, "b", "F0")
    c._bind(b, SHARED_POOL, rebind=False)
    c._release_back(SHARED_POOL, "Bany1")
    assert b.back == "Bany1"
