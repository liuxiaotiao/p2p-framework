#!/usr/bin/env python3
"""合成仿真用的全连接拓扑：N 个节点（A30 / RTX6000 / T4 随机），时延按参考 CDF 拟合的分布采样。

    python3 examples/synth_topo.py --fit sim64/latency_A_fit.json \\
        --n 64 --count 20 --bw 700 1000 --seed 2026 --out-dir sim64

输出与 task/topo_fabric_mbps.json 同格式（`load_topology` 直接能读）::

    {"nodes": [{"id","compute_capacity","memory_capacity","role"}, …],
     "edges": [{"u","v","bandwidth","propagation_delay"}, …]}     # Mbps / ms，无向

* 每个拓扑一个独立随机流（seed, k），同一组参数重跑逐字节相同；
* GPU：每台独立均匀地抽 A30 / RTX6000 / T4，算力与显存取现在 15 节点拓扑里的值
  （A30 165000 / 24GB，RTX6000 130500 / 24GB，T4 65000 / 16GB）—— 配比每个拓扑不同；
* 全连接：N(N−1)/2 条无向边；带宽在 [lo, hi] Mbps 里均匀；
* 时延：shift + LogNormal(μ, σ)（`fit_latency_cdf.py` 从参考图曲线 A 拟合），超过 --cap-ms 的重抽
  （参考图上 A 在 ~50ms 处已到 1）。图上的是「平均时延」；默认直接当单向传播时延用，
  `--latency-as rtt` 则当往返、除以 2。各条边独立同分布（不满足三角不等式）。

另写 summary.json（每个拓扑的 GPU 数、时延分位数、带宽范围）和 check.png（拟合与采样的 CDF）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

GPUS = [("A30", 165000.0, 24), ("RTX6000", 130500.0, 24), ("T4", 65000.0, 16)]


def sample_latency(rng, n, fit, cap):
    c, m, s = fit["shift_ms"], fit["mu"], fit["sigma"]
    out = c + np.exp(m + s * rng.standard_normal(n))
    bad = out > cap
    while bad.any():
        out[bad] = c + np.exp(m + s * rng.standard_normal(int(bad.sum())))
        bad = out > cap
    return out


def make_topo(k, *, n, fit, bw, cap, seed, halve):
    rng = np.random.default_rng([seed, k])
    roles = rng.integers(0, len(GPUS), n)
    width = max(2, len(str(n)))
    ids = [f"N{i + 1:0{width}d}" for i in range(n)]
    nodes = [{"id": ids[i], "compute_capacity": GPUS[r][1], "memory_capacity": GPUS[r][2],
              "role": GPUS[r][0]} for i, r in enumerate(roles)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    lat = sample_latency(rng, len(pairs), fit, cap) / (2.0 if halve else 1.0)
    mbps = rng.uniform(bw[0], bw[1], len(pairs))
    edges = [{"u": ids[i], "v": ids[j], "bandwidth": round(float(b), 1),
              "propagation_delay": round(float(d), 4)}
             for (i, j), b, d in zip(pairs, mbps, lat)]
    return {"nodes": nodes, "edges": edges}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", type=Path, required=True, help="fit_latency_cdf.py 的输出")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--bw", type=float, nargs=2, default=(700.0, 1000.0), metavar=("LO", "HI"))
    ap.add_argument("--cap-ms", type=float, default=50.0)
    ap.add_argument("--latency-as", choices=("oneway", "rtt"), default="oneway")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    fit = json.loads(a.fit.read_text(encoding="utf-8"))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n": a.n, "count": a.count, "bw_mbps": list(a.bw), "cap_ms": a.cap_ms,
               "latency_as": a.latency_as, "seed": a.seed,
               "fit": {k: fit[k] for k in ("shift_ms", "mu", "sigma")}, "topos": []}
    all_lat = []
    for k in range(a.count):
        t = make_topo(k, n=a.n, fit=fit, bw=a.bw, cap=a.cap_ms, seed=a.seed,
                      halve=a.latency_as == "rtt")
        name = f"topo_{k:02d}.json"
        (a.out_dir / name).write_text(json.dumps(t, separators=(",", ":")) + "\n", encoding="utf-8")
        lat = np.array([e["propagation_delay"] for e in t["edges"]])
        bw = np.array([e["bandwidth"] for e in t["edges"]])
        cnt = {g: sum(1 for x in t["nodes"] if x["role"] == g) for g, _, _ in GPUS}
        all_lat.append(lat)
        summary["topos"].append({
            "file": name, "gpus": cnt, "edges": len(t["edges"]),
            "latency_ms": {q: round(float(np.quantile(lat, float(q))), 3)
                           for q in ("0.05", "0.5", "0.9", "0.93", "0.99")}
            | {"max": round(float(lat.max()), 3)},
            "bandwidth_mbps": [round(float(bw.min()), 1), round(float(bw.max()), 1)]})
        print(f"  {name}  A30 {cnt['A30']:>2}  RTX6000 {cnt['RTX6000']:>2}  T4 {cnt['T4']:>2}  "
              f"{len(t['edges'])} 条边  时延 p50 {np.median(lat):.2f}ms  p93 {np.quantile(lat, .93):.2f}ms  "
              f"带宽 {bw.min():.0f}–{bw.max():.0f}Mbps")
    (a.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if not a.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)
        for lat in all_lat:
            x = np.sort(lat * (2.0 if a.latency_as == "rtt" else 1.0))
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color="#9db7d5", lw=0.8)
        xs = np.logspace(-1, 3, 600)
        from statistics import NormalDist
        N = NormalDist()
        c, m, s = fit["shift_ms"], fit["mu"], fit["sigma"]
        ax.plot(xs, [N.cdf((math.log(x - c) - m) / s) if x > c else 0 for x in xs],
                color="#1f4e8c", lw=2, label="fit: shifted lognormal")
        d = np.array(fit["digitized"])
        ax.plot(d[:, 0], d[:, 1], "o", ms=2.5, color="#c0582f", label="reference curve A")
        ax.plot([], [], color="#9db7d5", label=f"{a.count} synthetic topologies")
        ax.set_xscale("log")
        ax.set_xlim(0.1, 1000)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Avg latency (ms)")
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3, which="both", lw=0.4)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(a.out_dir / "check.png")
    print(f"→ {a.out_dir}/topo_00.json … topo_{a.count - 1:02d}.json，summary.json"
          + ("" if a.no_plot else "，check.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
