#!/usr/bin/env python3
"""从参考图（节点间平均时延的 CDF，对数横轴）里把曲线 A 数字化，拟合成移位对数正态。

    python3 examples/fit_latency_cdf.py sim64/latency_cdf_ref.png --out sim64/latency_A_fit.json

要 numpy + Pillow + scipy（只在拟合时用；合成拓扑的 synth_topo.py 只要 numpy）。

数字化
------
* 坐标标定用图里自带的参照：竖的灰色虚线 = 10ms，两条横的灰色虚线 = 0.93 / 0.47；
  对数横轴每十倍 79 像素（长刻度在 1、100、1000ms）。
* 每一行取最左边那段黑色笔画 = 曲线 A（虚线，A 始终在 B 左边）；该行只有一段（虚线的空当）
  就跳过 —— 那段是 B。再按相邻 15 点的中位数去掉混进来的 B 片段与刻度字。

模型
----
时延 = c + LogNormal(μ, σ)：有一个下限 c（图上 A 在 ~1.4ms 以下没有样本），之上右偏长尾。
按 CDF 的平方误差拟合（图上标的 (10ms, 0.93) 点加权）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def digitize(path: Path):
    from PIL import Image

    im = np.array(Image.open(path).convert("RGB")).astype(int)
    dark = im.mean(axis=2) < 100
    F = lambda y: 0.47 + (182.5 - y) * (0.46 / 135)        # 灰线 y=47.5 → 0.93，y=182.5 → 0.47
    X = lambda x: 10 ** ((x - 190) / 79)                    # x=190 → 1ms，79 像素一个十倍
    pts = []
    for y in range(42, 312):
        xmin = 200 if (38 <= y <= 58 or 172 <= y <= 194) else 113   # 避开 "0.93" "0.47" 字
        xs = [x for x in range(xmin, 470) if dark[y, x] and not (225 <= y <= 305 and x >= 370)]
        if not xs:
            continue
        runs, s, p = [], xs[0], xs[0]
        for x in xs[1:]:
            if x > p + 1:
                runs.append((s, p))
                s = x
            p = x
        runs.append((s, p))
        if len(runs) >= 2:
            pts.append((X((runs[0][0] + runs[0][1]) / 2), F(y)))
    pts.sort(key=lambda t: t[1])
    xs = np.array([p[0] for p in pts])
    fs = np.array([p[1] for p in pts])
    k = xs > 1.0
    xs, fs = xs[k], fs[k]
    keep = [i for i in range(len(xs))
            if abs(math.log(xs[i] / np.median(xs[max(0, i - 7):i + 8]))) < 0.15]
    xs, fs = xs[keep], fs[keep]
    mono = np.array([True] + [xs[i] >= 0.97 * xs[:i].max() for i in range(1, len(xs))])
    return xs[mono], fs[mono]


def fit(xs, fs):
    from scipy.optimize import minimize
    from scipy.stats import norm

    ax, af = np.r_[xs, 10.0], np.r_[fs, 0.93]
    w = np.r_[np.ones(len(xs)), 20.0]

    def cdf(x, c, m, s):
        return norm.cdf((np.log(np.maximum(x - c, 1e-9)) - m) / s)

    def loss(p):
        c, m, s = p
        if s <= 0.05 or c < 0 or c >= ax.min():
            return 1e9
        return float(np.sum(w * (cdf(ax, c, m, s) - af) ** 2))

    c, m, s = minimize(loss, [1.3, math.log(0.46), 1.0], method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 20000}).x
    err = float(np.max(np.abs(cdf(xs, c, m, s) - fs)))
    q = {str(p): round(c + math.exp(m + s * norm.ppf(p)), 3)
         for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.93, 0.99, 0.999)}
    return {"shift_ms": round(c, 4), "mu": round(m, 5), "sigma": round(s, 5),
            "max_abs_cdf_err": round(err, 4), "quantiles_ms": q}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    xs, fs = digitize(a.image)
    f = fit(xs, fs)
    out = {"curve": "A（参考图虚线）", "model": "latency_ms = shift_ms + exp(mu + sigma·Z)，Z~N(0,1)",
           **f, "digitized": [[round(float(x), 4), round(float(y), 4)] for x, y in zip(xs, fs)]}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"数字化 {len(xs)} 点；移位对数正态：c={f['shift_ms']}ms，"
          f"exp(μ)={math.exp(f['mu']):.3f}ms，σ={f['sigma']}，CDF 最大偏差 {f['max_abs_cdf_err']}")
    print("分位数（ms）：" + "，".join(f"{k}→{v}" for k, v in f["quantiles_ms"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
