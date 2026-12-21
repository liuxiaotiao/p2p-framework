#!/usr/bin/env python3
"""sim64/<模型>/plan_{vllm,theory}_topoXX.json → 每个拓扑一行汇总，并写 summary.tsv。"""
import json, os, re, statistics as st, sys

d = sys.argv[1]
lines = ["mode\ttopo\tfronts\tbacks\tquota\tnodes\tstandby\ttoken_min_ms\ttoken_median_ms\ttoken_max_ms\taudit_spread_pct"]
for m in ("vllm", "theory"):
    for k in range(20):
        f = f"{d}/plan_{m}_topo{k:02d}.json"
        if not os.path.exists(f):
            lines.append(f"{m}\t{k:02d}\tFAIL"); continue
        p = json.load(open(f)); segs = p["segments"]
        fr = [s for s in segs.values() if s["role"] == "front"]
        q = {}
        for s in segs.values():
            if s["role"].startswith("back:"):
                q[s["task"]] = q.get(s["task"], 0) + 1
        t = [x["t50"] for x in p["pairings"]]
        a = re.search(r"\[终审\].*?最坏相对极差 ([\d.]+)%", open(f[:-5] + ".log", encoding="utf-8").read())
        lines.append("\t".join(map(str, [m, f"{k:02d}", len(fr), sum(q.values()),
                     ",".join(f"{u}={n}" for u, n in sorted(q.items())),
                     len({n["node"] for n in p["nodes"]}), len(p.get("standby_fronts", [])),
                     round(min(t), 1), round(st.median(t), 1), round(max(t), 1),
                     a.group(1) if a else ""])))
open(f"{d}/summary.tsv", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
