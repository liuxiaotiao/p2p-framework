#!/usr/bin/env python3
"""Petals 的分配（chains → servers → "a:b" 层切片）→ manual_plan.py 认的布局 JSON。

    python3 examples/petals_to_layout.py qwen3-30b/petals/plan_cap8_petals.json \\
        --out qwen3-30b/layout_petals_cap8.json
    python3 examples/manual_plan.py qwen3-30b/layout_petals_cap8.json --out qwen3-30b/plan_petals_cap8.json \\
        --layer-times qwen3-30b/layer_bench_wash1_1105.json --kv-reserve-gb 2 --topo task4/topo_fabric_mbps.json

* Petals 的 ``layers`` 是 0-based 半开切片：``"0:8"`` = 第 1–8 层；这里转成 1-based 闭区间 ``[1, 8]``；
* 每条链切成前段 + 后段：前段 = 从第 1 层起、到第 L₀ 层为止的那几台（L₀ 默认取**每条链**第一台的
  末层，各链可以不同 —— 协调器只把前段配给起点正好接上的后段；也可用 ``--l0`` 统一指定，
  但 L₀ 必须正好落在每条链两台的交界上 —— 一台机器只属于一条段）；
* 专家全装（Petals 跑的是完整模型），后段标 ``task: any`` 进共享池：识别成哪个 task 都派到这里；
* Petals 的 ``client`` 不进清单 —— 这里的控制器照旧在 wash1 上；
* Petals 那边用的节点编号若是**旧拓扑**的（2026-11-05 之前，``task/hosts_old.txt``），用
  ``--old-hosts task/hosts_old.txt --hosts task/hosts.txt`` 按**机器名**（注释括号里的 rutg1 / wash4 …）
  换成现在的编号。IP 与编号都变过，只有机器名没变；换完逐台核对 GPU 型号，对不上就报错。

      python3 examples/petals_to_layout.py qwen3-next/petals/plan_qwen3next_16k_cap4.json \\
          --old-hosts task/hosts_old.txt --hosts task/hosts.txt --out qwen3-next/layout_petals_cap4.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def read_hosts(path: Path) -> dict[str, tuple[str, str]]:
    """hosts 文件 → {节点 id: (机器名, GPU 型号)}。机器名取注释括号里第一个词（rutg1、wash4 …）。"""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        body, _, note = line.partition("#")
        tok = body.split()
        if len(tok) < 2 or not re.fullmatch(r"N\d+", tok[0]):
            continue
        m = re.search(r"\(([A-Za-z]+\d+)", note)
        g = re.search(r"(A30|RTX\s*6000|T4)", note, re.I)
        out[tok[0]] = (m.group(1) if m else "", _gpu(g.group(1)) if g else "")
    return out


def _gpu(s: str) -> str:
    s = s.upper().replace(" ", "").replace("TESLA", "")
    return "RTX6000" if s.startswith("RTX") else s


def node_remap(old: dict[str, tuple[str, str]], new: dict[str, tuple[str, str]]) -> dict[str, str]:
    """旧编号 → 新编号，按机器名对齐。"""
    by_name = {nm: nid for nid, (nm, _) in new.items() if nm}
    return {nid: by_name[nm] for nid, (nm, _) in old.items() if nm in by_name}


def convert(plan: dict, l0: int | None = None, remap: dict[str, str] | None = None,
            gpu_of: dict[str, str] | None = None) -> dict:
    chans, seen = [], {}
    for name, ch in plan["chains"].items():
        segs = []
        for s in ch["servers"]:
            a, b = (int(x) for x in str(s["layers"]).split(":"))
            nid = s["node"]
            if remap is not None:
                if nid not in remap:
                    raise SystemExit(f"链 {name}：{nid} 在旧 hosts 里找不到对应的机器名（现在的拓扑里没有这台）")
                nid = remap[nid]
            if gpu_of and s.get("gpu") and gpu_of.get(nid) and _gpu(s["gpu"]) != gpu_of[nid]:
                raise SystemExit(
                    f"链 {name}：Petals 说 {s['node']} 是 {s['gpu']}，但现在的 {nid} 是 {gpu_of[nid]}"
                    + ("" if remap is not None else
                       " —— Petals 用的多半是旧编号，加 --old-hosts task/hosts_old.txt --hosts task/hosts.txt"))
            segs.append({"node": nid, "layers": [a + 1, b]})
        segs.sort(key=lambda x: x["layers"][0])
        cut = segs[0]["layers"][1] if l0 is None else l0
        ends = [x["layers"][1] for x in segs]
        if cut not in ends:
            raise SystemExit(f"链 {name}：L₀={cut} 落在某台机器的层区间中间（各台末层 {ends}）")
        for x in segs:
            if x["node"] in seen:
                raise SystemExit(f"{x['node']} 同时出现在链 {seen[x['node']]} 和 {name}")
            seen[x["node"]] = name
        chans.append({"task": "any", "chain": name,
                      "front": [x for x in segs if x["layers"][1] <= cut],
                      "back": [x for x in segs if x["layers"][0] > cut]})
    l0s = sorted({c["front"][-1]["layers"][1] for c in chans})
    note = ("由 examples/petals_to_layout.py 从 Petals 分配转来：完整模型（专家全装），"
            "原表层号是 0-based 切片（0:8 = 第 1–8 层）；task=any → 共享后段池。")
    if len(l0s) > 1:
        note += (f"各链前段到的层不同（{l0s}）：顶层 l0 取最小值，前段只配起点接得上的后段"
                 "（Coordinator._compatible）。")
    return {"_note": note, "l0": l0s[0], "channels": chans}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("petals", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--l0", type=int, default=None)
    ap.add_argument("--hosts", type=Path, default=None,
                    help="现在的 hosts（如 task/hosts.txt）：核对每台的 GPU 型号与 Petals 说的一致")
    ap.add_argument("--old-hosts", type=Path, default=None,
                    help="Petals 用的旧 hosts（如 task/hosts_old.txt）：按机器名把节点编号换成 --hosts 里的")
    a = ap.parse_args(argv)
    if a.old_hosts and not a.hosts:
        ap.error("--old-hosts 要和 --hosts 一起给")
    new = read_hosts(a.hosts) if a.hosts else None
    remap = node_remap(read_hosts(a.old_hosts), new) if a.old_hosts else None
    lay = convert(json.loads(a.petals.read_text(encoding="utf-8")), a.l0, remap=remap,
                  gpu_of={k: g for k, (_, g) in new.items()} if new else None)
    if remap:
        used = sorted({x["node"] for c in lay["channels"] for x in c["front"] + c["back"]})
        inv = {v: k for k, v in remap.items()}
        print("  旧编号 → 现在（按机器名）：" + "、".join(
            f"{inv[n]}→{n}" for n in used if inv.get(n) != n) or "  编号都没变")
        lay["_remap"] = {inv[n]: n for n in used}
    a.out.write_text(json.dumps(lay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for c in lay["channels"]:
        print(f"  链 {c['chain']}：前段 " + " → ".join(f"{x['node']}{x['layers']}" for x in c["front"])
              + "；后段 " + " → ".join(f"{x['node']}{x['layers']}" for x in c["back"]))
    ends = sorted({c["front"][-1]["layers"][1] for c in lay["channels"]})
    print(f"L₀ = {lay['l0']}" + (f"（各链前段分别到第 {ends} 层）" if len(ends) > 1 else "")
          + f"，布局已存 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
