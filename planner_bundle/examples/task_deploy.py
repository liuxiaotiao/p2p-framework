#!/usr/bin/env python3
"""把文档第二部分的算法，跑在**真实数据**上。

    python examples/task_deploy.py --data ./task --tasks gsm8k=3,mbpp=5 \
        --coverage 0.90 --save-spec deploy.json

输入三样东西，全是量出来的、不是编的：

* `*_expert_activation.csv` —— 逐层逐专家的激活（Qwen3-Next-80B，48 层 × 512 专家）
* `topo_fabric_mbps.json`   —— 15 节点的算力/显存/带宽/传播时延
* 模型 config                —— 决定内存形状与层型

产出：L₀、逐 task 的后段驻留集、逐节点的加载清单、前后段连线。

它与 `deploy/control.py` 的分工：那个是**在线**跑（探测真机、下发清单），
这个是**离线**跑（数据已经在手上，只算放置）。两者产出同一种
`DeploymentManifest`，所以算完可以直接 `--save-spec` 交给 `deploy/run.py` 部署。

p(L₀) 是从数据里**算出来**的，不是假设的
------------------------------------------
文档 III.5.3 用一条 p(L₀) 曲线（用前 L₀ 层能不能认出 task）来选切点，但没说
那条曲线从哪来。这里从激活数据直接推：两个 task 在每层的门控质量分布差多少
（Bhattacharyya 距离），逐层累加，转成两类等先验下的判别准确率下界。

各层近似独立是个**简化**：真实的路由沿层相关（前面选了什么会影响后面），
所以累加会**高估**可分性。要更准就得逐请求的激活轨迹，而 CSV 只有聚合量。
这条曲线因此是「乐观上界」，用它选出的 L₀ 偏小 —— 保守起见该往大了取一点。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from p2pmoe.planner.experts import ExpertPlacement, build_placement, union_placement
from p2pmoe.planner.from_data import FabricOracle, load_activation_csv, load_topology
from p2pmoe.planner.hf_config import granularity_verdict, model_spec_from_hf
from p2pmoe.planner.network import MeasurementCache
from p2pmoe.planner.pipeline import PlanningError, plan
from p2pmoe.planner.static_pairing import assign_static_pairs
from p2pmoe.planner.types import PlannerConfig, TaskProfile

# Qwen3-Next-80B-A3B 的 config（取自 HF 的 config.json）
QWEN3_NEXT_80B = {
    "architectures": ["Qwen3NextForCausalLM"], "model_type": "qwen3_next",
    "num_hidden_layers": 48, "num_attention_heads": 16, "num_key_value_heads": 2,
    "head_dim": 256, "full_attention_interval": 4,
    "linear_num_value_heads": 32, "linear_num_key_heads": 16,
    "linear_value_head_dim": 128, "linear_key_head_dim": 128,
    "linear_conv_kernel_dim": 4, "num_experts": 512, "num_experts_per_tok": 10,
    "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "hidden_size": 2048, "intermediate_size": 5120, "vocab_size": 151936,
    "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "norm_topk_prob": True,
}


L0_HINT = 8
"""打印覆盖率时从第几层之后算（前段装全，前 8 层不受驻留集影响）。"""


def _model_config(arg: str | None) -> tuple[dict, str]:
    """--config → (HF config 字典, 名字)。路径、预置名、或默认的 Qwen3-Next。"""
    from p2pmoe.planner.hf_config import PRESETS

    if not arg:
        return QWEN3_NEXT_80B, "qwen3-next-80b"
    if arg in PRESETS:
        return dict(PRESETS[arg]), arg
    p = Path(arg)
    if p.is_dir():
        p = p / "config.json"
    if not p.exists():
        raise SystemExit(f"--config {arg}：既不是文件也不是预置名（预置有 {sorted(PRESETS)}）")
    return json.loads(p.read_text(encoding="utf-8")), p.parent.name


def _gpu_key(name: str) -> str:
    s = str(name).upper().replace(" ", "")
    for w in ("NVIDIA", "QUADRO", "TESLA"):
        s = s.replace(w, "")
    return "RTX6000" if s.startswith("RTX") else s


def by_gpu_type(meas: dict, table: dict, topo) -> dict:
    """{真集群节点: 值} → {拓扑节点: 同型号实测的均值}。值是数（ms/层）或数的字典（显存表）。

    合成拓扑（sim64/）的节点编号和真集群无关：N01 在那里可能是 T4。按编号直接套会把 A30 的实测
    套到 T4 上 —— 只能按型号（拓扑的 role ↔ 实测表的 gpu 名）对。"""
    gpu_of = {n: _gpu_key(v.get("gpu", "")) for n, v in table.get("per_node", {}).items()}
    groups: dict[str, list] = {}
    for n, v in meas.items():
        if gpu_of.get(n):
            groups.setdefault(gpu_of[n], []).append(v)
    out = {}
    for node in topo.nodes:
        vs = groups.get(_gpu_key(node.tier))
        if not vs:
            continue
        if isinstance(vs[0], dict):
            m = {}
            for f in vs[0]:
                xs = [x.get(f) for x in vs]
                m[f] = (float(np.mean(xs)) if all(isinstance(x, (int, float)) and x is not None
                                                  and not isinstance(x, bool) for x in xs)
                        else xs[0])
            out[node.id] = m
        else:
            out[node.id] = float(np.mean(vs))
    missing = sorted({_gpu_key(n.tier) for n in topo.nodes} - set(groups))
    if missing:
        print(f"  ⚠ 实测表里没有 {missing} 型号 —— 这些节点退回拓扑的理论值")
    return out


def rule(t: str) -> None:
    print(f"\n\033[1m{t}\033[0m\n" + "─" * 78)


def identifiability(profiles: dict[str, "object"], n_layers: int) -> np.ndarray:
    """p(L₀)：用前 L₀ 层的激活特征区分各 task 的准确率下界。

    两两之间算 Bhattacharyya 距离逐层累加，取**最难分的那一对**（下界要对
    最坏情况成立），再用 Chernoff 界 P(err) ≤ ½·exp(−D_B) 转成准确率。
    """
    names = sorted(profiles)
    worst = np.full(n_layers, np.inf)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa = np.array([profiles[a].at(l + 1) for l in range(n_layers)])
            pb = np.array([profiles[b].at(l + 1) for l in range(n_layers)])
            bc = np.sqrt(pa * pb).sum(1)                    # 逐层 BC
            worst = np.minimum(worst, np.cumsum(-np.log(np.clip(bc, 1e-12, 1))))
    return 1.0 - 0.5 * np.exp(-worst)


def knee(x: np.ndarray, y: np.ndarray) -> int:
    """最大弦距法找膝点：曲线上离首末连线最远的那点。"""
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    d = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / np.hypot(y1 - y0, x1 - x0)
    return int(d.argmax())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./task", help="放 CSV 与 topo JSON 的目录")
    ap.add_argument("--tasks", default="gsm8k=3,mbpp=5",
                    help="task 名与到达率比，如 'gsm8k=3,mbpp=5'")
    ap.add_argument("--coverage", type=float, default=0.90,
                    help="后段每层保留多少激活质量")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--dtype-bytes", type=int, default=2)
    ap.add_argument("--reserve-gb", type=float, default=1.0)
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--l0", type=int, default=None, help="强制切点（默认让规划器选）")
    ap.add_argument("--min-l0", type=int, default=None,
                    help="切点下限。前段出口的识别器要看前 N 层时用它：task 选择器 "
                         "selector_body_L8 要 --min-l0 8，否则 tail(f) 拿不到第 8 层的统计")
    ap.add_argument("--expert-sets", type=Path, default=None,
                    help="直接用外部给定的逐层驻留集（如 expert_sets_90_union.json），"
                         "不再按 --coverage 从激活画像里取。CSV 仍用来算 p(L₀) 与实际覆盖率")
    ap.add_argument("--expert-set-key", default="union", choices=("union", "prefill", "decode"),
                    help="expert_sets 文件里用哪一套：union = prefill ∪ decode（默认）")
    ap.add_argument("--save-profile", type=Path, default=None,
                    help="把后段驻留集存成 control --profile 认的 id 格式")
    ap.add_argument("--exhaustive-short", action="store_true",
                    help="求解器额外精确枚举 0/1 跳放置，修 beam 截断漏解（PlannerConfig."
                         "exhaustive_short）。Qwen3-30B-A3B 的 L₀=8 规划不开会失败")
    ap.add_argument("--beam-legacy", action="store_true",
                    help="用修复前的 beam（完整解与半成品同榜截断）。只为复现旧方案；"
                         "见 PlannerConfig.beam_legacy")
    ap.add_argument("--build-order", default="bottleneck", choices=("bottleneck", "constrained"),
                    help="Step 3 各池建后段的先后：bottleneck = 公平比最低的池先建（默认）；"
                         "constrained = 形态最少的池先建（2026-10-27 之前的默认，原样重出旧方案时用）")
    ap.add_argument("--build-interleave", action="store_true",
                    help="Step 3 按轮次交错建段：各池先各建第 1 条，再各建第 2 条（池的先后仍按 --build-order）")
    ap.add_argument("--front-full", action="store_true",
                    help="前段每层装**全部**专家，不按并集裁。前段出口接 task 选择器时要它："
                         "选择器是按完整模型的路由训练的（SELECTOR_USAGE.md：前 8 层不屏蔽），"
                         "前段缺专家会让后面几层的路由、也就是特征整体偏掉")
    ap.add_argument("--back-full", action="store_true",
                    help="后段每层也装**全部**专家（不裁剪，完整模型）。做「不裁专家」的对照组用；"
                         "后段驻留量变成 40 层 × 全部专家，每条后段要多占节点")
    ap.add_argument("--config", default=None,
                    help="模型：config.json 的路径，或预置名（qwen3-30b-a3b 等，见 "
                         "planner/hf_config.PRESETS）。默认 Qwen3-Next-80B-A3B")
    ap.add_argument("--jitter-frac", type=float, default=0.0,
                    help="人为注入与 p50 成比例的抖动做敏感性分析。"
                         "拓扑本身没有抖动维度 —— 默认 0，见 from_data.FabricOracle")
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--j-cap", type=float, default=30.0)
    ap.add_argument("--w-cap", type=float, default=None,
                    help="公共带上沿 w_cap（ms，前段出口 → 后段入口的 p50 上限）。默认按比例锚 "
                         "ρ_w × 典型跳 p50 算；给了它就直接用这个值，--rho-w 不再起作用")
    ap.add_argument("--rho-w", type=float, default=None,
                    help="w_cap 的比例锚 ρ_w（PlannerConfig.rho_w，默认 1.5）：w_cap = ρ_w × 典型跳 p50")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--hop-slack", type=int, default=1,
                    help="链长上限：段的跳数 ≤ 整数下界 hops_min（按段大小算）+ 此值；"
                         "负数表示不限（PlannerConfig.max_hops_slack）")
    ap.add_argument("--rent-policy", default="none",
                    choices=("none", "smallest_sufficient", "largest"),
                    help="影子租金 R_F（后段建段时给前段预留节点）：none = 不预留（默认，前段压到每台都放得下）；"
                         "largest = 文档 III.8.4（内存最大的 N 台）；smallest_sufficient = 够装前段的最小 N 台"
                         "（2026-10-20 之前的默认，原样重出旧方案时加 --rent-policy smallest_sufficient）")
    ap.add_argument("--endpoint-w", type=float, default=None,
                    help="后段端点项权重（PlannerConfig.endpoint_w，默认 1.0）；0 = 文档原始目标函数")
    ap.add_argument("--topo", type=Path, default=None,
                    help="拓扑 JSON（默认 --data 目录里的 topo_fabric_mbps.json），如合成的 "
                         "sim64/topo_00.json。给了它，--layer-times 的实测就**按 GPU 型号**套到"
                         "拓扑节点上（实测表的节点编号是真集群的，与合成拓扑的编号无关）")
    ap.add_argument("--layer-times", type=Path, default=None,
                    help="逐层实测（p2pmoe.deploy.layer_bench merge 的产物）：用实测的 ms/层 "
                         "代替拓扑 compute_capacity 推出来的相对值")
    ap.add_argument("--layer-time-key", default="decode@1024",
                    help="取实测表里哪一列：decode@<上下文长度> 或 prefill@<token 数>")
    ap.add_argument("--balance-memory", action="store_true",
                    help="出清单前在原来那几台上重新切层：计算时延不变，让每条段上剩余显存最少的那台尽量宽松"
                         "（给 vLLM 留 KV cache；PlannerConfig.balance_memory）")
    ap.add_argument("--mla-kv", choices=("expanded", "latent"), default="expanded",
                    help="MLA 模型（GLM-4.7-Flash）的 KV 口径：expanded = 本框架的执行层（按头展开后的 K/V，"
                         "每 token 每层 20KiB）；latent = vLLM（只存压缩向量 kv_lora_rank + qk_rope，1152B）")
    ap.add_argument("--theory-times", action="store_true",
                    help="计算项用理论值（拓扑 compute_capacity 反比，A30 = 0.35ms/层）而不用 --layer-times 的实测；"
                         "--layer-times 此时只用来取 --measured-mem 的显存实测")
    ap.add_argument("--measured-mem", action="store_true",
                    help="用 --layer-times 文件里的实测显存（整卡容量、CUDA context、激活峰值、"
                         "分配器开销比）定每台可用量，并把前段词嵌入、后段输出头算进首尾那台；"
                         "此时 --reserve-gb 不再使用")
    ap.add_argument("--mem-margin-gb", type=float, default=0.5,
                    help="--measured-mem 时每台再额外留的余量（GB）")
    ap.add_argument("--kv-reserve-gb", type=float, default=None,
                    help="--measured-mem 时每台固定留给 KV cache 的显存（GB），剩下的全给权重；"
                         "给了它 KV 就不再按 --ctx 逐层算进段驻留")
    ap.add_argument("--mem-prefill-tokens", type=int, default=None,
                    help="--measured-mem 时按多长的 prompt 留激活峰值（取实测里不小于它的最短一档）；"
                         "默认取量过的最长一档。KV 按 --ctx（prompt + 生成的总长）算")
    ap.add_argument("--theta", type=float, default=1.0,
                    help="Step 2 的折扣 θ：可建通道数 = ⌊θ × 显存配平上限⌋。默认 1.0 = 不打折；"
                         "文档初值 0.8。2026-10-20 之前的方案都是 0.8，原样重出时加 --theta 0.8")
    ap.add_argument("--avail", type=float, default=1.0,
                    help="各节点可用率 r_v（稳定性项 μ·Σ(−ln r_v) 用）。默认 1.0 = 不计稳定性罚；"
                         "2026-10-20 之前的方案都是 0.95，原样重出时加 --avail 0.95")
    ap.add_argument("--fill-idle", action="store_true",
                    help="主流程之后补位：提拔备胎、用空闲节点加通道、剩下的分摊到显存最紧的段，"
                         "让每台节点都有活干。补位段不过公共带（见 planner/fill.py）")
    ap.add_argument("--fill-greedy", action="store_true",
                    help="补位配前段时不向前看（2026-10-27 之前的行为）：总取最快的前段，"
                         "哪怕它让剩下的节点凑不出下一条通道")
    ap.add_argument("--front-first", action="store_true",
                    help="单前段的「先定前段」版本：先按计算定前段，围绕它按轮次选后段首节点、"
                         "再按轮次从首节点建链，之后照常按组收紧（隐含 --single-front）")
    ap.add_argument("--chain-beam", action="store_true",
                    help="--front-first 从首节点建链时用 beam（默认用精确放置）")
    ap.add_argument("--balance-by-round", action="store_true",
                    help="后段按轮次分组收紧：所有 task 的第 1 条一起平衡、第 2 条一起平衡……；"
                         "--single-front 时自动打开")
    ap.add_argument("--balance-global", action="store_true",
                    help="后段收紧不分组：全部后段一起平衡，目标区间取全体后段时延的中位 ± β"
                         "（不按 task、也不按轮次）")
    ap.add_argument("--balance-mix", action="store_true",
                    help="收紧之后把快卡、慢卡混编进每条后段，拉齐全体后段时延（快段会变慢）；"
                         "只在已被后段占用的节点之间重分")
    ap.add_argument("--balance-mix-tasks", action="store_true",
                    help="混编之后再做任务间拉平（慢链不集中到一个任务；可借空闲节点组三机链），隐含 --balance-mix")
    ap.add_argument("--no-back-rebalance", action="store_true",
                    help="对照组：后段建完不做再平衡（跳过两轮筛 tighten_lex 与混编）；前段及 Step 4–6 照旧")
    ap.add_argument("--mix-slack", type=float, default=0.15,
                    help="任务间拉平时单条后段允许比混编后的最慢值再慢多少（比例，默认 0.15）")
    ap.add_argument("--form-extra-nodes", type=int, default=0,
                    help="Step 1 估条数时也算比最少台数多几台的段形态（默认 0）；1 = 三机后段也算，"
                         "RTX6000 / T4 才会被用来多建通道")
    ap.add_argument("--exact-fallback", action="store_true",
                    help="逐条建后段时 beam 建不出，就用精确放置（planner/exact.py）再试一次；"
                         "beam 建得出的方案不变（PlannerConfig.exact_fallback）")
    ap.add_argument("--tighten-exact", action="store_true",
                    help="两轮筛收紧时用精确放置重建段（planner/exact.py），不用 beam；--single-front 时自动打开")
    ap.add_argument("--single-front", action="store_true",
                    help="只建一条前段、放一台节点，所有请求共用；后段照旧建并收紧均衡，"
                         "不做公共带 / 超建 / 回环裁剪（PlannerConfig.single_front）")
    ap.add_argument("--front-max-nodes", type=int, default=None,
                    help="前段最多几台节点；1 = 前段一律单节点（默认不另设，只受 --hop-slack 约束）")
    ap.add_argument("--quota-equal", action="store_true",
                    help="Step 2 按 task 均分：每个 task ⌊N_work / task 数⌋ 条（不按 λ）；"
                         "之后照原算法建段、盲绑任意组合")
    ap.add_argument("--raw-fill", action="store_true",
                    help="六步之后用剩下的节点建原始模型路径：后段装全部专家进共享池 any，"
                         "前段并入前段池（planner/raw.py）。与 --fill-idle 二选一")
    ap.add_argument("--save-plan", type=Path, default=None)
    ap.add_argument("--save-spec", type=Path, default=None,
                    help="导出 deploy/run.py 能吃的布局文件")
    args = ap.parse_args()
    if args.fill_idle and args.raw_fill:
        raise SystemExit("--fill-idle 与 --raw-fill 二选一（都是给剩下的节点派活）")
    if args.kv_reserve_gb is not None and args.kv_reserve_gb < 0:
        raise SystemExit(f"--kv-reserve-gb 不能为负，收到 {args.kv_reserve_gb}")

    D = Path(args.data)
    hf_cfg, model_name = _model_config(args.config)
    pairs = [x.split("=") for x in args.tasks.split(",")]
    weights = {k.strip(): float(v) for k, v in pairs}
    tot = sum(weights.values())
    lam = {k: v / tot for k, v in weights.items()}

    # ---------------- 1. 数据 ---------------- #
    rule("1. 读数据")
    profiles, diags = {}, {}
    for name in lam:
        f = D / f"{name}_expert_activation.csv"
        if not f.exists():
            raise SystemExit(f"找不到 {f}")
        try:
            profiles[name], diags[name] = load_activation_csv(f, task=name, phase=args.phase)
        except ValueError as e:
            if args.phase == "decode" and "全为 0" in str(e):
                raise SystemExit(
                    f"{f} 的 decode 列是空的 —— 多半是 probe_to_data.py 从只跑 prefill 的"
                    f"统计转来的。加 --phase prefill") from e
            raise
        d = diags[name]
        warn = ""
        if d["n_suspect"]:
            sh = max(d["suspect_count_share"].values())
            warn = (f"   ⚠ {d['n_suspect']} 个格子「计数非零但权重是 NaN」"
                    f"（专家 {d['suspect_experts'][:4]}…，最多占该层 {sh:.0%} 的计数）"
                    f"—— 采集端的 bug，这些专家会被当成没激活")
        print(f"  {name:<8} {d['n_layers']} 层 × {d['n_experts']} 专家，{args.phase} 相{warn}")
    if not 0 < args.theta <= 1:
        raise SystemExit(f"--theta 要在 (0, 1] 里，收到 {args.theta}")
    if not 0 < args.avail <= 1:
        raise SystemExit(f"--avail 要在 (0, 1] 里，收到 {args.avail}")
    topo = load_topology(args.topo or D / "topo_fabric_mbps.json", d_model=int(hf_cfg["hidden_size"]),
                         dtype_bytes=args.dtype_bytes,
                         # 标称显存 + --kv-reserve-gb：KV 预留直接从每台的标称可用量里扣
                         reserve_gb=args.reserve_gb + ((args.kv_reserve_gb or 0.0)
                                                       if not args.measured_mem else 0.0),
                         avail=args.avail)
    if args.layer_times:
        from p2pmoe.deploy.layer_bench import per_node_ms
        from p2pmoe.planner.from_data import apply_layer_times

        table = json.loads(args.layer_times.read_text(encoding="utf-8"))
        meas = per_node_ms(table, args.layer_time_key)
        if not meas:
            raise SystemExit(f"{args.layer_times} 里没有 {args.layer_time_key} 这一列；"
                             f"有的是 {table.get('keys')}")
        if args.topo:
            meas = by_gpu_type(meas, table, topo)
            print(f"  实测按 GPU 型号套到 {args.topo} 的 {len(meas)} 台节点上"
                  f"（同型号实测的均值；实测表的节点编号是真集群的）")
        if args.theory_times:
            print(f"  计算项   用理论值（拓扑 compute_capacity 反比；--theory-times，"
                  f"实测 {args.layer_time_key} 只列出来对照，不参与规划），ms/层：")
            for n in topo.nodes:
                m = meas.get(n.id)
                ms = f"{float(m):>7.3f}" if m is not None else "     —"
                print(f"           {n.id:<5}{n.tier:<9} {n.ms_per_layer:>7.3f}   （实测 {ms}）")
        else:
            topo, rows = apply_layer_times(topo, meas)
            print(f"  计算项   用逐层实测 {args.layer_times}（{args.layer_time_key}，ms/层）：")
            for nid, tier, old_v, new_v, src in rows:
                print(f"           {nid:<5}{tier:<9} {old_v:>7.3f} → {new_v:>7.3f}  {src}")
        if args.measured_mem:
            from p2pmoe.deploy.layer_bench import per_node_memory
            from p2pmoe.planner.from_data import apply_layer_memory

            mem = {k: v for k, v in per_node_memory(table, args.mem_prefill_tokens).items()
                   if v.get("total_gb")}
            if args.topo:
                mem = by_gpu_type(mem, table, topo)
            if not mem:
                raise SystemExit(f"{args.layer_times} 里没有显存实测（旧版 layerbench 的结果？重跑一次）")
            topo, mrows = apply_layer_memory(topo, mem, margin_gb=args.mem_margin_gb,
                                             kv_reserve_gb=args.kv_reserve_gb or 0.0)
            ats = sorted({v.get("prefill_extra_at") for v in mem.values()} - {None})
            kvs = (f"KV 每台固定留 {args.kv_reserve_gb:g}GB（不再按上下文逐层计入）"
                   if args.kv_reserve_gb is not None else f"KV 按上下文 {args.ctx}")
            print(f"  显存     用实测（GB=1e9），激活峰值按 prompt {ats} token，{kvs}；"
                  f"每台可用量（原「标称 − {args.reserve_gb}」→ 实测）：")
            for nid, tier, old_v, new_v, src in mrows:
                print(f"           {nid:<5}{tier:<9} {old_v:>7.2f} → {new_v:>7.2f}  {src}")
    elif args.measured_mem:
        raise SystemExit("--measured-mem 要配 --layer-times <layerbench 的结果>")
    v = np.array(list(topo.p50_ms.values()))
    tiers = {}
    for n in topo.nodes:
        tiers.setdefault((n.tier, n.mem_gb), []).append(n.id)
    print(f"  拓扑     {len(topo.nodes)} 节点 / {topo.reachable_pairs} 个有向对；"
          f"单向 p50 {v.min():.2f}–{v.max():.2f}ms（中位 {np.median(v):.2f}）")
    for (t, m), ids in sorted(tiers.items(), key=lambda kv: -kv[0][1]):
        print(f"           {t:<8} {m:.0f}GB × {len(ids)}  {ids}")
    if args.jitter_frac == 0:
        print("  ⚠ 拓扑没有抖动维度（只有确定的传播时延）→ 尾闸与抖动闸恒定通过，"
              "\n    规划出的通道数偏乐观。--jitter-frac 可注入抖动做敏感性分析。")

    # ---------------- 2. 模型 ---------------- #
    rule("2. 模型")
    spec, info = model_spec_from_hf(hf_cfg, name=model_name,
                                    ctx_max=args.ctx, dtype_bytes=args.dtype_bytes)
    if args.mla_kv == "latent":
        if not hf_cfg.get("kv_lora_rank"):
            raise SystemExit("--mla-kv latent 只对 MLA 模型有意义（config 里要有 kv_lora_rank）")
        import dataclasses

        # vLLM 的 MLA 缓存：每 token 每层存 kv_lora_rank + qk_rope_head_dim 个元素（ModelSpec 的
        # KV 公式是 ctx × 2 × kv_dim × bytes，所以 kv_dim 取一半）
        lat = int(hf_cfg["kv_lora_rank"]) + int(hf_cfg["qk_rope_head_dim"])
        spec = dataclasses.replace(spec, kv_dim=lat / 2)
        print(f"  KV 口径  MLA 压缩向量（vLLM）：每 token 每层 {lat * args.dtype_bytes}B")
    if args.kv_reserve_gb is not None and not args.measured_mem:
        print(f"  显存     标称（topo 的 memory_capacity）− 预留 {args.reserve_gb:g}GB − KV 预留 "
              f"{args.kv_reserve_gb:g}GB；词嵌入 / 输出头计入首尾两台（没有 layerbench 时的保守口径）")
    if args.measured_mem or args.kv_reserve_gb is not None:
        # 首尾两台各多装一张 vocab × d_model 的表：前段 head 的词嵌入、后段 tail 的输出头（+ norm）
        import dataclasses

        emb = int(hf_cfg["vocab_size"]) * int(hf_cfg["hidden_size"]) * args.dtype_bytes / 1e9
        spec = dataclasses.replace(spec, embed_gb=emb,
                                   lm_head_gb=emb + int(hf_cfg["hidden_size"]) * args.dtype_bytes / 1e9)
        if args.kv_reserve_gb is not None:
            # KV 已经在每台的可用量里整块扣掉了，段驻留里不再逐层算
            kv_tok = spec.kv_gb_per_layer / max(spec.ctx_max, 1) * 1e9
            spec = dataclasses.replace(spec, ctx_max=0)
            print(f"  KV       每台固定留 {args.kv_reserve_gb:g}GB（每 token 每层 {kv_tok:.0f}B；"
                  f"放 30 层的节点约可容 {args.kv_reserve_gb * 1e9 / (kv_tok * 30):,.0f} token）")
        print(f"  首尾额外 前段 head 词嵌入 {spec.embed_gb:.3f}GB，后段 tail 输出头 {spec.lm_head_gb:.3f}GB（已计入）")
    if spec.dense_layers and all(p.n_layers + len(spec.dense_layers) == info.n_layers
                                 for p in profiles.values()):
        from p2pmoe.planner.from_data import pad_dense_layers

        profiles = {u: pad_dense_layers(p, spec.dense_layers, info.n_layers)
                    for u, p in profiles.items()}
        dl = sorted(spec.dense_layers)
        print(f"  dense 层 {dl}（没有路由专家，每层 {dict(spec.dense_layer_gb)[dl[0]]:.3f}GB）："
              f"激活统计只有 {info.n_layers - len(dl)} 个 MoE 层 → 对齐到模型的第 "
              f"{len(dl) + 1}–{info.n_layers} 层，dense 层按均匀分布补（不参与识别）")
    bad = [u for u, p in profiles.items()
           if (p.n_layers, p.n_experts) != (info.n_layers, info.n_experts)]
    if bad:
        p = profiles[bad[0]]
        raise SystemExit(
            f"激活统计是 {p.n_layers} 层 × {p.n_experts} 专家，模型 {model_name} 是 "
            f"{info.n_layers} × {info.n_experts} —— 不是同一个模型的统计。"
            f"换模型用 --config（如 --config qwen3-30b-a3b）")
    print(f"  {info.summary()}")
    print(f"  混合层：{sum(1 for t in info.layer_types if t=='linear_attention')} 线性 "
          f"+ {sum(1 for t in info.layer_types if t=='full_attention')} 标准；"
          f"全模型 {info.total_gb:.1f}GB")
    ok, why = granularity_verdict(info)
    print(f"  {'✓' if ok else '✗'} {why}")

    # ---------------- 3. 拐点 ---------------- #
    rule("3. 前段该到哪一层：p(L₀) 与拐点")
    L = info.n_layers
    acc = identifiability(profiles, L)
    if args.expert_sets:
        from p2pmoe.planner.from_data import load_expert_sets
        plc, es_info = load_expert_sets(
            args.expert_sets, key=args.expert_set_key, tasks=sorted(lam),
            n_layers=info.n_layers, n_experts=info.n_experts, min_experts=info.top_k,
            profiles=profiles, dense_layers=spec.dense_layers)
        print(f"  驻留集来自 {args.expert_sets}（{args.expert_set_key}；"
              f"{es_info.get('rule') or ''}）")
        for u, p in sorted(plc.items()):
            m = es_info["per_task"][u]
            cov = np.mean(p.achieved_coverage[L0_HINT:]) if p.achieved_coverage else 0
            print(f"    {u:<10} 层均 {m['mean_size']:.1f}/{info.n_experts}；"
                  f"{args.phase} 相质量覆盖（第 {L0_HINT + 1} 层起均值）{cov:.3f}"
                  f"（{m['coverage_src']}）"
                  + (f"；来源 {m.get('source')}，decode {m.get('decode_mode')}"
                     if m.get("source") else ""))
    else:
        plc = {u: build_placement(p, args.coverage) for u, p in profiles.items()}
    if args.back_full:
        from p2pmoe.planner.experts import full_placement
        plc = {u: full_placement(L, info.n_experts, name=u) for u in plc}
        print(f"  后段装全部 {info.n_experts} 个专家/层（--back-full）：不裁剪，各 task 的后段内容相同")
    uni_sz = np.array([len(union_placement(list(plc.values())).at(l + 1)) for l in range(L)])
    k_acc = knee(np.arange(1, L + 1, dtype=float), acc) + 1
    print(f"  {'L₀':>3} {'p(L₀)≥':>8} {'边际增益':>9} {'本层前段并集':>12} {'累积':>8}")
    cum = np.cumsum(uni_sz)
    prev = 1.0 / (len(lam) or 1)
    for l in range(1, min(L, 18) + 1):
        g = acc[l - 1] - prev
        prev = acc[l - 1]
        star = " ← 膝点" if l == k_acc else ""
        print(f"  {l:>3} {acc[l-1]:>7.2%} {g:>+9.2%} {uni_sz[l-1]:>12} {cum[l-1]:>8}{star}")
    print(f"\n  膝点（最大弦距法）：L₀ = {k_acc}，此时 p ≥ {acc[k_acc-1]:.2%}")
    print(f"  达到 99% 需要 L₀ = {int(np.argmax(acc>=0.99))+1}；"
          f"99.9% 需要 L₀ = {int(np.argmax(acc>=0.999))+1}")
    sep = [len(plc[u].at(l+1)) for u in plc for l in range(L)]
    print(f"  各 task 单独装：层均 {np.mean(sep):.0f}/{info.n_experts}；"
          f"并集层均 {uni_sz.mean():.0f} → 共用比各装省 "
          f"{1 - uni_sz.sum()/sum(sep):.1%}")

    # ---------------- 4. 规划 ---------------- #
    rule("4. 六步流水线（II.4）")
    uni = union_placement(list(plc.values()))
    tasks = [TaskProfile(name=u, lam=lam[u],
                         experts_per_layer=plc[u].as_experts_per_layer(),
                         placement=plc[u]) for u in sorted(lam)]
    cfg = PlannerConfig(eta=args.eta, beta=1.3, j_cap_ms=args.j_cap, theta=args.theta,
                        kappa_over=0.3, n_standby=0, seed=args.seed,
                        fill_idle=args.fill_idle,
                        quota_equal=args.quota_equal,
                        front_max_nodes=args.front_max_nodes,
                        single_front=args.single_front,
                        balance_memory=args.balance_memory,
                        tighten_exact=args.tighten_exact,
                        exact_fallback=args.exact_fallback,
                        balance_by_round=args.balance_by_round,
                        balance_global=args.balance_global,
                        balance_mix=args.balance_mix,
                        form_extra_nodes=args.form_extra_nodes,
                        balance_mix_tasks=args.balance_mix_tasks,
                        mix_slack=args.mix_slack,
                        back_rebalance=not args.no_back_rebalance,
                        front_first=args.front_first,
                        chain_beam=args.chain_beam,
                        raw_fill=args.raw_fill,
                        exhaustive_short=args.exhaustive_short,
                        beam_legacy=args.beam_legacy,
                        build_order=args.build_order,
                        build_interleave=args.build_interleave,
                        fill_lookahead=not args.fill_greedy,
                        max_hops_slack=None if args.hop_slack < 0 else args.hop_slack)
    if args.endpoint_w is not None:
        cfg.endpoint_w = args.endpoint_w
    if args.rho_w is not None:
        cfg.rho_w = args.rho_w
    if args.w_cap is not None:
        cfg.w_cap_ms = args.w_cap
    oracle = FabricOracle(topo, jitter_frac=args.jitter_frac)
    net = MeasurementCache(oracle, k=cfg.k_probe, j_cap_ms=cfg.j_cap_ms,
                           k_gate=cfg.k_gate)
    p_curve = {l: float(acc[l - 1]) for l in range(1, L)}
    if args.l0:
        # choose_l0 遍历的就是 p_curve 的键 —— 只留一个即等于强制切点
        if args.min_l0 and args.l0 < args.min_l0:
            raise SystemExit(f"--l0 {args.l0} < --min-l0 {args.min_l0}")
        p_curve = {args.l0: p_curve[args.l0]}
        if p_curve[args.l0] < 0.80:
            # 切点是人给定的：识别率低于 0.8 只报出来，不拦（拦了就没法按指定切点规划）
            print(f"  ⚠ L₀ = {args.l0} 时按激活直方图的可识别率只有 {p_curve[args.l0]:.1%}"
                  f"（< 80%）—— 前段出口靠前 {args.l0} 层判 task，误判会多")
    elif args.min_l0:
        p_curve = {l: v for l, v in p_curve.items() if l >= args.min_l0}
        print(f"  切点下限 L₀ ≥ {args.min_l0}（前段出口的识别器要看前 {args.min_l0} 层）")
    front_plc = uni
    if args.front_full:
        from p2pmoe.planner.experts import full_placement
        front_plc = full_placement(L, info.n_experts)
        print(f"  前段装全部 {info.n_experts} 个专家/层（--front-full），不用并集")
    try:
        res = plan(topo.nodes, spec, tasks, front_plc, net, cfg, p_curve,
                   p_min=0.0 if args.l0 else 0.80,
                   rent_policy=args.rent_policy)
    except PlanningError as e:
        for line in e.log:
            print("  " + line)
        print(f"\n规划失败：{e}")
        return 2
    man = res.manifest
    for line in res.log:
        print("  " + line)

    rule("5. 结果")
    print(f"  L₀ = {res.l0}（前段 1..{res.l0}，后段 {res.l0+1}..{L}）")
    print(f"  配额 {res.quota}（目标比 {dict((k, round(v,3)) for k,v in lam.items())}）")
    print(f"  前段 {len(res.fronts_final)} 条：{[s.label() for s in res.fronts_final]}")
    for u, segs in sorted(res.backs.items()):
        print(f"  后段 {u}: {len(segs)} 条 {[s.label() for s in segs]}")
    print(f"  组合矩阵 {len(man.pairings)} 组；清单校验 "
          f"{'通过' if man.ok else f'未通过 {man.violations[:2]}'}")
    used = {p.node for p in man.nodes}
    print(f"  上岗 {len(used)}/{len(topo.nodes)} 台"
          + (f"；备胎 {man.standby_fronts}" if man.standby_fronts else "")
          + (f"；仍空闲 {man.idle}" if man.idle else "")
          + (f"；未分配 {sorted({n.id for n in topo.nodes} - used)}"
             if not (args.fill_idle or args.raw_fill) and len(used) < len(topo.nodes) else ""))
    if man.warnings:
        print(f"  ⚠ {len(man.warnings)} 条警告（"
              + ("原始模型路径" if args.raw_fill else "补位段")
              + "不在公共带内，已知代价），"
              f"首条：{man.warnings[0]}")

    wiring = assign_static_pairs(res.fronts_final, res.backs, net, k=cfg.k_audit)
    print(f"\n  静态链路：{wiring.summary()}")
    for i, p in enumerate(wiring.pairs):
        print(f"    ch{i}  {p.task:<7} {p.front_id}{tuple(p.front.nodes)} → "
              f"{p.back_id}{tuple(p.back.nodes)}   组合 p50 {p.t50:.1f}ms")

    print(f"\n  {'节点':<6}{'角色':<16}{'层':<10}{'专家数':>7}{'权重GB':>9}{'合计GB':>9}")
    for p in man.nodes:
        n = next(x for x in topo.nodes if x.id == p.node)
        seg = man.segments.get(p.segment, {})
        tag = {"promoted": "  ← 备胎提拔", "fill": "  ← 补位新建",
               "raw": "  ← 原始模型路径"}.get(seg.get("origin"), "")
        if p.node in seg.get("spread_nodes", ()):
            tag = "  ← 补位分摊"
        print(f"  {p.node:<6}{p.role:<16}{p.layer_range[0]}–{p.layer_range[1]:<7}"
              f"{sum(len(l.experts) for l in p.layers):>7}"
              f"{p.weight_gb:>9.2f}{p.total_gb:>9.2f}   / {n.mem_gb:.0f}GB{tag}")

    if not man.ok:
        # 校验没过的清单（节点复用、层没接上、内存超……）部署下去只会在节点上出事，
        # 而且症状很难查（两条请求在同一台上互相污染 KV）—— 不存，直接失败。
        print(f"\n  ✗ 清单校验未通过，不保存：")
        for v in man.violations:
            print(f"      {v}")
        return 3
    if args.save_plan:
        args.save_plan.write_text(man.to_json(), encoding="utf-8")
        print(f"\n  清单已存 {args.save_plan}")
    if args.save_profile:
        args.save_profile.write_text(json.dumps({"format": "ids", "tasks": {
            u: [sorted(p.at(l)) for l in range(1, p.n_layers + 1)]
            for u, p in sorted(plc.items())}}), encoding="utf-8")
        print(f"  驻留集已存 {args.save_profile}（id 格式，给 control --profile）")
    if args.save_spec:
        by_seg = {}
        for p in man.nodes:
            by_seg.setdefault(p.segment, []).append(p)
        chans = []
        for f, (b, u) in sorted(wiring.as_map().items()):
            def side(sid):
                ps = sorted(by_seg[sid], key=lambda x: x.position)
                return [{"node": x.node, "layers": list(x.layer_range)} for x in ps]
            chans.append({"front": side(f), "back": side(b), "task": u})
        exp = {"model_dir": "/data/qwen3-next-part", "channels": chans,
               "experts": {}}
        for u, segs in res.backs.items():
            pass
        args.save_spec.write_text(json.dumps(exp, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"  布局已存 {args.save_spec}（交给 deploy/run.py）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
