"""合成 64 节点拓扑（sim64/，REPRODUCE 5.26–5.27）与在它上面规划。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FIT = {"shift_ms": 1.4352, "mu": 0.34496, "sigma": 1.09106}


def test_synth_topo_is_full_mesh_and_deterministic():
    st = _load("synth_topo")
    a = st.make_topo(0, n=8, fit=FIT, bw=(700, 1000), cap=50, seed=1, halve=False)
    b = st.make_topo(0, n=8, fit=FIT, bw=(700, 1000), cap=50, seed=1, halve=False)
    assert a == b
    assert len(a["nodes"]) == 8 and len(a["edges"]) == 28
    assert {n["role"] for n in a["nodes"]} <= {"A30", "RTX6000", "T4"}
    assert all(700 <= e["bandwidth"] <= 1000 and FIT["shift_ms"] <= e["propagation_delay"] <= 50
               for e in a["edges"])
    c = st.make_topo(1, n=8, fit=FIT, bw=(700, 1000), cap=50, seed=1, halve=False)
    assert c != a, "每个拓扑一个独立随机流"


def test_measurements_are_mapped_by_gpu_type_not_node_id():
    """实测表的 N01 是真集群的 A30；合成拓扑的 N01 可能是 T4 —— 只能按型号套。"""
    td = _load("task_deploy")
    from p2pmoe.planner.from_data import load_topology

    topo = load_topology(ROOT / "sim64" / "topo_00.json")
    table = {"per_node": {"N01": {"gpu": "NVIDIA A30"}, "N02": {"gpu": "NVIDIA A30"},
                          "N10": {"gpu": "Quadro RTX 6000"}, "N13": {"gpu": "Tesla T4"}}}
    out = td.by_gpu_type({"N01": 0.3, "N02": 0.5, "N10": 2.0, "N13": 3.4}, table, topo)
    want = {"A30": 0.4, "RTX6000": 2.0, "T4": 3.4}
    assert len(out) == 64
    for n in topo.nodes:
        assert out[n.id] == pytest.approx(want[n.tier])


def test_glm47_plan_on_topo12_is_reproducible(tmp_path, monkeypatch):
    want = ROOT / "sim64" / "glm47" / "plan_vllm_topo12.json"
    if not want.exists():
        pytest.skip("缺 sim64/glm47")
    import examples.task_deploy as td

    out = tmp_path / "p.json"
    monkeypatch.setattr(sys, "argv", [
        "task_deploy", "--data", str(ROOT / "task_glm47"), "--config", str(ROOT / "glm47flash/config.json"),
        "--phase", "prefill", "--tasks", "gsm8k=1,mbpp=1,no_robots=1",
        "--expert-sets", str(ROOT / "glm47flash/glm47_expert_sets_90_union.json"), "--l0", "3", "--front-full",
        "--layer-times", str(ROOT / "glm47flash/layer_bench_vllm_glm47.json"), "--layer-time-key", "req@p512g512",
        "--measured-mem", "--mem-margin-gb", "0", "--kv-reserve-gb", "1.5", "--mla-kv", "latent",
        "--endpoint-w", "0", "--balance-memory", "--eta", "0.5", "--w-cap", "12", "--exact-fallback",
        "--topo", str(ROOT / "sim64/topo_12.json"), "--save-plan", str(out)])
    assert td.main() == 0
    assert out.read_bytes() == want.read_bytes()
    segs = json.loads(want.read_text())["segments"]
    n_f = sum(1 for s in segs.values() if s["role"] == "front")
    n_b = sum(1 for s in segs.values() if s["role"].startswith("back:"))
    assert n_f == n_b == 9


def test_balance_mix_pulls_all_backs_together_on_topo12(tmp_path, monkeypatch):
    """快慢卡混编（--balance-mix）：理论值下全体后段拉到很窄的区间；最慢的那条不变慢。"""
    import examples.task_deploy as td

    def run(extra, out):
        monkeypatch.setattr(sys, "argv", [
            "task_deploy", "--data", str(ROOT / "task_glm47"), "--config", str(ROOT / "glm47flash/config.json"),
            "--phase", "prefill", "--tasks", "gsm8k=1,mbpp=1,no_robots=1",
            "--expert-sets", str(ROOT / "glm47flash/glm47_expert_sets_90_union.json"), "--l0", "3",
            "--front-full", "--layer-times", str(ROOT / "glm47flash/layer_bench_vllm_glm47.json"),
            "--layer-time-key", "req@p512g512", "--measured-mem", "--mem-margin-gb", "0",
            "--kv-reserve-gb", "1.5", "--mla-kv", "latent", "--endpoint-w", "0", "--balance-memory",
            "--eta", "0.5", "--w-cap", "12", "--exact-fallback", "--theory-times", *extra,
            "--topo", str(ROOT / "sim64/topo_00.json"), "--save-plan", str(out)])
        assert td.main() == 0
        segs = json.loads(out.read_text())["segments"].values()
        return [s["delay_ms"] for s in segs if s["role"].startswith("back:")]

    base = run([], tmp_path / "a.json")
    mix = run(["--balance-mix"], tmp_path / "b.json")
    assert len(mix) == len(base)
    assert max(mix) <= max(base) + 1e-6
    assert (max(mix) - min(mix)) < 0.5 * (max(base) - min(base))


def test_balance_mix_tasks_spreads_slow_chains_across_tasks(tmp_path, monkeypatch):
    """vLLM 实测下「A30 + RTX6000」只放得下 gsm8k，混编后慢链全落在 gsm8k；任务间拉平把它们摊开
    （mbpp / no_robots 借空闲 RTX6000 组三机链）。各任务后段平均时延之差要明显变小。"""
    import examples.task_deploy as td

    def run(extra, out):
        monkeypatch.setattr(sys, "argv", [
            "task_deploy", "--data", str(ROOT / "task_glm47"), "--config", str(ROOT / "glm47flash/config.json"),
            "--phase", "prefill", "--tasks", "gsm8k=1,mbpp=1,no_robots=1",
            "--expert-sets", str(ROOT / "glm47flash/glm47_expert_sets_90_union.json"), "--l0", "3",
            "--front-full", "--layer-times", str(ROOT / "glm47flash/layer_bench_vllm_glm47.json"),
            "--layer-time-key", "req@p512g512", "--measured-mem", "--mem-margin-gb", "0",
            "--kv-reserve-gb", "1.5", "--mla-kv", "latent", "--endpoint-w", "0", "--balance-memory",
            "--eta", "0.5", "--w-cap", "12", "--exact-fallback", *extra,
            "--topo", str(ROOT / "sim64/topo_07.json"), "--save-plan", str(out)])
        assert td.main() == 0
        segs = list(json.loads(out.read_text())["segments"].values())
        m = {}
        for s in segs:
            if s["role"].startswith("back:"):
                m.setdefault(s["task"], []).append(s["delay_ms"])
        means = {u: sum(v) / len(v) for u, v in m.items()}
        return max(means.values()) - min(means.values())

    gap_mix = run(["--balance-mix"], tmp_path / "a.json")
    gap_fair = run(["--balance-mix-tasks"], tmp_path / "b.json")
    assert gap_fair < 0.5 * gap_mix
