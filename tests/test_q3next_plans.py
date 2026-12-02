"""Qwen3-Next 后段优先（--single-front，前段 = 第 1–2 层全专家，只规划 gsm8k / mbpp）。REPRODUCE 5.24。

两份清单（理论值 / layer bench）都要能原样重出：各 2 条后段（第 3 条 gsm8k 的 beam 建不出，记缺口）。
--exact-fallback 默认关；打开时只多出那条 gsm8k，前两条切法不变（不存清单，只在这里现算）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "qwen3-next"
CASES = [("theory", ["--theory-times"]), ("lb", []),
         ("theory_3ch", ["--theory-times", "--exact-fallback"])]


def _run(monkeypatch, out, extra):
    sys.path.insert(0, str(ROOT))
    import examples.task_deploy as td

    monkeypatch.setattr(sys, "argv", [
        "task_deploy", "--data", str(ROOT / "task"), "--config", str(Q / "config.json"),
        "--phase", "prefill", "--tasks", "gsm8k=1,mbpp=1",
        "--expert-sets", str(Q / "expert_sets_90" / "qwen3next_expert_sets_90_union.json"),
        "--l0", "2", "--front-full",
        "--layer-times", str(Q / "layer_bench_q3next.json"), "--layer-time-key", "req@p512g512",
        "--measured-mem", "--mem-margin-gb", "0", "--kv-reserve-gb", "1", "--endpoint-w", "0",
        "--balance-memory", "--single-front", *extra, "--save-plan", str(out)])
    return td.main()


def _have(name):
    return (Q / f"plan_q3next_1f_{name}.json").exists() and (Q / "layer_bench_q3next.json").exists()


@pytest.mark.parametrize("name,extra", CASES)
def test_q3next_plan_is_reproducible(tmp_path, monkeypatch, name, extra):
    if not _have(name):
        pytest.skip("缺 qwen3-next/ 数据")
    out = tmp_path / "p.json"
    assert _run(monkeypatch, out, extra) == 0
    assert out.read_bytes() == (Q / f"plan_q3next_1f_{name}.json").read_bytes()


def test_exact_fallback_only_adds_the_channel_beam_missed(tmp_path, monkeypatch):
    if not _have("lb"):
        pytest.skip("缺 qwen3-next/ 数据")
    out = tmp_path / "p.json"
    assert _run(monkeypatch, out, ["--exact-fallback"]) == 0
    full = json.loads(out.read_text())["segments"]
    two = json.loads((Q / "plan_q3next_1f_lb.json").read_text())["segments"]
    assert sorted(two) == ["Bgsm8k0", "Bmbpp0", "F0"]
    assert sorted(full) == ["Bgsm8k0", "Bgsm8k1", "Bmbpp0", "F0"]
    for k in ("Bgsm8k0", "Bmbpp0"):
        assert full[k]["nodes"] == two[k]["nodes"] and full[k]["splits"] == two[k]["splits"]
    for segs in (full, two):
        assert segs["F0"]["splits"] == [[1, 2]] and len(segs["F0"]["nodes"]) == 1
