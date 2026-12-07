"""Petals 分配 → 布局 → 清单（examples/petals_to_layout.py + manual_plan.py）。REPRODUCE 5.14。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_slices_are_0_based_half_open_and_front_is_first_l0_layers():
    pl = _load("petals_to_layout")
    lay = pl.convert({"chains": {"A": {"servers": [
        {"node": "a", "layers": "8:20"}, {"node": "b", "layers": "0:8"}, {"node": "c", "layers": "20:48"}]}}})
    ch = lay["channels"][0]
    assert lay["l0"] == 8 and ch["task"] == "any"
    assert ch["front"] == [{"node": "b", "layers": [1, 8]}]
    assert ch["back"] == [{"node": "a", "layers": [9, 20]}, {"node": "c", "layers": [21, 48]}]


def test_l0_inside_a_server_is_refused():
    pl = _load("petals_to_layout")
    with pytest.raises(SystemExit, match="中间"):
        pl.convert({"chains": {"A": {"servers": [
            {"node": "a", "layers": "0:12"}, {"node": "b", "layers": "12:48"}]}}}, l0=8)


def test_repo_petals_cap8_plan_is_reproducible(tmp_path, capsys):
    src = ROOT / "qwen3-30b" / "petals" / "plan_cap8_petals.json"
    want_lay = ROOT / "qwen3-30b" / "layout_petals_cap8.json"
    want = ROOT / "qwen3-30b" / "plan_petals_cap8.json"
    if not (src.exists() and want.exists()):
        pytest.skip("缺 qwen3-30b/petals/")
    lay = tmp_path / "l.json"
    assert _load("petals_to_layout").main([str(src), "--out", str(lay)]) == 0
    assert lay.read_bytes() == want_lay.read_bytes()
    out = tmp_path / "p.json"
    assert _load("manual_plan").main([str(lay), "--out", str(out)]) == 0
    assert out.read_bytes() == want.read_bytes()
    man = json.loads(want.read_text())
    assert {n["node"] for n in man["nodes"]} == {
        "N06", "N01", "N07", "N08", "N09", "N10", "N02", "N03", "N04", "N05", "N11", "N12"}
    assert all(len(l["experts"]) == 128 for n in man["nodes"] for l in n["layers"])


def test_old_topology_numbers_are_remapped_by_machine_name(tmp_path):
    """Qwen3-Next 的 Petals 分配用的是 11-05 之前的编号（旧 N09 = wash1 = RTX6000，现在的 N09 是 A30）。
    IP 与编号都换过，只有机器名没变 —— 按机器名换编号，换完核对 GPU 型号。"""
    pl = _load("petals_to_layout")
    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_text("N01 192.168.1.6 # A30 24GB (rutg1)\n"
                   "N09 192.168.3.4 # RTX6000 24GB (wash1)\n"
                   "N12 192.168.3.3 # TeslaT4 16GB (wash4)\n", encoding="utf-8")
    new.write_text("# 注释行\nN01  192.168.1.3   # A30 24GB   (rutg1；卡型来自 node_list)\n"
                   "N09  192.168.2.3   # A30 24GB   (prin4；…)\n"
                   "N10  192.168.3.2   # RTX6000 24GB   (wash1；…)\n"
                   "N13  192.168.3.5   # T4 16GB   (wash4；…)\n", encoding="utf-8")
    plan = {"chains": {"A": {"servers": [
        {"node": "N01", "gpu": "A30", "layers": "0:4"},
        {"node": "N09", "gpu": "RTX6000", "layers": "4:8"},
        {"node": "N12", "gpu": "T4", "layers": "8:12"}]}}}
    nw = pl.read_hosts(new)
    gpu = {k: g for k, (_, g) in nw.items()}
    with pytest.raises(SystemExit, match="旧编号"):            # 不换编号：N09 型号对不上
        pl.convert(plan, gpu_of=gpu)
    remap = pl.node_remap(pl.read_hosts(old), nw)
    assert remap == {"N01": "N01", "N09": "N10", "N12": "N13"}
    lay = pl.convert(plan, remap=remap, gpu_of=gpu)
    ch = lay["channels"][0]
    assert ch["front"] == [{"node": "N01", "layers": [1, 4]}]
    assert [x["node"] for x in ch["back"]] == ["N10", "N13"]


def test_machine_missing_from_new_topology_is_an_error(tmp_path):
    pl = _load("petals_to_layout")
    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_text("N13 192.168.4.3 # RTX6000 24GB (star1)\n", encoding="utf-8")
    new.write_text("N14 192.168.4.2 # T4 16GB (mich1)\n", encoding="utf-8")
    remap = pl.node_remap(pl.read_hosts(old), pl.read_hosts(new))
    with pytest.raises(SystemExit, match="找不到"):
        pl.convert({"chains": {"A": {"servers": [{"node": "N13", "layers": "0:4"}]}}}, remap=remap)


def test_chains_may_cut_at_different_layers():
    """GLM 16k_auto：链 A 第一台 0:12、链 C 第一台 0:13 —— 各链按自己第一台切，顶层 l0 取最小。"""
    pl = _load("petals_to_layout")
    lay = pl.convert({"chains": {
        "A": {"servers": [{"node": "a1", "layers": "0:12"}, {"node": "a2", "layers": "12:47"}]},
        "C": {"servers": [{"node": "c1", "layers": "0:13"}, {"node": "c2", "layers": "13:47"}]}}})
    assert lay["l0"] == 12
    a, c = lay["channels"]
    assert a["front"] == [{"node": "a1", "layers": [1, 12]}] and a["back"][0]["layers"] == [13, 47]
    assert c["front"] == [{"node": "c1", "layers": [1, 13]}] and c["back"][0]["layers"] == [14, 47]
