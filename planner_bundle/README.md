# P2P MoE 双段放置规划器 —— 讨论用快照

从 `p2p-framework` 仓库抽出来的**离线规划器**（不含推理运行时、部署脚本），带一套能直接跑的
GLM-4.7-Flash 输入与 64 节点合成拓扑，用于单独讨论算法细节与优化。快照时间 2026-12-09，
对应仓库提交 `76c4381` 之后的未提交改动（混编、三机形态等，见 `ALGORITHM.md` §6）。

| 文件 | 内容 |
|---|---|
| `ALGORITHM.md` | 算法：问题、输入、目标函数、各步骤、三种模式、参数、代码位置 |
| `REBALANCE.md` | 只讲后段再平衡：两轮筛（tighten_lex）、混编（削峰 / 拉平）、任务间拉平 |
| `ISSUES.md` | 已知问题、实验数据、可以优化的方向（讨论从这里开始） |
| `run_example.sh` | 在一个合成拓扑上跑多前段 / 单前段各一份，十几秒 |
| `p2pmoe/planner/` | 规划器全部源码（约 6,200 行，纯 Python + numpy） |
| `p2pmoe/deploy/layer_bench.py` | 只用来读逐层实测表（`per_node_ms` / `per_node_memory`） |
| `examples/task_deploy.py` | 命令行入口：读数据 → 规划 → 存部署清单 |
| `examples/synth_topo.py`、`fit_latency_cdf.py` | 合成拓扑生成、参考时延 CDF 拟合 |
| `tests/test_sim_topo.py` | 合成拓扑、按型号套实测、可复现、混编效果的测试 |
| `task_glm47/` | 每个任务的专家激活 CSV（gsm8k / mbpp / no_robots / humaneval）+ 15 节点真实拓扑 |
| `glm47flash/` | 模型 config、裁剪集（每层覆盖 90%）、vLLM 逐层实测（原始 + 换算后） |
| `sim64/` | 20 个 64 节点合成拓扑、拟合参数、两组完整结果的汇总、算法动画 |

## 环境

Python ≥ 3.10、numpy。测试要 pytest。`fit_latency_cdf.py` 另要 Pillow + scipy（拓扑已生成好，不必重跑）。

```bash
cd planner_bundle
bash run_example.sh                                   # 两份方案 → out/
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests/   # ~1 分钟
```

## 一条完整的规划命令（多前段，vLLM 实测时延）

```bash
python3 examples/task_deploy.py \
  --data task_glm47 --config glm47flash/config.json --phase prefill \
  --tasks gsm8k=1,mbpp=1,no_robots=1 \
  --expert-sets glm47flash/glm47_expert_sets_90_union.json --l0 3 --front-full \
  --layer-times glm47flash/layer_bench_vllm_glm47.json --layer-time-key req@p512g512 \
  --measured-mem --mem-margin-gb 0 --kv-reserve-gb 1.5 --mla-kv latent \
  --endpoint-w 0 --balance-memory --eta 0.5 --w-cap 12 --exact-fallback \
  --topo sim64/topo_12.json --save-plan out/plan.json
```

加 `--theory-times` 用理论算力（A30 0.35 / RTX6000 0.443 / T4 0.889 ms/层）代替实测；
加 `--single-front` 只建一条前段；`--balance-mix` 混编；`--form-extra-nodes 1` 放开三机形态。
日志按步骤打印（`[Step 1]` … `[终审]`），读日志是理解算法最快的方式。
