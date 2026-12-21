# 单前段 + 三机形态 + 混编（vLLM 实测时延）

只建一条前段（第 1–3 层，全部专家），所有通道共用；后段优先、按轮次交错建段；Step 1 估条数时三台（T4 四台）的后段形态也算（`--form-extra-nodes 1`）；收紧后把 A30 拆开与 RTX6000 / T4 混编进每条后段（`--balance-mix`）。

GLM-4.7-Flash，20 个合成 64 节点拓扑（`sim64/topo_00.json` … `topo_19.json`）。后段按任务裁剪（`glm47flash/glm47_expert_sets_90_union.json`，每层覆盖 90%），前段全专家；每层耗时与显存用 vLLM 实测（按 GPU 型号套到合成节点上），每台留 1.5GB 给 KV（MLA latent）。

## 文件

* `plan_topoXX.json`：部署清单（与 `task_deploy.py --save-plan` 同格式）；`plan_topoXX.log`：规划日志
* `summary.tsv`：每个拓扑一行（列说明见下）

## 重新生成

```bash
for k in $(seq -w 0 19); do
  python3 examples/task_deploy.py --data task_glm47 --config glm47flash/config.json --phase prefill --tasks gsm8k=1,mbpp=1,no_robots=1 --expert-sets glm47flash/glm47_expert_sets_90_union.json --l0 3 --front-full --layer-times glm47flash/layer_bench_vllm_glm47.json --layer-time-key req@p512g512 --measured-mem --mem-margin-gb 0 --kv-reserve-gb 1.5 --mla-kv latent --endpoint-w 0 --balance-memory --eta 0.5 --w-cap 12 --exact-fallback \
    --single-front --form-extra-nodes 1 --balance-mix --topo sim64/topo_$k.json --save-plan sim64/results/single_front_x3mix_vllm/plan_topo$k.json > sim64/results/single_front_x3mix_vllm/plan_topo$k.log
done
```

## 汇总

* 通道（后段）合计 **452** 条，前段合计 20 条，平均每个拓扑用 61.5 台
* 每 token 中位（各拓扑中位数的中位）83.0ms，最慢（各拓扑最慢的中位）112ms
* 吞吐合计 5,384 token/s（每条通道同时 1 个请求在飞）

| 拓扑 | A30/RTX/T4 | 前段 | 后段 g/m/n | 用几台 | 后段时延 | 每 token 中位 / 最慢 | 吞吐 | 后段形态 |
|---|---|---|---|---|---|---|---|---|
| 00 | 21/25/18 | 1（T4） | 23（7/8/8） | 64 | 57.0–93.1ms | 80.6 / 113.5ms | 270 | ART×13 AR×6 ATT×2 RRR×2 |
| 01 | 19/24/21 | 1（RTX6000） | 22（7/8/7） | 60 | 51.1–93.1ms | 78.8 / 132.0ms | 265 | ART×7 AR×7 ATT×5 RRR×3 |
| 02 | 20/21/23 | 1（T4） | 22（7/8/7） | 60 | 51.3–92.9ms | 83.1 / 111.7ms | 257 | ART×8 AR×7 ATT×5 RRR×2 |
| 03 | 23/19/22 | 1（T4） | 23（7/8/8） | 62 | 31.4–92.8ms | 86.0 / 112.9ms | 271 | ART×9 AR×7 ATT×5 RRR×1 AA×1 |
| 04 | 18/25/21 | 1（RTX6000） | 22（7/8/7） | 61 | 57.9–93.1ms | 95.0 / 121.0ms | 242 | ART×6 ATT×6 AR×6 RRR×4 |
| 05 | 29/17/18 | 1（T4） | 24（8/8/8） | 61 | 27.3–84.0ms | 77.1 / 102.1ms | 344 | ART×10 AR×7 AA×5 ATT×2 |
| 06 | 17/25/22 | 1（T4） | 22（7/8/7） | 61 | 60.5–93.4ms | 101.1 / 126.6ms | 228 | ATT×7 AR×6 RRR×5 ART×4 |
| 07 | 17/26/21 | 1（T4） | 22（7/8/7） | 61 | 61.3–93.2ms | 94.1 / 116.5ms | 234 | ATT×6 AR×6 ART×5 RRR×5 |
| 08 | 22/18/24 | 1（T4） | 23（7/8/8） | 63 | 52.0–93.2ms | 86.4 / 111.4ms | 257 | ART×8 ATT×7 AR×7 RRR×1 |
| 09 | 19/25/20 | 1（RTX6000） | 22（7/8/7） | 60 | 53.5–93.1ms | 77.9 / 111.7ms | 269 | ART×8 AR×7 ATT×4 RRR×3 |
| 10 | 29/15/20 | 1（T4） | 24（8/8/8） | 63 | 26.1–83.6ms | 78.9 / 101.6ms | 330 | ART×10 AA×5 AR×5 ATT×4 |
| 11 | 27/19/18 | 1（T4） | 24（8/8/8） | 63 | 25.5–86.3ms | 81.5 / 115.8ms | 316 | ART×12 AR×7 AA×3 ATT×2 |
| 12 | 15/26/23 | 1（RTX6000） | 21（7/7/7） | 61 | 58.1–93.3ms | 98.0 / 114.3ms | 221 | ATT×9 RRR×6 ART×3 AR×3 |
| 13 | 17/30/17 | 1（T4） | 22（7/8/7） | 60 | 59.0–93.2ms | 83.0 / 112.6ms | 251 | ART×8 AR×7 RRR×5 ATT×2 |
| 14 | 24/24/16 | 1（T4） | 23（7/8/8） | 60 | 17.4–93.1ms | 74.9 / 112.4ms | 318 | ART×11 AR×7 AA×3 RRR×2 |
| 15 | 22/19/23 | 1（T4） | 23（7/8/8） | 63 | 57.1–92.9ms | 86.0 / 109.4ms | 261 | ART×9 AR×7 ATT×6 RRR×1 |
| 16 | 20/22/22 | 1（T4） | 23（7/8/8） | 63 | 59.1–93.2ms | 85.8 / 116.0ms | 256 | ATT×7 AR×7 ART×6 RRR×3 |
| 17 | 21/24/19 | 1（T4） | 23（7/8/8） | 63 | 59.2–93.1ms | 82.6 / 107.7ms | 266 | ART×11 AR×7 ATT×3 RRR×2 |
| 18 | 19/26/19 | 1（RTX6000） | 22（7/8/7） | 60 | 56.7–93.1ms | 82.6 / 104.2ms | 266 | ART×8 AR×7 ATT×4 RRR×3 |
| 19 | 20/19/25 | 1（A30） | 22（7/8/7） | 61 | 53.6–93.1ms | 90.4 / 108.0ms | 260 | ATT×9 AR×6 ART×4 RRR×3 |

列说明：A = A30，R = RTX6000，T = T4；后段形态如 `ART×13` 表示 13 条后段由 A30、RTX6000、T4 各一台组成。吞吐 = Σ 1000 / 每 token 时延（多前段方案取每条后段在前段×后段网格里的中位组合）。
