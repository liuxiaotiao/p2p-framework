#!/usr/bin/env bash
# GLM-4.7-Flash 在 20 个合成 64 节点拓扑上的规划：后段优先、前段条数 = 后段条数（原六步流水线，非单前段）。
# vllm = 用 glm47flash/layer_bench_vllm_glm47.json 的实测 ms/层；theory = 理论算力（--theory-times）。
# 显存两种都用 vLLM 实测（按 GPU 型号套到合成节点上）。η、w_cap 放宽到 0.5 / 12ms：合成拓扑的边时延
# 独立同分布（中位 2.8ms，长尾到 50ms），默认 η=0.15 时公共带人口凑不够，20 个拓扑大多建不出。
set -euo pipefail
cd "$(dirname "$0")/.."
C="--data task_glm47 --config glm47flash/config.json --phase prefill --tasks gsm8k=1,mbpp=1,no_robots=1 \
   --expert-sets glm47flash/glm47_expert_sets_90_union.json --l0 3 --front-full \
   --layer-times glm47flash/layer_bench_vllm_glm47.json --layer-time-key req@p512g512 \
   --measured-mem --mem-margin-gb 0 --kv-reserve-gb 1.5 --mla-kv latent --endpoint-w 0 --balance-memory \
   --eta 0.5 --w-cap 12 --exact-fallback ${EXTRA:-}"
# 变体：OUT=glm47_mix EXTRA=--balance-mix bash sim64/run_glm47.sh   （快慢卡混编，拉齐全体后段）
#       OUT=glm47_mixtask EXTRA=--balance-mix-tasks bash sim64/run_glm47.sh   （再做任务间拉平，约 10 分钟）
#       OUT=glm47_1f EXTRA=--single-front bash sim64/run_glm47.sh   （单前段，约 10 分钟）
#       OUT=glm47_1f_x3 EXTRA="--single-front --form-extra-nodes 1" bash sim64/run_glm47.sh
#       OUT=glm47_1f_x3mix EXTRA="--single-front --form-extra-nodes 1 --balance-mix" bash sim64/run_glm47.sh   （约 30 分钟）
#       OUT=glm47_global EXTRA=--balance-global bash sim64/run_glm47.sh
OUT=${OUT:-glm47}
mkdir -p "sim64/$OUT"
for k in $(seq -w 0 19); do
  for m in vllm theory; do
    X=""; [ "$m" = theory ] && X=--theory-times
    python3 examples/task_deploy.py $C $X --topo "sim64/topo_$k.json" \
      --save-plan "sim64/$OUT/plan_${m}_topo$k.json" > "sim64/$OUT/plan_${m}_topo$k.log" 2>&1 \
      || echo "✗ $m topo$k（见 sim64/$OUT/plan_${m}_topo$k.log）"
  done
done
python3 sim64/summarize.py "sim64/$OUT"
