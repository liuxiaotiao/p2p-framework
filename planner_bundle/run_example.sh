#!/usr/bin/env bash
# 在合成拓扑 topo_12（64 节点）上跑两份方案：多前段（默认六步流水线）与单前段。日志在 out/*.log。
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p out
C="--data task_glm47 --config glm47flash/config.json --phase prefill --tasks gsm8k=1,mbpp=1,no_robots=1
   --expert-sets glm47flash/glm47_expert_sets_90_union.json --l0 3 --front-full
   --layer-times glm47flash/layer_bench_vllm_glm47.json --layer-time-key req@p512g512
   --measured-mem --mem-margin-gb 0 --kv-reserve-gb 1.5 --mla-kv latent --endpoint-w 0 --balance-memory
   --eta 0.5 --w-cap 12 --exact-fallback --topo sim64/topo_12.json"
python3 examples/task_deploy.py $C --save-plan out/multi_front.json > out/multi_front.log
python3 examples/task_deploy.py $C --single-front --save-plan out/single_front.json > out/single_front.log
grep -hE "^\s*\[(Step [0-9]\]|终审|清单)" out/multi_front.log | cut -c1-200
cmp out/multi_front.json sim64/glm47/plan_vllm_topo12.json && echo "✓ 与快照里的 sim64/glm47/plan_vllm_topo12.json 逐字节一致"
