# Qwen3-Next-80B-A3B 这一轮实验（Petals 分配）的环境变量。每开一个新终端先：
#
#     cd /home/ubuntu/p2p-framework && source qwen3-next/use_plan.sh petals_cap4
#
# （use_plan.sh 会先 source 这个文件。）与 glm47flash/env.sh 的区别：仓库、权重目录、清单、画像不同；
# Petals 的分配是完整模型、后段 task=any，用不上 task 选择器。

export WORKDIR=/home/ubuntu/p2p-framework                 # 控制机与 15 台节点上的代码目录
export NODE_PY=/home/ubuntu/miniforge3/envs/moe/bin/python  # 节点上跑 torch 的解释器
export REPO=Qwen/Qwen3-Next-80B-A3B-Instruct
export WEIGHTS=$WORKDIR/weights-q3next                    # 与 GLM 的 weights-glm47、Qwen3-30B 的 weights-q3-30b 分开放
export PLAN=qwen3-next/plan_petals_cap4.json              # Petals 的分配：1 条链、12 台、每台 4 层、专家全装
export TASKS=mbpp=5,gsm8k=3
export PROFILE=task/profile_real.json                     # Qwen3-Next 的激活画像（48 层 × 512 专家）
export LR_MODEL=                                          # 没有 Qwen3-Next 的选择器；后段是 task=any，用不上

if [ -z "${ADVERTISE:-}" ]; then
  echo "⚠ 还要 export ADVERTISE=<控制机对节点可见的IP>"
fi
[ -f task/hosts.txt ] || echo "⚠ $(pwd)/task/hosts.txt 不存在"
echo "WORKDIR=$WORKDIR  WEIGHTS=$WEIGHTS  PLAN=$PLAN  REPO=$REPO"
