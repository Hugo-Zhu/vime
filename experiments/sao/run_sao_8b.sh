#!/bin/bash
# SAO：Qwen3-8B dense + polar operator 环境，单节点 NPU。
#
# 参数取自跑通过的 run-qwen3-8B-polar-ppo-npu.sh，在它基础上加了 SAO 的三样东西：
#   --custom-advantage-function-path   自适应 lambda + 非策略掩码 + explained variance
#   --custom-config-path               SAO 的算法参数（YAML，不走 argparse）
#   experiments/sao/train.py           critic 多 pass（替代 train_async.py）
#
# 卡位：actor/critic 轮流用 8-15（CPU offload 换手），rollout 用 4-7，polar 占 0-3。
# polar 服务要先起在 :8080，本脚本只驱动 vime。
#
# 注意 GLOBAL_BATCH_SIZE 必须等于 ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT。

# 清理上一次崩溃残留的 vime 子进程。ray stop 不会回收这些：VLLM:: worker 还占着显存，
# lb_proxy 还占着 router 端口。只动 vime 自己的进程，不碰 :8080 上的 polar。
pkill -9 -f 'VLL[M]::' 2>/dev/null || true
pkill -9 -f 'vime.ray.lb_proxy' 2>/dev/null || true
sleep 2

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
VIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
cd "${VIME_ROOT}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

RUN_ID=${RUN_ID:-qwen3_8b_sao_$(date +%Y%m%d-%H%M%S)}
SOCKET_IFNAME=${SOCKET_IFNAME:-enp91s0f3}
NPUS_PER_NODE=12
RAY_PORT=${RAY_PORT:-6460}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8290}
RAY_TEMP_DIR=${RAY_TEMP_DIR:-/tmp/ray_qwen3_8b_sao}

OPERATOR_TASK_JSONL=${OPERATOR_TASK_JSONL:-/home/docker/rl_ops1_2_simple/train_0721.jsonl}
OPERATOR_TASKS_DIR=${OPERATOR_TASKS_DIR:-/home/docker/rl_ops1_2_simple/op_tasks}
POLAR_OUTPUT_DIR=${POLAR_OUTPUT_DIR:-output/sao}

export PYTHONBUFFERED=16
export PYTHONPATH="/workspace/vllm:/workspace/vllm-ascend:/workspace/Megatron-LM:${VIME_ROOT}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HYDRA_FULL_ERROR=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TASK_QUEUE_ENABLE=0
export TORCHDYNAMO_DISABLE=1
export CPU_AFFINITY_CONF=1
export VLLM_ASCEND_ENABLE_NZ=0
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_DEDUP_LOGS=1
export RAY_memory_usage_threshold=0.95
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HCCL_CONNECT_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=2400
export HCCL_BUFFSIZE=512
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_INTRA_PCIE_ENABLE=0
export HCCL_SOCKET_FAMILY=AF_INET
export HCCL_WHITELIST_DISABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7,8,9,10,11,12,13,14,15
export POLAR_KEEP_SESSION_DIR=1
export POLAR_ANTHROPIC_DEFAULT_MAX_TOKENS=12288

source "${VIME_ROOT}/scripts/models/qwen3-8B.sh"

CURRENT_IP=$(ip -o -4 addr show "${SOCKET_IFNAME}" | awk '{print $4}' | cut -d/ -f1 | head -1)
export no_proxy="127.0.0.1,localhost,${CURRENT_IP}${no_proxy:+,${no_proxy}}"
export NO_PROXY="${no_proxy}"
export HCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"

# 卡位表按本机 IP 生成：仓库里那份写死了别的机器地址。
RESOURCE_LAYOUT="${POLAR_OUTPUT_DIR}/resource_layout_${RUN_ID}.yaml"
LOG_FILE=${LOG_FILE:-/home/docker/logs/train_${RUN_ID}.log}
mkdir -p logs "${POLAR_OUTPUT_DIR}" /home/docker/logs
cat > "${RESOURCE_LAYOUT}" <<EOF
roles:
  actor:
    - {node: ${CURRENT_IP}, devices: "8-15"}
  rollout:
    - {node: ${CURRENT_IP}, devices: "4-7"}
rollout:
  num_gpus_per_engine: 4
EOF

CKPT_ARGS=(
   --hf-checkpoint /home/docker/Qwen3-8B
   --ref-load /home/docker/Qwen3-8B_torch_dist
   --save /workspace/Qwen3-8B_sao/
   --save-interval 10
   --no-save-optim
   --megatron-to-hf-mode raw
)

TOPO_ARGS=(
   --actor-num-nodes 1
   --actor-num-gpus-per-node 8
   --rollout-num-gpus 4
   --rollout-num-gpus-per-engine 4
   --resource-layout "${RESOURCE_LAYOUT}"
)

ROLLOUT_ARGS=(
   --rollout-function-path vime_bridge.rollout.generate_rollout_polar_async
   --eval-function-path vime_bridge.rollout.generate_rollout_polar_async
   --prompt-data "${OPERATOR_TASK_JSONL}"
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --reward-key score
   --custom-reward-post-process-path vime_bridge.reward_post_process.post_process_rewards
   --rollout-shuffle
   --num-rollout "${NUM_ROLLOUT:-4}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-2}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-2}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-4}"
   --rollout-max-response-len 16384
   --rollout-max-context-len 40960
   --rollout-temperature 0.7
   --rollout-seed 42
)

POLAR_ARGS=(
   --polar-url "http://${CURRENT_IP}:8080"
   --polar-run-id "${RUN_ID}"
   --polar-reward-key score
   --polar-task-id-template "{args.polar_run_id}-polar-op-{rollout_id}-{sample.group_index}"
   --operator-tasks-dir "${OPERATOR_TASKS_DIR}"
   --rollout-max-async-level 1
   --rollout-request-timeout 8000
   --rollout-scheduler-mode session_pool
   --rollout-max-active-sessions 16
   --rollout-release-on-postrun
   --rollout-min-complete-accept-fraction 0.8
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --sequence-parallel
   --chunked-lm-head
   # actor 和 critic 轮流用同一批卡，所以参数 buffer 也要让出去，不只是梯度。
   --offload-release-param-buffer
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 40960
   --log-probs-chunk-size 64
   --seq-length 40960
   --train-env-vars '{"PYTORCH_NPU_ALLOC_CONF":"expandable_segments:True"}'
)

# SAO 的三个算法参数在 sao_config.yaml 里，不是命令行参数。
SAO_ARGS=(
   --custom-config-path experiments/sao/sao_config.yaml
   --custom-advantage-function-path experiments.sao.advantage.compute_sao_advantages
)

PPO_ARGS=(
   # 必须保留：它负责创建 critic、填充 values。自定义 advantage 函数的分支优先级更高，
   # 所以 estimator 之后只起配置作用。
   --advantage-estimator ppo
   --num-critic-only-steps ${NUM_CRITIC_ONLY_STEPS:-0}
   --value-clip 0.2
   --gamma 1.0
   # SAO 靠 gae_lambda_alpha 把实际 lambda 压到 1 以下，skip_observation_gae 才有效果。
   --lambd 1.0
   --kl-coef 0
   # ↑ 必须是 0：critic 没有 ref 模型，算不出 ref_log_probs，非 0 会直接崩。
   --entropy-coef 0.001
   --eps-clip 0.2
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   # actor 和 critic 共用这个 lr。给 critic 单独 lr 要走 --megatron-config-path，
   # 而那条路会把 custom-advantage-function-path 置空，导致两边 GAE 不一致。
   # 详见 experiments/sao/README.md 的「已知限制」。
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --optimizer-offload-fraction 1.0
   --use-precision-aware-optimizer
   --exp-avg-dtype bf16
   --exp-avg-sq-dtype bf16
)

VLLM_ARGS=(
   # polar 发的是带 tool 的请求，引擎必须能吐结构化 tool call，否则 400。
   --vllm-tool-call-parser qwen3_coder
   --vllm-enable-auto-tool-choice
   --vllm-reasoning-parser qwen3
   --vllm-router-port 8001
   --no-vllm-weight-sync-packed
   --vllm-gpu-memory-utilization 0.8
   --vllm-max-num-seqs 96
   --vllm-max-model-len 40960
   --vllm-enable-sleep-mode
   --vllm-compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
   --vllm-enable-prefix-caching
   --vllm-enable-chunked-prefill
   --no-offload-train
   --no-offload-rollout
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --use-flash-attn
   --no-gradient-accumulation-fusion
   --seed 1234
)

ray stop --force
rm -rf "${RAY_TEMP_DIR}"
ray start --head --port "${RAY_PORT}" --dashboard-host=0.0.0.0 \
   --node-ip-address="${CURRENT_IP}" --dashboard-port="${RAY_DASHBOARD_PORT}" \
   --num-gpus="${NPUS_PER_NODE}" --resources='{"NPU": '"${NPUS_PER_NODE}"'}' \
   --temp-dir="${RAY_TEMP_DIR}" --object-store-memory=50000000000 --disable-usage-stats

# Ray 起来之后要取消这几个，否则 worker 会继承 head 的可见设备限制。
unset ASCEND_RT_VISIBLE_DEVICES HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME

python3 experiments/sao/train.py \
   --rollout-lb-proxy \
   ${TOPO_ARGS[@]} ${MODEL_ARGS[@]} ${ROLLOUT_ARGS[@]} ${POLAR_ARGS[@]} \
   ${SAO_ARGS[@]} ${OPTIMIZER_ARGS[@]} ${PPO_ARGS[@]} ${PERF_ARGS[@]} \
   ${VLLM_ARGS[@]} ${MISC_ARGS[@]} ${CKPT_ARGS[@]} \
   2>&1 | tee "${LOG_FILE}"
