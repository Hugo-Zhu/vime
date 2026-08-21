# Vime 参数手册

本文用于系统学习 Vime 的完整参数体系。算法参数的公式与学习笔记仍见
[`SLIME.md`](SLIME.md)；本文重点补齐资源布局、训练并行、显存优化、vLLM、权重同步、
异步调度、数据、评估和可观测性参数。

## 1. 参数从哪里来

Vime 的命令行不是由一个文件独立定义，而是合并了五层参数：

| 来源 | 主要范围 | 代码位置 |
| --- | --- | --- |
| Vime | 集群、rollout、算法、数据、评估、容错、日志 | `vime/utils/arguments.py` |
| Megatron | 模型结构、训练并行、优化器、重计算、混合精度 | `Megatron-LM/megatron/training/arguments.py` |
| vLLM | 推理并行、KV cache、调度、编译、量化 | `vime/backends/vllm_utils/arguments.py` 动态导入 |
| vLLM Router | 路由策略、重试、健康检查、缓存感知 | `RouterArgs.add_cli_args()` 动态导入 |
| Polar Bridge | session 调度、任务提交、异步队列 | `vime/utils/arguments.py` 中的 Polar 参数 |

因此，源码版本变化后，下面命令始终是当前环境的权威参数列表：

```bash
cd /workspace/vime
python train_async.py --help
```

只查某类参数时使用：

```bash
python train_async.py --help | grep -Ei 'parallel|recompute|offload'
python train_async.py --help | grep -Ei '^  --vllm-|^  --router-'
python train_async.py --help | grep -Ei 'rollout|polar|session'
```

## 2. 参数作用层级

| 层级 | 是否改变训练目标 | 例子 |
| --- | --- | --- |
| 算法 | 是 | advantage、KL、PPO clip、TIS |
| Batch | 会改变更新频率或 loss 归约 | rollout/global/micro batch |
| 并行 | 理论上不改变目标 | TP、PP、DP、CP、EP、ETP、SP |
| 显存与加速 | 理论上不改变目标，但可能影响数值路径 | recompute、offload、fusion、compile |
| 调度 | 会影响数据新鲜度和吞吐 | async level、session pool、weight sync interval |
| 部署 | 决定角色使用哪些机器和设备 | resource layout、actor/rollout GPU 数 |

## 3. Batch 与训练步

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `--rollout-batch-size` | 必填 | 一次 rollout 的 prompt 数 |
| `--n-samples-per-prompt` | `1` | 每个 prompt 生成的 response 数 |
| `--global-batch-size` | 推导/继承 | 一次 optimizer step 的逻辑样本数 |
| `--num-steps-per-rollout` | `None` | 一个 rollout batch 拆成几个 optimizer step |
| `--micro-batch-size` | `1` | 单次 forward/backward 的样本数 |
| `--use-dynamic-batch-size` | 关闭 | 按 token 数动态组织 micro-batch |
| `--max-tokens-per-gpu` | `None` | 动态 batch 时每张卡每个 micro-batch 的 token 上限 |
| `--log-probs-max-tokens-per-gpu` | `None` | 预计算 log-prob 时的单卡 token 上限 |
| `--balance-data` | 关闭 | 按长度平衡不同 DP rank 的 token 量 |
| `--calculate-per-token-loss` | 关闭 | 使用 token 加权而非 sample/rollout 等权归约 |

核心关系：

```text
rollout 样本数 = rollout_batch_size * n_samples_per_prompt
global_batch_size = rollout 样本数 / num_steps_per_rollout
一个 global batch = 若干 micro-batch = 一次 optimizer.step()
```

动态 batch 开启后，`--micro-batch-size` 被忽略。长序列训练还应满足：

```text
max_tokens_per_gpu * context_parallel_size >= seq_length
```

## 4. 角色与设备布局

| 参数 | 作用 |
| --- | --- |
| `--actor-num-nodes` | actor 使用的节点数 |
| `--actor-num-gpus-per-node` | 每个 actor 节点的设备数 |
| `--rollout-num-gpus` | rollout 推理总设备数 |
| `--rollout-num-gpus-per-engine` | 每个 vLLM engine 的设备数，通常等于 rollout TP |
| `--num-gpus-per-node` | colocate 等模式下每节点可用设备数 |
| `--resource-layout` | 用 YAML 精确指定 actor、critic、rollout 的节点和设备 |
| `--colocate` | actor 与 rollout 复用同一批设备，并启用换手/offload |
| `--distributed-backend` | 分布式通信后端，NPU 默认 `hccl` |
| `--distributed-timeout-minutes` | 分布式操作超时 |

`--resource-layout` 是精确部署时的单一真源，设置后不要再让其他设备数量参数与它冲突。

示例：

```yaml
roles:
  actor:
    - {node: 80.48.5.57, devices: "0-15"}
  rollout:
    - {node: 80.48.5.66, devices: "4-15"}
rollout:
  num_gpus_per_engine: 4
```

## 5. Megatron 训练并行

### 5.1 基本并行维度

| 参数 | 缩写 | 切分对象 |
| --- | --- | --- |
| `--tensor-model-parallel-size` | TP | 单层矩阵和 attention head |
| `--pipeline-model-parallel-size` | PP | Transformer 层 |
| `--context-parallel-size` | CP | 单条长序列 |
| `--expert-model-parallel-size` | EP | MoE experts |
| `--expert-tensor-parallel-size` | ETP | 单个 expert 内部矩阵 |
| `--sequence-parallel` | SP | TP group 内的序列维激活 |

数据并行 DP 通常由总 actor 设备数推导：

```text
DP = actor_world_size / (TP * PP * CP)
```

EP 是 MoE 专家映射维度，不能简单再乘进上面的 dense world-size 公式。实际配置必须满足
Megatron 对 TP、EP、ETP 和设备总数的整除约束。

### 5.2 各并行方式的选择

- TP 增大：降低单卡参数/计算压力，但增加层内通信。
- PP 增大：按层降低单卡参数量，但引入 pipeline bubble；PP=1 最简单。
- CP 增大：主要解决长上下文 activation 和 attention 压力。
- EP 增大：让 MoE experts 分布到更多设备；会增加 token dispatch 通信。
- ETP 增大：对单个 expert 再做张量切分；仅在 expert 本身过大时考虑。
- SP 通常与 TP 配套，降低部分激活显存。

### 5.3 长序列与 Attention

| 参数 | 作用 |
| --- | --- |
| `--seq-length` | 训练侧支持的最大 prompt+response 长度 |
| `--qkv-format {thd,bshd}` | Megatron 内部 QKV 布局 |
| `--attention-backend` | Megatron attention 实现选择 |
| `--use-flash-attn` | 使用 Flash Attention 路径 |
| `--allgather-cp` | 特定模型下 CP 先聚合再计算 |
| `--attention-softmax-in-fp32` | attention softmax 使用 FP32 |
| `--accumulate-allreduce-grads-in-fp32` | 梯度归约使用 FP32 |

`seq-length` 是训练能力上限，不等同于每个 micro-batch 实际处理的 token 数。

## 6. MoE 训练参数

| 参数 | 作用 |
| --- | --- |
| `--num-experts` | 专家总数 |
| `--moe-router-topk` | 每个 token 选择的 expert 数 |
| `--moe-router-score-function` | router 打分函数 |
| `--moe-router-dtype` | router 计算精度 |
| `--moe-token-dispatcher-type` | token 在 expert 间的分发方式 |
| `--moe-grouped-gemm` | 使用 grouped GEMM 计算 experts |
| `--moe-token-drop-policy` | 容量不足时的 token 丢弃策略 |
| `--moe-aux-loss-coeff` | router 负载均衡辅助损失系数 |
| `--moe-shared-expert-intermediate-size` | shared expert 中间层维度 |
| `--moe-shared-expert-gate` | shared expert gate |
| `--moe-permute-fusion` | MoE permute/unpermute 融合 |

这些参数同时包含模型结构和性能选项。结构参数必须与 checkpoint 一致；不要为了性能随意修改
`num-experts`、`topk` 或 hidden size。

## 7. Activation 与显存优化

| 参数 | 作用 | 代价 |
| --- | --- | --- |
| `--recompute-granularity` | 选择重计算粒度 | 增加反向计算量 |
| `--recompute-method` | 重计算层的分配方式 | 与 granularity 配套 |
| `--recompute-num-layers` | 每组重计算层数 | 越大通常越省显存 |
| `--recompute-loss-function` | 重计算 loss 相关中间量 | 增加计算 |
| `--chunked-lm-head` | 分块计算 log-prob/entropy，避免完整 `[T,V]` logits | 多次小投影 |
| `--log-probs-chunk-size` | log-prob 投影分块大小 | 太小降低吞吐 |
| `--data-pad-size-multiplier` | 动态数据 padding 对齐倍数 | 影响算子效率和浪费量 |

常见长序列组合：

```bash
--context-parallel-size 8 \
--recompute-granularity full \
--recompute-method uniform \
--recompute-num-layers 1 \
--use-dynamic-batch-size \
--max-tokens-per-gpu 32768 \
--chunked-lm-head \
--log-probs-chunk-size 64
```

## 8. Offload 与角色换手

### 8.1 Actor/Rollout Offload

| 参数 | 作用 |
| --- | --- |
| `--offload` | 同时开启 train 和 rollout offload |
| `--offload-train` / `--no-offload-train` | actor 空闲时是否释放/迁移训练资源 |
| `--offload-rollout` / `--no-offload-rollout` | rollout engine 空闲时是否 sleep/offload |
| `--npu-offload-backend {auto,tms,storage-resize}` | NPU 训练权重释放实现 |
| `--offload-release-param-buffer` | storage-resize 时连参数 buffer 一起释放 |
| `--train-memory-margin-bytes` | 训练显存预留余量 |

`offload-release-param-buffer` 适合 actor/critic 或 actor/rollout 轮流占用同一批卡的场景。

### 8.2 Optimizer CPU Offload

| 参数 | 作用 |
| --- | --- |
| `--optimizer-cpu-offload` | 把 optimizer state 放到 CPU |
| `--optimizer-offload-fraction` | offload 比例，`1.0` 表示全部 |
| `--use-precision-aware-optimizer` | 允许 optimizer state 使用低精度存储 |
| `--exp-avg-dtype` | Adam 一阶矩 dtype |
| `--exp-avg-sq-dtype` | Adam 二阶矩 dtype |

当前 35B MoE 脚本使用 BF16 的 Adam `m/v` 来降低 host memory，占用和数值稳定性需要一起观察。

## 9. Optimizer 与学习率

| 参数 | 作用 |
| --- | --- |
| `--optimizer` | 优化器类型 |
| `--lr` | 学习率 |
| `--lr-decay-style` | 学习率衰减策略 |
| `--weight-decay` | 权重衰减 |
| `--adam-beta1`、`--adam-beta2` | Adam 动量参数 |
| `--clip-grad` | 梯度范数裁剪 |
| `--reset-optimizer-states` | 每轮 rollout 后清空 optimizer 历史 |
| `--no-gradient-accumulation-fusion` | 关闭梯度累积融合实现 |

`reset-optimizer-states` 会明显改变优化过程，不是普通的显存开关。

## 10. Rollout 生成与数据

| 参数 | 作用 |
| --- | --- |
| `--rollout-function-path` | rollout 主入口 |
| `--prompt-data` | JSONL prompt 数据 |
| `--input-key`、`--label-key`、`--metadata-key` | 数据字段映射 |
| `--apply-chat-template` | 对消息执行 tokenizer chat template |
| `--apply-chat-template-kwargs` | chat template 参数 |
| `--rollout-shuffle` | 打乱 prompt |
| `--rollout-seed` | rollout 数据与采样随机种子 |
| `--rollout-temperature` | 采样温度 |
| `--rollout-top-p`、`--rollout-top-k` | 采样截断 |
| `--rollout-max-prompt-len` | 数据初始化阶段过滤超长 prompt |
| `--rollout-max-response-len` | 单次生成最大 response token 数 |
| `--rollout-max-context-len` | rollout 允许的最大上下文 |
| `--rollout-stop`、`--rollout-stop-token-ids` | 停止条件 |
| `--rollout-skip-special-tokens` | 解码时跳过 special token |
| `--num-rollout` | rollout 逻辑轮数 |
| `--num-epoch` | 根据数据集大小推导 rollout 轮数 |

三个长度参数不要混淆：

```text
rollout_max_response_len <= rollout_max_context_len
prompt + response <= rollout_max_context_len
训练 sample 长度 <= seq_length
vLLM 请求上下文 <= vllm_max_model_len
```

## 11. 动态采样、Partial Rollout 与 Buffer

| 参数 | 作用 |
| --- | --- |
| `--over-sampling-batch-size` | 每次补采样的 prompt 粒度 |
| `--dynamic-sampling-filter-path` | 按 group 结果决定保留或继续采样 |
| `--partial-rollout` | 回收尚未完成的生成 |
| `--mask-offpolicy-in-partial-rollout` | 屏蔽回收样本中旧策略生成的 token |
| `--buffer-filter-path` | 从数据 buffer 选择 group |
| `--rollout-sample-filter-path` | 标记哪些 sample 不参与 loss |
| `--rollout-all-samples-process-path` | 处理包含被过滤项在内的全部样本 |
| `--rollout-buffer-url` | 外部 rollout buffer 地址 |
| `--min-batch-collection-ratio` | 最低收集比例 |
| `--fetch-trajectory-retry-times` | 获取轨迹的重试次数 |

原生 vLLM rollout 支持 dynamic sampling；当前
`vime_bridge.rollout.generate_rollout_polar_async` 尚未接入动态过滤和补采样闭环。

## 12. Reward、算法与 Off-policy

算法参数的公式详见 [`SLIME.md`](SLIME.md)，这里保留索引：

- Reward：`--rm-type`、`--rm-url`、`--reward-key`、`--group-rm`、`--custom-rm-path`、
  `--custom-reward-post-process-path`。
- Advantage：`--advantage-estimator`、`--gamma`、`--lambd`、`--normalize-advantages`、
  `--disable-rewards-normalization`、`--disable-grpo-std-normalization`。
- Policy loss：`--eps-clip`、`--eps-clip-high`、`--entropy-coef`、`--loss-type`、
  `--custom-loss-function-path`。
- KL：`--kl-coef`、`--use-kl-loss`、`--kl-loss-coef`、`--kl-loss-type`、`--ref-load`。
- Off-policy：`--use-rollout-logprobs`、`--use-tis`、`--tis-clip`、`--tis-clip-low`、
  `--use-opsm`、`--opsm-delta`。
- Critic：`--advantage-estimator ppo`、`--value-clip`、`--num-critic-only-steps`、
  `--megatron-config-path`。

## 13. vLLM Engine 参数

Vime 将 vLLM `AsyncEngineArgs` 的参数统一映射为 `--vllm-*`。例如 vLLM 的
`--gpu-memory-utilization` 在 Vime 中写成：

```bash
--vllm-gpu-memory-utilization 0.8
```

### 13.1 并行与部署

| 参数 | 作用 |
| --- | --- |
| `--rollout-num-gpus-per-engine` | Vime 决定的每 engine TP，优先使用这个参数 |
| `--vllm-pipeline-parallel-size` | vLLM pipeline parallel |
| `--vllm-data-parallel-size` | vLLM data parallel |
| `--vllm-config` | 多模型、异构 server group、PD 分离配置 |
| `--prefill-num-servers` | PD disaggregation 的 prefill server 数 |
| `--rollout-external` | 使用外部 vLLM engine |
| `--rollout-external-engine-addrs` | 外部 engine 地址 |

Vime 跳过了 vLLM 自身的 `tensor_parallel_size`，因为 rollout TP 由
`--rollout-num-gpus-per-engine` 统一管理。

### 13.2 容量与吞吐

| 参数 | 作用 |
| --- | --- |
| `--vllm-gpu-memory-utilization` | vLLM 可使用的设备内存比例 |
| `--vllm-max-model-len` | engine 支持的最大序列长度 |
| `--vllm-max-num-seqs` | scheduler 同时处理的 sequence 上限 |
| `--vllm-max-num-batched-tokens` | 单次 scheduler iteration 的 token 上限 |
| `--vllm-server-concurrency` | Vime 向每个 engine 发送的最大并发请求数 |
| `--vllm-enable-prefix-caching` | KV prefix cache |
| `--vllm-enable-chunked-prefill` | 把长 prefill 分块调度 |
| `--vllm-enable-sleep-mode` | 支持训练/推理换手时 sleep |

`max-num-seqs` 控制并发序列数，`max-num-batched-tokens` 控制一个调度周期的 token 总量；两者
不是同一个维度。

### 13.3 编译与模型行为

| 参数 | 作用 |
| --- | --- |
| `--vllm-compilation-config` | graph/compile 配置 |
| `--vllm-additional-config` | vLLM Ascend 等插件扩展配置 |
| `--vllm-hf-overrides` | 覆盖 Hugging Face config |
| `--vllm-speculative-config` | speculative decoding 配置 |
| `--vllm-reasoning-parser` | reasoning 内容解析器 |
| `--vllm-tool-call-parser` | tool call 解析器 |
| `--vllm-enable-auto-tool-choice` | 开启结构化工具选择 |
| `--vllm-enable-deterministic-inference` | seed 加 batch-invariant kernel 的确定性推理 |

所有 `--vllm-*` 的完整集合取决于当前安装的 vLLM 版本，应以 `train_async.py --help` 为准。

## 14. Router 与负载均衡

| 参数 | 作用 |
| --- | --- |
| `--vllm-router-ip`、`--vllm-router-port` | Vime 使用的 router 地址 |
| `--vllm-router-policy` | `random`、`round_robin`、`cache_aware`、`power_of_two`、`consistent_hash` |
| `--rollout-lb-proxy` | 使用 Vime 透传代理替代 Rust router |
| `--router-request-timeout-secs` | Vime 请求 router 的超时 |
| `--router-*` | Router 动态导入的重试、健康检查、缓存等完整参数 |

带工具调用和 `return_token_ids` 等 vLLM 扩展字段时，当前 Polar 脚本使用 `--rollout-lb-proxy`，
以避免 typed router 丢弃扩展字段。

## 15. 权重同步与策略陈旧

| 参数 | 作用 |
| --- | --- |
| `--update-weights-interval` | 每隔多少 rollout step 同步 actor 权重 |
| `--update-weight-buffer-size` | MoE 等模型分块同步的 buffer 大小 |
| `--vllm-weight-sync-mode` | vLLM 权重同步模式 |
| `--vllm-weight-sync-packed` | dense 模型一次性 packed 同步 |
| `--no-vllm-weight-sync-packed` | 禁用 packed，同步各 weight bucket |
| `--keep-old-actor` | 训练进程保留 old actor 权重 |
| `--use-routing-replay` | 训练侧重放 MoE routing |
| `--use-rollout-routing-replay` | 重放 rollout engine 的 expert routing |

同步间隔越大，通信开销越低，但 `pi_rollout` 相对训练 actor 越陈旧。应结合 TIS、
rollout log-prob 和队列深度一起判断，不能只看吞吐。

## 16. Polar 异步调度

优先使用新的 `--rollout-*` 名称；同义的 `--polar-*` 名称用于兼容旧脚本。

| 参数 | 作用 |
| --- | --- |
| `--polar-url` / `--polar-rollout-url` | Polar 服务地址 |
| `--polar-run-id` | Polar 运行标识 |
| `--polar-reward-key` | Polar 结果中的 reward 字段 |
| `--polar-task-id-template` | 任务 ID 模板 |
| `--polar-task-template` | task request 模板 |
| `--polar-submit-mode` | 提交模式 |
| `--operator-tasks-dir` / `--polar-tasks-dir` | operator 任务目录 |
| `--rollout-max-async-level` | 允许的异步策略版本层级 |
| `--rollout-max-active-sessions` | 同时活跃的 Polar session 上限 |
| `--rollout-scheduler-mode` | 调度模式，例如 `session_pool` |
| `--rollout-request-timeout` | 单请求超时 |
| `--rollout-release-on-postrun` | postrun 后释放 session |
| `--rollout-min-complete-accept-fraction` | 部分完成结果的最低接收比例 |
| `--rollout-session-pool-pause-policy` | session pool 暂停策略 |
| `--polar-allow-weight-update-overlap` | 是否允许权重更新与 Polar 工作重叠 |

这些参数不改变 policy loss 公式，但会改变吞吐、队列长度、样本陈旧度和失败恢复行为。

## 17. Evaluation

| 参数 | 作用 |
| --- | --- |
| `--eval-function-path` | evaluation rollout 入口，默认复用 rollout function |
| `--eval-config` | 多评测数据集 YAML/JSON 配置 |
| `--eval-prompt-data` | 简单评测数据集列表 |
| `--eval-interval` | 每隔多少 rollout 执行评测 |
| `--skip-eval-before-train` | 跳过训练前评测 |
| `--n-samples-per-eval-prompt` | 每个评测 prompt 的采样数 |
| `--eval-temperature`、`--eval-top-p`、`--eval-top-k` | 评测采样参数 |
| `--eval-max-response-len`、`--eval-max-context-len` | 评测长度限制 |
| `--eval-input-key`、`--eval-label-key`、`--eval-tool-key` | 评测字段覆盖 |

评测参数与训练 rollout 参数分开，未设置的覆盖项才会继承相应 rollout 配置。

## 18. Checkpoint 与模型转换

| 参数 | 作用 |
| --- | --- |
| `--hf-checkpoint` | vLLM 初始化、tokenizer 和 HF config 来源 |
| `--ref-load` | reference/初始 Megatron checkpoint |
| `--load` | 继续训练 checkpoint |
| `--save`、`--save-interval` | Megatron checkpoint 路径和周期 |
| `--no-save-optim` | 不保存 optimizer state，无法完整续训 |
| `--async-save` | 异步保存 |
| `--save-hf` | 额外保存 HF 格式权重 |
| `--megatron-to-hf-mode {raw,bridge}` | Megatron 到 HF/vLLM 的转换方式 |
| `--ref-ckpt-step` | reference checkpoint step |
| `--ref-update-interval` | 定期用 actor 更新 reference |

`hf-checkpoint` 不保证是当前训练权重；真正运行时 Vime 会把 Megatron actor 权重同步给 vLLM。

## 19. 日志、调试与可观测性

### 19.1 W&B / TensorBoard

| 参数 | 作用 |
| --- | --- |
| `--use-wandb`、`--wandb-mode` | 开启和配置 W&B |
| `--wandb-project`、`--wandb-group`、`--wandb-run-id` | run 组织方式 |
| `--wandb-dir`、`--wandb-host`、`--wandb-team` | 存储和服务配置 |
| `--disable-wandb-random-suffix` | 不自动添加随机后缀 |
| `--wandb-always-use-train-step` | 所有日志统一使用 train step |
| `--use-tensorboard`、`--tensorboard-dir` | TensorBoard 输出 |

### 19.2 Debug

| 参数 | 作用 |
| --- | --- |
| `--debug-rollout-only` | 只执行 rollout，不训练 |
| `--debug-train-only` | 只调试训练侧 |
| `--save-debug-rollout-data` | 保存 rollout 样本快照 |
| `--save-debug-train-data` | 保存各 rank 训练输入 |
| `--check-weight-update-equal` | 检查权重同步一致性 |
| `--record-memory-history` | 记录内存历史 |
| `--memory-recorder` | `torch` 或 `memray` 内存记录器 |

## 20. 容错与网络

| 参数 | 作用 |
| --- | --- |
| `--use-fault-tolerance` | 开启 rollout engine 容错 |
| `--rollout-health-check-interval` | 健康检查周期 |
| `--rollout-health-check-timeout` | 单次健康检查超时 |
| `--rollout-health-check-first-wait` | engine 启动后的首次检查宽限期 |
| `--http-proxy` | HTTP 代理 |
| `--use-distributed-post` | 使用分布式 HTTP post |

通信环境变量（HCCL、网卡、端口范围）不是 argparse 参数，但也是多机运行配置的一部分，应与
`distributed-backend`、Ray 节点地址和防火墙一起检查。

## 21. 扩展接口

| 参数 | 扩展点 |
| --- | --- |
| `--custom-model-provider-path` | Megatron 模型构建 |
| `--custom-generate-function-path` | 单次生成逻辑 |
| `--custom-rollout-log-function-path` | rollout 日志 |
| `--custom-eval-rollout-log-function-path` | eval 日志 |
| `--custom-convert-samples-to-train-data-path` | sample 到 train data |
| `--rollout-data-postprocess-path` | log-prob 后的训练数据处理 |
| `--custom-advantage-function-path` | advantage/return |
| `--custom-loss-function-path` | 完整训练 loss |
| `--custom-pg-loss-reducer-function-path` | policy loss 归约 |
| `--custom-tis-function-path` | TIS/拒绝采样 |
| `--custom-megatron-init-path` | Megatron 初始化 hook |
| `--custom-megatron-before-log-prob-hook-path` | log-prob 前 hook |
| `--custom-megatron-before-train-step-hook-path` | train step 前 hook |

## 22. MTP、OPD 与实验功能

| 参数 | 作用 |
| --- | --- |
| `--enable-mtp-training` | 训练 MTP 层 |
| `--mtp-num-layers` | MTP 层数 |
| `--mtp-loss-scaling-factor` | MTP loss 权重 |
| `--use-opd` | 开启 On-Policy Distillation |
| `--opd-type {vllm,megatron}` | teacher 来源 |
| `--opd-kl-coef` | OPD KL 对 advantage 的系数 |
| `--opd-teacher-load` | Megatron teacher checkpoint |
| `--opd-teacher-model` | vLLM teacher model 名称 |

## 23. 当前 35B Polar 脚本的参数分组

[`common/run_base.sh`](common/run_base.sh) 已按实际用途拆成：

```text
CKPT_ARGS       checkpoint 和权重转换
TOPO_ARGS       节点、设备和角色布局
ROLLOUT_ARGS    数据、batch 和生成
POLAR_ARGS      Polar 异步调度
PERF_ARGS       Megatron 并行、显存和性能
OPTIMIZER_ARGS  optimizer 和学习率
VLLM_ARGS       vLLM 容量、编译、工具解析和权重同步
MISC_ARGS       数值精度、attention 和通用 Megatron 参数
ALGO_ARGS       各算法脚本独有参数
```

学习某个运行命令时，先确认参数属于哪一组，再判断它影响的是算法、更新频率、显存、吞吐还是
部署拓扑。

## 24. 推荐学习顺序

```text
1. rollout/global/micro batch
2. advantage 与 policy loss（SLIME.md）
3. actor/rollout 角色布局
4. TP、PP、DP
5. CP 与动态 token batch
6. EP、ETP 与 MoE token dispatcher
7. recompute、chunked LM head
8. optimizer CPU offload 与角色 offload
9. vLLM engine 数、TP、KV cache 和 scheduler
10. 权重同步、异步层级和策略陈旧
11. Router/Polar session 调度
12. checkpoint、日志与容错
```

## 25. 使用原则

1. 先确定模型结构参数，必须与 checkpoint 一致。
2. 再确定设备布局和 TP/PP/CP/EP，保证整除关系成立。
3. 再用 dynamic batch、recompute、chunked LM head 解决训练显存。
4. 再调 vLLM KV cache、并发序列数和 batched token 上限。
5. 最后调整异步层级、session 数和权重同步间隔。
6. 一次只改一类参数，并对比吞吐、显存、失败率、策略陈旧指标和最终 reward。

