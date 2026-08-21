1. Batch 与更新频率

参数                          作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--rollout-batch-size          每轮采样的 prompt 数
────────────────────────────  ────────────────────────────────────────────
--n-samples-per-prompt        每个 prompt 生成几条 response
────────────────────────────  ────────────────────────────────────────────
--global-batch-size           每次 optimizer.step() 使用的 rollout 数
────────────────────────────  ────────────────────────────────────────────
--num-steps-per-rollout       一个 rollout batch 拆成几个 optimizer step
────────────────────────────  ────────────────────────────────────────────
--micro-batch-size            一次 forward/backward 的样本数
────────────────────────────  ────────────────────────────────────────────
--use-dynamic-batch-size      按 token 数动态打包 micro-batch
────────────────────────────  ────────────────────────────────────────────
--max-tokens-per-gpu          动态 micro-batch 的单卡 token 上限
────────────────────────────  ────────────────────────────────────────────
--calculate-per-token-loss    按 token 还是按 sample/rollout 归约 loss

核心关系：

rollout 样本数 = rollout_batch_size × n_samples_per_prompt

global_batch_size =
    rollout_batch_size × n_samples_per_prompt
    ÷ num_steps_per_rollout

2. Rollout 采样分布

参数                                   作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--rollout-temperature                  温度，越高生成越随机
─────────────────────────────────────  ────────────────────────────────────
--rollout-top-p                        nucleus sampling
─────────────────────────────────────  ────────────────────────────────────
--rollout-top-k                        只从概率最高的 K 个 token 采样
─────────────────────────────────────  ────────────────────────────────────
--rollout-max-response-len             最大生成长度
─────────────────────────────────────  ────────────────────────────────────
--rollout-max-context-len              最大上下文长度
─────────────────────────────────────  ────────────────────────────────────
--rollout-seed                         rollout 随机种子
─────────────────────────────────────  ────────────────────────────────────
--dynamic-sampling-filter-path         DAPO 式动态过滤和补采样
─────────────────────────────────────  ────────────────────────────────────
--over-sampling-batch-size             动态采样每次补交多少 prompt
─────────────────────────────────────  ────────────────────────────────────
--partial-rollout                      回收未完成的生成请求
─────────────────────────────────────  ────────────────────────────────────
--mask-offpolicy-in-partial-rollout    partial rollout 中屏蔽旧策略 token

注意：原生 vLLM rollout 支持 dynamic sampling；当前 Polar rollout 尚未接入动态过滤与补采样闭环。

3. Reward 与组内归一化

参数                                 作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--reward-key                         从字典型 reward 中提取哪个字段
───────────────────────────────────  ───────────────────────────────────
--custom-rm-path                     自定义 reward 函数
───────────────────────────────────  ───────────────────────────────────
--custom-reward-post-process-path    自定义 reward 后处理
───────────────────────────────────  ───────────────────────────────────
--disable-rewards-normalization      关闭组内减均值
───────────────────────────────────  ───────────────────────────────────
--disable-grpo-std-normalization     关闭组内除标准差，即 Dr.GRPO 做法
───────────────────────────────────  ───────────────────────────────────
--group-rm                           对整个 response group 计算 reward

GRPO 默认近似为：

A_i = (r_i - group_mean) / (group_std + ε)

开启两个 disable 后可变为：

A_i = r_i

只开启 --disable-grpo-std-normalization 时：

A_i = r_i - group_mean

4. Advantage Estimator

--advantage-estimator

支持：

- grpo：组内相对奖励，token-level PPO ratio。
- gspo：组内相对奖励，但策略 ratio/KL 使用 sequence-level 形式。
- ppo：使用 critic、value 和 GAE。
- reinforce_plus_plus：无 critic 的 discounted return。
- reinforce_plus_plus_baseline：带组内 baseline 的 REINFORCE++。

配套参数：

参数                                作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--gamma                             reward 折扣因子
──────────────────────────────────  ───────────────────────────────
--lambd                             PPO GAE 的 bias/variance 权衡
──────────────────────────────────  ───────────────────────────────
--normalize-advantages              对 advantage 再做全局标准化
──────────────────────────────────  ───────────────────────────────
--custom-advantage-function-path    完全替换内置 advantage 计算

gamma、lambd 主要影响 PPO/REINFORCE++，对普通 GRPO 不起主要作用。

5. PPO 策略损失

参数                                      作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--eps-clip                                PPO ratio 下界偏移，通常为 0.2
────────────────────────────────────────  ────────────────────────────────────────────────
--eps-clip-high                           PPO ratio 上界偏移；DAPO clip-higher 常设 0.28
────────────────────────────────────────  ────────────────────────────────────────────────
--entropy-coef                            熵奖励系数，鼓励探索
────────────────────────────────────────  ────────────────────────────────────────────────
--loss-type                               policy_loss、sft_loss 或 custom_loss
────────────────────────────────────────  ────────────────────────────────────────────────
--custom-loss-function-path               自定义整个 loss
────────────────────────────────────────  ────────────────────────────────────────────────
--custom-pg-loss-reducer-function-path    只替换 policy-gradient 归约方式

标准裁剪区间：

[1 - eps_clip, 1 + eps_clip_high]

代码还定义了 --eps-clip-c 用于 Dual-clip PPO，但当前内置 policy_loss_function() 调用时没有把它传给
compute_policy_loss()，所以这个参数目前对内置 loss 不会生效。

6. KL 与 reference model

Vime 有两种 KL：

参数                            位置
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--kl-coef                       在计算 advantage 前修改 reward
──────────────────────────────  ────────────────────────────────
--use-kl-loss --kl-loss-coef    直接把 KL 加入最终 loss

形式分别是：

reward' = reward - kl_coef × KL

和：

loss = policy_loss + kl_loss_coef × KL

配套参数：

- --kl-loss-type {k1,k2,k3,low_var_kl}
- --use-unbiased-kl
- --ref-load
- --ref-update-interval

两个 KL 系数不能同时非零。PPO critic 路径也明确禁止非零 --kl-coef，应使用 --kl-loss-coef。

7. Off-policy 修正

参数                          作用
━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
--use-rollout-logprobs        PPO 分母直接使用 π_rollout
────────────────────────────  ─────────────────────────────────────────
--use-tis                     保留 π_actor_old 分母，再乘截断 IS 修正
────────────────────────────  ─────────────────────────────────────────
--tis-clip                    TIS 上界，默认 2.0
────────────────────────────  ─────────────────────────────────────────
--tis-clip-low                TIS 下界，默认 0
────────────────────────────  ─────────────────────────────────────────
--custom-tis-function-path    自定义 TIS/拒绝采样
────────────────────────────  ─────────────────────────────────────────
--use-opsm                    Off-Policy Sequence Masking
────────────────────────────  ─────────────────────────────────────────
--opsm-delta                  OPSM 的 sequence KL 阈值

两条主要路线：

use-rollout-logprobs:
    ratio = π_new / π_rollout

use-tis:
    PPO ratio = π_new / π_actor_old
    TIS weight = clip(π_actor_old / π_rollout)

--use-rollout-logprobs 与 --use-tis 硬性互斥。

8. Critic 与 Value Loss

选择：

--advantage-estimator ppo

会自动启用 critic。

相关参数：

- --value-clip：value function 的更新裁剪范围。
- --num-critic-only-steps：最初只训练 critic 的 rollout 轮数。
- --gamma、--lambd：控制 GAE。
- critic 模型与并行配置主要通过 --megatron-config-path 提供。

9. 优化器参数

这些不改变 RL 目标公式，但直接影响优化行为：

--optimizer
--lr
--lr-decay-style
--weight-decay
--adam-beta1
--adam-beta2
--clip-grad
--reset-optimizer-states

其中 --reset-optimizer-states 会在每个 rollout 后清空 Adam 历史，属于影响很大的实验选项通常不要随意开启。

10. 高级算法能力

- --use-routing-replay：训练侧重放 MoE routing。
- --use-rollout-routing-replay：重放 rollout 侧专家路由。
- --use-opd：On-Policy Distillation。
- --opd-type {vllm,megatron}：teacher 来源。
- --opd-kl-coef：蒸馏 KL 对 advantage 的惩罚系数。
- --custom-convert-samples-to-train-data-path：自定义样本到训练数据的转换。

建议学习顺序是：

Batch 层级
→ GRPO advantage
→ PPO ratio 与 clip
→ KL 两种形式
→ π_rollout / π_actor_old / π_new
→ TIS 与 rollout-logprobs
→ PPO critic 与 GAE
→ DAPO、GSPO、OPSM 等扩展