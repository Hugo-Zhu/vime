# vime 框架学习

## Advantage Estimator

目标： 一条 rollout 轨迹得到一个 reward 后，把这个轨迹级别的 reward 转换为轨迹级别的 advantage。然后将轨迹级别的 advantage，转换为 token 级别的 policy_loss。

一般来说 `policy_loss_t = - ratio_t × advantage_t`

其中 `ratio_t = exp(log π_new(token_t) - log π_old(token_t))`

advantage > 0 产生正向梯度，反正产生负向梯度

vime支持五种 advantage-estimator

```
grpo
gspo
ppo
reinforce_plus_plus
reinforce_plus_plus_baseline
```

### 1. GRPO

对同一个 prompt 生成多条 response：

```
response 1 -> reward 1
response 2 -> reward 2
...
response 8 -> reward 8
```

然后做组内标准化得到 advantage：

`advantage_i = (reward_i - group_mean) / (group_std + 1e-6)`

然后，这个序列级 advantage 会广播（复制）到该 response 的每个有效 token：

```
response 1 tokens: [A1, A1, A1, ...]
response 2 tokens: [A2, A2, A2, ...]
```

额外的优势计算方式：

`--disable-grpo-std-normalization` Dr.GRPO 风格：`A = r - mean`

`--disable-rewards-normalization`完全不做组内处理 `A = r`

### 2. GSPO

GRPO 每个 token 分别计算 ratio：

```
ratio_t = π_new(token_t) / π_old(token_t)
```

GSPO 所有 token 共享整条 response 的 平均 log-ratio：

`sequence_log_ratio = mean_t(log π_new(token_t) - log π_old(token_t))`

GRPO：token 级策略更新和裁剪；

GSPO：sequence 级策略更新和裁剪；

### 3. PPO

额外参数：

```
--gamma 1.0
--lambd 1.0

--use-kl-loss
--kl-loss-coef
--eps-clip
--eps-clip-high
--value-clip
```

1. 奖励计算

一般会把任务奖励放在最后一个 token，所以一个response的奖励列表为：

`r = [0, 0, 0, r_task]`

一般还会加上 KL 奖励，因此

最后一个 token 的奖励为 `r_last = -kl_coef × KL_last + r_task`

其他步骤的token的奖励为 `r_t = -kl_coef × KL_t`

注意：PPO 一般走 --use-kl-loss，而不是奖励内部放 KL。因此，PPO 就是 `r = [0, 0, 0, r_task]`

2. 状态价值预测

critic 对状态 s_t 的价值预测 `V_t = V(s_t)`

3. TD 误差计算

`δ_t = r_t + γ × V_{t+1} - V_t`

TD 误差表示当前 value 预测和实际一步回报之间的差异

>`r_t + γV_{t+1}`表示：当前实际得到的即时奖励 + 下一状态的未来价值估计，即这一步的实际价值
>
>`V_t`表示这一步的预测价值
>
>因此 `δ_t = 实际一步价值 - 预测`
>
>δ_t > 0 说明实际结果比 critic 原来预期的好，critic 低估了当前状态价值。反之，则是高估了当前状态价值

4. 优势计算

PPO 使用 GAE 计算优势：`A_t = δ_t + γλδ_{t+1} + (γλ)^2δ_{t+2} + ...`

优势表示在状态 s_t 下采取当前动作，比 critic 原本预期好多少或差多少

> A_t > 0：这个动作比预期好，提高其概率。反之亦然。

5. 回报计算

`return_t = A_t + V_t`

回报是 critic 的训练目标

>A_t = return_t - V_t  --> return_t = A_t + V_t
>
>例如：
>
>V_t = 0.4
>A_t = 0.6
>
>return_t = 1.0
>
>含义是：
>
>- critic 原来认为这个状态价值是 0.4
>- 实际估计出来的结果比它好 0.6
>- 所以新的训练目标是 1.0

6. policy 损失计算

对每个 token：

`loss_t = max(-ratio_t×A_t, -clip(ratio)×A_t)`

其中：

```
ratio_t = π_new(token_t) / π_old(token_t)
clip(ratio_t) = clamp(ratio_t, 1-eps_clip, 1+eps_clip_high)
```

如果某 token 的 advantage 为正，希望提高其概率；如果 advantage 为负，希望降低其概率；但不允许新策略相对旧策略变化过大。

> 优化器是在最小化 loss，而我们希望最大化：ratio_t × A_t。所以要加负号。
>
> 如果 A_t > 0：loss ≈ -ratio_t，最小化 loss 会推动 ratio 变大，也就是提高该 token 概率。
>
> 如果 A_t < 0：loss ≈ +ratio_t，最小化 loss 会推动 ratio 变小，也就是降低该 token 概率。
>
> 
>
> 另外，PPO 的 max 形式不是简单地“永远取 clip 后的值”，而是只在更新方向对目标不利时限制它。（这块还需要再理解一下）

7. critc 损失计算

普通损失 `(V_new_t - return_t)^2`

PPO 会先裁剪 value 更新：`V_clip_t = V_old_t + clamp(V_new_t - V_old_t, -value_clip, value_clip)`。

然后损失计算为：

```
loss_unclipped = (V_new_t - return_t)^2
loss_clipped   = (V_clip_t - return_t)^2

value_loss = max(loss_unclipped, loss_clipped)
```

表示 critic 每次更新相对旧 value 的变化受到限制

### 4. REINFORCE++

```
--normalize-advantages
--gamma 1.0
```

反向计算 discounted return `G_t = r_t + gamma × G_{t+1}`

```
例：从最后一个 token 开始：

G_4 = r_4
G_3 = r_3 + gamma × G_4
G_2 = r_2 + gamma × G_3
G_1 = r_1 + gamma × G_2
```

advantage 直接使用回报：

```
advantage_t = return_t = G_t
```

advantage 归一化：

reward/return 可能跨 batch 波动很大，会导致梯度尺度剧烈变化。

```
A_normalized = (A - mean(A)) / (std(A) + ε)
```

注意这里是对整个训练 batch 的 advantage 做标准化

### 5. REINFORCE++baseline

REINFORCE++ 不需要 critic，但代价是缺少 value baseline，通常方差更大。在 REINFORCE++ 的基础上增加了组内 reward baseline。

`A_i = r_i - mean`

> 注：GRPO 是 A_i = (r_i - mean) / std，REINFORCE++baseline 没有除以标准差

然后优势广播到 token，进行 batch 内归一化

### 6. 总结

|                     | 优势计算方式                                                 | 优势归一化                                                   | 重要性权重                                                   | 损失计算                                       |
| ------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ---------------------------------------------- |
| PPO                 | 累积TD误差（GAE）`A_t =  δ_t + γλδ_{t+1} + (γλ)^2δ_{t+2} + ...` | -                                                            | token级别`π_new(token_t) / π_old(token_t)`                   | `loss_t = max(-ratio_t×A_t, -clip(ratio)×A_t)` |
| REINFORCE++         | 直接使用折扣回报 `A_t = G_t = r_t + gamma G_{t+1}`           | 一般结合batch归一化`A_normalized = (A - mean(A)) / (std(A) + ε)` | token级                                                      | 同PPO                                          |
| REINFORCE++baseline | 组内均值作为baseline`A_i = r_i - mean`                       | 一般结合batch归一化                                          | token级                                                      | 同PPO                                          |
| GRPO                | 组内奖励归一化`A_i = (r_i - mean) / std`                     | -                                                            | token级                                                      | 同PPO                                          |
| GSPO                | 同 GRPO                                                      | -                                                            | 序列级别`sequence_log_ratio = mean_t(log π_new(token_t) - log π_old(token_t))` | 同PPO                                          |

注意：在没有 KL reward shaping的时候，中间步骤的奖励 `r_t` 都是0



## 注：

rollout-batch: 一次 rollout 的逻辑 batch，该 batch 的所有数据一次性送给训练侧
global-batch: 一次实际更新的 batch
micro-batch: 一次实际前反向的batch

`π_rollout`: 推理侧实际 rollout 的策略
`π_actor_old`: 训练侧接受到一个完整的 rollout_batch_size*n_samples_per_prompt 开始训练前的策略
`π_new`: 每次实际更新前的策略

```
π_rollout 生成一个 rollout batch
    ↓
训练侧对完整 rollout batch 计算一次 π_actor_old
    ↓
global batch 1：
    π_new = 当前 actor
    多个 micro-batch forward/backward
    optimizer.step()
    ↓
global batch 2：
    π_new = 更新后的 actor
    π_actor_old 仍然是最初的固定值
    多个 micro-batch forward/backward
    optimizer.step()
```
