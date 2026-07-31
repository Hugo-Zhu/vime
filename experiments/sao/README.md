# SAO

PPO critic 的一组改进，在**不修改 vime 核心代码**的前提下实现。

## 它做了什么

四件事，都围绕「让 value function 在多轮 rollout 里保持可用」：

1. **GAE lambda 随长度自适应** —— 长 response 接近 Monte-Carlo return，短的更依赖 value
   function，让 credit horizon 大致与样本实际长度成比例。
2. **把非策略位置排除出 GAE 递归** —— 工具输出那些位置不产生 advantage、其 value 预测不
   进入递归，落在上面的 reward 带折扣回传给前一个动作。
3. **critic 对同一批 rollout 多次更新** —— value 估计跟上已经移动过的 policy。
4. **explained variance 指标** —— critic 解释了多少 return 的方差，用来判断上面几项是否
   真的有效。

## 先理解一件事：GAE 同时决定 actor 和 critic 的目标

`compute_advantages_and_returns` 算出两样东西，`returns = advantages + values`：

- `advantages` → actor 的策略梯度权重
- `returns` → **critic 的回归目标**（`loss.py` 的 `value_loss_function` 读的就是它）

所以第 1、2 项虽然写在 GAE 里，改的却主要是 critic 的行为。第 2 项尤其明显：被排除的位置
`returns == values`，目标是「保持你现在的预测」，等于让 value head 不再去拟合它从没训练过
的位置。

critic 是自己调一次 `compute_advantages_and_returns` 的（在 `train_critic` 里，用它自己
的 args），不是从 actor 那里拿结果。

## 怎么接进去的

| 功能 | 接入点 |
| :--- | :--- |
| 自适应 lambda、非策略掩码、explained variance | `--custom-advantage-function-path` |
| critic 多次更新 | 自带的 `train.py`（训练循环是入口脚本，不属于 vime 包内部） |
| 算法参数 | `--custom-config-path` 读 YAML，无需在 `arguments.py` 注册 |

vime 核心代码零改动。

## 用法

```bash
python experiments/sao/train.py \
   --custom-config-path experiments/sao/sao_config.yaml \
   --custom-advantage-function-path experiments.sao.advantage.compute_sao_advantages \
   --advantage-estimator ppo \
   ... 其余参数同普通 PPO 训练
```

`--advantage-estimator ppo` 必须保留：它负责让 critic 被创建、`values` 被填充。自定义
advantage 函数的分支优先级高于 estimator，所以 estimator 之后只起配置作用。

### 参数

写在 `sao_config.yaml` 里，不是命令行参数：

| 参数 | 含义 |
| :--- | :--- |
| `critic_update_steps` | critic 每个 rollout 的更新次数，1 表示关闭 |
| `gae_lambda_alpha` | lambda 缩放系数，`1 - 1/(alpha*length)`，0 表示关闭 |
| `skip_observation_gae` | 是否把非策略位置排除出递归，需要 lambda < 1 才有效果 |

因为走的是 YAML 而不是 argparse，**拼错 key 不会报错**，只会静默失效。改完对着这张表核一遍。

### 指标

`rollout/value_explained_var`：1 表示 critic 完全跟上 returns，0 表示不比预测均值更好，
负值表示更差。它落在 `rollout/step` 轴上，不是 `train/step`。

## 已知限制

**critic 和 actor 共用 `--lr`。** vime 里给 critic 单独 lr 要走 `--megatron-config-path`，
但那条路径会强制把 `custom_advantage_function_path` 置空
（`vime/utils/arguments.py` 的 `_apply_megatron_role_overrides`，注释说它「只对 actor 有
意义」——这个判断对 `kl_coef` 成立，对 advantage 函数不成立）。结果会是 actor 用 SAO GAE、
critic 用内置 GAE，两边目标不一致且不会报错。

所以这里不用 `--megatron-config-path`。真要给 critic 单独 lr，最小的改法是把那一行改成允许
显式覆盖：

```python
if "custom_advantage_function_path" not in overrides:
    role_args.custom_advantage_function_path = None
```

与它下面 `disable_param_buffers_cpu_backup` 的写法一致。这是 vime 侧的一行改动，适合单独提
PR，不要和本目录的代码混在一起。

**同理，参数冻结只能用全局的 `--only-train-params-name-list`**，它会同时作用到 actor。
critic-only 的冻结同样需要 per-role 配置。

**`train.py` 是 `train_async.py` 的副本。** 官方更新后者时这份不会自动跟上，需要手动比对。

## 测试

```bash
python -m pytest experiments/sao/tests/ -q
```

纯 CPU，不需要 megatron 或 GPU。覆盖 GAE 的等价性（无 mask 时与 vime 内置 `vanilla_gae`
逐元素一致）、掩码语义、per-sample lambda、以及 explained variance 的边界情况。

CP（context parallel）> 1 的路径依赖真实的分布式通信，单测覆盖不到，只能在多卡环境验证。
