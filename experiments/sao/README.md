# SAO

面向 LLM Agent 长轨迹的 PPO 变体，在**不修改 vime 核心代码**的前提下实现。
算法定义见 [SAO_CORE_IMPROVEMENTS.md](SAO_CORE_IMPROVEMENTS.md)，下面的 §N 都指那份文档。

## 五项改进的实现状态

| 文档 | 做法 | 接入点 |
| :--- | :--- | :--- |
| §1 Single-Rollout 异步 | vime 本身就是异步循环，`n_samples_per_prompt` 配 1 即单轨迹 | 无需改动 |
| §2 Rollout-Policy IS | IS 分母换成实际生成该 token 的 rollout policy | `--use-rollout-logprobs` |
| §3 严格双边屏蔽 | ratio 出信任区间则梯度置零，与 advantage 正负无关 | `--custom-loss-function-path` |
| §4 Skip-Observation GAE | 非动作位置不进递归，reward 带折扣回传给前一个动作 | `--custom-advantage-function-path` |
| §5 Critic 更快更新 | critic 对同一批 rollout 更新 K 次 | 自带 `train.py` |

另有一个不在文档里的 critic 诊断指标 `value_explained_var`，走 `--rollout-data-postprocess-path`
单独上报（`metrics/`），不与算法代码混在一起。见下面「指标」。

## 目录结构

```
advantage.py      §4 的 hook 入口
policy_loss.py    §3 的 hook 入口
train.py          §5，train_async.py 的副本
gae/              GAE 内部实现
  recursion.py      纯数学，不依赖 megatron
  batch.py          dense batch 封装 + CP gather/slice
metrics/          critic 诊断指标，不参与训练
  explained_variance.py
  report.py         hook 入口
```

根目录放的是命令行直接引用的入口和 §N 对应的算法，内部实现收在子目录里。

## 两个容易误解的点

**§3 与 PPO 裁剪不是一回事。** vime 内置的 `compute_policy_loss` 是
`max(-r*A, -clamp(r)*A)`：截到边界后梯度仍非零，且 `max` 让裁剪只在对目标不利的一侧生效，
所以结果与 advantage 的正负有关。SAO 是超界直接置零、与正负无关。语义不同，所以整体替换了
policy loss 而不是复用内置的。

**§4 同时改变 actor 和 critic 的目标。** GAE 输出两样东西，`returns = advantages + values`：
`advantages` 喂 actor，`returns` 是 **critic 的回归目标**（`loss.py` 的
`value_loss_function` 读它）。被 mask 的位置 `returns == values`，回归目标就是「保持你现在
的预测」，梯度为 0——这正是 §4 的意图：value head 从没在工具输出上训练过，不该让它去拟合。
critic 是在 `train_critic` 里用自己那份 args 另算一次的，不是从 actor 拿结果。

## 用法

```bash
bash experiments/sao/run_sao_8b.sh
```

规模、数据、权重路径写在脚本顶部「跑之前改这里」那一段，改完直接跑。

自己拼命令行的话，SAO 相关的是这几个（其余同普通 PPO）：

```bash
python experiments/sao/train.py \
   --advantage-estimator ppo \
   --custom-config-path experiments/sao/sao_config.yaml \
   --custom-advantage-function-path experiments.sao.advantage.compute_sao_advantages \
   --rollout-data-postprocess-path experiments.sao.metrics.report.report_critic_metrics \
   --use-rollout-logprobs \
   --loss-type custom_loss \
   --custom-loss-function-path experiments.sao.policy_loss.compute_sao_policy_loss \
   --eps-clip 0.8 --eps-clip-high 3.0
```

几个约束：

- `--advantage-estimator ppo` 必须保留，它负责创建 critic、填充 `values`。自定义 advantage
  函数的分支优先级更高，所以 estimator 之后只起配置作用。
- `--use-rollout-logprobs` 与 `--use-tis` 互斥（`arguments.py` 硬 assert）。TIS 保留 PPO 的
  分母、额外乘一个截断修正因子，是另一条路。
- `--kl-coef` 必须是 0，critic 没有 ref 模型。
- `--loss-type custom_loss` 只影响 actor，critic 会把自己那份 args 覆盖成 `value_loss`。

### 参数

写在 `sao_config.yaml` 里，不是命令行参数：

| 参数 | 含义 |
| :--- | :--- |
| `critic_update_steps` | critic 每个 rollout 的更新次数，1 表示关闭 |
| `gae_lambda_alpha` | lambda 缩放系数，`1 - 1/(alpha*length)`，0 表示关闭 |
| `skip_observation_gae` | 是否把非策略位置排除出递归，需要 lambda < 1 才有效果 |

因为走的是 YAML 而不是 argparse，**拼错 key 不会报错**，只会静默失效。改完对着这张表核一遍。

### 指标

| 指标 | 看什么 |
| :--- | :--- |
| `train/pg_clipfrac` | §3 屏蔽掉的 token 比例。区间宽、策略没跑开时是 0，属正常 |
| `train/critic-value_loss` | critic 是否在学。判断 §4 §5 目前主要看它 |
| `rollout/value_explained_var` | critic 解释了多少 return 方差。**`--gamma 1.0` 下不可读，见下** |

`value_explained_var` 在当前配置下会是很大的负数（实测 -1423 → -9280）。这不是 critic 崩了，
也不是实现错误：`--gamma 1.0` 且 reward 只落在轨迹末尾时，折扣累积收益在每个位置都是同一个
常数，EV 的分母（目标方差）为 0，公式退化。

γ 略小于 1（比如 0.99）该指标就回到 `[-1, 1]` 区间。所以在 γ=1 的配置下判断 critic 请看
`critic-value_loss`；想用 EV 就得把 γ 调开。这个局限由
`tests/test_sao_metrics_cpu.py::test_zero_variance_target_makes_ev_unreadable` 钉住。

该指标不参与训练，走独立的 `--rollout-data-postprocess-path`（`metrics/report.py`），与算法代码分开。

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

28 个，纯 CPU，不需要 megatron 或 GPU：

- GAE 等价性（无 mask 且 lambd 为标量时与内置 `vanilla_gae` 逐元素一致）、掩码语义、
  per-sample lambda、dense batch 的 padding 不泄漏
- §3 屏蔽：与 advantage 正负无关、梯度确实为零、开区间边界、上下界独立生效，
  另有一条防止实现被改回 clamp 语义的回归断言
- explained variance 的边界情况，含目标方差为 0 时不可读这一局限

**没有覆盖的**：CP > 1 的 gather/slice 路径需要真实分布式通信；`policy_loss.py` 的整体调用
需要真实 logits 和 megatron 的 vocab-parallel 交叉熵。这两块只能在多卡环境验证。
