# PPO baseline

`experiments/sao` 的对照组。没有自定义算法代码——训练循环直接用仓库根目录的
`train_async.py`，算法走 vime 内置的 PPO 实现，所以这里只有一个启动脚本。

## 用法

```bash
bash experiments/ppo/run_ppo_8b.sh
```

规模、数据、权重路径写在脚本顶部「跑之前改这里」那一段。前置条件是 polar 服务已起在 `:8080`。

## 与 SAO 的差异

除算法部分外，两个脚本的参数逐字相同（并行配置、vLLM、polar、offload、优化器都一样），
便于对照。差异只有：

| | PPO baseline | SAO |
| :--- | :--- | :--- |
| 训练入口 | `train_async.py` | `experiments/sao/train.py`（critic 多 pass） |
| advantage | 内置 GAE，固定 lambda | `--custom-advantage-function-path`，长度自适应 + 非策略掩码 |
| policy loss | 内置 PPO clip | `--custom-loss-function-path`，严格双边屏蔽 |
| IS 分母 | actor 重算的 log-prob，配 `--use-tis` | rollout policy，`--use-rollout-logprobs` |
| 裁剪区间 | 对称 `0.2` | `0.8 / 3.0` |

`--use-tis` 在这里是保留的：它与 `--use-rollout-logprobs` 互斥（`arguments.py` 硬 assert），
而 baseline 走的是 PPO 那条路。

## 不能与 SAO 同时跑

两个脚本共用 Ray 端口（6460）、dashboard（8290）和 vLLM router（8001），且开头都会
`ray stop --force`。本机只有 12 张卡，本来也放不下两个任务。跑对照实验要串行，
`RUN_ID` 带时间戳、日志和 `--save` 目录已分开（`Qwen3-8B_ppo` / `output/ppo`），
不会互相覆盖。
