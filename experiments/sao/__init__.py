"""SAO：在不改动 vime 核心代码的前提下实现的 PPO critic 变体。

全部功能通过 vime 现成的扩展点接入：

- ``--custom-advantage-function-path``：GAE lambda 随长度缩放、把非策略位置排除出
  GAE 递归、上报 explained variance
- ``--custom-model-provider-path``：只给 critic 用的参数冻结
- 自带 train 脚本（``experiments/sao/train.py``）：critic 对同一批 rollout 多次更新

参数不走 argparse 注册，而是通过 ``--custom-config-path`` 传入 YAML，
见 ``experiments/sao/sao_config.yaml``。
"""
