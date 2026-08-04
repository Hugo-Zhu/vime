"""SAO：面向 LLM Agent 长轨迹的 PPO 变体，vime 核心代码零改动。

算法定义见 SAO_CORE_IMPROVEMENTS.md，接入方式与目录结构见 README.md。

三个 hook 入口：

- ``advantage.compute_sao_advantages``      ``--custom-advantage-function-path``
- ``policy_loss.compute_sao_policy_loss``   ``--custom-loss-function-path``
- ``metrics.report.report_critic_metrics``  ``--rollout-data-postprocess-path``

算法参数不走 argparse 注册，通过 ``--custom-config-path`` 读 sao_config.yaml。
"""
