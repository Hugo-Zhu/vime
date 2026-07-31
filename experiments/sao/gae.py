"""SAO 的 GAE 实现：支持 per-sample lambda 与非策略位置掩码。

这里没有复用 ``vime.utils.ppo_utils.vanilla_gae``，因为它的 lambda 是标量、也不接受
mask。两者的关系是：mask 全 1 且 lambd 为标量时，本实现与之逐元素等价。
"""

import torch


def sao_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lambd: float | torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在 ``[B, T]`` 的 rewards / values 上做反向 GAE 递归。

    ``lambd`` 可以是 ``[B]`` 张量，从而让每条样本用不同的 lambda。

    ``mask`` 标记策略真正生成的位置。不传就是教科书递归；传了则把 mask 外的位置当作
    「轨迹上发生的事」而非「轨迹中的决策」：这些位置不产生 advantage，其 value 预测
    不进入递归，落在其上的 reward 会带折扣回传给前一个动作。多轮 rollout 里工具输出
    夹在模型自己的 token 之间，而 value head 从未在这些位置上训练过，这时才有意义。
    mask 全 1 时结果与教科书递归完全一致。
    """
    B, T = rewards.shape
    device = rewards.device
    dtype = rewards.dtype

    if not torch.is_tensor(lambd):
        lambd = torch.full((B,), float(lambd), device=device, dtype=dtype)
    else:
        lambd = lambd.to(device=device, dtype=dtype)

    advantages = torch.zeros(B, T, device=device, dtype=dtype)
    lastgaelam = torch.zeros(B, device=device, dtype=dtype)

    if mask is None:
        for t in reversed(range(T)):
            next_value = values[:, t + 1] if t < T - 1 else torch.zeros(B, device=device, dtype=dtype)
            delta = rewards[:, t] + gamma * next_value - values[:, t]
            lastgaelam = delta + gamma * lambd * lastgaelam
            advantages[:, t] = lastgaelam
    else:
        # next_action_value：下一个动作位置的 value。
        # carried_reward：自那之后在非动作位置上累计的、已折扣的 reward。
        next_action_value = torch.zeros(B, device=device, dtype=dtype)
        carried_reward = torch.zeros(B, device=device, dtype=dtype)
        for t in reversed(range(T)):
            is_action = mask[:, t] > 0
            delta = rewards[:, t] + carried_reward + gamma * next_action_value - values[:, t]
            gae = delta + gamma * lambd * lastgaelam
            advantages[:, t] = torch.where(is_action, gae, torch.zeros_like(gae))
            lastgaelam = torch.where(is_action, gae, lastgaelam)
            next_action_value = torch.where(is_action, values[:, t], next_action_value)
            carried_reward = torch.where(
                is_action, torch.zeros_like(carried_reward), rewards[:, t] + gamma * carried_reward
            )

    return advantages, advantages + values
