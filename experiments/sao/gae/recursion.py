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
    """反向 GAE 递归，支持 per-sample lambda 与非策略位置掩码。

    纯张量运算，不依赖 megatron，可直接在 CPU 上跑。CP 的 gather / slice 由上层
    :func:`experiments.sao.gae.batch.sao_advantages_and_returns_batch` 负责。

    ``mask`` 为 None 时是教科书 GAE。给了 mask 则把 mask 外的位置当作「轨迹上发生的事」
    而非「轨迹中的决策」：不产生 advantage，其 value 预测不进入递归，落在其上的 reward 带
    折扣回传给前一个动作位置。多轮 rollout 里工具输出夹在模型自己的 token 之间、而 value
    head 从未在那些位置上训练过，这时才有意义（§4）。

    Note:
        reward 回传的折扣次数是 ``gamma ** (p - t - 1)``，其中 p 是 reward 所在位置、
        t 是前一个动作位置。也就是紧跟在动作之后的 reward 不打折，与标准 GAE 里
        ``delta_t = r_t + gamma * V(t+1) - V(t)`` 对 ``r_t`` 不打折的约定一致。

        没有复用 ``vime.utils.ppo_utils.vanilla_gae``，因为它的 lambda 只能是标量、也不
        接受 mask。等价性由 tests/test_sao_gae_cpu.py 钉住：mask 全 1 且 lambd 为标量时，
        本函数与它逐元素一致。

    Args:
        rewards (torch.Tensor): ``[B, T]``，逐 token 的 reward。短样本右侧补零。
        values (torch.Tensor): ``[B, T]``，critic 的预测值，形状与 ``rewards`` 相同。
        gamma (float): 折扣因子。
        lambd (float | torch.Tensor): GAE 的 lambda。标量则所有样本共用；``[B]`` 张量则
            每条样本一个值，用来让 credit horizon 随长度变化。
        mask (torch.Tensor | None): ``[B, T]``，非零表示该位置由策略生成。None 表示所有
            位置都算决策。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(advantages, returns)``，两者都是 ``[B, T]``。
            ``returns`` 恒等于 ``advantages + values``。被 mask 排除的位置 advantage 为 0，
            因此那里的 returns 等于 values——对 critic 来说回归目标就是「保持当前预测」，
            梯度为 0。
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


if __name__ == "__main__":
    # python experiments/sao/gae/recursion.py
    gamma = 0.9
    rewards = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    values = torch.tensor([[0.5, 9.9, 9.9, 0.5]])
    mask = torch.tensor([[1.0, 0.0, 0.0, 1.0]])

    for lambd in [1.0, 0.5]:
        adv_plain, _ = sao_gae(rewards, values, gamma, lambd)
        adv_masked, ret_masked = sao_gae(rewards, values, gamma, lambd, mask=mask)
        print(f"lambd={lambd}")
        print(f"  无 mask   advantages = {[round(x, 4) for x in adv_plain[0].tolist()]}")
        print(f"  有 mask   advantages = {[round(x, 4) for x in adv_masked[0].tolist()]}")
        print(f"            returns    = {[round(x, 4) for x in ret_masked[0].tolist()]}")

    # per-sample lambda：同样的输入，两条样本用不同 lambda
    r2 = rewards.repeat(2, 1)
    v2 = torch.zeros(2, 4)
    adv, _ = sao_gae(r2, v2, gamma=1.0, lambd=torch.tensor([1.0, 0.0]))
    print(f"per-sample lambd=[1.0, 0.0] -> {adv.tolist()}")
