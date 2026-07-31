"""SAO 的 advantage 函数，通过 ``--custom-advantage-function-path`` 接入。

调用点是 ``vime/backends/megatron_utils/loss.py``，签名为 ``fn(args, rollout_data)``，
需要就地写入 ``rollout_data["advantages"]`` 与 ``["returns"]``。调用时机在 kl 计算之后，
在 OPD / normalize_advantages 之前，所以这两者仍由 vime 接管。
"""

import torch

from .batch import sao_advantages_and_returns_batch
from .metrics import explained_variance


def _gae_lambda(args, response_lengths: list[int], device) -> float | torch.Tensor:
    """要用的 GAE lambda：配置的常数，或者每条样本一个值。

    ``gae_lambda_alpha`` 大于零时，lambda 随 response 长度缩放：
    ``1 - 1 / (alpha * length)``。长 response 因此接近 Monte-Carlo return，短的则更依赖
    value function，让 credit horizon 大致与样本实际长度成比例。
    """
    alpha = getattr(args, "gae_lambda_alpha", 0.0)
    if alpha <= 0:
        return args.lambd
    return torch.tensor(
        [max(0.0, 1.0 - 1.0 / (alpha * max(1, length))) for length in response_lengths],
        device=device,
        dtype=torch.float32,
    )


def compute_sao_advantages(args, rollout_data) -> None:
    """PPO GAE + 长度自适应 lambda + 非策略位置掩码。

    只在 pipeline 最后一个 stage 被调用（vime 在此之前已经 early return）。
    """
    from megatron.core import mpu

    values: list[torch.Tensor] | None = rollout_data.get("values")
    assert values is not None, "SAO advantage 需要 critic，请确认 --use-critic 已开启"

    rewards: list[float] = rollout_data["rewards"]
    kl: list[torch.Tensor] = rollout_data["kl"]
    response_lengths: list[int] = rollout_data["response_lengths"]
    total_lengths: list[int] = rollout_data["total_lengths"]
    loss_masks: list[torch.Tensor] = rollout_data["loss_masks"]

    # 与内置 ppo 分支一致：把 kl 罚项铺成 token 级 reward，再把标量 reward 加到最后一个
    # token 上。CP 的 zigzag 布局下 rank 0 同时持有序列头尾两块，所以它 local 张量的最后
    # 一个元素就是 response 的最后一个 token —— 这里的 cp_rank == 0 判断不能改成
    # cp_size - 1。
    #
    # 唯一有意的偏离：内置实现用 ``k *= kl_coef`` 就地改写了 rollout_data["kl"]，会污染
    # 之后上报的 kl 指标。这里改成不就地写。
    kl_coef = -args.kl_coef
    cp_rank = mpu.get_context_parallel_rank()
    token_rewards = []
    for reward, k in zip(rewards, kl, strict=False):
        r = k * kl_coef
        if cp_rank == 0:
            r[-1] += reward
        token_rewards.append(r)

    advantages, returns = sao_advantages_and_returns_batch(
        total_lengths,
        response_lengths,
        values,
        token_rewards,
        args.gamma,
        _gae_lambda(args, response_lengths, device=values[0].device),
        loss_masks_list=loss_masks if getattr(args, "skip_observation_gae", False) else None,
    )

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns

    # 标量 tensor 会被 log_rollout_data 当作 count=1 归约后上报为
    # rollout/value_explained_var。这里传的值每个 rank 都一样（已经全局 all-reduce 过），
    # 所以跨 DP 求平均是恒等操作。
    ev = explained_variance(
        torch.cat(returns),
        torch.cat(values),
        _local_mask(args, rollout_data),
        process_group=mpu.get_data_parallel_group(),
    )
    rollout_data["value_explained_var"] = torch.tensor(ev, dtype=torch.float32, device=values[0].device)


def _local_mask(args, rollout_data) -> torch.Tensor:
    """把 loss_masks 切成与 values / returns 对齐的 CP-local 形状。

    loss_masks 存的是完整 response 长度，而 values / returns 是 CP-local 的，cp_size > 1
    时两者长度不同，直接 cat 会形状不匹配。
    """
    from megatron.core import mpu

    from vime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    loss_masks = rollout_data["loss_masks"]
    if mpu.get_context_parallel_world_size() == 1:
        return torch.cat(loss_masks).float()

    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    sliced = [
        slice_log_prob_with_cp(m.float(), total_len, resp_len)
        for m, total_len, resp_len in zip(loss_masks, total_lengths, response_lengths, strict=False)
    ]
    return torch.cat(sliced)
