"""把 per-sample 的 values / rewards 拼成 dense batch 做 GAE，再切回 CP-local。

对应 ``vime.utils.ppo_utils.get_advantages_and_returns_batch``，差别只在于多传了
per-sample lambda 和 loss mask，因此始终走顺序递归而不是 chunked 并行扫描。
"""

import torch

from .gae import sao_gae


def sao_advantages_and_returns_batch(
    total_lengths: list[int],
    response_lengths: list[int],
    values_list: list[torch.Tensor],
    rewards_list: list[torch.Tensor],
    gamma: float,
    lambd: float | torch.Tensor,
    loss_masks_list: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """在 CP 全长序列上做 GAE，返回 CP-local 的 advantages / returns。

    ``values_list`` / ``rewards_list`` 是 CP-local 长度；``loss_masks_list`` 是完整
    response 长度（vime 里 loss_masks 不做 CP 切分）。
    """
    # 延迟导入：megatron_utils 在 import 时有重副作用（torch_npu / deep_ep 等），
    # 放在函数里本模块才能在纯 CPU 环境下被单测导入。这是 ppo_utils.py 的既有做法。
    from megatron.core import mpu

    from vime.backends.megatron_utils.cp_utils import all_gather_with_cp, slice_log_prob_with_cp

    cp_size = mpu.get_context_parallel_world_size()
    B = len(response_lengths)

    with torch.no_grad():
        if cp_size > 1:
            full_values_list = [
                all_gather_with_cp(v, total_len, resp_len)
                for v, total_len, resp_len in zip(values_list, total_lengths, response_lengths, strict=False)
            ]
            full_rewards_list = [
                all_gather_with_cp(r, total_len, resp_len)
                for r, total_len, resp_len in zip(rewards_list, total_lengths, response_lengths, strict=False)
            ]
        else:
            full_values_list = values_list
            full_rewards_list = rewards_list

        max_len = max(response_lengths)
        device = full_values_list[0].device
        dtype = full_values_list[0].dtype

        full_values = torch.zeros(B, max_len, device=device, dtype=dtype)
        full_rewards = torch.zeros(B, max_len, device=device, dtype=dtype)
        for i in range(B):
            L = response_lengths[i]
            full_values[i, :L] = full_values_list[i][:L]
            full_rewards[i, :L] = full_rewards_list[i][:L]

        # loss_masks 本身已经是完整 response 长度，不需要 gather。
        full_mask = None
        if loss_masks_list is not None:
            full_mask = torch.zeros(B, max_len, device=device, dtype=dtype)
            for i in range(B):
                L = response_lengths[i]
                full_mask[i, :L] = loss_masks_list[i][:L].to(dtype)

        full_advantages, full_returns = sao_gae(
            rewards=full_rewards,
            values=full_values,
            gamma=gamma,
            lambd=lambd,
            mask=full_mask,
        )

        advantages_list = []
        returns_list = []
        for i in range(B):
            total_len = total_lengths[i]
            resp_len = response_lengths[i]
            adv_full = full_advantages[i, :resp_len]
            ret_full = full_returns[i, :resp_len]
            if cp_size > 1:
                # 与内置实现保持一致：这里用 slice_log_prob_with_cp 的默认 qkv_format。
                advantages_list.append(slice_log_prob_with_cp(adv_full, total_len, resp_len))
                returns_list.append(slice_log_prob_with_cp(ret_full, total_len, resp_len))
            else:
                advantages_list.append(adv_full)
                returns_list.append(ret_full)

    return advantages_list, returns_list
