"""把 per-sample 的 values / rewards 拼成 dense batch 做 GAE，再切回 CP-local。

对应 ``vime.utils.ppo_utils.get_advantages_and_returns_batch``，差别只在于多传了
per-sample lambda 和 loss mask，因此始终走顺序递归而不是 chunked 并行扫描。
"""

import torch

from .recursion import sao_gae


def sao_advantages_and_returns_batch(
    total_lengths: list[int],
    response_lengths: list[int],
    values_list: list[torch.Tensor],
    rewards_list: list[torch.Tensor],
    gamma: float,
    lambd: float | torch.Tensor,
    loss_masks_list: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """把 per-sample 序列拼成 dense batch 做 GAE，再切回 CP-local。

    三步：context parallel 下先把各 rank 的分片 gather 成完整 response，右侧补零对齐到
    ``max(response_lengths)`` 组成 ``[B, max_len]``，交给 :func:`sao_gae` 算完再按 CP 切回去。

    对应内置的 ``vime.utils.ppo_utils.get_advantages_and_returns_batch``，差别是多接 per-sample
    lambda 和 loss mask，因此只能走顺序递归——内置默认的 ``chunked_gae`` 是基于单一 ``gamma*lambda``
    的并行前缀扫描，表达不了逐样本的 lambda，也表达不了在 mask 边界重置的递归。

    Note:
        输入的长度约定不一致，容易出错：``values_list`` / ``rewards_list`` 是 **CP-local**
        长度（每个 rank 只有自己那段），而 ``loss_masks_list`` 是**完整 response** 长度
        （vime 不对 loss_masks 做 CP 切分）。所以只有前两个需要 gather。

        全程在 ``torch.no_grad()`` 下，advantage 和 returns 都是不参与反向的常量。

        CP 的 gather / slice 沿用内置实现的默认 ``qkv_format='thd'``。``all_gather_with_cp``
        本身就没有透传该参数，所以 ``qkv_format='bshd'`` 且 cp_size > 1 时不要走这条路。

    Args:
        total_lengths (list[int]): 每样本 prompt+response 的长度。
        response_lengths (list[int]): 每样本 response 的长度。
        values_list (list[torch.Tensor]): 每样本 ``[cp_local_len_i]``，critic 的预测值。
        rewards_list (list[torch.Tensor]): 每样本 ``[cp_local_len_i]``，逐 token 的 reward。
        gamma (float): 折扣因子。
        lambd (float | torch.Tensor): 标量或 ``[B]`` 张量，见 :func:`sao_gae`。
        loss_masks_list (list[torch.Tensor] | None): 每样本 ``[resp_len_i]``，非零表示该位置
            由策略生成。None 则所有位置都算决策。

    Returns:
        tuple[list[torch.Tensor], list[torch.Tensor]]: ``(advantages, returns)``，两者都是
            per-sample 列表，每项形状 ``[cp_local_len_i]``，与 ``values_list`` 对齐。
    """
    # 延迟导入，让本模块在纯 CPU 环境下也能被单测导入（ppo_utils.py 的既有做法）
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


if __name__ == "__main__":
    # 有相对导入，要以模块方式运行：
    # PYTHONPATH=/workspace/Megatron-LM python -m experiments.sao.gae.batch
    import os

    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    from megatron.core import mpu

    mpu.initialize_model_parallel(1, 1)

    # 两条长短不同的样本，验证右侧补零不会串到短样本上
    values = [torch.zeros(4), torch.zeros(2)]
    rewards = [torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.tensor([0.0, 1.0])]
    masks = [torch.tensor([1.0, 0.0, 1.0, 1.0]), torch.tensor([1.0, 1.0])]

    adv, ret = sao_advantages_and_returns_batch(
        total_lengths=[6, 4],
        response_lengths=[4, 2],
        values_list=values,
        rewards_list=rewards,
        gamma=1.0,
        lambd=torch.tensor([1.0, 0.5]),
        loss_masks_list=masks,
    )
    for i in range(2):
        print(f"样本 {i}  mask={masks[i].tolist()}")
        print(f"  advantages = {[round(x, 4) for x in adv[i].tolist()]}")
        print(f"  returns    = {[round(x, 4) for x in ret[i].tolist()]}")

    alone_adv, _ = sao_advantages_and_returns_batch(
        [4], [2], [values[1]], [rewards[1]], 1.0, torch.tensor([0.5]), [masks[1]]
    )
    print(f"短样本单独跑 = {[round(x, 4) for x in alone_adv[0].tolist()]}  (应与上面样本 1 一致)")
