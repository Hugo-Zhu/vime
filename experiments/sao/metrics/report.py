"""critic 诊断指标上报，通过 ``--rollout-data-postprocess-path`` 接入。

签名 ``fn(args, rollout_id, rollout_data)``，调用点在 ``train_actor`` 里 advantage 算完之后、
``log_rollout_data`` 之前，所以往 ``rollout_data`` 塞的标量会被自动归约上报。

这里只做观测，不碰任何参与训练的键。SAO 的算法实现在上一层的 advantage.py 和 policy_loss.py。
"""

import torch

from .explained_variance import explained_variance


def report_critic_metrics(args, rollout_id, rollout_data) -> None:
    """上报 ``value_explained_var``：critic 解释了多少 return 方差。

    1 表示完全跟上，0 表示不比预测均值更好，负值表示更差。

    注意 ``--gamma 1.0`` 且 reward 只落在轨迹末尾时，折扣累积收益在每个位置都是同一个常数，
    目标方差为 0，EV 的分母退化，数值会是很大的负数而不具可读性（实测 -9280）。这种配置下
    请看 ``critic-value_loss``。gamma 略小于 1 时该指标恢复正常。
    """
    from megatron.core import mpu

    values = rollout_data.get("values")
    if values is None or not mpu.is_pipeline_last_stage():
        return

    returns = rollout_data.get("returns")
    if returns is None:
        return

    ev = explained_variance(
        torch.cat(returns),
        torch.cat(values),
        _local_mask(args, rollout_data),
        process_group=mpu.get_data_parallel_group(),
    )
    rollout_data["value_explained_var"] = torch.tensor(ev, dtype=torch.float32, device=values[0].device)


def _local_mask(args, rollout_data) -> torch.Tensor:
    """把 loss_masks 切成与 values 对齐的 CP-local 形状。

    loss_masks 存的是完整 response 长度，values 是 CP-local 的，cp_size > 1 时长度不同。
    """
    from megatron.core import mpu

    from vime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    loss_masks = rollout_data["loss_masks"]
    if mpu.get_context_parallel_world_size() == 1:
        return torch.cat(loss_masks).float()

    sliced = [
        slice_log_prob_with_cp(m.float(), total_len, resp_len)
        for m, total_len, resp_len in zip(
            loss_masks, rollout_data["total_lengths"], rollout_data["response_lengths"], strict=False
        )
    ]
    return torch.cat(sliced)
