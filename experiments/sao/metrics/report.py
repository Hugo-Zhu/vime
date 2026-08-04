"""critic 诊断指标上报，通过 ``--rollout-data-postprocess-path`` 接入。

签名 ``fn(args, rollout_id, rollout_data)``，调用点在 ``train_actor`` 里 advantage 算完之后、
``log_rollout_data`` 之前，所以往 ``rollout_data`` 塞的标量会被自动归约上报。

这里只做观测，不碰任何参与训练的键。SAO 的算法实现在上一层的 advantage.py 和 policy_loss.py。
"""

import torch

from .explained_variance import explained_variance


def report_critic_metrics(args, rollout_id, rollout_data) -> None:
    """把 critic 的 explained variance 写进 ``rollout_data`` 供 vime 上报。

    只观测，不修改任何参与训练的键。

    Note:
        本函数由 vime 按字符串路径加载并调用，不直接调用。上报机制是：调用点
        （``actor.py`` 的 ``train_actor``）紧接着会执行 ``log_rollout_data``，那个函数遍历
        ``rollout_data`` 的所有键并逐个归约上报，所以往里塞一个标量 tensor 就会自动出现在
        日志里，无需改动 vime。标量 tensor 走 ``count=1`` 分支跨 DP 求平均；这里写入的值
        已在 :func:`explained_variance` 内部全局 all-reduce 过，各 rank 相同，故该平均是
        恒等操作。

        指标名为 ``rollout/value_explained_var``，落在 ``rollout/step`` 轴上而非
        ``train/step``——vime 没有给自定义代码留 ``train/step`` 轴的指标通道。

        ``--gamma 1.0`` 且 reward 只落在轨迹末尾时该指标不可读，原因见
        :func:`explained_variance`；那种配置下改看 ``critic-value_loss``。

    Args:
        args (argparse.Namespace): 运行参数，转发给 :func:`_local_mask`。
        rollout_id (int): 本次 rollout 的序号。当前未使用，是 vime 该 hook 的签名要求。
        rollout_data (dict[str, Any]): 本次 rollout 的数据，就地添加一个键。读取
            ``values``、``returns``（都是 per-sample 的 ``[cp_local_len_i]``）以及
            ``loss_masks``、``total_lengths``、``response_lengths``。

    Returns:
        None: 往 ``rollout_data`` 写入 ``value_explained_var``（标量 tensor）。缺少 critic
            的 ``values``/``returns``，或不在 pipeline 最后一个 stage 时，什么都不做。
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
    """把 loss_masks 切成与 values / returns 对齐的 CP-local 形状。

    vime 不对 loss_masks 做 CP 切分（存的是完整 response 长度），而 values / returns 是
    CP-local 的，cp_size > 1 时两者长度不同，直接 ``torch.cat`` 会形状不匹配。

    Args:
        args (argparse.Namespace): 运行参数。当前未读取任何字段，保留是为了与本模块其余函数
            的签名一致。
        rollout_data (dict[str, Any]): 读取 ``loss_masks``、``total_lengths``、
            ``response_lengths``。

    Returns:
        torch.Tensor: ``[N]``，float，N 与 ``torch.cat(values)`` 的长度相同。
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


if __name__ == "__main__":
    # 有相对导入，要以模块方式运行：
    # PYTHONPATH=/workspace/Megatron-LM python -m experiments.sao.metrics.report
    import os
    from argparse import Namespace

    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    from megatron.core import mpu

    mpu.initialize_model_parallel(1, 1)

    args = Namespace()
    returns = [torch.tensor([0.2, 0.4, 0.6]), torch.tensor([0.8, 1.0])]
    base = {
        "returns": returns,
        "loss_masks": [torch.ones(3), torch.ones(2)],
        "total_lengths": [5, 4],
        "response_lengths": [3, 2],
    }

    cases = {
        "完美预测": [r.clone() for r in returns],
        "有偏": [r + 0.3 for r in returns],
        "恒为均值": [torch.full_like(r, 0.6) for r in returns],
    }
    for name, values in cases.items():
        data = {**base, "values": values}
        report_critic_metrics(args, 0, data)
        print(f"{name:<10} value_explained_var = {data['value_explained_var'].item():+.4f}")

    no_critic = dict(base)
    report_critic_metrics(args, 0, no_critic)
    print(f"无 critic 时是否写入 = {'value_explained_var' in no_critic}")
