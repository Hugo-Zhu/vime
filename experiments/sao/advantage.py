"""SAO 的 advantage 函数，通过 ``--custom-advantage-function-path`` 接入。

调用点是 ``vime/backends/megatron_utils/loss.py``，签名为 ``fn(args, rollout_data)``，
需要就地写入 ``rollout_data["advantages"]`` 与 ``["returns"]``。调用时机在 kl 计算之后，
在 OPD / normalize_advantages 之前，所以这两者仍由 vime 接管。
"""

import torch

from .gae import sao_advantages_and_returns_batch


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
    """计算 SAO 的 advantages 与 returns，就地写回 ``rollout_data``。

    在内置 PPO GAE 的基础上加两项（§4）：lambda 随 response 长度自适应，以及把策略未生成的
    位置排除出递归。两项都由 ``sao_config.yaml`` 里的开关控制，全关时结果与内置 PPO 分支
    逐元素一致。

    产出的 ``returns`` 同时是 critic 的回归目标——critic 在 ``train_critic`` 里用自己那份
    args 另调一次本函数，不是从 actor 拿结果。

    Note:
        本函数由 vime 的 ``compute_advantages_and_returns`` 按字符串路径加载并调用，不直接
        调用。仅在 pipeline 最后一个 stage 执行，之前的 stage 已在调用点 early return。

        调用时机在 kl 计算之后、OPD 与 ``--normalize-advantages`` 之前，后两者仍由 vime
        接管，本函数无需处理。

        写入的两个键都是 CP-local 长度，与 ``values`` 对齐；context parallel 下每个 rank
        只持有序列的一部分。

    Args:
        args (argparse.Namespace): 运行参数。读取 ``gamma``、``lambd``、``kl_coef``，以及
            两个来自 ``--custom-config-path`` 的 SAO 开关：``gae_lambda_alpha``（大于 0 时
            启用长度自适应 lambda）、``skip_observation_gae``（是否排除非策略位置）。后两者
            用 ``getattr`` 取默认值，未配置时退化为内置 PPO 行为。
        rollout_data (dict[str, Any]): 本次 rollout 的数据，就地修改。读取的键：

            - ``values`` (list[Tensor]): 每样本 ``[resp_len_i]``，critic 的预测值。
              没有 critic 时为 None，此时断言失败
            - ``rewards`` (list[float]): 每样本一个标量，整条轨迹的最终 reward
            - ``kl`` (list[Tensor]): 每样本 ``[resp_len_i]``，由调用点在此之前写入；
              ``--kl-coef 0`` 时是全零
            - ``loss_masks`` (list[Tensor]): 每样本 ``[resp_len_i]``，1 表示该位置由策略
              生成。注意它是**完整 response 长度**，不做 CP 切分，与 ``values`` 不同
            - ``response_lengths`` / ``total_lengths`` (list[int]): 每样本长度

    Returns:
        None: 结果写在 ``rollout_data`` 里：

            - ``advantages`` (list[Tensor]): 每样本 ``[resp_len_i]``，喂给 actor 的
              策略梯度权重
            - ``returns`` (list[Tensor]): 同上形状，critic 的回归目标
    """
    from megatron.core import mpu

    values: list[torch.Tensor] | None = rollout_data.get("values")
    assert values is not None, "SAO advantage 需要 critic，请确认 --use-critic 已开启"

    rewards: list[float] = rollout_data["rewards"]
    kl: list[torch.Tensor] = rollout_data["kl"]
    response_lengths: list[int] = rollout_data["response_lengths"]
    total_lengths: list[int] = rollout_data["total_lengths"]
    loss_masks: list[torch.Tensor] = rollout_data["loss_masks"]

    # CP 的 zigzag 布局下 rank 0 同时持有序列首尾两块，所以它 local 张量的最后一个元素
    # 就是 response 的最后一个 token —— 这个判断不能改成 cp_size - 1。
    # 内置实现在此处用 ``k *= kl_coef`` 就地改写了 rollout_data["kl"]，会污染之后上报的
    # kl 指标，这里不就地写。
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


if __name__ == "__main__":
    # 有相对导入，要以模块方式运行：
    # PYTHONPATH=/workspace/Megatron-LM python -m experiments.sao.advantage
    import os
    from argparse import Namespace

    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    from megatron.core import mpu

    mpu.initialize_model_parallel(1, 1)

    resp_lens, total_lens = [4, 3], [6, 5]

    args = Namespace(
        gamma=1.0,
        lambd=1.0,
        kl_coef=0.0,
        gae_lambda_alpha=1.5,
        skip_observation_gae=True,
    )
    rollout_data = {
        "values": [torch.zeros(3), torch.zeros(2)],
        "rewards": [1.0, 1.0],
        "kl": [torch.zeros(3), torch.zeros(2)],
        # 样本 0 的中间位置模拟工具输出，不由策略生成
        "loss_masks": [torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, 1.0])],
        "response_lengths": [3, 2],
        "total_lengths": [5, 4],
    }

    compute_sao_advantages(args, rollout_data)
    for i in range(2):
        print(f"样本 {i}: mask={rollout_data['loss_masks'][i].tolist()}")
        print(f"  advantages = {[round(x, 4) for x in rollout_data['advantages'][i].tolist()]}")
        print(f"  returns    = {[round(x, 4) for x in rollout_data['returns'][i].tolist()]}")
