"""critic 质量指标。"""

import torch
import torch.distributed as dist


def explained_variance(
    returns: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    process_group: dist.ProcessGroup | None = None,
    epsilon: float = 1e-8,
) -> float:
    """critic 解释了多少 return 方差，``1 - Var(returns - values) / Var(returns)``。

    1 表示 critic 完全跟上 returns，0 表示不比预测均值更好，负值表示更差。相比 value loss
    的绝对值，它做了归一化，因此可以跨不同 lambda / reward 尺度横向比较。

    两个方差都来自全局统计：先在本 rank 累加五个求和量，再 all-reduce，最后一次性算出比值。
    不能各 rank 先算比值再平均——那样得到的是「比值的平均」而非「全局比值」。

    Note:
        目标方差为 0 时结果不可读。``--gamma 1.0`` 且 reward 只落在轨迹末尾时，折扣累积收益
        在每个位置都是同一个常数，分母退化，会得到很大的负数（线上实测 -9280），这不是 critic
        崩了。gamma 略小于 1 即恢复正常。该局限由
        tests/test_sao_metrics_cpu.py::test_zero_variance_target_makes_ev_unreadable 钉住。

        返回 Python float 而不是 tensor：这是整批比值，若当作 per-sample 指标走 vime 的
        归约会被求和再缩放成无意义的数。

    Args:
        returns (torch.Tensor): ``[N]``，回归目标。
        values (torch.Tensor): ``[N]``，critic 的预测值，形状与 ``returns`` 相同。
        mask (torch.Tensor): ``[N]``，非零表示该位置计入统计。
        process_group (dist.ProcessGroup | None): all-reduce 的通信组，通常传数据并行组。
            None 表示默认组。
        epsilon (float): 分母保护项。

    Returns:
        float: explained variance。有效位置不足 2 个时返回 0.0，此时方差无从估计。
    """
    error = returns - values
    stats = torch.tensor(
        [
            (returns * mask).sum(),
            ((returns**2) * mask).sum(),
            (error * mask).sum(),
            ((error**2) * mask).sum(),
            mask.sum(),
        ],
        device=returns.device,
        dtype=torch.float32,
    )
    dist.all_reduce(stats, group=process_group)
    returns_sum, returns_sq_sum, error_sum, error_sq_sum, count = stats.tolist()
    if count < 2:
        return 0.0

    returns_var = returns_sq_sum / count - (returns_sum / count) ** 2
    error_var = error_sq_sum / count - (error_sum / count) ** 2
    return 1.0 - error_var / (returns_var + epsilon)


if __name__ == "__main__":
    # python experiments/sao/metrics/explained_variance.py
    import os

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    torch.manual_seed(0)
    returns = torch.linspace(0.0, 1.0, 100)
    mask = torch.ones(100)

    cases = {
        "完美预测": returns.clone(),
        "加噪声": returns + torch.randn(100) * 0.05,
        "恒为均值": torch.full((100,), returns.mean().item()),
        "反着预测": returns.flip(0),
    }
    for name, values in cases.items():
        print(f"{name:<10} EV = {explained_variance(returns, values, mask):+.4f}")

    # 目标方差为 0：gamma=1 且 reward 只在末尾时的实际情形
    constant = torch.full((100,), 0.25)
    ev = explained_variance(constant, constant + torch.randn(100) * 0.01, mask)
    print(f"目标恒定   EV = {ev:+.1f}   (分母退化，不可读)")
