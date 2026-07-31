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
    """critic 解释了多少 return 的方差，按整批统计。

    ``1 - Var(returns - values) / Var(returns)``，两个方差都来自全局统计而非本 rank 的
    分片。1 表示 critic 完全跟上了 returns，0 表示它不比预测均值更好，负值表示更差。

    返回 float 而不是 tensor：这是一个整批比值，不能走 per-sample 的指标归约。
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
