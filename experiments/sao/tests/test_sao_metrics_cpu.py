"""explained variance 的 CPU 单测。

用 gloo 单进程 process group 走通 all_reduce 那条路径。
"""

import os

import pytest
import torch
import torch.distributed as dist

from experiments.sao.metrics.explained_variance import explained_variance


@pytest.fixture(scope="module")
def single_rank_pg():
    """单进程的 gloo process group，让 dist.all_reduce 成为恒等操作。"""
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29591")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        created = True
    else:
        created = False
    yield None
    if created:
        dist.destroy_process_group()


def test_perfect_critic_is_one(single_rank_pg):
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mask = torch.ones(4)
    ev = explained_variance(returns, returns.clone(), mask)
    assert ev == pytest.approx(1.0, abs=1e-6)


def test_mean_predictor_is_zero(single_rank_pg):
    """预测恒为均值的 critic，explained variance 应该是 0。"""
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    values = torch.full((4,), returns.mean())
    mask = torch.ones(4)
    ev = explained_variance(returns, values, mask)
    assert ev == pytest.approx(0.0, abs=1e-6)


def test_worse_than_mean_is_negative(single_rank_pg):
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    values = torch.tensor([4.0, 3.0, 2.0, 1.0])
    ev = explained_variance(returns, values, torch.ones(4))
    assert ev < 0.0


def test_mask_excludes_positions(single_rank_pg):
    """被 mask 掉的位置不参与统计。

    前 4 个位置 critic 完美，后 2 个位置故意给错，mask 掉后应该仍是 1。
    """
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, -99.0, 99.0])
    mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    ev = explained_variance(returns, values, mask)
    assert ev == pytest.approx(1.0, abs=1e-6)


def test_too_few_samples_returns_zero(single_rank_pg):
    returns = torch.tensor([1.0, 2.0])
    mask = torch.tensor([1.0, 0.0])
    assert explained_variance(returns, returns.clone(), mask) == 0.0


def test_zero_variance_target_makes_ev_unreadable(single_rank_pg):
    """记录一个已知局限：目标方差为 0 时 EV 不可读。

    ``--gamma 1.0`` 且 reward 只落在轨迹末尾时，折扣累积收益在每个位置都是同一个常数，
    EV 的分母（目标方差）为 0，于是数值变成很大的负数。线上实测 -9280 就是这么来的，
    并非 critic 崩了。

    gamma 略小于 1 就恢复正常，这条测试把两种情形都钉住。
    """
    T = 100
    reward = 0.25

    # gamma=1：每个位置的折扣累积收益都是同一个常数
    constant_target = torch.full((T,), reward)
    values = constant_target + torch.randn(T) * 0.01
    mask = torch.ones(T)

    assert constant_target.var() == 0.0
    assert explained_variance(constant_target, values, mask) < -100.0

    # gamma<1：目标有了方差，EV 回到可读区间
    gamma = 0.99
    decayed = torch.tensor([reward * gamma ** (T - 1 - t) for t in range(T)])
    ev = explained_variance(decayed, decayed + torch.randn(T) * 0.01, mask)
    assert -1.0 < ev <= 1.0, f"gamma<1 时应落在可读区间，实测 {ev}"
