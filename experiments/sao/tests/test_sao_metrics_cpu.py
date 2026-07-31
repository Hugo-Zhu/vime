"""explained variance 的 CPU 单测。

用 gloo 单进程 process group 走通 all_reduce 那条路径。
"""

import os

import pytest
import torch
import torch.distributed as dist

from experiments.sao.metrics import explained_variance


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
