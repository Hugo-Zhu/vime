"""batch 层的 CPU 单测（cp_size == 1）。

megatron 在纯 CPU 环境装不上，这里塞一个假的 ``megatron.core.mpu``，只提供
``get_context_parallel_world_size`` 返回 1。cp_size > 1 的路径依赖真实的 CP 通信，
只能在多卡环境验证，不在这里覆盖。
"""

import sys
import types

import pytest
import torch


@pytest.fixture(autouse=True)
def fake_mpu(monkeypatch):
    """伪造 megatron.core.mpu，让 cp_size 恒为 1。"""
    if "megatron" in sys.modules:
        yield
        return

    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    mpu = types.SimpleNamespace(get_context_parallel_world_size=lambda: 1)
    core.mpu = mpu
    megatron.core = core

    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    yield


def _run(values, rewards, response_lengths, gamma=0.99, lambd=0.95, masks=None):
    from experiments.sao.gae.batch import sao_advantages_and_returns_batch

    total_lengths = [L + 3 for L in response_lengths]  # prompt 长度随便给，cp=1 时不参与
    return sao_advantages_and_returns_batch(
        total_lengths,
        response_lengths,
        values,
        rewards,
        gamma,
        lambd,
        loss_masks_list=masks,
    )


def test_output_lengths_match_response_lengths():
    """返回的每条 advantages / returns 长度应等于该样本的 response 长度。"""
    response_lengths = [5, 3, 8]
    values = [torch.randn(L) for L in response_lengths]
    rewards = [torch.zeros(L) for L in response_lengths]

    advantages, returns = _run(values, rewards, response_lengths)

    assert [len(a) for a in advantages] == response_lengths
    assert [len(r) for r in returns] == response_lengths


def test_padding_does_not_leak_into_short_samples():
    """长短样本混在一批里，短样本的结果应与它单独跑时一致。

    dense batch 会把所有样本右填充到 max_len，如果填充位置泄漏进递归，短样本会被带偏。
    """
    torch.manual_seed(0)
    short_v = torch.randn(3)
    short_r = torch.zeros(3)
    short_r[-1] = 1.0

    alone, _ = _run([short_v], [short_r], [3])
    mixed, _ = _run(
        [short_v, torch.randn(9)],
        [short_r, torch.zeros(9)],
        [3, 9],
    )

    torch.testing.assert_close(mixed[0], alone[0])


def test_mask_all_ones_matches_no_mask():
    """mask 全 1 时应与不传 mask 一致。"""
    response_lengths = [4, 6]
    torch.manual_seed(1)
    values = [torch.randn(L) for L in response_lengths]
    rewards = [torch.zeros(L) for L in response_lengths]
    masks = [torch.ones(L) for L in response_lengths]

    no_mask, _ = _run(values, rewards, response_lengths)
    with_mask, _ = _run(values, rewards, response_lengths, masks=masks)

    for a, b in zip(no_mask, with_mask, strict=True):
        torch.testing.assert_close(a, b)


def test_per_sample_lambda_accepted():
    """per-sample lambda 张量应该能一路传到 GAE。"""
    response_lengths = [4, 4]
    values = [torch.zeros(4), torch.zeros(4)]
    rewards = [torch.zeros(4), torch.zeros(4)]
    rewards[0][-1] = 1.0
    rewards[1][-1] = 1.0

    advantages, _ = _run(values, rewards, response_lengths, gamma=1.0, lambd=torch.tensor([1.0, 0.0]))

    # lambd=1 时 reward 一路传到开头；lambd=0 时只留在最后一个位置。
    torch.testing.assert_close(advantages[0][0], torch.tensor(1.0))
    torch.testing.assert_close(advantages[1][0], torch.tensor(0.0))


def test_returns_equal_advantages_plus_values():
    response_lengths = [5]
    torch.manual_seed(2)
    values = [torch.randn(5)]
    rewards = [torch.randn(5)]

    advantages, returns = _run(values, rewards, response_lengths)

    torch.testing.assert_close(returns[0], advantages[0] + values[0])
