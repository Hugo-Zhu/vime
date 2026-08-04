"""SAO GAE 的 CPU 单测。不需要 megatron / GPU。"""

import pytest
import torch

from experiments.sao.gae.recursion import sao_gae
from vime.utils.ppo_utils import vanilla_gae


@pytest.mark.parametrize("gamma,lambd", [(1.0, 1.0), (0.99, 0.95), (0.9, 0.5)])
def test_no_mask_matches_builtin(gamma, lambd):
    """不传 mask、lambd 为标量时，应与 vime 内置 vanilla_gae 逐元素一致。"""
    torch.manual_seed(0)
    rewards = torch.randn(8, 64)
    values = torch.randn(8, 64)

    ref_adv, ref_ret = vanilla_gae(rewards=rewards, values=values, gamma=gamma, lambd=lambd)
    adv, ret = sao_gae(rewards=rewards, values=values, gamma=gamma, lambd=lambd)

    torch.testing.assert_close(adv, ref_adv)
    torch.testing.assert_close(ret, ref_ret)


def test_all_ones_mask_matches_no_mask():
    """mask 全 1 应该复现无 mask 的教科书结果。"""
    torch.manual_seed(1)
    rewards = torch.randn(4, 32)
    values = torch.randn(4, 32)
    mask = torch.ones(4, 32)

    ref_adv, ref_ret = sao_gae(rewards=rewards, values=values, gamma=0.99, lambd=0.95)
    adv, ret = sao_gae(rewards=rewards, values=values, gamma=0.99, lambd=0.95, mask=mask)

    torch.testing.assert_close(adv, ref_adv)
    torch.testing.assert_close(ret, ref_ret)


def test_per_sample_lambda_matches_scalar_per_row():
    """per-sample lambda 的每一行，应等于用该行 lambda 单独跑标量版本的结果。"""
    torch.manual_seed(2)
    rewards = torch.randn(3, 16)
    values = torch.randn(3, 16)
    lambdas = torch.tensor([1.0, 0.9, 0.5])

    adv, _ = sao_gae(rewards=rewards, values=values, gamma=0.99, lambd=lambdas)

    for i in range(3):
        row_adv, _ = sao_gae(
            rewards=rewards[i : i + 1],
            values=values[i : i + 1],
            gamma=0.99,
            lambd=float(lambdas[i]),
        )
        torch.testing.assert_close(adv[i : i + 1], row_adv)


def test_masked_positions_get_zero_advantage():
    """mask 为 0 的位置不产生 advantage。"""
    rewards = torch.zeros(1, 6)
    values = torch.randn(1, 6)
    mask = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]])

    adv, _ = sao_gae(rewards=rewards, values=values, gamma=0.99, lambd=0.95, mask=mask)

    assert adv[0, 1] == 0.0
    assert adv[0, 2] == 0.0
    assert adv[0, 4] == 0.0


@pytest.mark.parametrize("reward_pos,expected_power", [(1, 0), (2, 1), (3, 2)])
def test_reward_on_masked_position_carried_back_discounted(reward_pos, expected_power):
    """落在非动作位置上的 reward，带折扣回传给前一个动作位置。

    折扣次数是 ``gamma^(p - t - 1)``：紧跟在动作之后的 reward 不打折。这与标准 GAE 里
    ``delta_t = r_t + gamma * V(t+1) - V(t)`` 对 ``r_t`` 不打折的约定一致——动作之后那一
    段观测里拿到的 reward，算作这个动作自己那一步的收益。

    构造：values 全 0，动作位置是 t=0 和 t=4，中间 t=1..3 都是非动作位置。
    """
    gamma = 0.5
    rewards = torch.zeros(1, 5)
    rewards[0, reward_pos] = 1.0
    values = torch.zeros(1, 5)
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0]])

    adv, _ = sao_gae(rewards=rewards, values=values, gamma=gamma, lambd=1.0, mask=mask)

    # t=4 在 reward 之后，拿不到它。
    assert adv[0, 4] == 0.0
    torch.testing.assert_close(adv[0, 0], torch.tensor(gamma**expected_power))


def test_masked_values_stay_out_of_recursion():
    """非动作位置的 value 预测不进入递归。

    动作位置的 delta 应该用「下一个动作位置」的 value，而不是紧邻的下一个位置。
    """
    gamma, lambd = 1.0, 1.0
    rewards = torch.zeros(1, 3)
    # t=1 是非动作位置，给它一个很大的 value；如果它进了递归，结果会被带偏。
    values = torch.tensor([[0.0, 100.0, 7.0]])
    mask = torch.tensor([[1.0, 0.0, 1.0]])

    adv, _ = sao_gae(rewards=rewards, values=values, gamma=gamma, lambd=lambd, mask=mask)

    # t=0 的 delta = 0 + gamma * V(t=2) - V(t=0) = 7，再加上 t=2 传回来的 gae。
    # t=2 的 gae = 0 + 0 - 7 = -7。所以 t=0 的 advantage = 7 + (-7) = 0。
    # 关键是 V(t=1)=100 完全没有参与。
    torch.testing.assert_close(adv[0, 2], torch.tensor(-7.0))
    torch.testing.assert_close(adv[0, 0], torch.tensor(0.0))
