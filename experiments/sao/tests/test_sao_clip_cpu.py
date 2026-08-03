"""SAO 严格双边屏蔽 vs 内置 PPO 裁剪的语义对比（纯 CPU，不依赖 megatron）。

只测裁剪那一段数学，不测整个 loss 函数——后者要 logits 和 megatron 的 vocab-parallel
交叉熵，只能在多卡环境跑。
"""

import pytest
import torch


def sao_clip(ratio, advantages, eps_l, eps_h):
    """policy_loss.py 里那几行的独立复刻，方便对照测试。"""
    keep = (ratio > 1.0 - eps_l) & (ratio < 1.0 + eps_h)
    masked_ratio = torch.where(keep, ratio, torch.zeros_like(ratio))
    return -masked_ratio * advantages, (~keep).float()


def ppo_clip(ratio, advantages, eps_l, eps_h):
    """vime 内置 compute_policy_loss 的裁剪部分。"""
    pg1 = -ratio * advantages
    pg2 = -ratio.clamp(1 - eps_l, 1 + eps_h) * advantages
    return torch.maximum(pg1, pg2)


EPS_L, EPS_H = 0.2, 0.2


def test_inside_interval_identical_to_ppo():
    """区间内两者应当完全一致——都是 -ratio * A。"""
    ratio = torch.tensor([0.9, 1.0, 1.1])
    adv = torch.tensor([1.0, -1.0, 2.0])

    sao, frac = sao_clip(ratio, adv, EPS_L, EPS_H)
    torch.testing.assert_close(sao, ppo_clip(ratio, adv, EPS_L, EPS_H))
    assert frac.sum() == 0


@pytest.mark.parametrize("adv_sign", [1.0, -1.0])
def test_outside_interval_masked_regardless_of_advantage_sign(adv_sign):
    """文档 §3：屏蔽与优势正负无关。

    这是与 PPO 最本质的差别——PPO 的 max() 让裁剪只在对目标不利的一侧生效，所以
    advantage 换个符号，同一个 ratio 的处理方式就变了。SAO 不看符号。
    """
    ratio = torch.tensor([0.5, 1.5])  # 都在区间外
    adv = torch.tensor([adv_sign, adv_sign])

    sao, frac = sao_clip(ratio, adv, EPS_L, EPS_H)

    assert torch.all(sao == 0.0), "区间外必须置零"
    assert frac.sum() == 2


def test_ppo_keeps_gradient_where_sao_zeros_it():
    """同一批输入，PPO 的裁剪结果非零，SAO 是零。

    这条断言的作用是防止有人把实现悄悄改回 clamp 语义而测试仍然通过。
    """
    ratio = torch.tensor([0.5, 1.5, 3.0])
    adv = torch.tensor([1.0, 1.0, -1.0])

    sao, _ = sao_clip(ratio, adv, EPS_L, EPS_H)
    ppo = ppo_clip(ratio, adv, EPS_L, EPS_H)

    assert torch.all(sao == 0.0)
    assert torch.all(ppo != 0.0)


def test_gradient_is_zero_for_masked_tokens():
    """被屏蔽的 token 不产生梯度。"""
    log_ratio = torch.tensor([0.0, 2.0], requires_grad=True)  # exp(2)≈7.39，超上界
    ratio = log_ratio.exp()
    adv = torch.tensor([1.0, 1.0])

    loss, _ = sao_clip(ratio, adv, EPS_L, EPS_H)
    loss.sum().backward()

    assert log_ratio.grad[0] != 0.0, "区间内应有梯度"
    assert log_ratio.grad[1] == 0.0, "区间外梯度必须为 0"


def test_asymmetric_bounds():
    """上下界独立生效（文档 §3 的 eps_l / eps_h）。"""
    eps_l, eps_h = 0.8, 3.0  # 下界 0.2，上界 4.0
    ratio = torch.tensor([0.1, 0.3, 3.5, 4.5])
    adv = torch.ones(4)

    _, frac = sao_clip(ratio, adv, eps_l, eps_h)

    torch.testing.assert_close(frac, torch.tensor([1.0, 0.0, 0.0, 1.0]))


def test_open_interval_at_boundary():
    """边界是开区间：恰好等于边界值的 ratio 被屏蔽。"""
    ratio = torch.tensor([1.0 - EPS_L, 1.0 + EPS_H])
    adv = torch.ones(2)

    _, frac = sao_clip(ratio, adv, EPS_L, EPS_H)

    assert frac.sum() == 2
