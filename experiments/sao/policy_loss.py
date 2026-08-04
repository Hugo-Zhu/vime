"""SAO 的策略损失，通过 ``--loss-type custom_loss`` + ``--custom-loss-function-path`` 接入。

签名与 vime 内置的 ``policy_loss_function`` 一致，唯一的区别是裁剪方式：内置的是标准 PPO
（``max(-r*A, -clamp(r)*A)``，截到边界后梯度仍非零，且只在对目标不利的一侧生效，因此与 A
的正负有关）；SAO 是严格双边屏蔽，出了信任区间直接置零，与 A 的正负无关。
"""

import torch


def compute_sao_policy_loss(args, batch, logits, sum_of_sample_mean):
    """SAO 策略损失：严格双边 token 屏蔽。"""
    # 延迟导入，与 gae/batch.py 同理：让本模块在纯 CPU 环境下也能被导入
    from vime.backends.megatron_utils.loss import get_log_probs_and_entropy
    from vime.utils.ppo_utils import compute_approx_kl

    advantages = torch.cat(batch["advantages"], dim=0)
    old_log_probs = batch["rollout_log_probs"] if args.use_rollout_logprobs else batch.get("log_probs")

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=args.entropy_coef != 0.0 or args.kl_loss_coef != 0.0,
        max_seq_lens=max_seq_lens,
    )

    log_probs = log_probs_and_entropy["log_probs"]
    if not args.use_rollout_logprobs and not old_log_probs:
        old_log_probs = [log_prob.detach() for log_prob in log_probs]

    old_log_probs = torch.cat(old_log_probs, dim=0)
    log_probs = torch.cat(log_probs, dim=0)

    # 沿用内置实现的约定：ppo_kl = old - new，ratio = exp(-ppo_kl)
    ppo_kl = old_log_probs - log_probs
    ratio = (-ppo_kl).exp()

    keep = (ratio > 1.0 - args.eps_clip) & (ratio < 1.0 + args.eps_clip_high)
    pg_loss = -torch.where(keep, ratio, torch.zeros_like(ratio)) * advantages
    pg_clipfrac = (~keep).float()

    pg_loss = sum_of_sample_mean(pg_loss)
    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl = sum_of_sample_mean(ppo_kl)

    if "entropy" in log_probs_and_entropy:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
    else:
        entropy_loss = torch.zeros((), device=pg_loss.device)

    loss = pg_loss - args.entropy_coef * entropy_loss

    if args.use_kl_loss:
        ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
        importance_ratio = torch.exp(log_probs - old_log_probs) if args.use_unbiased_kl else None
        kl = compute_approx_kl(
            log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
            importance_ratio=importance_ratio,
        )
        kl_loss = sum_of_sample_mean(kl)
        loss = loss + args.kl_loss_coef * kl_loss

    # 空张量时也要让梯度能回传，否则 CP 下其他 rank 会死锁
    if log_probs.numel() == 0:
        loss += 0 * logits.sum()

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
    }
    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    return loss, reported_loss
