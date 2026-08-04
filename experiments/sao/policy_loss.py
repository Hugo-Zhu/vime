"""SAO 的策略损失，通过 ``--loss-type custom_loss`` + ``--custom-loss-function-path`` 接入。

签名与 vime 内置的 ``policy_loss_function`` 一致，唯一的区别是裁剪方式：内置的是标准 PPO
（``max(-r*A, -clamp(r)*A)``，截到边界后梯度仍非零，且只在对目标不利的一侧生效，因此与 A
的正负有关）；SAO 是严格双边屏蔽，出了信任区间直接置零，与 A 的正负无关。
"""

import torch


def compute_sao_policy_loss(args, batch, logits, sum_of_sample_mean):
    """计算 SAO 策略损失：对超出信任区间的 token 屏蔽梯度。

    损失由三项组成，与 vime 内置 ``policy_loss_function`` 相同：pg 项、熵正则、可选的 KL
    惩罚。区别只在 pg 项的加权方式，公式见 SAO_CORE_IMPROVEMENTS.md §3。

    ``old_log_probs`` 取自哪里由 ``--use-rollout-logprobs`` 决定：置位时用实际生成该 token 的
    rollout policy（§2），否则用 actor 重算的 log-prob（PPO 的做法）。

    Note:
        本函数由 vime 的 ``loss_function`` 按字符串路径加载并调用，不直接调用。需要同时配置
        ``--loss-type custom_loss`` 和
        ``--custom-loss-function-path experiments.sao.policy_loss.compute_sao_policy_loss``。

        下文的 ``N`` 指本 micro-batch 内各样本 response 长度之和。context parallel 下每个
        rank 只持有自己那一段，故 ``N`` 是 CP-local 的。

    Args:
        args (argparse.Namespace): 运行参数。读取 ``eps_clip``（信任区间下界偏移）、
            ``eps_clip_high``（上界偏移）、``entropy_coef``、``use_kl_loss``、
            ``kl_loss_coef``、``kl_loss_type``、``use_unbiased_kl``、
            ``use_rollout_logprobs``。``eps_clip_high`` 未显式设置时由 vime 在参数校验阶段
            兜底为 ``eps_clip``，此处无需再判空。
        batch (dict[str, Any]): 本 micro-batch 数据。用到的键：

            - ``advantages`` (list[Tensor]): 每样本 ``[resp_len_i]``，
              由 :mod:`experiments.sao.advantage` 写入
            - ``rollout_log_probs`` / ``log_probs`` (list[Tensor]): 同上形状，作
              ``old_log_probs``
            - ``ref_log_probs`` (list[Tensor]): 同上形状，仅 ``use_kl_loss`` 时需要
            - ``unconcat_tokens`` (list[Tensor]): 每样本 prompt+response 的 token id
            - ``total_lengths`` / ``response_lengths`` (list[int]): 每样本长度
            - ``max_seq_lens`` (list[int] | None): 仅 ``qkv_format='bshd'`` 时存在
        logits (torch.Tensor): 模型输出，形状 ``[1, T, V]``；``--chunked-lm-head`` 下是
            ``[1, T, H]`` 的 decoder hidden states，投影在 ``get_log_probs_and_entropy``
            内部完成。
        sum_of_sample_mean (Callable[[Tensor], Tensor]): 由 vime 构造的归约算子，把 ``[N]``
            的逐 token 值按 loss mask 和 CP 折算成标量。分母与内置实现同源，调用方无需自己
            处理归一化。

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]: 二元组 ``(loss, metrics)``。

            - ``loss``: 标量，参与反向传播
            - ``metrics``: 已 detach 的标量字典，键为 ``loss``、``pg_loss``、
              ``entropy_loss``、``pg_clipfrac``、``ppo_kl``，以及 ``use_kl_loss``
              置位时的 ``kl_loss``。其中 ``pg_clipfrac`` 是被屏蔽 token 的比例，
              可用来判断信任区间是否过窄
    """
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


if __name__ == "__main__":
    # PYTHONPATH=/workspace/Megatron-LM python experiments/sao/policy_loss.py
    import os
    from argparse import Namespace

    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    from megatron.core import mpu

    mpu.initialize_model_parallel(1, 1)

    torch.manual_seed(0)
    resp_lens, total_lens = [3, 2], [5, 4]
    n_tokens, vocab_size = sum(total_lens), 16

    args = Namespace(
        eps_clip=0.2,
        eps_clip_high=0.5,
        entropy_coef=0.001,
        use_rollout_logprobs=True,
        use_kl_loss=True,
        kl_loss_coef=0.1,
        kl_loss_type="low_var_kl",
        use_unbiased_kl=False,
        qkv_format="thd",
        allgather_cp=False,
        log_probs_chunk_size=0,
    )
    batch = {
        "advantages": [torch.tensor([1.0, 2.0, -1.0]), torch.tensor([1.0, -0.5])],
        "rollout_log_probs": [torch.zeros(3), torch.zeros(2)],
        "ref_log_probs": [torch.full((3,), -0.1), torch.full((2,), -0.1)],
        "unconcat_tokens": [torch.randint(0, vocab_size, (n,)) for n in total_lens],
        "total_lengths": total_lens,
        "response_lengths": resp_lens,
    }
    logits = torch.randn(1, n_tokens, vocab_size, requires_grad=True)

    loss, metrics = compute_sao_policy_loss(args, batch, logits, sum_of_sample_mean=lambda x: x.mean())
    for k, v in metrics.items():
        print(f"{k:<12} = {v.item():+.6f}")

    loss.backward()
    print(f"grad norm    = {logits.grad.norm().item():.6f}")
