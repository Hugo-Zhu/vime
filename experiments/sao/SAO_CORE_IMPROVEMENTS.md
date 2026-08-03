# SAO 核心改进

SAO（Single-Rollout Asynchronous Optimization）面向 LLM Agent 的长轨迹异步强化学习。PPO 本身不要求 Group Rollout，因此 Single Rollout 主要是 SAO 相对 GRPO 的改动；SAO 相对 PPO 的关键变化是异步策略校正、严格双边裁剪和针对 Agent 轨迹的价值估计。

## 1. Single-Rollout 异步训练

每个 prompt 只生成一条轨迹，轨迹完成后即可进入训练，不需要等待同一 prompt 的其他轨迹。该设计主要解决 GRPO Group Rollout 中等待最慢轨迹的问题。

## 2. 使用 Rollout Policy 进行重要性采样

PPO 使用旧策略作为分母：

$$
r_t^{\mathrm{PPO}}(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

SAO 使用实际生成该 token 的 Rollout Policy：

$$
r_t^{\mathrm{SAO}}(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{rollout}}(a_t\mid s_t)}
=\exp\!\left(
\log\pi_\theta(a_t\mid s_t)
-\log\pi_{\mathrm{rollout}}(a_t\mid s_t)
\right).
$$

这样无需维护多个历史旧策略，但生成轨迹时必须保存逐 token 的 Rollout log-prob。

## 3. 严格双边 Token 裁剪

PPO 使用 clipped surrogate objective：

$$
L^{\mathrm{PPO}}(\theta)
=\mathbb{E}_t\!\left[
\min\!\left(
r_t\hat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
$$

SAO 对超出信任区间的 token 直接屏蔽梯度：

$$
f(r_t;\epsilon_l,\epsilon_h)=
\begin{cases}
r_t, & 1-\epsilon_l<r_t<1+\epsilon_h,\\
0, & \text{otherwise},
\end{cases}
$$

$$
L^{\mathrm{SAO}}(\theta)
=\mathbb{E}_t\!\left[
f(r_t;\epsilon_l,\epsilon_h)\,
\hat A_t\log\pi_\theta(a_t\mid s_t)
\right].
$$

该裁剪与优势的正负无关：只要新策略与 Rollout Policy 偏离过大，该 token 就不参与更新。

## 4. Skip-Observation GAE

GAE 将奖励和 Critic 的价值预测转换成 token 级优势及价值目标：

$$
\{r_t,V(s_t)\}
\xrightarrow{\mathrm{GAE}}
\{\hat A_t,\hat R_t\},
\qquad
\hat R_t=\hat A_t+V(s_t).
$$

其中 $\hat A_t$ 用于加权 Actor 的 token loss，$\hat R_t$ 用于训练 Critic：

$$
L_{\mathrm{actor}}
=-\sum_t m_t\hat A_t\log\pi_\theta(a_t\mid s_t),
\qquad
L_{\mathrm{critic}}
=\sum_t\left(V_\phi(s_t)-\hat R_t\right)^2.
$$

Agent 轨迹通常交替包含模型动作 $a_i$ 和环境观察 $o_i$：

$$
\mathcal{T}=[a_0,o_0,a_1,o_1,\ldots].
$$

如果先对所有相邻 token 运行普通 GAE，再仅通过 loss mask 设置 $m_t=0$，Observation 虽然不直接产生 loss，但它的 value 和 advantage 仍会影响前面动作的优势：

$$
\hat A(a_{i,N})
=\delta(a_{i,N})
+\gamma\lambda\hat A(o_{i,0}).
$$

因此，仅在 loss 阶段 mask Observation 不等于 Skip-Observation GAE。SAO 在 GAE 递推阶段直接跳过 Observation，将当前动作末尾连接到下一动作开头：

$$
a_{i,N}
\xrightarrow{\text{skip }o_i}
a_{i+1,0}.
$$

对应计算为：

$$
\delta
=r_t+\gamma V(a_{i+1,0})-V(a_{i,N}),
$$

$$
\hat A(a_{i,N})
=\delta+\gamma\lambda\hat A(a_{i+1,0}).
$$

实现时除 rewards、values、done、$\gamma$ 和 $\lambda$ 外，还需要 `action_mask` 或 `next_action_index` 来标记并跨过 Observation。输出仍是动作 token 的 $\hat A_t$ 和 $\hat R_t$，但其数值不再经过 Observation token 的价值递推。

Observation 只是被排除出优势递推，并未从模型上下文中删除。计算 $V(a_{i+1,0})$ 时，Critic 仍然能够看到完整的 $o_i$。

## 5. Critic 更快更新

为降低 Single Rollout 优势估计的方差，Critic 的更新频率高于 Actor：

$$
N_{\mathrm{critic}}=K\,N_{\mathrm{actor}},\qquad K>1.
$$

论文实验取 $K=2$，即 Actor 每更新一次，Critic 更新两次。论文还通过冻结 Critic 的 Attention 参数和扩大价值模型预训练数据来提高稳定性。

## 总结

$$
\boxed{
\mathrm{SAO}
=\text{Single-Rollout 异步训练}
+\text{Rollout-Policy IS}
+\text{双边 Token 屏蔽}
+\text{Skip-Observation GAE}
+\text{更快的 Critic 更新}
}
$$

参考论文：[PPO](https://arxiv.org/abs/1707.06347)；[SAO](https://arxiv.org/html/2607.07508v1)。
