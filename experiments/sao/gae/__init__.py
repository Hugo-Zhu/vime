"""SAO 的 GAE：per-sample lambda（§4 的自适应 credit horizon）与非策略位置掩码。

- ``recursion``：纯数学，不依赖 megatron，可在 CPU 上单测
- ``batch``：dense batch 封装，处理 CP 的 gather / slice
"""

from .batch import sao_advantages_and_returns_batch
from .recursion import sao_gae

__all__ = ["sao_advantages_and_returns_batch", "sao_gae"]
