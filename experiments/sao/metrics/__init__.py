"""critic 诊断指标。不参与训练，只上报。

``report.report_critic_metrics`` 是 ``--rollout-data-postprocess-path`` 的入口。
"""

from .explained_variance import explained_variance
from .report import report_critic_metrics

__all__ = ["explained_variance", "report_critic_metrics"]
