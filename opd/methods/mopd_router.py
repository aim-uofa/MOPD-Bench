"""MOPD-Router / ExpertAlign (arXiv:2609.30837), sampled-token PG."""

import math

from .base import DistillationMethod, feature, policy_gradient_loss
from .registry import register_method


@register_method("mopd_router")
class MOPDRouter(DistillationMethod):
    defaults = {"weighting": "cosine", "alignment_epsilon": 1e-6}
    required_features = frozenset({"routed_advantage"})

    def __init__(self, config=None):
        super().__init__(config)
        if self.config.get("weighting") not in {"cosine", "uniform"}:
            raise ValueError("ExpertAlign weighting must be cosine or uniform")
        margin = self.config.get("alignment_epsilon")
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("alignment_epsilon must be finite and nonnegative")

    def _loss(self, batch):
        advantage = feature(batch, "routed_advantage", detach=True)
        return policy_gradient_loss(batch, advantage, self.config), {}
