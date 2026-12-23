"""Extrapolated OPD (ExOPD): reward extrapolation against a frozen reference base."""

import math

from .base import DistillationMethod, feature, policy_gradient_loss
from .registry import register_method


@register_method("exopd")
class ExtrapolatedOPD(DistillationMethod):
    defaults = {"lambda": 1.2}
    required_features = frozenset({"reference_log_probs"})

    def __init__(self, config=None):
        super().__init__(config)
        self.reward_scale = float(self.config.get("lambda"))
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0:
            raise ValueError("ExOPD lambda must be positive and finite")

    def _loss(self, batch):
        teacher = feature(batch, "teacher_log_probs", detach=True)
        old = feature(batch, "old_log_probs", detach=True)
        reference = feature(batch, "reference_log_probs", detach=True)
        advantage = self.reward_scale * (teacher - reference) - (old - reference)
        return policy_gradient_loss(batch, advantage, self.config), {"exopd/lambda": self.reward_scale}
