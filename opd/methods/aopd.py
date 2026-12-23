"""AOPD with raw Top-K teacher mass, official-code sum scaling.

arxiv.org/abs/2605.06387: beta=1 uses the code scaling; beta=1/K matches
the paper's averaged imitation branch. The A <= 0 branch includes equality.
"""

import math

import torch

from .base import DistillationMethod, feature, forward_kl, policy_gradient_loss, sampled_advantage
from .registry import register_method


@register_method("aopd")
class AsymmetricOPD(DistillationMethod):
    defaults = {"beta": 1.0}
    required_features = frozenset({"student_on_teacher_topk", "teacher_topk_log_probs"})

    def __init__(self, config=None):
        super().__init__(config)
        self.beta = float(self.config.get("beta"))
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("AOPD beta must be finite and non-negative")

    def _loss(self, batch):
        advantage = sampled_advantage(batch)
        positive = advantage > 0
        student = feature(batch, "student_on_teacher_topk", support=True)
        teacher = feature(batch, "teacher_topk_log_probs", support=True, detach=True)
        imitation = forward_kl(student, teacher)
        pg = policy_gradient_loss(batch, advantage, self.config)
        return torch.where(positive, pg, self.beta * imitation), {
            "aopd/beta": self.beta,
            "aopd/imitation_fraction": (~positive & batch.mask.bool()).sum() / batch.mask.sum().clamp_min(1),
        }
