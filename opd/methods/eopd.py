"""Entropy-gated teacher-normalized Top-K FKL: arxiv.org/abs/2603.07079."""

import math

from .base import DistillationMethod, feature, forward_kl, policy_gradient_loss, sampled_advantage
from .registry import register_method


@register_method("eopd")
class EntropyAwareOPD(DistillationMethod):
    defaults = {"beta": 1.0, "tau": 0.8}
    required_features = frozenset({"teacher_entropy", "teacher_topk_log_probs", "student_on_teacher_topk"})

    def __init__(self, config=None):
        super().__init__(config)
        self.beta, self.tau = float(self.config.get("beta")), float(self.config.get("tau"))
        if not math.isfinite(self.beta) or self.beta < 0 or not math.isfinite(self.tau) or self.tau < 0:
            raise ValueError("EOPD beta and tau must be finite and non-negative")

    def _loss(self, batch):
        student = feature(batch, "student_on_teacher_topk", support=True)
        teacher = feature(batch, "teacher_topk_log_probs", support=True, detach=True)
        entropy = feature(batch, "teacher_entropy", detach=True)
        high_entropy = entropy > self.tau
        fkl = forward_kl(student, teacher, normalize_teacher=True)
        pg = policy_gradient_loss(batch, sampled_advantage(batch), self.config)
        loss = pg + self.beta * high_entropy.to(fkl.dtype) * fkl
        return loss, {"eopd/beta": self.beta, "eopd/tau": self.tau,
                      "eopd/high_entropy_fraction": (high_entropy & batch.mask.bool()).sum() / batch.mask.sum().clamp_min(1)}
