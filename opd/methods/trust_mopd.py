"""TrustMOPD (arXiv:2609.23697v3), normalized geometric target on student Top-K."""

import math

from .base import DistillationMethod, feature, reverse_kl
from .registry import register_method


@register_method("trust_mopd")
class TrustMOPD(DistillationMethod):
    defaults = {"gamma": 7.0, "calibration_batches": 8}
    required_features = frozenset({"student_on_student_topk", "mixed_teacher_topk_log_probs"})

    def __init__(self, config=None):
        super().__init__(config)
        gamma, batches = self.config.get("gamma"), self.config.get("calibration_batches")
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("TrustMOPD gamma must be positive and finite")
        if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
            raise ValueError("calibration_batches must be a positive integer")

    def _loss(self, batch):
        p = feature(batch, "student_on_student_topk", support=True)
        q = feature(batch, "mixed_teacher_topk_log_probs", support=True, detach=True)
        return reverse_kl(p, q, local=True), {}
