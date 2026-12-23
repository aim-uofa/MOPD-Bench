"""Detached old-student value baseline: arxiv.org/abs/2605.07865."""

from .base import DistillationMethod, feature, policy_gradient_loss, reverse_kl, sampled_advantage
from .registry import register_method


@register_method("vopd")
class VarianceReducedOPD(DistillationMethod):
    defaults = {"baseline": "topk"}

    def __init__(self, config=None):
        super().__init__(config)
        self.baseline = self.config.get("baseline")
        if self.baseline not in {"topk", "full", "full_vocab"}:
            raise ValueError("vOPD baseline must be 'topk' or 'full'")

    @property
    def requirements(self):
        if self.baseline in {"full", "full_vocab"}:
            return frozenset({"detached_baseline"})
        return frozenset({"old_student_topk_log_probs", "teacher_on_student_topk"})

    def _loss(self, batch):
        full = self.baseline in {"full", "full_vocab"}
        if full:
            # Scorer computes -KL(old student || teacher), reducing vocabulary
            # chunks inside the worker; only a token-shaped scalar crosses RPC.
            baseline = feature(batch, "detached_baseline", detach=True)
        else:
            old = feature(batch, "old_student_topk_log_probs", support=True, detach=True)
            teacher = feature(batch, "teacher_on_student_topk", support=True, detach=True)
            baseline = -reverse_kl(old, teacher, local=True).detach()
        advantage = sampled_advantage(batch) - baseline
        loss = policy_gradient_loss(batch, advantage, self.config)
        return loss, {"vopd/baseline_mean": (baseline * batch.mask).sum() / batch.mask.sum().clamp_min(1), "vopd/full_baseline": float(full)}
