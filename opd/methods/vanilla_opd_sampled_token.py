"""Vanilla OPD baseline: sampled-token reverse-KL policy gradient."""

from .base import DistillationMethod, policy_gradient_loss, sampled_advantage
from .registry import register_method


@register_method("vanilla_opd_sampled_token")
class VanillaOPDSampledToken(DistillationMethod):
    def _loss(self, batch):
        return policy_gradient_loss(batch, sampled_advantage(batch), self.config), {}
