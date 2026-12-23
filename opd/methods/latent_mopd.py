"""Latent-MOPD (arXiv:2610.02381): fixed Top-K PG plus routed representations.

The worker owns global domain reward scaling, representation extraction and
the teacher-local clock. All token log-probabilities retain the full softmax.
"""

import math

from .base import DistillationMethod, _is_concrete_tensor, feature, matched_support
from .registry import register_method


@register_method("latent_mopd")
class LatentMOPD(DistillationMethod):
    defaults = {"regime": "same_family", "layers": None, "crossfade_updates": None,
                "rep_coefficient": None, "last_tokens": None, "ridge_batches": 8,
                "ridge_coefficient": 1e-3}
    required_features = frozenset({"student_on_student_topk", "fixed_topk_advantages",
                                   "latent_rep_loss", "latent_token_weight"})

    def __init__(self, config=None):
        super().__init__(config)
        if self.config.get("regime") not in {"same_family", "cross_family"}:
            raise ValueError("latent regime must be same_family or cross_family")
        for name in ("ridge_batches", "ridge_coefficient"):
            if self.config.get(name) is None:
                raise ValueError(f"{name} cannot be None")
        for name in ("layers", "crossfade_updates", "last_tokens", "ridge_batches"):
            value = self.config.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rep_coefficient", "ridge_coefficient"):
            value = self.config.get(name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")

    @property
    def latent_settings(self):
        cross = self.config.get("regime") == "cross_family"
        defaults = {"layers": 1 if cross else 3, "crossfade_updates": 7 if cross else 10,
                    "last_tokens": 2000 if cross else None, "rep_coefficient": 2000.0 if cross else 1.0}
        return {key: self.config.get(key) if self.config.get(key) is not None else value
                for key, value in defaults.items()}

    def _loss(self, batch):
        p = feature(batch, "student_on_student_topk", support=True)
        advantage = feature(batch, "fixed_topk_advantages", support=True, detach=True)
        matched_support(p, advantage)
        alpha = feature(batch, "latent_token_weight", detach=True)
        if _is_concrete_tensor(alpha) and ((alpha < 0) | (alpha > 1)).any():
            raise ValueError("latent token weight must be in [0, 1]")
        rep = feature(batch, "latent_rep_loss")
        return -alpha * (advantage * p).sum(-1) + (1 - alpha) * rep, {}
