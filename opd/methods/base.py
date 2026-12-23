"""Pure tensor contracts for distillation methods; no model or trainer dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import torch


def _is_concrete_tensor(value: torch.Tensor) -> bool:
    """Skip eager Python bool() materialization only while tracing JAX/torchax graphs."""
    elem = getattr(value, "_elem", None)
    return elem is None or not type(elem).__name__.endswith("Tracer")


@dataclass
class DistillationBatch:
    """Token tensors use arbitrary leading dimensions; support tensors append K/V.

    Model log probabilities are normalized over the original vocabulary. Top-k
    renormalization belongs to the individual loss; the native mixed-teacher
    target is already normalized over its candidates. Old and teacher features
    are treated as constants even if their producer accidentally retains a graph.
    """

    student_log_probs: torch.Tensor
    old_log_probs: torch.Tensor
    teacher_log_probs: torch.Tensor
    mask: torch.Tensor
    student_on_teacher_topk: torch.Tensor | None = None
    teacher_topk_log_probs: torch.Tensor | None = None
    teacher_topk_ids: torch.Tensor | None = None
    old_student_topk_log_probs: torch.Tensor | None = None
    student_on_student_topk: torch.Tensor | None = None
    teacher_on_student_topk: torch.Tensor | None = None
    student_topk_ids: torch.Tensor | None = None
    teacher_entropy: torch.Tensor | None = None
    reference_log_probs: torch.Tensor | None = None
    student_full_log_probs: torch.Tensor | None = None
    teacher_full_log_probs: torch.Tensor | None = None
    old_student_full_log_probs: torch.Tensor | None = None
    detached_baseline: torch.Tensor | None = None
    # Optional native-MOPD features. Existing methods do not request these.
    routed_advantage: torch.Tensor | None = None
    mixed_teacher_topk_log_probs: torch.Tensor | None = None
    fixed_topk_advantages: torch.Tensor | None = None
    latent_rep_loss: torch.Tensor | None = None
    latent_token_weight: torch.Tensor | None = None


@dataclass(frozen=True)
class MethodConfig:
    """Shared PG settings and extensible, method-local parameters.

    ``clip_epsilon=None`` disables clipping. New methods define their own
    defaults, without adding fields or branches to this central contract.
    """

    clip_epsilon: float | None = 0.2
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.clip_epsilon is not None and not 0 <= self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be in [0, 1), or None")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None, defaults=None):
        values = dict(values or {})
        parameters = dict(defaults or {})
        parameters.update(values)
        clip_epsilon = parameters.pop("clip_epsilon", 0.2)
        return cls(clip_epsilon=clip_epsilon, parameters=parameters)

    def get(self, key: str, default=None):
        if key == "clip_epsilon":
            return self.clip_epsilon
        return self.parameters.get(key, default)

    def as_dict(self):
        return {**self.parameters, "clip_epsilon": self.clip_epsilon}


@dataclass
class LossOutput:
    """Unreduced token loss; the trainer owns global valid-token normalization."""

    token_loss: torch.Tensor
    metrics: dict[str, torch.Tensor | float]


class DistillationMethod:
    name: str
    label: str
    defaults: Mapping[str, Any] = {}
    required_features: frozenset[str] = frozenset()

    def __init__(self, config: MethodConfig | Mapping[str, Any] | None = None):
        if isinstance(config, MethodConfig):
            config = config.as_dict()
        self.config = MethodConfig.from_mapping(config, self.defaults)
        self.label = getattr(type(self), "label", self.name)

    @property
    def requirements(self) -> frozenset[str]:
        """Feature names that the shared scorer must supply, beyond sampled tensors."""
        return self.required_features

    def loss(self, batch: DistillationBatch) -> LossOutput:
        expected = batch.student_log_probs.shape
        for name in ("old_log_probs", "teacher_log_probs", "mask"):
            value = getattr(batch, name)
            if value.shape != expected:
                raise ValueError(f"{name} shape {value.shape} must equal token shape {expected}")
        if batch.mask.device != batch.student_log_probs.device:
            raise ValueError("mask and student_log_probs must be on the same device")
        if _is_concrete_tensor(batch.mask) and not torch.all((batch.mask == 0) | (batch.mask == 1)):
            raise ValueError("mask must contain only zero and one")
        for name in self.requirements:
            if getattr(batch, name, None) is None:
                raise ValueError(f"{self.name} requires feature '{name}'")
        token_loss, metrics = self._loss(batch)
        if token_loss.shape != expected:
            raise ValueError(f"{self.name} returned shape {token_loss.shape}, expected {expected}")
        token_loss = torch.where(batch.mask.bool(), token_loss, torch.zeros_like(token_loss))
        if _is_concrete_tensor(token_loss) and not torch.isfinite(token_loss).all():
            raise FloatingPointError(f"{self.name} produced non-finite valid-token loss")
        # Metrics contain no graph. No token averaging is performed here.
        metrics = {
            key: value.detach() if isinstance(value, torch.Tensor) else value
            for key, value in metrics.items()
        }
        return LossOutput(token_loss, metrics)

    def _loss(self, batch: DistillationBatch):
        raise NotImplementedError


def feature(batch: DistillationBatch, name: str, *, support=False, detach=False):
    """Validate dimensions and sanitize padding before any arithmetic.

    Sanitizing inputs, rather than only multiplying the final loss by zero,
    prevents padded NaNs from poisoning otherwise valid gradients.
    """
    value = getattr(batch, name, None)
    if value is None:
        raise ValueError(f"Missing feature '{name}'")
    token_shape = batch.student_log_probs.shape
    valid_shape = (
        value.ndim == len(token_shape) + 1 and value.shape[:-1] == token_shape and value.shape[-1] > 0
        if support else value.shape == token_shape
    )
    if not valid_shape:
        suffix = " + (K or V,)" if support else ""
        raise ValueError(f"{name} shape {value.shape} must match {token_shape}{suffix}")
    if value.device != batch.student_log_probs.device:
        raise ValueError(f"{name} and student_log_probs must be on the same device")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be floating point")
    if detach:
        value = value.detach()
    # Retain float64 for mathematical checks; promote low precision reductions.
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    mask = batch.mask.bool().unsqueeze(-1) if support else batch.mask.bool()
    value = torch.where(mask, value, torch.zeros_like(value))
    if _is_concrete_tensor(value) and not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains non-finite values at valid tokens")
    return value


def matched_support(student: torch.Tensor, teacher: torch.Tensor):
    if student.shape != teacher.shape:
        raise ValueError(f"Student and teacher support shapes differ: {student.shape} vs {teacher.shape}")


def local_log_probs(log_probs: torch.Tensor):
    return log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)


def reverse_kl(student: torch.Tensor, teacher: torch.Tensor, *, local=False):
    matched_support(student, teacher)
    if local:
        student, teacher = local_log_probs(student), local_log_probs(teacher)
    return (student.exp() * (student - teacher)).sum(dim=-1)


def forward_kl(student: torch.Tensor, teacher: torch.Tensor, *, normalize_teacher=False):
    matched_support(student, teacher)
    if normalize_teacher:
        teacher = local_log_probs(teacher)
    return (teacher.exp() * (teacher - student)).sum(dim=-1)


def sampled_advantage(batch: DistillationBatch):
    return feature(batch, "teacher_log_probs", detach=True) - feature(batch, "old_log_probs", detach=True)


def policy_gradient_loss(batch: DistillationBatch, advantage: torch.Tensor, config: MethodConfig):
    student = feature(batch, "student_log_probs")
    old = feature(batch, "old_log_probs", detach=True)
    if advantage.shape != student.shape:
        raise ValueError("Advantage shape must equal token shape")
    advantage = advantage.detach()
    ratio = (student - old).exp()
    surrogate = ratio * advantage
    if config.clip_epsilon is not None:
        clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantage
        surrogate = torch.minimum(surrogate, clipped)
    return -surrogate
