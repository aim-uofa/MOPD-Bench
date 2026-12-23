"""Vanilla OPD baseline: teacher-selected, doubly normalized local RKL.

Uses the LSM core objective: both distributions are normalized on the
teacher-selected support; no tail-mass correction is added.
"""

from .base import DistillationMethod, feature, reverse_kl
from .registry import register_method


@register_method("vanilla_opd_teacher_topk")
class VanillaOPDTeacherTopK(DistillationMethod):
    required_features = frozenset({"student_on_teacher_topk", "teacher_topk_log_probs"})

    def _loss(self, batch):
        student = feature(batch, "student_on_teacher_topk", support=True)
        teacher = feature(batch, "teacher_topk_log_probs", support=True, detach=True)
        return reverse_kl(student, teacher, local=True), {}
