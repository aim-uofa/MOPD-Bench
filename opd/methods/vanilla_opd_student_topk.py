"""Vanilla OPD baseline: old-student-selected, doubly normalized local RKL.

The scorer fixes support at rollout time. Repeated updates do not silently
reselect support; this choice is recorded in the aligned experiment profile.
"""

from .base import DistillationMethod, feature, reverse_kl
from .registry import register_method


@register_method("vanilla_opd_student_topk")
class VanillaOPDStudentTopK(DistillationMethod):
    required_features = frozenset({"student_on_student_topk", "teacher_on_student_topk"})

    def _loss(self, batch):
        student = feature(batch, "student_on_student_topk", support=True)
        teacher = feature(batch, "teacher_on_student_topk", support=True, detach=True)
        return reverse_kl(student, teacher, local=True), {}
