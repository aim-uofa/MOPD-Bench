"""Pure, detached native-MOPD target construction; K always comes from the CLI.

Teacher tensors have shape (..., teachers, K); sampled scores (..., teachers).
No domain labels enter the two routing rules.
"""

import torch


def expert_align(student, teachers, reference, *, weighting="cosine", margin=1e-6, eps=1e-8):
    if teachers.shape[:-2] != student.shape[:-1] or teachers.shape[-1] != student.shape[-1] or reference.shape != student.shape:
        raise ValueError("ExpertAlign requires aligned student/teacher/reference candidate sets")
    p, q, ref = student.detach(), teachers.detach(), reference.detach()
    expertise, teaching = q - ref.unsqueeze(-2), q - p.unsqueeze(-2)
    inner = (expertise * teaching).sum(-1)
    en, tn = expertise.norm(dim=-1), teaching.norm(dim=-1)
    valid = (inner > margin) & (en > eps) & (tn > eps)
    cosine = torch.where(valid, inner / (en * tn).clamp_min(eps), 0.0)
    if weighting not in {"cosine", "uniform"}:
        raise ValueError("Unknown ExpertAlign weighting")
    scores = valid.to(q.dtype) if weighting == "uniform" else cosine
    return scores / scores.sum(-1, keepdim=True).clamp_min(eps)


def centered_displacement(teachers, reference):
    if teachers.shape[:-2] != reference.shape[:-1] or teachers.shape[-1] != reference.shape[-1]:
        raise ValueError("TrustMOPD requires a shared candidate set")
    shift = teachers.detach() - reference.detach().unsqueeze(-2)
    # Normalizing over the candidate set only adds constants removed by centering.
    return (shift - shift.mean(-1, keepdim=True)).norm(dim=-1)


def trust_weights(displacement, scales, gamma=7.0):
    if scales.shape != displacement.shape[-1:] or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Calibration scales must be finite, positive and match the teacher pool")
    if not torch.isfinite(displacement).all() or (displacement < 0).any():
        raise ValueError("Invalid teacher displacement")
    positive = displacement > 0
    # log-space exponentiation avoids overflow and preserves exact zero weights.
    log_scores = gamma * (displacement.clamp_min(torch.finfo(displacement.dtype).tiny).log() - scales.log())
    log_scores = log_scores.masked_fill(~positive, -torch.inf)
    all_zero = ~positive.any(-1, keepdim=True)
    return log_scores.masked_fill(all_zero, 0).softmax(-1).detach()


def mixed_log_target(teachers, weights):
    if teachers.shape[:-1] != weights.shape:
        raise ValueError("Teacher weights do not match distributions")
    mixed = (teachers.detach().log_softmax(-1) * weights.detach().unsqueeze(-1)).sum(-2)
    return mixed.log_softmax(-1)


def latent_rewards(old_student, teacher, mask):
    if old_student.shape != teacher.shape or old_student.shape[:-1] != mask.shape:
        raise ValueError("Latent reward dimensions differ")
    p = torch.where(mask.bool().unsqueeze(-1), old_student.detach(), 0.0)
    q = torch.where(mask.bool().unsqueeze(-1), teacher.detach(), 0.0)
    reward = p.softmax(-1) * (q - p)
    if not torch.isfinite(reward).all():
        raise FloatingPointError("Non-finite latent candidate reward")
    return reward
