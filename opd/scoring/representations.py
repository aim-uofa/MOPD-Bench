"""Capture only selected decoder outputs, aligned to next-token predictions."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F


def decoder_backbone(model):
    # Also traverses FSDP wrappers and Qwen3.5's conditional-generation model.
    candidates = [m for m in model.modules() if isinstance(getattr(m, "layers", None), torch.nn.ModuleList)
                  and hasattr(m, "embed_tokens") and hasattr(m, "norm")]
    if not candidates:
        raise ValueError("Latent-MOPD requires a decoder with layers, embed_tokens and final norm")
    return candidates[-1]


@contextmanager
def selected_representations(model, response_length, layers):
    backbone = decoder_backbone(model)
    if not 1 <= layers <= len(backbone.layers):
        raise ValueError("Requested latent layers exceed decoder depth")
    captured, hooks = {}, []

    def capture(index):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # The prefix preceding response token j predicts j, exactly as logits.
            selected = hidden[:, -response_length - 1:-1, :]
            if selected.shape[1] != response_length:
                raise ValueError("Insufficient hidden states for causal response alignment")
            # Frozen teacher views must not retain the entire prompt allocation.
            captured[index] = selected.clone()
        return hook

    # Last layer is captured after final normalization, before the LM head.
    targets = list(backbone.layers)[-layers:-1] + [backbone.norm]
    try:
        for index, target in enumerate(targets):
            hooks.append(target.register_forward_hook(capture(index)))
        yield captured
        if len(captured) != layers:
            raise RuntimeError("Some selected representation hooks did not run")
    finally:
        for hook in hooks:
            hook.remove()


def representation_mask(mask, last_tokens=None):
    valid = mask.bool()
    if last_tokens is None:
        return valid
    remaining = valid.flip(-1).long().cumsum(-1).flip(-1)
    return valid & (remaining <= last_tokens)


def representation_penalty(student, teacher, mask, projector=None):
    if set(student) != set(teacher) or not student:
        raise ValueError("Student and teacher latent layer pairs differ")
    loss = None
    for index in sorted(student):
        s, t = student[index].float(), teacher[index].detach().float()
        if s.shape[:-1] != mask.shape or t.shape[:-1] != mask.shape:
            raise ValueError("Representation positions differ from token mask")
        s = torch.where(mask.unsqueeze(-1), s, 0.0)
        t = torch.where(mask.unsqueeze(-1), t, 0.0)
        if projector is not None:
            s = projector(s)
        if s.shape != t.shape:
            raise ValueError("Unequal hidden widths require the shared latent projector")
        penalty = (F.normalize(s, dim=-1) - F.normalize(t, dim=-1)).square().mean(-1)
        loss = penalty if loss is None else loss + penalty
    return loss / len(student)
