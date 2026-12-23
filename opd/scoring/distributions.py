"""Keep full-vocabulary probabilities and local-support normalization distinct."""

import hashlib
import json
import math

import torch


def validate_tokenizers(student, teacher):
    """Equal vocabulary sizes alone do not imply equal token semantics."""
    for field in ("get_vocab",):
        if getattr(student, field)() != getattr(teacher, field)():
            raise ValueError("Student and teacher token-to-id mappings differ")
    for field in ("bos_token_id", "eos_token_id", "pad_token_id", "all_special_ids"):
        if getattr(student, field) != getattr(teacher, field):
            raise ValueError(f"Student and teacher {field} differ")
    serialized = json.dumps(student.get_vocab(), sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()


def response_logits(model, batch, temperature=1.0):
    """Padded single-row causal forward, preserving the exact rollout input.

    A response at column j is predicted by the preceding input column. Request
    only the final response_length + 1 logits from Qwen3.5's language head.
    Padding is retained to avoid mixing recurrent hybrid-attention states across
    examples. The training worker deliberately uses one sequence per forward.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Scoring temperature must be positive")
    response_length = batch["responses"].shape[-1]
    if batch["input_ids"].shape[0] != 1:
        raise ValueError("The initial hybrid-attention scorer uses microbatch size 1")
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        use_cache=False,
        logits_to_keep=response_length + 1,
        return_dict=True,
    )
    logits = out.logits[:, -response_length - 1 : -1, :]
    if logits.shape[1] != response_length:
        raise RuntimeError("Model returned insufficient logits for causal alignment")
    return logits / temperature


def extract_features(logits, labels, *, top_k=None, query_ids=None, entropy=False, full=False, chunk_size=64):
    """Extract full-softmax log probabilities without an in-place backward.

    Vocabulary-sized FP32 intermediates are constructed a few token positions
    at a time. Returned Top-K probabilities are *not* normalized over Top-K.
    """
    if logits.shape[:-1] != labels.shape:
        raise ValueError("Logits and sampled-token dimensions do not agree")
    if query_ids is not None and (query_ids.ndim != labels.ndim + 1 or query_ids.shape[:-1] != labels.shape):
        raise ValueError("Queried-token dimensions must match sampled-token dimensions plus K")
    if labels.numel() == 0:
        raise ValueError("Cannot extract features from zero token positions")
    if top_k is not None and not 0 < top_k <= logits.shape[-1]:
        raise ValueError("top_k must lie between 1 and vocabulary size")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    shape = labels.shape
    flat = logits.reshape(-1, logits.shape[-1])
    targets = labels.reshape(-1)
    queries = None if query_ids is None else query_ids.reshape(targets.numel(), -1)
    pieces = {}
    for start in range(0, targets.numel(), chunk_size):
        stop = start + chunk_size
        z = flat[start:stop].float()
        z = z - z.amax(dim=-1, keepdim=True).detach()
        log_z = torch.logsumexp(z, dim=-1, keepdim=True)
        values = {"sampled_log_probs": z.gather(-1, targets[start:stop, None]).squeeze(-1) - log_z.squeeze(-1)}
        if top_k is not None:
            top_values, ids = z.topk(top_k, dim=-1)
            values.update(topk_ids=ids, topk_log_probs=top_values - log_z)
        if queries is not None:
            values["queried_log_probs"] = z.gather(-1, queries[start:stop]) - log_z
        if entropy or full:
            log_probs = z - log_z
            if entropy:
                values["entropy"] = -(log_probs.exp() * log_probs).sum(-1)
            if full:
                values["full_log_probs"] = log_probs
        for key, value in values.items():
            pieces.setdefault(key, []).append(value)
    result = {}
    for key, value in pieces.items():
        joined = torch.cat(value, dim=0)
        result[key] = joined.reshape(*shape, *joined.shape[1:])
    return result


def extract_student_features(logits, labels, *, teacher_topk_ids=None, student_topk_ids=None, chunk_size=64):
    """Score both fixed supports with one normalization pass over student logits.

    Supports retain their order and may overlap or have different widths. They
    are concatenated for extraction and split afterwards, never substituted for
    each other or deduplicated into a different support distribution.
    """
    supports = []
    for name, ids in (("student_on_teacher_topk", teacher_topk_ids),
                      ("student_on_student_topk", student_topk_ids)):
        if ids is not None:
            if ids.ndim != labels.ndim + 1 or ids.shape[:-1] != labels.shape or ids.shape[-1] < 1:
                raise ValueError(f"{name} query dimensions must match token dimensions plus positive K")
            supports.append((name, ids))
    query_ids = torch.cat([ids for _, ids in supports], dim=-1) if supports else None
    extracted = extract_features(logits, labels, query_ids=query_ids, chunk_size=chunk_size)
    result = {"student_log_probs": extracted["sampled_log_probs"]}
    offset = 0
    for name, ids in supports:
        width = ids.shape[-1]
        result[name] = extracted["queried_log_probs"][..., offset:offset + width]
        offset += width
    return result
