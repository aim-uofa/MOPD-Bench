"""Canonical method identifiers and metadata compatibility for renamed baselines.

Keep this module free of model/tensor imports: CLI parsing and checkpoint
identity checks also use it. Only names change; no loss or parameter changes
are accepted by this compatibility mapping.
"""

DEFAULT_METHOD = "vanilla_opd_sampled_token"

LEGACY_METHOD_NAMES = {
    "vanilla_opd": DEFAULT_METHOD,
    "student_topk": "vanilla_opd_student_topk",
    "teacher_topk": "vanilla_opd_teacher_topk",
}


def canonical_method_name(name):
    return LEGACY_METHOD_NAMES.get(name, name) if isinstance(name, str) else name


def normalize_method_fields(metadata):
    """Normalize a copy for comparison; never rewrite historical run files."""
    result = dict(metadata)
    for field in ("method", "method_label"):
        if field in result:
            result[field] = canonical_method_name(result[field])
    return result
