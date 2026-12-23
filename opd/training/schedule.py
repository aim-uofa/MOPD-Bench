"""Ordered per-step domain routing and reproducible random prompt selection."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from opd.benchmarks.catalog import canonical_domain
from opd.models import resolve_model


@dataclass(frozen=True)
class DomainRoute:
    domain: str
    teacher: str


def parse_routes(domains, teacher_options, *, require_models=True):
    names = [canonical_domain(name) for name in domains.split(",")]
    if len(names) != len(set(names)):
        raise ValueError("Domains must occur once; their supplied order defines the step cycle")
    overrides = {}
    for item in teacher_options:
        name, separator, path = item.partition("=")
        if not separator or not path:
            raise ValueError(f"Teacher must be DOMAIN=/path/to/checkpoint, got {item!r}")
        name = canonical_domain(name)
        if name not in names:
            raise ValueError(f"Teacher supplied for inactive domain: {name}")
        if name in overrides:
            raise ValueError(f"Duplicate teacher mapping for {name}")
        overrides[name] = path
    missing = [name for name in names if name not in overrides]
    if missing:
        raise ValueError("Every domain requires an explicit --teacher DOMAIN=HF_PATH; "
                         f"missing: {', '.join(missing)}")
    return [DomainRoute(name, str(resolve_model(overrides[name], require=require_models))) for name in names]


def route_for_step(routes, step):
    if not routes or isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("Routing requires at least one domain and a one-based positive training step")
    return routes[(step - 1) % len(routes)]


def sample_indices(pool_size, batch_size, *, seed, step, domain_index):
    """Draw from the full training pool on every step, including after resume.

    Each step has a deterministic independent stream. A larger training budget
    or a validation call cannot change its sampled task IDs. Prompts do not
    repeat within a batch unless the pool is smaller than the requested batch.
    """
    if pool_size < 1 or batch_size < 1 or step < 1 or seed < 0 or domain_index < 0:
        raise ValueError("Invalid prompt pool, batch size, seed, or step")
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, domain_index]))
    return rng.choice(pool_size, size=batch_size, replace=batch_size > pool_size)


def schedule_identity(routes):
    return [{"domain": route.domain, "teacher": str(Path(route.teacher).resolve())} for route in routes]


def verify_resume_routes(saved_routes, routes):
    expected = schedule_identity(routes)
    if saved_routes != expected:
        raise ValueError("Resume domain order/teacher paths differ from the checkpoint's routing schedule")
