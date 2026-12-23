"""Minimal portable-environment fixtures for path configuration tests."""

import pytest


@pytest.fixture
def project_jvm():
    def prepare(root):
        # These tests inspect paths; native JVM loading is checked separately
        # against the installed environment, never against this placeholder.
        path = root / "conda-envs/mopd_eval/lib/server/libjvm.so"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return root

    return prepare
