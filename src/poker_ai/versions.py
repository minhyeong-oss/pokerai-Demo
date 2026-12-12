"""Version constants shared by runtime records and persisted artifacts."""

from functools import lru_cache
from importlib.metadata import version

PROGRAM_VERSION = "0.2.0"
AUDIT_SCHEMA_VERSION = 2
RANGE_SNAPSHOT_SCHEMA_VERSION = 1
POLICY_MODEL_VERSION = "baseline-ev-v2"
DECISION_CI_ADJUSTMENT = "not_applicable"


@lru_cache(maxsize=1)
def _installed_versions() -> tuple[tuple[str, str], ...]:
    return tuple((package, version(package)) for package in ("scipy", "numpy", "pokerkit"))


def dependency_versions() -> dict[str, str]:
    return dict(_installed_versions())


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "POLICY_MODEL_VERSION",
    "PROGRAM_VERSION",
    "RANGE_SNAPSHOT_SCHEMA_VERSION",
    "dependency_versions",
]
