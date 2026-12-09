"""Experiment-runner cache configuration for image-case execution.

The diagnosis runtime only observes the resulting environment flags. Cache
mode selection and experiment directory layout stay outside ``agent``.
GeneReviews' catalog is separately managed static knowledge, not a run cache.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CACHE_ROOT = PROJECT_ROOT / "local_artifacts" / "cache"


def _experiment_cache_root() -> Path:
    configured = os.getenv("AI_AGENT_EXPERIMENT_CACHE_ROOT", "").strip()
    return (
        Path(configured).expanduser().resolve()
        if configured
        else DEFAULT_EXPERIMENT_CACHE_ROOT.resolve()
    )


def configure_cache_policy(mode: str) -> dict[str, Any]:
    if mode not in {"experiment", "pcf-only", "disabled"}:
        raise ValueError("cache mode must be 'experiment', 'pcf-only', or 'disabled'")

    if mode in {"experiment", "pcf-only"}:
        root = _experiment_cache_root()
        os.environ["EXPERIMENT_CACHE_ROOT"] = str(root)
        os.environ["LITERATURE_CACHE_DIR"] = str(root / "literature")
        # v2 avoids reusing older empty entries that did not distinguish a
        # valid no-result response from a provider failure.
        os.environ["HPO_WEB_CACHE_DIR"] = str(root / "hpo_web_v2")
        os.environ["PCF_CACHE_DIR"] = str(root / "pcf")
        os.environ["LITERATURE_CACHE_ENABLED"] = "1" if mode == "experiment" else "0"
        os.environ["HPO_WEB_CACHE_ENABLED"] = "1" if mode == "experiment" else "0"
        os.environ["PCF_CACHE_ENABLED"] = "1"
        # Cache-enabled modes read hits and fetch/write misses. Cache-only
        # operation is a separate explicit CLI option in the batch runner.
        os.environ["PCF_CACHE_ONLY"] = "0"

        return cache_policy_metadata()

    values = {
        "LITERATURE_CACHE_ENABLED": "0",
        "HPO_WEB_CACHE_ENABLED": "0",
        "PCF_CACHE_ENABLED": "0",
        "PCF_CACHE_ONLY": "0",
        "GESTALT_MATCHER_CACHE_ONLY": "0",
    }
    os.environ.update(values)
    os.environ.pop("EXPERIMENT_CACHE_ROOT", None)
    return cache_policy_metadata()


def cache_policy_metadata() -> dict[str, Any]:
    literature_enabled = os.getenv("LITERATURE_CACHE_ENABLED", "0")
    hpo_enabled = os.getenv("HPO_WEB_CACHE_ENABLED", "0")
    pcf_enabled = os.getenv("PCF_CACHE_ENABLED", "0")
    return {
        "LITERATURE_CACHE_ENABLED": literature_enabled,
        "HPO_WEB_CACHE_ENABLED": hpo_enabled,
        "PCF_CACHE_ENABLED": pcf_enabled,
        "EXPERIMENT_CACHE_ROOT": os.getenv("EXPERIMENT_CACHE_ROOT"),
        "LITERATURE_CACHE_DIR": os.getenv("LITERATURE_CACHE_DIR")
        if literature_enabled == "1" else None,
        "HPO_WEB_CACHE_DIR": os.getenv("HPO_WEB_CACHE_DIR")
        if hpo_enabled == "1" else None,
        "PCF_CACHE_DIR": os.getenv("PCF_CACHE_DIR")
        if pcf_enabled == "1" else None,
    }
