"""Configuration loading for Phase 1 uplift diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Phase1Config:
    """Configuration values for Phase 1 data validation and randomization checks."""

    seed: int
    dataset_name: str
    alpha: float
    smd_threshold: float
    raw_data_path: Path
    reports_dir: Path


def load_config(config_path: Path | str) -> Phase1Config:
    """Load and validate Phase 1 configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated ``Phase1Config`` instance.
    """
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {path}, got {type(raw).__name__}")

    required_keys = {
        "seed",
        "dataset_name",
        "alpha",
        "smd_threshold",
        "raw_data_path",
        "reports_dir",
    }
    missing = required_keys - set(raw.keys())
    if missing:
        raise ValueError(f"Missing required config keys in {path}: {sorted(missing)}")

    alpha = float(raw["alpha"])
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    smd_threshold = float(raw["smd_threshold"])
    if smd_threshold <= 0.0:
        raise ValueError(f"smd_threshold must be positive, got {smd_threshold}")

    return Phase1Config(
        seed=int(raw["seed"]),
        dataset_name=str(raw["dataset_name"]),
        alpha=alpha,
        smd_threshold=smd_threshold,
        raw_data_path=Path(raw["raw_data_path"]),
        reports_dir=Path(raw["reports_dir"]),
    )
