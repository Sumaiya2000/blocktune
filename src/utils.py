"""Shared helpers: paths, config loading, seeding and MLflow setup."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    """Turn a config path such as 'data/raw' into an absolute path inside the repo."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def setup_mlflow(cfg: dict, experiment_name: str):
    """Use a local ./mlruns folder (file store) so runs can be committed to GitHub."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Newer MLflow defaults to SQLite; the course asks for a committed mlruns/ folder,
    # so we opt in to the file store explicitly.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    tracking_dir = resolve(cfg["mlflow"]["tracking_dir"])
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(experiment_name)
    return mlflow
