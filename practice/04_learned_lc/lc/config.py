"""YAML config loading with dot access and project-relative paths."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def resolve(path: str | Path) -> Path:
    """Expand ~ and make relative paths relative to the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = "configs/base.yaml") -> SimpleNamespace:
    path = resolve(path)
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _to_ns(raw)
    cfg._raw = raw          # keep the plain dict, e.g. to dump into a run folder
    cfg._path = path
    return cfg
