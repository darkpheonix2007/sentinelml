"""Paths may be overridden for isolated tests and deployments."""
import json
import os
from pathlib import Path

import yaml

ROOT = Path(os.getenv("SENTINELML_ROOT", Path(__file__).resolve().parents[2]))
ARTIFACTS = Path(os.getenv("SENTINELML_ARTIFACTS", ROOT / "artifacts"))
def load_schema(name):
    with (ROOT / f"configs/{name}_schema.yaml").open(encoding="utf-8") as handle:
        schema = yaml.safe_load(handle)
    if not schema["features"] or not set(schema["categorical"]) <= set(schema["features"]):
        raise ValueError(f"Invalid {name} monitor schema")
    return schema


_CREDIT_SCHEMA = load_schema("credit")
TARGET = _CREDIT_SCHEMA["target"]
CATEGORICAL = _CREDIT_SCHEMA["categorical"]
FEATURES = _CREDIT_SCHEMA["features"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def config():
    with (ROOT / "configs/monitoring.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
