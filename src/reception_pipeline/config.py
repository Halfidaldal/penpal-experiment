"""Config loading and small shared helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def rpath(cfg: Dict[str, Any], rel: str) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p).resolve()


def stimuli_dir(cfg: Dict[str, Any]) -> Path:
    return rpath(cfg, cfg["paths"]["stimuli"]) / cfg["version"]


def interim_dir(cfg: Dict[str, Any]) -> Path:
    d = rpath(cfg, cfg["paths"]["interim"]) / cfg["version"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=False)
        f.write("\n")


def cli_config(description: str, extra=None):
    """Common CLI: --config, --version (e.g. `dev` for mock runs that must not touch v1)."""
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config")
    ap.add_argument("--version", help="override config version (use 'dev' for mock/pipeline tests)")
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.version:
        cfg["version"] = args.version
    return cfg, args
