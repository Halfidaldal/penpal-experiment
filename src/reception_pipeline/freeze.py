"""
A9: freeze a stimulus version.

data/stimuli/<version>/
  client/manifest.json        what the app loads (n_lists, schema, per-file SHA-256); its own hash is logged per session
  client/lists/list_NNN.json  ids, display text, block structure -- no source, model or real flags
  analysis/stimuli_<v>.parquet  everything per stimulus (source, real flag, model, sample idx, raw + normalised text, metrics, QC)
  analysis/lists_<v>.json     list specs (target, set size, decoy) with real target ids
  analysis/targets_<v>.parquet, optionsets_<v>.parquet, samples_<v>.parquet
  analysis/manifest_full.json version, seeds, caliper, counts, reports, SHA-256 of every file
  private/salt.json           stimulus-id salt (git-ignored; never published)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import sha256_file, write_json


def freeze(out: Path, cfg: Dict, client_lists: List[Dict], list_specs: List[Dict],
           tables: Dict[str, pd.DataFrame], reports: Dict, force: bool = False) -> Dict:
    version = cfg["version"]
    if (out / "client" / "manifest.json").exists() and not force:
        raise RuntimeError(f"{out} is already frozen; publish fixes as a new version")
    if out.exists() and force:
        for sub in ("client", "analysis"):
            shutil.rmtree(out / sub, ignore_errors=True)

    lists_dir = out / "client" / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    for cl in client_lists:
        write_json(lists_dir / f"list_{cl['list_id']:03d}.json", cl)

    analysis = out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(analysis / f"{name}_{version}.parquet", index=False)
    write_json(analysis / f"lists_{version}.json", list_specs)

    client_files = sorted(p for p in (out / "client").rglob("*.json"))
    client_manifest = {
        "schema": 2,
        "stimulus_version": version,
        "n_lists": len(client_lists),
        "blocks_per_list": cfg["lists"]["blocks_per_list"],
        "repeats_per_list": cfg["lists"].get("repeats_per_list", 0),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {str(p.relative_to(out / "client")): sha256_file(p) for p in client_files},
    }
    write_json(out / "client" / "manifest.json", client_manifest)

    full = {
        "version": version,
        "seeds": {"targets": cfg["targets"]["seed"], "optionsets": cfg["optionsets"]["seed"],
                  "lists": cfg["lists"]["seed"]},
        "length_caliper": cfg["optionsets"]["length_caliper"],
        "max_trim_share": cfg["optionsets"].get("max_trim_share"),
        "max_pair_cosine": cfg["optionsets"]["max_pair_cosine"],
        "generation": cfg["generation"],
        "models": cfg["models"],
        "type_a_models": cfg["targets"]["type_a_models"],
        "counts": {name: len(df) for name, df in tables.items()},
        "reports": reports,
        "client_manifest_sha256": sha256_file(out / "client" / "manifest.json"),
        "files": {str(p.relative_to(out)): sha256_file(p)
                  for p in sorted(out.rglob("*")) if p.is_file() and "private" not in p.parts},
    }
    write_json(analysis / "manifest_full.json", full)
    return full


def publish(out: Path, version: str, app_roots: List[Path], force: bool = False) -> List[Path]:
    """Copy client/ to <app>/public/reception/<version>/ (refuses to overwrite a different copy unless force)."""
    src = out / "client"
    done = []
    for app in app_roots:
        dst = app / "public" / "reception" / version
        if dst.exists():
            same = (dst / "manifest.json").exists() and \
                json.load(open(dst / "manifest.json"))["files"] == json.load(open(src / "manifest.json"))["files"]
            if not same and not force:
                raise RuntimeError(f"{dst} exists with different content; never change a published version")
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        done.append(dst)
    return done
