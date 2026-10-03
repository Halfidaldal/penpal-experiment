"""A1: export the round-1 Firestore collections (read-only)."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import load_config, rpath  # noqa: E402
from reception_pipeline.firestore_export import export  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_config(args.config)

hh = pd.read_csv(rpath(cfg, cfg["paths"]["emnlp_data"]) / "human-human/interim/interaction_level_stories_filtered.csv")
counts = export(
    cfg["firestore"]["project"],
    cfg["firestore"]["collections"],
    rpath(cfg, cfg["paths"]["firestore_raw"]),
    hh_session_ids=set(hh.conversation_id),
)
for k, v in counts.items():
    print(f"{k}: {v}")
