"""A1-A3: build the corpus, choose targets, compute reader windows."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import interim_dir, load_config, rpath  # noqa: E402
from reception_pipeline.corpus import build_corpus  # noqa: E402
from reception_pipeline.targets import select_targets  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_config(args.config)
out = interim_dir(cfg)

turns, stories, report = build_corpus(cfg, rpath(cfg, cfg["paths"]["emnlp_data"]), rpath(cfg, cfg["paths"]["firestore_raw"]))
turns.to_parquet(out / "turns.parquet", index=False)
stories.to_parquet(out / "stories.parquet", index=False)

targets = select_targets(turns, stories, cfg)
targets.to_parquet(out / "targets.parquet", index=False)

report["targets"] = targets.groupby("target_type").size().to_dict()
report["type_b_by_model"] = targets[targets.target_type == "B"].groupby("gen_llm_type").size().to_dict()
report["type_a_by_model"] = targets[targets.target_type != "B"].groupby(["target_type", "gen_llm_type"]).size().to_dict()
report["type_a_by_model"] = {f"{k[0]}/{k[1]}": v for k, v in report["type_a_by_model"].items()}
report["targets_per_story"] = targets.groupby("story_id").size().value_counts().to_dict()
report["window_chars_mean"] = round(targets.window_text.str.len().mean(), 1)
report["full_prefix_chars_mean"] = round(targets.full_prefix_text.str.len().mean(), 1)
print(json.dumps(report, indent=1, default=str))
json.dump(report, open(out / "02_report.json", "w"), indent=1, default=str)
