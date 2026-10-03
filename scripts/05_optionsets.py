"""A6 option sets + A7 metrics."""

import json
import secrets
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, interim_dir, stimuli_dir, write_json  # noqa: E402
from reception_pipeline.metrics import add_metrics  # noqa: E402
from reception_pipeline.optionsets import build_optionsets, make_embedder  # noqa: E402

cfg, args = cli_config(__doc__, lambda ap: ap.add_argument(
    "--similarity", choices=["auto", "embedding", "lexical"], default="auto"))
out = interim_dir(cfg)
priv = stimuli_dir(cfg) / "private" / "salt.json"
if not priv.exists():
    write_json(priv, {"salt": secrets.token_hex(16)})
salt = json.load(open(priv))["salt"]

targets = pd.read_parquet(out / "targets.parquet")
turns = pd.read_parquet(out / "turns.parquet")
samples = pd.read_parquet(out / "samples.parquet")
embed, method = make_embedder(cfg, args.similarity)
sets_df, stims, log = build_optionsets(targets, samples, turns, cfg, salt, embed)
stims = add_metrics(stims, targets, embed)
sets_df.to_parquet(out / "optionsets.parquet", index=False)
stims.to_parquet(out / "stims.parquet", index=False)
log["similarity_method"] = method
log["kept_by_type"] = sets_df.groupby("target_type").size().to_dict()
json.dump(log, open(out / "05_report.json", "w"), indent=1, default=str)
print(json.dumps(log, indent=1, default=str))
