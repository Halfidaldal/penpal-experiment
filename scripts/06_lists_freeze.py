"""A8 lists + A9 freeze."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import ROOT, cli_config, interim_dir, stimuli_dir  # noqa: E402
from reception_pipeline.freeze import freeze  # noqa: E402
from reception_pipeline.lists import build_lists, client_list  # noqa: E402
from reception_pipeline.optionsets import stim_id  # noqa: E402

cfg, args = cli_config(__doc__, lambda ap: ap.add_argument("--force", action="store_true",
                                                           help="overwrite (dev versions only)"))
if args.force and cfg["version"] != "dev":
    sys.exit("--force is only for the dev version; frozen versions are never changed")
out = interim_dir(cfg)
stim_dir = stimuli_dir(cfg)
salt = json.load(open(stim_dir / "private" / "salt.json"))["salt"]

targets = pd.read_parquet(out / "targets.parquet")
sets_df = pd.read_parquet(out / "optionsets.parquet")
stims = pd.read_parquet(out / "stims.parquet")
samples = pd.read_parquet(out / "samples.parquet")
practice = json.load(open(ROOT / "data" / "practice.json"))
practice.pop("_note", None)

codes = {t: stim_id(salt, t, "target") for t in sets_df.target_id}
specs, report = build_lists(sets_df, cfg, codes)
client = [client_list(s, sets_df, targets, stims, codes, practice, cfg["version"]) for s in specs]
for s in specs:
    for b in s["blocks"]:
        b["target_code"] = codes[b["target_id"]]
targets = targets.assign(target_code=targets.target_id.map(codes))
n_targets = len(sets_df)
report["expected_views_per_target_at_N"] = {n: round(n * cfg["lists"]["blocks_per_list"] / n_targets, 1)
                                            for n in (100, 150, 200, 240)}
full = freeze(stim_dir, cfg, client, specs,
              {"stimuli": stims, "targets": targets, "optionsets": sets_df, "samples": samples},
              {"lists": report, **{k: json.load(open(out / f)) for k, f in
                                   (("targets", "02_report.json"), ("optionsets", "05_report.json"))
                                   if (out / f).exists()}},
              force=args.force)
print(json.dumps(report, indent=1, default=str))
print("client manifest sha256:", full["client_manifest_sha256"])
