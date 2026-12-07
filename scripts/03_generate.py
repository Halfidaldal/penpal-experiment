"""A4: build the exact requests and (optionally) draw samples.

  --mode dry-run  (default) write interim/<v>/requests.jsonl only; no API calls
  --mode mock     fabricate samples to exercise the pipeline (use --version dev)
  --mode run      call the models (costs money). Every sample is saved as it
                  arrives; re-running the same command resumes where it stopped
  --mode status   show progress from the checkpoint (safe while a run is going)
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import ROOT, cli_config, interim_dir  # noqa: E402
from reception_pipeline.generation import build_requests, import_reusable, run, status  # noqa: E402

cfg, args = cli_config(__doc__, lambda ap: (
    ap.add_argument("--mode", choices=["dry-run", "mock", "run", "status"], default="dry-run"),
    ap.add_argument("--limit", type=int, help="only the first N targets"),
    ap.add_argument("--from-version", help="interim version holding targets.parquet (defaults to --version)"),
    ap.add_argument("--reuse-from", nargs="+", help="earlier samples_raw JSONL(s); identical requests are imported, not re-paid"),
))
src = interim_dir({**cfg, "version": args.from_version or cfg["version"]})
out = interim_dir(cfg)
if args.mode == "run" and cfg["version"] == "dev":
    sys.exit("refusing to spend on a dev version")

turns = pd.read_parquet(src / "turns.parquet")
stories = pd.read_parquet(src / "stories.parquet")
targets = pd.read_parquet(src / "targets.parquet")
if args.limit:
    targets = targets.head(args.limit)
if out != src:
    for name in ("turns", "stories", "targets"):
        (turns if name == "turns" else stories if name == "stories" else targets).to_parquet(out / f"{name}.parquet", index=False)

reqs = build_requests(targets, turns, stories, cfg)
if args.mode == "status":
    print(json.dumps(status(reqs, cfg, out / "samples_raw.jsonl"), indent=1))
    sys.exit(0)
with open(out / "requests.jsonl", "w") as f:
    for r in reqs:
        f.write(json.dumps({**asdict(r), "payload_hash": r.payload_hash()}, ensure_ascii=False) + "\n")
print(f"{len(reqs)} requests -> {out / 'requests.jsonl'}")
print(pd.Series([(r.target_type, r.model_id, r.transport) for r in reqs]).value_counts().to_string())

if args.reuse_from:
    for rp in args.reuse_from:
        n = import_reusable(Path(rp), reqs, out / "samples_raw.jsonl", cfg=cfg)
        print(f"reused {n} samples from {rp}")
if args.mode == "dry-run":
    sys.exit(0)
load_dotenv(ROOT / ".env", override=True)
stats = run(reqs, cfg, out / "samples_raw.jsonl", mock=args.mode == "mock")
print(json.dumps(stats, indent=1))
