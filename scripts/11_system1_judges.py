"""Model-side decision maker (System-One choice model) on the frozen binary reception stimuli.

Replaces the pre-redesign judge run (sets of 2/4, decoys; outputs kept as data/judges/v1_olddesign on UCloud).
Works against any Jev-compatible endpoint:
  local Kev:  python -m kev.serve --run jaredpalmer/kev-27b --port 8009        (github.com/jaredpalmer/kev)
              python scripts/11_system1_judges.py --mode run --tag kev27b --base-url http://localhost:8009
  hosted Jev: python scripts/11_system1_judges.py --mode run --tag jev --base-url https://jevmodel.org \
                  --model jev-1.13.0 --api-key-env JEVMODEL_API_KEY       (sends the stimuli to TypeSafe AI)
Modes: dry-run (write the exact requests, no calls), mock (fake answers, pipeline test), run.
Item sets (--items): frozen = the 24 binary main trials readers see; pool = real turn vs every other usable sample of
the target (non-original generator models, QC passed, inside the caliper); both (default).
Outputs (data/judges/<version>/<tag>_<context>/): requests.jsonl, order_probs.parquet (every option order),
option_probs.parquet (order-averaged), target_table.parquet, judge_trials.parquet (simulated respondents on the frozen
lists, reception_trials_TEXT rows, respondent_id = judge_<tag>_<run>), summary.json.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, rpath, stimuli_dir  # noqa: E402
from reception_pipeline import system1  # noqa: E402


def extra(ap):
    ap.add_argument("--mode", choices=["dry-run", "mock", "run"], default="dry-run")
    ap.add_argument("--tag", default="kev27b", help="judge name used in respondent_id and the output folder")
    ap.add_argument("--base-url", default="http://localhost:8009")
    ap.add_argument("--model", default="kev-latest", help="'model' field sent with every request (Jev: pin e.g. jev-1.13.0)")
    ap.add_argument("--api-key-env", default=None, help="env var holding the bearer key (KEV_API_KEY / JEVMODEL_API_KEY)")
    ap.add_argument("--context", choices=["window", "full"], default="window",
                    help="window = the preceding story window readers see; full = the 'show the story so far' text")
    ap.add_argument("--items", choices=["frozen", "pool", "both"], default="both")
    ap.add_argument("--instructions", default=system1.QUESTION)
    ap.add_argument("--max-q", type=int, default=8, help="questions per request (Jev allows at most 8)")
    ap.add_argument("--runs", type=int, default=10, help="simulated judge respondents per list")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N items (smoke test)")
    ap.add_argument("--seed", type=int, default=20261014)


cfg, args = cli_config(__doc__, extra)
stim = stimuli_dir(cfg)
out = rpath(cfg, "data/judges") / cfg["version"] / f"{args.tag}_{args.context}"
out.mkdir(parents=True, exist_ok=True)
items, instances = system1.load_items(stim, cfg["version"], args.items)
if args.limit:
    keep = set(list(items)[:args.limit])
    items = {k: v for k, v in items.items() if k in keep}
    instances = [i for i in instances if i["item_key"] in keep]
n_set = pd.Series([v["item_set"] for v in items.values()]).value_counts().to_dict()
print(f"{cfg['version']}: {len(items)} items {n_set}, {len(instances)} frozen-list trial instances -> {out}")

reqs = [r for it in items.values() for r in system1.requests_for(it, args.context, args.instructions, args.max_q, args.model)]
with open(out / "requests.jsonl", "w") as f:
    for r in reqs:
        f.write(json.dumps(dict(item_key=r["item_key"], perms={k: list(v) for k, v in r["perms"].items()}, body=r["body"])) + "\n")
print(f"{len(reqs)} requests, {sum(len(r['body']['questions']) for r in reqs)} choice questions written to requests.jsonl")
if args.mode == "dry-run":
    sys.exit(0)

call = (lambda r: system1.mock_answer(r, args.seed)) if args.mode == "mock" else system1.Client(args.base_url, args.api_key_env)
P = system1.score(items, args.context, args.instructions, args.max_q, args.model, call, args.workers)
P.to_parquet(out / "order_probs.parquet", index=False)
an = stim / "analysis"
real_ids = set(pd.read_parquet(an / f"optionsets_{cfg['version']}.parquet").real_stim)
T = system1.option_table(P, items, real_ids)
T.to_parquet(out / "option_probs.parquet", index=False)
targets = pd.read_parquet(an / f"targets_{cfg['version']}.parquet")
system1.target_table(T, targets).to_parquet(out / "target_table.parquet", index=False)
if instances:
    system1.simulate(P[P.item_key.str.startswith("frozen|")], instances, args.runs, args.tag, args.seed).to_parquet(
        out / "judge_trials.parquet", index=False)
summ = dict(mode=args.mode, tag=args.tag, base_url=args.base_url if args.mode == "run" else None, model=args.model,
            served_model=P.served_model.dropna().unique().tolist(), context=args.context, items=args.items,
            instructions=args.instructions, runs=args.runs, **system1.summarise(T, P, targets, cfg["models"]))
json.dump(summ, open(out / "summary.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != "per_target"}, indent=1, default=str))
