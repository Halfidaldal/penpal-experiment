"""
Spelling/grammar correction of all human turns (display text only) and the
three-generator-model assignment per target. Updates interim turns/targets
in place, keeping the EMNLP spelling version as text_display_emnlp.

  --review   only rewrite the review CSV from the checkpoint (no API calls)
"""

import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import ROOT, cli_config, interim_dir  # noqa: E402
from reception_pipeline.grammar import correct_human_turns  # noqa: E402
from reception_pipeline.targets import assign_generator_slots, refresh_windows  # noqa: E402

cfg, args = cli_config(__doc__, lambda ap: (
    ap.add_argument("--workers", type=int, default=8),
))
load_dotenv(ROOT / ".env")
out = interim_dir(cfg)

turns = pd.read_parquet(out / "turns.parquet")
targets = pd.read_parquet(out / "targets.parquet")
stories = pd.read_parquet(out / "stories.parquet")
if "text_display_emnlp" not in turns:
    turns["text_display_emnlp"] = turns.text_display  # keep the EMNLP version once
work = turns.assign(text_display=turns.text_display_emnlp)
eligible = set(stories[stories.eligible].story_id)
work = work[work.story_id.isin(eligible)]

fixed = correct_human_turns(work, cfg, out / "grammar_fix.jsonl", workers=args.workers)
fixed.sort_values(["story_id", "turn_index"]).to_csv(out / "grammar_fix_review.csv", index=False)

key = fixed.set_index(["story_id", "turn_index"]).final
mask = turns.author_type.eq("human") & turns.set_index(["story_id", "turn_index"]).index.isin(key.index)
turns.loc[mask, "text_display"] = [key.loc[(s, i)] for s, i in zip(turns.loc[mask, "story_id"], turns.loc[mask, "turn_index"])]
turns.to_parquet(out / "turns.parquet", index=False)

targets = assign_generator_slots(refresh_windows(targets, turns, cfg), cfg)
targets.to_parquet(out / "targets.parquet", index=False)

rep = {
    "human_turns": len(fixed),
    "status": fixed.status.value_counts().to_dict(),
    "notes": fixed.notes[fixed.notes.astype(bool)].str.split(";").explode().value_counts().to_dict(),
    "changed_vs_emnlp": int((fixed.final != fixed.emnlp.str.split().str.join(" ")).sum()),
    "slots_by_type": {t: {c: g[c].value_counts().sort_index().to_dict() for c in ("gen_main", "gen_sec1", "gen_sec2")}
                      for t, g in targets.groupby("target_type")},
    "b_slot_equals_original": int(sum((targets.target_type == "B") & (
        (targets.gen_main == targets.llm_type) | (targets.gen_sec1 == targets.llm_type) | (targets.gen_sec2 == targets.llm_type)))),
}
json.dump(rep, open(out / "02b_report.json", "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
