"""A4 sample QC + A5 normalisation of samples."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, interim_dir  # noqa: E402
from reception_pipeline.normalize import normalize, qc_sample  # noqa: E402

cfg, _ = cli_config(__doc__)
out = interim_dir(cfg)
raw = pd.read_json(out / "samples_raw.jsonl", lines=True)
reqs = {json.loads(l)["target_id"]: json.loads(l) for l in open(out / "requests.jsonl")}
n_err = int(raw.error.notna().sum()) if "error" in raw else 0
s = raw[raw.get("error").isna()].copy() if "error" in raw else raw.copy()
s = s.drop_duplicates(["target_id", "sample_idx"], keep="last")
s["qc_reason"] = [qc_sample(t, reqs[tid]["user_input"], cfg) for t, tid in zip(s.text, s.target_id)]
norm = [normalize(t, cfg["normalize"]["wordlist_lang"], cfg["normalize"]["ellipsis"]) if isinstance(t, str) else
        {"text_norm": "", "ragged_word_dropped": None} for t in s.text]
s["text_norm"] = [n["text_norm"] for n in norm]
s["ragged_word_dropped"] = [n["ragged_word_dropped"] for n in norm]
s.to_parquet(out / "samples.parquet", index=False)
print(json.dumps({"samples": len(s), "api_errors": n_err,
                  "qc_drops": s.qc_reason.value_counts().to_dict(),
                  "finish_reasons": s.finish_reason.value_counts().to_dict()}, indent=1, default=str))
