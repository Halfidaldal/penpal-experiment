"""A4 sample QC + A5 normalisation of samples (including left-boundary & Gemini 3.1 Flash-Lite seam QC)."""

import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import ROOT, cli_config, interim_dir  # noqa: E402
from reception_pipeline.normalize import normalize, qc_sample  # noqa: E402
from reception_pipeline.seam_qc import run_seam_qc  # noqa: E402

cfg, _ = cli_config(__doc__)
load_dotenv(ROOT / ".env")
out = interim_dir(cfg)
raw = pd.read_json(out / "samples_raw.jsonl", lines=True)
reqs = {json.loads(l)["target_id"]: json.loads(l) for l in open(out / "requests.jsonl")}
targets = pd.read_parquet(out / "targets.parquet").set_index("target_id")
seam_col = "seam_window_text" if "seam_window_text" in targets.columns else "window_text"
windows = targets[seam_col].to_dict()

n_err = int(raw.error.notna().sum()) if "error" in raw else 0
s = raw[raw.get("error").isna()].copy() if "error" in raw else raw.copy()
s = s.drop_duplicates(["target_id", "model_id", "sample_idx"], keep="last").reset_index(drop=True)
s["qc_reason"] = [
    qc_sample(t, reqs[tid]["user_input"], cfg, window_text=windows.get(tid))
    for t, tid in zip(s.text, s.target_id)
]
norm = [
    normalize(t, cfg["normalize"]["wordlist_lang"], cfg["normalize"]["ellipsis"])
    if isinstance(t, str)
    else {"text_norm": "", "ragged_word_dropped": None}
    for t in s.text
]
s["text_norm"] = [n["text_norm"] for n in norm]
s["ragged_word_dropped"] = [n["ragged_word_dropped"] for n in norm]

# Run Gemini 3.1 Flash-Lite grammar/seam QC on samples that passed deterministic QC
surviving_idx = s[s.qc_reason.isna()].index
pairs = [
    (f"{s.loc[i, 'target_id']}|{s.loc[i, 'model_id']}|{s.loc[i, 'sample_idx']}",
     windows.get(s.loc[i, "target_id"], ""),
     str(s.loc[i, "text_norm"]))
    for i in surviving_idx
]
seam_res = run_seam_qc(pairs, cfg, out / "seam_qc.jsonl")
for i in surviving_idx:
    key = f"{s.loc[i, 'target_id']}|{s.loc[i, 'model_id']}|{s.loc[i, 'sample_idx']}"
    res = seam_res.get(key)
    if res and not res.get("ok", True):
        s.loc[i, "qc_reason"] = f"seam_qc:{res.get('reason') or 'failed'}"

s.to_parquet(out / "samples.parquet", index=False)
print(json.dumps({
    "samples": len(s),
    "api_errors": n_err,
    "seam_qc_evaluated": len(seam_res),
    "qc_drops": s.qc_reason.value_counts().to_dict(),
    "finish_reasons": s.finish_reason.value_counts().to_dict(),
}, indent=1, default=str))
