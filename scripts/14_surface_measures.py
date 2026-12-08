"""Surface measures for every option, the simple baseline for the SRW analysis (analysis/srw_judge_markers.qmd).

On the same option text as script 13 (text_norm without the trailing " …"). Python only because word frequency
(wordfreq, Zipf scale) and readability (textstat) have no close R equivalents; all modelling is in R.
-> data/markers/<version>/surface.parquet, one row per stim_id:
  n_chars, n_words, word_len (mean characters per word), zipf (mean word frequency), ttr (type-token ratio),
  stop_share (function-word share), punct_per_word, flesch (reading ease),
  lex_novelty_full (share of content words absent from the story so far; from the stimulus build)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import textstat
from wordfreq import zipf_frequency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, rpath, stimuli_dir  # noqa: E402

STOP = set("""a an the and or but if then so of to in on at by for with from as is was were be been being it its this
that these those he she they we you i his her their our your my me him them us not no had has have do did does up down
out into over under again""".split())
WORD = re.compile(r"[A-Za-z']+")


def surface(text: str) -> dict:
    w = WORD.findall(text)
    lw = [x.lower() for x in w]
    return dict(n_chars=len(text), n_words=len(w),
                word_len=np.mean([len(x) for x in w]) if w else np.nan,
                zipf=np.mean([zipf_frequency(x, "en") for x in lw]) if w else np.nan,
                ttr=len(set(lw)) / len(lw) if lw else np.nan,
                stop_share=np.mean([x in STOP for x in lw]) if lw else np.nan,
                punct_per_word=len(re.findall(r"[,;:!?.\"'()-]", text)) / max(1, len(w)),
                flesch=textstat.flesch_reading_ease(text) if w else np.nan)


def main():
    cfg, _ = cli_config(__doc__)
    S = pd.read_parquet(stimuli_dir(cfg) / "analysis" / f"stimuli_{cfg['version']}.parquet")
    text = S.text_norm.str.replace(r"\s*…$", "", regex=True).str.strip()
    out = pd.concat([S[["stim_id"]].reset_index(drop=True), pd.DataFrame([surface(t) for t in text]),
                     S[["lex_novelty_full"]].reset_index(drop=True)], axis=1)
    path = rpath(cfg, "data/markers") / cfg["version"] / "surface.parquet"
    out.to_parquet(path, index=False)
    print(f"{len(out)} options -> {path}")
    print(out.describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
