"""
A7: metrics per candidate, computed twice: against the full prefix (as in
EMNLP) and against the 3-turn window (what the reader saw).

Computed here (CPU):
  n_chars, n_words
  lex_novelty_{ctx}   share of the candidate's content-word types absent from the context
  sem_dist_{ctx}      1 - cosine(candidate, context) with the A6 encoder

Not computed here -- run the penpal-emnlp pipeline on the GPU box and join by
stim_id (the columns are created empty so the schema is fixed):
  surprisal_{ctx}, novelty_{ctx}  (gemma surprisal; src/nes/novelty.py)
  valence                         (cardiffnlp sentiment; src/nes/sentiment.py)

Resonance needs the turns after a candidate, which samples do not have, so
it is not a predictor of preference. It is attached for real items only
(secondary analysis), from penpal-emnlp outputs, outside this step.
"""

from __future__ import annotations

import re
from typing import Callable, List

import numpy as np
import pandas as pd

_TOKEN = re.compile(r"[A-Za-z']+")
STOP = set("""a an the and or but if then so of to in on at by for with from as is was were be been being
it its this that these those he she they we you i his her their our your my me him them us not no
had has have do did does at up down out into over under again""".split())


def _content(text: str) -> set:
    return {w.lower() for w in _TOKEN.findall(text) if w.lower() not in STOP}


def add_metrics(stims: pd.DataFrame, targets: pd.DataFrame, embed: Callable[[List[str]], np.ndarray]) -> pd.DataFrame:
    ctx = targets.set_index("target_id")[["window_text", "full_prefix_text"]]
    df = stims.merge(ctx, left_on="target_id", right_index=True, how="left")
    text = df.text_norm.str.replace(" …", "", regex=False)
    df["n_chars"] = text.str.len()
    df["n_words"] = text.str.split().str.len()
    for name, col in (("window", "window_text"), ("full", "full_prefix_text")):
        df[f"lex_novelty_{name}"] = [
            (len(_content(t) - _content(c)) / max(1, len(_content(t)))) for t, c in zip(text, df[col])
        ]
        # One call, so a fitted-per-call fallback encoder shares its vocabulary.
        v = embed(list(text) + list(df[col]))
        vt, vc = v[: len(df)], v[len(df):]
        df[f"sem_dist_{name}"] = 1 - np.sum(vt * vc, axis=1)
        df[f"surprisal_{name}"] = np.nan
        df[f"novelty_{name}"] = np.nan
    df["valence"] = np.nan
    return df.drop(columns=["window_text", "full_prefix_text"])
