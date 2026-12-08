"""Shared code for the SRW judge analysis (notebook srw_judge_markers.ipynb)."""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
VERSION = "v1.3"
JUDGES = {"jev_window": "Jev 1.14", "kev27b_window": "Kev-27B", "kev9b_window": "Kev-9B", "kev4b_window": "Kev-4B"}
CLIP = 0.005                      # Jev reports probabilities to 2 decimals; clip before the log-odds
STOP = set("""a an the and or but if then so of to in on at by for with from as is was were be been being it its this
that these those he she they we you i his her their our your my me him them us not no had has have do did does up down
out into over under again""".split())
WORD = re.compile(r"[A-Za-z']+")


def surface(text: str) -> dict:
    """Surface measures of one option: length, word length, word frequency, variety, punctuation, readability."""
    import textstat
    from wordfreq import zipf_frequency
    w = WORD.findall(text)
    lw = [x.lower() for x in w]
    return dict(n_chars=len(text), n_words=len(w),
                word_len=np.mean([len(x) for x in w]) if w else np.nan,
                zipf=np.mean([zipf_frequency(x, "en") for x in lw]) if w else np.nan,
                ttr=len(set(lw)) / len(lw) if lw else np.nan,
                stop_share=np.mean([x in STOP for x in lw]) if lw else np.nan,
                punct_per_word=len(re.findall(r"[,;:!?.\"'()-]", text)) / max(1, len(w)),
                flesch=textstat.flesch_reading_ease(text) if w else np.nan)


def load_options() -> pd.DataFrame:
    """One row per option: EMNLP markers (script 13), lexical novelty from the stimulus build, surface measures."""
    M = pd.read_parquet(ROOT / f"data/markers/{VERSION}/markers.parquet")
    S = pd.read_parquet(ROOT / f"data/stimuli/{VERSION}/analysis/stimuli_{VERSION}.parquet")[["stim_id", "lex_novelty_full"]]
    M = M.merge(S, on="stim_id", how="left")
    sf = pd.DataFrame([surface(t) for t in M.text])
    return pd.concat([M.reset_index(drop=True), sf], axis=1).set_index("stim_id")


def load_pairs(judge: str, O: pd.DataFrame) -> pd.DataFrame:
    """One row per pair: the judge's order-averaged P(real), its log-odds, choice, certainty and real-minus-alternative
    differences on every measure in O."""
    T = pd.read_parquet(ROOT / f"data/judges/{VERSION}/{judge}/option_probs.parquet")
    tt = pd.read_parquet(ROOT / f"data/stimuli/{VERSION}/analysis/targets_{VERSION}.parquet").set_index("target_id").target_type
    R = T[T.is_real][["item_key", "target_id", "stim_id", "p_mean", "p_sd_over_orders"]].rename(
        columns={"stim_id": "real", "p_mean": "p_real", "p_sd_over_orders": "order_sd"})
    A = T[~T.is_real][["item_key", "stim_id"]].rename(columns={"stim_id": "alt"})
    P = R.merge(A, on="item_key", validate="1:1")
    P["judge"] = JUDGES.get(judge, judge)
    P["type"] = P.target_id.map(tt)
    P["human"] = (P.type != "B").astype(int)
    P["hh"] = (P.type == "A_HH").astype(int)
    P["ha"] = (P.type == "A_HA").astype(int)
    p = P.p_real.clip(CLIP, 1 - CLIP)
    P["y"] = np.log(p / (1 - p))
    P["choice_real"] = (P.p_real > .5).astype(int)
    P["certainty"] = (P.p_real - .5).abs() * 2           # 0 = indifferent, 1 = certain
    P["alt_model"] = O.loc[P.alt, "model_id"].values
    num = O.select_dtypes("number").columns
    D = pd.DataFrame(O.loc[P.real, num].values - O.loc[P.alt, num].values, columns=["d_" + c for c in num])
    return pd.concat([P.reset_index(drop=True), D], axis=1)


def zscore(P: pd.DataFrame, cols, ref=None) -> pd.DataFrame:
    """Standardise difference columns by their SD over all pairs (no centring: 0 = no difference)."""
    ref = P if ref is None else ref
    P = P.copy()
    for c in cols:
        P[c] = P[c] / ref[c].std()
    return P


def mixed(formula: str, P: pd.DataFrame):
    """Linear mixed model on the log-odds with a random intercept per target."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.mixedlm(formula, P, groups=P["target_id"]).fit(reml=True, method="lbfgs")


def coef(m, name):
    return dict(b=m.params[name], se=m.bse[name], lo=m.conf_int().loc[name, 0], hi=m.conf_int().loc[name, 1], p=m.pvalues[name])
