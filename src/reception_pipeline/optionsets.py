"""
A6: build option sets per target.

For each target: real turn + QC-surviving samples, normalised (A5) ->
length caliper (fixed before generation) -> one sample per generator slot,
each from that slot's model (main, sec1, sec2; never the original author's
model), none a near-duplicate of the real turn or of each other. A target
missing a usable sample for any slot is dropped (logged).
Main trial = real vs main sample (binary). Secondary trial = sec1 vs sec2,
or in decoy blocks a real turn of the same source type from a different
story (similar position and length) vs sec1.

Stimulus ids are salted hashes, so nothing in the client reveals which
option is real.
"""

from __future__ import annotations

import hashlib
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .normalize import normalize


GEN_SLOTS = (("main", "gen_main"),)


def stim_id(salt: str, *parts: object) -> str:
    h = hashlib.sha256("|".join([salt, *map(str, parts)]).encode()).hexdigest()
    return f"s{h[:11]}"


# --------------------------------------------------------------------------
# Similarity for the near-duplicate filter
# --------------------------------------------------------------------------

def make_embedder(cfg: Dict, method: str = "auto") -> Tuple[Callable[[List[str]], np.ndarray], str]:
    """Return (embed_fn, method_name). Falls back to char n-gram TF-IDF if no encoder is available."""
    if method in ("auto", "embedding"):
        try:
            from sentence_transformers import SentenceTransformer
            for name in (cfg["optionsets"]["embedding_model"], cfg["optionsets"]["embedding_fallback"]):
                try:
                    model = SentenceTransformer(name, trust_remote_code=True)
                    return (lambda texts: model.encode(texts, normalize_embeddings=True)), f"embedding:{name}"
                except Exception:  # noqa: BLE001
                    continue
        except ImportError:
            if method == "embedding":
                raise
    # Lexical fallback: L2-normalised char 3-5gram counts. Recorded in the manifest.
    def tfidf(texts: List[str]) -> np.ndarray:
        from collections import Counter
        grams = [Counter(t.lower()[i:i + n] for n in (3, 4, 5) for i in range(max(0, len(t) - n + 1))) for t in texts]
        vocab = {g: i for i, g in enumerate(sorted(set().union(*grams)))}
        m = np.zeros((len(texts), len(vocab)))
        for r, c in enumerate(grams):
            for g, v in c.items():
                m[r, vocab[g]] = v
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)
    return tfidf, "lexical:char3-5"


# --------------------------------------------------------------------------
# Option sets
# --------------------------------------------------------------------------

def real_text(target: pd.Series) -> str:
    """Human: grammar/spell-corrected display text; AI: raw text as stored (echo-cleaned live)."""
    return target.text_display if target.author_type == "human" else target.text_raw


def build_optionsets(targets: pd.DataFrame, samples: pd.DataFrame, turns: pd.DataFrame,
                     cfg: Dict, salt: str, embed: Callable[[List[str]], np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    ocfg, ncfg = cfg["optionsets"], cfg["normalize"]
    rng = random.Random(ocfg["seed"])
    stims: List[Dict] = []
    sets: List[Dict] = []
    log = {"dropped_targets": {}, "caliper_rejects": 0, "dup_rejects": 0, "qc_rejects": 0}

    for _, tg in targets.iterrows():
        real_raw = real_text(tg)
        rn = normalize(real_raw, ncfg["wordlist_lang"], ncfg["ellipsis"])
        real_len = len(rn["text_norm"])
        pool = samples[(samples.target_id == tg.target_id)].copy()
        log["qc_rejects"] += int(pool.qc_reason.notna().sum())
        pool = pool[pool.qc_reason.isna()]
        lo, hi = real_len * (1 - ocfg["length_caliper"]), real_len * (1 + ocfg["length_caliper"])
        in_cal = pool.text_norm.str.len().between(lo, hi)
        log["caliper_rejects"] += int((~in_cal).sum())
        pool = pool[in_cal]

        # One sample per generator slot, each from that slot's model (never the
        # original author's), none a near-duplicate of the real turn or of each other.
        slot_models = [(slot, cfg["models"][str(tg[col])]["id"]) for slot, col in GEN_SLOTS]
        chosen: List[Tuple[str, int]] = []
        kept_vecs = None
        for slot, model_id in slot_models:
            sub = pool[pool.model_id == model_id]
            order = list(sub.index)
            rng.shuffle(order)
            order.sort(key=lambda i: abs(len(sub.loc[i, "text_norm"]) - real_len))
            if not order:
                break
            vecs = embed([rn["text_norm"]] + [pool.loc[c, "text_norm"] for _, c in chosen] +
                         [sub.loc[i, "text_norm"] for i in order])
            base = vecs[: 1 + len(chosen)]
            pick = None
            for j, i in enumerate(order):
                v = vecs[1 + len(chosen) + j]
                if max(float(v @ k) for k in base) >= ocfg["max_pair_cosine"]:
                    log["dup_rejects"] += 1
                    continue
                pick = i
                break
            if pick is None:
                break
            chosen.append((slot, pick))
        if len(chosen) < len(slot_models):
            got = ", ".join(s for s, _ in chosen) or "none"
            log["dropped_targets"][tg.target_id] = f"usable samples only for: {got}"
            continue

        real_id = stim_id(salt, tg.target_id, "real")
        stims.append(dict(stim_id=real_id, target_id=tg.target_id, kind="real", is_real=True,
                          sample_idx=None, source=tg.target_type, author_type=tg.author_type,
                          model_id=cfg["models"][tg.llm_type]["id"] if tg.author_type == "ai" else None,
                          story_id=tg.story_id, turn_index=int(tg.turn_index),
                          text_unnormalised=real_raw, text_norm=rn["text_norm"],
                          ragged_word_dropped=rn["ragged_word_dropped"], slot="real"))
        ids = {}
        for slot, i in chosen:
            smp = pool.loc[i]
            sid = stim_id(salt, tg.target_id, "sample", smp.model_id, int(smp.sample_idx))
            ids[slot] = sid
            stims.append(dict(stim_id=sid, target_id=tg.target_id, kind="sample", is_real=False,
                              sample_idx=int(smp.sample_idx), source=tg.target_type, author_type="ai",
                              model_id=smp.model_id, story_id=tg.story_id, turn_index=int(tg.turn_index),
                              text_unnormalised=smp.text, text_norm=smp.text_norm,
                              ragged_word_dropped=smp.ragged_word_dropped, slot=slot))
        main = [ids["main"]]
        sets.append(dict(target_id=tg.target_id, target_type=tg.target_type, story_id=tg.story_id,
                         real_stim=real_id, main_samples=main,
                         real_len=real_len))

    sets_df = pd.DataFrame(sets)
    stims_df = pd.DataFrame(stims)
    if not sets_df.empty and cfg.get("lists", {}).get("decoy_blocks_per_list", 0) > 0:
        decoys, n_no_decoy = _attach_decoys(sets_df, targets, turns, cfg, salt, rng)
        stims_df = pd.concat([stims_df, pd.DataFrame(decoys["stims"])], ignore_index=True)
        sets_df["decoy_stim"] = sets_df.target_id.map(decoys["by_target"])
        log["targets_without_decoy"] = n_no_decoy
    else:
        sets_df["decoy_stim"] = None
        log["targets_without_decoy"] = len(sets_df)
    log["targets_kept"] = len(sets_df)
    return sets_df, stims_df, log


def _attach_decoys(sets_df: pd.DataFrame, targets: pd.DataFrame, turns: pd.DataFrame,
                   cfg: Dict, salt: str, rng: random.Random):
    ocfg, ncfg = cfg["optionsets"], cfg["normalize"]
    tg_by_id = targets.set_index("target_id")
    target_keys = set(zip(targets.story_id, targets.turn_index))
    out = {"stims": [], "by_target": {}}
    missing = 0
    for _, s in sets_df.iterrows():
        tg = tg_by_id.loc[s.target_id]
        cand = turns[(turns.platform == tg.platform) & (turns.author_type == tg.author_type)
                     & (turns.story_id != tg.story_id)
                     & turns.turn_index.between(tg.turn_index - ocfg["decoy_position_window"],
                                                tg.turn_index + ocfg["decoy_position_window"])]
        if tg.author_type == "ai":
            cand = cand[cand.llm_type == tg.llm_type]
        cand = cand[[(a, b) not in target_keys for a, b in zip(cand.story_id, cand.turn_index)]]
        texts = [(i, normalize(r.text_display if r.author_type == "human" else r.text_raw,
                               ncfg["wordlist_lang"], ncfg["ellipsis"])) for i, r in cand.iterrows()]
        lo, hi = s.real_len * (1 - ocfg["decoy_length_caliper"]), s.real_len * (1 + ocfg["decoy_length_caliper"])
        texts = [(i, n) for i, n in texts if lo <= len(n["text_norm"]) <= hi]
        if not texts:
            missing += 1
            continue
        i, n = rng.choice(texts)
        r = turns.loc[i]
        did = stim_id(salt, s.target_id, "decoy", r.story_id, int(r.turn_index))
        out["stims"].append(dict(stim_id=did, target_id=s.target_id, kind="decoy_real", is_real=True,
                                 sample_idx=None, source=tg.target_type, author_type=r.author_type,
                                 model_id=cfg["models"][r.llm_type]["id"] if r.author_type == "ai" else None,
                                 story_id=r.story_id, turn_index=int(r.turn_index),
                                 text_unnormalised=r.text_display if r.author_type == "human" else r.text_raw,
                                 text_norm=n["text_norm"], ragged_word_dropped=n["ragged_word_dropped"]))
        out["by_target"][s.target_id] = did
    return out, missing
