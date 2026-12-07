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

from .normalize import ends_on_function_word, normalize, trim_to_target_length
from .seam_qc import surface_confound_audit


GEN_SLOTS = (("main", "gen_main"), ("sec1", "gen_sec1"), ("sec2", "gen_sec2"))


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
    caliper = ocfg["length_caliper"]
    max_trim_share = ocfg.get("max_trim_share", 0.40)
    min_usable = ocfg.get("min_usable_alternatives", 4)
    if cfg.get("version") == "dev":
        min_usable = 1

    stims: List[Dict] = []
    sets: List[Dict] = []
    log: Dict[str, object] = {
        "dropped_targets": {},
        "caliper_rejects": 0,
        "trim_rejects": {"too_short": 0, "max_trim_exceeded": 0},
        "dup_rejects": 0,
        "qc_rejects": 0,
    }

    for _, tg in targets.iterrows():
        real_raw = real_text(tg)
        rn = normalize(real_raw, ncfg["wordlist_lang"], ncfg["ellipsis"])
        real_len = len(rn["text_norm"])
        real_ends_func = ends_on_function_word(str(rn["text_norm"]), ncfg["ellipsis"])
        pool = samples[(samples.target_id == tg.target_id)].copy()
        log["qc_rejects"] += int(pool.qc_reason.notna().sum())
        pool = pool[pool.qc_reason.isna()]

        trimmed_rows: List[Dict] = []
        for _, smp in pool.iterrows():
            tr = trim_to_target_length(
                smp.text,
                real_len,
                lang=ncfg["wordlist_lang"],
                ellipsis=ncfg["ellipsis"],
                caliper=caliper,
                max_trim_share=max_trim_share,
                real_ends_func=real_ends_func,
            )
            if not tr["usable"]:
                log["caliper_rejects"] += 1
                reason = str(tr["drop_reason"] or "other")
                log["trim_rejects"][reason] = log["trim_rejects"].get(reason, 0) + 1
                continue
            trimmed_rows.append({
                "smp": smp,
                "text_norm": tr["text_norm"],
                "text_untrimmed": tr["text_untrimmed"],
                "ragged_word_dropped": tr["ragged_word_dropped"],
                "n_words_trimmed": int(tr["n_words_trimmed"]),
                "length_ratio": float(tr["length_ratio"]),
            })

        # Near-duplicate check against the real turn (cosine < max_pair_cosine).
        usable_rows: List[Dict] = []
        if trimmed_rows:
            vecs = embed([rn["text_norm"]] + [r["text_norm"] for r in trimmed_rows])
            real_vec = vecs[0]
            for j, r in enumerate(trimmed_rows):
                v = vecs[1 + j]
                if float(v @ real_vec) >= ocfg["max_pair_cosine"]:
                    log["dup_rejects"] += 1
                    continue
                usable_rows.append(r)

        if len(usable_rows) < min_usable:
            log["dropped_targets"][tg.target_id] = (
                f"usable alternatives: {len(usable_rows)} (< {min_usable})"
            )
            continue

        # Group usable alternatives by slot/model and interleave round-robin so
        # cycling across lists uses generator models and samples equally often.
        slot_models = []
        for slot, col in GEN_SLOTS:
            val = tg.get(col)
            if val is not None and not pd.isna(val):
                slot_models.append((slot, cfg["models"][str(val)]["id"]))

        by_model: Dict[str, List[Dict]] = {m_id: [] for _, m_id in slot_models}
        slot_by_model: Dict[str, str] = {m_id: slot for slot, m_id in slot_models}
        for r in usable_rows:
            m_id = str(r["smp"].model_id)
            by_model.setdefault(m_id, []).append(r)
            slot_by_model.setdefault(m_id, str(r["smp"].get("slot", "main")))

        for m_id, m_list in by_model.items():
            rng.shuffle(m_list)
            m_list.sort(key=lambda r: abs(len(r["text_norm"]) - real_len))

        ordered_rows: List[Tuple[str, Dict]] = []
        model_order = [m_id for _, m_id in slot_models] + [
            m_id for m_id in by_model if m_id not in {m for _, m in slot_models}
        ]
        max_len = max((len(v) for v in by_model.values()), default=0)
        for idx in range(max_len):
            for m_id in model_order:
                if idx < len(by_model.get(m_id, [])):
                    ordered_rows.append((slot_by_model[m_id], by_model[m_id][idx]))

        real_id = stim_id(salt, tg.target_id, "real")
        stims.append(dict(
            stim_id=real_id, target_id=tg.target_id, kind="real", is_real=True,
            sample_idx=None, source=tg.target_type, author_type=tg.author_type,
            model_id=cfg["models"][str(tg.llm_type)]["id"] if tg.author_type == "ai" else None,
            story_id=tg.story_id, turn_index=int(tg.turn_index),
            text_unnormalised=real_raw, text_untrimmed=rn["text_norm"],
            text_norm=rn["text_norm"], ragged_word_dropped=rn["ragged_word_dropped"],
            n_words_trimmed=0, length_ratio=1.0, slot="real",
        ))

        pool_ids: List[str] = []
        for slot, r in ordered_rows:
            smp = r["smp"]
            sid = stim_id(salt, tg.target_id, "sample", smp.model_id, int(smp.sample_idx))
            pool_ids.append(sid)
            stims.append(dict(
                stim_id=sid, target_id=tg.target_id, kind="sample", is_real=False,
                sample_idx=int(smp.sample_idx), source=tg.target_type, author_type="ai",
                model_id=smp.model_id, story_id=tg.story_id, turn_index=int(tg.turn_index),
                text_unnormalised=smp.text, text_untrimmed=r["text_untrimmed"],
                text_norm=r["text_norm"], ragged_word_dropped=r["ragged_word_dropped"],
                n_words_trimmed=r["n_words_trimmed"], length_ratio=r["length_ratio"], slot=slot,
            ))

        sets.append(dict(
            target_id=tg.target_id, target_type=tg.target_type, story_id=tg.story_id,
            real_stim=real_id, main_samples=pool_ids, n_usable=len(pool_ids),
            real_len=real_len,
        ))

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
    log["surface_confound_audit"] = surface_confound_audit(stims_df, ncfg["ellipsis"])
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
