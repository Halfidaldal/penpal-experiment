"""
A2/A3: choose targets and build what readers see.

A target is one real mid-story turn plus the story before it.
  type A_HH  real human turn, HH story
  type A_HA  real human turn, HA story
  type B     real AI turn, HA story (stratified over the four models)
At most `max_per_story` targets per story across all types.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List

import pandas as pd

from .config import interim_dir
from .normalize import check_left_boundary, normalize, normalize_typography
from .seam_qc import run_seam_qc


def _cap_first(s: str) -> str:
    return (s[0].upper() + s[1:]) if s and s[0].islower() else s


def prefix_texts(story_turns: pd.DataFrame, target_index: int, window_turns: int) -> Dict[str, str]:
    """
    Build the context window (last N turns, extended back through the preceding turn
    to the nearest sentence-ending punctuation so it never begins mid-sentence),
    the preceding story up until the context window (for "Show the story so far"),
    and the full prefix without "This is the story of".
    """
    prior = story_turns[story_turns.turn_index < target_index].sort_values("turn_index")
    raw_texts = [normalize_typography(str(t)) for t in prior.text_display if str(t).strip()]
    seam_window = " ".join(raw_texts[-window_turns:])
    if not raw_texts:
        return {"window": "", "preceding": "", "full": "", "seam_window": "", "window_start_index": None}

    texts = list(raw_texts)
    texts[0] = re.sub(r"^This is the story of\s+", "", texts[0], flags=re.I)
    texts[0] = _cap_first(texts[0])

    cleaned = [texts[0]]
    for t in texts[1:]:
        m = re.match(r"^([,.;:!?]+)\s*(.*)$", t)
        if m:
            cleaned[-1] = cleaned[-1].rstrip() + m.group(1)
            rest = m.group(2).strip()
            if rest:
                cleaned.append(rest)
        else:
            cleaned.append(t)
    texts = cleaned

    tail = " ".join(texts[-window_turns:])
    before_turns = texts[:-window_turns]
    if not before_turns:
        window = _cap_first(tail)
        preceding = ""
    else:
        before_str = " ".join(before_turns)
        if re.search(r"[.!?][\"')]*$", before_str):
            preceding = before_str
            window = _cap_first(tail)
        else:
            matches = list(re.finditer(r"[.!?][\"')]*\s+", before_str))
            if matches:
                cut = matches[-1].end()
                carry = before_str[cut:].strip()
                preceding = before_str[:cut].strip()
                window = _cap_first(f"{carry} {tail}".strip() if carry else tail)
            else:
                preceding = ""
                window = _cap_first(f"{before_str} {tail}".strip())

    full = f"{preceding} {window}".strip() if preceding else window
    return {
        "window": window,
        "preceding": preceding,
        "full": full,
        "seam_window": seam_window,
        "window_start_index": int(prior.turn_index.iloc[-window_turns:].min()) if len(prior) else None,
    }


def select_targets(turns: pd.DataFrame, stories: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    tcfg = cfg["targets"]
    ncfg = cfg["normalize"]
    eligible_ids = set(stories[stories.eligible].story_id)
    t = turns[turns.story_id.isin(eligible_ids)
              & turns.turn_index.between(tcfg["turn_min"], tcfg["turn_max"])
              & turns.text_display.fillna("").str.strip().ne("")
              & ~turns.resimulated].copy()

    # Filter out candidate target turns with a broken syntactic seam after window_text.
    by_story = {sid: st for sid, st in turns.groupby("story_id")}
    window_by_idx: Dict[int, str] = {}
    norm_real_by_idx: Dict[int, str] = {}
    keep_idx = []
    boundary_drops: Dict[str, int] = {}
    for idx, r in t.iterrows():
        w = prefix_texts(by_story[r.story_id], int(r.turn_index), tcfg["window_turns"])["seam_window"]
        real = r.text_display if r.author_type == "human" else r.text_raw
        reason = check_left_boundary(w, str(real))
        if reason is None:
            keep_idx.append(idx)
            window_by_idx[idx] = w
            norm_real_by_idx[idx] = str(normalize(str(real), ncfg["wordlist_lang"], ncfg["ellipsis"])["text_norm"])
        else:
            boundary_drops[reason] = boundary_drops.get(reason, 0) + 1
    t = t.loc[keep_idx].copy()

    seam_ckpt = interim_dir(cfg) / "seam_qc.jsonl"
    seam_rejected: set = set()
    chosen: List[Dict] = []

    for _round in range(10):
        rng = random.Random(tcfg["seed"])
        per_story: Dict[str, int] = {}
        used_turns: set = set(seam_rejected)
        chosen = []

        def take(pool: pd.DataFrame, n: int, ttype: str) -> int:
            story_ids = sorted(pool.story_id.unique())
            rng.shuffle(story_ids)
            got = 0
            # Pass 0: at most one target of this type per story. Pass 1 (only if
            # the pool is short): a second one, still within max_per_story.
            for pass_no in (0, 1):
                for sid in story_ids:
                    if got >= n:
                        return got
                    if per_story.get(sid, 0) >= tcfg["max_per_story"]:
                        continue
                    if pass_no == 0 and any(c["story_id"] == sid and c["target_type"] == ttype for c in chosen):
                        continue
                    cands = pool[(pool.story_id == sid) & ~pool.index.isin(used_turns)]
                    if cands.empty:
                        continue
                    row = cands.loc[rng.choice(list(cands.index))]
                    used_turns.add(row.name)
                    per_story[sid] = per_story.get(sid, 0) + 1
                    chosen.append({**row.to_dict(), "_df_idx": row.name, "target_type": ttype})
                    got += 1
            return got

        # Type B first (stratified by model), then A_HA (stratified by story model), then A_HH.
        ha_ai = t[(t.platform == "ha") & (t.author_type == "ai")]
        models = sorted(ha_ai.llm_type.unique())
        per_b_model = tcfg["n_type_b"] // len(models)
        for lt in models:
            take(ha_ai[ha_ai.llm_type == lt], per_b_model, "B")

        ha_human = t[(t.platform == "ha") & (t.author_type == "human")]
        per_ha_model = tcfg["n_type_a_ha"] // len(models)
        for lt in models:
            take(ha_human[ha_human.llm_type == lt], per_ha_model, "A_HA")

        take(t[t.platform == "hh"], tcfg["n_type_a_hh"], "A_HH")

        pairs = [
            (str(c["_df_idx"]), window_by_idx[c["_df_idx"]], norm_real_by_idx[c["_df_idx"]])
            for c in chosen
        ]
        seam_res = run_seam_qc(pairs, cfg, seam_ckpt)
        if not seam_res:
            break
        newly_flagged = {
            c["_df_idx"]
            for c in chosen
            if str(c["_df_idx"]) in seam_res and not seam_res[str(c["_df_idx"])].get("ok", True)
        }
        if not newly_flagged:
            break
        seam_rejected |= newly_flagged

    # Per A5: replace targets that yielded < 4 usable alternatives from their stratum,
    # drawing from candidates with normalised length <= max_replacement_chars and verifying seam_qc.
    exclude_set = {(str(s), int(ti)) for s, ti in tcfg.get("exclude_turns", [])}
    max_rep_chars = int(tcfg.get("max_replacement_chars", 165))
    caliper_replacements: List[Dict[str, object]] = []
    if exclude_set:
        t["real_len"] = [len(norm_real_by_idx[i]) for i in t.index]
        used_pairs = {(str(c["story_id"]), int(c["turn_index"])) for c in chosen}
        kept_items = [c for c in chosen if (str(c["story_id"]), int(c["turn_index"])) not in exclude_set]
        per_story_rep: Dict[str, int] = {}
        kept_by_type_story: set = set()
        for c in kept_items:
            sid = str(c["story_id"])
            per_story_rep[sid] = per_story_rep.get(sid, 0) + 1
            kept_by_type_story.add((str(c["target_type"]), sid))

        rng_rep = random.Random(tcfg["seed"] + 99)
        for idx_c, c in enumerate(chosen):
            old_pair = (str(c["story_id"]), int(c["turn_index"]))
            if old_pair not in exclude_set:
                continue
            ttype = str(c["target_type"])
            pool = t[
                (t.platform == c["platform"])
                & (t.author_type == c["author_type"])
                & (t.real_len <= max_rep_chars)
                & ~t.index.isin(seam_rejected)
            ]
            if c["author_type"] == "ai" or ttype == "A_HA":
                pool = pool[pool.llm_type == str(c["llm_type"])]
            pool = pool[[(str(a), int(b)) not in used_pairs for a, b in zip(pool.story_id, pool.turn_index)]]

            same_st = pool[pool.story_id == c["story_id"]]
            other_same = [
                int(k["turn_index"])
                for k in kept_items
                if str(k["story_id"]) == str(c["story_id"]) and str(k["target_type"]) == ttype
            ]
            if other_same and int(c["turn_index"]) > max(other_same):
                same_st = same_st[same_st.turn_index > max(other_same)]
            elif other_same and int(c["turn_index"]) < min(other_same):
                same_st = same_st[same_st.turn_index < min(other_same)]

            pick = None
            for _attempt in range(10):
                same_cand = same_st[~same_st.index.isin(seam_rejected)]
                if not same_cand.empty:
                    cand_row = same_cand.loc[rng_rep.choice(list(same_cand.index))]
                else:
                    pool_cand = pool[~pool.index.isin(seam_rejected)]
                    cand_sids = [
                        sid for sid in sorted(pool_cand.story_id.unique())
                        if per_story_rep.get(sid, 0) < tcfg["max_per_story"]
                        and (ttype, sid) not in kept_by_type_story
                    ]
                    if not cand_sids:
                        cand_sids = [
                            sid for sid in sorted(pool_cand.story_id.unique())
                            if per_story_rep.get(sid, 0) < tcfg["max_per_story"]
                        ]
                    sid = rng_rep.choice(cand_sids)
                    sub = pool_cand[pool_cand.story_id == sid]
                    cand_row = sub.loc[rng_rep.choice(list(sub.index))]

                chk = run_seam_qc(
                    [(str(cand_row.name), window_by_idx[cand_row.name], norm_real_by_idx[cand_row.name])],
                    cfg,
                    seam_ckpt,
                )
                if chk and not chk.get(str(cand_row.name), {}).get("ok", True):
                    seam_rejected.add(cand_row.name)
                    continue
                pick = cand_row
                break

            if pick is not None:
                new_pair = (str(pick.story_id), int(pick.turn_index))
                used_pairs.add(new_pair)
                per_story_rep[str(pick.story_id)] = per_story_rep.get(str(pick.story_id), 0) + 1
                kept_by_type_story.add((ttype, str(pick.story_id)))
                new_dict = {**pick.to_dict(), "_df_idx": pick.name, "target_type": ttype}
                new_dict.pop("real_len", None)
                chosen[idx_c] = new_dict
                caliper_replacements.append({
                    "target_type": ttype,
                    "old_story_id": old_pair[0],
                    "old_turn_index": old_pair[1],
                    "new_story_id": new_pair[0],
                    "new_turn_index": new_pair[1],
                })

    for c in chosen:
        c.pop("_df_idx", None)

    out = pd.DataFrame(chosen)
    out = out.sort_values(["target_type", "story_id", "turn_index"]).reset_index(drop=True)
    out.insert(0, "target_id", [f"T{i:03d}" for i in range(len(out))])
    out.attrs["boundary_drops"] = boundary_drops
    out.attrs["seam_qc_drops"] = len(seam_rejected)
    out.attrs["caliper_replacements"] = len(caliper_replacements)

    out = assign_generator_slots(out, cfg)

    # What readers see.
    windows = []
    for _, r in out.iterrows():
        st = turns[turns.story_id == r.story_id]
        windows.append(prefix_texts(st, r.turn_index, tcfg["window_turns"]))
    out["window_text"] = [w["window"] for w in windows]
    out["preceding_text"] = [w["preceding"] for w in windows]
    out["full_prefix_text"] = [w["full"] for w in windows]
    out["seam_window_text"] = [w["seam_window"] for w in windows]
    out["window_start_index"] = [w["window_start_index"] for w in windows]
    return out


def assign_generator_slots(targets: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """
    Assign the three non-author generator models (gen_main, gen_sec1, gen_sec2) per target:
      - B:    the 3 models that did not write the turn.
      - A_HA: the 3 models other than the one the human wrote with.
      - A_HH: 3 of the 4 models, rotating which one is left out.
    """
    out = targets.copy()
    curated = cfg.get("targets", {}).get("curated_targets")
    if curated:
        out = out[out.target_id.isin(curated.keys())].reset_index(drop=True)
        out["gen_main"] = out.target_id.map(curated).astype(str)
        out["gen_llm_type"] = out["gen_main"]
        return out

    models = [str(m) for m in cfg["targets"]["type_a_models"]]
    for col in ("gen_main", "gen_sec1", "gen_sec2", "gen_llm_type"):
        out[col] = None
    for ttype, grp in out.groupby("target_type"):
        for k, (i, r) in enumerate(grp.sort_values(["story_id", "turn_index"]).iterrows()):
            if ttype in ("B", "A_HA"):
                others = [m for m in models if m != str(r.llm_type)]
                slots = [others[(k + j) % len(others)] for j in range(3)]
                out.loc[i, "gen_llm_type"] = str(r.llm_type)
            else:
                # A_HH: leave out one of the 4 models in rotation
                omitted = k % len(models)
                others = [m for j, m in enumerate(models) if j != omitted]
                slots = [others[(k + j) % len(others)] for j in range(3)]
                out.loc[i, "gen_llm_type"] = slots[0]
            out.loc[i, ["gen_main", "gen_sec1", "gen_sec2"]] = slots
    return out


def refresh_windows(targets: pd.DataFrame, turns: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Recompute what readers see after the display text of turns changed."""
    out = targets.copy()
    by_story = {sid: st for sid, st in turns.groupby("story_id")}
    disp = turns.set_index(["story_id", "turn_index"]).text_display
    w = [prefix_texts(by_story[r.story_id], r.turn_index, cfg["targets"]["window_turns"]) for _, r in out.iterrows()]
    out["window_text"] = [x["window"] for x in w]
    out["preceding_text"] = [x["preceding"] for x in w]
    out["full_prefix_text"] = [x["full"] for x in w]
    out["seam_window_text"] = [x["seam_window"] for x in w]
    out["text_display"] = [disp.loc[(r.story_id, r.turn_index)] for _, r in out.iterrows()]
    return out
