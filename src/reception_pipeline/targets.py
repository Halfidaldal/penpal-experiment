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
from typing import Dict, List

import pandas as pd

from .live import BASELINE_TEXT


def prefix_texts(story_turns: pd.DataFrame, target_index: int, window_turns: int) -> Dict[str, str]:
    """Display window (last N turns, plain prose) and the full prefix as the book showed it."""
    prior = story_turns[story_turns.turn_index < target_index].sort_values("turn_index")
    texts = [" ".join(str(t).split()) for t in prior.text_display]
    window = " ".join(texts[-window_turns:])
    full = " ".join([BASELINE_TEXT] + texts)
    return {"window": window, "full": full,
            "window_start_index": int(prior.turn_index.iloc[-window_turns:].min()) if len(prior) else None}


def select_targets(turns: pd.DataFrame, stories: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    tcfg = cfg["targets"]
    rng = random.Random(tcfg["seed"])
    eligible_ids = set(stories[stories.eligible].story_id)
    t = turns[turns.story_id.isin(eligible_ids)
              & turns.turn_index.between(tcfg["turn_min"], tcfg["turn_max"])
              & turns.text_display.fillna("").str.strip().ne("")
              & ~turns.resimulated].copy()

    per_story: Dict[str, int] = {}
    used_turns: set = set()
    chosen: List[Dict] = []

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
                chosen.append({**row.to_dict(), "target_type": ttype})
                got += 1
        return got

    # Type B first (stratified by model, the scarcest constraint), then A_HA, then A_HH.
    ha_ai = t[(t.platform == "ha") & (t.author_type == "ai")]
    models = sorted(ha_ai.llm_type.unique())
    per_model = tcfg["n_type_b"] // len(models)
    for lt in models:
        take(ha_ai[ha_ai.llm_type == lt], per_model, "B")
    take(t[(t.platform == "ha") & (t.author_type == "human")], tcfg["n_type_a_ha"], "A_HA")
    take(t[t.platform == "hh"], tcfg["n_type_a_hh"], "A_HH")

    out = pd.DataFrame(chosen)
    out = out.sort_values(["target_type", "story_id", "turn_index"]).reset_index(drop=True)
    out.insert(0, "target_id", [f"T{i:03d}" for i in range(len(out))])

    # Type A counterfactual model: balanced over type_a_models within each type, seeded.
    for ttype in ("A_HH", "A_HA"):
        idx = out.index[out.target_type == ttype].tolist()
        models_cycle = [tcfg["type_a_models"][i % len(tcfg["type_a_models"])] for i in range(len(idx))]
        rng.shuffle(models_cycle)
        out.loc[idx, "gen_llm_type"] = models_cycle
    b = out.target_type == "B"
    out.loc[b, "gen_llm_type"] = out.loc[b, "llm_type"]

    curated = tcfg.get("curated_targets")
    if curated:
        out = out[out.target_id.isin(curated.keys())].reset_index(drop=True)
        out["gen_main"] = out.target_id.map(curated).astype(str)
        out["gen_llm_type"] = out["gen_main"]
    else:
        out["gen_main"] = out["gen_llm_type"]

    # What readers see.
    windows = []
    for _, r in out.iterrows():
        st = turns[turns.story_id == r.story_id]
        windows.append(prefix_texts(st, r.turn_index, tcfg["window_turns"]))
    out["window_text"] = [w["window"] for w in windows]
    out["full_prefix_text"] = [w["full"] for w in windows]
    out["window_start_index"] = [w["window_start_index"] for w in windows]
    return out


def assign_generator_slots(targets: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """
    Assign generator slots. In single-slot binary mode with curated targets,
    ensures gen_main matches the configured mapping.
    """
    out = targets.copy()
    curated = cfg.get("targets", {}).get("curated_targets")
    if curated:
        out["gen_main"] = out.target_id.map(curated).astype(str)
        out["gen_llm_type"] = out["gen_main"]
        return out

    models = [str(m) for m in cfg["targets"]["type_a_models"]]
    for col in ("gen_main", "gen_sec1", "gen_sec2"):
        out[col] = None
    for ttype, grp in out.groupby("target_type"):
        for k, (i, r) in enumerate(grp.sort_values(["story_id", "turn_index"]).iterrows()):
            if ttype == "B":
                others = [m for m in models if m != str(r.llm_type)]
                main = others[k % len(others)]
            else:
                main = str(r.gen_llm_type)
                others = [m for m in models if m != main]
            rest = [m for m in others if m != main]
            if len(rest) > 2:  # Type A: drop one of the three, rotating
                rest = [m for j, m in enumerate(rest) if j != k % len(rest)]
            out.loc[i, ["gen_main", "gen_sec1", "gen_sec2"]] = [main, rest[0], rest[1]]
    return out


def refresh_windows(targets: pd.DataFrame, turns: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Recompute what readers see after the display text of turns changed."""
    out = targets.copy()
    by_story = {sid: st for sid, st in turns.groupby("story_id")}
    disp = turns.set_index(["story_id", "turn_index"]).text_display
    w = [prefix_texts(by_story[r.story_id], r.turn_index, cfg["targets"]["window_turns"]) for _, r in out.iterrows()]
    out["window_text"] = [x["window"] for x in w]
    out["full_prefix_text"] = [x["full"] for x in w]
    out["text_display"] = [disp.loc[(r.story_id, r.turn_index)] for _, r in out.iterrows()]
    return out
