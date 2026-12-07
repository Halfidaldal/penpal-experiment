"""
A8: build the participant lists.

A list = 1 practice block + `blocks_per_list` blocks. A block is one target's
prefix with two trials:
  main       real turn vs one sample (binary; set_size 2). The code still
             supports size-4 sets when size2_per_list < blocks_per_list.
  secondary  two other samples from the same pool (AI-AI within source), or
             in `decoy_blocks_per_list` blocks a decoy pair instead
             (a real turn from another story + one of the target's samples)

Balancing, per type pool: every target appears equally often (+/-1). Within a list
no story appears twice. Order is not fixed here; the app shuffles block
order, trial order and option positions from a per-session seed.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd

TYPES = ("A_HH", "A_HA", "B")


def _size2_quotas(cfg: Dict, list_idx: int) -> Dict[str, int]:
    """Per-type size-2 counts for one list; rotates so each type is half size-2 over lists."""
    l = cfg["lists"]
    k = {"A_HH": l["type_a_hh_per_list"], "A_HA": l["type_a_ha_per_list"], "B": l["type_b_per_list"]}
    if l["size2_per_list"] >= sum(k.values()):  # binary-only design: every main trial is a pair
        return dict(k)
    base = {t: k[t] // 2 for t in TYPES}
    odd = [t for t in TYPES if k[t] % 2]
    extra = l["size2_per_list"] - sum(base.values())
    # Give the odd-sized types' extra size-2 slot in rotation.
    for j in range(extra):
        base[odd[(list_idx + j) % len(odd)]] += 1
    return base


def _occurrences(target_ids: List[str], n_slots: int, n_size2: int, rng: random.Random) -> List[Tuple[str, int]]:
    """Multiset of (target, set_size) with equal coverage and equal size split (+/-1)."""
    p = len(target_ids)
    counts = {t: n_slots // p for t in target_ids}
    for t in rng.sample(target_ids, n_slots % p):
        counts[t] += 1
    if n_size2 >= n_slots:  # binary-only design: every occurrence is a pair
        return [(t, 2) for t in target_ids for _ in range(counts[t])]
    occ: List[Tuple[str, int]] = []
    s2_left = n_size2
    # Half of each target's occurrences at size 2; odd remainders assigned to hit the quota exactly.
    halves = {t: counts[t] // 2 for t in target_ids}
    s2_left -= sum(halves.values())
    odd_targets = [t for t in target_ids if counts[t] % 2]
    rng.shuffle(odd_targets)
    extra_s2 = set(odd_targets[:max(0, s2_left)])
    for t in target_ids:
        n2 = halves[t] + (1 if t in extra_s2 else 0)
        occ += [(t, 2)] * n2 + [(t, 4)] * (counts[t] - n2)
    return occ


def build_lists(sets_df: pd.DataFrame, cfg: Dict, target_codes: Dict[str, str]) -> Tuple[List[Dict], Dict]:
    l = cfg["lists"]
    k = {"A_HH": l["type_a_hh_per_list"], "A_HA": l["type_a_ha_per_list"], "B": l["type_b_per_list"]}
    story = dict(zip(sets_df.target_id, sets_df.story_id))
    has_decoy = dict(zip(sets_df.target_id, sets_df.decoy_stim.notna()))
    pools = {t: sorted(sets_df[sets_df.target_type == t].target_id) for t in TYPES}
    quotas = [_size2_quotas(cfg, i) for i in range(l["n_lists"])]

    for restart in range(l["max_restarts"]):
        rng = random.Random(l["seed"] * 1000 + restart)
        remaining = {}
        for t in TYPES:
            total_s2 = sum(q[t] for q in quotas)
            remaining[t] = Counter(_occurrences(pools[t], l["n_lists"] * k[t], total_s2, rng))
        lists: List[List[Tuple[str, int]]] = []
        ok = True
        for i in range(l["n_lists"]):
            used_stories: set = set()
            blocks: List[Tuple[str, int]] = []
            for t in TYPES:
                for size, need in ((2, quotas[i][t]), (4, k[t] - quotas[i][t])):
                    for _ in range(need):
                        cands = [(tid, n) for (tid, s), n in remaining[t].items()
                                 if s == size and n > 0 and story[tid] not in used_stories]
                        if not cands:
                            ok = False
                            break
                        top = max(n for _, n in cands)
                        tid = rng.choice([c for c, n in cands if n == top])
                        remaining[t][(tid, size)] -= 1
                        used_stories.add(story[tid])
                        blocks.append((tid, size))
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
            lists.append(blocks)
        if ok:
            break
    else:
        raise RuntimeError("could not satisfy list constraints; relax them or add targets")

    # Decoy blocks, alternative pool rotation, and repeat block designation.
    decoy_uses: Counter = Counter()
    alt_occ: Counter = Counter()
    repeat_uses: Counter = Counter()
    ttype_by_id = dict(zip(sets_df.target_id, sets_df.target_type))
    pool_samples: Dict[str, List[str]] = {}
    if "main_samples" in sets_df.columns:
        for _, row in sets_df.iterrows():
            ms = row.main_samples
            pool_samples[row.target_id] = list(ms) if ms is not None else []

    out = []
    for i, blocks in enumerate(lists):
        eligible = [tid for tid, _ in blocks if has_decoy.get(tid, False)]
        rng.shuffle(eligible)
        eligible.sort(key=lambda tid: decoy_uses[tid])
        decoy_set = set(eligible[: l["decoy_blocks_per_list"]])
        for tid in decoy_set:
            decoy_uses[tid] += 1

        # Designate 2 repeat targets per list (v1.3): 1 A_HH and 1 A_HA (both from Type A)
        a_hh_cands = [tid for tid, _ in blocks if ttype_by_id[tid] == "A_HH"]
        a_ha_cands = [tid for tid, _ in blocks if ttype_by_id[tid] == "A_HA"]
        rng.shuffle(a_hh_cands)
        rng.shuffle(a_ha_cands)
        a_hh_cands.sort(key=lambda tid: repeat_uses[tid])
        a_ha_cands.sort(key=lambda tid: repeat_uses[tid])
        repeat_tids: List[str] = []
        if l.get("repeats_per_list", 2) >= 2 and a_hh_cands and a_ha_cands:
            repeat_tids = [a_hh_cands[0], a_ha_cands[0]]
            for rtid in repeat_tids:
                repeat_uses[rtid] += 1
        repeat_set = set(repeat_tids)

        block_specs = []
        for tid, size in blocks:
            samples_for_t = pool_samples.get(tid, [])
            alt_id = samples_for_t[alt_occ[tid] % len(samples_for_t)] if samples_for_t else None
            alt_occ[tid] += 1
            bspec = {
                "target_id": tid,
                "set_size": size,
                "decoy": tid in decoy_set,
                "repeat": tid in repeat_set,
            }
            if alt_id is not None:
                bspec["alt_stim_id"] = alt_id
            block_specs.append(bspec)

        out.append({
            "list_id": i,
            "blocks": block_specs,
            "repeat_target_ids": repeat_tids,
            "repeat_block_ids": [target_codes[rtid] for rtid in repeat_tids],
        })

    views = Counter(b["target_id"] for L in out for b in L["blocks"])
    size2 = Counter(b["target_id"] for L in out for b in L["blocks"] if b["set_size"] == 2)
    alt_counts = Counter(b.get("alt_stim_id") for L in out for b in L["blocks"] if b.get("alt_stim_id"))
    report = {
        "restarts_used": restart,
        "views_per_target": {t: dict(Counter(views[x] for x in pools[t])) for t in TYPES},
        "repeats_per_target": {t: dict(Counter(repeat_uses[x] for x in pools[t])) for t in TYPES},
        "unique_pairs_used": len(alt_counts),
        "max_size_imbalance": max(abs(2 * size2[x] - views[x]) for x in views),
        "decoy_uses_per_target": dict(Counter(decoy_uses[x] for x in views)),
        "lists_with_repeated_story": sum(
            len({story[b["target_id"]] for b in L["blocks"]}) < len(L["blocks"]) for L in out),
        "size2_per_list": dict(Counter(sum(b["set_size"] == 2 for b in L["blocks"]) for L in out)),
    }
    return out, report


def client_list(list_spec: Dict, sets_df: pd.DataFrame, targets: pd.DataFrame, stims: pd.DataFrame,
                target_codes: Dict[str, str], practice: Dict, version: str) -> Dict:
    """The browser-facing JSON: ids, display text and block structure only."""
    text = dict(zip(stims.stim_id, stims.text_norm))
    sets_by = sets_df.set_index("target_id")
    tg_by = targets.set_index("target_id")
    blocks = []
    for b in list_spec["blocks"]:
        s = sets_by.loc[b["target_id"]]
        tg = tg_by.loc[b["target_id"]]
        code = target_codes[b["target_id"]]
        if b["set_size"] == 2 and b.get("alt_stim_id"):
            main_ids = [s.real_stim, b["alt_stim_id"]]
        else:
            main_ids = [s.real_stim] + list(s.main_samples[: (1 if b["set_size"] == 2 else 3)])
        trials = [{"trial_id": f"{code}-m", "role": "main", "target_id": code,
                   "options": [{"stim_id": x, "text": text[x]} for x in main_ids]}]
        blocks.append({"block_id": code, "repeat": bool(b.get("repeat", False)),
                       "window": tg.window_text + " …",
                       "preceding": str(tg.get("preceding_text") or ""),
                       "full": tg.full_prefix_text + " …", "trials": trials})
    return {
        "schema": 2,
        "stimulus_version": version,
        "list_id": list_spec["list_id"],
        "repeat_block_ids": list_spec.get("repeat_block_ids", []),
        "practice": practice,
        "blocks": blocks,
    }
