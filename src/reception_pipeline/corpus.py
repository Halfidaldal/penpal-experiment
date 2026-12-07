"""
A1: one table of round-1 turns in story order, with
- text_raw: what the model / partner actually saw (Firestore),
- text_display: what readers see (spell-corrected human turns from the
  EMNLP pipeline; AI turns raw),
- live_user: for HA human turns, the exact `user` string the client sent
  (the first user turn carries the "This is the story of\\n\\n" baseline),
plus a story table with eligibility and exclusion reasons.

turn_index counts turns across both authors, 1-based. In AI-starter HA
stories the bare baseline the auto-start sent is not a turn.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .live import BASELINE_TEXT

OPENAI_CONV = re.compile(r"^conv_[0-9a-f]{40,}$")
PROVIDER_ERROR_RE = re.compile(
    r"Network error while generating a response|adapter:\s*no text returned from provider",
    re.I,
)


def _strip_baseline(text: str) -> str:
    if not isinstance(text, str):
        return text
    for prefix in (f"{BASELINE_TEXT}\n\n", f"{BASELINE_TEXT} ", BASELINE_TEXT):
        if text.startswith(prefix):
            return text[len(prefix):].lstrip()
    return text


def _qc_flagged(emnlp: Path) -> Dict[str, set]:
    out: Dict[str, set] = {}
    for cond in ("human-ai", "human-human"):
        f = emnlp / cond / "interim/text_quality_qc_flagged_rows.csv"
        if f.exists():
            df = pd.read_csv(f)
            out[cond] = set(df.conversation_id.astype(str))
    return out


def build_ha(cfg: Dict, emnlp: Path, raw: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ccfg = cfg["corpus"]
    csv = pd.read_csv(emnlp / "human-ai/interim/interaction_level_stories_filtered.csv")
    fs = pd.read_json(raw / f"{cfg['firestore']['collections']['ha_turns']}.jsonl", lines=True)
    fs = fs[fs.anchor_conversation_id.isin(set(csv.conversation_id))]
    flagged = _qc_flagged(emnlp).get("human-ai", set())

    m = csv.merge(
        fs[["anchor_conversation_id", "interaction_count", "user", "ai", "llm_type", "resimulated",
            "provider_conversation_id"]],
        left_on=["conversation_id", "interaction_count"],
        right_on=["anchor_conversation_id", "interaction_count"],
        how="left", suffixes=("", "_fs"),
    ).sort_values(["conversation_id", "interaction_count"])

    turns: List[Dict] = []
    stories: List[Dict] = []
    for cid, g in m.groupby("conversation_id", sort=False):
        g = g.reset_index(drop=True)
        starter = "ai" if g.starter.iloc[0] == "author_2" else "user"
        llm_type = str(int(g.llm_type.iloc[0]))
        start = pd.to_datetime(g.timestamp, utc=True, format="mixed").min()
        reasons = []
        if start < pd.Timestamp(ccfg["ha_min_story_start_utc"]):
            reasons.append("before_final_model_config")
        ai_words = g.author_2.dropna().str.split().str.len()
        if (ai_words > ccfg["ha_max_ai_turn_words"]).any():
            reasons.append("ai_turn_over_word_cap")
        if ccfg["drop_llm_type_conversation_mismatch"] and llm_type != "1" and OPENAI_CONV.match(cid):
            reasons.append("llm_type_conversation_mismatch")
        if cid in flagged:
            reasons.append("text_qc_flagged")
        if g.user.isna().all():
            reasons.append("no_firestore_rows")
        if (
            g.ai.dropna().astype(str).str.contains(PROVIDER_ERROR_RE).any()
            or g.user.dropna().astype(str).str.contains(PROVIDER_ERROR_RE).any()
        ):
            reasons.append("provider_error_turn")

        idx = 0
        for _, r in g.iterrows():
            k = int(r.interaction_count)
            user_live = r.user if isinstance(r.user, str) else None
            is_bare_baseline = starter == "ai" and k == 1
            if user_live is not None and not is_bare_baseline:
                idx += 1
                turns.append(dict(
                    story_id=cid, platform="ha", turn_index=idx, interaction_count=k,
                    author_type="human", seat="human",
                    text_raw=_strip_baseline(user_live), live_user=user_live,
                    text_display=r.author_1 if isinstance(r.author_1, str) else _strip_baseline(user_live),
                    llm_type=llm_type, resimulated=bool(r.resimulated == 1),
                ))
            if isinstance(r.ai, str) and r.ai.strip():
                idx += 1
                turns.append(dict(
                    story_id=cid, platform="ha", turn_index=idx, interaction_count=k,
                    author_type="ai", seat="ai",
                    text_raw=r.ai, live_user=user_live,
                    # The opening AI turn sometimes echoes the baseline; the book
                    # already prints the baseline, so readers never saw it twice.
                    text_display=_strip_baseline(r.ai) if idx == 1 else r.ai,
                    llm_type=llm_type, resimulated=bool(r.resimulated == 1),
                ))
        stories.append(dict(
            story_id=cid, platform="ha", starter=starter, llm_type=llm_type,
            model_id=cfg["models"][llm_type]["id"], story_start_utc=start.isoformat(),
            provider_conversation_id=g.provider_conversation_id.dropna().iloc[0] if g.provider_conversation_id.notna().any() else None,
            n_turns=idx, eligible=not reasons, exclusion_reasons=";".join(reasons),
        ))
    return pd.DataFrame(turns), pd.DataFrame(stories)


def build_hh(cfg: Dict, emnlp: Path, raw: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    csv = pd.read_csv(emnlp / "human-human/interim/interaction_level_stories_filtered.csv")
    fs_path = raw / f"{cfg['firestore']['collections']['hh_sessions']}__turns.jsonl"
    fs = pd.read_json(fs_path, lines=True) if fs_path.exists() else pd.DataFrame(columns=["session_id", "text"])
    flagged = _qc_flagged(emnlp).get("human-human", set())

    turns: List[Dict] = []
    stories: List[Dict] = []
    raw_mismatch = 0
    for cid, g in csv.sort_values(["conversation_id", "interaction_count"]).groupby("conversation_id", sort=False):
        g = g.reset_index(drop=True)
        starter_slot = g.starter.iloc[0]
        fs_texts = set(fs[fs.session_id == cid].text.astype(str)) if len(fs) else set()
        idx = 0
        for _, r in g.iterrows():
            # In EMNLP interaction_level_stories_filtered:
            # author_1_raw is always Turn 1 of the exchange (written by respondent_id_u1).
            # author_2_raw is always Turn 2 of the exchange (written by respondent_id_u2).
            # When starter == 'author_2', randomize_author_assignment swapped the display
            # text columns (author_2 holds Turn 1 display text, author_1 holds Turn 2).
            disp1 = r.author_2 if starter_slot == "author_2" else r.author_1
            disp2 = r.author_1 if starter_slot == "author_2" else r.author_2
            exchanges = [
                ("author_1", r.author_1_raw, disp1, r.respondent_id_u1),
                ("author_2", r.author_2_raw, disp2, r.respondent_id_u2),
            ]
            for seat, raw_text, disp_text, resp_id in exchanges:
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                if fs_texts and raw_text not in fs_texts:
                    raw_mismatch += 1
                idx += 1
                turns.append(dict(
                    story_id=cid, platform="hh", turn_index=idx, interaction_count=int(r.interaction_count),
                    author_type="human", seat=seat,
                    respondent_id=resp_id,
                    text_raw=raw_text, live_user=None,
                    text_display=disp_text if isinstance(disp_text, str) else raw_text,
                    llm_type=None, resimulated=False,
                ))
        reasons = ["text_qc_flagged"] if cid in flagged else []
        stories.append(dict(
            story_id=cid, platform="hh", starter=starter_slot, llm_type=None, model_id=None,
            story_start_utc=pd.to_datetime(g.timestamp, utc=True, format="mixed").min().isoformat(),
            provider_conversation_id=None, n_turns=idx, eligible=not reasons,
            exclusion_reasons=";".join(reasons),
        ))
    s = pd.DataFrame(stories)
    s.attrs["raw_mismatch_vs_firestore"] = raw_mismatch
    return pd.DataFrame(turns), s


def build_corpus(cfg: Dict, emnlp: Path, raw: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    ha_t, ha_s = build_ha(cfg, emnlp, raw)
    hh_t, hh_s = build_hh(cfg, emnlp, raw)
    turns = pd.concat([ha_t, hh_t], ignore_index=True)
    stories = pd.concat([ha_s, hh_s], ignore_index=True)
    report = {
        "stories": stories.groupby("platform").size().to_dict(),
        "eligible": stories[stories.eligible].groupby("platform").size().to_dict(),
        "exclusions": stories[~stories.eligible].exclusion_reasons.value_counts().to_dict(),
        "hh_raw_text_not_found_in_firestore": int(hh_s.attrs.get("raw_mismatch_vs_firestore", 0)),
        "turns_per_story": turns.groupby("story_id").size().value_counts().to_dict(),
    }
    return turns, stories, report
