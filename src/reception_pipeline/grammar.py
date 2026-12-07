"""
Spelling and grammar correction of human turns, for display in the reception
task (v2+). Readers should judge content, not typos, so every human passage
(prefix turns, real human continuations, human decoys) is corrected once
here, with the preceding story as context.

The LLM may fix spelling, grammar and punctuation only. Everything else is
kept, and enforced after the call:
  - first-letter case is restored, so a turn that continues the previous
    sentence stays a continuation and a turn that starts a sentence keeps its
    capital (exception: the pronoun "I");
  - no terminal punctuation is added where the original had none (turns are
    cut by whole words mid-sentence in the app);
  - large rewrites are rejected: if the word-level similarity falls below
    `min_similarity` or the word count changes by more than
    `max_word_delta`, the EMNLP spell-corrected text is kept instead and the
    turn is flagged for review.

The source is the raw text the partner saw (text_raw), not the EMNLP
gpt-4o-mini spelling pass, which had no context and fixed spelling only.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

SYSTEM_PROMPT = """You are a careful copy editor for short passages from a collaboratively written story.

Correct ONLY spelling, grammar and punctuation errors in the PASSAGE. Rules:
1. Keep every word that is not an error. Do not rephrase, reorder, shorten, expand, or change style, tone, tense, person, names, slang, or content.
2. The PASSAGE continues the CONTEXT. Do not edit or repeat the CONTEXT. If the passage continues a sentence from the context (for example it starts with a lowercase word), keep it lowercase and keep it a continuation. If it starts a new sentence, keep the capital letter.
3. The passage may stop in the middle of a sentence. Do not finish the sentence and do not add a full stop or other punctuation at the end.
4. Do not add or remove sentences.
5. Fix clear errors only. Keep the writer's spelling variety (British or American), acceptable hyphenation, and word choice. Do not add optional commas or other stylistic punctuation.
6. If there is nothing to correct, return the passage exactly as it is.

Return JSON only: {"corrected": "<the corrected passage>"}"""

TERMINAL = ".!?…,;:"


def _words(s: str) -> List[str]:
    return s.split()


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _words(a), _words(b)).ratio()


def enforce(original: str, corrected: str, cfg: Dict) -> Dict[str, object]:
    """Apply the preservation rules to one LLM correction."""
    o = " ".join(str(original).split())
    c = " ".join(str(corrected or "").split())
    notes: List[str] = []
    if not c:
        return {"text": o, "status": "empty_response", "notes": ["empty"]}

    # 1. First-letter case follows the original (except the pronoun I).
    mo, mc = re.search(r"[A-Za-zÆØÅæøå]", o), re.search(r"[A-Za-zÆØÅæøå]", c)
    if mo and mc:
        first_word = re.match(r"\W*([A-Za-z']+)", c)
        is_pronoun_i = bool(first_word and first_word.group(1).lower() in {"i", "i'm", "i've", "i'd", "i'll"})
        if o[mo.start()].islower() and c[mc.start()].isupper() and not is_pronoun_i:
            c = c[:mc.start()] + c[mc.start()].lower() + c[mc.start() + 1:]
            notes.append("restored_lowercase_start")
        elif o[mo.start()].isupper() and c[mc.start()].islower():
            c = c[:mc.start()] + c[mc.start()].upper() + c[mc.start() + 1:]
            notes.append("restored_capital_start")

    # 2. No terminal punctuation added where there was none.
    quotes = "\"'”’"
    if o and o[-1] not in TERMINAL and c:
        if o[-1] not in quotes and re.search(r"[.!?…,;:]+\s*[\"'”’]*$", c):
            c = re.sub(r"[.!?…,;:]+\s*[\"'”’]*$", "", c).rstrip()
            notes.append("removed_added_terminal_punct")
        elif c[-1] in TERMINAL:
            c = c.rstrip(TERMINAL).rstrip()
            notes.append("removed_added_terminal_punct")

    # 3. Reject rewrites.
    sim = _similarity(o, c)
    dw = abs(len(_words(c)) - len(_words(o)))
    if sim < cfg["min_similarity"] or dw > cfg["max_word_delta"]:
        return {"text": None, "status": "rejected_rewrite", "similarity": sim, "word_delta": dw, "notes": notes}
    status = "unchanged" if c == o else "corrected"
    return {"text": c, "status": status, "similarity": sim, "word_delta": dw, "notes": notes}


class Corrector:
    def __init__(self, cfg: Dict):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(api_key=os.environ[cfg["env_key"]])

    def __call__(self, context: str, passage: str) -> str:
        user = f"CONTEXT (do not edit or return):\n{context or '(start of the story)'}\n\nPASSAGE:\n{passage}"
        for attempt in range(5):
            try:
                r = self.client.chat.completions.create(
                    model=self.cfg["model"], temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                )
                return json.loads(r.choices[0].message.content)["corrected"]
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(2 * (2 ** attempt))
        return passage


def _fallback_emnlp(raw: str, emnlp: str, gcfg: Dict) -> str:
    """Apply case and terminal-punctuation preservation to the EMNLP fallback text."""
    res = enforce(raw, emnlp, {**gcfg, "min_similarity": 0.0, "max_word_delta": 999})
    return str(res["text"]) if res["text"] is not None else " ".join(str(emnlp).split())


def correct_human_turns(turns: pd.DataFrame, cfg: Dict, checkpoint: Path, workers: int = 8,
                        corrector: Optional[Corrector] = None) -> pd.DataFrame:
    """
    Correct every human turn (in story order, context = the corrected story so
    far). Resumable: results are stored in `checkpoint` as JSONL.
    Matches existing checkpoint records by (story_id, norm_raw) so turn-index
    reordering in HH stories never misaligns text_display.
    Returns one row per human turn with original, LLM output and final text.
    """
    gcfg = cfg["grammar_fix"]
    by_raw: Dict[tuple, Dict] = {}
    if checkpoint.exists():
        for line in open(checkpoint):
            try:
                r = json.loads(line)
                raw_norm = " ".join(str(r.get("original", "")).split())
                by_raw[(r["story_id"], raw_norm)] = r
            except json.JSONDecodeError:
                continue

    done: Dict[tuple, Dict] = {}
    jobs = []
    dirty_checkpoint = False
    for sid, st in turns.sort_values(["story_id", "turn_index"]).groupby("story_id", sort=False):
        shown: List[str] = []
        for _, t in st.iterrows():
            if t.author_type == "human":
                idx = int(t.turn_index)
                raw = str(t.text_raw)
                emnlp = str(t.text_display)
                raw_norm = " ".join(raw.split())
                existing = by_raw.get((sid, raw_norm))
                if existing is not None:
                    llm_out = existing.get("llm")
                    res = enforce(raw, llm_out, gcfg) if llm_out else {
                        "text": None, "status": existing.get("status", "rejected_rewrite"), "notes": []
                    }
                    final = res["text"] if res["text"] is not None else _fallback_emnlp(raw, emnlp, gcfg)
                    rec = {
                        "story_id": sid,
                        "turn_index": idx,
                        "original": raw,
                        "emnlp": emnlp,
                        "llm": llm_out,
                        "final": final,
                        "status": res["status"],
                        "similarity": res.get("similarity", existing.get("similarity")),
                        "word_delta": res.get("word_delta", existing.get("word_delta")),
                        "notes": ";".join(res.get("notes", [])),
                    }
                    if existing.get("turn_index") != idx or existing.get("final") != final:
                        dirty_checkpoint = True
                    done[(sid, idx)] = rec
                else:
                    ctx = " ".join(" ".join(shown).split())[-gcfg["context_chars"]:]
                    jobs.append((sid, idx, ctx, raw, emnlp))
            shown.append(str(t.text_display))

    if dirty_checkpoint and not jobs:
        with open(checkpoint, "w") as f:
            for rec in done.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if not jobs:
        return pd.DataFrame(done.values())

    corrector = corrector or Corrector(gcfg)
    lock = threading.Lock()
    with open(checkpoint, "a") as f:
        def work(job):
            sid, idx, ctx, raw, emnlp = job
            try:
                out = corrector(ctx, raw)
                res = enforce(raw, out, gcfg)
            except Exception as e:  # noqa: BLE001  (e.g. malformed JSON after retries)
                out = None
                res = {"text": None, "status": "llm_error", "notes": [type(e).__name__]}
            final = res["text"] if res["text"] is not None else _fallback_emnlp(raw, emnlp, gcfg)
            rec = {"story_id": sid, "turn_index": idx, "original": raw, "emnlp": emnlp, "llm": out,
                   "final": final, "status": res["status"], "similarity": res.get("similarity"),
                   "word_delta": res.get("word_delta"), "notes": ";".join(res.get("notes", []))}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            return rec

        from tqdm import tqdm
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, j) for j in jobs]
            for fut in tqdm(as_completed(futs), total=len(futs), initial=0, unit="turn",
                            desc=f"grammar ({len(done)} already done)"):
                r = fut.result()
                done[(r["story_id"], r["turn_index"])] = r
    return pd.DataFrame(done.values())
