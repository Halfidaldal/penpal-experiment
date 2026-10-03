"""
A4: resample counterfactual continuations.

Builds one request per target (exact payload, saved for inspection), then
draws `n_samples` samples per request. Every sample stores the raw output,
finish_reason, the model snapshot the API reports and the post-processed
text, appended to a JSONL checkpoint so a run can resume.

Transports (ported from penpal-coling src/cross_sim/providers.py, plus
finish_reason / raw output / resolved model):
  openai_conversation  fresh Conversation seeded with the history as items,
                       then responses.create(instructions, input) -- the
                       live OpenAIAdapter path. (Seeding with assistant
                       items was tested 2026-10-03; the API stores seeded
                       assistant content as input_text, live replies were
                       output_text.)
  chat_compat          stateless chat.completions with the full messages
                       array (live ClaudeAdapter / VLLMAdapter path).

Type B (real AI turn, HA): live.py reproduces the live call exactly.
Type A (real human turn): the AA simulation protocol from the seat's view.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from . import live


@dataclass
class Request:
    target_id: str
    target_type: str
    gen_llm_type: str
    model_id: str
    model_name: str
    transport: str
    system_prompt: str
    history: List[Dict[str, str]]          # for openai_conversation: seeded items
    user_input: str
    messages: Optional[List[Dict[str, str]]] = None  # for chat_compat: the full array sent
    notes: List[str] = field(default_factory=list)

    def payload_hash(self) -> str:
        body = json.dumps([self.model_name, self.transport, self.system_prompt, self.history,
                           self.user_input, self.messages], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Request construction
# --------------------------------------------------------------------------

def _ha_history_before(turns: pd.DataFrame, story: pd.Series, interaction_count: int) -> List[Dict[str, str]]:
    """Round-1 messages before interaction k, as the client built them."""
    st = turns[(turns.story_id == story.story_id)].sort_values("turn_index")
    hist: List[Dict[str, str]] = []
    if story.starter == "ai":
        hist.append({"role": "user", "content": live.BASELINE_TEXT})
    for _, t in st[st.interaction_count < interaction_count].iterrows():
        if t.author_type == "human":
            hist.append({"role": "user", "content": t.live_user})
        else:
            hist.append({"role": "assistant", "content": t.text_raw})
    return hist


def build_requests(targets: pd.DataFrame, turns: pd.DataFrame, stories: pd.DataFrame, cfg: Dict) -> List[Request]:
    gcfg = cfg["generation"]
    stories = stories.set_index("story_id", drop=False)
    reqs: List[Request] = []
    for _, tg in targets.iterrows():
        mcfg = cfg["models"][str(tg.gen_llm_type)]
        story = stories.loc[tg.story_id]
        notes: List[str] = []
        if mcfg.get("live_differs"):
            notes.append(mcfg["live_differs"])

        if tg.target_type == "B":
            k = int(tg.interaction_count)
            prior = _ha_history_before(turns, story, k)
            user_input = tg.live_user
            n = k - 1  # client numberOfInteractions before this turn
            system = live.live_system_prompt(n)
            if mcfg["transport"] == "chat_compat":
                messages = live.live_compat_messages(prior, user_input, n, gcfg["char_limit"],
                                                     gcfg["replicate_duplicate_user_turn"])
                reqs.append(Request(tg.target_id, "B", str(tg.gen_llm_type), mcfg["id"], mcfg["model_name"],
                                    "chat_compat", system, prior, user_input, messages, notes))
            else:
                notes.append("seeded from Firestore text; live thread held raw (pre-echo-removal) outputs")
                reqs.append(Request(tg.target_id, "B", str(tg.gen_llm_type), mcfg["id"], mcfg["model_name"],
                                    "openai_conversation", system, prior, user_input, None, notes))
        else:
            st = turns[turns.story_id == tg.story_id].sort_values("turn_index")
            seq = [{"author": r.seat, "text": r.text_raw} for _, r in st.iterrows()]
            target_pos = int(st.index.get_loc(st[st.turn_index == tg.turn_index].index[0]))
            history, user_input, own_n = live.aa_seat_history(seq, tg.seat, target_pos)
            system = live.aa_system_prompt(own_n)
            if mcfg["transport"] == "chat_compat":
                messages = live.build_messages_for_compat(system, history, user_input, gcfg["char_limit"])
                reqs.append(Request(tg.target_id, tg.target_type, str(tg.gen_llm_type), mcfg["id"], mcfg["model_name"],
                                    "chat_compat", system, history, user_input, messages, notes))
            else:
                reqs.append(Request(tg.target_id, tg.target_type, str(tg.gen_llm_type), mcfg["id"], mcfg["model_name"],
                                    "openai_conversation", system, history, user_input, None, notes))
    return reqs


# --------------------------------------------------------------------------
# Calling the models
# --------------------------------------------------------------------------

class Caller:
    def __init__(self, cfg: Dict):
        from openai import OpenAI
        self.cfg = cfg
        self.clients: Dict[str, "OpenAI"] = {}
        for lt, m in cfg["models"].items():
            key = os.environ.get(m["env_key"])
            if not key:
                continue
            self.clients[lt] = OpenAI(api_key=key, base_url=m.get("base_url") or None)

    def available(self, llm_type: str) -> bool:
        return llm_type in self.clients

    def sample(self, req: Request) -> Dict:
        g = self.cfg["generation"]
        client = self.clients[req.gen_llm_type]
        if req.transport == "openai_conversation":
            items = [{"type": "message", "role": m["role"], "content": m["content"]} for m in req.history]
            conv = client.conversations.create(metadata={"topic": "reception-resample"}, items=items)
            try:
                r = client.responses.create(
                    model=req.model_name, conversation=conv.id, instructions=req.system_prompt,
                    input=req.user_input, temperature=g["temperature"], max_output_tokens=g["max_tokens"],
                )
            finally:
                try:
                    client.conversations.delete(conv.id)
                except Exception:  # noqa: BLE001 - cleanup only
                    pass
            raw = r.output_text or ""
            finish = r.status if r.status != "incomplete" else f"incomplete:{getattr(r.incomplete_details, 'reason', '')}"
            resolved = r.model
        else:
            r = client.chat.completions.create(
                model=req.model_name, messages=req.messages,
                temperature=g["temperature"], max_tokens=g["max_tokens"],
            )
            raw = (r.choices[0].message.content or "") if r.choices else ""
            finish = r.choices[0].finish_reason if r.choices else None
            resolved = getattr(r, "model", req.model_name)
        post = live.live_postprocess(raw, req.user_input, g["echo_cosine_threshold"])
        return {"raw_text": raw, "finish_reason": finish, "resolved_model": resolved, **post}


def _with_retry(fn, max_retries: int):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            transient = any(s in msg for s in ("429", "rate", "timeout", "overloaded", "503", "502", "500"))
            if not transient or attempt == max_retries - 1:
                raise
            time.sleep(2 * (2 ** attempt) + random.random())


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in open(path):
        rec = json.loads(line)
        if not rec.get("error"):
            keys.add((rec["target_id"], rec["sample_idx"]))
    return keys


def run(requests: Iterable[Request], cfg: Dict, out_path: Path, mock: bool = False) -> Dict[str, int]:
    """Draw n_samples per request, appending to out_path. mock=True fabricates text (pipeline tests only)."""
    by_type = cfg["generation"].get("n_samples_by_type", {})
    have = done_keys(out_path)
    caller = None if mock else Caller(cfg)
    stats = {"written": 0, "skipped_done": 0, "skipped_no_key": 0, "errors": 0}
    rng = random.Random(0)
    with open(out_path, "a") as f:
        for req in requests:
            n = by_type.get(req.target_type, cfg["generation"]["n_samples"])
            if caller is not None and not caller.available(req.gen_llm_type):
                stats["skipped_no_key"] += n
                continue
            for i in range(n):
                if (req.target_id, i) in have:
                    stats["skipped_done"] += 1
                    continue
                rec = {"target_id": req.target_id, "sample_idx": i, "model_id": req.model_id,
                       "transport": req.transport, "payload_hash": req.payload_hash(),
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mock": mock}
                try:
                    if mock:
                        # Length-realistic nonsense, only for exercising later steps.
                        filler = ("the night slowly turned toward morning while she listened to distant sea and "
                                  "wondered what came next as rain tapped against old window glass he smiled "
                                  "quietly before walking down narrow street lights flickered somewhere dog "
                                  "barked twice").split()
                        n_words = max(8, len(req.user_input.split()) + rng.randint(-5, 5))
                        raw = " ".join(rng.choice(filler) for _ in range(n_words))
                        rec.update({"raw_text": raw, "finish_reason": "mock", "resolved_model": "mock",
                                    **live.live_postprocess(raw, req.user_input)})
                    else:
                        rec.update(_with_retry(lambda: caller.sample(req), cfg["generation"]["max_retries"]))
                    stats["written"] += 1
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    stats["errors"] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    return stats
