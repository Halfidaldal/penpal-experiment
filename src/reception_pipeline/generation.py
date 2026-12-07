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
    slot: str = "main"                       # main | sec1 | sec2 (which option this model writes)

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


SLOTS = (("main", "gen_main"), ("sec1", "gen_sec1"), ("sec2", "gen_sec2"))


def _request_for(tg: pd.Series, model_key: str, slot: str, turns: pd.DataFrame, story: pd.Series, cfg: Dict) -> Request:
    """
    One request: target `tg` continued by model `model_key`.

    Type B (real AI turn, HA): the live HA call, reproduced exactly (prompt,
    pacing, history as the client built it, duplicate user turn for chat
    models), but with another model in the AI seat. Type A (real human turn):
    the AA simulation protocol from the seat's point of view.
    """
    gcfg = cfg["generation"]
    mcfg = cfg["models"][str(model_key)]
    notes: List[str] = [mcfg["live_differs"]] if mcfg.get("live_differs") else []
    if tg.target_type == "B":
        k = int(tg.interaction_count)
        prior = _ha_history_before(turns, story, k)
        user_input = tg.live_user
        system = live.live_system_prompt(k - 1)  # client numberOfInteractions before this turn
        if mcfg["transport"] == "chat_compat":
            messages = live.live_compat_messages(prior, user_input, k - 1, gcfg["char_limit"],
                                                 gcfg["replicate_duplicate_user_turn"])
            return Request(tg.target_id, "B", str(model_key), mcfg["id"], mcfg["model_name"], "chat_compat",
                           system, prior, user_input, messages, notes, slot)
        notes.append("seeded from Firestore text; live thread held raw (pre-echo-removal) outputs")
        return Request(tg.target_id, "B", str(model_key), mcfg["id"], mcfg["model_name"], "openai_conversation",
                       system, prior, user_input, None, notes, slot)

    st = turns[turns.story_id == tg.story_id].sort_values("turn_index")
    seq = [{"author": r.seat, "text": r.text_raw} for _, r in st.iterrows()]
    target_pos = int(st.index.get_loc(st[st.turn_index == tg.turn_index].index[0]))
    history, user_input, own_n = live.aa_seat_history(seq, tg.seat, target_pos)
    system = live.aa_system_prompt(own_n)
    if mcfg["transport"] == "chat_compat":
        messages = live.build_messages_for_compat(system, history, user_input, gcfg["char_limit"])
        return Request(tg.target_id, tg.target_type, str(model_key), mcfg["id"], mcfg["model_name"], "chat_compat",
                       system, history, user_input, messages, notes, slot)
    return Request(tg.target_id, tg.target_type, str(model_key), mcfg["id"], mcfg["model_name"], "openai_conversation",
                   system, history, user_input, None, notes, slot)


def build_requests(targets: pd.DataFrame, turns: pd.DataFrame, stories: pd.DataFrame, cfg: Dict) -> List[Request]:
    """Build requests across the three non-author generator slots per target."""
    stories = stories.set_index("story_id", drop=False)
    reqs: List[Request] = []
    for _, tg in targets.iterrows():
        story = stories.loc[tg.story_id]
        for slot, col in SLOTS:
            val = tg.get(col)
            if val is None or pd.isna(val):
                continue
            model_key = str(val)
            if tg.target_type in ("B", "A_HA") and model_key == str(tg.llm_type):
                raise ValueError(f"{tg.target_id}: slot {slot} uses the story's own model ({model_key})")
            reqs.append(_request_for(tg, model_key, slot, turns, story, cfg))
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
        mcfg = self.cfg["models"][req.gen_llm_type]
        client = self.clients[req.gen_llm_type]
        max_tok = mcfg.get("max_tokens", g["max_tokens"])
        if req.transport == "openai_conversation":
            items = [{"type": "message", "role": m["role"], "content": m["content"]} for m in req.history]
            conv = client.conversations.create(metadata={"topic": "reception-resample"}, items=items)
            extra = {"reasoning": {"effort": mcfg["reasoning_effort"]}} if mcfg.get("reasoning_effort") else {}
            try:
                r = client.responses.create(
                    model=req.model_name, conversation=conv.id, instructions=req.system_prompt,
                    input=req.user_input, temperature=g["temperature"], max_output_tokens=max_tok,
                    **extra,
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
            extra = {"extra_body": mcfg["extra_body"]} if mcfg.get("extra_body") else {}
            r = client.chat.completions.create(
                model=req.model_name, messages=req.messages,
                temperature=g["temperature"], max_tokens=max_tok,
                **extra,
            )
            raw = (r.choices[0].message.content or "") if r.choices else ""
            finish = r.choices[0].finish_reason if r.choices else None
            resolved = getattr(r, "model", req.model_name)
        post = live.live_postprocess(raw, req.user_input, g["echo_cosine_threshold"])
        return {"raw_text": raw, "finish_reason": finish, "resolved_model": resolved, **post}


# Transient failures worth retrying with backoff. "conversation with id" covers
# OpenAI occasionally answering 404 for a Conversation created a moment earlier.
TRANSIENT = ("429", "rate", "timeout", "timed out", "overloaded", "503", "502", "500",
             "connection", "conversation with id")


def _with_retry(fn, max_retries: int):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            transient = any(s in msg for s in TRANSIENT)
            if not transient or attempt == max_retries - 1:
                raise
            time.sleep(2 * (2 ** attempt) + random.random())


def repair_tail(path: Path) -> int:
    """
    Drop a half-written last line left by a killed run (no trailing newline),
    so the next append starts on a clean line. Returns bytes removed.
    """
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    path.write_bytes(data[:cut])
    return len(data) - cut


def read_checkpoint(path: Path) -> Dict[str, object]:
    """Completed (target_id, sample_idx) keys plus counts; unparseable lines are skipped."""
    done, errors, bad = set(), 0, 0
    if path.exists():
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if rec.get("error"):
                errors += 1
            else:
                done.add((rec["target_id"], rec["model_id"], rec["sample_idx"]))
    return {"done": done, "errors": errors, "bad_lines": bad}


def done_keys(path: Path) -> set:
    return read_checkpoint(path)["done"]


def planned(requests: List[Request], cfg: Dict) -> List[tuple]:
    """Every (request, sample_idx) the run should produce."""
    by_type = cfg["generation"].get("n_samples_by_type", {})
    return [(r, i) for r in requests for i in range(by_type.get(r.target_type, cfg["generation"]["n_samples"]))]


def status(requests: List[Request], cfg: Dict, out_path: Path) -> Dict[str, object]:
    """Progress of a (possibly running) generation, from the checkpoint alone."""
    ck = read_checkpoint(out_path)
    plan = planned(requests, cfg)
    by_model: Dict[str, List[int]] = {}
    for r, i in plan:
        d = by_model.setdefault(r.model_id, [0, 0])
        d[1] += 1
        d[0] += (r.target_id, r.model_id, i) in ck["done"]
    n_done = sum(v[0] for v in by_model.values())
    return {"done": n_done, "total": len(plan), "pct": round(100 * n_done / max(1, len(plan)), 1),
            "errors_logged": ck["errors"], "bad_lines": ck["bad_lines"],
            "by_model": {m: f"{d}/{t}" for m, (d, t) in sorted(by_model.items())}}


def run(requests: Iterable[Request], cfg: Dict, out_path: Path, mock: bool = False, workers: int = 8) -> Dict[str, int]:
    """
    Draw the planned samples, appending each one to out_path as soon as it
    arrives, so an interrupted run loses at most the sample in flight.
    Re-running resumes: completed samples are skipped, failed ones retried.
    mock=True fabricates text (pipeline tests only).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    from tqdm import tqdm

    requests = list(requests)
    removed = repair_tail(out_path)
    if removed:
        print(f"  repaired checkpoint: dropped a half-written last line ({removed} bytes)")
    have = done_keys(out_path)
    caller = None if mock else Caller(cfg)
    todo = []
    stats = {"written": 0, "skipped_done": 0, "skipped_no_key": 0, "errors": 0}
    for req, i in planned(requests, cfg):
        if (req.target_id, req.model_id, i) in have:
            stats["skipped_done"] += 1
        elif caller is not None and not caller.available(req.gen_llm_type):
            stats["skipped_no_key"] += 1
        else:
            todo.append((req, i))
    total = stats["skipped_done"] + len(todo) + stats["skipped_no_key"]
    if stats["skipped_done"]:
        print(f"  resuming: {stats['skipped_done']}/{total} samples already saved, {len(todo)} to go")
    if stats["skipped_no_key"]:
        print(f"  skipping {stats['skipped_no_key']} samples whose model has no API key in .env")

    if mock:
        workers = 1
    lock = threading.Lock()
    bar = tqdm(total=total, initial=stats["skipped_done"], unit="sample", dynamic_ncols=True, smoothing=0.05)
    try:
        with open(out_path, "a") as f:
            def work(item):
                req, i = item
                rec = {"target_id": req.target_id, "sample_idx": i, "model_id": req.model_id, "slot": req.slot,
                       "transport": req.transport, "payload_hash": req.payload_hash(),
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mock": mock}
                try:
                    if mock:
                        rng = random.Random(hash((req.target_id, req.model_id, i)))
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
                    ok = True
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    ok = False
                with lock:
                    if ok:
                        stats["written"] += 1
                    else:
                        stats["errors"] += 1
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    bar.set_postfix_str(f"{req.model_id} {req.target_id} errors={stats['errors']}", refresh=False)
                    bar.update(1)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(work, item) for item in todo]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        bar.close()
    return stats


def import_reusable(old_path: Path, requests: List[Request], out_path: Path, cfg: Optional[Dict] = None) -> int:
    """
    Copy earlier samples into the new checkpoint when the request payload is
    byte-for-byte identical (same model_id and payload_hash), even if target_id
    changed across versions. Assigns target_id, slot and sequential sample_idx
    up to the planned sample count per request.
    """
    if not old_path.exists():
        return 0
    by_type = (cfg or {}).get("generation", {}).get("n_samples_by_type", {})
    default_n = (cfg or {}).get("generation", {}).get("n_samples", 4)
    want: Dict[ tuple, Request] = {(r.model_id, r.payload_hash()): r for r in requests}
    max_for: Dict[tuple, int] = {
        (r.target_id, r.model_id): by_type.get(r.target_type, default_n) for r in requests
    }
    have = done_keys(out_path)
    seen_raw: set = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    seen_raw.add((rec["target_id"], rec["model_id"], rec.get("raw_text", "")))
            except json.JSONDecodeError:
                continue

    n = 0
    with open(out_path, "a") as f:
        for line in open(old_path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error"):
                continue
            key = (rec.get("model_id"), rec.get("payload_hash"))
            if key not in want:
                continue
            req = want[key]
            pair = (req.target_id, req.model_id)
            raw_key = (req.target_id, req.model_id, rec.get("raw_text", ""))
            if raw_key in seen_raw:
                continue
            limit = max_for[pair]
            next_idx = next((i for i in range(limit) if (req.target_id, req.model_id, i) not in have), None)
            if next_idx is None:
                continue
            rec["target_id"] = req.target_id
            rec["slot"] = req.slot
            rec["sample_idx"] = next_idx
            rec["reused_from"] = str(old_path.name)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            have.add((req.target_id, req.model_id, next_idx))
            seen_raw.add(raw_key)
            n += 1
    return n
