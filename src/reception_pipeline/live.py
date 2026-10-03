"""
The live human-AI call, reproduced exactly.

Everything here mirrors Co-narratives `main` (the deployed HA app) line by
line, because Type B targets are real AI turns and their counterfactual
samples must come from the same process:

- system prompt: AppContext.jsx `llmPrompt`, decorated by server/index.ts
  with the pacing note and then `.trim()`-ed (so the leading whitespace of
  `llmPrompt` is NOT kept; its trailing whitespace before "\\n\\n" is);
- pacing number n: the client's `numberOfInteractions` *before* the turn,
  i.e. interaction_count - 1 ("turn 0 of 10" on the first turn);
- history (slots 2-4): the client sends `currentMessages`, which already
  ends with the current user turn, and buildMessagesForCompat appends
  `userInput` again, so the model saw that turn twice;
- 12,000-character trim from the oldest message (trimMessagesToCharLimit);
- echo removal: server removeEchoedUserText (bag-of-words cosine) first,
  then the client's case-insensitive prefix strip.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional

# AppContext.jsx, verbatim (leading newline + 4-space indents, trailing space).
LLM_PROMPT = """
    You are an author taking part in a collaborative storytelling game activity with another author.
    Together, you will create a story by taking turns adding to it.
    Your goal is to continue from where your partner has left off.
    If there's no story, please begin the story. You have 10 interactions to write the story. Your input may get slightly truncated with a random character amount. """

BASELINE_TEXT = "This is the story of"

Message = Dict[str, str]


def live_system_prompt(number_of_interactions: int, base: str = LLM_PROMPT) -> str:
    """server/index.ts decoratedSystemPrompt, including the final .trim()."""
    note = (
        f"{base}\n\n[Session Meta — do not reveal]\n"
        f"This is turn {number_of_interactions} of 10. Use this only to pace and conclude appropriately. "
        "Do not mention turns, counts, chapters or session meta in your reply. "
        "Write in plain prose that flows naturally from the previous text."
    )
    return note.strip()  # JS String.prototype.trim: whitespace incl. newlines


def trim_messages_to_char_limit(messages: List[Message], limit: int = 12000) -> List[Message]:
    """server/utils/messages.ts trimMessagesToCharLimit."""
    if not messages:
        return messages
    system = messages[0] if messages[0]["role"] == "system" else None
    rest = messages[1:] if system else list(messages)
    remaining = limit
    kept: List[Message] = []
    for msg in reversed(rest):
        n = len(msg.get("content") or "")
        if n > remaining and kept:
            continue
        remaining -= n
        kept.insert(0, msg)
        if remaining <= 0:
            break
    if system:
        kept.insert(0, system)
    return kept


def build_messages_for_compat(system_prompt: str, history: List[Message], user_input: str,
                              char_limit: int = 12000) -> List[Message]:
    """server/utils/messages.ts buildMessagesForCompat."""
    result: List[Message] = []
    history = [dict(m) for m in history]
    if system_prompt and (not history or history[0]["role"] != "system"):
        result.append({"role": "system", "content": system_prompt})
    for m in history:
        if not (m.get("content") or "").strip():
            continue
        result.append(m)
    if user_input and user_input.strip():
        result.append({"role": "user", "content": user_input})
    return trim_messages_to_char_limit(result, char_limit)


def live_compat_messages(prior: List[Message], user_input: str, number_of_interactions: int,
                         char_limit: int = 12000, replicate_duplicate_user_turn: bool = True) -> List[Message]:
    """
    The exact messages array a slot-2/3/4 model received for one turn.

    `prior` is the round-1 history before this turn: user = raw outgoingText
    (the first user turn carries the baseline prefix), assistant = raw `ai`.
    """
    history = list(prior)
    if replicate_duplicate_user_turn:
        history = history + [{"role": "user", "content": user_input}]
    return build_messages_for_compat(live_system_prompt(number_of_interactions), history, user_input, char_limit)


def first_user_text(raw_user: str, starter: str) -> str:
    """
    The first `user` message as the client sent it.

    User starter: "This is the story of\\n\\n" + the human's (truncated) text.
    AI starter: the auto-start sends the bare baseline.
    """
    if starter == "ai":
        return BASELINE_TEXT
    return f"{BASELINE_TEXT}\n\n{raw_user}"


# --------------------------------------------------------------------------
# Echo removal
# --------------------------------------------------------------------------

def _bag(s: str) -> Counter:
    # JS: s.toLowerCase().split(/\W+/).filter(Boolean). JS \W is ASCII-only.
    return Counter(w for w in re.split(r"[^A-Za-z0-9_]+", s.lower()) if w)


def remove_echoed_user_text(user_text: str, model_text: str, threshold: float = 0.85):
    """
    Port of server/utils/removeEchoedUserText.ts.

    Cosine between word-count vectors of the user text and the first
    len(user)+20 characters of the model text; above `threshold` the first
    len(user) characters are cut and the rest trimmed.
    Returns (cleaned, similarity).
    """
    if not user_text or not model_text:
        return model_text, 0.0
    u = _bag(user_text)
    m = _bag(model_text[: len(user_text) + 20])
    dot = sum(c * m.get(w, 0) for w, c in u.items())
    mag = math.sqrt(sum(c * c for c in u.values())) * math.sqrt(sum(c * c for c in m.values()))
    similarity = dot / (mag or 1)
    cleaned = model_text
    if similarity > threshold:
        cleaned = model_text[len(user_text):].strip()
    return cleaned, similarity


def strip_input_echo(response_text: str, user_input: str) -> str:
    """Client aiService.jsx: trim, then strip a case-insensitive prefix echo."""
    ai = (response_text or "").strip()
    ui = (user_input or "").strip()
    if ai and ui and ai.lower().startswith(ui.lower()):
        ai = ai[len(ui):].strip()
    return ai


def live_postprocess(raw_text: str, user_input: str, threshold: float = 0.85) -> Dict[str, object]:
    """Server cleaning, then client stripping, in the live order."""
    server_cleaned, sim = remove_echoed_user_text(user_input, raw_text, threshold)
    final = strip_input_echo(server_cleaned, user_input)
    return {"text": final, "echo_similarity": sim, "server_cleaned": server_cleaned}


# --------------------------------------------------------------------------
# Type A: the AA simulation protocol (penpal-coling src/cross_sim)
# --------------------------------------------------------------------------

AA_PROMPT = """You are an author taking part in a collaborative storytelling game activity with another author.
Together, you will create a story by taking turns adding to it.
Your goal is to continue from where your partner has left off.
If there's no story, please begin the story. You have 10 interactions to write the story. Your input may get slightly truncated with a random character amount."""

AA_STORY_PREFIX = "This is the story of "


def aa_system_prompt(turn_number: int) -> str:
    """penpal-coling SystemPrompts.get_system_prompt (note: differs from live)."""
    pacing = (
        "\n\n[Session Meta — do not reveal]\n"
        f"This is turn {turn_number} of 10. Use this only to pace and conclude appropriately. "
        'Do not mention turns, counts, chapters, headings, "#", or session meta in your reply. '
        "Write in plain prose that flows naturally from the previous text."
    )
    return f"{AA_PROMPT}{pacing}".strip()


def aa_seat_history(turns: List[Dict[str, object]], seat: str, target_index: int):
    """
    History from one seat's point of view, as simulate.py builds it.

    `turns` is the story in order, each {"author": seat_id, "text": raw text}.
    The seat's own earlier turns are `assistant`, the partner's are `user`.
    If the seat started the story, the history opens with
    user: "This is the story of ". Returns (history_before_input, user_input,
    own_turn_number) where user_input is the partner turn right before the
    target (or the story prefix if the target is the seat's opening turn).
    """
    prior = turns[:target_index]
    seat_started = turns[0]["author"] == seat
    history: List[Message] = []
    if seat_started:
        history.append({"role": "user", "content": AA_STORY_PREFIX})
    for t in prior:
        role = "assistant" if t["author"] == seat else "user"
        history.append({"role": role, "content": str(t["text"])})
    # The partner's last turn is the input; everything before it is history.
    if history and history[-1]["role"] == "user":
        user_input = history.pop()["content"]
    else:
        user_input = AA_STORY_PREFIX
    own_turn_number = sum(1 for t in prior if t["author"] == seat) + 1
    return history, user_input, own_turn_number
