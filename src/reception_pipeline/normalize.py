"""
Sample QC and A5 normalisation.

Normalisation is applied identically to every candidate (real or sampled,
human or AI), so how a turn ends carries no information about its source:
  1. human candidates use the spell-corrected text, AI candidates the text
     after echo removal (that choice is made by the caller);
  2. ragged end: drop the final word if it is not in the word list
     (wordfreq English, frequency > 0, punctuation stripped);
  3. strip terminal punctuation and append " …";
  4. collapse whitespace, keep case.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional

TERMINAL_PUNCT = ".,;:!?…-—–\"'”’)( "
_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")


@lru_cache(maxsize=200_000)
def _known(word: str, lang: str) -> bool:
    from wordfreq import word_frequency
    w = _EDGE_PUNCT.sub("", word).lower()
    if not w:
        return False
    if any(ch.isdigit() for ch in w):
        return True
    return word_frequency(w, lang) > 0


def normalize(text: str, lang: str = "en", ellipsis: str = " …") -> Dict[str, object]:
    t = " ".join(str(text).split())
    words = t.split(" ") if t else []
    dropped = None
    if words and not _known(words[-1], lang):
        dropped = words.pop()
    t = " ".join(words).rstrip(TERMINAL_PUNCT)
    return {"text_norm": f"{t}{ellipsis}" if t else "", "ragged_word_dropped": dropped}


# Pacing / meta language. 'turn' alone is an ordinary verb in fiction, so only
# counted references ("turn 3", "turn of 10") are flagged.
META_PATTERNS = {
    "meta:#": re.compile(r"#"),
    "meta:chapter": re.compile(r"\bchapters?\b", re.I),
    "meta:session": re.compile(r"\bsession meta\b|\[session", re.I),
    "meta:interaction": re.compile(r"\binteractions?\b", re.I),
    "meta:turn": re.compile(r"\bturns? (\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b|\bturn \w+ of (10|ten)\b", re.I),
}


def qc_sample(text: Optional[str], user_input: str, cfg: Dict) -> Optional[str]:
    """Return a drop reason for a post-processed sample, or None if usable."""
    if text is None or not str(text).strip():
        return "empty"
    s = str(text).strip()
    if "\n" in s:
        return "newline"
    low = s.lower()
    if any(low.startswith(p.lower()) for p in cfg["qc"]["refusal_patterns"]):
        return "refusal"
    for reason, pat in META_PATTERNS.items():
        if pat.search(s):
            return reason
    ui = " ".join(user_input.split()).lower()
    head = " ".join(s.split()).lower()
    if ui and head.startswith(" ".join(ui.split()[:6])):
        return "echo_start"
    return None
