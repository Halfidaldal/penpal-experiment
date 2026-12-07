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
_DOUBLE_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"'})
_SINGLE_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'"})

DANGLING_FUNC_WORDS = {
    "the", "a", "an", "to", "of", "in", "and", "or", "but", "with", "for", "on", "at", "by",
    "from", "as", "into", "unto", "upon", "within", "without", "that", "which", "who", "whom",
    "whose", "was", "is", "are", "were", "be", "been", "being", "had", "has", "have", "did",
    "do", "does", "will", "would", "could", "should", "might", "must", "may", "can", "his",
    "her", "their", "my", "your", "its", "our", "this", "these", "those", "some", "any", "no",
    "every", "each", "very", "quite", "rather", "than", "because", "although", "though",
    "while", "when", "where", "if", "unless", "until", "since",
}

CLAUSE_STARTERS_NON_PROPER = {
    "the", "a", "an", "he", "she", "they", "it", "we", "you", "his", "her", "their", "my",
    "your", "its", "our", "there", "then", "when", "while", "where", "after", "before",
    "suddenly", "however", "although", "already", "but", "and", "or", "so", "yet", "nor",
    "in", "on", "at", "as", "for", "with", "from", "by", "to", "into", "upon", "without",
    "within", "if", "once", "soon", "now", "later", "meanwhile", "still", "even", "just",
    "only", "perhaps", "maybe", "instead", "despite", "because", "since", "until", "unless",
    "though", "whether", "this", "that", "these", "those", "what", "which", "who", "whom",
    "whose", "why", "how", "some", "many", "few", "all", "both", "each", "every", "another",
    "other", "such", "no", "none", "nothing", "something", "someone", "everyone", "anyone",
    "everything",
}


def normalize_typography(text: str) -> str:
    """Unify curly quotes/apostrophes and collapse whitespace identically across all sources."""
    s = str(text or "").translate(_DOUBLE_QUOTES).translate(_SINGLE_QUOTES)
    return " ".join(s.split())


@lru_cache(maxsize=200_000)
def _known(word: str, lang: str) -> bool:
    from wordfreq import word_frequency
    w = _EDGE_PUNCT.sub("", word).lower()
    if not w:
        return False
    if any(ch.isdigit() for ch in w):
        return True
    return word_frequency(w, lang) > 0


def _strip_terminal_preserving_closing_quote(t: str) -> str:
    """Strip terminal punctuation, but preserve a closing '\"' if it closes an open quote in `t`."""
    if not t:
        return ""
    if t.count('"') >= 2 and t.count('"') % 2 == 0 and re.search(r'[.,;:!?…\-—–\s]*"$', t):
        inner = re.sub(r'[.,;:!?…\-—–\s]*"$', "", t).rstrip(TERMINAL_PUNCT)
        return f'{inner}"' if inner else ""
    return t.rstrip(TERMINAL_PUNCT)


def normalize(text: str, lang: str = "en", ellipsis: str = " …") -> Dict[str, object]:
    t = normalize_typography(text)
    words = t.split(" ") if t else []
    dropped = None
    if words and not _known(words[-1], lang):
        dropped = words.pop()
    t = _strip_terminal_preserving_closing_quote(" ".join(words))
    return {"text_norm": f"{t}{ellipsis}" if t else "", "ragged_word_dropped": dropped}


def ends_on_function_word(text_norm: str, ellipsis: str = " …") -> bool:
    body = text_norm[: -len(ellipsis)] if ellipsis and text_norm.endswith(ellipsis) else text_norm
    m = re.search(r"([A-Za-z']+)\W*$", body)
    return bool(m and m.group(1).lower() in DANGLING_FUNC_WORDS)


def check_left_boundary(window_text: str, cont_text: str) -> Optional[str]:
    """
    Check grammatical/orthographic continuity at the seam `window_text -> cont_text`.
    Returns None if clean, or a short rejection reason.
    """
    w = normalize_typography(window_text)
    c = normalize_typography(cont_text)
    if not c:
        return "empty"

    # 1. Stray leading punctuation (e.g., starting with a comma, period, semicolon, colon).
    if re.match(r"^[,.;:!?—–\-](?!['\"])", c):
        return "leading_punct"

    # 2. All-caps shouting words (>=2 words of >=3 uppercase letters).
    caps_words = re.findall(r"\b[A-Z]{3,}\b", c)
    if len(caps_words) >= 2:
        return "all_caps_words"

    if not w:
        return None

    w_ends_terminal = bool(re.search(r"[.!?][\"')]*$", w))
    w_ends_quote_intro = bool(
        re.search(r"[,:;—–][\"']?$", w)
        or re.search(r"\"$", w)
        or re.search(
            r"\b(said|asked|replied|whispered|shouted|cried|thought|begged|called|yelled|muttered|added|continued|murmured|exclaimed|answered|gasped|sighed|groaned|growled|snapped|warned|told|spoke)\s*(?:to\s+\w+\s*)?$",
            w,
            re.I,
        )
    )

    m_first = re.match(r"^[\"'(\s]*([A-Za-z']+)", c)
    if not m_first:
        return None
    first_word = m_first.group(1)
    first_alpha = first_word[0]
    starts_with_quote = c.startswith('"') or c.startswith("'")

    # 3. After terminal punctuation (.!?), continuation must start with an uppercase letter.
    if w_ends_terminal and first_alpha.islower():
        return "lowercase_after_terminal"

    # 4. Mid-sentence (no terminal .!? and not opening a quote), continuation cannot start
    #    an unquoted new sentence with a capitalized non-proper clause starter.
    if not w_ends_terminal and not w_ends_quote_intro and not starts_with_quote:
        if first_alpha.isupper() and first_word.lower() in CLAUSE_STARTERS_NON_PROPER:
            return "uppercase_splice_mid_sentence"

    return None


def _cut_score(ctext: str, target_len: int, ellipsis: str, real_ends_func: bool) -> tuple:
    body = ctext[: -len(ellipsis)] if ellipsis and ctext.endswith(ellipsis) else ctext
    odd_quotes = 1 if body.count('"') % 2 == 1 else 0
    is_func = ends_on_function_word(ctext, ellipsis)
    func_mismatch = 1 if (is_func != real_ends_func) else 0
    return (odd_quotes, abs(len(ctext) - target_len), func_mismatch)


def trim_to_target_length(
    text: str,
    target_len: int,
    lang: str = "en",
    ellipsis: str = " …",
    caliper: float = 0.05,
    max_trim_share: float = 0.40,
    real_ends_func: bool = False,
) -> Dict[str, object]:
    """
    A5: normalise `text` and, if longer than `target_len * (1 + caliper)`, trim
    from the end at word boundaries until within +/- `caliper` of `target_len`,
    re-applying `normalize()` after trimming.
    Evaluates all candidate word cuts inside [lo, hi] and picks the syntactically
    cleanest cut (balanced quotes, avoids dangling function words, closest to target_len).
    Drops the sample if it is more than `caliper` shorter than `target_len` or
    if trimming removes more than `max_trim_share` of its words.
    """
    n0 = normalize(text, lang, ellipsis)
    untrimmed = str(n0["text_norm"])
    if not untrimmed or target_len <= 0:
        return {
            "text_norm": untrimmed,
            "text_untrimmed": untrimmed,
            "ragged_word_dropped": n0["ragged_word_dropped"],
            "n_words_trimmed": 0,
            "length_ratio": 0.0,
            "usable": False,
            "drop_reason": "too_short",
        }

    lo = target_len * (1.0 - caliper)
    hi = target_len * (1.0 + caliper)
    L0 = len(untrimmed)
    body0 = untrimmed[: -len(ellipsis)] if ellipsis and untrimmed.endswith(ellipsis) else untrimmed
    words0 = body0.split(" ") if body0 else []
    n_initial = len(words0)

    if L0 < lo:
        return {
            "text_norm": untrimmed,
            "text_untrimmed": untrimmed,
            "ragged_word_dropped": n0["ragged_word_dropped"],
            "n_words_trimmed": 0,
            "length_ratio": round(L0 / target_len, 4),
            "usable": False,
            "drop_reason": "too_short",
        }

    candidates: List[Dict[str, object]] = []
    if L0 <= hi:
        candidates.append({
            "text_norm": untrimmed,
            "text_untrimmed": untrimmed,
            "ragged_word_dropped": n0["ragged_word_dropped"],
            "n_words_trimmed": 0,
            "length_ratio": round(L0 / target_len, 4),
            "usable": True,
            "drop_reason": None,
        })

    hit_max_trim = False
    hit_too_short = False
    last_Attempt: Optional[Dict[str, object]] = None

    for k in range(1, n_initial):
        if k / n_initial > max_trim_share:
            hit_max_trim = True
            break
        cand = normalize(" ".join(words0[:-k]), lang, ellipsis)
        ctext = str(cand["text_norm"])
        cbody = ctext[: -len(ellipsis)] if ellipsis and ctext.endswith(ellipsis) else ctext
        cwords = cbody.split(" ") if cbody else []
        actual_trimmed = n_initial - len(cwords)
        L = len(ctext)
        rec = {
            "text_norm": ctext,
            "text_untrimmed": untrimmed,
            "ragged_word_dropped": cand["ragged_word_dropped"] or n0["ragged_word_dropped"],
            "n_words_trimmed": actual_trimmed,
            "length_ratio": round(L / target_len, 4),
            "usable": False,
            "drop_reason": None,
        }
        last_Attempt = rec
        if actual_trimmed / n_initial > max_trim_share:
            hit_max_trim = True
            break
        if L > hi:
            continue
        if L >= lo:
            rec["usable"] = True
            candidates.append(rec)
            continue
        hit_too_short = True
        break

    if candidates:
        # If untrimmed is already within [lo, hi] and doesn't end on a dangling function word
        # (or no trimmed candidate improves on it), keep untrimmed (n_words_trimmed == 0) when tied.
        best = min(
            candidates,
            key=lambda r: (
                *_cut_score(str(r["text_norm"]), target_len, ellipsis, real_ends_func),
                int(r["n_words_trimmed"]),
            ),
        )
        return best

    if hit_too_short and last_Attempt is not None:
        last_Attempt["drop_reason"] = "too_short"
        return last_Attempt

    if last_Attempt is not None:
        last_Attempt["drop_reason"] = "max_trim_exceeded"
        return last_Attempt

    return {
        "text_norm": untrimmed,
        "text_untrimmed": untrimmed,
        "ragged_word_dropped": n0["ragged_word_dropped"],
        "n_words_trimmed": n_initial,
        "length_ratio": round(L0 / target_len, 4),
        "usable": False,
        "drop_reason": "max_trim_exceeded" if hit_max_trim else "too_short",
    }


# Pacing / meta language. 'turn' alone is an ordinary verb in fiction, so only
# counted references ("turn 3", "turn of 10") are flagged.
META_PATTERNS = {
    "meta:#": re.compile(r"#"),
    "meta:chapter": re.compile(r"\bchapters?\b", re.I),
    "meta:session": re.compile(r"\bsession meta\b|\[session", re.I),
    "meta:interaction": re.compile(r"\binteractions?\b", re.I),
    "meta:turn": re.compile(r"\bturns? (\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b|\bturn \w+ of (10|ten)\b", re.I),
}


# Clean prose paragraph break (sentence-ending punctuation + blank line + capitalized sentence).
# Collapsing these preserves normal multi-paragraph fiction from modern models (e.g. gpt-5.5)
# while still rejecting stray single newlines, lists, headings, or mid-sentence line breaks.
_PROSE_PARA_BREAK = re.compile(r'([.!?]["\')”’]?)\n\n(?=[A-Z"\'“])')


def qc_sample(text: Optional[str], user_input: str, cfg: Dict, window_text: Optional[str] = None) -> Optional[str]:
    """Return a drop reason for a post-processed sample, or None if usable."""
    if text is None or not str(text).strip():
        return "empty"
    s = str(text).strip()
    s_para = _PROSE_PARA_BREAK.sub(r"\1 ", s)
    if "\n" in s_para:
        return "newline"
    s = s_para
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
    if window_text:
        b_err = check_left_boundary(window_text, s)
        if b_err:
            return f"boundary:{b_err}"
    return None
