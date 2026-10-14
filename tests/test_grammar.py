import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import load_config  # noqa: E402
from reception_pipeline.grammar import enforce  # noqa: E402

G = load_config()["grammar_fix"]


def test_keeps_continuation_lowercase():
    r = enforce("the cat sat on teh mat and", "The cat sat on the mat and", G)
    assert r["text"] == "the cat sat on the mat and" and r["status"] == "corrected"


def test_keeps_new_sentence_capital():
    assert enforce("She went home and", "she went home and", G)["text"] == "She went home and"


def test_pronoun_i_may_be_capitalised():
    assert enforce("i think she knew", "I think she knew", G)["text"] == "I think she knew"


def test_no_added_full_stop():
    r = enforce("he walked in to the room", "he walked into the room.", G)
    assert r["text"] == "he walked into the room"


def test_rewrite_rejected():
    r = enforce("the dog ran fast", "Rapidly, the canine sprinted across the field toward home", G)
    assert r["text"] is None and r["status"] == "rejected_rewrite"


def test_unchanged():
    assert enforce("all good here", "all good here", G)["status"] == "unchanged"
