import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import load_config  # noqa: E402
from reception_pipeline.lists import build_lists  # noqa: E402
from reception_pipeline.normalize import normalize, qc_sample  # noqa: E402

CFG = load_config()


def test_normalize_same_rule_for_everyone():
    assert normalize("She walked to the door and opene")["text_norm"] == "She walked to the door and …"
    assert normalize("She walked to the door.")["text_norm"] == "She walked to the door …"
    assert normalize("  She   walked\n\nhome, ")["text_norm"] == "She walked home …"
    assert normalize("Mara smiled at Skellig")["ragged_word_dropped"] in (None, "Skellig")


def test_qc_reasons():
    assert qc_sample("", "x", CFG) == "empty"
    assert qc_sample("I'm sorry, I can't continue", "x", CFG) == "refusal"
    assert qc_sample("Chapter 2: the storm", "x", CFG) == "meta:chapter"
    assert qc_sample("She turned to the window", "x", CFG) is None
    assert qc_sample("This is turn 4 of the story", "x", CFG) == "meta:turn"
    assert qc_sample("line one\nline two", "x", CFG) == "newline"
    assert qc_sample("the dog ran far away from home today", "The dog ran far away from home", CFG) == "echo_start"


def _sets(n_per_type=30, stories_per_type=20):
    rows = []
    for t in ("A_HH", "A_HA", "B"):
        for i in range(n_per_type):
            rows.append(dict(target_id=f"{t}{i}", target_type=t,
                             story_id=f"{'hh' if t == 'A_HH' else 'ha'}{i % stories_per_type}",
                             decoy_stim="d" if i % 5 else None))
    return pd.DataFrame(rows)


def test_lists_balance_and_constraints():
    sets = _sets()
    specs, rep = build_lists(sets, CFG, {t: t for t in sets.target_id})
    assert len(specs) == CFG["lists"]["n_lists"]
    story = dict(zip(sets.target_id, sets.story_id))
    for L in specs:
        b = L["blocks"]
        assert len(b) == CFG["lists"]["blocks_per_list"]
        assert len({story[x["target_id"]] for x in b}) == len(b)            # no story twice
        assert sum(x["set_size"] == 2 for x in b) == CFG["lists"]["size2_per_list"]
        types = Counter(sets.set_index("target_id").loc[x["target_id"], "target_type"] for x in b)
        assert types == {"A_HH": 3, "A_HA": 3, "B": 4}
        assert sum(x["decoy"] for x in b) == CFG["lists"]["decoy_blocks_per_list"]
    views = Counter(x["target_id"] for L in specs for x in L["blocks"])
    for t in ("A_HH", "A_HA", "B"):
        v = [views[i] for i in sets[sets.target_type == t].target_id]
        assert max(v) - min(v) <= 1                                          # equal coverage
    assert rep["max_size_imbalance"] <= 1                                    # size 2 vs 4 per target
