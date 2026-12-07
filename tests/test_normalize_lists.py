import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import load_config  # noqa: E402
from reception_pipeline.lists import build_lists  # noqa: E402
from reception_pipeline.normalize import (  # noqa: E402
    check_left_boundary,
    ends_on_function_word,
    normalize,
    qc_sample,
    trim_to_target_length,
)

CFG = load_config()


def test_normalize_same_rule_for_everyone():
    assert normalize("She walked to the door and opene")["text_norm"] == "She walked to the door and …"
    assert normalize("She walked to the door.")["text_norm"] == "She walked to the door …"
    assert normalize("  She   walked\n\nhome, ")["text_norm"] == "She walked home …"
    assert normalize("Mara smiled at Skellig")["ragged_word_dropped"] in (None, "Skellig")
    # Curly quotes unified and closing quote preserved when quote was opened inside the turn
    assert normalize('He shouted, “Run!”')["text_norm"] == 'He shouted, "Run" …'


def test_left_boundary_checks():
    assert check_left_boundary("The door creaked open.", "She stepped inside.") is None
    assert check_left_boundary("The door creaked open.", "mossy darkness.") == "lowercase_after_terminal"
    assert check_left_boundary("they were frightened, oh no what", "The black cat had also come") == "uppercase_splice_mid_sentence"
    assert check_left_boundary("they were frightened, oh no what", "happened next terrified them") is None
    assert check_left_boundary("He looked across the water at", "Maris! Maris!") is None
    assert check_left_boundary("She whispered,", '"Please wait for me"') is None
    assert check_left_boundary("She walked into the", ", and then stopped") == "leading_punct"
    assert check_left_boundary("the new king of", "EPIC DRUGS and chaos") == "all_caps_words"


def test_trim_to_target_length():
    # Exact match within +/-5% needs 0 trimmed words
    base = "She walked slowly down the quiet street toward the old harbor light."
    norm_base = normalize(base)["text_norm"]
    res0 = trim_to_target_length(base, len(norm_base))
    assert res0["usable"] is True
    assert res0["n_words_trimmed"] == 0
    assert res0["text_norm"] == norm_base

    # Longer sample trimmed at word boundary to within +/-5% and avoids dangling function word
    longer = base + " The wind carried the scent of salt water."
    res_trim = trim_to_target_length(longer, len(norm_base), caliper=0.05, max_trim_share=0.40)
    assert res_trim["usable"] is True
    assert res_trim["n_words_trimmed"] > 0
    assert 0.95 <= res_trim["length_ratio"] <= 1.05
    assert res_trim["text_norm"].endswith(" …")
    assert not ends_on_function_word(res_trim["text_norm"])

    # Too short (>5% shorter than target) is rejected
    res_short = trim_to_target_length("She walked slowly.", len(norm_base), caliper=0.05)
    assert res_short["usable"] is False
    assert res_short["drop_reason"] == "too_short"

    # Requiring >40% of words removed is rejected
    very_long = base + " " + " ".join(["extra"] * 20)
    res_over = trim_to_target_length(very_long, len(norm_base), caliper=0.05, max_trim_share=0.40)
    assert res_over["usable"] is False
    assert res_over["drop_reason"] == "max_trim_exceeded"


def test_qc_reasons():
    assert qc_sample("", "x", CFG) == "empty"
    assert qc_sample("I'm sorry, I can't continue", "x", CFG) == "refusal"
    assert qc_sample("Chapter 2: the storm", "x", CFG) == "meta:chapter"
    assert qc_sample("She turned to the window", "x", CFG) is None
    assert qc_sample("This is turn 4 of the story", "x", CFG) == "meta:turn"
    assert qc_sample("line one\nline two", "x", CFG) == "newline"
    assert qc_sample("He paused at the door.\n\nShe looked up.", "x", CFG) is None
    assert qc_sample("the dog ran far away from home today", "The dog ran far away from home", CFG) == "echo_start"
    assert qc_sample("mossy darkness.", "x", CFG, window_text="He achieved his dream.") == "boundary:lowercase_after_terminal"


def _sets(n_per_type=40, stories_per_type=25):
    rows = []
    for t in ("A_HH", "A_HA", "B"):
        for i in range(n_per_type):
            tid = f"{t}{i}"
            rows.append(dict(
                target_id=tid,
                target_type=t,
                story_id=f"{'hh' if t == 'A_HH' else 'ha'}{i % stories_per_type}",
                main_samples=[f"{tid}_s{k}" for k in range(6)],
                decoy_stim="d" if i % 5 else None,
            ))
    return pd.DataFrame(rows)


def test_lists_balance_and_constraints():
    sets = _sets()
    specs, rep = build_lists(sets, CFG, {t: t for t in sets.target_id})
    assert len(specs) == CFG["lists"]["n_lists"]
    story = dict(zip(sets.target_id, sets.story_id))
    type_by_id = dict(zip(sets.target_id, sets.target_type))
    for L in specs:
        b = L["blocks"]
        assert len(b) == CFG["lists"]["blocks_per_list"]
        assert len({story[x["target_id"]] for x in b}) == len(b)            # no story twice
        assert sum(x["set_size"] == 2 for x in b) == CFG["lists"]["size2_per_list"]
        types = Counter(type_by_id[x["target_id"]] for x in b)
        assert types == {"A_HH": 4, "A_HA": 4, "B": 2}
        assert sum(x["decoy"] for x in b) == CFG["lists"]["decoy_blocks_per_list"]
        assert len(L["repeat_block_ids"]) == 2
        rep_types = {type_by_id[tid] for tid in L["repeat_target_ids"]}
        assert rep_types == {"A_HH", "A_HA"}
    views = Counter(x["target_id"] for L in specs for x in L["blocks"])
    for t in ("A_HH", "A_HA", "B"):
        v = [views[i] for i in sets[sets.target_type == t].target_id]
        assert max(v) - min(v) <= 1                                          # equal coverage
    assert all(x["set_size"] == 2 for L in specs for x in L["blocks"])      # binary only
    # Check pool cycling: each target's 6 samples are used equally (18/6=3 for A, 24/6=4 for B)
    alt_uses = Counter(x["alt_stim_id"] for L in specs for x in L["blocks"])
    assert len(alt_uses) == len(sets) * 6
