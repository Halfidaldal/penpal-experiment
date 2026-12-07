"""System-One judge on the frozen binary v1 stimuli: item loading, text fidelity, both orders, mock pipeline."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reception_pipeline import system1  # noqa: E402

STIM = ROOT / "data" / "stimuli" / "v1"


def test_frozen_items_match_stimuli_and_are_binary():
    items, inst = system1.load_items(STIM, "v1", "frozen")
    St = pd.read_parquet(STIM / "analysis" / "stimuli_v1.parquet").set_index("stim_id")
    assert len(items) == 24 and len(inst) == 2400
    for it in items.values():
        assert it["target_id"].startswith("T") and len(it["options"]) == 2
        for sid, text in it["options"].items():
            assert text == St.loc[sid, "text_norm"]


def test_pool_items_pair_real_with_same_target_samples():
    items, _ = system1.load_items(STIM, "v1", "pool")
    O = pd.read_parquet(STIM / "analysis" / "optionsets_v1.parquet").set_index("target_id")
    assert len(items) > 100
    for it in items.values():
        assert O.loc[it["target_id"], "real_stim"] in it["options"] and len(it["options"]) == 2


def test_every_item_is_asked_in_both_orders_and_mock_runs():
    items, inst = system1.load_items(STIM, "v1", "frozen")
    it = next(iter(items.values()))
    req = system1.requests_for(it, "window", system1.QUESTION, 8, "m")
    assert len(req) == 1 and len(req[0]["body"]["questions"]) == 2
    P = system1.score(items, "window", system1.QUESTION, 8, "m", lambda r: system1.mock_answer(r, 1), 2)
    J = system1.simulate(P, inst, 2, "t", 1)
    assert len(J) == 4800 and set(J.set_size) == {2}
