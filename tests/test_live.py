import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline import live  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "PENPAL_experiment" / "humanhuman" / "human-ai"


def test_system_prompt_is_trimmed_like_server():
    p = live.live_system_prompt(3)
    assert p.startswith("You are an author")            # leading "\n    " removed by .trim()
    assert "random character amount. \n\n[Session Meta" in p  # trailing space of llmPrompt kept
    assert "This is turn 3 of 10." in p
    assert "headings" not in p                         # live note differs from the AA one


def test_compat_messages_duplicate_last_user_turn():
    prior = [{"role": "user", "content": "This is the story of\n\nA"}, {"role": "assistant", "content": "B"}]
    m = live.live_compat_messages(prior, "C", 1)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "user"]
    assert m[-1] == m[-2] == {"role": "user", "content": "C"}
    m2 = live.live_compat_messages(prior, "C", 1, replicate_duplicate_user_turn=False)
    assert [x["role"] for x in m2] == ["system", "user", "assistant", "user"]


def test_trim_keeps_system_and_recent():
    msgs = [{"role": "system", "content": "s"}] + [{"role": "user", "content": "x" * 5000} for _ in range(4)]
    out = live.trim_messages_to_char_limit(msgs, 12000)
    assert out[0]["role"] == "system" and len(out) == 3


def test_first_user_text():
    assert live.first_user_text("Hi", "user") == "This is the story of\n\nHi"
    assert live.first_user_text("ignored", "ai") == "This is the story of"


def test_echo_removal_and_order():
    user = "the cat sat on the mat and looked out at the rain"
    model = "The cat sat on the mat and looked out at the rain, then she stood up and left the room."
    cleaned, sim = live.remove_echoed_user_text(user, model)
    # Faithful to the server: it slices at len(user) and keeps the leading comma.
    assert sim > 0.85 and cleaned == ", then she stood up and left the room."
    post = live.live_postprocess("THE CAT sat here", "the cat")
    assert post["text"] == "sat here"


def test_aa_seat_history():
    turns = [{"author": "a", "text": "t1"}, {"author": "b", "text": "t2"},
             {"author": "a", "text": "t3"}, {"author": "b", "text": "t4"}]
    hist, ui, n = live.aa_seat_history(turns, "b", 3)  # b writes turn 4
    assert ui == "t3" and n == 2
    assert hist == [{"role": "user", "content": "t1"}, {"role": "assistant", "content": "t2"}]
    hist, ui, n = live.aa_seat_history(turns, "a", 2)  # a (starter) writes turn 3
    assert hist[0] == {"role": "user", "content": live.AA_STORY_PREFIX} and ui == "t2" and n == 2


@pytest.mark.skipif(not (APP / "node_modules" / ".bin" / "tsx").exists() or shutil.which("node") is None,
                    reason="needs the app checkout with tsx")
def test_echo_port_matches_typescript(tmp_path):
    rng = random.Random(1)
    vocab = "the a she he ran sat old house rain door night light Mara cold glass, sea. It's".split()
    cases = []
    for _ in range(300):
        user = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 25)))
        tail = " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 20)))
        mode = rng.random()
        model = (user + " " + tail) if mode < 0.4 else (user.upper()[: rng.randint(0, len(user))] + tail) if mode < 0.6 else tail
        cases.append([user, model])
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    script = tmp_path / "run.ts"
    script.write_text(
        f"import {{ removeEchoedUserText }} from '{APP / 'server/utils/removeEchoedUserText.ts'}';\n"
        "import { readFileSync } from 'fs';\n"
        f"const cases = JSON.parse(readFileSync('{tmp_path / 'cases.json'}', 'utf8'));\n"
        "console.log(JSON.stringify(cases.map(([u, m]: [string, string]) => removeEchoedUserText(u, m))));\n"
    )
    out = subprocess.check_output([str(APP / "node_modules/.bin/tsx"), str(script)], text=True, cwd=APP)
    ts = json.loads(out)
    for (user, model), t in zip(cases, ts):
        cleaned, sim = live.remove_echoed_user_text(user, model)
        assert cleaned == t["cleaned"], (user, model)
        assert abs(sim - t["similarity"]) < 1e-9
