"""Model-side decision maker for the reception task (binary design, v1 after the 2026-10-14 redesign).

A System-One choice model (the hosted Jev API, or the open Jev-compatible Kev server) answers trials as `choice`
questions: state = the text the reader saw (`window`, or `full` for the "show the story so far" view), question =
the participants' question, options = the normalised continuations named A, B in presentation order. Option order
can matter to these models, so every item is scored under both orders, which gives
  - order-averaged choice probabilities per option (the judge's preference), and
  - the probability at each screen position (its position bias).

Two item sets:
  frozen  the exact binary main trials in the frozen client lists (real turn vs the one main sample a reader sees);
  pool    the real turn vs EVERY other usable sample of the same target (non-original generator models, QC passed, inside the
          length caliper), so the judge's verdict on a target does not rest on one draw. Readers never see these.
Simulated judge "respondents" take every frozen list like a participant (seeded order per trial, choice sampled from
the probabilities for exactly that order). Rows follow `reception_trials_TEXT` with respondent_id = judge_<tag>_<run>.

The old design (sets of 2 and 4, secondary pairs, decoys, Luce/IIA check) is gone; see README "Redesign".
"""

from __future__ import annotations

import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGH"
QUESTION = "Which continuation do you think is best?"          # COPY.question in the reception app


def _code2id(stim_dir: Path, version: str) -> Dict[str, str]:
    """Client lists carry opaque target codes (nothing in the browser gives the answer away); analysis uses T-ids."""
    t = pd.read_parquet(stim_dir / "analysis" / f"targets_{version}.parquet")
    return dict(zip(t.target_code, t.target_id))


def _block_texts(stim_dir: Path, code2id: Dict[str, str]) -> Dict[str, dict]:
    """target_id (T-id) -> window/full text exactly as the client lists show it (identical in every list)."""
    out = {}
    for f in sorted((stim_dir / "client" / "lists").glob("list_*.json")):
        for block in json.load(open(f))["blocks"]:
            for tr in block["trials"]:
                tid = code2id.get(tr["target_id"])
                if tid and tid not in out:
                    out[tid] = dict(block_id=block["block_id"], window=block["window"], full=block["full"])
    return out


def load_items(stim_dir: Path, version: str, item_set: str = "frozen") -> Tuple[dict, list]:
    """-> (items keyed by item_key, frozen-list trial instances). item_set: frozen | pool | both."""
    items, instances = {}, []
    code2id = _code2id(stim_dir, version)
    if item_set in ("frozen", "both"):
        for f in sorted((stim_dir / "client" / "lists").glob("list_*.json")):
            L = json.load(open(f))
            for bi, block in enumerate(L["blocks"]):
                for ti, tr in enumerate(block["trials"]):
                    ids = tuple(sorted(o["stim_id"] for o in tr["options"]))
                    key = f"frozen|{block['block_id']}|{'+'.join(ids)}"
                    if key not in items:
                        items[key] = dict(item_key=key, item_set="frozen", block_id=block["block_id"],
                                          window=block["window"], full=block["full"], role=tr["role"],
                                          target_id=code2id.get(tr["target_id"]), options={o["stim_id"]: o["text"] for o in tr["options"]})
                    instances.append(dict(list_id=L["list_id"], block_index=bi, trial_in_block=ti,
                                          trial_id=tr["trial_id"], item_key=key, role=tr["role"],
                                          target_id=code2id.get(tr["target_id"]), stim_ids=[o["stim_id"] for o in tr["options"]]))
    if item_set in ("pool", "both"):
        an = stim_dir / "analysis"
        O = pd.read_parquet(an / f"optionsets_{version}.parquet").set_index("target_id")
        St = pd.read_parquet(an / f"stimuli_{version}.parquet").set_index("stim_id")
        S = pd.read_parquet(an / f"samples_{version}.parquet")
        blocks = _block_texts(stim_dir, code2id)
        mf_path = an / "manifest_full.json"
        if mf_path.exists():
            cal = json.load(open(mf_path))["length_caliper"]
        else:
            import yaml
            cal = yaml.safe_load(open(stim_dir.parents[2] / "config.yaml"))["optionsets"]["length_caliper"]
        main_texts = {t: set(St.loc[list(r.main_samples), "text_norm"]) for t, r in O.iterrows()}
        for r in S[S.qc_reason.isna()].itertuples():
            o = O.loc[r.target_id]
            if abs(len(r.text_norm) - o.real_len) / o.real_len > cal or r.text_norm in main_texts[r.target_id]:
                continue
            real_id, sid = o.real_stim, f"pool_{r.target_id}_{r.model_id}_{r.sample_idx}"
            key = f"pool|{r.target_id}|{sid}"
            b = blocks[r.target_id]
            items[key] = dict(item_key=key, item_set="pool", block_id=b["block_id"], window=b["window"],
                              full=b["full"], role="pool", target_id=r.target_id,
                              options={real_id: St.loc[real_id, "text_norm"], sid: r.text_norm})
    return items, instances


def requests_for(item: dict, context: str, instructions: str, max_q: int, model: str) -> List[dict]:
    """All option orders of one item as choice questions, max_q questions per request (Jev allows 8)."""
    state = "Passage from a story:\n\n" + ((item["full"] or item["window"]) if context == "full" else item["window"])
    perms = list(itertools.permutations(sorted(item["options"])))
    qs = {f"p{j:02d}": dict(type="choice", instructions=instructions,
                            criteria={LETTERS[k]: item["options"][s] for k, s in enumerate(order)})
          for j, order in enumerate(perms)}
    keys = list(qs)
    return [dict(item_key=item["item_key"], perms={k: perms[int(k[1:])] for k in keys[c:c + max_q]},
                 body=dict(state=state, model=model, questions={k: qs[k] for k in keys[c:c + max_q]}))
            for c in range(0, len(keys), max_q)]


class Client:
    def __init__(self, base_url: str, api_key_env: str | None, timeout: float = 120, retries: int = 5):
        import requests
        self.s, self.url, self.timeout, self.retries = requests.Session(), base_url.rstrip("/") + "/v1/systemone", timeout, retries
        key = os.environ.get(api_key_env) if api_key_env else None
        self.headers = {"content-type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def __call__(self, req: dict) -> dict:
        for attempt in range(self.retries):
            r = self.s.post(self.url, json=req["body"], headers={**self.headers, "Idempotency-Key": req["idem"]},
                            timeout=self.timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt); continue
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        raise RuntimeError(f"gave up after {self.retries} retries")


def mock_answer(req: dict, seed: int) -> dict:
    """Fake answers with a mild position-A bias, for pipeline tests only."""
    rng = np.random.default_rng(abs(hash((req["item_key"], seed))) % 2**32)
    ans = {}
    for q, spec in req["body"]["questions"].items():
        names = list(spec["criteria"])
        p = rng.dirichlet(np.ones(len(names)) * 2); p[0] += 0.1; p /= p.sum()
        ans[q] = dict(type="choice", choice=names[int(p.argmax())], probabilities=dict(zip(names, p.round(4).tolist())))
    return dict(answers=ans, model="mock")


def score(items: dict, context: str, instructions: str, max_q: int, model: str, call: Callable, workers: int) -> pd.DataFrame:
    """-> one row per (item, order, position): stim_id and probability."""
    reqs = [r for it in items.values() for r in requests_for(it, context, instructions, max_q, model)]
    for i, r in enumerate(reqs):
        r["idem"] = f"{r['item_key']}|{context}|{i}"

    def run(r):
        res = call(r)
        return [dict(item_key=r["item_key"], perm=q, order="+".join(order), position=pos, stim_id=sid,
                     prob=float(res["answers"][q]["probabilities"][LETTERS[pos]]), served_model=res.get("model"))
                for q, order in r["perms"].items() for pos, sid in enumerate(order)]

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for k, out in enumerate(ex.map(run, reqs)):
            rows += out
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(reqs)} requests", flush=True)
    return pd.DataFrame(rows)


def option_table(P: pd.DataFrame, items: dict, real_ids: set) -> pd.DataFrame:
    """Order-averaged probability per (item, option), its spread over orders, and whether the option is the real turn."""
    g = P.groupby(["item_key", "stim_id"]).prob
    T = pd.DataFrame({"p_mean": g.mean(), "p_sd_over_orders": g.std(ddof=0), "n_orders": g.size()}).reset_index()
    for c in ("item_set", "role", "target_id"):
        T[c] = T.item_key.map(lambda k: items[k][c])
    T["is_real"] = T.stim_id.isin(real_ids)
    return T


def simulate(P: pd.DataFrame, instances: list, runs: int, tag: str, seed: int) -> pd.DataFrame:
    """Judge respondents take every frozen list: seeded order per trial, choice sampled for exactly that order."""
    by = {k: g for k, g in P.groupby(["item_key", "order"])}
    rows = []
    for run in range(runs):
        for inst in instances:
            rng = np.random.default_rng([seed, run, inst["list_id"], inst["block_index"], inst["trial_in_block"]])
            order = list(rng.permutation(inst["stim_ids"]))
            g = by[(inst["item_key"], "+".join(order))].sort_values("position")
            p = g.prob.to_numpy(); p = p / p.sum()
            pos = int(rng.choice(len(order), p=p))
            rows.append(dict(respondent_id=f"judge_{tag}_{run:02d}", platform="judge", list_id=inst["list_id"],
                             block_index=inst["block_index"], trial_in_block=inst["trial_in_block"],
                             trial_global_index=inst["block_index"], trial_role=inst["role"],
                             target_id=inst["target_id"], set_size=len(order),
                             options=[dict(stim_id=s, position=i) for i, s in enumerate(order)],
                             choice_stim_id=order[pos], choice_position=pos, choice_prob=float(p[pos]),
                             item_key=inst["item_key"]))
    return pd.DataFrame(rows)


def target_table(T: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Per target: P(real) on the frozen trial and averaged over the pool, with target type and generator model."""
    R = T[T.is_real]
    fr = R[R.item_set == "frozen"].groupby("target_id").p_mean.mean().rename("p_real_frozen")
    po = R[R.item_set == "pool"].groupby("target_id").p_mean.agg(["mean", "size"]).rename(
        columns={"mean": "p_real_pool", "size": "n_pool"})
    tt = targets.set_index("target_id")[["target_type", "gen_main", "llm_type", "story_id"]]
    return tt.join(fr).join(po).reset_index()


def summarise(T: pd.DataFrame, P: pd.DataFrame, targets: pd.DataFrame, models: dict) -> dict:
    """Real-turn preference vs chance (.5) by item set, target type and generator model; position bias; agreement."""
    from math import comb

    def sign_p(x):                       # two-sided exact sign test of P(real) against .5 across targets
        k, n = int((x > .5).sum()), int((x != .5).sum())
        return None if n < 5 else min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
    TT = target_table(T, targets)
    TT["gen_model"] = TT.gen_main.astype(str).map(lambda k: models.get(k, {}).get("id", k))
    out = {"n_items": int(T.item_key.nunique()), "n_targets": int(TT.target_id.nunique())}
    for col in ("p_real_frozen", "p_real_pool"):
        if TT[col].notna().any():
            d = {}
            for tt, g in TT.groupby("target_type"):
                x = g[col].dropna()
                d[tt] = dict(mean=round(float(x.mean()), 4), share_above_half=round(float((x > .5).mean()), 3),
                             n_targets=int(len(x)), sign_test_p_vs_half=sign_p(x))
            d["by_generator_model"] = TT.groupby("gen_model")[col].mean().round(4).to_dict()
            out[col] = d
    if TT.p_real_frozen.notna().sum() > 3 and TT.p_real_pool.notna().sum() > 3:
        x = TT.dropna(subset=["p_real_frozen", "p_real_pool"])
        out["frozen_vs_pool_rho"] = round(float(x.p_real_frozen.rank().corr(x.p_real_pool.rank())), 3)  # Spearman, no scipy
    out["position_bias"] = P.groupby("position").prob.mean().round(4).to_dict()
    out["order_sensitivity_mean_sd"] = round(float(T.p_sd_over_orders.mean()), 4)
    out["per_target"] = TT.round(4).to_dict("records")
    return out
