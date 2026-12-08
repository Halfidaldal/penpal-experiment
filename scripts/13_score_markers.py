"""A7: the EMNLP markers for every option of the frozen stimuli, on the text readers see.

Steps (as in EMNLP, surprisal and embeddings need separate environments: Gemma 4 needs transformers >= 5.5,
the embedding stack < 5.0):
  --step prepare    (local, needs data/interim): per target, the story's turns before the target as readers see them
                    (display text, same cleaning as the prefix builder) -> data/markers/<version>/context.parquet
  --step surprisal  (GPU, transformers >= 5.5) -> part_surprisal.parquet
  --step embed      (GPU, transformers < 5, sentence-transformers) -> part_embed.parquet
  --step merge      -> data/markers/<version>/markers.parquet, one row per stim_id

Markers (definitions follow penpal-emnlp-acl; --emnlp-src points at its src/):
  surp_ctx_<scorer>   s(T | C): mean bits/token given BOS + "Speaker:" + the prior turns, each tokenised on its own
                      and concatenated (nes.novelty.calc_sentence_surprisal, the EMNLP context construction)
  surp_bos_<scorer>   s(T | BOS + "Speaker:")
  novelty_<scorer>    surp_ctx - surp_bos
  sem_dist_prev       1 - cosine(option, previous turn), QZhou-Embedding, normalised (EMNLP lag-1 distance)
  valence, valence_prev, valence_mismatch = |valence - valence_prev|   (nes.sentiment.ValenceProjector)
Option text = text_norm without the trailing " …" the display adds. The frozen stimuli folder is not touched.
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, interim_dir, rpath, stimuli_dir  # noqa: E402


def extra(ap):
    ap.add_argument("--step", choices=["prepare", "surprisal", "embed", "merge"], required=True)
    ap.add_argument("--emnlp-src", default="../penpal-emnlp-acl/src")
    ap.add_argument("--scorers", default="google/gemma-4-31B,google/gemma-4-12B")
    ap.add_argument("--embedder", default="Kingsoft-LLM/QZhou-Embedding")
    ap.add_argument("--sentiment-model", default="paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--sentiment-vector", default=None, help="default: <emnlp-src>/nes/data/Sentiment.csv")


def prior_turns(story_turns: pd.DataFrame, target_index: int):
    """The turns before the target as readers see them (mirrors targets.prefix_texts, kept as a list)."""
    from reception_pipeline.targets import _cap_first, normalize_typography
    prior = story_turns[story_turns.turn_index < target_index].sort_values("turn_index")
    texts = [normalize_typography(str(t)) for t in prior.text_display if str(t).strip()]
    if not texts:
        return []
    texts[0] = _cap_first(re.sub(r"^This is the story of\s+", "", texts[0], flags=re.I))
    cleaned = [texts[0]]
    for t in texts[1:]:
        m = re.match(r"^([,.;:!?]+)\s*(.*)$", t)
        if m:
            cleaned[-1] = cleaned[-1].rstrip() + m.group(1)
            if m.group(2).strip():
                cleaned.append(m.group(2).strip())
        else:
            cleaned.append(t)
    return cleaned


def prepare(cfg):
    turns = pd.read_parquet(interim_dir(cfg) / "turns.parquet")
    targets = pd.read_parquet(stimuli_dir(cfg) / "analysis" / f"targets_{cfg['version']}.parquet")
    rows = []
    for t in targets.itertuples():
        pt = prior_turns(turns[turns.story_id == t.story_id], t.turn_index)
        joined = " ".join(pt)
        rows.append(dict(target_id=t.target_id, turns=pt, prev_turn=pt[-1] if pt else "",
                         matches_display=(joined == t.full_prefix_text)))
    C = pd.DataFrame(rows)
    print(f"{len(C)} targets; joined turns equal the displayed prefix for {C.matches_display.mean():.0%}")
    return C


def options(cfg, out):
    C = pd.read_parquet(out / "context.parquet").set_index("target_id")
    S = pd.read_parquet(stimuli_dir(cfg) / "analysis" / f"stimuli_{cfg['version']}.parquet")
    S = S[["stim_id", "target_id", "is_real", "author_type", "model_id", "text_norm"]].copy()
    S["text"] = S.text_norm.str.replace(r"\s*…$", "", regex=True).str.strip()
    S["prev_turn"] = S.target_id.map(C.prev_turn)
    return S.drop(columns=["text_norm"]), C


def surprisal(cfg, args, out):
    import torch
    sys.path.insert(0, str(Path(args.emnlp_src).resolve()))
    from nes.novelty import ANCHOR_TEXT, calc_sentence_surprisal, load_language_model
    S, C = options(cfg, out)

    for name in [s.strip() for s in args.scorers.split(",") if s.strip()]:
        tag = name.split("/")[-1].lower().replace("gemma-4-", "g").replace("-", "")
        tok, model = load_language_model(name)
        bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        base = ([bos] if bos is not None else []) + tok(ANCHOR_TEXT, add_special_tokens=False)["input_ids"]
        ctx_ids = {tid: base + [i for t in r.turns for i in tok(t, add_special_tokens=False)["input_ids"]]
                   for tid, r in C.iterrows()}
        ctx, bas, ntok = [], [], []
        for k, r in enumerate(S.itertuples()):
            ids = tok(r.text, add_special_tokens=False)["input_ids"]
            ctx.append(calc_sentence_surprisal(ctx_ids[r.target_id], ids, model)[0])
            bas.append(calc_sentence_surprisal(base, ids, model)[0])
            ntok.append(len(ids))
            if k % 200 == 0:
                print(f"  {tag}: {k}/{len(S)}", flush=True)
        S[f"surp_ctx_{tag}"], S[f"surp_bos_{tag}"] = ctx, bas
        S[f"novelty_{tag}"] = S[f"surp_ctx_{tag}"] - S[f"surp_bos_{tag}"]
        S[f"n_tok_{tag}"] = ntok
        del model
        torch.cuda.empty_cache()
        print(f"done {name}", flush=True)
    return S


def embed(cfg, args, out):
    import numpy as np
    sys.path.insert(0, str(Path(args.emnlp_src).resolve()))
    from nes.sentiment import ValenceProjector
    from nes.embeddings import embed_story_columns
    S, _ = options(cfg, out)
    E = pd.DataFrame({"opt": S.text, "prev": S.prev_turn})
    _, emb = embed_story_columns(E, ["opt", "prev"], args.embedder, batch_size=8)
    S["sem_dist_prev"] = 1 - np.sum(emb["opt"] * emb["prev"], axis=1)
    vec = args.sentiment_vector or str(Path(args.emnlp_src) / "nes" / "data" / "Sentiment.csv")
    vp = ValenceProjector(args.sentiment_model, vec)
    S["valence"], S["valence_prev"] = vp.score(S.text.tolist()), vp.score(S.prev_turn.tolist())
    S["valence_mismatch"] = (S.valence - S.valence_prev).abs()
    return S


def main():
    cfg, args = cli_config(__doc__, extra)
    out = rpath(cfg, "data/markers") / cfg["version"]
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "prepare":
        prepare(cfg).to_parquet(out / "context.parquet", index=False)
    elif args.step == "surprisal":
        surprisal(cfg, args, out).to_parquet(out / "part_surprisal.parquet", index=False)
    elif args.step == "embed":
        embed(cfg, args, out).to_parquet(out / "part_embed.parquet", index=False)
    else:
        A = pd.read_parquet(out / "part_surprisal.parquet")
        B = pd.read_parquet(out / "part_embed.parquet")
        M = A.merge(B[["stim_id", "sem_dist_prev", "valence", "valence_prev", "valence_mismatch"]], on="stim_id",
                    validate="1:1")
        M.to_parquet(out / "markers.parquet", index=False)
        print(f"{len(M)} options, {M.target_id.nunique()} targets")
        print(M.select_dtypes("number").describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
