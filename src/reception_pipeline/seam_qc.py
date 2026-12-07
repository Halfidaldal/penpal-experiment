"""
Automated grammatical/syntactical seam QC (using Gemini 3.1 Flash-Lite via the
official google-genai SDK) and surface-feature confound audit.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .normalize import ends_on_function_word, normalize_typography

SEAM_SYSTEM_PROMPT = """You are a strict syntactic and grammatical quality-control judge for a reading experiment.
You are given the preceding CONTEXT of a story and a short CONTINUATION passage that immediately follows it.
Note: The CONTINUATION intentionally cuts off at the end (often mid-sentence, ending with " …"). Do NOT penalize an unfinished ending at the end of the continuation.

Check ONLY these two things:
1. seam_ok (boolean): Does the very beginning of CONTINUATION join grammatically, syntactically, and orthographically onto the very end of CONTEXT?
   - Flag false if CONTEXT ends mid-sentence (without .!?) and CONTINUATION abruptly starts an unrelated capitalized sentence instead of continuing the clause.
   - Flag false if CONTEXT ends with a full stop (.!?) and CONTINUATION starts with a lowercase letter.
   - Flag false if there is a missing word, duplicated boundary word, or broken grammar right at the join between CONTEXT and CONTINUATION.
2. grammar_ok (boolean): Inside CONTINUATION itself, is the text free of obvious spelling mistakes, garbled syntax, or broken internal punctuation?

Return JSON only:
{"seam_ok": true, "grammar_ok": true, "reason": ""}"""


def _pair_hash(window: str, cont: str) -> str:
    w = normalize_typography(window)
    c = normalize_typography(cont)
    return hashlib.sha256(f"{w}||{c}".encode("utf-8")).hexdigest()[:20]


class GeminiSeamChecker:
    """Official Gemini API client using google-genai and gemini-3.1-flash-lite."""

    def __init__(self, cfg: Dict):
        from google import genai
        from google.genai import types

        scfg = cfg.get("seam_qc", {})
        self.model = scfg.get("model", "gemini-3.1-flash-lite")
        env_key = scfg.get("env_key", "GEMINI_API_KEY")
        api_key = os.environ.get(env_key) or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(f"Missing {env_key} in environment / .env for GeminiSeamChecker")
        self.client = genai.Client(api_key=api_key)
        self.types = types

    def __call__(self, window: str, continuation: str) -> Dict[str, object]:
        prompt = f"CONTEXT:\n{window}\n\nCONTINUATION:\n{continuation}"
        for attempt in range(5):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self.types.GenerateContentConfig(
                        system_instruction=SEAM_SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                data = json.loads(resp.text or "{}")
                seam_ok = bool(data.get("seam_ok", True))
                grammar_ok = bool(data.get("grammar_ok", True))
                reason = str(data.get("reason", "") or "").strip()
                return {
                    "seam_ok": seam_ok,
                    "grammar_ok": grammar_ok,
                    "ok": seam_ok and grammar_ok,
                    "reason": reason,
                }
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        return {"seam_ok": True, "grammar_ok": True, "ok": True, "reason": ""}


def run_seam_qc(
    pairs: List[Tuple[str, str, str]],
    cfg: Dict,
    checkpoint: Path,
    checker: Optional[GeminiSeamChecker] = None,
) -> Dict[str, Dict[str, object]]:
    """
    Evaluate (item_id, window_text, continuation_text) pairs with Gemini 3.1 Flash-Lite.
    Resumable via `checkpoint` (seam_qc.jsonl).
    If GEMINI_API_KEY is not set and `checker` is None, returns cached entries only.
    """
    cache: Dict[str, Dict[str, object]] = {}
    if checkpoint.exists():
        for line in open(checkpoint):
            try:
                r = json.loads(line)
                cache[r["pair_hash"]] = r
            except (json.JSONDecodeError, KeyError):
                continue

    todo: List[Tuple[str, str, str, str]] = []
    seen_hashes = set(cache.keys())
    for item_id, window, cont in pairs:
        h = _pair_hash(window, cont)
        if h not in seen_hashes:
            seen_hashes.add(h)
            todo.append((h, item_id, window, cont))

    if todo:
        scfg = cfg.get("seam_qc", {})
        env_key = scfg.get("env_key", "GEMINI_API_KEY")
        has_key = bool(os.environ.get(env_key) or os.environ.get("GOOGLE_API_KEY"))
        if checker is None and not has_key:
            return {
                item_id: cache[_pair_hash(w, c)]
                for item_id, w, c in pairs
                if _pair_hash(w, c) in cache
            }
        checker = checker or GeminiSeamChecker(cfg)
        workers = int(scfg.get("workers", 8))
        lock = threading.Lock()
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint, "a") as f:
            def work(job):
                h, item_id, w, c = job
                res = checker(w, c)
                rec = {
                    "pair_hash": h,
                    "item_id": item_id,
                    "seam_ok": res["seam_ok"],
                    "grammar_ok": res["grammar_ok"],
                    "ok": res["ok"],
                    "reason": res["reason"],
                }
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                return rec

            from tqdm import tqdm
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(work, j) for j in todo]
                for fut in tqdm(as_completed(futs), total=len(futs), unit="pair", desc="gemini-seam-qc"):
                    r = fut.result()
                    cache[r["pair_hash"]] = r

    return {
        item_id: cache[_pair_hash(w, c)]
        for item_id, w, c in pairs
        if _pair_hash(w, c) in cache
    }


def _surface_features(text_norm: str, ellipsis: str = " …") -> np.ndarray:
    body = text_norm[: -len(ellipsis)] if ellipsis and text_norm.endswith(ellipsis) else text_norm
    words = body.split(" ") if body else []
    starts_lower = 1.0 if re.match(r"^[\"'(\s]*[a-z]", body) else 0.0
    starts_quote = 1.0 if body.startswith('"') or body.startswith("'") else 0.0
    ends_func = 1.0 if ends_on_function_word(text_norm, ellipsis) else 0.0
    odd_quotes = 1.0 if body.count('"') % 2 == 1 else 0.0
    n_commas = float(body.count(","))
    n_periods = float(body.count("."))
    n_quotes = float(body.count('"'))
    n_dashes = float(body.count("—") + body.count("–") + body.count(" - "))
    return np.array([
        float(len(text_norm)),
        float(len(words)),
        starts_lower,
        starts_quote,
        ends_func,
        odd_quotes,
        n_commas,
        n_periods,
        n_quotes,
        n_dashes,
    ], dtype=float)


def _auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float(np.mean((diffs > 0).astype(float) + 0.5 * (diffs == 0).astype(float)))


def _cv_ridge_auc(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> float:
    """5-fold cross-validated linear classifier AUC using only numpy."""
    if len(y) < 10 or len(np.unique(y)) < 2:
        return 0.5
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    preds = np.zeros(len(y), dtype=float)
    folds = np.array_split(idx, min(n_splits, len(y)))
    for test_idx in folds:
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False
        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te = X[test_idx]
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        Z_tr_b = np.hstack([np.ones((len(Z_tr), 1)), Z_tr])
        Z_te_b = np.hstack([np.ones((len(Z_te), 1)), Z_te])
        reg = np.eye(Z_tr_b.shape[1]) * 1.0
        reg[0, 0] = 0.0
        w = np.linalg.solve(Z_tr_b.T @ Z_tr_b + reg, Z_tr_b.T @ y_tr)
        preds[test_idx] = Z_te_b @ w
    return round(_auc_score(y, preds), 4)


def surface_confound_audit(stims_df: pd.DataFrame, ellipsis: str = " …") -> Dict[str, object]:
    """
    Compare surface/syntactic feature distributions between real turns and AI
    alternatives (target-balanced) and compute cross-validated AUC of a
    boundary/formatting classifier and full surface classifier on 1-to-1 target pairs.
    """
    if stims_df.empty:
        return {}
    df = stims_df[stims_df.kind.isin(["real", "sample"])].copy()
    if df.empty:
        return {}

    feat_names = [
        "char_len", "word_count", "starts_lower", "starts_quote",
        "ends_func_word", "odd_quotes", "n_commas", "n_periods",
        "n_quotes", "n_dashes",
    ]
    boundary_idx = [0, 2, 3, 4, 5]

    real_vecs: List[np.ndarray] = []
    sample_mean_vecs: List[np.ndarray] = []
    sample_first_vecs: List[np.ndarray] = []
    sources: List[str] = []

    for _, grp in df.groupby("target_id", sort=True):
        reals = grp[grp.kind == "real"]
        samps = grp[grp.kind == "sample"]
        if reals.empty or samps.empty:
            continue
        r_vec = _surface_features(str(reals.iloc[0].text_norm), ellipsis)
        s_mat = np.vstack([_surface_features(str(t), ellipsis) for t in samps.text_norm])
        real_vecs.append(r_vec)
        sample_mean_vecs.append(s_mat.mean(axis=0))
        sample_first_vecs.append(s_mat[0])
        sources.append(str(reals.iloc[0].source))

    if not real_vecs:
        return {}

    X_real = np.vstack(real_vecs)
    X_smean = np.vstack(sample_mean_vecs)
    X_sfirst = np.vstack(sample_first_vecs)

    by_kind = {
        "real": {name: round(float(val), 4) for name, val in zip(feat_names, X_real.mean(axis=0))},
        "sample": {name: round(float(val), 4) for name, val in zip(feat_names, X_smean.mean(axis=0))},
    }

    X_pair = np.vstack([X_real, X_sfirst])
    y_pair = np.array([1] * len(X_real) + [0] * len(X_sfirst), dtype=int)
    X_bound = X_pair[:, boundary_idx]

    bound_auc_by_src: Dict[str, float] = {}
    full_auc_by_src: Dict[str, float] = {}
    src_arr = np.array(sources + sources)
    for src in sorted(set(sources)):
        m = src_arr == src
        bound_auc_by_src[src] = _cv_ridge_auc(X_bound[m], y_pair[m])
        full_auc_by_src[src] = _cv_ridge_auc(X_pair[m], y_pair[m])

    return {
        "feature_means": by_kind,
        "boundary_classifier_auc_overall": _cv_ridge_auc(X_bound, y_pair),
        "boundary_classifier_auc_by_type": bound_auc_by_src,
        "surface_classifier_auc_overall": _cv_ridge_auc(X_pair, y_pair),
        "surface_classifier_auc_by_type": full_auc_by_src,
    }
