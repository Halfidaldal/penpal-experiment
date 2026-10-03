"""
A1: read-only export of the round-1 Firestore collections via the REST API,
authenticated with `gcloud auth print-access-token`. Writes one JSONL file per
collection with plain Python values, so later steps never need credentials.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import requests

API = "https://firestore.googleapis.com/v1"


def _token() -> str:
    return subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()


def _value(v: Dict[str, Any]) -> Any:
    """Firestore REST typed value -> Python."""
    if "stringValue" in v:
        return v["stringValue"]
    if "integerValue" in v:
        return int(v["integerValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "booleanValue" in v:
        return v["booleanValue"]
    if "timestampValue" in v:
        return v["timestampValue"]
    if "nullValue" in v:
        return None
    if "arrayValue" in v:
        return [_value(x) for x in v["arrayValue"].get("values", [])]
    if "mapValue" in v:
        return {k: _value(x) for k, x in v["mapValue"].get("fields", {}).items()}
    if "referenceValue" in v:
        return v["referenceValue"]
    return None


def _doc(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: _value(v) for k, v in d.get("fields", {}).items()}
    out["_id"] = d["name"].rsplit("/", 1)[-1]
    out["_path"] = d["name"].split("/documents/", 1)[-1]
    out["_create_time"] = d.get("createTime")
    out["_update_time"] = d.get("updateTime")
    return out


def iter_collection(project: str, path: str, token: str, page_size: int = 300) -> Iterator[Dict[str, Any]]:
    url = f"{API}/projects/{project}/databases/(default)/documents/{path}"
    params: Dict[str, Any] = {"pageSize": page_size}
    while True:
        r = requests.get(url, params=params, headers={"Authorization": f"Bearer {token}"}, timeout=60)
        r.raise_for_status()
        body = r.json()
        for d in body.get("documents", []):
            yield _doc(d)
        nxt = body.get("nextPageToken")
        if not nxt:
            break
        params["pageToken"] = nxt


def export(project: str, collections: Dict[str, str], out_dir: Path,
           hh_session_ids: Optional[set] = None) -> Dict[str, int]:
    """Export HA stories/turns and HH sessions (+ turns subcollections)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    token = _token()
    counts: Dict[str, int] = {}

    for key in ("ha_stories", "ha_turns", "hh_sessions"):
        name = collections[key]
        rows = list(iter_collection(project, name, token))
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = len(rows)

    # HH turns: one subcollection per session. Only fetch the sessions we need.
    sessions = [json.loads(l) for l in open(out_dir / f"{collections['hh_sessions']}.jsonl")]
    turns_path = out_dir / f"{collections['hh_sessions']}__turns.jsonl"
    n = 0
    with open(turns_path, "w") as f:
        for s in sessions:
            if hh_session_ids is not None and s["_id"] not in hh_session_ids:
                continue
            for t in iter_collection(project, f"{collections['hh_sessions']}/{s['_id']}/turns", token):
                t["session_id"] = s["_id"]
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
                n += 1
    counts[turns_path.stem] = n
    return counts
