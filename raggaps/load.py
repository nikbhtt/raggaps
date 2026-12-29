"""Read retrieval query logs (JSONL or CSV) into a common record."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ALIASES = {
    "query": ("query", "question", "q", "search", "user_query", "prompt"),
    "ts": ("ts", "timestamp", "time", "created_at", "date"),
    "user": ("user", "user_id", "session", "session_id"),
    "top_score": ("top_score", "score", "max_score", "best_score"),
    "scores": ("scores", "retrieval_scores", "similarities"),
    "n_results": ("n_results", "num_results", "results", "hits", "result_count"),
    "clicked": ("clicked", "click", "opened_source", "citation_clicked"),
    "feedback": ("feedback", "thumbs", "rating", "vote"),
    "answer": ("answer", "response", "output"),
}

REFUSAL = re.compile(
    r"\b(i (do not|don't|could not|couldn't|can't|cannot) (find|see|locate|answer)|"
    r"no (relevant )?(information|documents?|results?) (was |were )?(found|available)|"
    r"not (mentioned|covered) in the (provided |available )?(context|documents?)|"
    r"i don't have (enough )?information|i'm not sure based on)\b", re.I)


@dataclass
class Event:
    query: str
    ts: datetime | None
    user: str
    top_score: float | None
    n_results: int | None
    clicked: bool | None
    feedback: int  # -1, 0, +1
    refused: bool


def _get(row: dict, key: str):
    for k in ALIASES[key]:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def _ts(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.replace(".", "", 1).isdigit()):
        x = float(v)
        return datetime.fromtimestamp(x / 1000 if x > 1e11 else x, tz=timezone.utc)
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _bool(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "t"):
        return True
    if s in ("0", "false", "no", "n", "f"):
        return False
    return None


def _feedback(v) -> int:
    if v is None:
        return 0
    s = str(v).strip().lower()
    if s in ("up", "+1", "1", "positive", "thumbs_up", "good", "helpful", "true"):
        return 1
    if s in ("down", "-1", "negative", "thumbs_down", "bad", "unhelpful", "false"):
        return -1
    try:
        x = float(s)  # 1-5 star ratings
        return 1 if x >= 4 else -1 if x <= 2 else 0
    except ValueError:
        return 0


def to_event(row: dict) -> Event | None:
    q = _get(row, "query")
    if not q or not str(q).strip():
        return None
    scores = _get(row, "scores")
    if isinstance(scores, str):
        try:
            scores = json.loads(scores)
        except ValueError:
            scores = None
    top = _get(row, "top_score")
    top = float(top) if top is not None else (max(scores) if scores else None)
    n = _get(row, "n_results")
    if isinstance(n, list):
        n = len(n)
    n = int(float(n)) if n is not None else (len(scores) if isinstance(scores, list) else None)
    ans = _get(row, "answer")
    return Event(
        query=" ".join(str(q).split()),
        ts=_ts(_get(row, "ts")),
        user=str(_get(row, "user") or ""),
        top_score=top,
        n_results=n,
        clicked=_bool(_get(row, "clicked")),
        feedback=_feedback(_get(row, "feedback")),
        refused=bool(ans and REFUSAL.search(str(ans))),
    )


def read_log(path: str | Path) -> tuple[list[Event], int]:
    """Return events and the number of rows skipped (blank query or bad JSON)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    rows, bad = [], 0
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
    else:
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad += 1
    events = []
    for r in rows:
        e = to_event({str(k).strip().lower(): v for k, v in r.items()}) if isinstance(r, dict) else None
        if e is None:
            bad += 1
        else:
            events.append(e)
    return events, bad
