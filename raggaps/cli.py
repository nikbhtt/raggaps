"""raggaps command line."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import report
import json

from .analyze import Settings, analyse, set_synonyms
from .load import read_log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="raggaps", description="Find the questions your RAG system can't answer, grouped into a content-gap list.")
    ap.add_argument("log", help="query log, .jsonl or .csv")
    ap.add_argument("--score-threshold", type=float, help="top retrieval score below which a query counts as low-confidence")
    ap.add_argument("--auto-percentile", type=float, default=0.15, help="percentile used when no threshold is given (default 0.15)")
    ap.add_argument("--similarity", type=float, default=0.35, help="cosine similarity needed to join a topic (default 0.35)")
    ap.add_argument("--min-cluster", type=int, default=2, help="failed queries needed to form a topic (default 2)")
    ap.add_argument("--synonyms", help='JSON file: {"canonical": ["word", ...]} for terms your users and documents spell differently')
    ap.add_argument("--top", type=int, default=10, help="topics shown in the text report")
    ap.add_argument("--md"); ap.add_argument("--json"); ap.add_argument("--csv")
    ap.add_argument("--fail-on-gap-rate", type=float, help="exit 1 when the share of failed queries is above this (e.g. 0.15)")
    a = ap.parse_args(argv)
    try:
        set_synonyms(json.loads(Path(a.synonyms).read_text(encoding="utf-8")) if a.synonyms else None)
        events, bad = read_log(a.log)
        res = analyse(events, Settings(a.score_threshold, a.auto_percentile, a.similarity, a.min_cluster))
    except (OSError, ValueError) as e:
        print(f"raggaps: {e}", file=sys.stderr)
        return 2
    if bad:
        print(f"raggaps: skipped {bad} unreadable rows", file=sys.stderr)
    print(report.text(res, a.top))
    for path, fn in ((a.md, report.markdown), (a.json, report.to_json), (a.csv, report.to_csv)):
        if path:
            Path(path).write_text(fn(res), encoding="utf-8")
    if a.fail_on_gap_rate is not None and res.gap_events / res.n > a.fail_on_gap_rate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
