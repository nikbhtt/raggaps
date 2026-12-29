"""Text, Markdown, JSON and CSV output for the gap list."""
from __future__ import annotations

import csv
import io
import json

from .analyze import Result

SEV = {"high": 3, "medium": 2, "low": 1, "info": 0}
KIND = {"content_gap": "missing content", "retrieval_gap": "retrieval/phrasing", "occasional": "occasional misses"}


def text(r: Result, top: int = 10, examples: int = 3) -> str:
    thr = f"{r.threshold:.3f} ({r.threshold_source})" if r.threshold is not None else r.threshold_source
    out = [f"raggaps: {r.n:,} queries, {r.gap_events:,} failed ({r.gap_events / r.n:.0%}); low-score threshold {thr}", ""]
    if r.topics:
        out.append(f"  {'#':>2} {'topic':<34} {'fails':>5} {'fail%':>6} {'users':>5}  type")
        for i, t in enumerate(r.topics[:top], 1):
            out.append(f"  {i:>2} {t.label[:34]:<34} {t.gap_events:>5} {t.gap_rate:>6.0%} {len(t.users):>5}  "
                       f"{KIND[t.kind]}{'  rising' if t.rising else ''}")
            for q, c in t.gap_queries.most_common(examples):
                out.append(f"       x {q}" + (f"  (x{c})" if c > 1 else ""))
            if t.kind == "retrieval_gap" and t.ok_queries:
                q = t.ok_queries.most_common(1)[0][0]
                same = q in t.gap_queries
                out.append(f"       ok {q}" + ("  (same wording also fails: unstable retrieval)" if same else ""))
        if len(r.topics) > top:
            out.append(f"  ... {len(r.topics) - top} more topics")
    if r.singletons:
        out.append(f"\n  {len(r.singletons)} one-off failed queries not grouped (see --csv)")
    if r.findings:
        out += ["", "Findings:"]
        for f in sorted(r.findings, key=lambda f: -SEV[f["severity"]]):
            out.append(f"  [{f['severity']:<6}] {f['code']} {f['message']}")
    return "\n".join(out) + "\n"


def as_dict(r: Result, examples: int = 5) -> dict:
    return {
        "queries": r.n, "failed": r.gap_events, "threshold": r.threshold, "threshold_source": r.threshold_source,
        "signals": dict(r.signal_totals), "no_click_rate": r.no_click_rate,
        "topics": [{
            "label": t.label, "terms": t.terms, "type": t.kind, "failed": t.gap_events, "total": t.all_events,
            "fail_rate": round(t.gap_rate, 4), "users": len(t.users), "signals": dict(t.signals),
            "rising": t.rising, "first_half": t.first_half, "second_half": t.second_half,
            "priority": round(t.weight, 2),
            "example_failed": [q for q, _ in t.gap_queries.most_common(examples)],
            "example_answered": [q for q, _ in t.ok_queries.most_common(examples)],
        } for t in r.topics],
        "ungrouped_failed": r.singletons, "findings": r.findings,
    }


def to_json(r: Result) -> str:
    return json.dumps(as_dict(r), indent=2)


def markdown(r: Result) -> str:
    d = as_dict(r)
    out = ["# Content gaps from RAG query logs", "",
           f"{d['queries']:,} queries, {d['failed']:,} failed ({d['failed'] / d['queries']:.0%}).", "",
           "| # | Topic | Type | Failed | Fail rate | Users | Example failed queries |", "|---:|---|---|---:|---:|---:|---|"]
    for i, t in enumerate(d["topics"], 1):
        ex = "<br>".join(q.replace("|", "\\|") for q in t["example_failed"][:3])
        out.append(f"| {i} | {t['label']} | {KIND[t['type']]}{' (rising)' if t['rising'] else ''} | {t['failed']} | "
                   f"{t['fail_rate']:.0%} | {t['users']} | {ex} |")
    if d["findings"]:
        out += ["", "## Findings", ""]
        for f in sorted(d["findings"], key=lambda f: -SEV[f["severity"]]):
            out.append(f"- **{f['code']}** ({f['severity']}): {f['message']}")
    return "\n".join(out) + "\n"


def to_csv(r: Result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["topic", "type", "query", "count"])
    for t in r.topics:
        for q, c in t.gap_queries.most_common():
            w.writerow([t.label, t.kind, q, c])
    for q in r.singletons:
        w.writerow(["", "ungrouped", q, 1])
    return buf.getvalue()
