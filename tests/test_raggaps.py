import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from raggaps.analyze import Settings, Topic, analyse, cluster, set_synonyms, signals, tokens, Vectoriser
from raggaps.cli import main
from raggaps.load import Event, read_log, to_event

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _reset():
    set_synonyms(None)
    yield
    set_synonyms(None)


def E(q, score=0.8, n=5, fb=0, refused=False, ts=0, user="u1", clicked=None):
    return Event(q, T0 + timedelta(hours=ts), user, score, n, clicked, fb, refused)


def test_field_aliases_scores_feedback_and_refusal():
    e = to_event({"question": "  vpn   setup ", "similarities": "[0.4, 0.7]", "thumbs": "down",
                  "response": "I couldn't find that in the documents.", "timestamp": 1764547200})
    assert e.query == "vpn setup" and e.top_score == 0.7 and e.n_results == 2
    assert e.feedback == -1 and e.refused and e.ts.year == 2025
    assert to_event({"query": "x", "rating": 5}).feedback == 1
    assert to_event({"query": ""}) is None


def test_read_jsonl_and_csv_count_bad_rows(tmp_path):
    j = tmp_path / "a.jsonl"
    j.write_text('{"query": "a", "score": 0.3}\nnot json\n{"query": ""}\n')
    events, bad = read_log(j)
    assert len(events) == 1 and bad == 2
    c = tmp_path / "a.csv"
    c.write_text("Query,Top_Score,Clicked\nreset password,0.8,yes\n")
    events, _ = read_log(c)
    assert events[0].top_score == 0.8 and events[0].clicked is True


def test_signals():
    assert signals(E("q", n=0), 0.5) == ["zero_results"]
    assert signals(E("q", score=0.3), 0.5) == ["low_score"]
    assert signals(E("q", score=0.3), None) == []
    assert set(signals(E("q", fb=-1, refused=True), 0.5)) == {"refused", "negative"}


def test_stemming_and_synonyms_join_wordings():
    assert tokens("Reset my passwords") == tokens("password reset")[::-1]
    set_synonyms({"parental": ["paternity"]})
    assert tokens("paternity leave") == tokens("parental leave")


def test_clustering_groups_paraphrases_and_separates_topics():
    qs = {"parental leave policy": 5, "how long is parental leave": 3, "vpn not connecting": 4, "vpn setup on mac": 2}
    vec = Vectoriser(list(qs))
    groups = [set(c["members"]) for c in cluster(__import__("collections").Counter(qs), vec, 0.3)]
    assert {"parental leave policy", "how long is parental leave"} in groups
    assert not any("vpn setup on mac" in g and "parental leave policy" in g for g in groups)


def test_content_gap_vs_retrieval_gap():
    ev = [E("parental leave policy", n=0, ts=i) for i in range(6)]
    ev += [E("claim my wifi bill", score=0.2, ts=i) for i in range(4)]
    ev += [E("claim wifi bill reimbursement", score=0.9, ts=i) for i in range(4)]
    ev += [E("vpn setup", ts=i) for i in range(30)]
    r = analyse(ev, Settings(score_threshold=0.5))
    kinds = {t.label.split(" / ")[0]: t.kind for t in r.topics}
    by = {t.kind: t for t in r.topics}
    assert by["content_gap"].gap_events == 6 and "parental" in by["content_gap"].label
    assert by["retrieval_gap"].ok_queries and 0.2 < by["retrieval_gap"].gap_rate < 0.7
    assert {"RG02", "RG03"} <= {f["code"] for f in r.findings}, kinds


def test_rising_needs_significance():
    t = Topic("x", [])
    t.first_half, t.second_half = 3, 11
    assert not t.rising  # p ~ 0.03, could be chance
    t.first_half, t.second_half = 2, 20
    assert t.rising
    t.first_half, t.second_half = 0, 4
    assert not t.rising  # too few


def test_auto_threshold_and_notice():
    ev = [E(f"common question {i % 3}", score=0.5 + i / 100) for i in range(40)]
    r = analyse(ev)
    assert r.threshold_source.startswith("auto") and r.threshold == pytest.approx(0.56)
    assert any(f["code"] == "RG05" for f in r.findings)
    assert analyse(ev[:10]).threshold is None


def test_empty_log_rejected():
    with pytest.raises(ValueError):
        analyse([])


def test_cli_outputs_and_exit_codes(tmp_path):
    log = tmp_path / "q.jsonl"
    rows = [{"query": "parental leave policy", "scores": []}] * 5 + [{"query": "vpn setup", "score": 0.9}] * 5
    log.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "r"
    assert main([str(log), "--json", f"{out}.json", "--md", f"{out}.md", "--csv", f"{out}.csv"]) == 0
    d = json.loads(Path(f"{out}.json").read_text())
    assert d["failed"] == 5 and d["topics"][0]["type"] == "content_gap"
    assert "parental leave policy" in Path(f"{out}.csv").read_text()
    assert main([str(log), "--fail-on-gap-rate", "0.3"]) == 1
    assert main([str(tmp_path / "missing.jsonl")]) == 2


def test_example_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "q.jsonl"
    subprocess.run([sys.executable, str(root / "examples" / "make_log.py"), str(log)], check=True)
    r = subprocess.run([sys.executable, "-m", "raggaps.cli", str(log), "--score-threshold", "0.5", "--synonyms",
                        str(root / "examples" / "synonyms.json"), "--json", str(tmp_path / "r.json")],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "r.json").read_text())
    labels = [t["label"] for t in d["topics"][:4]]
    assert any("parental" in l for l in labels) and any("portal" in l for l in labels)
    assert any(t["rising"] and "portal" in t["label"] for t in d["topics"])
