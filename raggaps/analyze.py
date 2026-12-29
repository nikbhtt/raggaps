"""Flag failed queries, cluster them into topics and rank the gaps."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .load import Event

STOP = set("""a an the and or but if of to in on for with at by from as is are was were be been being do does did
how what when where which who whom why can could should would will shall may might must i me my we our you your it its
this that these those there here please tell show give find get need want about any some much many more most is am
not no yes vs via per into than then so just also does doesn't don't im i'm hi hello""".split())

WEIGHTS = {"zero_results": 1.0, "refused": 1.0, "negative": 1.0, "low_score": 0.7}


def stem(w: str) -> str:
    for suf in ("ization", "ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


SURFACE: dict[str, Counter] = defaultdict(Counter)
SYNONYMS: dict[str, str] = {}


def set_synonyms(mapping: dict[str, list[str]] | None) -> None:
    """mapping: canonical word -> list of words that mean the same in this knowledge base."""
    SYNONYMS.clear()
    for canon, words in (mapping or {}).items():
        for w in words:
            SYNONYMS[w.lower()] = canon.lower()


def tokens(q: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", q.lower()):
        w = SYNONYMS.get(w, w)
        if w in STOP or len(w) < 2:
            continue
        st = stem(w)
        SURFACE[st][w] += 1
        out.append(st)
    return out


def normalise(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def features(q: str) -> Counter:
    t = tokens(q)
    f = Counter(t)
    for a, b in zip(t, t[1:]):
        f[a + "_" + b] += 1
    for w in t:  # prefixes catch "reimburse"/"reimbursement" style variants the stemmer misses
        if len(w) >= 6:
            f["~" + w[:5]] += 0.5
    return f


@dataclass
class Settings:
    score_threshold: float | None = None
    auto_percentile: float = 0.15
    similarity: float = 0.35
    min_cluster: int = 2
    merge_factor: float = 0.8
    occasional_rate: float = 0.2
    examples: int = 5


@dataclass
class Topic:
    label: str
    terms: list
    gap_events: int = 0
    all_events: int = 0
    users: set = field(default_factory=set)
    signals: Counter = field(default_factory=Counter)
    gap_queries: Counter = field(default_factory=Counter)
    ok_queries: Counter = field(default_factory=Counter)
    first_half: int = 0
    second_half: int = 0
    weight: float = 0.0

    @property
    def gap_rate(self) -> float:
        return self.gap_events / self.all_events if self.all_events else 1.0

    occasional_rate: float = 0.2

    @property
    def kind(self) -> str:
        if self.ok_queries.total() == 0 or self.gap_rate >= 0.7:
            return "content_gap"
        return "retrieval_gap" if self.gap_rate >= self.occasional_rate else "occasional"

    @property
    def rising(self) -> bool:
        """Second half of the log holds significantly more failures than the first (one-sided binomial, p < 0.01).

        The halves are split at the median timestamp of all queries, so equal counts are expected under no change."""
        a, b = self.first_half, self.second_half
        n = a + b
        if b < 5 or b <= a:
            return False
        p = sum(math.comb(n, k) for k in range(a + 1)) / 2 ** n
        return p < 0.01


@dataclass
class Result:
    n: int
    threshold: float | None
    threshold_source: str
    gap_events: int
    signal_totals: Counter
    no_click_rate: float | None
    topics: list
    singletons: list
    findings: list


def signals(e: Event, thr: float | None) -> list[str]:
    s = []
    if e.n_results == 0:
        s.append("zero_results")
    elif thr is not None and e.top_score is not None and e.top_score < thr:
        s.append("low_score")
    if e.refused:
        s.append("refused")
    if e.feedback < 0:
        s.append("negative")
    return s


def pick_threshold(events: list[Event], st: Settings) -> tuple[float | None, str]:
    if st.score_threshold is not None:
        return st.score_threshold, "given"
    sc = sorted(e.top_score for e in events if e.top_score is not None and e.n_results != 0)
    if len(sc) < 20:
        return None, "none (fewer than 20 scored queries)"
    return sc[int(len(sc) * st.auto_percentile)], f"auto ({st.auto_percentile:.0%} percentile)"


def _cos(a: dict, b: dict, na: float, nb: float) -> float:
    if not na or not nb:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items()) / (na * nb)


class Vectoriser:
    def __init__(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(features(t)))
        self.n = max(len(texts), 1)
        self.idf = {k: math.log((1 + self.n) / (1 + v)) + 1 for k, v in df.items()}

    def __call__(self, text):
        v = {k: c * self.idf.get(k, math.log(1 + self.n) + 1) for k, c in features(text).items()}
        return v, math.sqrt(sum(x * x for x in v.values()))


def cluster(queries: Counter, vec: Vectoriser, sim: float) -> list[dict]:
    """Leader clustering over unique queries, most frequent first; centroids are running sums."""
    clusters = []
    for q, cnt in sorted(queries.items(), key=lambda kv: (-kv[1], kv[0])):
        v, n = vec(q)
        if not n:
            continue
        best, bs = None, 0.0
        for c in clusters:
            s = _cos(v, c["centroid"], n, c["norm"])
            if s > bs:
                best, bs = c, s
        if best is not None and bs >= sim:
            best["members"][q] = cnt
            for k, x in v.items():
                best["centroid"][k] = best["centroid"].get(k, 0.0) + x * cnt
            best["norm"] = math.sqrt(sum(x * x for x in best["centroid"].values()))
        else:
            clusters.append({"members": Counter({q: cnt}), "centroid": {k: x * cnt for k, x in v.items()}, "norm": n * cnt})
    return clusters


def merge(clusters: list[dict], sim: float) -> list[dict]:
    """Second pass: join clusters whose centroids are close, until nothing changes."""
    changed = True
    while changed:
        changed = False
        clusters.sort(key=lambda c: -c["members"].total())
        for i, a in enumerate(clusters):
            for b in clusters[i + 1:]:
                if _cos(a["centroid"], b["centroid"], a["norm"], b["norm"]) >= sim:
                    a["members"].update(b["members"])
                    for k, x in b["centroid"].items():
                        a["centroid"][k] = a["centroid"].get(k, 0.0) + x
                    a["norm"] = math.sqrt(sum(x * x for x in a["centroid"].values()))
                    clusters.remove(b)
                    changed = True
                    break
            if changed:
                break
    return clusters


def label(centroid: dict, k: int = 3) -> list[str]:
    words = [w for w, _ in sorted(centroid.items(), key=lambda kv: (-kv[1], kv[0])) if not w.startswith("~") and "_" not in w]
    return [SURFACE[w].most_common(1)[0][0] if SURFACE.get(w) else w for w in words[:k]]


def analyse(events: list[Event], st: Settings | None = None) -> Result:
    st = st or Settings()
    if not events:
        raise ValueError("no queries in the log")
    thr, src = pick_threshold(events, st)
    sig = [signals(e, thr) for e in events]
    gaps = [(e, s) for e, s in zip(events, sig) if s]
    totals = Counter(x for s in sig for x in s)
    clicks = [e.clicked for e in events if e.clicked is not None and not signals(e, thr)]
    no_click = (sum(1 for c in clicks if not c) / len(clicks)) if clicks else None

    gap_q = Counter(normalise(e.query) for e, _ in gaps)
    vec = Vectoriser(list({normalise(e.query) for e in events}))
    raw = merge(cluster(gap_q, vec, st.similarity), st.similarity * st.merge_factor)

    times = sorted(e.ts for e in events if e.ts)
    mid = times[len(times) // 2] if len(times) >= 4 else None

    topics, singletons = [], []
    for c in raw:
        if c["members"].total() < st.min_cluster:
            singletons.extend(c["members"].elements())
            continue
        t = Topic(" / ".join(label(c["centroid"])) or next(iter(c["members"])), label(c["centroid"], 6),
                  occasional_rate=st.occasional_rate)
        t._c = c  # centroid kept for assignment below
        topics.append(t)
    vecs = [(t, t._c["centroid"], t._c["norm"], set(t._c["members"])) for t in topics]
    for e, s in zip(events, sig):
        nq = normalise(e.query)
        v, n = vec(nq)
        best, bs = None, 0.0
        for t, cen, cn, members in vecs:
            sc = 1.0 if nq in members else _cos(v, cen, n, cn)
            if sc > bs:
                best, bs = t, sc
        if best is None or bs < st.similarity:
            continue
        best.all_events += 1
        if s:
            best.gap_events += 1
            best.gap_queries[e.query] += 1
            best.signals.update(s)
            best.weight += max(WEIGHTS[x] for x in s)
            if e.user:
                best.users.add(e.user)
            if mid and e.ts:
                if e.ts < mid:
                    best.first_half += 1
                else:
                    best.second_half += 1
        else:
            best.ok_queries[e.query] += 1
    for t in topics:
        del t._c
    topics = [t for t in topics if t.gap_events >= st.min_cluster]
    topics.sort(key=lambda t: (t.kind == "occasional", -t.weight, -t.gap_events, t.label))
    res = Result(len(events), thr, src, len(gaps), totals, no_click, topics, sorted(set(singletons)), [])
    res.findings = findings(res, st)
    return res


def findings(r: Result, st: Settings) -> list[dict]:
    f = []
    add = lambda c, s, m: f.append({"code": c, "severity": s, "message": m})
    if r.gap_events:
        add("RG01", "high" if r.gap_events / r.n >= 0.2 else "medium",
            f"{r.gap_events:,} of {r.n:,} queries ({r.gap_events / r.n:.0%}) failed: "
            + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in r.signal_totals.most_common()))
    content = [t for t in r.topics if t.kind == "content_gap"]
    if content:
        add("RG02", "high", f"{len(content)} topic{'s are' if len(content) != 1 else ' is'} missing from the knowledge base (almost every phrasing fails): "
            + "; ".join(f"{t.label} ({t.gap_events})" for t in content[:5]))
    retr = [t for t in r.topics if t.kind == "retrieval_gap"]
    if retr:
        add("RG03", "medium", f"{len(retr)} topic{'s are' if len(retr) != 1 else ' is'} answered for some phrasings but not others; add synonyms, "
            "query rewriting or better chunk titles: " + "; ".join(f"{t.label} ({t.gap_rate:.0%} fail)" for t in retr[:5]))
    rising = [t for t in r.topics if t.rising]
    if rising:
        add("RG04", "medium", "gap topics growing in the second half of the log: "
            + "; ".join(f"{t.label} ({t.first_half} -> {t.second_half})" for t in rising[:5]))
    if r.threshold_source.startswith("auto"):
        add("RG05", "info", f"low-score threshold chosen automatically ({r.threshold:.3f}); pass --score-threshold "
            "from your retriever's own calibration for real numbers")
    elif r.threshold is None:
        add("RG05", "info", "no retrieval scores in the log, so only zero-result, refusal and feedback signals are used")
    if r.no_click_rate is not None and r.no_click_rate > 0.5:
        add("RG06", "low", f"{r.no_click_rate:.0%} of answered queries had no source click; answers may look "
            "confident without being checked")
    return f
