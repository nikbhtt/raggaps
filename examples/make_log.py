"""Write a synthetic 4-week query log for an internal IT/HR helpdesk assistant.

Usage: python examples/make_log.py OUT.jsonl
"""
import json
import random
import sys
from datetime import datetime, timedelta, timezone

START = datetime(2026, 11, 2, tzinfo=timezone.utc)
REFUSE = "I couldn't find that in the available documents."

COVERED = {
    "vpn": ["how do i set up the vpn on my laptop", "vpn not connecting from home", "vpn client install steps",
            "connect to vpn on mac"],
    "password": ["reset my password", "how to reset domain password", "password expired cannot login",
                 "change my email password"],
    "leave balance": ["how many leave days do i have left", "check my leave balance", "annual leave balance"],
    "payslip": ["download my payslip", "where can i find last month's payslip", "payslip for october"],
    "guest wifi": ["guest wifi password for visitors", "how do visitors get wifi access"],
}
# not in the knowledge base at all
MISSING = {
    "parental leave": ["what is the parental leave policy", "how many weeks of parental leave do we get",
                       "paternity leave days", "parental leave for adoption", "can i split parental leave"],
    "laptop refresh": ["when am i eligible for a laptop replacement", "laptop refresh policy",
                       "how often do we get new laptops", "request laptop replacement old laptop slow"],
}
# appears only in the second half (new travel portal launched mid-month)
RISING = ["how to file expenses in the new travel portal", "travel portal expense claim rejected",
          "submit hotel bill in travel portal", "travel portal per diem claim"]
# answered for one phrasing only
PARTIAL_OK = ["internet reimbursement for home office", "claim home internet bill"]
PARTIAL_BAD = ["broadband allowance for wfh", "can i claim my wifi bill", "wfh broadband bill claim"]
ONE_OFF = ["parking slot for bicycles", "who is the fire warden on floor 3", "cafeteria menu today",
           "printer on 4th floor jammed", "lost my access card"]


def ev(rnd, ts, q, ok, user, strong=False):
    if ok:
        scores = sorted((round(rnd.uniform(0.62, 0.9), 3) for _ in range(5)), reverse=True)
        return {"ts": ts.isoformat(), "user_id": user, "query": q, "scores": scores, "clicked": rnd.random() < 0.6,
                "feedback": "up" if rnd.random() < 0.3 else None, "answer": "Here is how: ..."}
    zero = strong and rnd.random() < 0.35
    scores = [] if zero else sorted((round(rnd.uniform(0.2, 0.43), 3) for _ in range(5)), reverse=True)
    return {"ts": ts.isoformat(), "user_id": user, "query": q, "scores": scores, "clicked": False,
            "feedback": "down" if rnd.random() < 0.35 else None,
            "answer": REFUSE if rnd.random() < 0.6 else "The policy says ... (generic text)"}


def main(out):
    rnd = random.Random(11)
    rows = []
    for i in range(1500):
        ts = START + timedelta(minutes=rnd.randint(0, 28 * 24 * 60))
        user = f"u{rnd.randint(1, 260):03d}"
        second = ts >= START + timedelta(days=14)
        r = rnd.random()
        if r < 0.70:
            topic = rnd.choice(list(COVERED))
            # retrieval misses on covered topics now and then
            rows.append(ev(rnd, ts, rnd.choice(COVERED[topic]), rnd.random() > 0.04, user))
        elif r < 0.82:
            topic = rnd.choice(list(MISSING))
            rows.append(ev(rnd, ts, rnd.choice(MISSING[topic]), False, user, strong=True))
        elif r < 0.89:
            if second or rnd.random() < 0.1:
                rows.append(ev(rnd, ts, rnd.choice(RISING), False, user, strong=True))
            else:
                rows.append(ev(rnd, ts, rnd.choice(COVERED["payslip"]), True, user))
        elif r < 0.96:
            if rnd.random() < 0.45:
                rows.append(ev(rnd, ts, rnd.choice(PARTIAL_OK), True, user))
            else:
                rows.append(ev(rnd, ts, rnd.choice(PARTIAL_BAD), False, user))
        else:
            rows.append(ev(rnd, ts, rnd.choice(ONE_OFF), False, user))
    rows.sort(key=lambda x: x["ts"])
    with open(out, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/queries.jsonl")
