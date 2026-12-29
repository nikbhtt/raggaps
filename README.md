# raggaps

[![CI](https://github.com/nikbhtt/raggaps/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/raggaps/actions/workflows/ci.yml)

Find the questions your RAG assistant can't answer, and turn them into a ranked to-do list for whoever owns the documents.

Teams that ship a RAG chatbot usually measure answer quality on a fixed test set. The test set doesn't tell you what real users ask that the knowledge base simply doesn't cover: a new policy nobody indexed, a tool launched last week, or a topic users phrase differently from the documents. That information is already in your query logs, spread across retrieval scores, empty result lists, "I couldn't find that" answers and thumbs-down clicks. raggaps reads the logs, picks out the failed queries, groups them into topics, and tells you which topics are missing content and which are a retrieval or wording problem.

## What it does

- **Failure signals** for each query: zero results, a top retrieval score below a threshold, a refusal-style answer ("I couldn't find...", "not covered in the provided context"), and negative feedback (thumbs, ratings of 1-2 out of 5). No-click rates are reported separately because they're a weaker signal.
- **Topic grouping** without a model or API key. Queries become TF-IDF vectors over stemmed words, word pairs and prefixes. They're grouped with leader clustering, and close groups are merged in a second pass. Labels use the topic's top words.
- **Gap type** for each topic:
  - *missing content*: at least 70% of the queries on that topic fail, so the documents probably aren't there.
  - *retrieval/phrasing*: some wordings get answered and others don't. The fix is synonyms, query rewriting or better chunk titles, not new documents. The report shows a wording that worked next to the ones that failed.
  - *occasional misses*: fails less than 20% of the time. These are listed last.
- **Trend**: a topic is marked *rising* when significantly more of its failures fall in the second half of the log than in the first (one-sided binomial test, p < 0.01). New gaps stand out, and random noise doesn't.
- **Priority**: topics are ranked by weighted failure volume and show the number of distinct users affected.

| Code | Finding |
|---|---|
| RG01 | overall failed-query share and the signal mix |
| RG02 | topics missing from the knowledge base |
| RG03 | topics answered for some wordings only |
| RG04 | gap topics growing over time |
| RG05 | the low-score threshold was chosen automatically, or no scores were logged |
| RG06 | most answered queries had no source click |

## Usage

```bash
pip install "git+https://github.com/nikbhtt/raggaps"
raggaps queries.jsonl --score-threshold 0.5 --md gaps.md --csv gaps.csv --json gaps.json
```

Input is JSONL or CSV, one query per row. Common column names are recognised: `query`/`question`, `timestamp`/`ts`, `user_id`/`session_id`, `top_score` or a `scores` list, `n_results`, `clicked`, `feedback`/`thumbs`/`rating`, and `answer`/`response`. Only the query is required. Each extra field adds a signal.

- `--score-threshold`: set this from your retriever's own calibration. Cosine scores from different embedding models aren't comparable. Without it, the 15th percentile of logged scores is used and RG05 reminds you to set it.
- `--synonyms synonyms.json` maps words your users and documents spell differently (`{"parental": ["paternity", "maternity"], "internet": ["broadband", "wifi"]}`). This is how a "missing content" topic can turn out to be a phrasing problem.
- `--similarity` (default 0.35) and `--min-cluster` (default 2) control how topics form.
- `--fail-on-gap-rate 0.15` exits 1 when more than 15% of queries fail, for a scheduled check.

## Sample run

`examples/make_log.py` writes four weeks of synthetic queries to an internal IT/HR helpdesk assistant. Most questions are answered: VPN, passwords, leave balance, payslips. It also includes a parental-leave policy and a laptop-refresh policy that were never indexed, a travel portal launched mid-month, a home-internet reimbursement that only works for one wording, and some one-off questions.

```text
$ python examples/make_log.py queries.jsonl
$ raggaps queries.jsonl --score-threshold 0.5 --synonyms examples/synonyms.json --top 6
raggaps: 1,500 queries, 399 failed (27%); low-score threshold 0.500 (given)

   # topic                              fails  fail% users  type
   1 parental / leave / policy             92   100%    80  missing content
       x what is the parental leave policy  (x26)
       x parental leave for adoption  (x17)
       x can i split parental leave  (x17)
   2 laptop / refresh / old                66   100%    55  missing content
       x request laptop replacement old laptop slow  (x25)
       x when am i eligible for a laptop replacement  (x22)
       x laptop refresh policy  (x19)
   3 portal / travel / claim               61   100%    56  missing content  rising
       x submit hotel bill in travel portal  (x18)
       x how to file expenses in the new travel portal  (x16)
       x travel portal per diem claim  (x15)
   4 bill / claim / internet               39    57%    37  retrieval/phrasing
       x can i claim my wifi bill  (x21)
       x wfh broadband bill claim  (x18)
       ok claim home internet bill
   5 often / new / laptop                  30   100%    29  missing content
       x how often do we get new laptops  (x30)
   6 allowance / wfh / internet            16   100%    16  missing content
       x broadband allowance for wfh  (x16)
  ... 15 more topics

Findings:
  [high  ] RG01 399 of 1,500 queries (27%) failed: low score 314, refused 245, negative 145, zero results 85
  [high  ] RG02 10 topics are missing from the knowledge base (almost every phrasing fails): parental / leave / policy (92); laptop / refresh / old (66); portal / travel / claim (61); often / new / laptop (30); allowance / wfh / internet (16)
  [medium] RG03 1 topic is answered for some phrasings but not others; add synonyms, query rewriting or better chunk titles: bill / claim / internet (57% fail)
  [medium] RG04 gap topics growing in the second half of the log: portal / travel / claim (4 -> 57)
```

The output is the to-do list:
- Write or index the parental leave, laptop refresh and travel portal pages. The travel portal is the newest and fastest-growing gap.
- Add "wifi" and "broadband" as synonyms of the internet reimbursement page, which already answers "claim home internet bill".

Without `--synonyms`, the paternity and broadband wordings show up as separate missing topics. That's the honest limit of word-based grouping (see below).

## Limits

- Grouping is lexical. Paraphrases that share no words ("time off after having a baby" and "parental leave") won't merge unless you add synonyms. For very varied traffic, use the CSV output as input to an embedding-based clustering step.
- "Rising" compares the two halves of the log split at the median timestamp. It needs a few weeks of data to mean much.
- Refusal detection is a regex for common English phrasings. If your assistant refuses in its own words, log an explicit `n_results` or feedback field.
- Everything runs locally. Query text stays on your machine, and nothing is sent anywhere.

## Development

```bash
pip install -e ".[dev]"
pytest -q   # 11 tests
```

MIT licence.
