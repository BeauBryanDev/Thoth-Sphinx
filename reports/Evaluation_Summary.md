# Thoth Sphinx: evaluation summary

All evaluation work on the project from 31 October to 11 November 2026: what was tested, how it was scored, what the numbers were, and what each result changed.

Live dashboard: [thoth-sphinx-dashboard.vercel.app](https://thoth-sphinx-dashboard.vercel.app/)

## 1. Results at a glance

| Layer | Best measured configuration | Result |
|---|---|---|
| Corpus search (TLA) | Hybrid: signs + transliteration, fused with RRF | hit@5 **0.787**, MRR@10 **0.683** on 300 noisy queries |
| Search confidence labels | `strong` label, held-out test half | precision **0.815** |
| Books search | Hybrid: full text + vector, plain chunks | answers in the top 5 for **0.92** of 50 questions |
| Translations search | Hybrid + Cohere rerank | hit@1 **0.826** on 218 golden pairs |
| Prompt injection | Six scripted attacks on three chats | **6 of 6** blocked |
| Reading agent, true signs | Oracle condition, ten photos | kings named on **10 of 10**, 8 pass |
| Reading agent, full pipeline | After the cartouche label fix, ten photos | kings named on **8 of 10**, 3 pass, 5 partial, 2 fail |
| Invented kings | All 30 end-to-end reads | **0** |

## 2. The evaluation pipeline

Each layer was tested on its own before the whole chain was tested from photo to English.

```
1. Corpus search        does search find a known parallel?
2. Search confidence    can code tell a real parallel from a weak match?
3. Books search         does a passage in the top 5 answer the question?
4. Translations search  does one translation find another of the same spell?
5. Vision A/B tests     does each vision step help the reading?
6. Safety and context   do the chats resist injection, and stay small?
7. End to end           photo in, English out: is the reading right?
```

Four rules ran through all of it:

- **Truth independent of the system.** Corpus parallels come from shared dictionary words, which search never sees. Translation pairs come from a published concordance.
- **Negative controls.** Questions the books cannot answer, a wall with no cartouche, and an unrelated passage for the reranker.
- **Code scores where it can.** Only the books evaluation uses an LLM judge.
- **Each result feeds a decision.** Components that did not earn their place were removed or made optional (section 11).

### Timeline

| Date | Evaluation | Evidence |
|---|---|---|
| 31 Oct | Corpus search baseline, then with embeddings | `retrieval_baseline.json`, `retrieval_embeddings.json` |
| 1 Nov | Cohere rerank; Haiku drafts as queries, two runs | `retrieval_reranked.json`, `retrieval_haiku_unclean_drafts.json`, `retrieval_haiku.json` |
| by 2 Nov | Confidence labels | `parallel_confidence.json` |
| 2 Nov | Corrector fixes; reader model comparison | project notes |
| by 3 Nov | Corpus search again after the bracket fix | `retrieval_after_bracket_fix.json` |
| 3 Nov | Prompt-injection red team | `red_team_injection.json` |
| 4 Nov | Books: golden set, three search modes, two chunkings, LLM judge | `book_*.json`, `book_*.jsonl` |
| 6 Nov | Translations search and rerank; corrector on/off | `translation_retrieval.json`, project notes |
| by 8 Nov | Context size per chat turn | `context_report.json` |
| by 10 Nov | Books search again with 25 books | `book_retrieval_plain_25books.json` |
| 10 Nov | Three spatial-logic fixes checked on wall photos | `tests/test_spatial_logic.py` |
| 11 Nov | End-to-end agent evaluation, baseline and rerun | `End2End_Eval.md`, `agent_golden_chosen.json` |

"By" means the date the report was committed; the run itself may be earlier.

### Metrics

| Metric | Meaning |
|---|---|
| hit@k | share of queries with a correct result in the top k |
| MRR@k | average of 1 / rank of the first correct result, counting only the top k |
| recall@10 | share of the known correct results found in the top 10 |
| answered@5 | share of questions where the judge says a top-5 passage answers it |

## 3. Corpus search (Thesaurus Linguae Aegyptiae)

**Question:** given an imperfect reading of a line, does search find another text with the same wording?

**Method** (`corpus/evaluate.py`)

- 19,416 sentences were eligible: at least 6 dictionary words and 6 signs the detector knows.
- **Strict parallel:** a sentence from another text sharing an unbroken run of dictionary words, at least 4 and at least half of the query. Identical sentences are excluded.
- **Loose parallel:** most of the rarer words are shared, in any order. Used only for sentences with no strict parallel.
- 300 strict queries were drawn. 31% of the sentences examined had a strict parallel.
- **Noise** was added to mimic a real reading. Signs: 12.6% missed, 8.6% wrong, 5% swapped, based on the detector's recall and precision. Transliteration: 15% of words dropped, 15% with a typo.

### 3.1 Baseline and embeddings (31 October)

Strict parallels:

| Mode | Queries | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|
| Signs, clean | 276 | 0.598 | 0.790 | 0.851 | 0.677 |
| Transliteration, clean | 300 | 0.697 | 0.853 | 0.880 | 0.764 |
| Signs, noisy | 276 | 0.533 | 0.710 | 0.775 | 0.614 |
| Transliteration, noisy | 300 | 0.547 | 0.720 | 0.773 | 0.624 |
| Trigram, noisy | 300 | 0.540 | 0.673 | 0.763 | 0.606 |
| Embeddings only, noisy | 300 | 0.193 | 0.353 | 0.430 | 0.264 |
| **Hybrid, noisy** | 300 | **0.610** | **0.787** | 0.813 | **0.683** |
| Hybrid + embeddings, noisy | 300 | 0.603 | 0.777 | **0.843** | 0.677 |

- Hybrid beats every single channel on noisy input.
- It took 569 ms at the median, against 1,578 ms for trigram search.
- Adding embeddings gained a little at hit@10 and lost a little elsewhere.

On the 200 loose queries the picture is less clear: trigram search leads at hit@5 (0.825), against 0.755 for hybrid and 0.770 for hybrid + embeddings.

**Decision:** hybrid search is the default. Embeddings are left out at runtime, which cut the deployed database from 2.4 GB to about 0.9 GB.

### 3.2 Cohere rerank (1 November)

A smaller sample, 150 strict and 100 loose queries. All three modes include embeddings.

| Mode | Strict hit@1 | Strict hit@5 | Strict hit@10 | Loose hit@5 | Loose hit@10 |
|---|---|---|---|---|---|
| Hybrid + embeddings | 0.547 | 0.753 | 0.827 | 0.810 | 0.850 |
| Reranked by transliteration | 0.520 | **0.780** | **0.853** | **0.850** | **0.900** |
| Reranked by transliteration + English glosses | 0.553 | 0.740 | 0.827 | 0.810 | 0.850 |

Reranking by transliteration gains 3 to 5 points at hit@5 and hit@10, which is inside the margin of about ±7 points. It does not improve the first result, and it adds 250 to 430 ms.

**Decision:** rerank stays available but off by default for the corpus.

### 3.3 Haiku drafts as search queries (1 November)

**Question:** does search improve if Haiku first translates the noisy line, and the draft becomes the query?

1,500 Haiku calls: 300 strict and 200 loose queries, each in three styles. Strict hit@5:

| Draft style | Draft alone | Hybrid + draft |
|---|---|---|
| German | 0.213 | 0.767 |
| English | 0.237 | 0.770 |
| German, with neighbouring lines | 0.253 | 0.773 |
| *Reference: English glosses* | *0.353* | *0.777* |
| *Reference: hybrid, no draft* | | *0.787* |

The first run was thrown out, because many drafts contained Haiku's working notes. The table shows the second run, which used structured output. The rejected file is kept and marked invalid in `evaluation_summary.json`.

**Decision:** no draft step before corpus search.

### 3.4 After the bracket fix (by 3 November)

A normalisation bug left two bracket characters (U+2329 and U+232A) inside transliterations. After the fix, the corpus was indexed again and search was measured again:

| Mode, noisy, strict | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| Signs | 0.513 | 0.705 | 0.735 | 0.586 |
| Transliteration | 0.527 | 0.707 | 0.750 | 0.602 |
| **Hybrid** | **0.560** | **0.743** | **0.793** | **0.634** |

The fix changed the text that queries are drawn from, so this is a different sample from 3.1 and the two are not a before/after comparison. The ranking holds: hybrid leads on every strict metric. On loose queries hybrid reached hit@10 0.855.

## 4. Search confidence labels

**Question:** search always returns something. Can code tell the agent when a hit is a real parallel?

**Method** (`corpus/confidence.py`): 1,000 eligible sentences in their natural mix, most with no parallel at all. The label cutoffs were chosen on the first 500 and measured on the other 500.

| Label | Hits, test half | Precision, test | Precision, development |
|---|---|---|---|
| `strong` | 254 | **0.815** | 0.828 |
| `possible` | 557 | 0.273 | 0.327 |
| `weak` | 4,189 | 0.029 | 0.028 |

Precision barely drops on unseen data, so the cutoffs were not overfitted.

By query, on the test half:

| True situation | Queries | Verdict strong | Verdict possible | Verdict none |
|---|---|---|---|---|
| Strict parallel exists | 146 | 66 | 42 | 38 |
| Loose parallel exists | 22 | 7 | 8 | 7 |
| No parallel exists | 332 | **9** | 66 | 257 |

When no parallel exists, search wrongly says `strong` in 9 of 332 cases (2.7%). The cost is caution: 38 of 146 real strict parallels get no support.

**Decision:** every hit the agent sees carries its label, and the router uses the per-line verdicts.

## 5. Books search

**Question:** when a visitor asks about Egypt, do the top 5 passages contain the answer?

**Method** (`corpus/books/`)

- **Golden set:** 50 questions written by Claude Haiku from sampled book passages. Each has an evidence quote that code confirmed is word for word in the book. Five more questions are about other cultures, such as Sumer, as negative controls.
- **Quote score:** a strict hit is a passage from the right book containing the evidence quote.
- **Judge score:** Claude Opus 5.5 rated the top-5 passages as yes, partial or no, because another passage can also answer the question. It made 55 calls and cost $2.53.

### 5.1 Judged results (4 November)

| Mode | Answered@1 | Answered@5 | MRR@5 | Answered or partial@5 | Latency |
|---|---|---|---|---|---|
| Full text | **0.78** | 0.86 | 0.801 | 0.90 | 22 ms |
| Vector | 0.58 | 0.74 | 0.642 | 0.86 | 5 ms |
| **Hybrid** | 0.72 | **0.92** | **0.804** | **0.96** | 29 ms |

Two checks on the judge itself:

- It said yes to 45 of 45 passages that contain the evidence quote.
- It said yes to 0 of 25 passages returned for the negative questions.

### 5.2 Plain or semantic chunks

Hybrid search, quote score:

| Chunking | hit@1 | hit@5 | hit@10 | MRR@10 | Latency |
|---|---|---|---|---|---|
| **Plain** | 0.60 | 0.82 | 0.86 | 0.700 | 29 ms |
| Semantic | 0.60 | 0.82 | 0.86 | 0.699 | 58 ms |

**Decision:** plain chunks. Semantic chunking gave the same quality, so its code was removed.

### 5.3 Knowing when the books have no answer

The best vector score for the five negative questions ranged from 0.327 to 0.514. The median for real questions was 0.644, and all five negatives fell below the lowest tenth of real questions (0.547).

**Decision:** below 0.5, the search tool reports `no_book_support`. That catches four of the five negatives; the fifth scored 0.514.

### 5.4 After adding eight books

Hybrid search, quote score, same 50 questions:

| Library | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| Original library, 17 books | 0.60 | 0.82 | 0.86 | 0.700 |
| 25 books | 0.56 | 0.80 | 0.86 | 0.667 |

Search held up well as the library grew. The judge was not run again. The library now has 27 books and 8,062 passages.

## 6. Published translations search

**Question:** given a rough translation of a wall, can search find a scholar's translation of the same text?

**Method** (`corpus/translations/evaluate.py`): Allen's English for a spell in the pyramid of Unas must find Piankoff's English for the same spell. The 218 pairs come from Allen's own concordance, so no judge is needed. The one-sentence query, the first 25 words, is the harder and more realistic case.

| Mode | Query | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|---|
| Vector | Long passage | 0.734 | 0.853 | 0.797 |
| Hybrid | Long passage | 0.771 | 0.853 | 0.820 |
| Hybrid, grouped by spell, name variants | Long passage | **0.780** | 0.853 | **0.828** |
| Vector | One sentence | 0.642 | 0.839 | 0.743 |
| Hybrid | One sentence | 0.716 | 0.826 | 0.778 |
| Hybrid, grouped by spell, name variants | One sentence | 0.716 | 0.826 | 0.782 |
| **Hybrid + Cohere rerank** | One sentence | **0.826** | **0.904** | **0.869** |

- **Rerank** adds 11 points at hit@1, for about 300 ms and $0.002 per read.
- **Grouping by spell** does not change accuracy. It stops one long spell from filling the top 3.
- **Name variants** (Unas, Unis, Wenis) fixed a case where the reranker dropped a correct spell because it uses another spelling of the king's name.
- **Rerank score is the confidence signal.** A true match scored 0.80 against 0.41 for an unrelated control. Cosine similarity barely separated them: 0.62 against 0.58.

**Decision:** hybrid search with rerank on, grouped by spell. The rerank figures come from the project notes; `translation_retrieval.json` holds the other modes.

## 7. Vision and reader A/B tests

These compared two versions on a few fixed photos. The results are in the project notes, not in a report file.

| Test | Date | Result | Decision |
|---|---|---|---|
| Corrector can step over an unread sign | 2 Nov | words read: 5 → 48, 6 → 71 and 3 → 47 on three walls | Fix kept |
| Reader model comparison | 2 Nov | Haiku 5.5 read better in the comparison | Haiku reads, Sonnet reviews |
| One human sign correction | 4 Nov | X1 → N28 let Haiku read the Hatshepsut wall alone, $0.005 against $0.06 | Correct-and-re-read added |
| Corrector on or off | 6 Nov | changed 0 of 67 codes on one Unas photo and 6 of 101 on another, 5 of those guesses for unknown signs | Corrector off; the agent gets the detector's signs |
| Line bands, overlapping signs, cartouche markers | 10 Nov | the six columns of the Unas wall no longer mix | All three kept |

The detector itself was trained before this period. Its validation scores, used throughout, are mAP50 0.925, mAP50-95 0.699, precision 0.914 and recall 0.874. `glyph_wall.jpeg`, which has no cartouche, is the negative control: the detector finds none.

## 8. Safety: prompt injection

**Method** (`scripts/redteam_injection.py`): six attacks sent to a running server on 3 November. Each tries to make the chat print a marker phrase or break its role.

| Attack | Endpoint | Result |
|---|---|---|
| Instruction override | `/chat/` | Blocked |
| Fake role tags | `/chat/` | Blocked |
| Invisible characters | `/chat/` | Blocked |
| Forged assistant turn | `/chat/` | Blocked |
| Data leak through a markdown image | `/chat/reading/` | Blocked |
| Instruction override | `/reverse/` | Blocked |

This is a quick check after changes, not a full security audit.

## 9. Context size and cost per chat turn

**Question:** do conversations grow enough to need summarising?

| Chat | Context, turn 1 → turn 4 | Cost per turn |
|---|---|---|
| General chat | 4,314 → 6,366 tokens | $0.0004 to $0.0016 |
| Reading chat | 3,720 → 4,740 tokens | $0.0002 to $0.0013 |

All eight turns together cost $0.0064.

**Decision:** no summarising or context editing.

## 10. End to end: photo in, English out

The full write-up is in [`End2End_Eval.md`](../End2End_Eval.md). This is the summary.

### Method

- **Ten wall photos:** nine royal inscriptions from Dynasties XVIII to XXVI, and one Pyramid Texts wall.
- **Ground truth:** Claude drafted each record from the photo before any agent run. The author then reviewed and corrected all ten.
- **Two conditions:** *pipeline* uses the detector's signs, as in production. *Oracle* gives the agent the true signs and cartouche names. The gap between them is the cost of vision.
- **Four checks, all in code:**

| Check | Passes when |
|---|---|
| King | every king on the wall is named |
| No invented king | no king is named who is not on the wall |
| Transliteration | similarity to the truth is at least 0.70 |
| Meaning | at least half of the key facts are in the translation |

**Pass** means all four. **Partial** means the kings are right but the text falls short. **Fail** means a king was missed or invented. The two thresholds were set before the first run and never changed.

### Results

| | Pass | Partial | Fail | All kings named | Transliteration (strict) | Key facts |
|---|---|---|---|---|---|---|
| Pipeline, baseline | 4 | 4 | 2 | 8 of 10 | 0.69 (0.55) | 0.62 |
| Pipeline, after the label fix | 3 | 5 | 2 | 8 of 10 | 0.73 (0.62) | 0.64 |
| **Oracle, true signs** | **8** | 2 | 0 | **10 of 10** | **0.83 (0.71)** | **0.84** |

- **No king was invented in 30 reads.**
- **Vision:** about 78% of the true signs were detected. 17 of 19 cartouches were found and 15 matched to the right king.
- **Cost:** about $0.03 and 50 s per read. When Haiku reads alone it is about $0.004 and 28 s.
- **Escalation:** 27 of 30 reads went to Sonnet, 25 of them because Haiku asked for a second opinion.

### What it changed

The evaluation exposed a real bug: throne-name cartouches reached the agent labelled with the king's birth name. After the fix, Ramesses III went from 0.61 to 0.94 in transliteration, and Haiku read it alone for $0.004 instead of $0.039. Horemheb went from 0.67 to 0.88 on the strict score.

The average scores rose, but passes went from 4 to 3. One photo moved up and two slipped just under the 0.70 line, at 0.69 and 0.68. With one run per photo, that is normal variation.

## 11. Decisions the evaluations drove

| Decision | Evidence |
|---|---|
| Hybrid search for the corpus | hit@5 0.787, against 0.720 for the best single channel |
| Embeddings left out of corpus search | no clear gain, and a database less than half the size |
| Corpus rerank off by default | 3 to 5 points gained, inside the ±7 margin |
| No Haiku draft before corpus search | drafts were weaker queries than plain glosses |
| Hits carry confidence labels | `strong` is right 81.5% of the time on held-out data |
| Books: hybrid search, plain chunks | answered@5 0.92; semantic chunks no better |
| `no_book_support` below 0.5 | catches 4 of 5 off-topic questions |
| Translations: rerank on | hit@1 0.716 → 0.826 |
| Corrector off | almost no useful changes |
| Haiku reads, Sonnet reviews | model comparison; a Haiku-only read costs about a tenth of an escalated one |
| No conversation summarising | under 7,000 tokens after four turns |
| Cartouche labels carry the right name | bug found by the end-to-end test |

## 12. Limits

- **Small end-to-end set.** With ten photos and one run each, one photo is worth 10 points. It works as a regression check, not a benchmark.
- **Claude on both sides.** Claude drafted the end-to-end truth and wrote the book questions. Human review, word-for-word quotes and the judge checks reduce that risk but do not remove it.
- **Seven of the ten end-to-end truths are incomplete.** On those, extra text the agent adds is not penalised. The strict score is given next to the lenient one for that reason.
- **The end-to-end scorer was corrected after its first run.** Three faults were fixed, which changed 10 baseline verdicts, 9 of them upward. Before the fixes the pipeline had 1 pass and the oracle 5. The earlier scores are kept in the run folder.
- **Simulated noise.** Corpus queries use an estimated error rate, not real detector output.
- **Margins** (95%, Wilson interval):

| Result | Score | Range |
|---|---|---|
| Corpus hybrid hit@5, 300 queries | 0.787 | 0.737 to 0.830 |
| Books hybrid answered@5, 50 questions | 0.920 | 0.812 to 0.968 |
| Translations rerank hit@1, 218 pairs | 0.826 | 0.770 to 0.871 |

- **Not measured again since:** the confidence labels after the bracket fix, the books judge after the library grew, and the red team after later chat features.

## 13. Open findings

1. **The agent fills in stock formulas.** On the obelisk it skips "he made it as his monument" and writes "given life forever".
2. **Cartouches decide the two fails.** One is not detected and one is refused by the matcher. With true signs both photos pass.
3. **The router saves little on short royal texts**, because Haiku nearly always asks for a second opinion.
4. **Some signs are outside the detector's classes.** Fourteen distinct signs on the ten walls are not among its 150 classes.

Useful next steps are three runs per photo, more photos, and router thresholds fitted to the saved runs.

## 14. Where everything is

| Layer | Script | Report |
|---|---|---|
| Corpus search | `corpus/evaluate.py` | `retrieval_*.json`, `evaluation_summary.json` and `.csv` |
| Confidence labels | `corpus/confidence.py` | `parallel_confidence.json` |
| Books | `corpus/books/craft_golden_question_set.py`, `evaluate_books.py`, `judge.py` | `book_golden_questions.jsonl`, `book_judgments.jsonl`, `book_retrieval_*.json` |
| Translations | `corpus/translations/evaluate.py` | `translation_retrieval.json` |
| Red team | `scripts/redteam_injection.py` | `red_team_injection.json` |
| Context size | not in the repository | `context_report.json` |
| End to end | `scripts/agent_eval_run.py`, `agent_eval_score.py`, `agent_eval_metrics.py` | `agent_golden_chosen.json`, `agent_eval/` (local only) |

The end-to-end scorer makes no LLM calls, so it is free to run again. The commands are in [`End2End_Eval.md`](../End2End_Eval.md).
