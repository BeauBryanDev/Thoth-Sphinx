# Teaching a machine to read the walls of Egypt

*How I built Thoth Sphinx: a YOLO11 detector, a spatial reading engine, classic NLP and a Claude agent over a multimodal, modular RAG system, all to turn a photo of a carved wall into an evidence-backed reading to read glyphs with AI.*

Live demo: [sphinx.tensorgeek.com](https://sphinx.tensorgeek.com) · Code: [GitHub](https://github.com/BeauBryanDev/Thoth-Sphinx)

---

## The problem

Point a phone at a temple wall in Luxor and you get millions of pixels of weathered stone. An Egyptologist sees a king's name, an offering formula and a god's blessing. Getting a machine from the first to the second is hard at every layer:

- **Seeing.** Hundreds of Gardiner sign classes, many nearly identical (G1 vulture / G5 falcon, N5 sun / N33 grain / Aa1 placenta), carved in low relief, eroded for three thousand years and photographed in bad light.
- **Ordering.** Signs are grouped in *quadrats*, written in rows or columns, left to right or right to left. The direction is given by which way the animals face, not by any fixed rule.
- **Royal names.** Kings' names sit inside *cartouches*, ovals read as their own unit and matched against known titularies.
- **Meaning.** A transliteration is not a translation. A good reading needs attested parallels, a dictionary, knowledge of who the king was, and the published scholarship on the text.

No single model solves this. Thoth Sphinx is a chain of specialised components, each doing what it is best at, with measurements deciding every boundary. For every photo it returns:

1. a **Leiden transliteration** of every line,
2. a **translation with philological notes**, marking doubt with `(?)`, `( )` and `[...]`,
3. a **grounded translation**, rewritten against published scholarly translations of the same text, with citations,
4. the **evidence, tool calls, trace and dollar cost** behind it.

---

## The architecture

```
photo + layout + direction
  -> YOLO11l v9C (ONNX, letterbox 1024, 150 classes, top-3 per sign)
  -> spatial engine: cartouche membership, line bands, quadrats, reading order
  -> cartouche matcher: Needleman-Wunsch over 44 royal titularies + panel consensus
  -> knowledge graph: cartouche -> royal_name -> pharaoh (entity cards)
  -> Claude Haiku 5.5: one multimodal read, parallel tool loop over 4 retrievers
  -> evidence check (code) -> deterministic router -> Claude Sonnet 5.5 review
  -> Editor: generate-then-retrieve over 1,862 published passages, Cohere rerank
  -> TransliterationOut: reading + evidence + tool_calls + trace + entities + cost_usd
```

Detection and ordering are deterministic. Reading is agentic. Routing, verification and answer checking are code. A human can correct any sign and trigger a re-read.

---

## Part 1: The detector

### Curriculum learning, one head from start to finish

The detector is **YOLO11-Large** (Ultralytics), trained on a Colab A100. It was never trained on walls from scratch. It learned in stages, each one fine-tuned from the previous `best.pt`:

| Stage | Input | What it learned |
|---|---|---|
| 1 | 224 × 224, one sign per image | the 148 Gardiner signs and the cartouche, in isolation |
| 2 | 640 × 640, several signs per row | signs in context, short rows |
| 3 | 1024 × 1024, dense grids | full walls, with cartouche interiors labelled by hand so royal names are read natively |

The 150-class head (148 signs + `cartouche` + `unknown`, `Aa1=0 … Aa15=149`) never changed, so every stage inherited the features of the one before.

**Training configuration (fine-tune stages):**

| Parameter | Value | Why |
|---|---|---|
| Optimizer | SGD, `lr0=0.0015`, `lrf=0.01`, momentum 0.92 | low LR for fine-tuning a trained head |
| `freeze` | 5 backbone layers | keep low-level stroke features stable |
| `fliplr`, `flipud` | 0.0 | orientation encodes reading direction |
| `degrees` | 3.0 | camera tilt, not impossible reading angles |
| `mosaic` | 0.3, `close_mosaic=30` | full mosaic builds sign layouts no scribe carved |
| `max_det` | 500 | walls carry up to ~300 signs |
| `patience` | 12 | early stopping |

**Class transmutation.** In v9, three rare classes were relabelled as frequent signs that were falling into `unknown`, chosen by their frequency in the BBAW corpus: idx 30 E10 → **M4**, idx 61 I15 → **F34**, idx 70 M20 → **O29**. Same indices, same head, more useful vocabulary. F34 (the heart) now fires at 0.73–0.81 on the Unas walls, where the previous model said `Unknown`.

### Validation metrics

| Model | Val set | mAP50 | mAP50-95 | Precision | Recall | Cartouche mAP50 / R |
|---|---|---|---|---|---|---|
| v4 | 151 images, 5,093 instances | 0.884 | 0.654 | 0.896 | 0.827 | 0.885 / 0.783 |
| **v9C** | 162 dense multi-glyph images | **0.925** | **0.699** | **0.914** | **0.874** | **0.920 / 0.796** |

v9 was trained on 557 dense images carrying **18,840 instances**, then fine-tuned again into v9C. Transmuted classes after one generation: F34 mAP50 0.789, O29 0.703, M4 0.604.

### Inference, matched to Colab bit for bit

The ONNX export (`nms=False`) outputs `[1, 154, 21504]`: 4 box coordinates + 150 class scores for each of 21,504 anchors. Two A/B tests against Colab's raw YOLO output set the inference rules:

| Setting | Result vs Colab |
|---|---|
| **Letterbox 1024** | 0 missing, 0 extra detections: exact match |
| Stretch resize | +5 spurious detections |
| CLAHE + denoise + unsharp | deleted real signs (W22), hallucinated G1 and H1 |

Letterbox is the default, enhancement is opt-in. Detection takes about 3–4 s on CPU.

**Post-processing is mine, not Ultralytics':** sigmoid → confidence filter → **class-agnostic NMS** on the best score → **top-3 classes** on the survivors only, never a sort over all 21,504 × 150 scores. Class-agnostic NMS collapses one physical sign predicted under two look-alike classes into one box, and the runner-up class survives in its top-3, so every layer downstream knows when the detector hesitated between a vulture and a falcon.

**Fixtures (v9C, letterbox, no enhancement):**

| Image | Layout | Detections | Cartouches |
|---|---|---|---|
| `Unas1c.jpg` | columns | 105 | 2 / 2 *wnjs* (Unas) |
| `glyph_wall.jpeg` | columns | 64 | 0 (negative control: no cartouche in the scene) |
| `sandstone_wall.jpg` | rows, ltr | 18 | 1 / 1 Thutmose III (*mn-xpr-ra*) |

---

## Part 2: The spatial engine

A detector gives boxes, not text. The `vision/` package turns boxes into reading order, through small modules (`spatial_primitives`, `onnx_decoding`, `cartouche_handling`, `quadrat_clustering`, `reading_order`), each tuned on real walls:

| Rule | Value | Engineering reason |
|---|---|---|
| Edge-cartouche filter | 1% of the border | a cartouche cut by the frame has an incomplete interior; it is dropped *before* the layout vote, whose aspect signal it would poison |
| Cartouche twin merge | IoU 0.30 | collapses the duplicate boxes a low cartouche threshold (0.075) admits |
| Cartouche membership | ≥ 20% of the sign's area inside the raw box | a 10% expansion alone swallowed the two X1 of *nsw-bjtj* (~6% overlap); true bracket-clipped members overlap ~38% |
| Quadrat extent cap | 2.5 × median sign | a real stacked pair measures ≈ 2.2 ×, a cross-line leak ≈ 2.9 × |
| Line bands | valleys in the coverage profile, `BAND_SHRINK=0.10`, `BAND_VALLEY_FRAC=0.10` | no two signs merge across an empty valley; on the Unas wall six interleaved columns became six clean ones |
| Distinct neighbours | IoU in (0.10, 0.30) and weaker box > 0.56 | keeps a small sign in the corner of a big one (the sun over the duck in *sꜣ-Rꜥ*) instead of merging it away |
| Cartouche interiors | `single_line=True`, `split_lines=False` | a royal name is one unit; splitting it floods it with false Unknowns |
| Cartouche markers | one `cartouche` slot in the outer order | the agent knows exactly where the king's name sits in the sentence |

Layout (rows or columns) and direction are supplied by the user: two clicks that remove an entire class of ordering errors.

---

## Part 3: Classic NLP. The lexicon trie, Viterbi and Needleman-Wunsch

The first reading engine was pure algorithms and data structures:

| Component | Implementation |
|---|---|
| **Lexicon trie** | 38,073 attested sign sequences; exact and fuzzy prefix search; pickled at module scope |
| **Bigram language model** | Markov order 1, Laplace smoothing, trained on BBAW Gardiner sequences |
| **Viterbi segmentation** | segments a line into words over the detector's top-3 per sign |
| **Beam decoder** | keeps the 8 best partial sequences, expanding each with all three candidates |
| **Confidence gate** | corrects only signs the detector scored ≤ 0.30 |
| **Needleman-Wunsch** | global alignment of a cartouche interior against 44 royal titularies, Dynasty III to the Ptolemies |
| **Symmetric-delete index** | every attested spelling with one sign deleted: near-miss search as a table lookup |

The Viterbi scores every candidate word of 1 to 12 signs at each position:

```
score = log(freq + 1)                        # trie record frequency
      + log P(segment[0] | prev_last_code)   # bigram transition
      + edit_penalty                         # 0.0 exact / -1.0 dist=1 / -2.5 dist=2
      + linguistic_prior                     # determinative 0.5 / particle 1.0 / line break 1.5
      + substitution_cost                    # -log(P(truth | pred) + 1e-4), from the v9 confusion matrix
```

The substitution cost comes from the detector's own row-normalised confusion matrix, so swapping a vulture for a falcon is cheap and a vulture for a basket is expensive (capped at ~9.21). Fuzzy matching scales with word length (no edits under 4 signs, 1 for 4–5, 2 from 6), and an **unread step** (penalty −0.5) lets the path cross one unexplained sign instead of failing the line. Those three changes multiplied the words recovered per wall:

| Wall | Words read before → after |
|---|---|
| `grand_glyphs.jpeg` | 5 → **48** |
| `Unas1c.jpg` | 6 → **71** |
| `glyph_wall.jpeg` | 3 → **47** |

**Cartouche matching** runs Needleman-Wunsch with the same confusion costs, and labels each match with its kind of name (`mn-xpr-ra (throne name)`); 34 of the 44 kings carry separate throne- and birth-name spellings. A **panel consensus** step lets a strong cartouche vouch for a weak one when the geometry agrees. A refused match still reaches the agent as an UNRESOLVED cartouche with its raw interior codes.

### From hot path to tool

Once the agent read the photo with corpus tools, an A/B showed the Viterbi corrector changed 0 of 67 codes on one Unas photo and 6 of 101 on another. The agent now gets the detector's top-1 codes directly, and the spelling-correction idea became a retrieval tool, **`lookup_signs`**:

- input: Gardiner codes; output: attested words spelled with them (`exact`) and spellings **one edit away** (`corrected`), naming the edit: misread, missing, extra or transposed sign;
- every candidate carries its attestation count; corrections attested fewer than 3 times are dropped;
- an extra sign is proposed only in the interior of a span (at the edges it is just a shorter span);
- the whole index (`me_vocabulary`, `sign_spellings`, `sign_spelling_deletes`, a `lookup_signs()` SQL function) builds in about 3 s;
- a 15-sign line returns about 1,400 tokens.

This is retrieval that **repairs the query**, the detector's reading, before the model translates it.

---

## Part 4: Multimodal, modular RAG

In the taxonomy of Gao et al. (Naive → Advanced → Modular RAG), Thoth Sphinx is **Modular RAG**: search, fusion, reranking, routing, verification and memory are separate modules arranged in a custom flow. The query is a **photo**, so it is also **multimodal RAG**, and the model chooses its own retrievers, so it is **agentic RAG**.

### The evidence store (PostgreSQL 16 + pgvector)

| Store | Content | Retrieval |
|---|---|---|
| **TLA corpus** | Thesaurus Linguae Aegyptiae: 32,336 documents, 104,285 sentences, ~792,000 tokens | BM25 over sign n-grams (with skip-pairs) + transliteration n-grams, RRF fusion, optional Cohere `rerank-v5.0-fast` |
| **Lemmas** | 38,775 dictionary entries | transliteration or English gloss |
| **Vocabulary** | Middle Egyptian spellings + one-sign-deleted index | exact and one-edit lookup |
| **Knowledge graph** | gods, pharaohs, royal names, dynasties, temples, pyramids | entity lookup, links into lemmas and dated documents |
| **Published translations** | 1,862 passages: Allen (*Pyramid Texts*), Faulkner (*Coffin Texts*), Piankoff (*Unas*), the Great Hypostyle Hall, Medinet Habu | hybrid + rerank, grouped by spell, name-variant fusion |
| **Egyptology library** | 27 books, 8,062 chunks of 224–640 tokens, 64 overlap | full text + `text-embedding-3-small`, RRF, top 5 |

The search logic lives in SQL functions (`search_channel`, `search_embedding`, `search_hybrid`), so the app and the **MCP server** get identical results. `search_embedding` stays PL/pgSQL with custom plans: 140 ms against 550 ms as a SQL function, at 98.8% recall against exact search, with HNSW iterative scan and an exact fallback when a date filter leaves ≤ 10,000 sentences. Date filters run inside each channel and resolve dynasty names to reigns (`6. Dyn.` also finds `Pepi II.`).

### TLA retrieval: the numbers

Golden set: parallels defined from lemma overlap, which search never sees, so the truth is independent of what search matches on. Strict = another text sharing a run of ≥ 4 lemmas. Queries carry simulated detector noise.

| Mode (noisy queries, strict) | hit@1 | hit@5 | hit@10 | MRR@10 | median ms |
|---|---|---|---|---|---|
| Signs only | 0.533 | 0.710 | 0.775 | 0.614 | 220 |
| Transliteration only | 0.547 | 0.720 | 0.773 | 0.624 | 375 |
| Trigram | 0.540 | 0.673 | 0.763 | 0.606 | 1,578 |
| Embeddings only | 0.193 | 0.353 | 0.430 | 0.264 | — |
| **Hybrid (RRF)** | **0.610** | **0.787** | **0.813** | **0.683** | 569 |

Hybrid beats every single channel on hit@1, hit@5 and MRR, at a third of trigram's latency. On loose parallels, hybrid + rerank reaches **hit@5 0.85 and hit@10 0.90**.

**Calibrated confidence labels.** `search_parallels` always returns hits, so each one is labelled by how much of the query it shares, with cutoffs chosen on a dev split and measured on a held-out test split:

| Label | Precision on held-out test |
|---|---|
| `strong` | **81.5%** |
| `possible` | 27.3% |
| `weak` | 2.9% |

The agent reads these labels, and the router reads the per-line verdicts.

### Books: the Egyptology library

50 golden questions, judged by an LLM judge (Claude Opus), plus 5 negative questions:

| Mode | Answered hit@1 | Answered hit@5 | MRR@5 | latency |
|---|---|---|---|---|
| Full text | 0.78 | 0.86 | 0.801 | 22 ms |
| Vector | 0.58 | 0.74 | 0.642 | 5 ms |
| **Hybrid (RRF)** | 0.72 | **0.92** | **0.804** | 29 ms |

All 5 negatives score below the 10th percentile of the positives' vector similarity (0.33–0.51 vs 0.547), which sets the `no_book_support` cutoff at 0.5. Semantic chunking was benchmarked against plain chunking and lost, so the code was removed.

### Published translations

218 golden pairs, with the truth taken from Allen's concordance (Allen's spell → Piankoff's utterance), so no LLM judge:

| Mode | Query | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|---|
| Vector | full passage | 0.734 | 0.853 | 0.797 |
| Hybrid, grouped by spell, name variants | full passage | **0.780** | 0.853 | **0.828** |
| Vector | one sentence | 0.642 | 0.839 | 0.743 |
| Hybrid | one sentence | 0.716 | 0.826 | 0.778 |
| **Hybrid + Cohere rerank** | one sentence | **0.826** | **0.904** | **0.869** |

Reranking adds ~300 ms and about $0.002 per reading. Grouping by spell keeps three distinct spells in the top 3 (3.0 vs 2.95). The **rerank score is the confidence signal**: a true match scores 0.80 against 0.41 for an unrelated control, while cosine gives 0.62 against 0.58.

### The knowledge graph

Two tables, `entities` and `entity_links`, built from five curated sources. Each entity carries `lemma_ids` and `date_terms`, so it reaches real dated sentences in the corpus, and a `reliability` grade (`verified`, `reference`, `curated`, `derived`, `unverified`). Gods' family relations are a hand-reviewed list; an unreviewed relation stops the build.

The agent uses it for **entity cards**: before the read, each matched cartouche is followed cartouche label → `royal_name` → `names` → `pharaoh`, and the card goes into a KNOWLEDGE GRAPH block in the prompt. Lookup is by label, never by transliteration (`mn-xpr-ra` would match the god Ra). The graph is background; the corpus is evidence.

---

## Part 5: The agent

Every LLM call goes through one wrapper, `app/llm/client.py`, on the Anthropic SDK: cached system prompts, per-feature `effort`, pydantic-typed replies, a `Usage` record per call (tokens, cache hits, cost, latency, serving model) and typed errors (`LLMRefusal`, `LLMTruncated`, `LLMUnavailable`, `LLMRequestError`).

### The read

1. **Entity cards** from the graph, before any model call.
2. **One multimodal call.** Walls of up to 120 codes are read by **Claude Haiku 5.5** in one call: the photo, every line with its codes and confidences, cartouches (matched and UNRESOLVED), archaeological context, entity cards, human corrections. Longer walls are chunked at line boundaries.
3. **A hand-written parallel tool loop** (`complete_parsed_with_tools`). Budget in turns: Haiku 3, Sonnet 2. Up to 12 calls per turn on a `TOOL_POOL` of 4 workers, each with its own DB connection. The prompt asks for every line search in turn one, so a read typically completes in a single round trip.

| Tool | Retriever |
|---|---|
| `search_parallels` | TLA hybrid search, with confidence labels |
| `lookup_lemma` | dictionary |
| `lookup_signs` | spelling index, one-edit corrections |
| `lookup_entity` | knowledge graph |
| `search_books` | Egyptology library (chats) |
| `search_translations` | published translations (Editor) |

4. **Evidence check, in code.** Any line the model did not search gets one search from the pipeline, in parallel. Every line ships with evidence.
5. **Deterministic router.** Code decides whether Sonnet reviews, from measured signals, first match wins:

```python
def decide(signals: Signals, thresholds: Thresholds = Thresholds()) -> Decision:
    if signals.haiku_requested:
        return Decision('escalate', ('haiku_requested_second_opinion',))
    if signals.low_line_share >= thresholds.max_low_line_share:          # 0.50
        return Decision('escalate', ('most_lines_low_confidence',))
    if signals.no_corpus_support:                                        # every rated line 'none'
        return Decision('escalate', ('no_corpus_support',))
    if signals.unresolved_cartouches and signals.has_image:
        return Decision('escalate', ('unresolved_cartouche',))
    if signals.detector_low_share >= thresholds.max_detector_low_share:  # 0.35 of codes < 0.5
        return Decision('escalate', ('detector_low_confidence',))
    return Decision('answer', ('haiku_confident',))
```

Reasons come from a fixed vocabulary, each rule has its test, and the UI shows the reason for every escalation. No LLM is spent deciding whether to spend an LLM.

6. **Sonnet 5.5 as reviewer**, with the draft, the evidence gathered so far and 2 tool turns: it checks, it does not redo.
7. **The Editor** (Part 6).
8. **`TransliterationOut`** carries the reading, `evidence`, `tool_calls`, a step-by-step `trace`, `entities`, `image_notes`, `escalated` and `cost_usd`, rendered as cards in the UI.

| Path | Cost | Latency |
|---|---|---|
| Haiku alone | **~$0.003–0.004** | ~28–35 s |
| Haiku + Sonnet review | $0.02–0.06 | 45–70 s |

---

## Part 6: The Editor. Generate, then retrieve

The last step inverts the usual RAG order: **generate first, then retrieve with the generation**, in the family of HyDE and RARR.

1. The raw translation, stripped of doubt marks, becomes the query; the cartouche supplies a king filter (Unas → `UNIS`, Seti I → `SETY I`, with backfill from an unfiltered search when a king has few passages).
2. `search_translations` runs hybrid search over 1,862 passages, fuses the name variants (Unas / Unis / Wenis), reranks with Cohere and groups by spell.
3. A Haiku **editor** gets the draft and up to 3 whole spells (small-to-big, 3,000 characters each) and returns a typed verdict:
   - `same_text`: the passage is this inscription; rewrite in its published wording, only for sentences the draft supports;
   - `related`: same formula or ritual; borrow wording and rhythm, not content;
   - `none`: smooth the draft alone.
4. Output: the refined translation, the verdict, the `used_passage` id and a one-line note for the reader. The raw translation ships beside it, and any failure falls back to it.

Live results: a Sety I cartouche → Great Hypostyle Hall plate 139, `same_text`, **$0.00045**. Unas → Allen Spell 146 + Piankoff Utterance 213, `same_text`. Name-variant fusion brought Allen's Spell 152 back to the top beside Piankoff's Utterance 219: two independent scholarly translations of the same litany, found from a machine reading of a photo.

---

## Part 7: Human in the loop

- **Ask Thot-Sphinx** (`POST /chat/reading/`) is a stateless chat about one reading. Every turn the client sends a `ReadingSnapshot` (codes per line, the reading, evidence, cartouches, router reasons) and the photo as the first, cached message, so the prefix is byte-identical every turn and caching does its job.
- The chat returns structured `corrections` (line, position, from_code, to_code, reason), validated against the snapshot by `valid_corrections`. The user can also enter up to 3 signs by hand.
- **Apply & re-read** swaps the codes at confidence 1.0 and re-runs the agent with a HUMAN CORRECTIONS block and a `human_feedback` trace step.

On the Hatshepsut temple wall, one correction, **X1 → N28**, let Haiku alone read *xa-m-WAst* with no escalation: **$0.005 instead of $0.06**, a 12 × cost reduction from one click.

---

## Part 8: Guardrails

| Layer | Rule |
|---|---|
| Input caps (422) | ≤ 300 codes, each matching a Gardiner pattern; ≤ 40 cartouche names; capped context, snapshot and history |
| Rate limits per hashed IP | 20 LLM requests / 10 min; 5 readings / UTC day; 1 re-read / hour; detection never limited; failed runs refunded |
| Spend | **$3 / day** for the whole agent; the client sums every call's `cost_usd` and refuses the next, mid-loop included |
| Prompt injection | invisible characters and Unicode tag block stripped, fake role tags removed, text fenced in `<user_message>`, no images in rendered markdown |
| Red team | `scripts/redteam_injection.py`: **6 / 6 attacks blocked** |
| Errors | generic message + `error_id` to the client, full error to the log |

---

## Part 9: Thot-Sphinx, the product

The chat speaks as **Thot-Sphinx**, the guardian creature of Thoth, with `lookup_entity` and `search_books` behind it. Each reply that opens the library shows the passages it used: rank, similarity, pages, book.

Ask for the trial and you get **3 riddles drawn from 36**, 3 attempts each, a hint after the second miss. Answers are checked in code (`RiddleGame`) and never enter the model's context; the server injects a `<trial_state>` block every turn, so the model always knows the true score. Pass, and it carves **your name in a royal cartouche**: spelled from a uniliteral table (plus SH, KH, CH, TH, PH, CK), set in Noto hieroglyphs with lapis inlay on a gilded frame, rendered in **~0.9 s with no API call**. Each gift consumes one passed trial atomically, at most 3 per IP per day.

---

## Part 10: End-to-end evaluation

Component metrics prove components. To prove the system, I evaluated it end to end: **ten real wall photos**, Dynasty V to XXVI, image in, English reading out, scored **by code** against a reviewed ground truth. No LLM judge, no framework: every reading already carries its trace, tool calls, evidence and cost.

Four checks, thresholds fixed before the first run: every king named; no king invented; transliteration similarity ≥ 0.70; ≥ half the key facts in the translation. Two conditions isolate vision from reasoning: **pipeline** (the detector's signs, the product) and **oracle** (true signs, the agent alone).

| Condition | Pass | Partial | Fail | Kings named | Transliteration sim. | Key facts | Invented kings |
|---|---|---|---|---|---|---|---|
| Full pipeline | 3 | 5 | 2 | 8 / 10 | 0.73 | 0.64 | **0** |
| **Oracle (agent alone)** | **8** | 2 | **0** | **10 / 10** | **0.83** | **0.84** | **0** |

- **Zero hallucinated kings in 30 reads**, across Thutmose III, Thutmose IV, Amenhotep III, Horemheb, Ramesses II, Ramesses III, Amasis and Unas.
- **The agent names the right king on every photo** when it gets the true signs.
- **Vision:** 17 of 19 cartouches detected, 15 matched to the right king, about 78% of true signs detected, on photos that include 14 sign types outside the 150 classes.
- **About $0.03 and 50 s per read**, end to end.

The eval paid for itself on the first run. It traced a set of wrong titles to the royal-name lexicon, which stored one transliteration per king and so labelled throne-name cartouches with the birth name. Splitting every titulary into throne and birth spellings took **Ramesses III from 0.61 to 0.94** and let Haiku read it alone for **$0.004 instead of $0.039**; Horemheb rose from 0.67 to 0.88.

---

## What I learned

1. **Deterministic code wherever it can do the job.** Ordering, routing, evidence checks, answer checking and the cartouche gift are code. The LLM does what only an LLM can: read the stone in context.
2. **Every component earns its place with a number.** Hybrid over single channels, rerank on for translations and off for the corpus, plain chunks over semantic, the Viterbi corrector moved from the hot path into a tool: each was an A/B.
3. **Retrieval can repair the query.** `lookup_signs` checks the detector's reading against the attested spellings of the TLA corpus before a single word is translated.
4. **Separate vision error from reasoning error.** The oracle condition shows exactly where the next point of accuracy comes from.
5. **Ship the evidence and the cost with every answer.** Explainability is a data structure, not a paragraph.

---

## What's next

- Corrections on the long-wall chunked path.
- New kings in the titulary lexicon, Amasis first.
- A v10 detector covering the sign types the eval surfaced, with its metrics and confusion matrix.
- Calibrating the router thresholds on the eval traces.

---

## Stack

| Layer | Technology |
|---|---|
| Detection | Ultralytics YOLO11l → ONNX Runtime (CPU), OpenCV, NumPy |
| LLMs | Anthropic SDK: Claude Haiku 5.5, Claude Sonnet 5.5 |
| Retrieval | PostgreSQL 16 + pgvector (HNSW), BM25 n-grams, RRF, OpenAI `text-embedding-3-small`, Cohere `rerank-v5.0-fast`, MCP server |
| Backend | FastAPI, pydantic v2, uvicorn |
| Frontend | React 18, TypeScript, Vite, Tailwind, Zustand, Recharts, self-hosted Noto Sans Egyptian Hieroglyphs |
| Tests | pytest, ~400 tests |

Corpus data: Thesaurus Linguae Aegyptiae (BBAW / AAEW), CC BY-SA 4.0.

Try it at [sphinx.tensorgeek.com](https://sphinx.tensorgeek.com). 
