# Retrieval Experiments Log: ragrefine Reranking and Chunking

*As of 2026-11-12*

> Numbers below were measured on the shared collection from before per-user libraries. The eval scripts now take `--owner <username>` and read that user's own library, so rerun them there to compare.

## Summary

Reranking dense results with ragrefine's TinyBERT cross-encoder raised MRR from 0.64 to 0.80 on 56 gold questions. Changing the chunker made no measurable difference.

- **Reranker vs dense (51 chunks, 56 questions):** R@1 rose from 0.50 to 0.70 (TinyBERT) or 0.77 (MiniLM). Misses at k=5 fell from 11 to 4 or 2.
- **Cost:** TinyBERT adds about 0.3 s per query on CPU. MiniLM adds about 2.6 s for 0.06 more MRR.
- **Lexical fusion** (ragrefine's term-coverage channel) lowered R@1 (0.68 vs 0.77 for MiniLM alone). It isn't worth enabling.
- **Chunker comparison (50 common questions):** HybridChunker and a recursive splitter on the same Docling output are within noise (dense MRR 0.62 vs 0.63). PyPDF + recursive scored best without reranking (R@5 0.90), partly because overlap inflates the metric.
- **Decision supported:** add a neural-only reranker with TinyBERT as the default, skip lexical fusion, and treat chunking as secondary to fixing orphan chunks and parsing problems.
- **Update (Experiment 4):** HybridChunker was replaced by Docling markdown + header split + recursive splitter. On the rebuilt store the reranking gain holds (MRR 0.66 dense → 0.85 TinyBERT, 0.89 MiniLM). The ElevenLabs orphan-chunk miss is still open.
- **Update (Experiment 5):** the reranker is now in the app (`app/retrieve.py`, TinyBERT, pool 30, top 5) and the eval runs the shipped code path: MRR 0.66 → 0.85, R@1 0.52 → 0.79, +320 ms per query.

## Setup

All experiments score retrieval only, against fixed gold questions, with no LLM judge. Experiments 1–3 ran on HybridChunker chunks (51 chunks); Experiment 4 runs on the recursive-splitter chunks adopted afterwards (66 chunks).

| Document | Chunks (HybridChunker) | Gold questions |
| --- | --- | --- |
| receipt.pdf (mobile recharge receipt) | 1 | 4 |
| 1802.10508v1.pdf (BraTS 2017 segmentation paper) | 17 | 24 |
| 2603.05413v1.pdf (enterprise realtime voice agents tutorial) | 33 | 28 |
| **Total** | **51** | **56** |

- **Index:** Chroma, cosine distance. Embeddings come from nomic-embed-text:v1.5 via Ollama, with the `search_document:` and `search_query:` prefixes added at embedding time.
- **Relevance rule:** a chunk is relevant if it comes from the question's source document and contains every `answer_contains` string (NFKC, lowercased, whitespace collapsed). Labels survive re-chunking.
- **Metrics:** recall@1, @3 and @5 (a relevant chunk within the top k), MRR, and p50/p95 latency per query. The candidate pool is the dense top 30.
- **Rerankers:** ragrefine 0.3.0 `SentenceTransformersReranker`, using `cross-encoder/ms-marco-TinyBERT-L2-v2` ("tiny") and `cross-encoder/ms-marco-MiniLM-L6-v2` ("minilm"). The lexical channel is ragrefine's `LexicalRanker` (unique query-term coverage over the candidate pool), fused with `ReciprocalRankFusion` (k=60).
- **Hardware:** i5-11400H (6 cores, 12 threads), 15.8 GB RAM, CPU-only PyTorch 2.15.0. The RTX 3050 (4 GB) was not used.
- **Code:** harness in `eval/run.py`, questions in `eval/qa.jsonl`.

## Experiment 1: ragrefine reranking vs dense, small corpus

**Question:** does a cross-encoder reranker beat plain dense retrieval?
**Corpus and questions:** 18 chunks (receipt and BraTS paper), 28 questions.

| Config | R@1 | R@3 | R@5 | MRR | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- |
| dense (baseline) | 0.46 | 0.71 | 0.75 | 0.61 | 50 ms | 74 ms |
| tiny (TinyBERT-L2) | 0.75 | 1.00 | 1.00 | 0.84 | 206 ms | 261 ms |
| minilm (MiniLM-L6) | 0.82 | 1.00 | 1.00 | 0.90 | 1,599 ms | 1,871 ms |
| lexical + minilm, RRF-fused | 0.68 | 0.93 | 1.00 | 0.81 | 1,461 ms | 1,562 ms |

- **Misses at k=5:** dense missed 7 questions (HGG/LGG case counts, number of institutions, dropout probability, optimizer, training time per network, main mode of error, BraTS 2015 ranking). All three reranked variants missed none.
- **Example:** for "How many HGG and LGG cases are in the BraTS 2017 training dataset?", dense ranked three results-table chunks first and missed the introduction chunk holding "210 HGG and 75 LGG". MiniLM ranked that chunk first.

**Conclusion:** reranking gave a large gain. MRR rose from 0.61 to 0.84 (tiny) and 0.90 (minilm). MiniLM beat TinyBERT but cost about 8 times more latency. Fusing the lexical channel lowered R@1. The corpus was smaller than the pool of 30, so the reranker scored every chunk. These numbers are a best case, and R@3 and R@5 of 1.00 are saturation.

## Experiment 2: reranker variants on the larger corpus

**Question:** does the Experiment 1 result hold with more documents and questions?
**Corpus and questions:** 51 chunks (adds the voice-agent paper), 56 questions.

| Config | R@1 | R@3 | R@5 | MRR | p50 | p95 | Misses at k=5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense (baseline) | 0.50 | 0.75 | 0.80 | 0.64 | 67 ms | 105 ms | 11 |
| tiny | 0.70 | 0.93 | 0.93 | 0.80 | 286 ms | 330 ms | 4 |
| minilm | 0.77 | 0.95 | 0.96 | 0.86 | 2,595 ms | 3,155 ms | 2 |
| lexical + minilm | 0.68 | 0.91 | 0.98 | 0.80 | 2,483 ms | 3,284 ms | 1 |

**Questions missed at k=5:**
- **dense (11):** the 7 from Experiment 1, plus average inter-token latency, vLLM version that works reliably, Fish Speech word error rate, and the number of speech-to-speech models in the survey.
- **tiny (4):** time to first token for Qwen2.5-7B on vLLM, ElevenLabs time to first byte, the wrong ElevenLabs method name (`convert_as_stream`, which dense had found), and the number of speech-to-speech models.
- **minilm (2):** average inter-token latency, ElevenLabs time to first byte.
- **lexical + minilm (1):** ElevenLabs time to first byte.

**Conclusion:** the reranking gain held at 2.8 times the chunks and twice the questions (MRR 0.64 to 0.80 or 0.86). MiniLM's edge over TinyBERT was 0.06 MRR and 4 questions at R@1, at about 9 times the latency. MiniLM's p50 was 1.6 s in Experiment 1 and 2.6 s here, so timings on this CPU are noisy. The lexical channel again lowered R@1 (0.68 vs 0.77), though its R@5 was the highest, a gap of one or two questions. One question, ElevenLabs time to first byte, missed in every configuration. The cause is an ingest problem described under Ingest findings below.

## Experiment 3: HybridChunker vs recursive splitters

**Question:** does Docling's HybridChunker beat a recursive character splitter?
**Method:** four chunkings of the same three PDFs, each in a temporary index. Scores use the 50 questions whose answers appear verbatim in all four variants (6 questions were dropped because a label wasn't found in at least one variant).

| Variant | Description | Chunks | Avg chars |
| --- | --- | --- | --- |
| hybrid (current) | HybridChunker, nomic tokenizer, 512 tokens, headings prepended, references dropped, no overlap | 51 | 1,081 |
| rec + docling-md | Docling markdown export, recursive splitter 1500/150 | 60 | 1,103 |
| hdr + rec + docling-md | Markdown header split, then recursive 1500/150 | 72 | 918 |
| rec + pypdf (original) | PyPDF text, recursive 1000/250, references kept | 79 | 862 |

| Variant | Config | R@1 | R@3 | R@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| hybrid (current) | dense | 0.48 | 0.74 | 0.78 | 0.62 |
| | tiny | 0.70 | 0.96 | 0.96 | 0.81 |
| rec + docling-md | dense | 0.48 | 0.72 | 0.80 | 0.63 |
| | tiny | 0.72 | 0.90 | 0.96 | 0.82 |
| hdr + rec + docling-md | dense | 0.48 | 0.74 | 0.80 | 0.63 |
| | tiny | 0.76 | 0.92 | 0.96 | 0.85 |
| rec + pypdf (original) | dense | 0.56 | 0.82 | 0.90 | 0.71 |
| | tiny | 0.80 | 0.92 | 0.96 | 0.87 |

**Conclusion:** HybridChunker showed no measurable advantage on this eval.
- **Same parser, different chunker:** hybrid and recursive-on-Docling are within noise (dense MRR 0.62 vs 0.63, reranked 0.81 vs 0.82).
- **PyPDF + recursive scored highest** without reranking (R@5 0.90, MRR 0.71).
- **A reranker erases most of the gap.** All four reach R@5 = 0.96 after reranking.
- **Smaller chunks scored better.** Average chunk length falls from 1,081 to 862 characters as dense R@5 rises from 0.78 to 0.90.

**Why this is not a verdict against HybridChunker:**
- Overlapping chunkers (the recursive variants) can put the same fact in two chunks, so there are two ways to be right. Hybrid has no overlap. This inflates the PyPDF numbers by an unknown amount.
- The gold questions are prose facts. Table values were excluded because Docling garbles them, so table-aware splitting and heading context are not tested.
- The BraTS questions were written after reading Hybrid's chunks, which could favor Hybrid. PyPDF still scored higher, so this bias doesn't explain the result.
- Fifty questions mean one question is 0.02. Only the PyPDF dense advantage is large enough to take seriously.

## Decision: replace HybridChunker (2026-11-12)

Based on Experiment 3, `app/ingest.py` now chunks with Docling `export_to_markdown()` → `MarkdownHeaderTextSplitter` (h1–h3, headers kept) → `RecursiveCharacterTextSplitter` (1500 characters, 150 overlap).

- **Also applied:** Docling placeholder comments are stripped, markdown-escaped underscores are restored, reference sections are dropped, text is NFKC-normalized.
- **Trade-offs accepted:** chunk metadata no longer has a `page` number (markdown export carries none), and header-only sections can still produce tiny chunks.
- **Operational note:** the file hash does not cover chunk settings. After changing them, delete `chroma_db/` and re-ingest.

## Experiment 4: reranker re-run on the new chunking

**Question:** does the reranking gain hold after the chunker change?
**Corpus and questions:** 66 chunks (receipt 1, BraTS 28, voice paper 37), all 56 questions. The six identifier questions that were unmatched in Experiment 3 now count, because the underscore fix restored `eleven_turbo_v2_5`, `check_availability` and similar names.

| Config | R@1 | R@3 | R@5 | MRR | p50 | p95 | Misses at k=5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense (baseline) | 0.52 | 0.75 | 0.86 | 0.66 | 56 ms | 84 ms | 8 |
| tiny | 0.79 | 0.89 | 0.93 | 0.85 | 294 ms | 352 ms | 4 |
| minilm | 0.82 | 0.95 | 0.98 | 0.89 | 2,685 ms | 2,867 ms | 1 |
| lexical + minilm | 0.75 | 0.91 | 0.96 | 0.84 | 2,714 ms | 3,080 ms | 2 |

**Questions missed at k=5:**
- **dense (8):** number of institutions, dropout probability, training time per network, main mode of error, BraTS 2017 validation case count, average inter-token latency, vLLM version, number of tutorial chapters.
- **tiny (4):** time to first token for Qwen2.5-7B on vLLM, ElevenLabs time to first byte, the wrong ElevenLabs method name, number of speech-to-speech models.
- **minilm (1):** ElevenLabs time to first byte.
- **lexical + minilm (2):** main mode of error, ElevenLabs time to first byte.

**Conclusion:** the reranking gain holds on the new chunking (MRR 0.66 → 0.85 TinyBERT, 0.89 MiniLM). Against Experiment 2 on the same 56 questions, dense MRR moved from 0.64 to 0.66 and TinyBERT MRR from 0.80 to 0.85. The new chunking looks no worse than HybridChunker and possibly better, but the corpora differ (66 vs 51 chunks) and the gaps are a few questions, so this is not a controlled comparison. Lexical fusion again lowered R@1 (0.75 vs 0.82). The ElevenLabs time-to-first-byte question still misses in every reranked config, so the orphan-chunk problem was not fixed by this switch.

## Experiment 5: shipped `app/retrieve.py` vs dense

**Question:** does the production retrieval path (not a scratch script) reproduce the reranking gain?
**Setup:** `retrieve(query, k=30, n=30)` from `app/retrieve.py`: Chroma dense top-30, then `Refiner(reranker=SentenceTransformersReranker("cross-encoder/ms-marco-TinyBERT-L2-v2"))`, neural-only, no fusion. Same 66-chunk store and 56 questions as Experiment 4. Settings: `RERANK_MODEL`, `CANDIDATES=30`, `TOP_K=5` in `app/settings.py`.

| Config | R@1 | R@3 | R@5 | MRR | p50 | p95 | Misses at k=5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense | 0.52 | 0.75 | 0.86 | 0.66 | 38 ms | 74 ms | 8 |
| rerank (TinyBERT) | 0.79 | 0.89 | 0.93 | 0.85 | 359 ms | 438 ms | 4 |

**Questions missed at k=5 (rerank):** Qwen2.5-7B time to first token on vLLM, ElevenLabs time to first byte, the wrong ElevenLabs streaming method name, number of speech-to-speech models in the survey.

**Conclusion:** the shipped path matches the Experiment 4 TinyBERT numbers (MRR 0.85, R@1 0.79), so the gain is not an artifact of the scratch harness. Cost is about 320 ms extra per query on CPU. The remaining misses are chunk-content problems (orphan chunk, fragments), which a reranker cannot fix. Tests: 3 offline unit tests with an injected fake cross-encoder, plus 1 integration test with the real model (the receipt-amount chunk ranks first among three).

## Experiment 6: merge tiny chunks into the previous one

**Question:** does gluing chunks under `MIN_CHUNK = 350` characters to the previous chunk (when the result fits in `CHUNK_SIZE`) fix the orphan-chunk miss?
**Setup:** `chunk()` in `app/ingest.py` merges after splitting. Store rebuilt (`chroma_db/` deleted, three PDFs re-ingested): 56 chunks (was 66), same 56 questions. Not a controlled comparison, since the corpus changed.

| Config | R@1 | R@3 | R@5 | MRR | p50 | p95 | Misses at k=5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense | 0.50 | 0.77 | 0.86 | 0.65 | 43 ms | 65 ms | 8 |
| rerank (TinyBERT) | 0.79 | 0.88 | 0.91 | 0.85 | 301 ms | 334 ms | 5 |

**Questions missed (rerank):** ElevenLabs model name, Qwen2.5-7B time to first token, ElevenLabs time to first byte, wrong ElevenLabs method name, number of speech-to-speech models.

**Conclusion:** the merge worked mechanically: one chunk now holds the ElevenLabs paragraph (`eleven_turbo_v2_5`) and `TTFB: 219-236ms`. It did not help retrieval. That chunk is mixed-topic (the tail of the vLLM section plus the whole ElevenLabs section) and carries the heading "4.3 Streaming LLM (vLLM)", so the cross-encoder ranks it low for both ElevenLabs questions. Misses went from 4 to 5 and MRR is unchanged (0.85). Backward merging fixes the orphan but creates a chunk whose label is wrong. The heading path lives only in metadata, not in the embedded text, so a fragment cannot recover its topic. Next candidate: prepend the heading path to each chunk's text (or merge forward into the next section), then re-measure.

## Experiment 7: agent versus one-shot answers (2026-11-12)

**Question:** does the tool-using agent (`agent/graph.py`: prefetch, 6 tools, call limit 4) answer better than one-shot `answer()`?

**Setup:** `python -m eval.agent_run`, the same 56 questions, the 116-chunk store (4 documents, so not comparable to Experiments 1–6), DeepSeek `deepseek-v4-flash`, fresh thread per question. An answer counts as correct if it contains all `answer_contains` strings.

| | Correct (strict match) | p50 | p95 | Tool calls per question | Tokens in/out per question |
|---|---|---|---|---|---|
| one-shot | 36/56 | 1.7 s | 2.7 s | 0 | not measured |
| agent | 40/56 | 2.2 s | 9.1 s | 0.7 | 4,814 / 253 |

Tools used across the run: `grep_document` 18, `read_neighbors` 9, `search_documents` 7, `read_section` 5, `list_documents` 1. Most questions needed none: the prefetch already held the answer.

**The strict match undercounts both systems.** I read the 16 disagreements and 5 of the 10 "both wrong" answers. Every one of those 21 states the expected value, but worded differently ("210 HGG (high grade glioblastoma) and 75 LGG", "**337 ms P50**" where the label wants `337ms p50`, `p_drop = 0.3` where it wants `pdrop = 0.3`). The agent's strict "wins" and "losses" are mostly this wording noise, so 40 vs 36 is not evidence of a real accuracy gap. Not read: the other 5 "both wrong" answers.

**What is real:**
- The known one-shot failures are fixed by the agent. ElevenLabs TTFB now returns 219–236 ms (via `grep_document`, `search_documents`, `read_neighbors`), vLLM TTFT returns 337 ms P50, and the speech-to-speech count, the wrong method name and the `speech_final` question are answered correctly (one-shot misses on the strict match).
- Simple questions cost almost the same as one-shot (p50 2.2 s vs 1.7 s), because the prefetch answers them with no tool call.
- Hard questions cost more: p95 is 9.1 s, from 2–3 tool rounds.
- The agent is more verbose. It adds context and extra numbers, for example the radiomics answer quotes two figures where one-shot gave 517 directly.

**Not measured:** follow-up questions and clarifying questions, which are the main reason to use an agent. The 56 questions are single-turn. A live check showed a follow-up ("which model does it use?") answered from thread memory in 2.2 s.

**Decision:** use the agent as the default for `/chat`. It is not worse on single questions and it rescues the hard ones. Keep `/ask` one-shot as the cheap, predictable path. A real accuracy number needs an LLM judge or hand labels for the answers, which this experiment does not have.

## Experiment 8: local Qwen3.5 0.8B instead of DeepSeek (2026-11-12)

**Question:** can the local `qwen3.5:0.8b` (Ollama, thinking off, 16K context) replace DeepSeek for one-shot answers and for the agent?

**Setup:** same as Experiment 7 (`python -m eval.agent_run`, 56 questions, 116-chunk store, same strict string match). Only `LLM_PROVIDER` changed.

| | Correct (strict match) | p50 | p95 | Tool calls per question | Tokens in/out per question |
|---|---|---|---|---|---|
| one-shot, Qwen | 38/56 | 2.3 s | 10.1 s | 0 | not measured |
| agent, Qwen | 31/56 | 2.4 s | 4.9 s | 0.3 (`search_documents` only, 16 in total) | 3,957 / 90 |
| *one-shot, DeepSeek (Exp. 7)* | *36/56* | *1.7 s* | *2.7 s* | *0* | *not measured* |
| *agent, DeepSeek (Exp. 7)* | *40/56* | *2.2 s* | *9.1 s* | *0.7* | *4,814 / 253* |

**The strict match is unreliable here too.** I read 14 of the mismatched answers. Some are wording only (Deepgram P50 "337 and 509 ms", inter-token latency "34ms", "210 HGG and 75 LGG" in bold). Others are real errors:
- Wrong numbers: the BraTS Dice question quotes test-set figures (0.858, 0.647) for the validation set.
- Wrong field: the receipt's "order ID" is answered with the mobile number, and "which mobile number was recharged" is answered "not stated".
- Invented content: "which ElevenLabs model" is answered with a description of speech-to-speech models.
- The agent leaked prompt text into an answer ("at line `[n] file | section heading | chunk i`").

**What this says:**
- The agent does not help on Qwen. It called a tool on only 0.3 questions in 1, and never used `grep_document`, `read_section` or `read_neighbors`, which are what fixed the hard questions on DeepSeek. The three hard questions (ElevenLabs TTFB, vLLM TTFT, wrong method name) are missed by both Qwen modes.
- On Qwen, one-shot (38) beats the agent (31). With DeepSeek it was the other way round (40 vs 36).
- Speed is fine once the model is loaded (p50 about 2.3 s). The slow cases (p95 10 s) are the first call after Ollama swaps models.
- A 0.8B model follows the long agent prompt and six tool schemas poorly. A larger local model (for example a 4B–8B Qwen) is the obvious next test; it was not tried.

**Decision (2026-11-12):** not adopted. The project stays on DeepSeek `deepseek-v4-flash`, and the Ollama code path was removed again. The Qwen answers are kept in `eval/agent_run_answers.qwen-0.8b.json`. A larger local model (4B–8B) was not tried.

## Ingest findings

| Finding | Evidence | Effect | Candidate fix |
| --- | --- | --- | --- |
| Orphan chunk | Voice paper chunk 16, heading "Measured latency.", 108 characters. It holds `TTFB: 219-236ms` but not the word "ElevenLabs". Docling parsed a bold run-in label as a top-level heading, dropping the parent path "4.4 … (ElevenLabs)" | The ElevenLabs TTFB question missed in all four configs. 7 of 33 voice-paper chunks are under 350 characters (21%), against 0 of 17 for the BraTS paper | Merge tiny chunks into the previous one; return neighbor chunks with a hit |
| Formula placeholder in text | `<!-- formula-not-decoded -->` is stored as chunk text (BraTS chunk 6; voice paper chunks 2, 12 and 18) | Noise in the embedded text | Fixed 2026-11-12: `chunk()` strips Docling's `<!-- -->` placeholders |
| Table parsing | BraTS Tables 1 and 2 lose column structure (`Dice.whole core = 0.895 0.828`). Table 4 splits mid-row across chunks 13 and 14 and carries heading "3.1 Segmentation" instead of 3.2 | Exact table-value questions are unreliable. They were left out of the gold set | Not a retrieval problem. Needs a parsing fix or a table-aware step |
| Receipt layout | The default pipeline lists all labels first, then all values | Label-to-value pairing depends on the reader counting positions | Parsing issue, deferred |
| Docling VLM through Ollama | `ibm/granite-docling:258m` returned `<loc_>`-tagged text without DocTags element tags (`<text>`, `<section_header>`). Docling reported success with 0 text items | The Ollama backend produced an empty document. Likely cause: special tokens stripped by Ollama (unconfirmed) | Use the default pipeline |
| Reference lists | 3 of 20 BraTS chunks were reference-list chunks and are dropped at ingest | Less noise in the index | Already implemented |
| Escaped underscores in markdown export | Docling's markdown export writes `eleven\_turbo\_v2\_5` (26 occurrences in the voice paper, the only escaped character found). This is why 6 identifier questions were unmatched in the markdown variants of Experiment 3 | Identifiers and code names are stored with backslashes, which hurts exact-name queries and shows up in LLM context | Fixed 2026-11-12: `chunk()` restores `_`; covered by a unit test |

## Caveats

- **Small corpus.** 51 chunks means recall@5 covers 10% of the corpus. Treat small gaps between configs as noise.
- **Small question set.** 56 questions, with one question worth 0.018. Reranker versus dense is a large, stable difference. TinyBERT versus MiniLM is not (4 questions at R@1).
- **Pool limits.** The reranker only sees the dense top 30. That was the whole corpus in Experiment 1 and 59% of it in Experiment 2. At scale, the dense stage caps recall.
- **Relevance rule.** Substring matching rewards overlapping chunkers and ignores whether the chunk is a good answer source.
- **Timing noise.** MiniLM's p50 varied from 1.6 s to 2.6 s across runs on the same machine.
- **No answer-level evaluation.** Nothing here measures the LLM's final answers.
- **ragrefine's own evidence** is SciFact nDCG@5 (0.459 dense, 0.611 TinyBERT-L2 on CPU, 0.626 MiniLM-L6 on CUDA) and an inconclusive 13-query end-to-end test. These experiments are the first measurement on this project's documents.

## Next steps

1. ~~Add `app/retrieve.py`~~ Done (Experiment 5).
2. **Fix the orphan-chunk problem:** merge tiny chunks into the previous one (placeholder and underscore fixes are done). Re-ingest and re-run `eval.run`. The ElevenLabs miss should clear.
3. **Test a smaller chunk size** (1,000 vs 1,500 characters), since smaller chunks scored better in Experiment 3. Consider prepending the heading path to every sub-chunk before embedding.
4. **Add table-focused gold questions**, and change the metric so overlapping relevant chunks don't double count. Then test whether Docling earns its conversion cost.
5. **Add neighbor expansion** (return the hit plus adjacent chunks) and evaluate it with a context-based metric.
6. **Grow the corpus** to roughly 100+ chunks, with 5–8 more PDFs, before choosing between TinyBERT and MiniLM.
7. **Revisit agentic page reading** once generation and an LLM choice exist.

**Open decisions:** the reranker default (TinyBERT or MiniLM), and whether to keep Docling or return to PyPDF once the table test exists.
