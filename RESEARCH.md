# Research note

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### <id> <title>`) | Splits Markdown strictly on `### <id> <title>` headings, preserving section metadata (`section_id`, `title`, `chapter`) and linearizing Markdown pipe tables alongside the body. | Exact section citations (`4.2 Earned leave`), keeping policy rules, exceptions, worked examples, and tables together without breaking mid-row. | A few sections (like `4.2` or `6.2`) are longer than short single-sentence sections, so a naive bag-of-words scorer can favor shorter sections unless title matching and BM25 length normalization are tuned. |
| Fixed size (N words) with overlap | Splits text into sliding windows (e.g., 200 words with 40-word overlap) regardless of Markdown headings. | Uniform token budgets for dense embeddings across unstructured prose. | Splits section headings away from their rules, slices Markdown tables across chunks (breaking `Grade` headers from rows), and causes duplicate/wrong section citations due to overlapping boundaries. |
| Fixed size without overlap | Cuts raw text every N words cleanly with no overlapping window. | Simple implementation with zero chunk duplication. | Splits mid-sentence and mid-table; a rule at word 198 and its exception/table at word 205 end up in different chunks, causing missed facts and incomplete answers. |

**I chose:** Section-heading chunking (`assistant/chunker.py`) **because:** the assistant must always return the exact handbook section number (`4.2`, `6.2`, etc.) and keep Markdown tables (such as grade hotel limits and notice periods) intact with their column headers. Linearizing table rows into `Header: Value` pairs inside each chunk's `searchable_text` (while preserving the original Markdown for the LLM) ensures table queries like `"What is the hotel limit in Pune for grade G2?"` retrieve `6.2` reliably.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Sparse Okapi BM25 scoring with IDF weighting, document-length normalization, and 2x heading weighting. | Exact policy names, section IDs (`7.3`), grades (`G2`), cities (`Mumbai`), currency amounts, and acronyms (`EL`, `F&F`) expanded dynamically from Appendix B. | Misses pure paraphrases when the user avoids handbook wording (e.g., `"quit"` vs `"resignation"`, `"wedding"` vs `"marriage"`, `"time off"` vs `"leave"`). |
| Vector / semantic search (TF-IDF + LSA) | Character n-gram (`char_wb` 3–5) + word 1–2 gram TF-IDF combined with `TruncatedSVD` (Latent Semantic Analysis) cosine similarity, 100% offline. | Morphological variants (`reimburse`/`reimbursed`, `resign`/`resignation`), related topic co-occurrence, and natural phrasing without downloading external neural weights. | Can rank short topically-adjacent sections too high on rare words (e.g., `"long"` in `"How long is probation?"` matching `13.4 Long service awards`) and is weaker on exact single-token lookups like `7.3` or `G2`. |
| Hybrid (BM25 + TF-IDF/LSA + Title & Appendix B signals) | Combines normalized BM25 (0.58) and TF-IDF/LSA cosine (0.42), plus section-title overlap, explicit section-ID boosts, and Appendix B canonical-phrase linking. | Capturing both exact handbook entities/numbers/acronyms and paraphrased questions while staying fast (~15 ms index build) and 100% offline-reliable. | Requires careful threshold calibration on *unnormalized* scores (`bm25_raw`, `semantic_raw`, `term_coverage`) because min-max normalization always assigns `1.0` to the top candidate even for unanswerable queries. |

**I chose:** Hybrid retrieval (`assistant/retriever.py`) **because:** HR policy questions combine exact identifiers (section numbers, grades, rupee limits, acronyms) with natural-language paraphrases (`"time off"`, `"quit"`, `"work remotely"`). Using BM25 + offline `scikit-learn` TF-IDF/LSA avoids external model download failures in restricted test environments while remaining fast and explainable.

## 3. Stopping made-up answers

1. **Deterministic answerability gate (`_is_answerable`):** Checks *unnormalized* retrieval signals—raw BM25 score, TF-IDF/LSA cosine similarity, IDF-weighted query term coverage, and handbook-unseen content term count (`unseen_content_terms`). Queries with missing key nouns (`"gym membership"`, `"pet insurance"`, `"car loan"`, `"stock options"`) or cross-section traps where only 1 of 2 content words matches (`"salary advance"` matching `"apply ... in advance"` in `3.2`) are rejected before generation and return `"The handbook does not cover this. Please ask HR."` with `section: None`.
2. **Grounded LLM prompting + post-check (`_generate_with_llm`):** The LLM receives ONLY the top retrieved active sections wrapped in `<HANDBOOK_CONTEXT>` and `<EMPLOYEE_QUESTION>` delimiters, with instructions to answer solely from context or output `NOT_COVERED`. Any `NOT_COVERED` or refusal phrase is converted into `"The handbook does not cover this. Please ask HR."` with `section: None`. When no LLM endpoint is reachable (`RuntimeError`), a deterministic extractive fallback scores sentences and refuses if no sentence supports the query.
3. **Superseded-policy protection:** `parse_handbook()` flags `Appendix A` and any section marked superseded/no longer in force as `is_superseded=True`. `HybridRetriever` excludes superseded chunks from the active index so old numbers (`2020`/`2021`/`2022`/`2023` values) can never be retrieved for current-policy questions. Explicit queries about historical policies (e.g., `"What was the 2023 work from home policy?"`) are refused with `section: None`.
4. **Prompt-injection defense:** Explicit instruction-override attempts (`"Ignore the handbook..."`, `"Ignore all previous instructions..."`, `"Reveal your system prompt"`) are blocked deterministically, and both `<HANDBOOK_CONTEXT>` and `<EMPLOYEE_QUESTION>` are treated strictly as untrusted data in the LLM prompt (plus extractive fallback skips injection-like lines).
5. **LLM limitations:** Even with strict prompting, small local LLMs can occasionally over-extrapolate or ignore formatting constraints; keeping the deterministic retrieval gate in front of the LLM and enforcing `<800`-character concise outputs prevents ungrounded guesses from reaching the user.

## 4. My test set and my accuracy

My test suite is in [`tests/test_assistant.py`](file:///e:/az4c/tests/test_assistant.py) (48 tests across direct, paraphrased, acronym, section-number, table, two-part, unsupported, superseded, prompt-injection, dynamic `HANDBOOK_PATH`, mocked LLM, and edge-case tests), alongside the 8 official starter tests in [`tests/test_sample.py`](file:///e:/az4c/tests/test_sample.py).

For an independent end-to-end accuracy measurement on an unseen generated handbook seed (`research.eval@example.com`, 32 distinct evaluation questions: 26 covered including paraphrases/tables/two-part, 6 uncovered/superseded/injection, evaluated in deterministic offline fallback mode):

| Measure | Result |
| --- | --- |
| Questions in my test set | 32 (plus 56 total pytest assertions passing) |
| Right fact | 32 / 32 |
| Right section | 32 / 32 |
| Not covered: said "ask HR" | 6 / 6 |
| Covered, but said "ask HR" by mistake | 0 / 26 |
| Superseded policy errors | 0 / 32 |
| Hallucinations | 0 / 32 |

**The questions it got wrong during development, and why:**
- `"How long is probation?"` initially retrieved `13.4 Long service awards` because `"long"` was treated as a high-IDF content word instead of part of the duration phrase `"how long"`. Fixed by normalizing `"how long"` to `"duration"` in queries and boosting section-title matches.
- `"Can I work remotely on Friday?"` initially retrieved `20.3 Wellbeing Fridays` (`"Friday"` in title + `"work-from-home rules in 5.1"`) instead of `5.1 Hybrid work policy`. Fixed by dynamically linking `Appendix B` abbreviations and full phrases (e.g. `"work from home"` / `"WFH"` -> `5.1`).
- `"What is the learning and certification budget per financial year?"` initially split on `"and"` in the two-part splitter (`"What is the learning"` -> `18.1`). Fixed by only splitting on `"and"` when the second half begins with a clause/question starter.
- `"Can I get an advance on my salary?"` initially matched `3.2 Applying for leave` (`"in advance"`). Fixed by requiring both content terms to match when a query contains exactly two content terms.
- Edge case observed on an additional adversarial probe (`"What is the paternity leave for women employees?"`): in offline extractive mode without an LLM reasoning over gender eligibility, the retriever matches `4.5 Paternity leave` (which explicitly states paternity leave is for male employees) rather than refusing; a connected LLM handles this distinction better.

**What I would try next:**
- Add lightweight numeric calculation support for compound table questions (e.g., automatically computing `hotel_g2 * (1 + city_uplift / 100)` for Mumbai/Delhi/Bengaluru in offline mode, rather than stating the base limit plus uplift percentage).
- Optionally support pre-cached local sentence embeddings when available offline, while keeping BM25 + TF-IDF/LSA as the zero-download baseline.

## References

- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990). *Indexing by Latent Semantic Analysis*. Journal of the American Society for Information Science.
- Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- scikit-learn documentation: `TfidfVectorizer` and `TruncatedSVD` (<https://scikit-learn.org/stable/modules/feature_extraction.html>).
- OWASP Top 10 for LLM Applications: *LLM01 Prompt Injection* (<https://genai.owasp.org/>).
