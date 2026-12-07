# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## Project overview

This repository implements a grounded **RAG-based HR Policy Assistant** for **Tarangini Softworks**. It answers employee HR policy questions using **only** the dynamically generated Markdown handbook (`HANDBOOK_PATH` or `data/handbook.md`), cites the exact handbook section (for example `"4.2 Earned leave"`), rejects superseded policies (`Appendix A`), defends against prompt injection, and refuses unsupported questions with `"Please ask HR"` (`section: None`).

## Architecture

```text
HR Handbook (Markdown)
    ↓
Section-aware parsing (assistant/chunker.py)
  • Preserves section ID, title, chapter, tables, worked examples
  • Linearizes Markdown tables for row-level search
  • Extracts Appendix B abbreviations dynamically
  • Flags Appendix A superseded policies
    ↓
Hybrid retrieval (assistant/retriever.py)
  • Sparse Okapi BM25 + heading weighting
  • Offline TF-IDF (word + char n-grams) + TruncatedSVD (LSA) semantic similarity
  • Appendix B acronym & general English HR synonym expansion
    ↓
Answerability & safety gates (assistant/qa.py)
  • Prompt-injection filter & superseded-policy rejection
  • Two-part question splitting (citing first-part section)
  • Unnormalized BM25 + semantic + IDF-weighted coverage threshold
    ↓
Grounded LLM generation via assistant/llm.py (with offline extractive fallback)
    ↓
{"answer": str (< 800 chars), "section": str | None}
```

## Installation

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies and generate your personal handbook:

```bash
pip install -r requirements.txt
python data/generate.py --me your.email@example.com
```

## Running and testing

Run the full test suite (official starter sample tests + comprehensive custom tests):

```bash
python -m pytest -v
```

Query the assistant interactively from Python:

```bash
python -c "from assistant import answer; print(answer('How many earned leaves do I get?'))"
```

## Environment variables

Do not commit `.env` files or API keys.

- `HANDBOOK_PATH` — Optional path to a custom handbook Markdown file (defaults to `data/handbook.md`). The index cache is keyed by handbook content hash so switching `HANDBOOK_PATH` is safe.
- `LLM_BASE_URL` — OpenAI-compatible chat endpoint base URL (default: `http://localhost:11434/v1` for local Ollama).
- `LLM_MODEL` — Chat model name or deployment name (default: `llama3.2`).
- `LLM_API_KEY` — API key if using a hosted endpoint such as Azure OpenAI (optional for local Ollama).

If no LLM server is running locally, `assistant/qa.py` automatically falls back to a deterministic grounded extractive answerer so offline evaluation and `pytest` still run reliably.

## Design decisions

- **Section-aware chunking (`assistant/chunker.py`):** Splits strictly on `### <id> <title>` headings so every chunk maps cleanly to its handbook section citation and Markdown tables are never split mid-row.
- **Hybrid retrieval (`assistant/retriever.py`):** Combines BM25 (strong on section numbers, grades, cities, numbers, and Appendix B acronyms) with offline `scikit-learn` word/character TF-IDF + `TruncatedSVD` semantic similarity and general HR synonyms—zero external model downloads required.
- **Hallucination prevention (`assistant/qa.py`):** Uses unnormalized BM25, semantic, and IDF-weighted term-coverage thresholds (rejecting unseen compound topics like `"pet insurance"`, `"car loan"`, or `"salary advance"`), plus a strict `<HANDBOOK_CONTEXT>` prompt that instructs the LLM to return `NOT_COVERED` when evidence is missing.
- **Superseded-policy protection:** Sections in `Appendix A` (and any section marked superseded) are excluded from the active retrieval pool so current policies (`5.1`, `4.2`, `7.4`, `8.1`) are always preferred.
- **Prompt-injection protection:** Blocks instruction-override patterns in employee questions and wraps both context and question in explicit data delimiters (`<HANDBOOK_CONTEXT>` / `<EMPLOYEE_QUESTION>`).
- **Two-part questions:** Splits multi-clause questions (`?`, `;`, or `and` followed by a clause starter), retrieves context for both halves, and returns the first part's section per the starter contract.

## Limitations

- In offline extractive fallback mode (when no LLM is reachable), answers quote the best matching sentences or table rows verbatim rather than synthesizing arithmetic (e.g., for Mumbai/Delhi/Bengaluru hotel limits it returns the base grade row alongside the uplift percentage rule).
- Purely novel phrasing not covered by word/subword overlap or the general HR synonym map may be conservatively refused as `"Please ask HR"` when running without an LLM.

## AI usage note

I used an AI coding assistant during development as an engineering aid for:
- reviewing the starter repository structure and API contract,
- brainstorming the section-aware chunking, table linearization, and hybrid BM25 + TF-IDF/LSA retrieval design,
- writing and debugging modular Python code and the custom `pytest` test cases in `tests/test_assistant.py`, and
- organizing documentation in `README.md` and `RESEARCH.md`.

All generated code, test cases, and evaluation results were inspected, run locally, debugged, and verified so that I understand every component and can explain the full pipeline in my walkthrough video.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it should refuse, and explain one design choice in your own words.
