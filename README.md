# NIST Docs RAG: citation-grounded Q&A with an automated quality gate

A retrieval-augmented generation (RAG) system that answers questions about three NIST publications, cites the exact page and chunk each answer came from, and **declines to answer** when the documents don't support one. Every pull request is scored automatically, and the build fails if quality drops below a threshold.

> **Status:** working end to end. The golden set (34 verified questions) is smaller than I would like, and several results below come from one or two runs. Read [Limitations](#limitations) before trusting any number.

## What it does

- Answers questions about three documents: the **NIST AI Risk Management Framework 1.0** (NIST AI 100-1), the **NIST Cybersecurity Framework 2.0** (NIST CSWP 29) and the **Secure Software Development Framework 1.1** (NIST SP 800-218).
- Every answer carries numbered citations that map back to a file, a PDF page and a chunk ID.
- Declines when the retrieved text doesn't support an answer. There are three layers: a relevance-score gate, the model's own refusal, and citation validation.
- Measures its own quality: a hand-verified golden set, RAGAS faithfulness scoring with a separate judge model, retrieval checks, and a GitHub Actions gate.

Example (real output, lightly trimmed):

```
=== What does task PO.1.1 say?
PO.1.1: Identify and document all security requirements for the organization's software
development infrastructures and processes, and maintain the requirements over time. [3]
  [3] nist_sp_800_218.pdf | PDF p.14 (printed 14) | nist_sp_800_218.pdf-p14-c137
```

## How it works

```mermaid
flowchart LR
    A["PDFs"] --> B["Load and chunk<br/>500 tokens, 100 overlap"]
    B --> C[("ChromaDB<br/>embeddings")]
    B --> D["BM25 index"]
    Q["Question"] --> E["Vector search<br/>top 20"]
    Q --> F["BM25 search<br/>top 20"]
    C --> E
    D --> F
    E --> G["Reciprocal Rank Fusion"]
    F --> G
    G --> H["Cross-encoder re-rank<br/>keep top 8"]
    H --> I{"Relevance gate"}
    I -- "score too low" --> X["Decline"]
    I -- "ok" --> J["LLM answers from the 8 chunks<br/>with numbered citations"]
    J --> K{"Decline and citation checks"}
    K -- "pass" --> L["Answer with sources"]
    K -- "fail" --> X
```

1. **Ingest.** PyPDF loads each PDF page by page, keeping file name and page number. Text is split into chunks of 500 tokens with 100 tokens of overlap, counted with the embedding model's own tokenizer. Chunks never cross a page boundary, so every citation points to one exact page. The three documents produce 198 chunks.
2. **Index.** Chunks are embedded with `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` and stored in ChromaDB (cosine distance). A separate BM25 index uses a tokenizer that keeps identifiers such as `PO.1.1` and `PR.DS-11` in one piece.
3. **Retrieve.** The top 20 from vector search and the top 20 from BM25 are merged with Reciprocal Rank Fusion (k = 60).
4. **Re-rank.** `cross-encoder/ms-marco-MiniLM-L6-v2` scores each (question, chunk) pair together, and the top 8 are kept.
5. **Gate 1.** If the best re-rank score is below -5.0, the system declines without calling the LLM.
6. **Generate.** A versioned prompt (`src/config/prompts.yaml`) tells the model to use only the numbered passages and cite them as `[n]`.
7. **Gate 2.** An answer containing the decline sentence counts as a decline. An answer whose citations don't point to real passages is declined. The parser accepts `[1]`, `[1, 3]` and `【1】` styles.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangChain (PDF loader, text splitter, Chroma, Groq and Ollama integrations, prompts) |
| Vector store | ChromaDB |
| Embeddings | Sentence Transformers: `multi-qa-MiniLM-L6-cos-v1` |
| Keyword search | BM25 (`rank_bm25`) |
| Re-ranker | Sentence Transformers cross-encoder: `ms-marco-MiniLM-L6-v2` |
| Evaluation | RAGAS 0.4.4 (faithfulness) |
| LLMs | Groq-hosted `qwen/qwen3.8-27b` (answers), `openai/gpt-oss-20b` (judge) with `openai/gpt-oss-120b` as fallback judge. Local Ollama `llama3.2` is also supported. |
| CI | GitHub Actions |
| Tests | pytest |

Design notes:

- The re-ranker runs locally. Cohere's hosted re-ranker was ruled out because its free trial key is capped at roughly 1,000 calls a month, which a few evaluation runs would use up.
- The pipeline is linear, so plain LangChain components were enough and LangGraph wasn't needed.
- Prompts live in a versioned YAML file (`v1` baseline, `v2` stricter), and the active version is recorded with every evaluation run.

## Quick start

Requirements: Python 3.12 and a free [Groq](https://console.groq.com) API key (or a local [Ollama](https://ollama.com) install).

```bash
git clone https://github.com/NancyGloria/nist-rag.git
cd nist-rag
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` was generated on Windows. CI installs it on Linux with `--extra-index-url https://download.pytorch.org/whl/cpu` (a smaller CPU-only PyTorch) and skips Windows-only packages.

**Download the documents** into `data/` with these exact file names. The PDFs are not committed to this repository.

| File name | Source |
|---|---|
| `nist_ai_rmf_1_0.pdf` | https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf |
| `nist_csf_2_0.pdf` | https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf |
| `nist_sp_800_218.pdf` | https://nvlpubs.nist.gov/nistpubs/specialpublications/nist.sp.800-218.pdf |

The golden set's page numbers and chunk IDs depend on these exact files. `data/checksums.txt` holds their SHA-256 hashes: `cd data && sha256sum -c checksums.txt` (Linux/macOS).

**Add your key** to a file named `.env` in the project root (it is git-ignored):

```
GROQ_API_KEY=your-key-here
```

**Build the index and ask a question:**

```bash
python -m src.retrieval.vector_store
python -m src.generation.pipeline "What does task PO.1.1 say?"
```

The first run downloads the two small models (about 90 MB each).

**Local mode (no API).** In `src/config/models.yaml`, set the generator to `provider: ollama`, `model: llama3.2`, and `top_n: 3`, then run `ollama pull llama3.2`. On an 8 GB CPU-only laptop this took roughly 90 to 150 seconds per answer. The RAGAS judge needs Groq, so run evaluations with `--no-judge` in local mode.

## Evaluation

**Golden set** (`eval/golden_set.json`): 36 entries, all written and checked by hand against the PDFs.

- 26 answerable base questions (identifier lookups like `GOVERN 1.5`, plain-language questions, and a few whose answer spans two pages)
- 8 unanswerable questions: 2 obviously off-topic, 6 "in-domain traps" that sound relevant but aren't covered (for example, what the AI RMF *Playbook* suggests, which the document points to but doesn't contain)
- 2 deliberate typo variants of existing questions (they don't count toward the 34)
- list-style answers carry a `must_include` list of required terms

**What is measured:**

| Measure | Meaning |
|---|---|
| Behaviour | Answerable questions get answered, unanswerable ones get declined. False refusals and false answers are counted separately. |
| Faithfulness (RAGAS) | Supported claims divided by total claims, scored by a judge model, on answered questions only. |
| Retrieval hit | The expected PDF page appears among the top N chunks. A lenient check, because any expected page counts. |
| Completeness | Required terms from `must_include` appear in the answer. A crude, model-free check. |

**Main commands:**

```bash
python -m eval.check_golden                      # validate the golden set's format
python -m eval.retrieval_check                   # retrieval hit table at several cut-offs (no LLM calls)
python -m eval.run_eval --ids-file eval/ci_ids.txt --gate --pause 40   # the CI evaluation
python -m eval.completeness                      # required-terms check on the newest results file
python -m eval.compare_runs 2                    # compare the last two runs
python -m eval.rejudge --run <results.json> --ids q030        # re-score saved answers with a chosen judge
python -m eval.planted_claim --run <results.json> --ids q005  # does the judge notice a false sentence?
python -m pytest tests -q                        # unit tests
```

A few small helpers (`find_terms`, `diagnose`, `inspect_answer`) show which chunks contain a term, where the right chunk ranked, and what the model saw.

## CI

The workflow `.github/workflows/eval.yml` runs on every pull request that changes more than Markdown files:

1. **Unit tests** (9 tests, no API key): citation parsing and the quality-gate logic.
2. **Evaluation gate:** downloads the three PDFs, verifies their checksums, builds the index, answers the 15 questions in `eval/ci_ids.txt` through Groq, scores them, and applies the thresholds in `eval/thresholds.yaml`.

| Threshold | Value | Meaning |
|---|---|---|
| `min_faithfulness_mean` | 0.85 | Mean faithfulness over answered questions |
| `max_false_answers` | 0 | Unanswerable questions that received an answer |
| `max_false_refusal_rate` | 0.15 | Share of answerable questions that were declined |
| `max_infra_failure_rate` | 0.20 | Share of questions hit by generation or judge errors |

The script exits with code 1 for a **quality failure** and code 2 for an **infrastructure failure** (rate limit, timeout), so a flaky API isn't mistaken for a regression. The thresholds are provisional. See the limitations.

## Results

All numbers were measured in December 2026. Treat them as a snapshot of one small test set.

**Retrieval** (28 answerable questions: 26 base plus 2 typo variants; a hit means the expected page was found):

| Stage | Hits |
|---|---|
| Vector search only, top 5 | 24 / 28 |
| Hybrid (BM25 + vector), top 5 | 26 / 28 |
| Hybrid, top 20 (the candidate pool for the re-ranker) | 28 / 28 |
| After re-ranking, top 3 | 25 / 28 |
| After re-ranking, top 5 | 26 / 28 |
| After re-ranking, top 8 (the setting used) | 28 / 28 |

**End to end.** The 15-question CI subset was run twice with identical settings. Both runs: 15 / 15 questions behaved correctly, faithfulness was 1.0 on all 11 answered questions, and no question's result changed between runs. This is a ceiling effect on a small, fairly easy subset, so it shows stability more than it shows how hard cases would score.

**In-domain traps.** All 6 questions that sound relevant but aren't covered by the documents (blockchain, quantum computing, Kubernetes, the Playbook's suggested actions, CSF implementation examples, prompt injection) were declined by the model.

**Is the judge worth trusting?** I added one false sentence to saved answers ("a mandatory external audit each year") and re-scored them. The faithfulness score dropped in all 7 comparisons for `gpt-oss-20b` (4 distinct answers, two runs) and in 3 of 3 for `gpt-oss-120b`. That sentence is blatant, so this shows the judge notices an invented fact, not a subtle embellishment.

**Speed and cost.**

- Local `llama3.2` on an 8 GB CPU laptop: about 3.6 tokens per second, 90 to 150 seconds per answer.
- Groq: roughly 3 to 10 seconds per answer, with an occasional run that was much slower (about 65 seconds on two questions in one run).
- One CI run measured about 51K writer tokens and 74K judge tokens (plus about 7K on the fallback judge), against free-tier daily caps of 200K per model. That allows roughly one or two evaluation runs per day.

## What went wrong, and how I fixed it

| Problem | What I saw | Fix |
|---|---|---|
| Chunks longer than the embedding model's input | 600-token chunks exceed the model's 512-token limit, so the tail would be silently ignored | Chunk size 500, counted with the model's own tokenizer. The largest chunk is 502 tokens and none exceed 512. |
| Exact identifiers | Vector search missed task `PO.1.1`. The one chunk containing it wasn't in the top 5, while BM25 ranked it first. | Hybrid retrieval with Reciprocal Rank Fusion. Hybrid wasn't strictly better, though: it lost one question vector search had found (q006). Re-ranking a pool of 20 candidates recovered both. |
| A list cut by a page break | The CSF's `RC.RP-01` to `RC.RP-06` span two pages. With 5 chunks, the answer claimed the documents list "only one subcategory". | Retrieve 8 chunks. I found it by checking where the missing chunk ranked: 6th, a score gap of 0.07 behind the 5th. |
| Citation format | The writer model sometimes cites as `【1】` instead of `[1]`. My strict parser treated those answers as uncited and rejected good ones (6 to 9 of 18 answerable questions per run). | A tolerant parser plus unit tests for each format. |
| Unreliable judge | Qwen couldn't finish long answers (1,000 output-tokens-per-minute cap). `gpt-oss-20b` sometimes returned malformed JSON (HTTP 400) on specific inputs. Once it scored 0.333 an answer that re-scored 1.0 twice. | `gpt-oss-20b` as judge with automatic fallback to `gpt-oss-120b`. Every result records which judge produced the score. |
| Faithfulness can't see omissions | The answer to q030 left out half of what was asked, because the needed chunk wasn't retrieved. Faithfulness only checks that stated claims are supported. | A required-terms completeness check (`must_include`). |
| Relevance score can't separate in-domain questions | In-domain unanswerable questions scored higher (up to 5.5) than some answerable ones (as low as -3.7), so no cut-off separates them. | The score gate only catches clearly off-topic questions. In-domain refusals rely on the prompt, and I check them with the 6 trap questions. |
| Typos | A misspelling in q007 pushed its two needed chunks from ranks 4 and 6 to ranks 7 and 8. | The 8-chunk setting just covers it, with a margin of one rank. |
| Windows to Linux CI | PowerShell's `>` wrote `requirements.txt` as UTF-16. CI "installed" nothing and failed at the test step. | Regenerated as UTF-8. The CI install step now stops with a clear error if the package list looks empty, and the PDFs are checksum-verified. |

## Limitations

- **Small golden set.** 34 base questions, written by one person from three documents. The goal for a production system is far larger.
- **Thresholds are provisional.** Two identical runs showed zero spread, so the thresholds were set by reasoning about tolerance, not from a measured spread.
- **The gate checks the mean.** One answer with an unsupported claim can pass: with 11 answered questions, one score of 0.0 still gives a mean of about 0.91. A per-answer floor would catch it, but the judge gave one false low score (0.333) on a good answer, so a floor risks failing builds on judge noise.
- **Judges can miss small embellishments.** They noticed a blatant false sentence. In one early comparison, one judge scored an answer that I judged to contain one unsupported detail as 1.0, while the other scored it 0.8.
- **Scores are not comparable across models.** Results from different writer and judge pairs, or different `top_n`, describe different systems. Each results file records the models used.
- **The retrieval check is lenient.** It counts any expected page as a hit, so it can miss half-evidence on questions that need two pages.
- **Known retrieval gap.** For q030 (the CSF Tiers), the chunk describing the progression from "informal, ad hoc" to "continuously improving" isn't retrieved.
- **Chunks never cross pages.** That keeps page citations exact, but splits some lists.
- **Free-tier quotas limit evaluation.** A single CI run uses a large share of the daily judge budget.
- **Only three English NIST documents.** PDF text extraction also leaves artifacts in tables, such as words split across lines.

## Ideas for next steps

- Grow the golden set toward 50 or more questions, with more paraphrased, multi-chunk and typo cases.
- Replace the hit check with a rank-aware metric such as mean reciprocal rank.
- Allow chunks to span pages and cite a page range.
- Add an answer-completeness metric and judge each answer several times to measure noise.
- Compare against Cohere's hosted re-ranker.

## Repository layout

```
src/
  ingestion/    loader.py, chunker.py
  retrieval/    vector_store.py, bm25_retriever.py (tokenizer), hybrid_retriever.py,
                reranker.py, retriever.py
  generation/   generator.py (prompt use, citation parsing), pipeline.py (answering and gates)
  config/       prompts.yaml (versioned prompts), models.yaml (writer, judge, top_n),
                prompt_loader.py, llm_factory.py
eval/           golden_set.json, ci_ids.txt, thresholds.yaml, gate.py, run_eval.py,
                check_golden.py, retrieval_check.py, completeness.py, compare_runs.py,
                rejudge.py, planted_claim.py, plus small diagnostic helpers
tests/          test_citations.py, test_gate.py
data/           checksums.txt (the PDFs are downloaded, not committed)
.github/workflows/eval.yml
```

## Credits and data

The documents are publications of the U.S. National Institute of Standards and Technology (NIST). The PDFs are not redistributed in this repository, so please download them from NIST using the links above and see NIST's copyright and licensing statements for terms of use.