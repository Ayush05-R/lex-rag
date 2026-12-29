# Phase 06 — Retrieval and Generation

**Branch:** `feat/phase-retrieval`
**Modules:** `app/core/retriever.py`, `llm.py`, `rag_pipeline.py`, `config.py`
**Scripts:** `data/scripts/ask.py`
**Tests:** `app/tests/test_retriever.py`, `app/tests/test_rag_pipeline.py`, `app/tests/test_llm.py`
**Infrastructure:** the Phase 5 database, Ollama on the laptop, OpenRouter, `.env` (git-ignored)
**Input:** a question and the `chunks` table
**Output:** an answer and the source chunks

---

## Table of Contents

1. [What this phase does](#1-what-this-phase-does)
2. [Setup](#2-setup)
3. [Design decisions](#3-design-decisions)
4. [The retriever](#4-the-retriever)
5. [The LLM layer](#5-the-llm-layer)
6. [The pipeline](#6-the-pipeline)
7. [Asking a question](#7-asking-a-question)
8. [Problems hit and fixed](#8-problems-hit-and-fixed)
9. [Results](#9-results)
10. [Tests](#10-tests)
11. [The license rule](#11-the-license-rule)
12. [Theory Q&A](#12-theory-qa)
13. [Known limitations](#13-known-limitations)
14. [What comes next](#14-what-comes-next)
15. [Code walkthrough](#15-code-walkthrough)

---

## 1. What this phase does

Back to the library. Phase 5 built the shelves. Phase 6 adds the **librarian**, who fetches the nearest index cards, and the **writer**, who answers using only those cards.

```
question -> retriever -> prompt (question + chunks) -> LLM -> answer + sources
```

This is **RAG** (Retrieval-Augmented Generation): search first, then answer from what was found.

---

## 2. Setup

| Piece | Purpose |
|---|---|
| `docker compose up -d` | Starts the Phase 5 database |
| Ollama with `qwen2.5:3b` | Local LLM |
| OpenRouter API key | Free hosted LLMs |
| `httpx` | Sends the HTTP requests (`uv add httpx`) |

`.env` needs two new values:

```
OPENROUTER_API_KEY=your-key-here
LOCAL_LLM_MODEL=qwen2.5:3b
```

---

## 3. Design decisions

| Question | Decision | Reason |
|---|---|---|
| Which LLM? | OpenRouter first, local as backup | Hosted models are stronger, but free ones are rate limited |
| Who chooses? | `--llm auto\|local\|openrouter` | Local saves requests; `openrouter` shows errors with no silent switch |
| How many chunks? | 5 | About 510 tokens each at most, inside a 4096 context |
| Weak matches | Drop scores below 0.6 | Stops off-topic questions before the LLM |
| Where does the embedder run? | CPU | It embeds one question; the GPU is left for Ollama |
| Ollama in Docker? | Not yet | The installed Ollama works; revisit at deployment |

---

## 4. The retriever

`retrieve(question, k=5)` returns a list of `RetrievedChunk(chunk_id, text, score)`.

1. Reject an empty question.
2. Add the BGE query prefix.
3. Embed and normalise.
4. Ask pgvector for the `k` smallest cosine distances.
5. Return `score = 1 - distance`, best first.

The model is loaded once per run (`lru_cache`).

---

## 5. The LLM layer

| Function | Job |
|---|---|
| `check_response` | Raise an error that includes the server's own message |
| `generate_openrouter` | Call OpenRouter with a list of fallback models |
| `generate_local` | Call Ollama |
| `generate` | Choose by `provider`; in `auto`, fall back to local on failure |

OpenRouter models: `google/gemma-4-26b-a4b-it:free`, then `google/gemma-4-31b-it:free`.

Both clients use `temperature: 0` to keep answers steady. The local call sets `num_ctx: 4096`, the amount of text the model can read.

---

## 6. The pipeline

`answer(question, provider)`:

1. Retrieve 5 chunks.
2. Keep those scoring at least `MIN_SCORE` (0.6).
3. If none remain, return "I could not find this in the indexed judgments." with no LLM call.
4. Otherwise number the chunks `[1]`, `[2]`, build the prompt and call the LLM.

The prompt asks for citations, allows a partial answer, and warns that "number" often means "not" or "no" because of the text damage.

---

## 7. Asking a question

```bash
uv run python -m data.scripts.ask "Who has the burden of proof in a dowry death case?" --llm local
```

It prints the answer, then each source's ID, score and first 700 characters.

---

## 8. Problems hit and fixed

| Problem | Cause | Fix |
|---|---|---|
| OpenRouter 429 | Free models busy upstream | Fallback to local |
| OpenRouter 400 | Most likely a decision model (`pplx-decider`) in the list, which is not a chat model | Replaced with Gemma models |
| Ollama 500 | Not confirmed; GPU memory suspected | Did not recur in later runs |
| `CUDA error: out of memory` | Embedder and LLM both on the GPU | Embedder moved to CPU |
| "Not found" despite useful chunks | Strict prompt and a small model | Prompt revised |
| Errors with no reason shown | `raise_for_status()` hides the body | `check_response` |

---

## 9. Results

Verdicts come from reading the printed previews (first 700 characters), not the full chunks.

| Question | Retrieval | Answer |
|---|---|---|
| Dowry death, burden of proof | 3 of 5 useful | Gemma: cited and matched the sources. qwen: mixed in constitutional law |
| Condoning delay in an appeal | All 5 on topic | qwen: main rule right (sufficient cause, Section 5), but details are muddled and the closing sentence is wrong |
| Cheque dishonour, Section 138 | **Failed** | qwen: **wrong**. It presented a collecting banker's conditions as Section 138 |
| Anticipatory bail | **Failed** | qwen: "not found" (first prompt), although 15 chunks contain the phrase |
| Cooking pasta | No chunk passed 0.6 | Refused correctly |

### What this shows

A RAG system can fail in two places:

1. **Retrieval:** the chunks do not contain the answer.
2. **Generation:** they do, but the model misuses them.

On the dowry question, two models got the same chunks: Gemma ignored the irrelevant ones, qwen did not. On Section 138, the chunks were wrong and qwen answered confidently anyway. That is the most serious failure, because it looks correct.

The 0.6 cutoff stops clearly off-topic questions only. Wrong Section 138 chunks scored about 0.72 to 0.73, close to useful chunks on other questions.

---

## 10. Tests

```bash
uv run pytest
```

The tests use fakes, so they need no LLM and spend no requests. Importing the modules still loads `Settings`, so the `POSTGRES_*` values are needed.

| Test | What is checked |
|---|---|
| Empty question | `retrieve` raises `ValueError` |
| Distance to score | Distance 0.2 becomes score 0.8 |
| Low scores | The LLM is not called |
| Prompt | Sources are numbered |
| Fallback | An OpenRouter failure reaches the local model |

**Full test run:** 80 passed, and `ruff check` was clean.

---

## 11. The license rule

The database holds ILDC text. The Docker volume, the data files and `.env` stay out of git. Only pipeline code is published. With OpenRouter, retrieved chunks are sent to a third-party provider, and free providers may log prompts.

---

## 12. Theory Q&A

**Q1. Why not ask the LLM directly?**
It would answer from memory, with no way to check the source.

**Q2. What is grounding?**
Making the model answer only from the supplied text. A prompt encourages it but does not guarantee it.

**Q3. Does a high score mean the chunk answers the question?**
No. It means the meaning is close.

**Q4. Will a bigger model fix bad retrieval?**
No. It only sees what the retriever sends.

**Q5. Why a fallback?**
A rate limit or outage should not stop the program.

**Q6. Why use one model per evaluation run?**
Mixed models make the scores impossible to compare.

---

## 13. Known limitations

- **Retrieval misses.** Meaning-only search missed chunks that contain the exact phrase.
- **The small model is unreliable.** It can blend unrelated chunks and skip citations.
- **Citations are not checked** by the code.
- **Sources are not the same as evidence.** All passing chunks are printed, used or not.
- **Text damage remains** (Phase 5).
- **Old corpus**, mostly before 2000.
- **No memory.** Each question is independent.
- **Provider choice is untested** for `local`, `openrouter` and unknown values.
- **Few questions tried.** These results are examples, not a measurement.

---

## 14. What comes next

**Phase 7: API layer and tests.** Expose `answer` through FastAPI, with the provider as a request field. Retrieval quality is measured in Phase 8 and improved in Phase 9 (hybrid search and reranking).

---

## 15. Code walkthrough

### The retriever (retriever.py)

```python
@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, device="cpu")
```

`lru_cache` remembers the first result, so the model loads once.

```python
distance = Chunk.embedding.cosine_distance(vector)
query = select(Chunk.chunk_id, Chunk.text, distance).order_by(distance).limit(k)
```

Sort by distance (closest first) and keep `k`.

```python
return [RetrievedChunk(cid, text, 1 - dist) for cid, text, dist in rows]
```

Turn each database row into a small object, with distance flipped into a score.

### check_response (llm.py)

```python
if response.is_error:
    raise RuntimeError(f"{name} error {response.status_code}: {response.text}")
```

`response.text` is the server's explanation.

### generate

```python
if provider == "local":
    return generate_local(prompt)
if provider == "openrouter":
    return generate_openrouter(prompt)
if provider != "auto":
    raise ValueError(f"unknown provider: {provider}")

try:
    return generate_openrouter(prompt)
except (httpx.HTTPError, RuntimeError, ValueError) as error:
    logger.warning("OpenRouter failed (%s), using the local model", error)
    return generate_local(prompt)
```

The explicit choices return early. Only `auto` reaches the `try`.

### The pipeline (rag_pipeline.py)

```python
chunks = [c for c in retrieve(question) if c.score >= MIN_SCORE]
if not chunks:
    return NO_ANSWER, []
```

Filter first; with nothing left, the LLM is never called.

```python
context = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, start=1))
```

Number each chunk so the model can cite it.

### The command line (ask.py)

```python
parser.add_argument("--llm", choices=["auto", "local", "openrouter"], default="auto")
```

`argparse` reads the flag and rejects any other value.
