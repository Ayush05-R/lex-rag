# Phase 04 — Embeddings

**Branch:** `feat/phase-embeddings`
**Modules:** `app/core/text_repair.py`, `app/core/embeddings.py`
**Scripts:** `data/scripts/company_checking.py`, `repair_company.py`, `embed_chunks.py`, `verify_embeddings.py`, `sanity_retrieve.py` (scratch: `probe_damage_count.py`, `probe_embeddings.py`)
**Tests:** `app/tests/test_text_repair.py`, `app/tests/test_embeddings.py`
**Input:** `data/processed/` cleaned CSVs (repaired in this phase) and rebuilt `chunks_*.jsonl`
**Output:** `data/processed/embeddings_train.npy`, `embeddings_dev.npy`, `embeddings_test.npy` and matching `ids_*.json` (git-ignored)

---

## Table of Contents

1. [What this phase does](#1-what-this-phase-does)
2. [What Phase 3 handed over](#2-what-phase-3-handed-over)
3. [The "company" decision](#3-the-company-decision)
4. [Rebuilding the chunks](#4-rebuilding-the-chunks)
5. [Setting up the GPU](#5-setting-up-the-gpu)
6. [Generating the embeddings](#6-generating-the-embeddings)
7. [Verifying the files](#7-verifying-the-files)
8. [The helper module, line by line](#8-the-helper-module-line-by-line)
9. [Tracing top_k by hand](#9-tracing-top_k-by-hand)
10. [The sanity-retrieve script, line by line](#10-the-sanity-retrieve-script-line-by-line)
11. [Sanity-retrieve results](#11-sanity-retrieve-results)
12. [Tests](#12-tests)
13. [The license rule](#13-the-license-rule)
14. [Theory Q&A](#14-theory-qa)
15. [Known limitations and open questions](#15-known-limitations-and-open-questions)
16. [What comes next](#16-what-comes-next)

---

## 1. What this phase does

Back to the library. Phase 3 cut every case file into index cards. Phase 4 gives every card a **coordinate**: a list of 384 numbers that places the card on a giant map of meaning. Cards about bail end up near other cards about bail. Cards about cheque dishonour end up somewhere else entirely.

The tool that assigns coordinates is the **embedding model**, `BAAI/bge-small-en-v1.5`. The coordinates themselves are called **embeddings** (or vectors). To search later, the question gets a coordinate too, and the system returns the cards closest to it.

The pipeline for this phase:

- **Cleaned text** (repaired in this phase): the "company" corruption is fixed first, because embedding damaged text is expensive to undo.
- **Chunks** (`chunks_*.jsonl`): rebuilt on the repaired text.
- **Embedding script** (`embed_chunks.py`): turns every chunk into a 384-number vector on the GPU and saves it.
- **Verification** (`verify_embeddings.py`): proves the saved files are well-formed.
- **Sanity-retrieve** (`sanity_retrieve.py`): proves the vectors actually *mean* something, by asking legal questions and reading the nearest chunks.

The result: **117,370 vectors** (train 79,661, dev 23,409, test 14,300), each of 384 numbers.

A design idea repeats from Phase 3: the pure logic (`top_k`, normalising, validating) lives in `app/core/embeddings.py` with **no torch and no model**, so it can be tested with tiny hand-made vectors (Section 12).

---

## 2. What Phase 3 handed over

| Fact from earlier phases | Decision in Phase 4 |
|---|---|
| Embedding model is `BAAI/bge-small-en-v1.5`, 512-token limit, chunks capped at 510 | Chunks fit the model whole. Verified with the model's own tokenizer (`probe_truncation.py`): max_seq_length is 512 and 0 of 117,370 chunks exceed it (the longest is exactly 512: 510 of text plus 2 special tokens) |
| "company" corruption parked, to be decided before Phase 4 | Repaired **before** embedding (Section 3) |
| `PyTorch was not found` warning | Installed GPU PyTorch (Section 5) |
| 121,815 chunks | Rebuilt on repaired text: **117,370** chunks (Section 4) |
| Open question: embedding is slow on a laptop, where to save results | Batching on the GPU, saved as `.npy` + `ids_*.json` (Section 6) |

---

## 3. The "company" decision

### The problem

In Phase 3 the word "company" was found glued into other words (`companyld` for "could", `companyrt` for "court", `companytract` for "contract"). The model reads text, so it would embed these broken words exactly as they are.

### Measure, then reverse

The first plan was **measure first**: embed damaged vs repaired text on a sample, and repair only if the results differ. A warm-up test gave one data point:

| Pair | Cosine similarity |
|---|---|
| Damaged sentence vs the same sentence repaired | 0.9105 |
| Repaired sentence vs an unrelated sentence | 0.3897 |

So damaged text is *close* to its clean twin, but not identical. The bigger fact was the **spread**: 42,802 of 82,753 train chunks (51.7%) contained at least one of the five known damaged words. Half the corpus carried the damage.

Decision: **repair before embedding**, without running the full 200-chunk comparison. Reasons: the goal is a finished product that is "not bad" rather than a perfect one, and re-embedding later costs a full run (about 13.5 minutes on this GPU for train alone) plus a re-chunk.

### Re-surveying the damage

`company_checking.py` on `train_clean.csv`:

| Measure | Value |
|---|---|
| Glued words found | 443,359 |
| At the start of a word | 443,349 (2,485 distinct) |
| Inside a word | 10 |
| Legitimate uses of "company" | 10,334 |
| Top 200 / 500 / 1000 distinct damaged words cover | 86.39% / 96.77% / 99.36% |

The coverage numbers are why a frequency-based repair works: a few hundred distinct damaged words account for nearly all the damage.

### The repair

`app/core/text_repair.py` uses **wordfreq** (a library that knows how common each English word is) to decide, for a glued word, which real word it most likely was. It handles every "co?" prefix pattern, has a manual `OVERRIDES` table for cases frequency gets wrong, and falls back to hyphenation for words like `co-sharer`. The possessive `companys` is left alone, since it is often a real use.

`repair_company.py` reads the **damaged originals** from `data/processed/backup/` and overwrites `data/processed/*_clean.csv`. Reading from the backup (never from the already-repaired file) makes the script safe to rerun.

### Result

| Measure | Before | After |
|---|---|---|
| Glued words in train | 443,359 | 2,215 (957 of them the left-alone `companys`) |
| Chunks with the five known damaged words | 42,802 (train) | 25 train / 31 dev / 18 test |

The remaining 2,215 is a long tail (`co-sharer`, `co-ordinate`, ...). Patching it would cost more than it returns, so it was left.

---

## 4. Rebuilding the chunks

`build_chunks.py` was left **unchanged**, just rerun on the repaired text. No multiprocessing was added: the machine has no GPU benefit for tokenizing, and the run is a one-off.

| Split | Phase 3 chunks | Rebuilt chunks |
|---|---|---|
| train | 82,753 | 79,661 |
| dev | 24,241 | 23,409 |
| test | 14,821 | 14,300 |
| **Total** | **121,815** | **117,370** |

The count dropped by about 3.7%. The likely reason is that repaired words are real words, which the tokenizer splits into fewer pieces than glued garbage, so the same text now fits in fewer 400-token chunks.

`verify_chunks.py` ran clean on all three splits.

---

## 5. Setting up the GPU

Embedding 117,370 chunks on a CPU would take hours. The laptop has an **RTX 3050 Laptop GPU**, so PyTorch must be the CUDA build.

- `torch 2.16.0+cu132`, installed from the `pytorch-cu132` index configured in `pyproject.toml`.
- `uv add "torch>=2.16"` was needed so torch is a **direct** dependency. Without it, `uv sync` may drop or replace the CUDA build, because nothing in the project asked for torch by name.
- Check that PyTorch sees the GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`True` and the RTX name means it works. `False` means the CPU build got installed.

---

## 6. Generating the embeddings

```bash
uv run python -m data.scripts.embed_chunks <split> [limit]
```

Behavior (the full source is in the repo):

| Feature | What it does |
|---|---|
| Split-name validation | Only `train`, `dev`, `test` are accepted, so a typo cannot silently embed nothing |
| `limit` argument | **Benchmark only.** Embeds the first N chunks, prints the speed, saves nothing |
| Warm-up before timing | The first GPU batch is slow (kernels load, memory allocates), so one throwaway batch runs first. Timing starts after it |
| Refuses a full run on CPU | A full run on CPU would take hours, so the script stops instead |
| Checks before saving | Shape and sanity checks run before anything touches disk |
| Output | `embeddings_<split>.npy` (the vectors) and `ids_<split>.json` (the chunk_id of each row) |

Batch size is 64: how many chunks go through the model at once. Bigger batches are faster until the GPU runs out of memory.

### Why two files per split

The `.npy` file is a bare grid of numbers. It has no labels. **Row i** of the grid belongs to **`ids[i]`**. That pairing is the entire link back to the text, which is why Section 10 includes a test for it.

### Results

| Split | Shape | Time |
|---|---|---|
| test | (14300, 384) | not recorded |
| dev | (23409, 384) | not recorded |
| train | (79661, 384) | about 13.5 min |

**Memory:** `79,661 × 384 × 4 bytes` (float32 is 4 bytes) is about 122 MB for train, 36 MB for dev, 22 MB for test. About 180 MB in total, which a laptop loads without trouble.

---

## 7. Verifying the files

```bash
uv run python -m data.scripts.verify_embeddings
```

Like `verify_chunks.py` in Phase 3, it reads the saved files back from disk and checks they are sound: the files exist, the shapes are right, and nothing is broken.

| Split | Vectors × dims | Problems |
|---|---|---|
| train | 79,661 × 384 | 0 |
| dev | 23,409 × 384 | 0 |
| test | 14,300 × 384 | 0 |

The row counts match the rebuilt chunk counts from Section 4 exactly.

**Alignment on every split.** `sanity_retrieve` re-embeds 50 random chunks per split; each must find itself as the top hit. Result: train 50/50, dev 50/50, test 50/50. (The first, 5-sample run was 5/5 on all three splits.)

**What this does not prove:** that the vectors *mean* anything. A file full of random numbers would also have the right shape. That is the job of the sanity-retrieve script.

---

## 8. The helper module, line by line

`app/core/embeddings.py` holds the pure logic. No torch import, no model, so it loads instantly in tests.

```python
EMBEDDING_DIM = 384
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
UNIT_TOLERANCE = 1e-3
```

`EMBEDDING_DIM` is how many numbers each vector has. `MODEL_NAME` lives here, in one place, so `embed_chunks.py`, `sanity_retrieve.py` and the Phase 6 retriever can never disagree about the model. `UNIT_TOLERANCE` is how far from length 1 a vector may be and still count as unit length. `QUERY_PREFIX` is an **instruction** that `bge-small-en-v1.5` was trained to expect in front of *search questions*. Stored chunks get no prefix.

### add_query_prefix

```python
def add_query_prefix(question: str) -> str:
    return QUERY_PREFIX + question.strip()
```

`.strip()` removes stray spaces at both ends, so the prefix and question join cleanly.

### normalize_rows

```python
norms = np.linalg.norm(matrix, axis=1, keepdims=True)
safe_norms = np.where(norms == 0, 1.0, norms)
return (matrix / safe_norms).astype(np.float32)
```

- `np.linalg.norm(..., axis=1)` is the length of each row. `keepdims=True` keeps the result as a column, so division lines up row by row.
- `np.where(norms == 0, 1.0, norms)` swaps any zero length for 1, so an all-zero row is divided by 1 instead of 0. Without this, a zero row would become `NaN` (not a number).
- Dividing a vector by its own length gives it length 1: `[3, 4]` has length 5, so it becomes `[0.6, 0.8]`.

### is_normalized

```python
norms = np.linalg.norm(matrix, axis=1)
return bool(np.all(np.abs(norms - 1.0) <= tolerance))
```

Every row length must be within `tolerance` of 1. `bool(...)` turns NumPy's own true/false type into a plain Python bool.

### validate_index

Five guards, each raising `ValueError` with a message that says what is wrong:

| Guard | Catches |
|---|---|
| `embeddings.ndim != 2` | A flat or 3-D array instead of rows × dimensions |
| `dims != expected_dim` | Wrong model or wrong file (not 384) |
| `rows != len(ids)` | Embeddings and ids drifted apart |
| `len(set(ids)) != len(ids)` | Duplicate chunk_ids (a `set` drops duplicates, so a shorter set means duplicates existed) |
| `not np.isfinite(...).all()` | Any `NaN` or infinity hiding in the numbers |

### top_k

```python
if embeddings.ndim != 2:
    raise ValueError(...)
if abs(float(np.linalg.norm(query)) - 1.0) > UNIT_TOLERANCE:
    raise ValueError("query must have unit length; normalise it first")
scores = embeddings @ query
if scores.size == 0:
    return []
k = min(k, scores.shape[0])
best = np.argpartition(-scores, k - 1)[:k]
order = np.lexsort((best, -scores[best]))
best = best[order]
return [(int(row), float(scores[row])) for row in best]
```

- `embeddings @ query` is a matrix times a vector: **one dot product per row**, giving one score per chunk. This is the entire search. For train it is about 30 million multiply-adds, a few milliseconds.
- Because every vector has length 1, the dot product **equals cosine similarity** (the angle between two vectors, from -1 for opposite to 1 for identical direction). That is why normalising matters.
- `-scores` flips the sign so "best" becomes "smallest", which is what `argpartition` finds.
- `np.argpartition(-scores, k - 1)[:k]` moves the k best to the front **without fully sorting** the 79,661 scores. It is a quick sort of "who is in the top k", at linear cost.
- `np.lexsort((best, -scores[best]))` then sorts **only those k** into best-first order. `lexsort` uses its **last** key first (best score first) and breaks ties with the earlier key (lowest row index), so equal scores always come back in the same order. Plain `argsort` cannot promise this, because `argpartition` hands back the top k in scrambled order.
- The unit-length check on the query exists because the whole "dot product = cosine" shortcut only holds when the query has length 1. Without the check, a forgotten `normalize_embeddings=True` in Phase 6 would give wrong scores and no error.
- If a tie straddles the k-th place, which tied row is cut off is not defined. That is a limit of `argpartition`.
- `min(k, ...)` stops `k` exceeding the number of rows. `scores.size == 0` handles an empty corpus, where `k - 1` would be invalid.

---

## 9. Tracing top_k by hand

Setup: four 2-D vectors and the query `[1, 0]`.

| Row | Vector | Dot product with `[1, 0]` |
|---|---|---|
| 0 | `[1.0, 0.0]` | `1×1 + 0×0 = 1.0` |
| 1 | `[0.0, 1.0]` | `0×1 + 1×0 = 0.0` |
| 2 | `[0.6, 0.8]` | `0.6×1 + 0.8×0 = 0.6` |
| 3 | `[-1.0, 0.0]` | `-1×1 + 0×0 = -1.0` |

For `k = 2`, the best two are row 0 (1.0) then row 2 (0.6). Result: `[(0, 1.0), (2, 0.6)]`.

For `k = 10`, `k` is capped to 4 and the full order is rows `0, 2, 1, 3`, with scores `1.0, 0.6, 0.0, -1.0`.

These exact numbers are the expected values in the tests (Section 12). They come from this paper trace, not from running the code.

---

## 10. The sanity-retrieve script, line by line

```bash
uv run python -m data.scripts.sanity_retrieve
uv run python -m data.scripts.sanity_retrieve "your own legal question"
uv run python -m data.scripts.sanity_retrieve --split dev --k 3
```

It is **read-only**: nothing is saved.

### Constants

`PROCESSED_DIR`, `SELF_CHECK_SAMPLES = 50`, `SELF_CHECK_MIN_SCORE = 0.99`, `SEED = 42`, and the `QUESTIONS` list. A fixed `SEED` makes the random sample the same every run, so a failure can be reproduced.

### load_index

Loads `embeddings_<split>.npy` and `ids_<split>.json`, then runs `validate_index`. If a file is missing, it raises `FileNotFoundError` with the exact command that creates it. If the vectors are not unit length, it prints a warning to stderr and normalises them in memory, so `top_k`'s dot-product shortcut stays valid.

### load_chunks

Reads the `.jsonl` file **one line at a time** and keeps only the chunk_ids asked for. It stops early once everything wanted is found. If any wanted id is missing it raises `KeyError`, because a missing id means the ids file and the chunk file disagree. Loading only what is needed avoids holding all 80,000 chunk texts in memory.

### load_model and encode

`load_model` picks `cuda` when `torch.cuda.is_available()` is true, else `cpu`. The imports of `torch` and `sentence_transformers` sit **inside** the function, so importing the script is cheap. `encode` calls `model.encode(...)` with `normalize_embeddings=True`, which returns unit-length vectors, and `show_progress_bar=False` keeps the output readable.

### self_retrieval_check: the alignment test

1. Pick 50 random rows (`random.Random(SEED)`, so repeatable).
2. Fetch those chunks' texts through their ids.
3. Embed each text **without** the query prefix, exactly as stored chunks were embedded.
4. Search the whole index. Each chunk must come back as its **own #1 hit** with a score of at least 0.99.

Why this works: a chunk's freshly computed vector should be nearly identical to the vector saved for it. If row i does not belong to `ids[i]`, the chunk will find some *other* row as its best match. This is the only part of the script that can fail automatically, and it makes `main` return exit code 1.

### main

1. Load the index, then the model.
2. Run the self-retrieval check. Stop with exit code 1 if it fails.
3. Embed all questions in one batch, each with `add_query_prefix`. A final **off-topic control question** (pasta carbonara) is included when no custom question is given.
4. Run `top_k` per question, collect every needed chunk_id, and load their texts in one pass.
5. Print rank, score, `doc_id`, `chunk_index` and the first 300 characters, then a summary table.

The summary shows two numbers per question: the **top-1 score**, and **how many distinct documents** appear in the top results. If all 5 hits come from one judgment, the distinct-documents number is 1/5, a sign that overlapping neighbours are crowding the results.

---

## 11. Sanity-retrieve results

Run on the train split (79,661 vectors) with the model on the GPU, top 5 results per question.

**Self-retrieval check:** 5 of 5 sampled chunks (rows 3278, 14592, 29256, 32098, 36048) found themselves as the #1 hit with a score of 1.0000. Row *i* of the `.npy` belongs to `ids[i]`, so the alignment is confirmed.

| Question | Top-1 score | Distinct docs in top 5 | Top chunks on topic? |
|---|---|---|---|
| Condoning delay in filing an appeal | 0.8055 | 5/5 | Yes. All five discuss delay, sufficient cause or condonation (the fifth is the end of a judgment that mentions a condonation petition) |
| Test for anticipatory bail | 0.7093 | 4/5 | Partly. The top hit mentions anticipatory bail. The rest are bail issues inside preventive-detention cases |
| Cheque dishonour, Section 138 NI Act | 0.7534 | 5/5 | No. Hits are about banks collecting cheques, tax penalties and constitutional law, with nothing on Section 138 |
| Burden of proof in a dowry death case | 0.8314 | 4/5 | Mostly. The top 3 are dowry death (Sections 304B, 113B, 498A). Hits 4 and 5 are burden of proof in other contexts |
| Pasta recipe (control) | 0.5239 | 5/5 | Not applicable. Hits are scraps about crops, rice and paper |

**Scores cannot be compared across questions.** The Section 138 query scored 0.7534 on off-topic chunks, higher than anticipatory bail (0.7093) on better ones. The pasta control (0.52) only shows a floor for that one query. A fixed score threshold for "no answer found" in Phase 6 would be unreliable.

**How to read it:**

- **Good:** the top 3 to 5 chunks mention the concept asked about. Judge by reading the chunks, not by the score, because scores are not comparable across questions.
- **Worrying:** the same `doc_id` fills every slot, or the top hits are headers, signatures or citation lists instead of reasoning.
- **Expected, not a bug:** neighbouring chunks of one case appearing together. Overlap chunking causes this, and reranking (Phase 9) deals with it.


### What the run showed

- **It works where the corpus has the material.** Delay condonation and dowry death returned on-topic chunks from different judgments.
- **The Section 138 miss: the numbers mostly support "the corpus has little on it", but this was not fully tested.** Section 138 was added to the Negotiable Instruments Act in 1988. Measured with `probe_corpus_check.py` on train: 57 of 79,661 chunks mention "negotiable instruments" and 49 mention "section 138" (that pattern also matches section 138 of other Acts). Documents are almost all old: 5,059 of 5,077 (99.6%) are from before 2000, and only 18 are from 2000 onward. What was **not** checked: whether those 57 chunks actually discuss cheque dishonour, and where the model ranked them for this question. That check belongs in Phase 8, with a plain keyword search as the comparison. If keyword search finds them and the model does not, that is a reason for hybrid search in Phase 9.
- **The "number" OCR artifact shows up in the retrieved text** ("did number state", "numbermal", "numberserious" for "did not state", "normal", "no serious"). It was left unfixed in Phase 2. It hurts readability and may blur some chunks slightly. It is a candidate for a later repair, with the same measure-then-fix approach used for "company".

---

## 12. Tests

```bash
uv run pytest app/tests/test_embeddings.py -v
```

Same method as Phase 3: build an input, call the function, assert a value **worked out by hand**.

### The tests (22)

| Group | What is checked |
|---|---|
| `add_query_prefix` | Prefix added, surrounding spaces stripped |
| `normalize_rows` | `[3, 4]` becomes `[0.6, 0.8]`; an all-zero row stays zero and has no `NaN` |
| `is_normalized` | True for unit rows, false for `[3, 4]`, and the tolerance edges (`1.0005` passes, `1.01` fails) |
| `validate_index` | Good input passes; non-2-D, wrong dimension, row/id mismatch, duplicate ids and `NaN` each raise `ValueError` |
| `top_k` | Best two in order (Section 9), `k` larger than the corpus, `k = 1`, `k <= 0` raises, non-2-D embeddings raise, wrong query shape raises, non-unit query raises, empty corpus returns `[]`, tied scores come back in row order |
| Property test | On 200 random vectors and a unit-length random query, `top_k` returns the same top 10 as a plain full sort |

### The property test

The hand-traced tests prove tiny cases. The property test proves the **fast path** (`argpartition`) agrees with the **obvious slow path** (`argsort` of everything) on random data. The expected value comes from a different method, not from the code under test, so it stays a fair check.

### The mutation check

As in Phase 3, break the code on purpose and confirm the right test goes red:

1. In `top_k`, change the `np.lexsort((best, -scores[best]))` line to use `scores[best]` (drop the minus sign).
2. Predict: the best-two test, the larger-than-corpus test and the property test fail, because results come back worst-first. A second mutation, replacing `lexsort` with plain `np.argsort(-scores[best])`, should fail only the tie test.
3. Run pytest, compare, then restore the code.

### Deliberately not tested

`embed_chunks.py` and `sanity_retrieve.py` need a model and data files, so they are not in the unit tests. Their checks run as scripts: `verify_embeddings.py` for the files, `self_retrieval_check` for the alignment.

---

## 13. The license rule

The ILDC dataset is licensed for academic use, and LexRAG is open-source and non-commercial. Only **pipeline code** is published.

Embeddings are **derived from the dataset text**, so they follow the same rule as the chunk files and stay out of git. Before committing, verify:

```bash
git check-ignore -v data/processed/embeddings_train.npy data/processed/ids_train.json
```

If this prints nothing for a file, it is **not** ignored. Fix `.gitignore` first. The `.gitignore` change made in this phase exists for this reason.

Scratch scripts (`probe_damage_count.py`, `probe_embeddings.py`) were experiments for the "company" decision. Their findings now live in this document, so they are not part of the pipeline.

---

## 14. Theory Q&A

**Q1. What is an embedding?**
A list of numbers (384 here) that represents the meaning of a piece of text. Texts with similar meaning get vectors that point in similar directions.

**Q2. Why 384 numbers?**
It is fixed by the model: `bge-small` was built to output 384. The size is a trade-off. More dimensions can hold more nuance but cost more memory and search time.

**Q3. What is cosine similarity, and why not plain distance?**
Cosine measures the **angle** between two vectors, from -1 to 1. It ignores length, so it compares direction (meaning), not size. For unit-length vectors, a dot product gives exactly this number.

**Q4. Why normalise the vectors?**
After normalising, every vector has length 1, so the dot product equals cosine similarity. One fast matrix multiplication then ranks every chunk. Without it, longer vectors would score higher for reasons unrelated to meaning.

**Q5. Why does the query get a prefix but the chunks do not?**
`bge` was trained for **asymmetric** search: a short question looking for a long passage. The instruction tells the model "this text is a search question". Chunks are embedded plain. Skipping the prefix on questions can score slightly worse; this was not measured here.

**Q6. Why must the self-retrieval check embed the chunk text without the prefix?**
Because the stored vector was made without it. The test must recreate the exact stored condition, or the score would drop for a reason unrelated to alignment.

**Q7. Why save `ids_*.json` next to the `.npy`?**
The `.npy` is only numbers. The ids file says which chunk each row belongs to. Row order is the only link, so any reordering of one file without the other silently breaks every result.

**Q8. Why batch the embedding (64 at a time)?**
A GPU does many things in parallel, so 64 chunks cost little more than 1. Embedding one at a time would waste most of the GPU. The limit is GPU memory.

**Q9. Why a warm-up batch before timing?**
The first GPU call loads kernels and allocates memory, so it is much slower than the rest. Timing it would make the speed estimate too pessimistic.

**Q10. Why refuse a full run on CPU?**
It would take hours, and the user would likely only notice after waiting. Failing fast with a clear message is cheaper.

**Q11. Why does a bad model input of 512+ tokens matter if chunks are capped at 510?**
The model adds special tokens, so 510 of text plus 2 special tokens reaches exactly 512. Phase 3's margin exists for this. A chunk above the limit would be truncated silently, with no error. This was checked with the model's own tokenizer, special tokens included: 0 chunks exceed 512 in any split (the longest is exactly 512).

**Q12. Why repair the "company" text before embedding instead of after?**
Embeddings are computed from the text. Repairing afterwards means repairing the text, re-chunking and re-embedding anyway. Repairing first pays the cost once.

**Q13. Why is 0.9105 similarity between damaged and clean text not a reason to skip the repair?**
It shows the damage is not catastrophic for one sentence, but it measures one pair. Half of all train chunks were affected, and a consistent small shift across half the corpus can move rankings. Repair was cheap enough that the doubt was not worth keeping.

**Q14. Why use `argpartition` instead of sorting all scores?**
Sorting 79,661 scores costs more than needed, since only the top 5 matter. `argpartition` finds the top k in linear time, and then only those k are sorted.

**Q15. Why brute-force search here instead of an index?**
At 80,000 vectors, one matrix multiplication takes milliseconds. A special index (HNSW) pays off at millions of vectors, and Phase 5 uses pgvector's index anyway. Brute force here is also the **exact** answer, useful as a reference to compare against later.

**Q16. Why is `verify_embeddings.py` not enough on its own?**
It proves the files are well-formed. A file of random numbers would pass. Only retrieval shows that the numbers carry meaning, which is why the sanity-retrieve script exists.

**Q17. Why keep `embeddings.py` free of torch?**
So it imports instantly and tests need no model download or GPU. The heavy imports live inside `load_model`, called only when a model is needed.

**Q18. What does the off-topic control question prove?**
It gives a floor for that one query. Scores are not comparable across queries (Section 11), so it does not prove the scores separate relevant from irrelevant text in general.

---

## 15. Known limitations and open questions

- **Corpus coverage.** The corpus is older Supreme Court judgments (doc ids from 1954 to 1992), so questions about newer law, such as Section 138, may have no good answer in it. Retrieval will still return its nearest chunks.
- **The "number" corruption is widespread and is probably one regex bug, like "company".** Examples in retrieved text: dishonumberr (dishonour), econumberic (economic), numberification (notification), cannumber (cannot). These fit the idea that "no" plus any one character was replaced by "number" (an unescaped dot), which loses the swallowed character: "nou" in dishonour, "nom" in economic, "not" in cannot. Measured with `probe_corpus_check.py` (approximate, because "number" is also a real word): 73,760 of 79,661 train chunks (92.6%), 22,933 of 23,409 dev chunks (98.0%) and 13,993 of 14,300 test chunks (97.9%) contain at least one suspect "number". In train there are about 39 suspect uses for every legitimate one found ("number of" or "number" followed by a digit). The pattern differs by split: train damage is almost all at the start of a word (only 37 inside words), while dev and test also have it inside words (27,379 and 16,607). Still in the text and the embeddings. This is worse than "company" was (51.7% of train chunks), so it needs a decision before Phase 5.
- **Dev and test overlap.** For four of five questions dev and test returned identical top hits and identical scores. `probe_corpus_check.py` found that all 1,517 test documents are also in dev (train shares no documents with either split). Test adds no new documents, and it is not an independent held-out set. This matters for Phase 5 (loading all three splits would store the same chunks twice, and the same chunk_ids may collide) and for Phase 8 evaluation.
- **Dev and test text differs from train.** Chunks containing uppercase letters: train 79,660 of 79,661 (about 100%), dev 144 of 23,409 (0.6%), test 144 of 14,300 (1.0%). Dev and test text looks lowercase with punctuation stripped, which affects the sentence splitter and the text shown to the LLM in Phase 6.
- **Remaining "company" leftovers.** 2,215 glued words remain in train (957 of them the deliberately kept `companys`), a long tail such as `co-sharer`. Not patched.
- **The 200-chunk damaged-vs-repaired comparison was not run.** The repair decision rested on the one-pair warm-up test and the 51.7% spread, not on a retrieval comparison.
- **Sanity-retrieve is qualitative.** It shows that results look sensible for five questions. It is not a measurement. Real retrieval metrics (recall, MRR) belong to the evaluation harness in Phase 8.
- **Overlap crowds the results.** Neighbouring chunks of one judgment share a sentence and score similarly, so the top 5 can come from one case. Reranking (Phase 9) is the planned fix.
- **Signature junk.** Boilerplate at the end of judgments is still part of the last chunk and is embedded.
- **Cross-split leakage, now checked:** train shares no documents with dev or test, but all 1,517 test documents are also in dev (see above).
- **Float32 storage.** About 180 MB for everything. Fine now, but one more reason to keep vectors in a database from Phase 5.
- **Embedding runtime for a re-run.** About 13.5 minutes for train alone. Any future change to the chunker or model means re-embedding everything.

---

## 16. What comes next

**Phase 5: pgvector store and ingestion.** The `.npy` files and chunk records become rows in Postgres.

1. A table with a `vector(384)` column plus `chunk_id`, `doc_id`, `chunk_index` and `text`.
2. Ingest in batches, keeping row order tied to `ids_*.json`, using the same alignment rule checked here.
3. An index on the vector column (HNSW or IVFFlat) with cosine distance, so search stays fast as the table grows.

Open questions for the phase: which splits go into the table (test is entirely contained in dev, so train plus dev covers everything; loading test as well would duplicate 14,300 chunks), and which metadata columns later filters will need. The brute-force `top_k` from this phase becomes the **ground truth** to check the database index against: both should return the same chunks for the same query.
