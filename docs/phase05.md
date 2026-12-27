# Phase 05 — Vector Store (pgvector)

**Branch:** `feat/phase-vector-store`
**Modules:** `app/core/config.py`, `db.py`, `vector_store.py`, `number_repair.py`
**Scripts:** `data/scripts/number_checking.py`, `number_decode_check.py`, `repair_number.py`, `ingest_chunks.py`, `verify_store.py`, `search_chunks.py`, plus the pipeline manager
**Tests:** `app/tests/test_number_repair.py`, `app/tests/test_ingest_chunks.py`
**Infrastructure:** `compose.yml`, `.env` (git-ignored)
**Input:** `chunks_train.jsonl`, `embeddings_train.npy`, `ids_train.json`
**Output:** a `chunks` table with 79,270 rows and an HNSW index

---

## Table of Contents

1. [What this phase does](#1-what-this-phase-does)
2. [The "number" repair](#2-the-number-repair)
3. [Design decisions](#3-design-decisions)
4. [The database in Docker](#4-the-database-in-docker)
5. [Connecting from Python](#5-connecting-from-python)
6. [The table](#6-the-table)
7. [Ingestion](#7-ingestion)
8. [Verifying the store](#8-verifying-the-store)
9. [Search and the HNSW index](#9-search-and-the-hnsw-index)
10. [Tests](#10-tests)
11. [The license rule](#11-the-license-rule)
12. [Theory Q&A](#12-theory-qa)
13. [Known limitations](#13-known-limitations)
14. [What comes next](#14-what-comes-next)
15. [Code walkthrough](#15-code-walkthrough)

---

## 1. What this phase does

Back to the library. Phase 3 cut the case files into index cards. Phase 4 gave every card a coordinate. Phase 5 builds the **shelves**: a database that keeps each card with its coordinate, and can find the cards nearest to a question.

The database is **Postgres** with the **pgvector** extension, which adds a `vector` column type and distance operators.

---

## 2. The "number" repair

Phase 4 found that "number" had replaced "no" plus one character across the corpus (`cannumber` for "cannot"). It was repaired at the start of this phase.

- `number_checking.py` surveys the damage (read-only).
- `number_decode_check.py` shows coverage and decode guesses (read-only).
- `app/core/number_repair.py` decodes a damaged token using word frequency.
- `repair_number.py` reads copies in `data/processed/backup_company/` and overwrites the `*_clean.csv` files, so reruns start from the same input.

The repair was widened once (more candidate letters). After that run:

| Measure | train | dev | test |
|---|---|---|---|
| Documents changed | 5,070 | 2,508 | 1,516 |
| Glued "number" tokens left | 10,627 | 9,252 | 5,692 |
| Standalone "number" (includes real uses) | 53,775 | 44,436 | 26,858 |

The damage is **reduced, not removed**. Search results still show "number a major one" (not) and "companytrabans" (contraband).

After a text repair, chunks and embeddings must be rebuilt. The pipeline manager runs `build_chunks`, `verify_chunks`, `embed_chunks` and `verify_embeddings` in order with `subprocess`, stops at the first failure and reports the step and exit code.

---

## 3. Design decisions

| Question | Decision | Reason |
|---|---|---|
| Which splits go in? | Train only | Dev and test stay out for evaluation. All test documents are also in dev |
| Primary key | `chunk_id` | Unique per chunk. `doc_id` repeats |
| Rerun behavior | `ON CONFLICT DO UPDATE` | Repaired text and new vectors replace old ones |
| When to index | After loading | Load first, then measure with and without |

---

## 4. The database in Docker

`compose.yml` is the order slip that tells Docker what to run.

| Key | Purpose |
|---|---|
| `image: pgvector/pgvector:pg17` | Postgres with pgvector installed |
| `environment` | User, password and database, read from `.env` |
| `ports: "5433:5432"` | Laptop port 5433, container port 5432 |
| `volumes` | A named volume keeps data when the container is removed |
| `healthcheck` | `pg_isready` reports when the database accepts connections |

```bash
docker compose up -d
docker compose ps        # wait for "healthy"
```

`docker compose down` keeps the data. `down -v` **deletes** it.

### The port clash

Python failed with `password authentication failed for user "lexrag"`. The password was not the cause: a Windows `postgres.exe` was also listening on 5432, and Python reached that one. `netstat -ano` and `tasklist` showed both processes. Moving the container to 5433 fixed it.

`docker compose exec db psql ...` had worked throughout because it connects from inside the container, which does not ask for the password.

---

## 5. Connecting from Python

### config.py

`Settings` reads `.env` through `pydantic-settings`. A missing required value stops the program at startup. Host and port have defaults (`localhost`, `5432`), and `.env` sets `POSTGRES_PORT=5433`.

### db.py

`URL.create` builds the address from parts, so special characters in a password cannot break it. `postgresql+psycopg2` means database plus driver. `create_engine` does not connect until first use.

---

## 6. The table

| Column | Type | Notes |
|---|---|---|
| `chunk_id` | `text` | Primary key |
| `doc_id` | `text` | Indexed |
| `chunk_index` | `integer` | Position inside the document |
| `text` | `text` | The chunk |
| `token_count` | `integer` | From Phase 3 |
| `embedding` | `vector(384)` | From Phase 4 |

`create_table()` enables the extension, then calls `Base.metadata.create_all`. It creates only **missing** tables. It never alters an existing one, so a changed column or a new index does not reach an existing table.

---

## 7. Ingestion

```bash
uv run python -m data.scripts.ingest_chunks
```

**Analogy:** a stack of answer sheets and a stack of name slips. Check that the names match before stapling.

### load_data

Reads the `.jsonl` line by line, plus the ids and the `.npy` grid.

### check_alignment

The three lengths must match, and `chunks[i]["chunk_id"]` must equal `ids[i]` for every row. Otherwise it raises `ValueError` before anything is inserted.

### upsert_batch

Inserts a list of rows. If a `chunk_id` already exists, every other column is overwritten with the refused row's values (`stmt.excluded`).

### main

Loops in steps of 1,000. Each batch has its own transaction, so a crash keeps the finished batches, and a rerun updates them and carries on.

Trace with 2,500 rows:

| Loop | `start` | `end` |
|---|---|---|
| 1 | 0 | 1000 |
| 2 | 1000 | 2000 |
| 3 | 2000 | 2500 |

`i` runs over `range(start, end)`, so it is the position in the whole file, and each chunk gets `vectors[i]`.

**Result:** 79,270 of 79,270 rows.

**Rerun check:** 79,270 rows after a second full run, so no duplicates.

---

## 8. Verifying the store

```bash
uv run python -m data.scripts.verify_store
```

It compares the row count with the ids file, then picks 200 random chunk_ids and compares each stored vector with its `.npy` row (tolerance `1e-6`). It exits with code 1 on any failure.

**Result:** 79,270 rows, expected 79,270, 0 bad vectors out of 200.

---

## 9. Search and the HNSW index

```bash
uv run python -m data.scripts.search_chunks "anticipatory bail"
```

The question gets the BGE query prefix, is embedded and normalised, and rows are ordered by **cosine distance** (smaller is closer). The score shown is `1 - distance`.

Without a vector index Postgres compares the question with every row. **HNSW** links nearby vectors into a graph and hops between neighbours. It is faster but **approximate**.

The index uses `vector_cosine_ops`, to match the cosine search. It is declared in `Chunk.__table_args__`, and was created on the existing table with `CREATE INDEX ... USING hnsw`. pgvector's default settings were used.

The script runs the query both ways. `SET enable_indexscan = off` forces the exact search.

| Measure (query: "anticipatory bail") | Value |
|---|---|
| With index | 0.003 s |
| Without index | 0.090 s |
| True top 5 found by the index | 5 of 5 |

About 30 times faster. This is **one query**, so it is not a recall measurement.

Top results were mostly about bail (scores 0.73 to 0.75). The second hit opens on public opinion and may have matched on its mention of the Sibbia case; the full chunk was not checked.

---

## 10. Tests

```bash
uv run pytest
```

`test_ingest_chunks.py` needs no database:

| Test | What is checked |
|---|---|
| Matching input | `check_alignment` returns without raising |
| Length mismatch (2 cases) | Raises `ValueError` |
| Swapped ids | Raises `ValueError` and names the position |
| Upsert statement | A fake connection captures the SQL: conflict on `chunk_id`, all other columns updated |

Importing the script loads `Settings`, so the tests need the `POSTGRES_*` values (from `.env` or the environment).

**Full test run:** 75 passed, and `ruff check` was clean.

---

## 11. The license rule

The database holds ILDC text. The Docker volume, the data files and `.env` stay out of git. Only pipeline code is published.

---

## 12. Theory Q&A

**Q1. Why a database instead of the `.npy` file?**
Text, metadata and vector stay in one row, can be filtered and updated with SQL, and do not all have to be loaded by the application.

**Q2. What is an upsert?**
Insert the row, or update it if its key already exists.

**Q3. What makes ingestion idempotent?**
The primary key plus `ON CONFLICT DO UPDATE`. Running it twice on the same files gives the same table.

**Q4. Why batches, and why a transaction per batch?**
One row at a time means many round trips. One giant transaction loses everything on a crash.

**Q5. What is recall here?**
The share of the exact top results that the index also returns.

**Q6. Why build the index after loading?**
Building once over loaded data is generally faster than updating the graph on every insert.

**Q7. Why check alignment if `ids_train.json` already exists?**
The ids file describes the `.npy` rows. It says nothing about the order of the `.jsonl` file.

---

## 13. Known limitations

- **Upsert never deletes.** If a rebuild produces fewer or different chunk_ids, old rows stay. Empty the table before loading rebuilt chunks.
- **Alignment checks ids, not content.** Stale embeddings with the same ids would pass. Rebuild chunks and embeddings together.
- **Vector check is a sample** of 200 rows, and text is not compared.
- **Text damage remains** (Section 2).
- **Only train is loaded.** Evaluation questions taken from dev or test documents have no matching document in the table, so Phase 8 needs questions whose answers are in train.
- **Old corpus.** Questions about newer law may have no good answer.
- **One-query timing.** Index speed and recall need a set of queries.

---

## 14. What comes next

**Phase 6: retrieval and generation.** Move the search from the script into `app/core/retriever.py`, then pass the retrieved chunks to an LLM.

---

## 15. Code walkthrough

### The table (vector_store.py)

```python
chunk_id: Mapped[str] = mapped_column(Text, primary_key=True)
```

| Piece | Meaning |
|---|---|
| `chunk_id` | Column name |
| `Mapped[str]` | A string in Python |
| `Text` | `text` in Postgres |
| `primary_key=True` | No two rows can share it |

`Vector(EMBEDDING_DIM)` is a list of exactly 384 numbers. `__table_args__` declares the HNSW index along with the table.

### check_alignment

```python
for i, (chunk, chunk_id) in enumerate(zip(chunks, ids)):
    if chunk["chunk_id"] != chunk_id:
        raise ValueError(...)
```

`zip` walks both lists together and `enumerate` counts the position. Vectors have no names, only positions, so a wrong order would give chunks the wrong vectors **with no error**. The lengths are checked first, because `zip` stops silently at the shorter list.

### upsert_batch

```python
stmt = insert(Chunk).values(rows)
```

One insert statement for many rows. This `insert` comes from the Postgres dialect, which supports `ON CONFLICT`.

```python
updates = {
    column.name: stmt.excluded[column.name]
    for column in Chunk.__table__.columns
    if column.name != "chunk_id"
}
```

For every column except the key, take the new value. `excluded` is the row Postgres refused because its key already exists.

```python
stmt = stmt.on_conflict_do_update(index_elements=["chunk_id"], set_=updates)
conn.execute(stmt)
```

If the `chunk_id` exists, update that row instead of failing.

### The batch loop

```python
for start in range(0, total, BATCH_SIZE):
    end = min(start + BATCH_SIZE, total)
    rows = [{**chunks[i], "embedding": vectors[i]} for i in range(start, end)]
    with engine.begin() as conn:
        upsert_batch(conn, rows)
```

`min` stops the last batch at the end of the data. `{**chunks[i], ...}` copies the chunk's fields and adds its vector. `engine.begin()` saves the batch if the block succeeds and undoes it if it fails.

### The search query (search_chunks.py)

```python
distance = Chunk.embedding.cosine_distance(vector)
query = select(Chunk.chunk_id, Chunk.text, distance).order_by(distance).limit(TOP_K)
```

Build a "distance from the question" value, sort by it (closest first) and keep the top 5.
