# Phase 03 — Chunking

**Branch:** `feat/phase-chunking`
**Modules:** `app/core/sentence_splitter.py`, `app/core/chunker.py`
**Scripts:** `data/scripts/measure_tokens.py`, `inspect_structure.py`, `build_chunks.py`, `verify_chunks.py`
**Tests:** `app/tests/test_sentence_splitter.py`, `app/tests/test_chunker.py`
**Input:** `data/processed/` cleaned CSVs from Phase 2
**Output:** `data/processed/chunks_train.jsonl`, `chunks_dev.jsonl`, `chunks_test.jsonl` (git-ignored)

---

## Table of Contents

1. [What this phase does](#1-what-this-phase-does)
2. [What Phase 2 handed over](#2-what-phase-2-handed-over)
3. [Measuring before building](#3-measuring-before-building)
4. [The sentence splitter](#4-the-sentence-splitter)
5. [Splitter code walkthrough, line by line](#5-splitter-code-walkthrough-line-by-line)
6. [The chunker](#6-the-chunker)
7. [Chunker code walkthrough, line by line](#7-chunker-code-walkthrough-line-by-line)
8. [Tracing the chunker by hand](#8-tracing-the-chunker-by-hand)
9. [Building all chunks](#9-building-all-chunks)
10. [Verifying the output](#10-verifying-the-output)
11. [Tests](#11-tests)
12. [The license rule](#12-the-license-rule)
13. [Theory Q&A](#13-theory-qa)
14. [Known limitations and open questions](#14-known-limitations-and-open-questions)
15. [What comes next](#15-what-comes-next)

---

## 1. What this phase does

Think of a library that receives 8,000 thick case files. A visitor asks, "Find me the part about bail conditions." Nobody hands the visitor a whole 4,000-word judgment. The librarian cuts every file into **index cards**, one small idea per card, and searches the cards instead.

That is chunking. The embedding model (Phase 4) can only read a limited amount of text at once, so every judgment must be cut into pieces small enough to be read whole, and cut in a way that does not slice an idea in half.

The pipeline for this phase:

- **Cleaned documents** (`data/processed/*_clean.csv`): one long judgment per row.
- **Sentence splitter** (`sentence_splitter.py`): turns one judgment into a list of sentences.
- **Chunker** (`chunker.py`): packs consecutive sentences into chunks of about 400 tokens, with a one-sentence overlap.
- **Chunk files** (`chunks_*.jsonl`): one chunk per line, ready for embedding.

The result: **121,815 chunks** across the three splits, none over 510 tokens.

A key design idea runs through the whole phase: the chunker never loads a tokenizer itself. It is handed a **token-counting function** from outside. That one decision makes the code testable (Section 11).

---

## 2. What Phase 2 handed over

| Fact from earlier phases | Decision in Phase 3 |
|---|---|
| Embedding model is `BAAI/bge-small-en-v1.5` with a 512-token limit | Chunks must stay under about 510 tokens (a small margin for special tokens) |
| Word counts heavily right-skewed (train mean 4012, median 2982, max 87530) | A single fixed chunk size per document is impossible, so chunk by sentences up to a token target |
| Text is one flat blob: 200 of 200 sampled docs had zero newlines | Paragraph splitting is not available. Sentence splitting is the only structure to use |
| Rare giant sentences exist (see Section 3) | The chunker needs a safety net that force-splits them |
| "number" OCR artifact (Phase 2) | Left unfixed, as decided in Phase 2 |
| New: "company" glued into words | Surveyed, **parked**. Decision deferred to before Phase 4 (Section 14) |

---

## 3. Measuring before building

Rule used in this phase: **measure first, then choose numbers.** Three small scripts produced the facts that shaped the code.

### Tokens per word (`measure_tokens.py`)

A tokenizer splits text into **tokens**, which are word pieces. One word can be one token or several. The model's limit is in tokens, but it is easier to think in words, so the script measured the ratio.

| Split | Mean tokens per word |
|---|---|
| dev | 1.224 |
| train | 1.256 (max 1.426) |

Meaning: a 400-token chunk is roughly 320 words.

### Document structure (`inspect_structure.py`)

Run on `train_clean.csv`: 200 of 200 sampled documents contain **zero newlines**. The judgment is one flat block of text. This rules out paragraph-based chunking. Only sentence boundaries are available.

### Sentence lengths

Measured on 200 train documents (19,759 sentences):

| Statistic | Tokens |
|---|---|
| Mean | 44 |
| Median | 36 |
| Max | 1049 |
| Sentences over 400 tokens | 11 |
| Sentences over 510 tokens | 4 |

Four sentences out of nearly 20,000 are longer than the model can read. They are rare, but one such sentence passed straight through would be silently truncated by the model. So the chunker must carry a force-split safety net.

### The "company" corruption survey

While reading chunks, a second text corruption appeared: the word "company" glued into other words (for example `companyfirming` for "confirming").

Survey on `train_clean.csv`:

- **5076 of 5077** documents affected
- **442,923** matches in total
- Top damaged words: `companyld` (could), `companyrt` (court), `companypany` (company), `companytention` (contention), `companytract` (contract)

Decision: **not repaired in this phase.** The sentence splitter and chunker do not depend on these words being correct. The repair is a parked item, to be decided before Phase 4 (Section 14).

---

## 4. The sentence splitter

### The idea

A full stop usually ends a sentence. But in legal text, full stops appear everywhere else too: "Ram v. State", "Mr. Sharma", "respondent No. 2", "U.P. Government". A naive splitter on `". "` would tear all of these apart.

The approach: find every **candidate** (a full stop, then spaces, then a capital letter), then **veto** the candidates where the word before the dot cannot end a sentence.

### What gets vetoed

| Veto rule | Example |
|---|---|
| Word is in the abbreviation set: `v, mr, dr, ex, no, nos, co, smt, u.p, o.s` | "Ram v. State", "respondent No. 2" |
| Word is a single letter | "A. Kumar" |
| Word is a number of 1 or 2 digits | "Section 4. The court..." (see limitation in Section 14) |

Check on the first train document: **154 sentences**, with "respondent No. 2" no longer torn.

---

## 5. Splitter code walkthrough, line by line

```python
import re

ABBREVIATIONS = {"v", "mr", "dr", "ex", "no", "nos", "co", "smt", "u.p", "o.s"}

CANDIDATE = re.compile(r"(\S+)\. +(?=[A-Z])")


def is_fake_ending(word: str) -> bool:
    w = word.strip("()[]\"',;:").lower()
    if w in ABBREVIATIONS:
        return True
    if len(w) == 1 and w.isalpha():
        return True
    if w.isdigit() and len(w) <= 2:
        return True
    return False


def split_sentences(text: str) -> list[str]:
    sentences = []
    start = 0
    for match in CANDIDATE.finditer(text):
        word = match.group(1)
        if is_fake_ending(word):
            continue
        end = match.end()
        sentences.append(text[start:end].strip())
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
```

### ABBREVIATIONS

A **set** is a collection with no duplicates and very fast "is this in here?" checks. Everything is lowercase because the check lowercases the word first. Note `u.p` and `o.s` contain a dot inside them. That is deliberate, and Section "The regex" below shows why.

### The regex

```python
CANDIDATE = re.compile(r"(\S+)\. +(?=[A-Z])")
```

`re.compile` prepares the pattern once, so it is not rebuilt on every call. Reading the pattern from left to right:

- `(\S+)` is **group 1**. `\S` means "any character that is not whitespace", and `+` means "one or more". So this captures the whole word before the dot, including any attached bracket or quote, such as `(Mr`.
- `\.` is a literal full stop. The backslash is needed because a bare `.` means "any character" in a regex.
- ` +` is one or more spaces.
- `(?=[A-Z])` is a **lookahead**: it checks that the next character is a capital letter, but does **not** consume it. That matters because `match.end()` then lands exactly before the capital, which is where the next sentence starts.

Why `u.p` works: for "U.P. Government", `\S+` is greedy and grabs `U.P` (the inner dot is not whitespace), then `\.` takes the last dot. Group 1 is `U.P`, which lowercases to `u.p`, which is in the set.

### is_fake_ending

- `word.strip("()[]\"',;:")` removes those characters from both ends, so `(Mr` becomes `Mr`. `.lower()` makes the comparison case-insensitive.
- The three `if` checks are the three veto rules from Section 4. If none fires, the function returns `False`, meaning "this really is a sentence end".
- The name says what `True` means: the dot is a **fake** ending.

### split_sentences

- `start` marks where the current sentence began.
- `CANDIDATE.finditer(text)` yields every match in order.
- `continue` on a fake ending skips to the next candidate **without** cutting. The sentence simply keeps growing.
- On a real ending, `text[start:end].strip()` is the sentence so far, and `start = end` begins the next one.
- After the loop, whatever is left (`tail`) is the final sentence. It has no ending candidate after it, so the loop never captured it. The `if tail:` guard avoids appending an empty string.

---

## 6. The chunker

### The idea

Walk through the sentences in order, adding them to a "current chunk" like filling a box. When the next sentence would push the box past the **target** (400 tokens), close the box, start a new one, and put the **last sentence of the closed box** at the start of the new box. That repeated sentence is the **overlap**.

### Why overlap exists

An argument often spans a boundary: the claim in one sentence, the reasoning in the next. Without overlap, a boundary could separate them and neither chunk would make full sense. With one sentence of overlap, the end of each chunk is repeated at the start of the next, so a boundary never cuts an idea cleanly in two.

The cost: about one extra sentence per chunk is stored and embedded twice.

### Three numbers

| Parameter | Value | Meaning |
|---|---|---|
| `target_tokens` | 400 | Soft goal. A chunk closes before passing it |
| `max_tokens` | 510 | Hard ceiling, set by the model's 512 limit |
| `overlap_sentences` | 1 | How many sentences are repeated across a boundary |

---

## 7. Chunker code walkthrough, line by line

```python
def split_long_sentence(sentence, count_tokens, max_tokens):
    pieces = []
    current = []
    current_tokens = 0
    for word in sentence.split():
        n = count_tokens(word)
        if current and current_tokens + n > max_tokens:
            pieces.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += n
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_sentences(
    sentences,
    count_tokens,
    target_tokens=400,
    max_tokens=510,
    overlap_sentences=1,
):
    units = []
    for sentence in sentences:
        n = count_tokens(sentence)
        if n > max_tokens:
            for piece in split_long_sentence(sentence, count_tokens, max_tokens):
                units.append((piece, count_tokens(piece)))
        else:
            units.append((sentence, n))

    chunks = []
    current = []
    current_tokens = 0
    for unit in units:
        text, n = unit
        if current and current_tokens + n > target_tokens:
            chunks.append(" ".join(t for t, _ in current))
            carry = current[-overlap_sentences:] if overlap_sentences > 0 else []
            carry_tokens = sum(c for _, c in carry)
            if carry_tokens + n > max_tokens:
                carry = []
                carry_tokens = 0
            current = list(carry)
            current_tokens = carry_tokens
        current.append(unit)
        current_tokens += n

    if current:
        chunks.append(" ".join(t for t, _ in current))
    return chunks
```

### split_long_sentence: the safety net

This handles a sentence too long to ever fit. It walks the sentence **word by word**, filling a piece until adding the next word would pass `max_tokens`, then starts a new piece.

- `count_tokens` is a **function passed in as an argument**. The real pipeline passes the tokenizer's counter. The tests pass a fake word counter.
- `if current and ...`: the `current and` part means "only close the piece if it already holds something". Without it, a single word longer than the limit would loop forever making empty pieces.
- `" ".join(current)` rebuilds text from the list of words.
- `if current:` after the loop flushes the last, partially filled piece.

### The earlier version, and why it was replaced

The first implementation of `split_long_sentence` looked like this (it was left commented out at the top of `chunker.py`):

```python
def split_long_sentence(sentence, count_tokens, max_tokens):
    words = sentence.split()
    pieces = []
    current = []
    for word in words:
        trial = " ".join(current + [word])
        if current and count_tokens(trial) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces
```

It is correct, but slow. For **every single word**, it rebuilds the whole growing piece as a string (`" ".join(current + [word])`) and asks the tokenizer to count **all of it again**. Analogy: a cashier who, after scanning each new item, throws the receipt away and re-adds the entire basket from item one. A piece that grows to 400 words means word 1 is counted 400 times, word 2 is counted 399 times, and so on. The work grows with the **square** of the piece length.

The current version counts each word **once** and keeps a running total in `current_tokens`, so the work grows in a straight line with the number of words. The tokenizer is the slowest part of the pipeline, so this matters across 121,815 chunks.

**The trade-off:** the old version measured the real joined text, which is exact. The new version adds up per-word counts, which is an **estimate** of the joined count. That is why `chunk_sentences` recounts each finished piece with `count_tokens(piece)` before storing it, and why the 510 limit keeps a margin under the model's 512. `verify_chunks.py` confirms the stored counts on a sample of 2000 chunks per split (Section 10).

**Lesson:** the commented-out block should be deleted before merging. Git history already keeps it, and dead code in the file misleads the next reader.

### chunk_sentences, part 1: building units

A **unit** is a `(text, token_count)` tuple. Counting tokens once per sentence and storing the number avoids recounting later, which matters because the tokenizer is the slow part.

- A normal sentence becomes one unit.
- A sentence over `max_tokens` is first sent through `split_long_sentence`, and each piece becomes its own unit. After this loop, **no unit is larger than `max_tokens`**. That guarantee is what the rest of the function relies on.

### chunk_sentences, part 2: packing

- `current` is the box being filled. `current_tokens` is its running size.
- `if current and current_tokens + n > target_tokens`: close the chunk **only if the box is non-empty** and adding this unit would pass the target. The comparison is `>`, not `>=`, so a chunk may land **exactly** on the target.
- `" ".join(t for t, _ in current)` joins the texts of all units in the box. The `_` means "I do not need the second value of the tuple".
- `current[-overlap_sentences:]` takes the last N units as the carry. The `if overlap_sentences > 0 else []` guard is needed because `current[-0:]` in Python means `current[0:]`, which would carry **everything**.
- The safety check: if `carry_tokens + n > max_tokens`, the overlap plus the new unit would not fit under the hard limit, so the carry is **dropped** and the new chunk starts with just the new unit.
- `current = list(carry)` starts the new box with the carry. `list(...)` makes a copy so the old box is not shared.
- After the loop, `if current:` flushes the last box, which never reached the closing condition.

### Why chunks can never exceed max_tokens

- Every unit is at most `max_tokens`. Part 1 enforces this by design, with one caveat: force-split pieces are cut using **summed per-word counts**, and the piece is then recounted. If the sum ever underestimated the real count, a piece could slip over the limit. The 510 margin and the verification in Section 10 are what cover that case.
- A unit is only added to a non-empty box if the total stays within `target_tokens`, which is below the max.
- The carry is only kept if carry plus the new unit stays within `max_tokens`.

So the ceiling holds on every path. Section 10 confirms it on the real data.

---

## 8. Tracing the chunker by hand

Before trusting a loop, run it on paper. Setup: ruler = word count, `target_tokens=6`, `max_tokens=10`, `overlap_sentences=1`.

Sentences: S1 = `"a b c"` (3), S2 = `"d e f"` (3), S3 = `"g h"` (2).

| Sentence | Check | `current` after | `current_tokens` |
|---|---|---|---|
| S1 | `current` is empty, no close check | [S1] | 3 |
| S2 | 3 + 3 = 6 > 6? No (equal is not greater) | [S1, S2] | 6 |
| S3 | 6 + 2 = 8 > 6? **Yes**, close the chunk | see below | |

Closing: chunk 1 is `"a b c d e f"`. The carry is `[S2]` (3 tokens). Check `3 + 2 = 5 > 10`? No, so the carry is kept. Then `current = [S2, S3]`, and the final flush gives chunk 2: `"d e f g h"`.

Result: `["a b c d e f", "d e f g h"]`.

The trace exposes a boundary: because the test is `>`, a chunk can land exactly on the target. Boundaries like this are where bugs live, and they are what the tests in Section 11 pin down.

---

## 9. Building all chunks

### First check on a sample

Run on 200 train documents before the full build:

| Statistic | Value |
|---|---|
| Chunks | 2809 |
| Chunks per document | 14.0 |
| Chunk size mean | 356 tokens |
| Chunk size max | 510 tokens |
| Chunks over 510 | 0 |

### The full build

`build_chunks.py` loops over train, dev and test, splits every document into sentences, chunks them, and writes one chunk record per line to a `.jsonl` file. Each record carries fields including `chunk_id`, `chunk_index` and a stored token count.

**JSONL** (JSON Lines) is a file with one JSON object per line. It can be read and written one line at a time, so a 80,000-chunk file never has to sit fully in memory.

Run from the **repo root**:

```bash
uv run python -m data.scripts.build_chunks
```

The `-m` form (run as a module) is needed because the script imports from `app/`. Running `python data/scripts/build_chunks.py` directly would not find the `app` package.

### Totals

| Split | Chunks |
|---|---|
| train | 82,753 |
| dev | 24,241 |
| test | 14,821 |
| **Total** | **121,815** |

The full build took about **13.5 minutes**. An earlier run was too slow: the dev run was stopped with Ctrl+C partway (around 1500 of 2511 documents), the partial dev file was deleted, and the build was rerun in full after `split_long_sentence` was rewritten to count each word once instead of re-tokenizing the whole growing piece for every word (Section 7, "The earlier version, and why it was replaced").

**Lesson:** a script that runs for many minutes with no output is hard to judge. Interrupting a run leaves a half-written file behind, so delete the partial output before rerunning rather than trusting it.

---

## 10. Verifying the output

A build that did not crash is not a build that worked. `verify_chunks.py` reads the chunk files back from disk and checks them.

```bash
uv run python -m data.scripts.verify_chunks
```

### Results

| Check | train | dev | test |
|---|---|---|---|
| Chunks | 82,753 | 24,241 | 14,821 |
| Docs with no chunks | 0 | 0 | 0 |
| Duplicate chunk_ids | 0 | 0 | 0 |
| Empty chunks | 0 | 0 | 0 |
| Chunks over 510 (stored count) | 0 | 0 | 0 |
| Docs with out-of-order chunk_index | 0 | 0 | 0 |
| Stored counts wrong, sample of 2000 | 0 | 0 | 0 |
| Chunks under 100 tokens | 608 | 492 | 306 |

### Reading the table

- Every hard check is **0**.
- The check "stored counts wrong in a sample of 2000" is the one that gives the others meaning. "0 chunks over 510" relies on the token count **saved in the file**. That number is only trustworthy if it matches a fresh recount, and the sample check confirms it does.
- **Chunks under 100 tokens** (about 0.7% to 2% of each split) are expected. The last chunk of a document is whatever sentences were left over, so it is often short. This is not a bug.
- A warning, `PyTorch was not found`, appears in the output. It is harmless here because the script only uses the tokenizer. It becomes a real blocker in Phase 4, when the embedding model must actually run.

---

## 11. Tests

Verification checks the **output once**. Tests check the **code, every time it changes**. If the splitter is edited in a later phase and "respondent No. 2" breaks again, a test fails immediately instead of the damage appearing weeks later in retrieval quality.

```bash
uv run pytest app/tests/test_sentence_splitter.py app/tests/test_chunker.py -v
```

### The method

Every test has three parts: **build an input, call the function, assert the result equals a value worked out by hand.** The expected value must come from a paper trace (Section 8), never from running the code and copying its output, because a test that copies the code's answer proves nothing.

### Splitter tests (9)

Normal two-sentence split; no split after `v`, `Mr`, a single letter, or `U.P`; empty text gives an empty list; text with no full stop is one sentence; `is_fake_ending` handles brackets (`"(Mr"`); the digit rule stops at two digits (`"12"` fake, `"123"` real).

### Chunker tests (8)

A short input stays one chunk; a chunk closes when the target is passed (overlap off); overlap repeats the last sentence (overlap on); overlap is dropped when it would exceed the max; `split_long_sentence` pieces; a giant sentence is force-split; a property test that **no chunk ever exceeds `max_tokens`** on awkward sizes; empty input gives an empty list.

### The fake ruler

```python
def count_words(text):
    return len(text.split())
```

`.split()` turns a string into a list of words, and `len()` counts the items in the list. This is the "kitchen scale" substituted for the real tokenizer: wrong for production, but instant and predictable, so expected answers can be computed with a pencil. It only works because `chunk_sentences` takes `count_tokens` as an argument (Section 1).

### The mutation check

A test that cannot fail is worthless. To prove the tests have teeth, **break the code on purpose** and confirm the right test goes red:

1. Remove `"mr"` from `ABBREVIATIONS`.
2. Predict which test fails (exactly the `Mr` test).
3. Run pytest and compare. Restore the code.

A related bug found while writing the helper: a `count_words` that used `print` instead of `return` shows the value on screen but hands back `None`, so the chunker's arithmetic crashes with a `TypeError`. `print` shows a value to a human; `return` gives it to the program.

### Deliberately not tested

The "section 4." case (Section 14) is **not** covered. It is a known bug, so a test would either fail or lock in the wrong behavior. It gets a test when it is fixed.

---

## 12. The license rule

The ILDC dataset is licensed for academic use, and LexRAG is open-source and non-commercial. Only **pipeline code** is published, never dataset files.

The chunk files contain the dataset's text, so they must stay out of git. Before committing anything from this phase, verify they are ignored:

```bash
git check-ignore -v data/processed/chunks_train.jsonl
```

If this prints nothing, the file is **not** ignored. Add `data/processed/` to `.gitignore` and commit that change first.

Scratch files made during exploration (`try_naive_split.py`, `try_split.py`) are not part of the pipeline either. Their logic now lives in the real modules, so they are not committed.

---

## 13. Theory Q&A

**Q1. Why is 512 tokens a hard limit, and what happens beyond it?**
The model was trained with a fixed maximum input length. Text past the limit is cut off before the model sees it, so the end of an oversized chunk would be silently ignored, with no error.

**Q2. Why chunk by sentences instead of every N words?**
A fixed-N cut lands in the middle of sentences and sometimes in the middle of an argument. Sentence boundaries keep each chunk made of whole thoughts, which embeds into a more meaningful vector.

**Q3. Why not just one embedding per document?**
A 4,000-word judgment covers many issues. One vector would be an average of all of them and would match no specific query well. It would also be far over the 512-token limit.

**Q4. Why does overlap exist, and what does it cost?**
It stops a boundary from cleanly separating a claim from its reasoning. The cost is extra storage and extra embedding work, since the overlap sentence is stored and embedded twice.

**Q5. Why is the target (400) lower than the maximum (510)?**
The target leaves room. Adding the overlap sentence or a final sentence must not push a chunk over the hard limit. The 510 cap also leaves a margin below 512 for special tokens the model adds.

**Q6. Why does `chunk_sentences` take `count_tokens` as an argument?**
So the function does not depend on a specific tokenizer. Production passes the real counter, and tests pass a fake word counter. The chunker works the same either way, and tests need no model download.

**Q7. Why `>` and not `>=` when deciding to close a chunk?**
With `>`, a chunk may reach exactly the target. With `>=`, it would close one step earlier. Either is valid, but the choice must be known and tested, because it decides where every boundary falls.

**Q8. Why the `if overlap_sentences > 0 else []` guard?**
In Python `list[-0:]` equals `list[0:]`, the whole list. Without the guard, "no overlap" would carry every sentence into the next chunk.

**Q9. Why is "0 chunks over 510" meaningless without the stored-count check?**
It reads a number saved in the file. If that number was computed wrongly, the check would pass while real chunks were too long. The recount on a sample of 2000 proves the saved numbers are honest.

**Q10. Why are there chunks under 100 tokens?**
The last chunk of each document holds the leftover sentences, which can be short. They would matter only if they were so short that they carry no meaning. At 0.7% to 2% they are not a concern.

**Q11. Why veto small numbers like "12." in the splitter?**
Legal text is full of "No. 12", "para 4", "Section 3". Treating those dots as sentence ends would tear references apart. The cost is a known miss (Section 14).

**Q12. Why test the code when `verify_chunks.py` already checks the output?**
Verification checks one build. Tests protect the logic against future edits. A change in Phase 9 could break the splitter while an old chunk file still looks fine.

**Q13. Why was the first `split_long_sentence` slow, and what changed?**
It rebuilt and re-tokenized the entire growing piece for every word added, so the work grew with the square of the piece length. The replacement counts each word once and keeps a running total, so the work grows in a straight line. The price is that the cut points use an estimate (a sum of per-word counts), which is why each finished piece is recounted exactly and why the limit keeps a margin below 512.

**Q14. How do you tell that code is slow before running it on the full data?**
Look for work that is repeated inside a loop on data that keeps growing: here, a tokenizer call on a string that gets longer on every iteration. Time the function on one large input, then on one twice as large. If the time roughly quadruples instead of doubling, the cost grows with the square.

---

## 14. Known limitations and open questions

- **"company" corruption unresolved.** 5076 of 5077 train documents and 442,923 matches. Phase 4 embeds these damaged words exactly as they are. The decision must be made **before** Phase 4: repair it, or measure how much it matters first.
- **Splitter misses after small numbers.** The 1-2 digit veto also blocks real endings such as "...under section 4. The court held...". Two sentences are merged into one. This is rare and harmless for chunking, but it is an inaccuracy.
- **Splitter ignores some real endings.** A sentence ending in a closing quote or bracket after the dot, or one followed by a lowercase letter or digit, is not detected as a boundary.
- **Signature junk.** Judgments end with signatures and boilerplate that become part of the last chunk. Not yet filtered.
- **Chunk size is a sum.** A normal chunk's token count is the sum of its sentences' counts, and a force-split piece is cut using summed per-word counts. Re-tokenizing the joined text can differ slightly. The sample check found no mismatch, but the margin below 512 exists for this reason.
- **One huge "word" is never split.** `split_long_sentence` cuts between words. A single whitespace-free string longer than `max_tokens` (for example, glued junk text) would pass through as one oversized piece. The verification found 0 chunks over 510, so this did not occur in the data, but nothing in the code prevents it.
- **Overlap is by sentence, not by tokens.** One very long overlap sentence takes up a large share of the next chunk. The max check drops it when it does not fit, but it is not tuned further.
- **Cross-split leakage not checked.** Inherited from Phase 2: whether the same judgment appears in more than one split.

---

## 15. What comes next

**Phase 4: Embeddings.** Each of the 121,815 chunks becomes a vector using `BAAI/bge-small-en-v1.5`. Two things must happen first:

1. **Decide the "company" corruption question** (Section 14). It is cheaper to settle now than to re-embed 121,815 chunks later.
2. **Install PyTorch.** The `PyTorch was not found` warning from `verify_chunks.py` becomes a real blocker, since the embedding model cannot run without it.

Open question for the phase: embedding 121,815 chunks on a laptop is slow, so batching and where the embeddings are saved (before they go into pgvector in Phase 5) need to be planned.
