from app.core.chunker import chunk_sentences, split_long_sentence


def count_words(text):
    word_count = len(text.split())
    return word_count


# Test 1: total (5) is under target (10), so exactly one chunk
def test_short_input_is_one_chunk():
    sentences = ["a b c", "d e"]
    result = chunk_sentences(
        sentences, count_words, target_tokens=10, max_tokens=15, overlap_sentences=1
    )
    assert result == ["a b c d e"]


# Test 2: 3 + 3 = 6 is not > 6, so S2 joins S1. Then 6 + 2 = 8 > 6 closes the chunk.
# overlap=0 means the next chunk starts fresh with S3.
def test_chunk_closes_at_target_no_overlap():
    sentences = ["a b c", "d e f", "g h"]
    result = chunk_sentences(
        sentences, count_words, target_tokens=6, max_tokens=10, overlap_sentences=0
    )
    assert result == ["a b c d e f", "g h"]


# Test 3: same input, overlap=1, so the last sentence of chunk 1 starts chunk 2
def test_overlap_repeats_last_sentence():
    sentences = ["a b c", "d e f", "g h"]
    result = chunk_sentences(
        sentences, count_words, target_tokens=6, max_tokens=10, overlap_sentences=1
    )
    assert result == ["a b c d e f", "d e f g h"]


# Test 4: the carry branch. Carry (8) + new sentence (3) = 11 > max 10,
# so the overlap is dropped and chunk 2 holds only the new sentence.
def test_overlap_dropped_when_it_would_exceed_max():
    sentences = ["a b c d e f g h", "i j k"]
    result = chunk_sentences(
        sentences, count_words, target_tokens=6, max_tokens=10, overlap_sentences=1
    )
    assert result == ["a b c d e f g h", "i j k"]


# Test 5: split_long_sentence directly. max 3 gives pieces of 3, 3, 1 words.
def test_split_long_sentence_pieces():
    result = split_long_sentence("a b c d e f g", count_words, 3)
    assert result == ["a b c", "d e f", "g"]


# Test 6: one 12-word sentence with max 5 gets force-split (5, 5, 2).
# The carry is dropped each time because 5 + 5 > max.
def test_giant_sentence_is_force_split():
    sentences = ["a b c d e f g h i j k l"]
    result = chunk_sentences(
        sentences, count_words, target_tokens=4, max_tokens=5, overlap_sentences=1
    )
    assert result == ["a b c d e", "f g h i j", "k l"]


# Test 7: property test. Awkward sizes plus one giant sentence;
# no chunk may ever exceed max_tokens.
def test_no_chunk_exceeds_max_tokens():
    sizes = [3, 7, 1, 9, 5, 2, 8, 4, 6, 10, 1, 1, 9, 40, 2]
    sentences = [" ".join(["w"] * k) for k in sizes]
    result = chunk_sentences(
        sentences, count_words, target_tokens=12, max_tokens=15, overlap_sentences=1
    )
    assert len(result) > 0
    for chunk in result:
        assert 0 < count_words(chunk) <= 15


# Test 8: empty input gives an empty list
def test_empty_input_gives_empty_list():
    assert chunk_sentences([], count_words) == []
