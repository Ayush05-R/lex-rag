# def split_long_sentence(sentence, count_tokens, max_tokens):
#     words = sentence.split()
#     pieces = []
#     current = []
#     for word in words:
#         trial = " ".join(current + [word])
#         if current and count_tokens(trial) > max_tokens:
#             pieces.append(" ".join(current))
#             current = [word]
#         else:
#             current.append(word)
#     if current:
#         pieces.append(" ".join(current))
#     return pieces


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
        _text, n = unit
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
