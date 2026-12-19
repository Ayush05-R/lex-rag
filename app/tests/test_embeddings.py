"""Tests for app/core/embeddings.py.

Every expected value below is worked out by hand on paper, not copied from
the code's output. No model, no GPU, no data files are needed.
"""

import numpy as np
import pytest

from app.core.embeddings import (
    QUERY_PREFIX,
    add_query_prefix,
    is_normalized,
    normalize_rows,
    top_k,
    validate_index,
)


def make_vectors() -> np.ndarray:
    """Four 2-D unit vectors. Against the query [1, 0] their dot products are:
    row 0 -> 1.0, row 1 -> 0.0, row 2 -> 0.6, row 3 -> -1.0
    """
    return np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]], dtype=np.float32)


QUERY = np.array([1.0, 0.0], dtype=np.float32)


# --- add_query_prefix -------------------------------------------------------


def test_add_query_prefix_prepends_and_strips() -> None:
    assert add_query_prefix("  hello  ") == QUERY_PREFIX + "hello"


# --- normalize_rows / is_normalized -----------------------------------------


def test_normalize_rows_three_four_five() -> None:
    result = normalize_rows(np.array([[3.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(result, [[0.6, 0.8]], rtol=1e-6)


def test_normalize_rows_zero_row_stays_zero() -> None:
    result = normalize_rows(np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32))
    assert not np.isnan(result).any()
    np.testing.assert_allclose(result[0], [0.0, 0.0])


def test_is_normalized_true_for_unit_rows() -> None:
    assert is_normalized(make_vectors())


def test_is_normalized_false_for_long_rows() -> None:
    assert not is_normalized(np.array([[3.0, 4.0]], dtype=np.float32))


def test_is_normalized_tolerance_edges() -> None:
    assert is_normalized(np.array([[1.0005, 0.0]], dtype=np.float32))
    assert not is_normalized(np.array([[1.01, 0.0]], dtype=np.float32))


# --- validate_index ---------------------------------------------------------


def test_validate_index_accepts_good_input() -> None:
    validate_index(make_vectors(), ["a", "b", "c", "d"], expected_dim=2)


def test_validate_index_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="2-D"):
        validate_index(np.zeros(5, dtype=np.float32), ["a"], expected_dim=5)


def test_validate_index_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError, match="dimension"):
        validate_index(make_vectors(), ["a", "b", "c", "d"], expected_dim=384)


def test_validate_index_rejects_row_id_mismatch() -> None:
    with pytest.raises(ValueError, match="rows"):
        validate_index(make_vectors(), ["a", "b", "c"], expected_dim=2)


def test_validate_index_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_index(make_vectors(), ["a", "b", "c", "c"], expected_dim=2)


def test_validate_index_rejects_nan() -> None:
    vectors = make_vectors()
    vectors[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_index(vectors, ["a", "b", "c", "d"], expected_dim=2)


# --- top_k ------------------------------------------------------------------


def test_top_k_returns_best_two_in_order() -> None:
    hits = top_k(make_vectors(), QUERY, 2)
    assert [row for row, _ in hits] == [0, 2]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6])


def test_top_k_larger_than_corpus_returns_everything_sorted() -> None:
    hits = top_k(make_vectors(), QUERY, 10)
    assert [row for row, _ in hits] == [0, 2, 1, 3]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6, 0.0, -1.0])


def test_top_k_k_equals_one_returns_single_best() -> None:
    hits = top_k(make_vectors(), QUERY, 1)
    assert [row for row, _ in hits] == [0]
    assert hits[0][1] == pytest.approx(1.0)


def test_top_k_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="positive"):
        top_k(make_vectors(), QUERY, 0)


def test_top_k_rejects_non_2d_embeddings() -> None:
    flat = np.zeros(5, dtype=np.float32)
    with pytest.raises(ValueError, match="2-D"):
        top_k(flat, flat, 1)


def test_top_k_rejects_wrong_query_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        top_k(make_vectors(), np.array([1.0, 0.0, 0.0], dtype=np.float32), 1)


def test_top_k_rejects_non_unit_query() -> None:
    # [3, 4] has length 5, not 1, so the dot product would not be a cosine.
    with pytest.raises(ValueError, match="unit"):
        top_k(make_vectors(), np.array([3.0, 4.0], dtype=np.float32), 1)


def test_top_k_empty_corpus_returns_empty_list() -> None:
    empty = np.zeros((0, 2), dtype=np.float32)
    assert top_k(empty, QUERY, 3) == []


def test_top_k_ties_come_back_in_row_order() -> None:
    # 30 winners that all score exactly 1.0, hidden among 200 rows that score 0.0.
    # argpartition scrambles the winners, so only the tie rule can put them in order.
    rng = np.random.default_rng(1)
    rows = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (230, 1))
    winners = np.sort(rng.choice(230, size=30, replace=False))
    rows[winners] = [1.0, 0.0]

    hits = top_k(rows, QUERY, 30)

    assert [row for row, _ in hits] == winners.tolist()


def test_top_k_matches_a_full_sort_on_random_data() -> None:
    """Property test: the fast argpartition path must agree with a plain full sort."""
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(200, 8)).astype(np.float32)
    query = rng.normal(size=8).astype(np.float32)
    query /= np.linalg.norm(query)  # top_k now insists on a unit-length query

    expected = np.argsort(-(embeddings @ query))[:10].tolist()
    actual = [row for row, _ in top_k(embeddings, query, 10)]

    assert actual == expected
