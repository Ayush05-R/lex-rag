import pytest

from app.core.number_repair import decode_token


@pytest.mark.parametrize(
    "token, expected",
    [
        ("renumber", "renumber"),
        ("Renumber", "Renumber"),
        ("renumbering", "renumbering"),
        ("outnumber", "outnumber"),
        ("numberice", "notice"),
        ("numberdoubt", "no doubt"),
        ("numberguilty", "not guilty"),
        ("cannumber", "cannot"),
    ],
)
def test_decode_token(token, expected):
    assert decode_token(token) == expected
