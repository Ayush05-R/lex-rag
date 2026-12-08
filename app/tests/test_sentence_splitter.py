from app.core.sentence_splitter import is_fake_ending, split_sentences


def test_splits_two_normal_sentences():
    text = "The court allowed the appeal. The respondent was heard."
    assert split_sentences(text) == [
        "The court allowed the appeal.",
        "The respondent was heard.",
    ]


def test_does_not_split_after_v():
    text = "The appeal by Ram v. State was dismissed."
    assert split_sentences(text) == [text]


def test_does_not_split_after_mr():
    text = "Mr. Sharma appeared for the appellant."
    assert split_sentences(text) == [text]


def test_does_not_split_after_single_letter():
    text = "The appeal by A. Kumar was allowed."
    assert split_sentences(text) == [text]


def test_does_not_split_after_u_p():
    text = "The State of U.P. Government appealed."
    assert split_sentences(text) == [text]


def test_empty_text_gives_empty_list():
    assert split_sentences("") == []


def test_text_without_full_stop_is_one_sentence():
    assert split_sentences("No full stop here") == ["No full stop here"]


def test_is_fake_ending_true_cases():
    assert is_fake_ending("v")
    assert is_fake_ending("(Mr")
    assert is_fake_ending("12")


def test_is_fake_ending_false_cases():
    assert not is_fake_ending("appeal")
    assert not is_fake_ending("123")
