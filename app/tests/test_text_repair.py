from app.core.text_repair import repair_text, repair_word

VOCAB = frozenset()


def test_court():
    assert repair_word("companyrt", VOCAB) == ("court", "fixed")


def test_could():
    assert repair_word("companyld", VOCAB) == ("could", "fixed")


def test_contract():
    assert repair_word("companytract", VOCAB) == ("contract", "fixed")


def test_cor_prefix():
    assert repair_word("companyrect", VOCAB) == ("correct", "fixed")


def test_col_prefix():
    assert repair_word("companylected", VOCAB) == ("collected", "fixed")


def test_com_prefix():
    assert repair_word("companypany", VOCAB) == ("company", "fixed")


def test_ambiguous_picks_most_common_word():
    repaired, status = repair_word("companye", VOCAB)
    assert (repaired, status) == ("come", "ambiguous")


def test_capitalised_keeps_case():
    assert repair_word("Companyrt", VOCAB)[0] == "Court"


def test_uppercase_keeps_case():
    assert repair_word("COMPANYRT", VOCAB)[0] == "COURT"


def test_legit_company_untouched():
    assert repair_word("company", VOCAB) == ("company", "ok")
    assert repair_word("accompanied", VOCAB) == ("accompanied", "ok")


def test_unknown_left_alone():
    assert repair_word("companyzzz", VOCAB) == ("companyzzz", "unresolved")


def test_inside_word_left_alone():
    assert repair_word("assesseecompany", VOCAB) == ("assesseecompany", "unresolved")


def test_full_sentence():
    text = "The companyrt held the companytract void."
    assert repair_text(text, VOCAB) == "The court held the contract void."


def test_cov_prefix():
    assert repair_word("companyered", VOCAB) == ("covered", "fixed")


def test_cos_prefix_beats_rare_word():
    assert repair_word("companyt", VOCAB)[0] == "cost"


def test_hyphen_fallback_for_co_words():
    assert repair_word("companyoperative", VOCAB) == ("co-operative", "fixed")
    assert repair_word("companyowner", VOCAB) == ("co-owner", "fixed")


def test_coal_override():
    assert repair_word("companyl", VOCAB) == ("coal", "fixed")


def test_possessive_untouched():
    assert repair_word("Companys", VOCAB) == ("Companys", "ok")
