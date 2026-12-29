import pytest

from text_cleaning import download_nltk_data, make_cleaner


@pytest.fixture(scope="module", autouse=True)
def nltk_data():
    download_nltk_data()  # needs internet the first time, then uses the local copy


def test_lowercase_and_links_removed():
    assert make_cleaner()("Visit http://news.bbc.co.uk/1234 NOW") == "visit"


def test_new_lines_become_spaces():
    assert make_cleaner()("Line one\nline two") == "line one line two"


def test_stop_words_removed_but_keep_list_kept():
    assert make_cleaner()("The minister did not vote") == "minister did not vote"


def test_numbers_and_one_letter_words_removed():
    assert make_cleaner()("a 2005 TV x") == "tv"


def test_lemmatization():
    assert make_cleaner("lemma")("ministers taxes companies") == "minister tax company"


def test_stemming():
    assert make_cleaner("stem")("ministers taxes companies") == "minist tax compani"
