from src.generation.generator import cited_numbers


def test_ascii_brackets():
    assert cited_numbers("A [1] and B [2, 3].") == [1, 2, 3]


def test_lenticular_brackets():
    assert cited_numbers("claim【1】 more【2†L1-L9】【2†L10-L17】") == [1, 2]


def test_no_citation():
    assert cited_numbers("No markers here, only L1-L9 and 5.") == []