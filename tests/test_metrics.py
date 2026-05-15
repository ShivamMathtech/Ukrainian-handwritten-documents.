from rukopys_ocr.metrics import character_error_rate, levenshtein_distance, page_character_error_rate


def test_levenshtein_distance():
    assert levenshtein_distance("україна", "україна") == 0
    assert levenshtein_distance("abc", "adc") == 1
    assert levenshtein_distance("", "abc") == 3


def test_character_error_rate():
    assert character_error_rate("abc", "abc") == 0.0
    assert character_error_rate("abc", "adc") == 1 / 3


def test_page_character_error_rate():
    assert page_character_error_rate(["abc", "de"], ["abc", "df"]) == 1 / 5
