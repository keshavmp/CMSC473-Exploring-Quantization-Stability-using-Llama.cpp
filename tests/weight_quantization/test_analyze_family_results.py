# Check how the analysis extracts numerical answers from model responses.
# Run with python -m pytest tests/weight_quantization/test_analyze_family_results.py.
from src.weight_quantization.analyze_family_results import last_number, normalize


def test_normalize_strips_reasoning_and_currency_formatting():
    assert normalize("Start with 17.\n#### $1,234.") == "1234"


def test_last_number_finds_the_ending_answer_or_marks_it_invalid():
    assert last_number("I counted 10, then subtracted the rest. Answer: -7") == "-7"
    assert last_number("I cannot tell") == "[invalid]"
