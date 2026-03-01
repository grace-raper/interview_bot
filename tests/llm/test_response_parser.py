import pytest

from llm.response_parser import (
    LLMParseError,
    STRICT_JSON_SUFFIX,
    parse_dimension_response,
    parse_json_response,
    parse_rating,
    strip_code_fences,
    validate_justification,
)
from shared.enums import Rating


def test_strip_code_fences_variants():
    raw = """```json\n{\"a\":1}\n```"""
    assert strip_code_fences(raw) == '{"a":1}'
    raw_plain = '{"a":1}'
    assert strip_code_fences(raw_plain) == '{"a":1}'
    raw_backticks = "````\n{\n  \"a\": 1\n}```"
    assert strip_code_fences(raw_backticks) == '{\n  "a": 1\n}'


def test_parse_json_response():
    assert parse_json_response('{"a":1}') == {"a": 1}
    assert parse_json_response("```\n{\"a\":1}\n```") == {"a": 1}
    with pytest.raises(LLMParseError):
        parse_json_response('{"a":1')


def test_parse_rating():
    assert parse_rating("MEETS") is Rating.MEETS
    assert parse_rating("meets") is Rating.MEETS
    with pytest.raises(LLMParseError):
        parse_rating("GOOD")
    with pytest.raises(LLMParseError):
        parse_rating("4")


def test_validate_justification():
    assert validate_justification("ok") == "ok"
    with pytest.raises(LLMParseError):
        validate_justification("")
    with pytest.raises(LLMParseError):
        validate_justification("   ")


def test_parse_dimension_response_happy_path():
    raw = '{"score": "MEETS", "justification": "Clear"}'
    rating, justification = parse_dimension_response(raw)
    assert rating is Rating.MEETS
    assert justification == "Clear"


def test_parse_dimension_response_missing_fields():
    with pytest.raises(LLMParseError):
        parse_dimension_response('{"justification": "x"}')
    with pytest.raises(LLMParseError):
        parse_dimension_response('{"score": "MEETS"}')


def test_strict_json_suffix_non_empty():
    assert STRICT_JSON_SUFFIX.startswith("\n\nCRITICAL:")
    assert STRICT_JSON_SUFFIX.strip().endswith("'}'.")
