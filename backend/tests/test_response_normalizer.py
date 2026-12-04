from app.services.response_normalizer import normalize_response


def test_normal_response():
    result = normalize_response("A valid model response.")

    assert result.content == "A valid model response."
    assert result.reasoning_removed is False
    assert result.incomplete_reasoning is False


def test_response_with_reasoning_tags():
    result = normalize_response(
        "<think>Internal reasoning</think>Final answer."
    )

    assert result.content == "Final answer."
    assert result.reasoning_removed is True
    assert result.incomplete_reasoning is False


def test_response_with_missing_opening_tag():
    result = normalize_response(
        "Internal reasoning</think>Final answer."
    )

    assert result.content == "Final answer."
    assert result.reasoning_removed is True


def test_incomplete_reasoning():
    result = normalize_response(
        "<think>Unfinished reasoning"
    )

    assert result.content == ""
    assert result.incomplete_reasoning is True


def test_empty_response():
    result = normalize_response("")

    assert result.content == ""
    assert result.reasoning_removed is False


def test_whitespace_removal():
    result = normalize_response(
        "   Final answer.   "
    )

    assert result.content == "Final answer."


def test_reasoning_without_final_answer():
    result = normalize_response(
        "<think>Internal reasoning</think>"
    )

    assert result.content == ""
    assert result.reasoning_removed is True


def test_unmarked_reasoning_is_preserved():
    content = "Let me explain the following concept."

    result = normalize_response(content)

    assert result.content == content
    assert result.reasoning_removed is False