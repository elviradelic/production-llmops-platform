from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedResponse:
    """Result of model response normalization."""

    content: str
    reasoning_removed: bool = False
    incomplete_reasoning: bool = False


def normalize_response(content: str) -> NormalizedResponse:
    """Normalize explicitly marked model reasoning output."""

    text = content.strip()

    if text.startswith("<think>"):
        if "</think>" not in text:
            return NormalizedResponse(
                content="",
                incomplete_reasoning=True,
            )

    if "</think>" in text:
        reasoning, _, answer = text.partition("</think>")

        return NormalizedResponse(
            content=answer.strip(),
            reasoning_removed=bool(reasoning.strip()),
        )

    return NormalizedResponse(content=text)