"""Token pricing (USD per million tokens) and cost estimation from API-reported usage."""

from __future__ import annotations

from app.llm import Usage

DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
    "claude-haiku-5-5": {"input": 0.1, "output": 0.5},
}

CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1


def estimate_cost(model: str, usage: Usage, pricing: dict[str, dict[str, float]]) -> float:
    """Cost of one call. Unknown models raise so a silent $0.00 never reaches a report."""
    if model not in pricing:
        raise KeyError(f"no pricing for model {model!r}; add it to evals/config.yaml")
    rate_in = pricing[model]["input"]
    rate_out = pricing[model]["output"]
    total = (
        usage.input_tokens * rate_in
        + usage.cache_creation_input_tokens * rate_in * CACHE_WRITE_MULTIPLIER
        + usage.cache_read_input_tokens * rate_in * CACHE_READ_MULTIPLIER
        + usage.output_tokens * rate_out
    )
    return round(total / 1_000_000, 6)
