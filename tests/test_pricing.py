from __future__ import annotations

import pytest

from app.llm import Usage
from llm_eval.pricing import DEFAULT_PRICING, estimate_cost


def test_cost_includes_cache_multipliers():
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    # 4 (input) + 20 (output) + 0.4 (cache read 0.1x) + 5 (cache write 1.25x)
    assert estimate_cost("claude-opus-5-5", usage, DEFAULT_PRICING) == pytest.approx(29.4)
    assert estimate_cost("claude-haiku-5-5", Usage(2_000_000, 0), DEFAULT_PRICING) == 0.2


def test_unknown_model_raises_instead_of_reporting_zero():
    with pytest.raises(KeyError, match="no pricing"):
        estimate_cost("some-other-model", Usage(1, 1), DEFAULT_PRICING)
