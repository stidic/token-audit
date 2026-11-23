from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from test_aggregate import record
from token_audit import aggregate, pricing
from token_audit.pricing import Pricing, PricingError, Rate

# Arbitrary test rates. Not real prices.
RATE = Rate(
    match="model-a*", input=2.0, output=10.0, cache_write=4.0, cache_write_1h=8.0, cache_read=0.5
)


def test_cost_is_tokens_times_rate_per_million() -> None:
    usage = record(model="model-a", tokens=(1_000_000, 100_000, 500_000, 2_000_000))
    #        input     output    cache write   cache read
    expected = 2.0 + 10.0 * 0.1 + 4.0 * 0.5 + 0.5 * 2
    assert RATE.cost(usage) == pytest.approx(expected)


def test_one_hour_cache_writes_use_their_own_rate_when_the_split_adds_up() -> None:
    unsplit = record(model="model-a", tokens=(0, 0, 1_000_000, 0))
    split = replace(unsplit, cache_creation_5m_tokens=250_000, cache_creation_1h_tokens=750_000)
    inconsistent = replace(unsplit, cache_creation_5m_tokens=1, cache_creation_1h_tokens=1)

    assert RATE.cost(split) == pytest.approx(0.25 * 4.0 + 0.75 * 8.0)
    assert RATE.cost(inconsistent) == pytest.approx(4.0)
    assert RATE.cost(unsplit) == pytest.approx(4.0)


def test_first_matching_pattern_wins_and_matching_is_case_sensitive() -> None:
    specific = Rate("model-a-large", 9, 9, 9, 9, 9)
    prices = Pricing(rates=(specific, RATE))

    assert prices.rate_for("model-a-large") is specific
    assert prices.rate_for("model-a-small") is RATE
    assert prices.rate_for("MODEL-A") is None
    assert prices.rate_for("other") is None


def test_apply_leaves_unmatched_models_unpriced() -> None:
    prices = Pricing(rates=(RATE,))
    priced = prices.apply(
        [
            record(model="model-a", tokens=(1_000_000, 0, 0, 0)),
            record(model="model-b", tokens=(7, 0, 0, 0)),
        ]
    )
    totals = aggregate.total(priced)

    assert [r.cost for r in priced] == [pytest.approx(2.0), None]
    assert totals.cost == pytest.approx(2.0)
    assert totals.unpriced_tokens == 7


def test_load_reads_a_pricing_file(tmp_path: Path) -> None:
    path = tmp_path / "pricing.toml"
    path.write_text(
        'currency = "EUR"\n'
        "[[models]]\n"
        'match = "model-a*"\n'
        "input = 2\noutput = 10\ncache_write = 4\ncache_read = 0.5\n",
        encoding="utf-8",
    )
    prices = pricing.load(path)

    assert prices.currency == "EUR"
    assert prices.placeholder is False
    (rate,) = prices.rates
    assert rate.input == 2.0
    # cache_write_1h defaults to cache_write.
    assert rate.cache_write_1h == 4.0


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("", "at least one [[models]]"),
        ("models = 3", "at least one [[models]]"),
        ("[[models]]\ninput = 1", "`match`"),
        ('[[models]]\nmatch = "a"\ninput = 1\noutput = 1\ncache_read = 1', "`cache_write`"),
        (
            '[[models]]\nmatch = "a"\ninput = "1"\noutput = 1\ncache_write = 1\ncache_read = 1',
            "numeric `input`",
        ),
        (
            '[[models]]\nmatch = "a"\ninput = -1\noutput = 1\ncache_write = 1\ncache_read = 1',
            "negative",
        ),
        (
            'placeholder = "yes"\n[[models]]\nmatch = "a"\ninput = 1\noutput = 1\n'
            "cache_write = 1\ncache_read = 1",
            "`placeholder`",
        ),
    ],
)
def test_invalid_pricing_is_rejected_with_a_specific_message(text: str, fragment: str) -> None:
    with pytest.raises(PricingError, match=fragment.replace("[", r"\[").replace("]", r"\]")):
        pricing.parse(tomllib.loads(text))


def test_load_reports_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(PricingError, match="cannot read"):
        pricing.load(tmp_path / "missing.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml", encoding="utf-8")
    with pytest.raises(PricingError, match="not valid TOML"):
        pricing.load(bad)


def test_shipped_template_is_marked_placeholder_and_matches_the_example_file() -> None:
    example = Path(__file__).parent.parent / "pricing.example.toml"
    assert example.read_text(encoding="utf-8") == pricing.TEMPLATE

    prices = pricing.parse(tomllib.loads(pricing.TEMPLATE))
    assert prices.placeholder is True
    # Every shipped rate is the same obviously made-up value.
    for rate in prices.rates:
        assert {
            rate.input,
            rate.output,
            rate.cache_write,
            rate.cache_write_1h,
            rate.cache_read,
        } == {1.0}
