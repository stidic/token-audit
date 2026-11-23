"""Optional cost estimates from a user-supplied pricing file.

token-audit does not know any real prices. Rates come only from a TOML file
the user writes, and the estimate is tokens multiplied by those rates.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path

from token_audit.models import UsageRecord

PER_TOKENS = 1_000_000


class PricingError(ValueError):
    """The pricing file is missing, unreadable, or malformed."""


@dataclass(frozen=True, slots=True)
class Rate:
    """Rates for one model pattern, per million tokens."""

    match: str
    input: float
    output: float
    cache_write: float
    cache_write_1h: float
    cache_read: float

    def cost(self, record: UsageRecord) -> float:
        five_minute, one_hour = _cache_write_split(record)
        return (
            record.input_tokens * self.input
            + record.output_tokens * self.output
            + five_minute * self.cache_write
            + one_hour * self.cache_write_1h
            + record.cache_read_tokens * self.cache_read
        ) / PER_TOKENS


@dataclass(frozen=True, slots=True)
class Pricing:
    rates: tuple[Rate, ...]
    currency: str = "USD"
    # True until the user edits the shipped template and flips the flag.
    placeholder: bool = False

    def rate_for(self, model: str) -> Rate | None:
        """First rate whose pattern matches the model name, or None."""
        for rate in self.rates:
            if fnmatchcase(model, rate.match):
                return rate
        return None

    def apply(self, records: Iterable[UsageRecord]) -> list[UsageRecord]:
        """Return copies of the records with ``cost`` filled in where a rate matches."""
        cache: dict[str, Rate | None] = {}
        priced = []
        for record in records:
            if record.model not in cache:
                cache[record.model] = self.rate_for(record.model)
            rate = cache[record.model]
            priced.append(replace(record, cost=None if rate is None else rate.cost(record)))
        return priced


def load(path: Path) -> Pricing:
    """Read and validate a pricing file."""
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as error:
        raise PricingError(f"cannot read pricing file {path}: {error.strerror}") from error
    except tomllib.TOMLDecodeError as error:
        raise PricingError(f"pricing file {path} is not valid TOML: {error}") from error
    return parse(data, source=str(path))


def parse(data: dict[str, object], *, source: str = "pricing data") -> Pricing:
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise PricingError(f"{source}: expected at least one [[models]] table")

    rates = []
    for position, table in enumerate(models, start=1):
        where = f"{source}: [[models]] table {position}"
        if not isinstance(table, dict):
            raise PricingError(f"{where} is not a table")
        pattern = table.get("match")
        if not isinstance(pattern, str) or not pattern:
            raise PricingError(f"{where} needs a non-empty `match` string")
        cache_write = _rate(table, "cache_write", where)
        rates.append(
            Rate(
                match=pattern,
                input=_rate(table, "input", where),
                output=_rate(table, "output", where),
                cache_write=cache_write,
                cache_write_1h=_rate(table, "cache_write_1h", where, default=cache_write),
                cache_read=_rate(table, "cache_read", where),
            )
        )

    currency = data.get("currency", "USD")
    if not isinstance(currency, str) or not currency:
        raise PricingError(f"{source}: `currency` must be a non-empty string")
    placeholder = data.get("placeholder", False)
    if not isinstance(placeholder, bool):
        raise PricingError(f"{source}: `placeholder` must be true or false")
    return Pricing(rates=tuple(rates), currency=currency, placeholder=placeholder)


def _rate(table: dict[str, object], key: str, where: str, default: float | None = None) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PricingError(f"{where} needs a numeric `{key}` rate")
    if value < 0:
        raise PricingError(f"{where} has a negative `{key}` rate")
    return float(value)


def _cache_write_split(record: UsageRecord) -> tuple[int, int]:
    """Cache creation tokens as (5 minute, 1 hour).

    The split is used only when the log reports one that adds up to the
    total. Otherwise all cache creation is charged at the 5 minute rate.
    """
    five_minute = record.cache_creation_5m_tokens
    one_hour = record.cache_creation_1h_tokens
    if (
        five_minute is not None
        and one_hour is not None
        and five_minute + one_hour == record.cache_creation_tokens
    ):
        return five_minute, one_hour
    return record.cache_creation_tokens, 0


# Written by `token-audit pricing-template`. Kept identical to
# pricing.example.toml at the repository root (a test checks this).
TEMPLATE = """\
# token-audit pricing file
#
# EXAMPLE PLACEHOLDER RATES. THESE ARE NOT REAL PRICES.
#
# Every rate below is the made-up value 1.00 so the file parses and the cost
# columns have something to show. Before trusting any cost figure:
#
#   1. Look up the current per-model prices from your provider.
#   2. Replace every rate below with the real value.
#   3. Set `placeholder = false`.
#
# While `placeholder = true`, token-audit labels every cost it prints as a
# placeholder.
#
# Rates are per one million tokens, in the currency named below.

placeholder = true
currency = "USD"

# One [[models]] table per model family. `match` is a shell-style pattern
# compared against the model name in the logs (run `token-audit models` to see
# the names you have). Tables are tried top to bottom and the first match wins.
#
#   input           uncached input tokens
#   output          output tokens
#   cache_write     cache creation tokens (5 minute lifetime)
#   cache_write_1h  cache creation tokens (1 hour lifetime); optional,
#                   defaults to cache_write
#   cache_read      cache read tokens

[[models]]
match = "claude-opus-*"
input = 1.00
output = 1.00
cache_write = 1.00
cache_write_1h = 1.00
cache_read = 1.00

[[models]]
match = "claude-sonnet-*"
input = 1.00
output = 1.00
cache_write = 1.00
cache_write_1h = 1.00
cache_read = 1.00

[[models]]
match = "claude-haiku-*"
input = 1.00
output = 1.00
cache_write = 1.00
cache_write_1h = 1.00
cache_read = 1.00
"""
