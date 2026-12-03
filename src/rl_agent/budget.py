"""Spend control: a hard USD cap per agent run plus a total budget tracked in an append-only ledger.

Every agent run goes through `Budget.run()`, which hands out `UsageLimits` whose `cost_limit` is the smaller of
the per-run cap and what is left of the total budget, and records the run's actual cost afterwards, even when
the run fails or hits its limit.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from genai_prices import Usage as PriceUsage
from genai_prices import calc_price
from pydantic_ai import RunUsage, UsageLimits


class BudgetExhausted(RuntimeError):
    pass


def check_pricing(model: str) -> None:
    """Refuse to use a real model whose price is unknown, because then the cost cap cannot be enforced."""
    provider, _, name = model.partition(":")
    if provider in ("test", "function"):
        return
    provider = {"openai-chat": "openai", "openai-responses": "openai"}.get(provider, provider)
    try:
        calc_price(PriceUsage(input_tokens=1, output_tokens=1), model_ref=name, provider_id=provider)
    except LookupError as e:
        raise BudgetExhausted(f"no pricing data for {model}, so its cost cannot be capped: {e}") from e


@dataclass
class Budget:
    ledger: Path
    total_usd: Decimal
    per_run_usd: Decimal

    def spent(self) -> Decimal:
        if not self.ledger.exists():
            return Decimal(0)
        return sum(
            (Decimal(json.loads(line)["cost_usd"]) for line in self.ledger.read_text().splitlines() if line), Decimal(0)
        )

    def remaining(self) -> Decimal:
        return self.total_usd - self.spent()

    def limits(self, *, request_limit: int | None = 50) -> UsageLimits:
        remaining = self.remaining()
        if remaining <= 0:
            raise BudgetExhausted(
                f"total budget of ${self.total_usd} is spent (${self.spent():.4f}); raise RLA_BUDGET_USD"
            )
        return UsageLimits(cost_limit=min(self.per_run_usd, remaining), request_limit=request_limit)

    def record(self, label: str, model: str, usage: RunUsage) -> None:
        if not usage.requests:
            return
        # `check_pricing` runs before any real model is used, so an unpriced run is a test model.
        cost = usage.cost if usage.cost is not None else Decimal(0)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "at": datetime.now(UTC).isoformat(),
                        "label": label,
                        "model": model,
                        "cost_usd": str(cost),
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "requests": usage.requests,
                    }
                )
                + "\n"
            )

    @asynccontextmanager
    async def run(
        self, label: str, model: str, *, request_limit: int | None = 50
    ) -> AsyncIterator[tuple[RunUsage, UsageLimits]]:
        limits = self.limits(request_limit=request_limit)
        usage = RunUsage()
        try:
            yield usage, limits
        finally:
            self.record(label, model, usage)
