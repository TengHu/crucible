"""Prices, cost estimates, the spend ledger and the budget guard (Phase 0).

Inspect has no run-wide spend cap (`cost_limit` is per sample) and does not read
OpenRouter's reported cost, so Crucible prices tokens itself and checks the ledger
between eval() calls.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx
import yaml
from inspect_ai.log import EvalLog

from crucible import ROOT
from crucible.models import parse

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Price:
    input: float  # $ per million tokens
    output: float
    cache_read: float | None = None


def claude_prices() -> dict[str, Price]:
    data = yaml.safe_load((ROOT / "presets" / "prices_claude.yaml").read_text())
    return {k: Price(**v) for k, v in data["models"].items()}


def fetch_openrouter_prices(cache: Path | None = None) -> dict[str, Price]:
    """Public endpoint, no key. Cached in the run folder."""
    if cache and cache.exists():
        raw = json.loads(cache.read_text())
    else:
        resp = httpx.get(OPENROUTER_MODELS_URL, timeout=30)
        resp.raise_for_status()
        raw = resp.json()
        if cache:
            cache.write_text(json.dumps(raw))
    out: dict[str, Price] = {}
    for m in raw.get("data", []):
        p = m.get("pricing") or {}
        try:
            out[m["id"]] = Price(
                input=float(p.get("prompt", 0)) * 1e6,
                output=float(p.get("completion", 0)) * 1e6,
                cache_read=float(p["input_cache_read"]) * 1e6 if p.get("input_cache_read") else None,
            )
        except (TypeError, ValueError):
            continue
    return out


class PriceBook:
    def __init__(self, openrouter: dict[str, Price] | None = None, free: bool = False) -> None:
        self.claude = claude_prices()
        self.openrouter = openrouter or {}
        self.free = free  # --dry: every call costs nothing

    def price(self, model: str) -> Price | None:
        ref = parse(model)
        if self.free or ref.route == "mock":
            return Price(0.0, 0.0)
        if ref.route == "claude_api":
            return self.claude.get(model.removeprefix("anthropic/"))
        return self.openrouter.get(model.removeprefix("openrouter/").split(":")[0])

    def cost(self, model: str, input_tokens: int, output_tokens: int,
             cache_read: int = 0, batch: bool = False) -> float:
        p = self.price(model)
        if p is None:
            raise KeyError(f"no price for {model}; add it to presets/prices_claude.yaml or check the slug")
        uncached = max(input_tokens - cache_read, 0)
        usd = (uncached * p.input + cache_read * (p.cache_read if p.cache_read is not None else p.input)
               + output_tokens * p.output) / 1e6
        return usd * (0.5 if batch else 1.0)


class Ledger:
    """Append-only spend record: runs/<run>/ledger.jsonl."""

    def __init__(self, path: Path, prices: PriceBook) -> None:
        self.path = path
        self.prices = prices
        self.total = 0.0
        self.target_calls = 0
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.total += row["usd"]
                if row["role"] == "target":
                    self.target_calls += row.get("calls", 0)

    def add_usage(self, stage: str, role: str, model: str, input_tokens: int, output_tokens: int,
                  cache_read: int = 0, calls: int = 0, batch: bool = False, note: str = "") -> float:
        usd = self.prices.cost(model, input_tokens, output_tokens, cache_read, batch)
        row = {"t": time.time(), "stage": stage, "route": parse(model).route, "role": role,
               "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
               "cache_read": cache_read, "calls": calls, "batch": batch, "usd": usd, "note": note}
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.total += usd
        if role == "target":
            self.target_calls += calls
        return usd

    def add_logs(self, stage: str, logs: Iterable[EvalLog], role_models: dict[str, str],
                 batch_roles: set[str] | None = None) -> float:
        """Price each sample's per-role usage (EvalSample.role_usage)."""
        batch_roles = batch_roles or set()
        added = 0.0
        for log in logs:
            totals: dict[str, list[int]] = {}
            for sample in log.samples or []:
                for role, u in (sample.role_usage or {}).items():
                    t = totals.setdefault(role, [0, 0, 0, 0])
                    t[0] += u.input_tokens
                    t[1] += u.output_tokens
                    t[2] += u.input_tokens_cache_read or 0
                    t[3] += 1
            for role, (i, o, c, n) in totals.items():
                model = role_models.get(role)
                if model is None:
                    continue
                added += self.add_usage(stage, role, model, i, o, c, calls=n, batch=role in batch_roles)
        return added

    def check(self, est_usd: float, max_usd: float) -> None:
        if self.total + est_usd > max_usd:
            raise BudgetExceeded(
                f"spent ${self.total:.2f}; next step estimated at ${est_usd:.2f}; cap is ${max_usd:.2f}"
            )


def estimate(calls: dict[str, tuple[int, int, int]], role_models: dict[str, str], prices: PriceBook) -> float:
    """calls: role -> (n_calls, input_tokens_per_call, output_tokens_per_call)."""
    usd = 0.0
    for role, (n, i, o) in calls.items():
        model = role_models.get(role)
        if model is None or n == 0:
            continue
        usd += prices.cost(model, n * i, n * o)
    return usd


def summary(path: Path) -> dict[str, Any]:
    by: dict[str, float] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        row = json.loads(line)
        key = f"{row['route']}:{row['role']}"
        by[key] = by.get(key, 0.0) + row["usd"]
    return {"total": sum(by.values()), "by_route_role": by}
