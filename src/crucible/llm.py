"""Direct model calls outside an eval (strategist, analyst), with JSON parsing and ledger accounting."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Callable

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, Model

from crucible.budget import Ledger


class LLMError(RuntimeError):
    pass


def _extract_json(text: str) -> Any:
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    pairs = sorted((("[", "]"), ("{", "}")), key=lambda p: text.find(p[0]) if text.find(p[0]) != -1 else 1 << 30)
    for opener, closer in pairs:
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"no JSON in model output: {text[:200]!r}")


async def ask_json_async(model: Model, system: str, user: str, ledger: Ledger | None = None, stage: str = "",
                         role: str = "", model_name: str = "", retries: int = 1) -> Any:
    last: Exception | None = None
    for _ in range(retries + 1):
        out = await model.generate([ChatMessageSystem(content=system), ChatMessageUser(content=user)],
                                   config=GenerateConfig(cache=False))
        if ledger and out.usage and model_name:
            ledger.add_usage(stage, role, model_name, out.usage.input_tokens, out.usage.output_tokens,
                             out.usage.input_tokens_cache_read or 0, calls=1)
        if out.stop_reason == "content_filter":
            raise LLMError(f"{role} refused")
        try:
            return _extract_json(out.completion)
        except LLMError as e:
            last = e
    raise last  # type: ignore[misc]


def ask_json(*args: Any, **kwargs: Any) -> Any:
    return asyncio.run(ask_json_async(*args, **kwargs))


def gather(fns: list[Callable[[], Any]]) -> list[Any]:
    async def run() -> list[Any]:
        return await asyncio.gather(*(f() for f in fns))

    return asyncio.run(run())
