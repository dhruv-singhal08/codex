"""Fake SafeChain 2.x LCELRetry: wraps a runnable and retries once."""

from __future__ import annotations

from typing import Any


class LCELRetry:
    def __init__(self, runnable: Any) -> None:
        self._runnable = runnable

    async def ainvoke(self, value: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._runnable.ainvoke(value, *args, **kwargs)
        except Exception:  # noqa: BLE001
            return await self._runnable.ainvoke(value, *args, **kwargs)
