"""Builds LangChain chat models through the SafeChain SDK.

Mirrors the proven adapter in synthetic_user_code (``llm/safechain_adapter.py``): SafeChain reads
its YAML (``idaas:`` + ``models:``) from the ``CONFIG_PATH`` environment variable and the IDaaS
credentials (e.g. ``CIBIS_CONSUMER_INTEGRATION_ID`` / ``CIBIS_CONSUMER_SECRET``) from the
environment. This module never reads or logs those credentials.

The SDK only exists on Amex Artifactory, so it is imported lazily, and its symbols are looked up
in both the 1.5.x and the 2.x locations.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

_log = logging.getLogger(__name__)

SAFECHAIN_CONFIG_ENV = "CONFIG_PATH"  # the variable SafeChain itself reads

_AMODEL_CANDIDATES: list[tuple[str, str]] = [
    ("safechain.core.model", "amodel"),  # SafeChain 2.x
    ("safechain.lcel.model", "amodel"),  # SafeChain 1.5.x
    ("safechain.lcel", "amodel"),
    ("safechain.model", "amodel"),
    ("safechain", "amodel"),
]
_LCEL_RETRY_CANDIDATES: list[tuple[str, str]] = [
    ("safechain.lcel.retry", "LCELRetry"),
    ("safechain.lcel", "LCELRetry"),
    ("safechain.retry", "LCELRetry"),
    ("safechain", "LCELRetry"),
]


class BackendError(RuntimeError):
    """The model could not be built or called. ``retryable`` hints Codex may retry."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class CallOptions:
    tools: Sequence[dict[str, Any]]
    reasoning_effort: str | None
    tool_choice: str | None
    parallel_tool_calls: bool | None


# (model key, messages, options) -> AIMessage. The server only depends on this signature, so
# tests swap in a fake without SafeChain.
ChatFn = Callable[[str, list[BaseMessage], CallOptions], Awaitable[AIMessage]]


def _first_import(candidates: list[tuple[str, str]]) -> Any:
    errors: list[str] = []
    for module_name, attr in candidates:
        try:
            return getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_name}.{attr}: {type(exc).__name__}: {exc}")
    raise ImportError("; ".join(errors))


def _load_sdk(config_path: Path) -> tuple[Any, Any | None]:
    if not config_path.is_file():
        raise BackendError(f"SafeChain config file not found: {config_path}", retryable=False)
    os.environ[SAFECHAIN_CONFIG_ENV] = str(config_path.resolve())
    try:
        import safechain  # noqa: F401
    except ImportError as exc:
        raise BackendError(
            "safechain is not installed in this Python environment "
            "(install it from Amex Artifactory, see safechain-bridge/README.md)",
            retryable=False,
        ) from exc
    try:
        amodel = _first_import(_AMODEL_CANDIDATES)
    except ImportError as exc:
        raise BackendError(
            f"safechain is installed but `amodel` was not found: {exc}", retryable=False
        ) from exc
    try:
        lcel_retry = _first_import(_LCEL_RETRY_CANDIDATES)
    except ImportError:
        _log.warning("SafeChain LCELRetry not found; calling the model without SDK retries")
        lcel_retry = None
    return amodel, lcel_retry


def _wrap_retry(lcel_retry: Any | None, runnable: Any) -> Any:
    if lcel_retry is None:
        return runnable
    try:
        params = inspect.signature(lcel_retry.__init__).parameters
        if "log_func" in params:  # SafeChain 1.5.x
            return lcel_retry(runnable, log_func=_log)
        return lcel_retry(runnable)
    except Exception as exc:  # noqa: BLE001 - LCELRetry may refuse a bound runnable
        _log.debug("LCELRetry could not wrap the model (%s); calling it directly", exc)
        return runnable


def _bind(model: Any, options: CallOptions) -> Any:
    runnable = model
    if options.tools:
        kwargs: dict[str, Any] = {}
        if options.tool_choice in ("auto", "required", "none"):
            kwargs["tool_choice"] = options.tool_choice
        if options.parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = options.parallel_tool_calls
        try:
            runnable = model.bind_tools(list(options.tools), **kwargs)
        except TypeError:
            runnable = model.bind_tools(list(options.tools))
        except NotImplementedError as exc:
            raise BackendError(
                f"the SafeChain model class {type(model).__name__} does not support tool "
                "calling, which Codex needs",
                retryable=False,
            ) from exc
    if options.reasoning_effort:
        runnable = runnable.bind(reasoning_effort=options.reasoning_effort)
    return runnable


def safechain_chat_fn(config_path: Path) -> ChatFn:
    """A ChatFn that builds a fresh SafeChain model per call, like the proven adapter.

    The model is built per call because the SDK's async session belongs to the event loop
    that created it and its IDaaS token may expire between Codex turns.
    """

    async def chat(model_key: str, messages: list[BaseMessage], options: CallOptions) -> AIMessage:
        amodel, lcel_retry = _load_sdk(config_path)
        try:
            base = await amodel(model_key)
        except Exception as exc:
            hint = ""
            if "No models defined" in str(exc):
                hint = f" (check that {config_path} has a `models:` section)"
            raise BackendError(
                f"SafeChain could not build model {model_key!r}: {type(exc).__name__}: {exc}{hint}",
                retryable=not hint,
            ) from exc
        bound = _bind(base, options)
        runnable = _wrap_retry(lcel_retry, bound)
        try:
            result = await runnable.ainvoke(messages)
        except (TypeError, AttributeError) as exc:
            if runnable is bound:
                raise
            # LCELRetry may only accept a bare model, not one with tools bound.
            _log.debug("LCELRetry failed on the bound model (%s); calling it directly", exc)
            result = await bound.ainvoke(messages)
        if not isinstance(result, AIMessage):
            raise BackendError(
                f"SafeChain returned {type(result).__name__}, expected AIMessage", retryable=False
            )
        return result

    return chat


async def describe_model(config_path: Path, model_key: str) -> dict[str, Any]:
    """Non-secret facts about the SafeChain model, for the self-test."""
    amodel, _ = _load_sdk(config_path)
    model = await amodel(model_key)
    facts: dict[str, Any] = {"class": [c.__name__ for c in type(model).__mro__][:4]}
    for key in (
        "model_name",
        "model",
        "deployment_name",
        "openai_api_version",
        "use_responses_api",
        "reasoning_effort",
    ):
        value = getattr(model, key, None)
        if value is not None:
            facts[key] = value
    return facts
