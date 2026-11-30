"""Local HTTP server that speaks the OpenAI Responses API to Codex and calls SafeChain.

Endpoints:
  POST /v1/responses   (also /responses)  - streamed Server-Sent Events, as Codex expects
  GET  /healthz                           - liveness check

The model call itself is not streamed (SafeChain is called with ``ainvoke``, as in the proven
adapter). While it runs, the bridge sends ``response.in_progress`` events every few seconds so
Codex's idle-stream timeout does not fire during long reasoning.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

from .backend import BackendError, CallOptions, ChatFn
from .translate import build_tool_table, input_to_messages, output_items, usage_block

_log = logging.getLogger(__name__)

KEEPALIVE_SECONDS = 10.0


@dataclass
class BridgeSettings:
    # Codex model name -> SafeChain `models:` key, e.g. {"gpt-5.5": "1"}.
    model_map: dict[str, str] = field(default_factory=dict)
    # Used when Codex asks for a model that is not in model_map. None: use Codex's name as is.
    default_model_key: str | None = None
    # Send Codex's reasoning effort (low/medium/high/xhigh) to SafeChain.
    pass_reasoning_effort: bool = True
    # Optional shared secret; Codex then sends it as a bearer token (env_key in config.toml).
    token: str | None = None
    keepalive_seconds: float = KEEPALIVE_SECONDS

    def model_key(self, codex_model: str) -> str:
        if codex_model in self.model_map:
            return self.model_map[codex_model]
        if self.default_model_key is not None:
            return self.default_model_key
        return codex_model


def _sse(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event, separators=(',', ':'))}\n\n".encode()


def _response_shell(response_id: str, model: str, status: str) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": model,
        "output": [],
    }


def _reasoning_effort(body: dict[str, Any]) -> str | None:
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort and effort != "none":
            return effort
    return None


def _authorized(request: web.Request, token: str | None) -> bool:
    if not token:
        return True
    header = request.headers.get("Authorization", "")
    expected = f"Bearer {token}"
    return hmac.compare_digest(header.encode(), expected.encode())


def create_app(chat: ChatFn, settings: BridgeSettings) -> web.Application:
    async def healthz(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def responses(request: web.Request) -> web.StreamResponse:
        if not _authorized(request, settings.token):
            return web.json_response(
                {"error": {"message": "missing or wrong bridge token", "type": "auth_error"}},
                status=401,
            )
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return web.json_response({"error": {"message": "body is not JSON"}}, status=400)

        codex_model = str(body.get("model") or "")
        model_key = settings.model_key(codex_model)
        table = build_tool_table(body.get("tools"))
        _log.debug("tools sent to SafeChain: %s", sorted(table.by_flat_name))
        if table.dropped:
            _log.info("tools not available through SafeChain, dropped: %s", table.dropped)
        messages = input_to_messages(body.get("input") or [], table, body.get("instructions"))
        options = CallOptions(
            tools=table.schemas,
            reasoning_effort=_reasoning_effort(body) if settings.pass_reasoning_effort else None,
            tool_choice=body.get("tool_choice")
            if isinstance(body.get("tool_choice"), str)
            else None,
            parallel_tool_calls=body.get("parallel_tool_calls")
            if isinstance(body.get("parallel_tool_calls"), bool)
            else None,
        )
        response_id = f"resp_{uuid.uuid4().hex}"
        started = time.monotonic()
        _log.info(
            "request %s: model=%s -> safechain key %s, %d messages, %d tools, effort=%s",
            response_id[-8:],
            codex_model,
            model_key,
            len(messages),
            len(table.schemas),
            options.reasoning_effort,
        )

        if body.get("stream") is False:
            return await _non_streaming(
                chat, model_key, messages, options, table, response_id, codex_model
            )

        stream = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await stream.prepare(request)
        await stream.write(
            _sse(
                {
                    "type": "response.created",
                    "response": _response_shell(response_id, codex_model, "in_progress"),
                }
            )
        )

        call = asyncio.ensure_future(chat(model_key, messages, options))
        try:
            while True:
                done, _ = await asyncio.wait({call}, timeout=settings.keepalive_seconds)
                if done:
                    break
                await stream.write(
                    _sse(
                        {
                            "type": "response.in_progress",
                            "response": _response_shell(response_id, codex_model, "in_progress"),
                        }
                    )
                )
            reply = call.result()
        except (ConnectionResetError, asyncio.CancelledError):
            call.cancel()
            with contextlib.suppress(BaseException):
                await call
            _log.info("request %s: Codex disconnected", response_id[-8:])
            raise
        except Exception as exc:  # noqa: BLE001 - report every backend failure to Codex
            await stream.write(_sse(_failed_event(response_id, codex_model, exc)))
            await stream.write_eof()
            _log.warning(
                "request %s failed after %.1fs: %s",
                response_id[-8:],
                time.monotonic() - started,
                exc,
            )
            return stream

        items = output_items(reply, table)
        for index, item in enumerate(items):
            if item["type"] == "message":
                text = item["content"][0]["text"]
                await stream.write(
                    _sse(
                        {
                            "type": "response.output_item.added",
                            "output_index": index,
                            "item": {**item, "status": "in_progress", "content": []},
                        }
                    )
                )
                await stream.write(
                    _sse(
                        {
                            "type": "response.output_text.delta",
                            "item_id": item["id"],
                            "output_index": index,
                            "content_index": 0,
                            "delta": text,
                        }
                    )
                )
            await stream.write(
                _sse({"type": "response.output_item.done", "output_index": index, "item": item})
            )
        completed = _response_shell(response_id, codex_model, "completed")
        completed["output"] = items
        completed["usage"] = usage_block(reply)
        await stream.write(_sse({"type": "response.completed", "response": completed}))
        await stream.write_eof()
        _log.info(
            "request %s done in %.1fs: %s",
            response_id[-8:],
            time.monotonic() - started,
            ", ".join(item["type"] for item in items) or "empty reply",
        )
        return stream

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.router.add_get("/healthz", healthz)
    app.router.add_post("/v1/responses", responses)
    app.router.add_post("/responses", responses)
    return app


def _failed_event(response_id: str, model: str, exc: BaseException) -> dict[str, Any]:
    retryable = getattr(exc, "retryable", True)
    message = f"SafeChain bridge: {type(exc).__name__}: {exc}"
    response = _response_shell(response_id, model, "failed")
    response["error"] = {
        "code": "server_error" if retryable else "invalid_request_error",
        "message": message,
    }
    return {"type": "response.failed", "response": response}


async def _non_streaming(
    chat: ChatFn,
    model_key: str,
    messages: list[Any],
    options: CallOptions,
    table: Any,
    response_id: str,
    codex_model: str,
) -> web.Response:
    try:
        reply = await chat(model_key, messages, options)
    except BackendError as exc:
        return web.json_response(
            {"error": {"message": str(exc), "type": "server_error"}},
            status=502 if exc.retryable else 400,
        )
    response = _response_shell(response_id, codex_model, "completed")
    response["output"] = output_items(reply, table)
    response["usage"] = usage_block(reply)
    return web.json_response(response)
