"""End-to-end through the HTTP server, with the fake SafeChain SDK from tests/fake_safechain."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

FAKE_SDK = Path(__file__).parent / "fake_safechain"
sys.path.insert(0, str(FAKE_SDK))

import safechain

from safechain_bridge.backend import safechain_chat_fn
from safechain_bridge.server import BridgeSettings, create_app

SHELL = {
    "type": "function",
    "name": "shell_command",
    "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
}


def _events(body: str) -> list[dict[str, Any]]:
    events = []
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "safechain.yaml"
    path.write_text("idaas: {}\nmodels: {'1': {}}\n")
    return path


async def _client(config_file: Path, **settings: Any) -> TestClient:
    app = create_app(safechain_chat_fn(config_file), BridgeSettings(**settings))
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


async def test_tool_call_round_trip(config_file: Path) -> None:
    safechain.CALLS.clear()
    client = await _client(config_file, model_map={"gpt-5.5": "1"})
    try:
        request = {
            "model": "gpt-5.5",
            "stream": True,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "list files"}],
                }
            ],
            "tools": [SHELL, {"type": "web_search"}],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning": {"effort": "high", "summary": "auto"},
        }
        resp = await client.post("/v1/responses", json=request)
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        events = _events(await resp.text())
        assert [e["type"] for e in events] == [
            "response.created",
            "response.output_item.done",
            "response.completed",
        ]
        call = events[1]["item"]
        assert call["type"] == "function_call" and call["name"] == "shell_command"
        assert json.loads(call["arguments"]) == {"command": "echo bridge-ok"}
        assert events[2]["response"]["usage"]["total_tokens"] == 18
        sent = safechain.CALLS[-1]["kwargs"]
        assert sent["reasoning_effort"] == "high"
        assert [t["function"]["name"] for t in sent["tools"]] == ["shell_command"]

        # Second turn: Codex sends the tool output back.
        request["input"] += [
            call,
            {"type": "function_call_output", "call_id": call["call_id"], "output": "bridge-ok"},
        ]
        resp = await client.post("/v1/responses", json=request)
        events = _events(await resp.text())
        assert [e["type"] for e in events] == [
            "response.created",
            "response.output_item.added",
            "response.output_text.delta",
            "response.output_item.done",
            "response.completed",
        ]
        assert events[2]["delta"] == 'tool said: "bridge-ok" (effort=high)'
    finally:
        await client.close()


async def test_backend_error_is_a_response_failed_event(tmp_path: Path) -> None:
    client = await _client(tmp_path / "missing.yaml")
    try:
        resp = await client.post(
            "/v1/responses", json={"model": "x", "stream": True, "input": "hi"}
        )
        events = _events(await resp.text())
        assert events[-1]["type"] == "response.failed"
        assert "config file not found" in events[-1]["response"]["error"]["message"]
    finally:
        await client.close()


async def test_keepalive_events_while_waiting(config_file: Path) -> None:
    import asyncio

    from langchain_core.messages import AIMessage

    async def slow_chat(*_: Any) -> AIMessage:
        await asyncio.sleep(0.25)
        return AIMessage(content="late")

    app = create_app(slow_chat, BridgeSettings(keepalive_seconds=0.05))
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post("/v1/responses", json={"model": "x", "input": "hi"})
        types = [e["type"] for e in _events(await resp.text())]
        assert types.count("response.in_progress") >= 2
        assert types[-1] == "response.completed"
    finally:
        await client.close()


async def test_token_is_enforced(config_file: Path) -> None:
    client = await _client(config_file, token="s3cret")
    try:
        resp = await client.post("/v1/responses", json={"model": "x", "input": "hi"})
        assert resp.status == 401
        resp = await client.post(
            "/v1/responses",
            json={"model": "x", "input": "hi"},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert resp.status == 200
    finally:
        await client.close()
