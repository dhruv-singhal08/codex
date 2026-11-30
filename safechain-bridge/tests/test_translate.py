from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from safechain_bridge.translate import (
    MISSING_TOOL_OUTPUT,
    build_tool_table,
    input_to_messages,
    output_items,
    usage_block,
)

SHELL = {
    "type": "function",
    "name": "shell_command",
    "description": "Run a shell command",
    "strict": False,
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
}
APPLY_PATCH = {
    "type": "custom",
    "name": "apply_patch",
    "description": "Edit files",
    "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch"},
}
MCP = {
    "type": "namespace",
    "name": "mcp__github",
    "description": "GitHub tools",
    "tools": [
        {
            "type": "function",
            "name": "get_issue",
            "description": "",
            "parameters": {"type": "object"},
        }
    ],
}


def test_tools_flatten_and_drop_hosted_tools() -> None:
    table = build_tool_table([SHELL, APPLY_PATCH, MCP, {"type": "web_search"}])
    names = [s["function"]["name"] for s in table.schemas]
    assert names == ["shell_command", "apply_patch", "mcp__github__get_issue"]
    assert table.dropped == ["web_search"]
    patch = table.schemas[1]["function"]
    assert patch["parameters"]["required"] == ["input"]
    assert "start: begin_patch" in patch["description"]
    assert table.by_flat_name["mcp__github__get_issue"].namespace == "mcp__github"


def test_history_becomes_valid_chat_messages() -> None:
    table = build_tool_table([SHELL, APPLY_PATCH, MCP])
    items = [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "rules"}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"type": "reasoning", "summary": [], "encrypted_content": "xyz"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "looking"}],
        },
        {
            "type": "function_call",
            "name": "shell_command",
            "arguments": '{"command":"ls"}',
            "call_id": "c1",
        },
        {"type": "custom_tool_call", "name": "apply_patch", "input": "PATCH", "call_id": "c2"},
        {
            "type": "function_call",
            "name": "get_issue",
            "namespace": "mcp__github",
            "arguments": "{}",
            "call_id": "c3",
        },
        {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
        {
            "type": "custom_tool_call_output",
            "call_id": "c2",
            "output": [{"type": "input_text", "text": "done"}],
        },
        # c3 never got an output (interrupted turn)
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "next"}]},
    ]
    messages = input_to_messages(items, table)
    kinds = [type(m).__name__ for m in messages]
    assert kinds == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "ToolMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    ai = messages[2]
    assert isinstance(ai, AIMessage)
    assert ai.content == "looking"
    assert [(c["id"], c["name"]) for c in ai.tool_calls] == [
        ("c1", "shell_command"),
        ("c2", "apply_patch"),
        ("c3", "mcp__github__get_issue"),
    ]
    assert ai.tool_calls[1]["args"] == {"input": "PATCH"}
    assert messages[4].content == "done"
    assert messages[5].content == MISSING_TOOL_OUTPUT
    assert messages[5].tool_call_id == "c3"


def test_orphan_tool_output_becomes_text() -> None:
    table = build_tool_table([SHELL])
    items = [{"type": "function_call_output", "call_id": "gone", "output": "old result"}]
    messages = input_to_messages(items, table, instructions="be brief")
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert "old result" in messages[1].content


def test_tool_images_move_to_a_user_message() -> None:
    table = build_tool_table([SHELL])
    items = [
        {"type": "function_call", "name": "shell_command", "arguments": "{}", "call_id": "c1"},
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "screenshot"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "and?"}]},
    ]
    messages = input_to_messages(items, table)
    assert [type(m).__name__ for m in messages] == [
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
        "HumanMessage",
    ]
    assert isinstance(messages[1], ToolMessage)
    assert messages[2].content[1]["image_url"]["url"].startswith("data:image/png")


def test_reply_becomes_codex_items() -> None:
    table = build_tool_table([SHELL, APPLY_PATCH, MCP])
    reply = AIMessage(
        content="doing it",
        tool_calls=[
            {"id": "a", "name": "shell_command", "args": {"command": "ls"}, "type": "tool_call"},
            {"id": "b", "name": "apply_patch", "args": {"input": "PATCH"}, "type": "tool_call"},
            {"id": "c", "name": "mcp__github__get_issue", "args": {}, "type": "tool_call"},
        ],
        usage_metadata={
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "output_token_details": {"reasoning": 2},
        },
    )
    items = output_items(reply, table)
    assert [i["type"] for i in items] == [
        "message",
        "function_call",
        "custom_tool_call",
        "function_call",
    ]
    assert items[0]["content"][0]["text"] == "doing it"
    assert json.loads(items[1]["arguments"]) == {"command": "ls"}
    assert "namespace" not in items[1]
    assert items[2]["name"] == "apply_patch" and items[2]["input"] == "PATCH"
    assert items[3]["name"] == "get_issue" and items[3]["namespace"] == "mcp__github"
    usage = usage_block(reply)
    assert usage["total_tokens"] == 8
    assert usage["output_tokens_details"]["reasoning_tokens"] == 2
