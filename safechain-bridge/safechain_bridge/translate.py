"""Translate between the OpenAI Responses API (what Codex speaks) and LangChain chat messages
(what the SafeChain SDK speaks).

Codex sends a Responses request: a list of ``input`` items (messages, tool calls, tool outputs,
reasoning, ...) plus ``tools``. SafeChain only offers chat-completions style models through
LangChain, so this module turns the request into ``BaseMessage`` objects and OpenAI-format tool
schemas, and turns the model's ``AIMessage`` back into Responses ``output`` items.

Nothing here talks to the network, so it is fully unit tested without SafeChain installed.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

_log = logging.getLogger(__name__)

# Codex's name for the implicit namespace of plain function tools.
DEFAULT_NAMESPACE = "functions"
# OpenAI function names: ^[a-zA-Z0-9_-]{1,64}$
_MAX_TOOL_NAME = 64
_NAMESPACE_SEPARATOR = "__"
# Content of a synthetic tool result for a call whose output never arrived (e.g. interrupted turn).
MISSING_TOOL_OUTPUT = "aborted: no output was recorded for this tool call"


@dataclass(frozen=True)
class ToolRef:
    """How a flat chat-completions tool name maps back to a Codex tool."""

    name: str
    namespace: str | None
    kind: str  # "function" | "custom"


@dataclass
class ToolTable:
    """OpenAI chat tool schemas plus the reverse map used to rebuild Codex tool calls."""

    schemas: list[dict[str, Any]] = field(default_factory=list)
    by_flat_name: dict[str, ToolRef] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)

    def flat_name(self, name: str, namespace: str | None) -> str:
        for flat, ref in self.by_flat_name.items():
            if ref.name == name and ref.namespace == namespace:
                return flat
        return _flatten(name, namespace)


def _flatten(name: str, namespace: str | None) -> str:
    if not namespace or namespace == DEFAULT_NAMESPACE:
        flat = name
    else:
        flat = f"{namespace}{_NAMESPACE_SEPARATOR}{name}"
    return flat[:_MAX_TOOL_NAME]


# --------------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------------


def _custom_tool_description(tool: dict[str, Any]) -> str:
    description = tool.get("description") or ""
    fmt = tool.get("format") or {}
    definition = fmt.get("definition")
    if definition:
        syntax = fmt.get("syntax") or "grammar"
        description += (
            f"\n\nPut the complete raw tool input in the `input` string. It must follow this "
            f"{syntax} grammar exactly:\n{definition}"
        )
    return description.strip()


def _custom_tool_parameters() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"input": {"type": "string", "description": "Raw input for the tool."}},
        "required": ["input"],
        "additionalProperties": False,
    }


def build_tool_table(tools: list[dict[str, Any]] | None) -> ToolTable:
    """Convert Responses ``tools`` into OpenAI chat-completions function tools.

    * ``function`` tools pass through.
    * ``custom`` (freeform, e.g. ``apply_patch``) tools become a function with one ``input``
      string; the grammar goes into the description. Calls are turned back into
      ``custom_tool_call`` items so Codex never notices.
    * ``namespace`` tools (MCP servers, ...) are flattened to ``<namespace>__<name>``.
    * Hosted tools Codex cannot get from a chat model (``web_search``, ``tool_search``,
      ``image_generation``, ...) are dropped and listed in ``dropped``.
    """
    table = ToolTable()

    def add(tool: dict[str, Any], namespace: str | None) -> None:
        kind = tool.get("type")
        name = tool.get("name")
        if kind not in ("function", "custom") or not name:
            table.dropped.append(str(name or kind))
            return
        flat = _flatten(name, namespace)
        if flat in table.by_flat_name:
            _log.warning("duplicate tool name %s after flattening; keeping the first", flat)
            return
        if kind == "function":
            parameters = tool.get("parameters") or {"type": "object", "properties": {}}
            description = tool.get("description") or ""
        else:
            parameters = _custom_tool_parameters()
            description = _custom_tool_description(tool)
        table.schemas.append(
            {
                "type": "function",
                "function": {"name": flat, "description": description, "parameters": parameters},
            }
        )
        table.by_flat_name[flat] = ToolRef(name=name, namespace=namespace, kind=kind)

    for tool in tools or []:
        if tool.get("type") == "namespace":
            namespace = tool.get("name")
            for member in tool.get("tools") or []:
                add(member, namespace)
        else:
            add(tool, None)
    return table


# --------------------------------------------------------------------------------------------
# Input items -> LangChain messages
# --------------------------------------------------------------------------------------------


def _content_blocks(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """Return (joined text, image blocks) from a Responses content value."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            texts.append(part.get("text") or "")
        elif kind == "refusal":
            texts.append(part.get("refusal") or "")
        elif kind == "input_image":
            url = part.get("image_url")
            if url:
                block: dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
                detail = part.get("detail")
                if detail in ("low", "high", "auto"):
                    block["image_url"]["detail"] = detail
                images.append(block)
        elif kind == "input_file":
            texts.append(f"[file omitted: {part.get('filename') or 'attachment'}]")
    return "\n".join(t for t in texts if t), images


def _tool_output_text(output: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(output, dict):  # older wire shape {"content": ..., "success": ...}
        output = output.get("content", output.get("output", ""))
    if isinstance(output, str):
        return output, []
    return _content_blocks(output)


def _last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    """The AIMessage a new tool call should join: the last message, if it is an AIMessage."""
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def _append_tool_call(
    messages: list[BaseMessage], call_id: str, name: str, args: dict[str, Any]
) -> None:
    call = {"id": call_id, "name": name, "args": args, "type": "tool_call"}
    last = _last_ai_message(messages)
    if last is not None:
        last.tool_calls = [*last.tool_calls, call]
    else:
        messages.append(AIMessage(content="", tool_calls=[call]))


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return {"input": str(arguments)}
    return parsed if isinstance(parsed, dict) else {"input": parsed}


def input_to_messages(
    items: list[dict[str, Any]] | str,
    table: ToolTable,
    instructions: str | None = None,
) -> list[BaseMessage]:
    """Convert Responses ``input`` items into a valid chat-completions message list."""
    messages: list[BaseMessage] = []
    if instructions:
        messages.append(SystemMessage(content=instructions))
    if isinstance(items, str):
        messages.append(HumanMessage(content=items))
        return messages

    pending_images: list[dict[str, Any]] = []

    for item in items:
        kind = item.get("type", "message" if "role" in item else None)
        is_tool_output = kind in ("function_call_output", "custom_tool_call_output")
        if pending_images and not is_tool_output:
            # Chat APIs only allow text in tool messages: hand tool images over as a user
            # message once the run of tool results is over.
            _flush_images(messages, pending_images)
        if kind == "message":
            role = item.get("role")
            text, images = _content_blocks(item.get("content"))
            if role in ("system", "developer"):
                if text:
                    messages.append(SystemMessage(content=text))
            elif role == "assistant":
                if text:
                    messages.append(AIMessage(content=text))
            else:  # user (and anything unknown)
                if images:
                    blocks: list[Any] = [{"type": "text", "text": text}] if text else []
                    messages.append(HumanMessage(content=[*blocks, *images]))
                elif text:
                    messages.append(HumanMessage(content=text))
        elif kind == "function_call":
            flat = table.flat_name(item.get("name", ""), item.get("namespace"))
            _append_tool_call(
                messages, item["call_id"], flat, _parse_arguments(item.get("arguments"))
            )
        elif kind == "custom_tool_call":
            flat = table.flat_name(item.get("name", ""), item.get("namespace"))
            _append_tool_call(messages, item["call_id"], flat, {"input": item.get("input", "")})
        elif kind == "local_shell_call":
            call_id = item.get("call_id") or item.get("id") or _new_id("call")
            _append_tool_call(messages, call_id, "local_shell", {"action": item.get("action")})
        elif is_tool_output:
            text, images = _tool_output_text(item.get("output"))
            if images:
                text = (text + "\n" if text else "") + "[image output attached below]"
                pending_images.extend(images)
            messages.append(ToolMessage(content=text, tool_call_id=item.get("call_id") or ""))
        else:
            # reasoning, web_search_call, compaction, tool_search_*, image_generation_call, ...
            # carry nothing a chat model can use (or are encrypted), so they are skipped.
            continue
    if pending_images:
        _flush_images(messages, pending_images)

    return normalize_tool_pairs(messages)


def _flush_images(messages: list[BaseMessage], images: list[dict[str, Any]]) -> None:
    messages.append(
        HumanMessage(content=[{"type": "text", "text": "Images returned by the tool:"}, *images])
    )
    images.clear()


def normalize_tool_pairs(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Make the history acceptable to chat-completions APIs.

    Every assistant tool call must be answered by a tool message right after it, and every tool
    message must answer a call. Codex histories can break both rules (interrupted turns, items
    trimmed by compaction), which the Responses API tolerates and chat APIs reject with a 400.
    """
    result: list[BaseMessage] = []
    open_calls: list[str] = []  # call ids of the last AIMessage still waiting for output

    def close_open_calls() -> None:
        for call_id in open_calls:
            result.append(ToolMessage(content=MISSING_TOOL_OUTPUT, tool_call_id=call_id))
        open_calls.clear()

    for message in messages:
        if isinstance(message, ToolMessage):
            if message.tool_call_id in open_calls:
                open_calls.remove(message.tool_call_id)
                result.append(message)
            else:
                # Output for a call we no longer have: keep the information as plain text.
                text = message.content if isinstance(message.content, str) else str(message.content)
                result.append(HumanMessage(content=f"[earlier tool output]\n{text}"))
            continue
        close_open_calls()
        result.append(message)
        if isinstance(message, AIMessage) and message.tool_calls:
            open_calls.extend(call["id"] for call in message.tool_calls)
    close_open_calls()
    return result


# --------------------------------------------------------------------------------------------
# AIMessage -> Responses output items
# --------------------------------------------------------------------------------------------


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
            parts.append(block.get("text") or "")
    return "".join(parts)


def output_items(message: AIMessage, table: ToolTable) -> list[dict[str, Any]]:
    """Convert the model's reply into Responses output items (message + tool calls)."""
    items: list[dict[str, Any]] = []
    text = message_text(message)
    if text:
        items.append(
            {
                "type": "message",
                "id": _new_id("msg"),
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for call in message.tool_calls:
        call_id = call.get("id") or _new_id("call")
        ref = table.by_flat_name.get(call["name"])
        args = call.get("args") or {}
        if ref is not None and ref.kind == "custom":
            raw = args.get("input", "")
            item = {
                "type": "custom_tool_call",
                "id": _new_id("ctc"),
                "status": "completed",
                "call_id": call_id,
                "name": ref.name,
                "input": raw if isinstance(raw, str) else json.dumps(raw),
            }
        else:
            item = {
                "type": "function_call",
                "id": _new_id("fc"),
                "status": "completed",
                "call_id": call_id,
                "name": ref.name if ref else call["name"],
                "arguments": json.dumps(args),
            }
        if ref is not None and ref.namespace:
            item["namespace"] = ref.namespace
        items.append(item)
    # Tool calls the chat model returned as unparseable JSON.
    for bad in getattr(message, "invalid_tool_calls", None) or []:
        ref = table.by_flat_name.get(bad.get("name") or "")
        items.append(
            {
                "type": "function_call",
                "id": _new_id("fc"),
                "status": "completed",
                "call_id": bad.get("id") or _new_id("call"),
                "name": ref.name if ref else (bad.get("name") or "unknown"),
                "arguments": bad.get("args") or "{}",
                **({"namespace": ref.namespace} if ref and ref.namespace else {}),
            }
        )
    return items


def usage_block(message: AIMessage) -> dict[str, Any]:
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    input_details = usage.get("input_token_details") or {}
    output_details = usage.get("output_token_details") or {}
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": int(input_details.get("cache_read") or 0)},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": int(output_details.get("reasoning") or 0)},
        "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
    }
