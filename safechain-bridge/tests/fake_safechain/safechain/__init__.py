"""Stand-in for the Amex-only `safechain` SDK, shaped like SafeChain 2.x, for offline tests.

``amodel`` returns a LangChain chat model that:
* calls the first tool once if tools are bound and the last message is from the user,
* otherwise answers with text that echoes what it saw (tool outputs, reasoning effort).
"""

from __future__ import annotations

import json
import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

CALLS: list[dict[str, Any]] = []


class FakeSafeChainModel(BaseChatModel):
    model_key: str = "1"

    @property
    def _llm_type(self) -> str:
        return "fake-safechain"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(tools=list(tools), **kwargs)

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        CALLS.append({"messages": messages, "kwargs": kwargs})
        tools = kwargs.get("tools") or []
        last = messages[-1]
        usage = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
        if tools and isinstance(last, HumanMessage):
            names = {t["function"]["name"]: t["function"] for t in tools}
            asked = last.content if isinstance(last.content, str) else str(last.content)
            if "PATCH" in asked and "apply_patch" in names:
                name = "apply_patch"
                args: dict[str, Any] = {
                    "input": "*** Begin Patch\n*** Add File: hello.txt\n+hi from safechain\n"
                    "*** End Patch\n"
                }
            else:
                tool = next(
                    (names[n] for n in ("shell_command", "shell", "exec_command") if n in names),
                    next(iter(names.values())),
                )
                name = tool["name"]
                props = tool["parameters"].get("properties", {})
                if "cmd" in props:
                    args = {"cmd": "echo bridge-ok"}
                elif "command" in props:
                    args = {"command": "echo bridge-ok"}
                else:
                    args = {key: "codex" for key in props}
            message = AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": name, "args": args, "type": "tool_call"}],
                usage_metadata=usage,
            )
        else:
            outputs = [m.content for m in messages if isinstance(m, ToolMessage)]
            effort = kwargs.get("reasoning_effort")
            text = "ok"
            if outputs:
                text = "tool said: " + json.dumps(outputs[-1])
            if effort:
                text += f" (effort={effort})"
            message = AIMessage(content=text, usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=message)])


async def _amodel(model_key: str) -> FakeSafeChainModel:
    if not os.environ.get("CONFIG_PATH"):
        raise RuntimeError("No models defined")
    return FakeSafeChainModel(model_key=model_key)
