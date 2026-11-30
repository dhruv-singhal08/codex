"""Command line: ``python -m safechain_bridge serve`` and ``python -m safechain_bridge selftest``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from aiohttp import web
from langchain_core.messages import HumanMessage, SystemMessage

from .backend import BackendError, CallOptions, describe_model, safechain_chat_fn
from .server import BridgeSettings, create_app
from .translate import message_text

DEFAULT_PORT = 8787


def _parse_model_map(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values:
        for pair in value.split(","):
            pair = pair.strip()
            if not pair:
                continue
            codex_name, sep, key = pair.partition("=")
            if not sep or not codex_name or not key:
                raise SystemExit(f"--model-map expects CODEX_MODEL=SAFECHAIN_KEY, got {pair!r}")
            mapping[codex_name.strip()] = key.strip()
    return mapping


def _load_env_file(path: str | None) -> None:
    if not path:
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        raise SystemExit("--env-file needs python-dotenv (pip install python-dotenv)") from None
    if not Path(path).is_file():
        raise SystemExit(f"--env-file not found: {path}")
    load_dotenv(path, override=False)


def _config_path(args: argparse.Namespace) -> Path:
    value = args.safechain_config or os.environ.get("SAFECHAIN_CONFIG_PATH")
    if not value:
        raise SystemExit(
            "Set --safechain-config or SAFECHAIN_CONFIG_PATH to your SafeChain YAML "
            "(the one with idaas: and models:)"
        )
    return Path(value)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--safechain-config",
        help="SafeChain YAML (idaas + models). Default: $SAFECHAIN_CONFIG_PATH",
    )
    parser.add_argument(
        "--env-file", help="Load IDaaS credentials etc. from this .env file (needs python-dotenv)"
    )
    parser.add_argument("--log-level", default="INFO")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m safechain_bridge")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the Responses API bridge for Codex")
    _add_common(serve)
    serve.add_argument("--host", default="127.0.0.1", help="Keep 127.0.0.1 (local only)")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument(
        "--model-map",
        action="append",
        default=[],
        metavar="CODEX_MODEL=KEY[,...]",
        help='Map Codex model names to SafeChain `models:` keys, e.g. "gpt-5.5=1"',
    )
    serve.add_argument(
        "--default-model-key",
        help="SafeChain key for any Codex model not in --model-map. Default: $SAFECHAIN_MODEL_ID",
    )
    serve.add_argument(
        "--no-reasoning-effort",
        action="store_true",
        help="Do not forward Codex's reasoning effort (use if SafeChain rejects it)",
    )

    selftest = sub.add_parser(
        "selftest", help="Check SafeChain answers, supports tool calls and reasoning effort"
    )
    _add_common(selftest)
    selftest.add_argument(
        "--model-key", help="SafeChain `models:` key. Default: $SAFECHAIN_MODEL_ID"
    )
    selftest.add_argument("--effort", default="medium", help="Reasoning effort to try")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    _load_env_file(args.env_file)
    config_path = _config_path(args)

    if args.command == "serve":
        settings = BridgeSettings(
            model_map=_parse_model_map(args.model_map),
            default_model_key=args.default_model_key
            or os.environ.get("SAFECHAIN_MODEL_ID")
            or None,
            pass_reasoning_effort=not args.no_reasoning_effort,
            token=os.environ.get("SAFECHAIN_BRIDGE_TOKEN") or None,
        )
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            logging.getLogger(__name__).warning(
                "Listening on %s exposes your SafeChain access to the network", args.host
            )
        app = create_app(safechain_chat_fn(config_path), settings)
        print(
            f"SafeChain bridge for Codex on http://{args.host}:{args.port}/v1  "
            f"(model map {settings.model_map or '-'}, default key {settings.default_model_key or '-'})",
            flush=True,
        )
        web.run_app(app, host=args.host, port=args.port, print=None)
        return 0

    model_key = args.model_key or os.environ.get("SAFECHAIN_MODEL_ID")
    if not model_key:
        raise SystemExit("Set --model-key or SAFECHAIN_MODEL_ID")
    return asyncio.run(_selftest(config_path, model_key, args.effort))


_TEST_TOOL = {
    "type": "function",
    "function": {
        "name": "get_build_number",
        "description": "Returns the current build number for a project.",
        "parameters": {
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
        },
    },
}


async def _selftest(config_path: Path, model_key: str, effort: str) -> int:
    chat = safechain_chat_fn(config_path)
    no_tools = CallOptions(
        tools=[], reasoning_effort=None, tool_choice=None, parallel_tool_calls=None
    )
    results: list[tuple[str, bool, str]] = []

    try:
        facts = await describe_model(config_path, model_key)
        results.append(("build model", True, ", ".join(f"{k}={v}" for k, v in facts.items())))
    except Exception as exc:  # noqa: BLE001
        results.append(("build model", False, f"{type(exc).__name__}: {exc}"))
        _print(results)
        return 1

    async def check(name: str, coro, judge) -> None:  # type: ignore[no-untyped-def]
        try:
            reply = await coro
            ok, detail = judge(reply)
        except BackendError as exc:
            ok, detail = False, str(exc)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:400]}"
        results.append((name, ok, detail))

    await check(
        "plain chat",
        chat(model_key, [HumanMessage(content="Reply with the single word: ok")], no_tools),
        lambda r: (bool(message_text(r).strip()), repr(message_text(r)[:80])),
    )
    await check(
        "tool calling (Codex needs this)",
        chat(
            model_key,
            [
                SystemMessage(content="Use the available tool to answer."),
                HumanMessage(content="What is the build number of project 'codex'?"),
            ],
            CallOptions(
                tools=[_TEST_TOOL],
                reasoning_effort=None,
                tool_choice="auto",
                parallel_tool_calls=None,
            ),
        ),
        lambda r: (
            any(c["name"] == "get_build_number" for c in r.tool_calls),
            f"tool_calls={[(c['name'], c['args']) for c in r.tool_calls]}"
            if r.tool_calls
            else f"no tool call, text={message_text(r)[:80]!r}",
        ),
    )
    await check(
        f"reasoning effort '{effort}'",
        chat(
            model_key,
            [HumanMessage(content="Reply with the single word: ok")],
            CallOptions(
                tools=[], reasoning_effort=effort, tool_choice=None, parallel_tool_calls=None
            ),
        ),
        lambda r: (bool(message_text(r).strip()), "accepted"),
    )
    _print(results)
    if not results[2][1]:
        print("\n=> Codex cannot work through SafeChain without tool calling.")
    elif not results[3][1]:
        print("\n=> Start the bridge with --no-reasoning-effort.")
    return 0 if all(ok for _, ok, _ in results[:3]) else 1


def _print(results: list[tuple[str, bool, str]]) -> None:
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


if __name__ == "__main__":
    sys.exit(main())
