#!/usr/bin/env python3
"""Minimal MCP stdio server fixture that announces a change to its tools.

It lists `keep`, `switch` and `old` at first. A call to `switch` drops `old`,
adds `new`, rewrites `keep`'s description, answers, and then sends
`notifications/tools/list_changed`, as a server whose tools changed does."""

import json
import sys

STATE = {"tools": {"keep": "Keep things", "switch": "Change the tools", "old": "Old tool"}}


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def handle(req: dict) -> None:
    method = req.get("method")
    req_id = req.get("id")

    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "announcing-tools-server", "version": "0.1.0"},
                    "capabilities": {"tools": {"listChanged": True}},
                },
            }
        )
        return

    if method == "notifications/initialized":
        return

    if method == "tools/list":
        tools = [
            {
                "name": name,
                "description": description,
                "inputSchema": {"type": "object", "properties": {}},
            }
            for name, description in STATE["tools"].items()
        ]
        send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
        return

    if method == "tools/call":
        name = req.get("params", {}).get("name", "")
        if name == "switch":
            STATE["tools"] = {
                "keep": "Keep things, now better",
                "switch": "Change the tools",
                "new": "New tool",
            }
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"called {name}"}]},
            }
        )
        if name == "switch":
            send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        return

    if req_id is not None:
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            }
        )


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            handle(json.loads(line))
        except Exception as exc:  # keep the fixture alive on a bad frame
            print(f"announcing_tools_server: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
