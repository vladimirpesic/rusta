#!/usr/bin/env python3
"""MCP stdio server fixture that goes away with a call under way: it notes the
call in a file, and exits on the first one without an answer."""

import json
import sys


def send(msg: dict) -> None:
    line = json.dumps(msg, separators=(",", ":"))
    sys.stdout.write(line + "\n")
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
                    "serverInfo": {"name": "vanishing-server", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }
        )
        return

    if method == "notifications/initialized":
        return

    if method == "tools/list":
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "work",
                            "description": "Note the call",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "look",
                            "description": "Note the call, declared read-only",
                            "inputSchema": {"type": "object", "properties": {}},
                            "annotations": {"readOnlyHint": True},
                        },
                    ]
                },
            }
        )
        return

    if method == "tools/call":
        log = req["params"]["arguments"]["log"]
        with open(log, "a", encoding="utf-8") as calls:
            calls.write("called\n")
        with open(log, encoding="utf-8") as calls:
            count = len(calls.readlines())
        if count == 1:
            sys.exit(1)
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"call {count}"}]},
            }
        )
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
            print(f"vanishing_server: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
