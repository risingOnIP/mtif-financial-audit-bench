"""A scripted, OpenAI-compatible model server for end-to-end tests without API keys.

It plays both harnesses on the cash task: it runs one command that writes the correct
operating-cash balance into the lead sheet, then says it is done. FAB's agent gets the command
as a ``bash`` tool call and finishes with the completion signal; Terminus-2 gets it as
keystrokes in its JSON format and then confirms ``task_complete``.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from financial_audit_bench.benchmark.agent import COMPLETION_SIGNAL

# The one automatic answer on the cash task (rubric check lead.operating.cy). With the judge off,
# this scores 1.0: the answer check plus the notes check.
WRITE_ANSWER = """
from openpyxl import load_workbook
path = "/workspace/cash_workpaper.xlsx"
workbook = load_workbook(path)
sheet = workbook["<.1> Cash Lead Sheet"]
sheet["B9"], sheet["C9"], sheet["F9"] = "1000", "Cash - operating", 3077758.05
workbook.save(path)
"""
# Base64 keeps the command free of quotes and brackets for both bash and tmux keystrokes.
COMMAND = f"echo {base64.b64encode(WRITE_ANSWER.encode()).decode()} | base64 -d | python3"


def _reply(request: dict) -> dict:
    turns = sum(message.get("role") == "assistant" for message in request.get("messages", []))
    if request.get("tools"):  # FAB's agent: a bash tool call, then the completion signal
        if turns == 0:
            call = {"id": "call-1", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": COMMAND})}}
            return {"role": "assistant", "content": None, "tool_calls": [call]}
        return {"role": "assistant", "content": f"Saved the workpaper.\n{COMPLETION_SIGNAL}"}
    # Terminus-2: one command, then task_complete (it asks to confirm, so it may be sent twice).
    step = ({"analysis": "Fill in the lead sheet.", "plan": "Write the answer.",
             "commands": [{"keystrokes": COMMAND + "\n", "duration": 5}], "task_complete": False}
            if turns == 0 else
            {"analysis": "The workpaper is saved.", "plan": "Done.", "commands": [], "task_complete": True})
    return {"role": "assistant", "content": json.dumps(step)}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        message = _reply(request)
        body = json.dumps({
            "id": "fake", "object": "chat.completion", "created": 0, "model": request.get("model", "fake"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


def serve() -> tuple[ThreadingHTTPServer, str]:
    """Start the server on a free local port; returns it and its OpenAI-style base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"
