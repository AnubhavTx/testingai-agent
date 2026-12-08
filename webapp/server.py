"""Minimal web frontend + API for the Chinook support agent (http://localhost:2024).

Every chat turn runs through the LangChain agent with LangSmith tracing enabled
(LANGSMITH_* from .env), so each query's trace lands in the configured project.

Run:  .venv\\Scripts\\python.exe -m webapp.server
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from chinook_agent.config import load_env

load_env()
os.environ.setdefault("LANGSMITH_TRACING", "true")

import anyio  # noqa: E402
import uvicorn  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from chinook_agent.agent import build_agent  # noqa: E402

STATIC = Path(__file__).parent / "static"
PORT = 2024
agent = build_agent(checkpointer=InMemorySaver())


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _run(payload: object, thread_id: str, customer_id: int) -> dict:
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": "chinook-web-query",
        "tags": ["web-frontend"],
        "metadata": {"customer_id": customer_id, "thread_id": thread_id},
    }
    result = agent.invoke(payload, config, context={"customer_id": customer_id})
    interrupts = result.get("__interrupt__")
    if interrupts:
        reqs = interrupts[0].value.get("action_requests", [])
        return {
            "thread_id": thread_id,
            "interrupt": [
                {"name": r.get("name"), "args": r.get("args"), "description": r.get("description")}
                for r in reqs
            ],
        }
    reply = ""
    for m in reversed(result["messages"]):
        if isinstance(m, AIMessage) and _text(m.content).strip():
            reply = _text(m.content)
            break
    return {"thread_id": thread_id, "reply": reply}


async def index(_: Request) -> FileResponse:
    return FileResponse(STATIC / "index.html")


async def chat(request: Request) -> JSONResponse:
    body = await request.json()
    thread_id = body.get("thread_id") or str(uuid.uuid4())
    try:
        customer_id = int(body.get("customer_id", 23))
        decision = body.get("decision")  # "approve" | "reject" when resuming a HITL pause
        if decision in ("approve", "reject"):
            payload: object = Command(resume={"decisions": [{"type": decision}]})
        else:
            message = (body.get("message") or "").strip()
            if not message:
                return JSONResponse({"error": "Empty message"}, status_code=400)
            payload = {"messages": [{"role": "user", "content": message}]}
        data = await anyio.to_thread.run_sync(_run, payload, thread_id, customer_id)
        return JSONResponse(data)
    except Exception as e:  # surface errors to the UI
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


app = Starlette(routes=[Route("/", index), Route("/api/chat", chat, methods=["POST"])])

if __name__ == "__main__":
    # 0.0.0.0 so the app is reachable from other machines (e.g. http://192.168.3.90:2024).
    # Set WEBAPP_HOST=127.0.0.1 to restrict it to this machine.
    uvicorn.run(app, host=os.environ.get("WEBAPP_HOST", "0.0.0.0"), port=PORT)
