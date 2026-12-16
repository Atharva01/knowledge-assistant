"""Run:  uvicorn backend.main:app   (one worker: the models live in this process and Chroma has a single writer)"""
from contextlib import asynccontextmanager
from pathlib import Path

from ag_ui_langgraph import LangGraphAgent
from alembic.config import Config
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from agent.graph import build_agent, open_checkpointer
from alembic import command
from app import settings, tracing
from app.inference import get_llm
from app.retrieve import warm_up
from backend import trace
from backend.auth import secret
from backend.db import SessionLocal
from backend.logs import RequestContext
from backend.logs import configure as configure_logs
from backend.ratelimit import RateLimit
from backend.routes import admin, ask, auth, chat, documents, feedback, metrics, ready, runs, threads


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logs()  # first, so everything that follows logs in the chosen format
    secret()  # fail at startup, not at the first login, when JWT_SECRET is missing
    tracing.setup()  # optional Phoenix export; stops the server here when it is switched on but the extra is missing
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")  # create/upgrade app.db; a no-op when it is current
    documents.mark_interrupted(SessionLocal)  # uploads that were running when the last process stopped
    trace.tidy(SessionLocal, settings.RUN_RETENTION_DAYS)  # likewise for agent runs, and delete the old ones
    warm_up()  # pay the ~15 s model load at startup, not on the first user request
    async with open_checkpointer() as saver:  # SQLite thread memory, open for the life of the server
        # one agent per model the user may pick; they share the thread memory, so a conversation can switch model between questions
        agents = {
            c: LangGraphAgent(name="rag_agent", graph=build_agent(saver, get_llm(c)), emit_raw_events=False, emit_interrupt_outcome=True)
            for c in settings.LLM_CHOICES or (None,)
        }
        app.state.chat_agents = agents
        app.state.chat_agent = next(iter(agents.values()))  # the default: the first choice
        yield


app = FastAPI(title="RAG backend", lifespan=lifespan)


class CapUploadSize:
    """Refuse an oversized POST /documents with 413 before Starlette spools it to disk: from Content-Length, or for a chunked
    request (no header) by counting the body bytes as they arrive. Plain ASGI, because the body must be seen while it streams in."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/documents":
            return await self.app(scope, receive, send)
        limit = settings.MAX_UPLOAD_BYTES + (1 << 20)  # + 1 MB: multipart framing around the file
        refusal = JSONResponse({"detail": f"file is larger than {settings.MAX_UPLOAD_BYTES // (1 << 20)} MB"}, status_code=413)
        if int(Headers(scope=scope).get("content-length") or 0) > limit:
            return await refusal(scope, receive, send)
        seen, refused = 0, False

        async def counted_receive():
            nonlocal seen, refused
            message = await receive()
            if message["type"] == "http.request" and not refused:
                seen += len(message.get("body", b""))
                if seen > limit:
                    await refusal(scope, receive, send)
                    refused = True
            return {"type": "http.disconnect"} if refused else message  # the app sees a dropped client and stops reading

        async def guarded_send(message):
            if not refused:  # whatever the aborted app tries to answer is dropped
                await send(message)

        try:
            await self.app(scope, counted_receive, guarded_send)
        except Exception:
            if not refused:
                raise


app.add_middleware(CapUploadSize)
app.add_middleware(RateLimit)  # before CapUploadSize's body read: a refused request costs no byte of the upload
app.add_middleware(RequestContext)  # added last = outermost: it sees (and logs) every request, including the ones RateLimit and CapUploadSize refuse


app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(documents.router)
app.include_router(ask.router)
app.include_router(chat.router)
app.include_router(threads.router)
app.include_router(runs.router)
app.include_router(feedback.router)
app.include_router(ready.router)
app.include_router(metrics.router)


class RevalidatedFiles(StaticFiles):
    """Without this a browser may keep running an old app.js after a deploy. no-cache = ask each time; unchanged files still answer 304."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", RevalidatedFiles(directory=Path(__file__).with_name("static")), name="static")  # app.css, app.js, markdown.js


@app.get("/", include_in_schema=False)
def index() -> FileResponse:  # the chat page: one static file, talks to /chat; it sends you to /login without a valid token
    return FileResponse(Path(__file__).with_name("static") / "index.html")


@app.get("/login", include_in_schema=False)
def login_page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("static") / "login.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
