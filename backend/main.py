"""Run:  uvicorn backend.main:app   (one worker: the models live in this process and Chroma has a single writer)"""
from contextlib import asynccontextmanager
from pathlib import Path

from ag_ui_langgraph import LangGraphAgent
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from alembic import command
from alembic.config import Config

from agent.graph import build_agent, open_checkpointer
from app import settings
from app.retrieve import retrieve
from backend.auth import secret
from backend.routes import ask, auth, chat, documents, threads


@asynccontextmanager
async def lifespan(app: FastAPI):
    secret()  # fail at startup, not at the first login, when JWT_SECRET is missing
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")  # create/upgrade app.db; a no-op when it is current
    retrieve("warm-up")  # pay the ~15 s model load at startup, not on the first user request
    async with open_checkpointer() as saver:  # SQLite thread memory, open for the life of the server
        app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=build_agent(saver), emit_raw_events=False)
        yield


app = FastAPI(title="RAG backend", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(ask.router)
app.include_router(chat.router)
app.include_router(threads.router)


app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")  # app.css, app.js, markdown.js


@app.get("/", include_in_schema=False)
def index() -> FileResponse:  # the chat page: one static file, talks to /chat; it sends you to /login without a valid token
    return FileResponse(Path(__file__).with_name("static") / "index.html")


@app.get("/login", include_in_schema=False)
def login_page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("static") / "login.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
