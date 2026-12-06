"""GET /ready: can this process do its job right now? Unlike /health (the process is alive, always "ok"), it checks what a question
needs: the SQL database, the vector database (Chroma or Qdrant), the embedding model (Ollama, or the hosted provider), and the agent
built at start-up. 200 when all pass, 503 when one fails; each check says only "ok" or "fail" (the reason goes to the log as an exception
class), so a probe learns which dependency is down and nothing more. No login, so a platform health probe can call it."""
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from ollama import Client
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from app import settings
from app.embeddings import get_embeddings
from app.vectorstore import get_vector_store
from backend.db import get_session_factory

router = APIRouter(tags=["health"])
log = logging.getLogger(__name__)


def check_database(factory: sessionmaker) -> None:
    with factory() as db:
        db.execute(text("SELECT 1"))


def check_vectors() -> None:
    get_vector_store().ping()


def check_embeddings() -> None:
    """Ollama: the embedding model must be pulled. A hosted provider: one short request proves the key, the endpoint and access."""
    if settings.EMBED_PROVIDER != "ollama":
        get_embeddings().embed_query("ready")
        return
    models = {m.model for m in Client(timeout=2).list().models}  # Client reads OLLAMA_HOST like the embeddings do
    if settings.EMBED_MODEL not in models and f"{settings.EMBED_MODEL}:latest" not in models:
        raise LookupError("embedding model is not pulled")


def check_agent(request: Request) -> None:
    if getattr(request.app.state, "chat_agent", None) is None:
        raise LookupError("agent is not built")


@router.get("/ready")
def ready(request: Request, factory: sessionmaker = Depends(get_session_factory)) -> JSONResponse:
    checks = {"database": lambda: check_database(factory), "vectors": check_vectors, "embeddings": check_embeddings, "agent": lambda: check_agent(request)}
    results = {}
    for name, check in checks.items():
        try:
            check()
            results[name] = "ok"
        except Exception as exc:  # noqa: BLE001  any failure of a dependency means "not ready"; the class is logged, the message is not
            results[name] = "fail"
            log.warning("readiness check failed", extra={"check": name, "error_type": type(exc).__name__})
    ok = all(v == "ok" for v in results.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "checks": results}, status_code=200 if ok else 503)
