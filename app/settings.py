import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # settings below may come from .env; does not override a variable already set in the shell
DATA = Path(os.environ.get("DATA_DIR") or ROOT)  # everything that must survive a restart lives here; a container mounts a volume and sets DATA_DIR=/data

# embeddings: "ollama" (local nomic-embed-text), "sarvam" (hosted EmbeddingGemma 2, OpenAI-compatible) or "voyage" or "nvidia" (testing only)
EMBED_PROVIDER = (os.environ.get("EMBED_PROVIDER") or "ollama").strip().lower()
if EMBED_PROVIDER not in {"ollama", "sarvam", "voyage", "nvidia"}:  # a typo must stop the server, not quietly pick a provider
    raise ValueError(f"EMBED_PROVIDER must be 'ollama', 'sarvam', 'voyage' or 'nvidia', not {EMBED_PROVIDER!r}")
_DEFAULT_EMBED_MODEL = {"sarvam": "embeddinggemma-2", "voyage": "voyage-4-lite", "ollama": "nomic-embed-text:v1.5", "nvidia": "nvidia/nemotron-3.5-embed-1b"}
EMBED_MODEL = (os.environ.get("EMBED_MODEL") or _DEFAULT_EMBED_MODEL[EMBED_PROVIDER]).strip()
EMBED_NUM_CTX = 2048  # Ollama only: a CHUNK_SIZE chunk (~400 tokens) + prefix stays well under it
EMBED_DIM = int(os.environ.get("EMBED_DIM") or {"voyage": 1024, "nvidia": 2048}.get(EMBED_PROVIDER, 768))  # vector width
if EMBED_PROVIDER == "sarvam" and EMBED_DIM != 768:  # embeddinggemma-2 has no `dimensions` parameter: any other width is impossible
    raise ValueError("embeddinggemma-2 always returns 768 dimensions; EMBED_DIM must be 768")
SARVAM_BASE_URL = (os.environ.get("SARVAM_BASE_URL") or "https://api.sarvam.ai/v2").strip()  # the SDK appends /embeddings


def sarvam_api_key() -> str:
    """Asked for when a Sarvam provider is built, not at import, so Ollama/DeepSeek installs never need the key."""
    key = os.environ.get("SARVAM_API_KEY", "")
    if not key:
        raise RuntimeError("SARVAM_API_KEY must be set in .env (or the environment) when a Sarvam provider is selected")
    return key

# chunking / ingest (values measured in RETRIEVAL_EXPERIMENTS.md, Experiment 3)
CHUNK_SIZE = 1500  # characters
CHUNK_OVERLAP = 150
MIN_CHUNK = 350  # characters; smaller chunks are merged into the previous one (orphans like 'Measured latency.')
BATCH_SIZE = 32
CHUNKER = (os.environ.get("CHUNKER") or "python").strip().lower()  # "rust": the rust/chunker crate, same chunks (see tests/test_chunker_rust.py)
if CHUNKER not in {"python", "rust"}:  # a typo must stop the server, not quietly pick a chunker
    raise ValueError(f"CHUNKER must be 'python' or 'rust', not {CHUNKER!r}")

# retrieval (measured in RETRIEVAL_EXPERIMENTS.md, Experiments 2 and 4)
# reranker: "local" (a cross-encoder on this machine, needs torch), "voyage" (hosted, Voyage AI) or "none" (keep the dense order)
RERANK_PROVIDER = (os.environ.get("RERANK_PROVIDER") or "local").strip().lower()
if RERANK_PROVIDER not in {"local", "voyage", "nvidia", "none"}:  # a typo must stop the server, not quietly pick a reranker
    raise ValueError(f"RERANK_PROVIDER must be 'local', 'voyage', 'nvidia' or 'none', not {RERANK_PROVIDER!r}")
RERANK_MODEL = (os.environ.get("RERANK_MODEL") or (
    # local: CPU profile; MiniLM-L6-v2 costs ~9x the latency for ~0.04 MRR
    {"voyage": "rerank-2.5-lite", "nvidia": "nvidia/nemotron-3.5-rerank-8b"}.get(RERANK_PROVIDER, "cross-encoder/ms-marco-TinyBERT-L2-v2")
)).strip()
RERANK_TIMEOUT_SECONDS = float(os.environ.get("RERANK_TIMEOUT_SECONDS") or (30 if RERANK_PROVIDER == "nvidia" else 5))  # slower keeps the dense order


def nvidia_api_key() -> str:
    """NVIDIA NIM free endpoints are for testing and evaluation only: the API Trial Terms forbid production use (1.4) and
    sending personal or confidential data (2.6). Do not select an nvidia provider on a public deployment."""
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY must be set in .env (or the environment) when an nvidia provider is selected")
    return key


def voyage_api_key() -> str:
    """Asked for when a Voyage client is built, not at import, so installs without Voyage never need the key."""
    key = os.environ.get("VOYAGE_API_KEY", "")
    if not key:
        raise RuntimeError("VOYAGE_API_KEY must be set in .env (or the environment) when RERANK_PROVIDER or EMBED_PROVIDER is voyage")
    return key


CANDIDATES = 30  # candidates handed to the reranker
HYBRID_SEARCH = (os.environ.get("HYBRID_SEARCH") or "true").strip().lower() in {"1", "true", "yes"}  # BM25 + dense, fused by rank (RRF), then reranked
TOP_K = 5  # chunks returned

# storage
RAW_DIR = DATA / "docs" / "raw"  # every ingested PDF is kept here: the source of truth
MARKDOWN_DIR = DATA / "docs" / "processed"  # cleaned Docling markdown, one <pdf name>.md per document (read by the agent's tools)
CHROMA_PATH = str(DATA / "chroma_db")  # absolute, so it doesn't depend on the working directory
COLLECTION = (os.environ.get("COLLECTION_PREFIX") or "docs").strip()  # set it apart when two deployments share one Qdrant cluster: collections are per user id

# vector database: "chroma" (local folder, one writer) or "qdrant" (a server over plain REST/HTTP, see docs/designs/qdrant-implementation-plan.md)
VECTOR_BACKEND = (os.environ.get("VECTOR_BACKEND") or "chroma").strip().lower()
if VECTOR_BACKEND not in {"chroma", "qdrant"}:  # a typo must stop the server, not quietly pick a database
    raise ValueError(f"VECTOR_BACKEND must be 'chroma' or 'qdrant', not {VECTOR_BACKEND!r}")
QDRANT_URL = (os.environ.get("QDRANT_URL") or "").strip()  # e.g. http://qdrant:6333; empty = a private in-memory database, for tests only
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY") or ""  # sent in the api-key header; the server needs the same value
if VECTOR_BACKEND == "qdrant" and QDRANT_URL and not QDRANT_API_KEY:  # an open database must stop the server, not run quietly
    raise ValueError("QDRANT_API_KEY must be set when VECTOR_BACKEND is 'qdrant' and QDRANT_URL points at a server")

# PDF -> markdown engine: "docling-rs" (Rust port, the default, about 5x faster warm, see rust/README.md) or "docling" (Python, needs the local extra).
# docling-rs needs a one-time `python -m app.fetch_rust_models`. Unset or empty means "docling-rs".
PDF_ENGINE = (os.environ.get("PDF_ENGINE") or "docling-rs").strip().lower()
if PDF_ENGINE not in {"docling", "docling-rs"}:  # a typo must stop the server, not quietly pick an engine
    raise ValueError(f"PDF_ENGINE must be 'docling' or 'docling-rs', not {PDF_ENGINE!r}")

LOG_FORMAT = (os.environ.get("LOG_FORMAT") or "json").strip().lower()  # "json" (one object per line) or "text" (readable console)
if LOG_FORMAT not in {"json", "text"}:
    raise ValueError(f"LOG_FORMAT must be 'json' or 'text', not {LOG_FORMAT!r}")
LOG_LEVEL = (os.environ.get("LOG_LEVEL") or "INFO").strip().upper()
if LOG_LEVEL not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
    raise ValueError(f"LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, not {LOG_LEVEL!r}")

# agent tools
TOOL_MAX_K = 8  # most passages one tool call may return
TOOL_MAX_WINDOW = 3  # most neighbouring passages read on each side of a hit
TOOL_RESULT_CHARS = 8000  # hard cap on one tool result, so a single call cannot flood the context
TOOL_MAX_MATCHES = 20  # most matching lines grep_document returns
TOOL_LINE_CHARS = 300  # longest matching line shown by grep_document
WEB_TIMEOUT = 10.0  # seconds per web_fetch request
WEB_MAX_BYTES = 1_000_000  # most bytes read from one web page

# generation: "deepseek" (DEEPSEEK_API_KEY) or "sarvam" (SARVAM_API_KEY, the sarvamai SDK over /v1)
LLM_PROVIDER = (os.environ.get("LLM_PROVIDER") or "deepseek").strip().lower()
if LLM_PROVIDER not in {"deepseek", "sarvam", "nvidia"}:  # a typo must stop the server, not quietly pick a model
    raise ValueError(f"LLM_PROVIDER must be 'deepseek', 'sarvam' or 'nvidia', not {LLM_PROVIDER!r}")
_DEFAULT_LLM_MODEL = {"sarvam": "sarvam-105b", "nvidia": "nvidia/nemotron-3-ultra-550b-a55b", "deepseek": "deepseek-v4-flash"}
LLM_MODEL = (os.environ.get("LLM_MODEL") or _DEFAULT_LLM_MODEL[LLM_PROVIDER]).strip()
# Models a user may pick in the chat, "provider:model" separated by commas; the first is the default. Empty: only LLM_PROVIDER's model, no picker.
LLM_CHOICES = tuple(c.strip() for c in (os.environ.get("LLM_CHOICES") or "").split(",") if c.strip())
for _choice in LLM_CHOICES:
    _provider, _, _model = _choice.partition(":")
    if _provider not in {"deepseek", "sarvam", "nvidia"} or not _model:
        raise ValueError(f"LLM_CHOICES entries must be provider:model with provider deepseek, sarvam or nvidia, not {_choice!r}")
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 2048  # the model spends part of this on hidden reasoning tokens

AGENT_TOOL_CALLS = 4  # most tool calls the agent may make for one question; later calls get an error message and it must answer
AGENT_SUMMARIZE_TOKENS = 30000  # conversation size that triggers summarising old turns (one tool-heavy turn alone is ~8k, so 8000 summarised almost every turn)
AGENT_KEEP_MESSAGES = 8  # newest messages kept verbatim when summarising
AGENT_SUBAGENTS = (os.environ.get("AGENT_SUBAGENTS") or "false").strip().lower() in {"1", "true", "yes"}  # read_paper tool; off unless set to true
AGENT_SUBAGENT_CALLS = int(os.environ.get("AGENT_SUBAGENT_CALLS") or 6)  # most reader sub-agents the lead agent may start for one question
AGENT_SUBAGENT_TOOL_CALLS = int(os.environ.get("AGENT_SUBAGENT_TOOL_CALLS") or 4)  # most tool calls one reader sub-agent may make
SUBAGENT_MAX_CHARS = int(os.environ.get("SUBAGENT_MAX_CHARS") or 2500)  # a reader's answer is cut to this many characters before the lead sees it
HITL_READER_LIMIT = int(os.environ.get("HITL_READER_LIMIT") or 3)  # most read_paper sub-agents that start without the person approving the list; not used yet
CHECKPOINT_DB = str(DATA / "agent_state.db")  # SQLite file with the conversation messages (owned by LangGraph, not by Alembic)

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB") or 50) * 1024 * 1024  # largest PDF one upload may carry, then 413

QUOTA_CHATS_PER_DAY = int(os.environ.get("QUOTA_CHATS_PER_DAY") or 200)  # questions one user may ask per UTC day, then 429; 0 = unlimited
QUOTA_UPLOADS_PER_DAY = int(os.environ.get("QUOTA_UPLOADS_PER_DAY") or 30)  # PDFs one user may upload per UTC day, then 429; 0 = unlimited

# request rate limiting (backend/ratelimit.py): requests per minute per client address, before any route runs; 0 = unlimited.
# "default" must stay generous: the chat page polls /documents/jobs about once a second while an upload is running.
RATE_LIMIT_ENABLED = (os.environ.get("RATE_LIMIT_ENABLED") or "true").strip().lower() in {"1", "true", "yes"}
RATE_LIMIT_PER_MINUTE = {
    "auth": int(os.environ.get("RATE_LIMIT_AUTH_PER_MINUTE") or 20),
    "chat": int(os.environ.get("RATE_LIMIT_CHAT_PER_MINUTE") or 20),
    "upload": int(os.environ.get("RATE_LIMIT_UPLOAD_PER_MINUTE") or 10),
    "default": int(os.environ.get("RATE_LIMIT_DEFAULT_PER_MINUTE") or 300),
}

# e.g. http://localhost:6006: send agent spans to a Phoenix trace UI (app/tracing.py); empty = off
PHOENIX_COLLECTOR_ENDPOINT = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT") or ""
PHOENIX_PROJECT = os.environ.get("PHOENIX_PROJECT") or "rag-one-shot"  # the project the spans are filed under in Phoenix
RUN_RETENTION_DAYS =int(os.environ.get("RUN_RETENTION_DAYS") or 30)  # agent run traces older than this are deleted at start-up; 0 = keep them all

MAX_PENDING =int(os.environ.get("MAX_PENDING") or 50)  # accounts waiting for approval at once (REGISTRATION_MODE=approval), then sign-up answers 503

MAX_USERS = int(os.environ.get("MAX_USERS") or 0)  # most non-admin accounts that may exist (any status); sign-up answers 403 beyond it; 0 = no cap
GOOGLE_CLIENT_ID = (os.environ.get("GOOGLE_CLIENT_ID") or "").strip()  # public OAuth client id of the Google sign-in button; empty = Google sign-in is off

AUTH_ATTEMPTS = 10  # logins plus sign-ups one IP address may try per window, then 429
AUTH_WINDOW_SECONDS = 300
# life of the JWT the page sends; the signing secret comes from the JWT_SECRET environment variable
ACCESS_TOKEN_MINUTES = int(os.environ.get("ACCESS_TOKEN_MINUTES") or 15)
REFRESH_TOKEN_DAYS = int(os.environ.get("REFRESH_TOKEN_DAYS") or 14)  # how long a login lasts without the person coming back
REFRESH_REUSE_LEEWAY_SECONDS = 20  # a refresh token used this recently and presented again is a second tab, not theft: refused, family kept
LOCKOUT_USER_FAILURES = 5  # wrong passwords for one username from one address within LOCKOUT_MINUTES, then 429 (even for the right password)
LOCKOUT_IP_FAILURES = 20  # wrong passwords from one address within LOCKOUT_MINUTES, then 429
LOCKOUT_MINUTES = 15

DB_URL = f"sqlite:///{DATA / 'app.db'}"  # our own tables (threads, documents); schema changes go through Alembic
