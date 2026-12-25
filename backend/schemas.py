from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SignupRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)  # the real 8-256 rule is checked (with a readable message) in create_user


class OptionsOut(BaseModel):
    signup: bool  # whether the login page should offer "Create account"
    mode: str = "open"  # "off" | "approval" | "open"
    google_client_id: str | None = None  # set when the page should show the Google sign-in button


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=1, max_length=4096)  # the Google ID token (a JWT)
    nonce: str = Field(min_length=1, max_length=200)  # from GET /auth/google/nonce


class NonceOut(BaseModel):
    nonce: str


class TokenOut(BaseModel):
    expires_in: int = 900  # seconds the access token lives

    access_token: str
    token_type: str = "bearer"
    username: str


class AdminUserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    role: str
    status: str


class AdminUserPatch(BaseModel):
    role: Literal["user", "admin"] | None = None
    status: Literal["active", "pending", "disabled"] | None = None


class QuotaOut(BaseModel):
    chats: int | None  # questions left today (None: unlimited)
    uploads: int | None  # uploads left today (None: unlimited)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    username: str
    quota: QuotaOut | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceOut(BaseModel):
    source: str  # file name
    headings: str
    chunk_index: int
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]  # in citation order: [1] in the answer is sources[0]


class DocumentOut(BaseModel):
    doc_hash: str
    source: str
    n_chunks: int


class ThreadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # built straight from the ORM row

    id: str
    title: str
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:  # SQLite drops the timezone on read; we always store UTC
        return v if v.tzinfo else v.replace(tzinfo=UTC)


class MessageOut(BaseModel):
    role: str  # "user" | "assistant" | "question" (the agent stopped to ask: plain text, with answer buttons)
    content: str
    run_id: str | None = None  # the run that wrote an answer: the page flags it with this id
    feedback: str | None = None  # the person's verdict on this answer ("wrong" | "fine" | "good"), if they gave one
    verdict_due_for: str | None = None  # set on the latest answer when it follows a correction and has no verdict yet: the run that was wrong


class PauseOut(BaseModel):
    """A question the agent asked (ask_user) that the person has not answered yet."""
    id: str  # the interrupt id: sent back as `interruptId` in /chat's `resume`
    message: str
    options: list[str]


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    """One upload being ingested in the background; the page polls GET /documents/jobs for these."""
    id: str
    source: str
    state: str  # "queued" | "running" | "done" | "failed"
    stage: str  # "waiting" | "preparing" | "reading" | "embedding" | "done"
    done: int  # units finished in this stage (pages while reading, passages while embedding)
    total: int
    percent: int  # 0-100 over the whole job, never goes backwards
    chunks: int | None = None  # passages stored; None while running or when it was already ingested
    already_ingested: bool = False
    error: str | None = None


def _as_utc(v: datetime) -> datetime:  # SQLite drops the timezone on read; we always store UTC
    return v if v.tzinfo else v.replace(tzinfo=UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class StepOut(BaseModel):
    """One step of an agent run (see backend/trace.py). Holds tool arguments and sizes, never prompts or results."""
    model_config = ConfigDict(from_attributes=True)
    seq: int
    kind: str  # "prefetch" | "llm" | "tool" | "summarize"
    name: str
    status: str  # "ok" | "error" | "cancelled"
    error: str | None
    started_at: UtcDatetime
    duration_ms: int
    input_tokens: int | None
    output_tokens: int | None
    args: str | None
    result_size: int | None
    detail: dict | None


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    user_id: int
    thread_id: str
    request_id: str | None  # the request id in the log lines of the /chat request that started this run
    status: str  # "running" | "ok" | "error" | "cancelled"
    error: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    unsupported_citations: int
    started_at: UtcDatetime
    finished_at: UtcDatetime | None


class RunDetailOut(RunOut):
    citations: list[dict] | None
    steps: list[StepOut]


class RunStatsOut(BaseModel):
    hours: int
    runs: int
    errors: int
    cancelled: int
    p50_ms: int | None  # median run duration; None when no run has finished in the window
    p95_ms: int | None
    input_tokens: int
    output_tokens: int
    runs_with_unsupported_citations: int
    unverified_web_fetches: int  # web_fetch calls whose URL was not written by the person (this_run or unverified)
