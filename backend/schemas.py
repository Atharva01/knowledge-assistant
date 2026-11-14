from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SignupRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)  # the real 8-256 rule is checked (with a readable message) in create_user


class OptionsOut(BaseModel):
    signup: bool  # whether the login page should offer "Create account"
    mode: str = "open"  # "off" | "approval" | "open"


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
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)


class MessageOut(BaseModel):
    role: str  # "user" | "assistant"
    content: str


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
