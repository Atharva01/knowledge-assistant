from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SignupRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)  # the real 8-256 rule is checked (with a readable message) in create_user
    code: str = Field(default="", max_length=256)


class OptionsOut(BaseModel):
    signup: bool  # whether the login page should offer "Create account"


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    username: str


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


class IngestResponse(BaseModel):
    doc_hash: str
    source: str
    status: str  # "ingested" | "already_ingested"
    chunks: int | None = None  # None when it was already ingested
