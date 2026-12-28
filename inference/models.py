from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SessionOutcome = Literal["CREATE", "EXTEND", "REUSE", "BLOCKED", "not_ready"]
JobState = Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED", "EXPIRED"]
CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]
InferenceMode = Literal["live", "mock"]


class SkillVerifyRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=65536)
    reference_queries: list[str] = Field(default_factory=list, max_length=200)
    max_tokens: int = Field(default=6000, ge=200, le=32000)


class SkillVerifyResponse(BaseModel):
    valid: bool
    skill_name: str | None = None
    description: str | None = None
    char_count: int
    estimated_tokens: int
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TrySkillRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    skill_name: str | None = Field(default=None, max_length=128)
    skill_content: str | None = Field(default=None, max_length=65536)
    employee_id: str | None = Field(default=None, pattern=r"^\d{1,16}$")
    timeout_s: float = Field(default=120.0, ge=2.0, le=180.0)


class TrySkillResponse(BaseModel):
    session_id: str
    answer: str
    latency_ms: float
    mode: InferenceMode
    skill_delivered: bool


class SessionCreateRequest(BaseModel):
    task_description: str = Field(..., min_length=5, max_length=8000)
    question: str | None = Field(default=None, max_length=8000)
    skill_name: str | None = Field(default=None, max_length=128)
    skill_content: str | None = Field(default=None, max_length=65536)
    employee_id: str | None = Field(default=None, pattern=r"^\d{1,16}$")
    idempotency_key: str | None = Field(default=None, min_length=4, max_length=128)
    ttl_s: int = Field(default=3600, ge=30, le=14400)


class SessionStatusResponse(BaseModel):
    job_id: str
    state: JobState
    created_at: str
    updated_at: str
    expires_at: str
    outcome: SessionOutcome | None = None
    answer: str | None = None
    error: str | None = None
    latency_ms: float | None = None
    idempotency_key: str | None = None


class DependencyHealth(BaseModel):
    name: str
    ok: bool
    status_code: int | None = None
    latency_ms: float
    detail: str | None = None


class HealthResponse(BaseModel):
    ok: bool
    mode: InferenceMode
    uptime_s: float


class ReadinessResponse(BaseModel):
    ready: bool
    mode: InferenceMode
    circuit_state: CircuitState
    max_concurrent_executors: int
    in_flight_executors: int
    dependencies: list[DependencyHealth]


class CatalogItem(BaseModel):
    name: str
    domain: str | None = None
    description: str | None = None


class CatalogSummaryResponse(BaseModel):
    mode: InferenceMode
    cached: bool
    skill_count: int
    skills: list[CatalogItem]
    hub_ok: bool


class RouteMetrics(BaseModel):
    requests: int
    errors: int
    p50_ms: float
    p95_ms: float
    p99_ms: float


class MetricsSnapshot(BaseModel):
    uptime_s: float
    mode: InferenceMode
    circuit_state: CircuitState
    in_flight_executors: int
    max_concurrent_executors: int
    queued_jobs: int
    routes: dict[str, RouteMetrics]
