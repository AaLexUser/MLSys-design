from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response, status
from fastapi.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from inference.client import GatewaySettings, LiveBackend, MockBackend, SkillFactoryBackend
from inference.models import (
    CatalogItem,
    CatalogSummaryResponse,
    HealthResponse,
    MetricsSnapshot,
    ReadinessResponse,
    SessionCreateRequest,
    SessionStatusResponse,
    SkillVerifyRequest,
    SkillVerifyResponse,
    TrySkillRequest,
    TrySkillResponse,
)
from inference.resilience import CircuitOpenError, MetricsRegistry, validate_skill_markdown


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(UTC)).isoformat()


class _CatalogCache:
    def __init__(self, ttl_s: float) -> None:
        self.ttl_s = ttl_s
        self.expires_at = 0.0
        self.items: list[CatalogItem] = []
        self.hub_ok = False
        self.cached_json: bytes | None = None
        self.lock = asyncio.Lock()

    def get_fresh_bytes(self) -> bytes | None:
        if self.cached_json is not None and time.monotonic() < self.expires_at:
            return self.cached_json
        return None

    def get_stale_bytes(self) -> bytes | None:
        return self.cached_json

    def set(self, mode: str, items: list[CatalogItem], hub_ok: bool) -> bytes:
        self.items = items
        self.hub_ok = hub_ok
        self.expires_at = time.monotonic() + self.ttl_s
        cached_model = CatalogSummaryResponse(
            mode=mode,  # type: ignore[arg-type]
            cached=True,
            skill_count=len(items),
            skills=items,
            hub_ok=hub_ok,
        )
        self.cached_json = cached_model.model_dump_json().encode("utf-8")
        fresh_model = cached_model.model_copy(update={"cached": False})
        return fresh_model.model_dump_json().encode("utf-8")


class _MetricsMiddleware:
    """Zero-allocation pure ASGI middleware for route latency and status tracking."""

    def __init__(self, app: ASGIApp, metrics: MetricsRegistry) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        status_code = 500

        async def _send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            route_obj = scope.get("route")
            route_path = getattr(route_obj, "path", scope.get("path", "/"))
            method = scope.get("method", "GET")
            self.metrics.observe(f"{method} {route_path}", elapsed_ms, status_code)


class _JobStore:
    """In-memory async session state with idempotency index, TTL, and optional JSONL log."""

    def __init__(self, state_dir: str) -> None:
        self._jobs: dict[str, SessionStatusResponse] = {}
        self._idem: dict[str, str] = {}
        self._log_path: Path | None = None
        if state_dir:
            p = Path(state_dir)
            p.mkdir(parents=True, exist_ok=True)
            self._log_path = p / "jobs.jsonl"

    def by_idempotency(self, key: str) -> SessionStatusResponse | None:
        jid = self._idem.get(key)
        return self.get(jid) if jid else None

    def get(self, job_id: str) -> SessionStatusResponse | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.state in ("QUEUED", "RUNNING") and datetime.now(UTC) > datetime.fromisoformat(
            job.expires_at
        ):
            job = job.model_copy(
                update={
                    "state": "EXPIRED",
                    "updated_at": _utc_iso(),
                    "error": "Job TTL exceeded before completion",
                }
            )
            self._jobs[job_id] = job
            self._append(job)
        return job

    def put(self, job: SessionStatusResponse) -> None:
        self._jobs[job.job_id] = job
        if job.idempotency_key:
            self._idem[job.idempotency_key] = job.job_id
        self._append(job)

    def queued_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.state == "QUEUED")

    def _append(self, job: SessionStatusResponse) -> None:
        if self._log_path is None:
            return
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(job.model_dump(), ensure_ascii=False) + "\n")


def create_app(
    *,
    settings: GatewaySettings | None = None,
    backend: SkillFactoryBackend | None = None,
) -> FastAPI:
    cfg = settings or GatewaySettings.from_env()
    active_backend: SkillFactoryBackend = backend or (
        MockBackend() if cfg.mode == "mock" else LiveBackend(cfg)
    )
    metrics = MetricsRegistry()
    cache = _CatalogCache(cfg.catalog_cache_ttl_s)
    jobs = _JobStore(cfg.state_dir)
    semaphore = asyncio.Semaphore(cfg.max_concurrent_executors)
    in_flight = 0
    bg_tasks: set[asyncio.Task[Any]] = set()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        for task in list(bg_tasks):
            task.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        await active_backend.close()

    app = FastAPI(
        title="SkillFactory Inference Gateway",
        version="1.0.0",
        description="HTTP gateway for isolated SkillFactory inference and skill validation.",
        lifespan=lifespan,
    )
    app.add_middleware(_MetricsMiddleware, metrics=metrics)

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(ok=True, mode=active_backend.mode, uptime_s=metrics.uptime_s)

    @app.get("/readyz", response_model=ReadinessResponse)
    async def readyz(response: Response) -> ReadinessResponse:
        deps = await active_backend.check_dependencies()
        cstate = active_backend.circuit.state
        ready = all(d.ok for d in deps) and cstate != "OPEN"
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(
            ready=ready,
            mode=active_backend.mode,
            circuit_state=cstate,
            max_concurrent_executors=cfg.max_concurrent_executors,
            in_flight_executors=in_flight,
            dependencies=deps,
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> str:
        return metrics.render_prometheus(
            circuit_state=active_backend.circuit.state,
            in_flight=in_flight,
            max_concurrent=cfg.max_concurrent_executors,
            queued_jobs=jobs.queued_count(),
        )

    @app.get("/api/v1/metrics", response_model=MetricsSnapshot)
    async def json_metrics() -> MetricsSnapshot:
        return MetricsSnapshot(
            uptime_s=metrics.uptime_s,
            mode=active_backend.mode,
            circuit_state=active_backend.circuit.state,
            in_flight_executors=in_flight,
            max_concurrent_executors=cfg.max_concurrent_executors,
            queued_jobs=jobs.queued_count(),
            routes=metrics.snapshot_routes(),
        )

    refresh_task: asyncio.Task[Any] | None = None

    async def _refresh_catalog_bg() -> None:
        nonlocal refresh_task
        try:
            async with cache.lock:
                if cache.get_fresh_bytes() is not None:
                    return
                items, hub_ok = await active_backend.list_catalog()
                cache.set(active_backend.mode, items, hub_ok)
        except Exception:
            pass
        finally:
            refresh_task = None

    @app.get("/api/v1/catalog", response_model=CatalogSummaryResponse)
    async def get_catalog(refresh: bool = False) -> Response:
        nonlocal refresh_task
        if not refresh:
            if (fresh := cache.get_fresh_bytes()) is not None:
                return Response(content=fresh, media_type="application/json")
            if (stale := cache.get_stale_bytes()) is not None:
                if refresh_task is None or refresh_task.done():
                    refresh_task = asyncio.create_task(_refresh_catalog_bg())
                    bg_tasks.add(refresh_task)
                    refresh_task.add_done_callback(bg_tasks.discard)
                return Response(content=stale, media_type="application/json")

        async with cache.lock:
            if not refresh and (fresh := cache.get_fresh_bytes()) is not None:
                return Response(content=fresh, media_type="application/json")
            try:
                items, hub_ok = await active_backend.list_catalog()
                fresh_bytes = cache.set(active_backend.mode, items, hub_ok)
                return Response(content=fresh_bytes, media_type="application/json")
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Catalog upstream failed: {exc}",
                ) from exc

    @app.post("/api/v1/verify-skill", response_model=SkillVerifyResponse)
    async def verify_skill(req: SkillVerifyRequest) -> SkillVerifyResponse:
        return validate_skill_markdown(
            req.content,
            reference_queries=req.reference_queries,
            max_tokens=req.max_tokens,
        )

    @app.post("/api/v1/try", response_model=TrySkillResponse)
    async def try_skill(req: TrySkillRequest) -> TrySkillResponse:
        nonlocal in_flight
        if req.skill_content is not None:
            check = validate_skill_markdown(req.skill_content)
            if not check.valid:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={"message": "Invalid SKILL.md draft", "errors": check.errors},
                )
        try:
            async with semaphore:
                in_flight += 1
                try:
                    out = await active_backend.try_skill(
                        question=req.question,
                        skill_name=req.skill_name,
                        skill_content=req.skill_content,
                        employee_id=req.employee_id,
                        timeout_s=req.timeout_s,
                    )
                finally:
                    in_flight -= 1
        except CircuitOpenError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Assistant timed out after {req.timeout_s}s",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Assistant execution failed: {exc}",
            ) from exc

        return TrySkillResponse(
            session_id=out.session_id,
            answer=out.answer,
            latency_ms=out.latency_ms,
            mode=active_backend.mode,
            skill_delivered=out.skill_delivered,
        )

    async def _run_job(job_id: str, req: SessionCreateRequest) -> None:
        nonlocal in_flight
        cur = jobs.get(job_id)
        if cur is None or cur.state == "EXPIRED":
            return
        async with semaphore:
            cur = jobs.get(job_id)
            if cur is None or cur.state == "EXPIRED":
                return
            running = cur.model_copy(update={"state": "RUNNING", "updated_at": _utc_iso()})
            jobs.put(running)
            in_flight += 1
            try:
                prompt = req.question or req.task_description
                out = await active_backend.try_skill(
                    question=prompt,
                    skill_name=req.skill_name,
                    skill_content=req.skill_content,
                    employee_id=req.employee_id,
                    timeout_s=min(180.0, float(req.ttl_s)),
                )
                done = running.model_copy(
                    update={
                        "state": "COMPLETED",
                        "updated_at": _utc_iso(),
                        "outcome": "EXTEND" if req.skill_content else "CREATE",
                        "answer": out.answer,
                        "latency_ms": out.latency_ms,
                    }
                )
                jobs.put(done)
            except Exception as exc:
                failed = running.model_copy(
                    update={
                        "state": "FAILED",
                        "updated_at": _utc_iso(),
                        "outcome": "not_ready",
                        "error": str(exc)[:300],
                    }
                )
                jobs.put(failed)
            finally:
                in_flight -= 1

    @app.post(
        "/api/v1/sessions",
        response_model=SessionStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_session(
        req: SessionCreateRequest, response: Response
    ) -> SessionStatusResponse:
        if req.idempotency_key:
            existing = jobs.by_idempotency(req.idempotency_key)
            if existing is not None:
                response.status_code = status.HTTP_200_OK
                return existing

        now = datetime.now(UTC)
        job = SessionStatusResponse(
            job_id=f"sfj-{uuid.uuid4().hex[:12]}",
            state="QUEUED",
            created_at=_utc_iso(now),
            updated_at=_utc_iso(now),
            expires_at=_utc_iso(now + timedelta(seconds=req.ttl_s)),
            idempotency_key=req.idempotency_key,
        )
        jobs.put(job)
        task = asyncio.create_task(_run_job(job.job_id, req))
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return job

    @app.get("/api/v1/sessions/{job_id}", response_model=SessionStatusResponse)
    async def get_session(job_id: str) -> SessionStatusResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job

    return app


app = create_app()
