from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi.testclient import TestClient

from inference.app import create_app
from inference.client import GatewaySettings, LiveBackend, MockBackend, TryOutcome
from inference.models import DependencyHealth
from inference.resilience import CircuitBreaker, CircuitOpenError

VALID_SKILL = """---
name: procurement-summary
description: Расчёт сводки по реестру закупок с фильтрацией отменённых заявок и пересчётом валют.
---

# Реестр закупок

1. Открой лист «Заявки» и сгруппируй записи по номеру заявки, оставляя последнюю редакцию.
2. Исключи заявки со статусом отмены и внутренние перемещения.
3. Если валюта не указана в вопросе, приведи суммы к рублям по курсу из листа «Курсы».
"""


def _mock_settings(tmp_path: Path, max_concurrent: int = 2) -> GatewaySettings:
    return GatewaySettings(
        mode="mock",
        hub_url="http://127.0.0.1:4790",
        t3_url="http://127.0.0.1:3791",
        b2e_url="http://127.0.0.1:8082",
        b2e_user="researcher",
        b2e_password="",
        b2e_employee_id="100001",
        b2e_config_ref="agent_config_interactive",
        max_concurrent_executors=max_concurrent,
        catalog_cache_ttl_s=10.0,
        state_dir=str(tmp_path),
    )


def test_health_readiness_and_metrics(tmp_path: Path) -> None:
    app = create_app(settings=_mock_settings(tmp_path), backend=MockBackend(latency_s=0.005))
    with TestClient(app) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.json()["ok"] is True

        r = client.get("/readyz")
        assert r.status_code == 200
        body = r.json()
        assert body["ready"] is True
        assert {d["name"] for d in body["dependencies"]} == {
            "skill_hub",
            "t3_server",
            "b2e_assistant",
        }

        m = client.get("/metrics")
        assert m.status_code == 200
        assert "skillfactory_http_requests_total" in m.text


def test_verify_skill_accepts_valid_and_rejects_broken(tmp_path: Path) -> None:
    app = create_app(settings=_mock_settings(tmp_path), backend=MockBackend(latency_s=0.0))
    with TestClient(app) as client:
        ok = client.post("/api/v1/verify-skill", json={"content": VALID_SKILL})
        assert ok.status_code == 200
        data = ok.json()
        assert data["valid"] is True
        assert data["skill_name"] == "procurement-summary"
        assert data["errors"] == []

        bad = client.post("/api/v1/verify-skill", json={"content": "just plain text"})
        assert bad.status_code == 200
        assert bad.json()["valid"] is False
        assert bad.json()["errors"]

        leak = client.post(
            "/api/v1/verify-skill",
            json={
                "content": VALID_SKILL,
                "reference_queries": [
                    "Открой лист Заявки и сгруппируй записи по номеру заявки "
                    "оставляя последнюю редакцию"
                ],
            },
        )
        assert leak.status_code == 200
        assert any("leakage" in w for w in leak.json()["warnings"])


def test_catalog_caching_and_refresh(tmp_path: Path) -> None:
    app = create_app(settings=_mock_settings(tmp_path), backend=MockBackend(latency_s=0.0))
    with TestClient(app) as client:
        first = client.get("/api/v1/catalog")
        assert first.status_code == 200
        assert first.json()["cached"] is False
        assert first.json()["skill_count"] == 2

        second = client.get("/api/v1/catalog")
        assert second.status_code == 200
        assert second.json()["cached"] is True

        refreshed = client.get("/api/v1/catalog?refresh=true")
        assert refreshed.status_code == 200
        assert refreshed.json()["cached"] is False


def test_try_and_async_session_idempotency(tmp_path: Path) -> None:
    app = create_app(settings=_mock_settings(tmp_path), backend=MockBackend(latency_s=0.01))
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/try",
            json={
                "question": "Сколько активных заявок в реестре закупок?",
                "skill_name": "procurement-summary",
                "skill_content": VALID_SKILL,
            },
        )
        assert res.status_code == 200
        assert res.json()["skill_delivered"] is True

        s1 = client.post(
            "/api/v1/sessions",
            json={
                "task_description": "Создать навык для отчёта по закупкам",
                "idempotency_key": "idem-proc-001",
            },
        )
        assert s1.status_code == 202
        job_id = s1.json()["job_id"]

        s2 = client.post(
            "/api/v1/sessions",
            json={
                "task_description": "Создать навык для отчёта по закупкам",
                "idempotency_key": "idem-proc-001",
            },
        )
        assert s2.status_code == 200
        assert s2.json()["job_id"] == job_id

        deadline = time.monotonic() + 2.0
        final = None
        while time.monotonic() < deadline:
            poll = client.get(f"/api/v1/sessions/{job_id}")
            assert poll.status_code == 200
            final = poll.json()
            if final["state"] == "COMPLETED":
                break
            time.sleep(0.02)
        assert final is not None and final["state"] == "COMPLETED"
        assert (tmp_path / "jobs.jsonl").is_file()


def test_circuit_breaker_opens_and_blocks_readyz(tmp_path: Path) -> None:
    class FailingBackend(MockBackend):
        def __init__(self) -> None:
            super().__init__(latency_s=0.0)
            self.circuit = CircuitBreaker(failure_threshold=2, recovery_timeout_s=60.0)

        async def try_skill(self, **_kwargs: object) -> TryOutcome:
            if not self.circuit.allow_request():
                raise CircuitOpenError("open")
            self.circuit.record_failure()
            raise RuntimeError("upstream down")

        async def check_dependencies(self) -> list[DependencyHealth]:
            return [
                DependencyHealth(name="b2e_assistant", ok=True, status_code=200, latency_ms=1.0)
            ]

    app = create_app(settings=_mock_settings(tmp_path), backend=FailingBackend())
    with TestClient(app) as client:
        assert client.post("/api/v1/try", json={"question": "q1"}).status_code == 502
        assert client.post("/api/v1/try", json={"question": "q2"}).status_code == 502
        assert client.post("/api/v1/try", json={"question": "q3"}).status_code == 503
        assert client.get("/readyz").status_code == 503


def test_concurrency_semaphore_bounds_parallel_executors(tmp_path: Path) -> None:
    active = 0
    peak = 0

    class TrackingBackend(MockBackend):
        async def try_skill(self, **kwargs: object) -> TryOutcome:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.03)
                return await super().try_skill(
                    question=str(kwargs["question"]),
                    skill_name=None,
                    skill_content=None,
                    employee_id=None,
                    timeout_s=10.0,
                )
            finally:
                active -= 1

    async def _run() -> None:
        import httpx

        app = create_app(
            settings=_mock_settings(tmp_path, max_concurrent=2), backend=TrackingBackend()
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            resps = await asyncio.gather(
                *[ac.post("/api/v1/try", json={"question": f"q-{i}"}) for i in range(6)]
            )
            assert all(r.status_code == 200 for r in resps)

    asyncio.run(_run())
    assert peak == 2


def test_live_backend_enforces_total_deadline_across_retries(tmp_path: Path) -> None:
    import httpx
    import pytest

    attempts = 0
    seen_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        timeout_cfg = request.extensions.get("timeout", {})
        if isinstance(timeout_cfg, dict) and isinstance(timeout_cfg.get("read"), (int, float)):
            seen_timeouts.append(float(timeout_cfg["read"]))
        raise httpx.ReadTimeout("simulated slow upstream", request=request)

    async def _run() -> None:
        cfg = GatewaySettings(
            mode="live",
            hub_url="http://127.0.0.1:4790",
            t3_url="http://127.0.0.1:3791",
            b2e_url="http://127.0.0.1:8082",
            b2e_user="researcher",
            b2e_password="",
            b2e_employee_id="100001",
            b2e_config_ref="default",
            max_concurrent_executors=2,
            catalog_cache_ttl_s=10.0,
            state_dir=str(tmp_path),
            max_retries=2,
            retry_base_delay_s=0.05,
        )
        backend = LiveBackend(cfg)
        await backend._client.aclose()
        backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            t0 = time.monotonic()
            with pytest.raises(httpx.TimeoutException):
                await backend.try_skill(
                    question="test",
                    skill_name=None,
                    skill_content=None,
                    employee_id=None,
                    timeout_s=0.12,
                )
            elapsed = time.monotonic() - t0
            assert elapsed < 0.25
        finally:
            await backend.close()

    asyncio.run(_run())
    assert attempts <= 2
    assert seen_timeouts and all(t <= 0.12 + 1e-6 for t in seen_timeouts)
