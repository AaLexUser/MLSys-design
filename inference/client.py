from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import yaml

from inference.models import CatalogItem, DependencyHealth, InferenceMode
from inference.resilience import CircuitBreaker, CircuitOpenError

_ANSWER_FENCE_RE = re.compile(r"\n*```answer\n[\s\S]*?```\s*$")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


def _to_b2e_native_skill(skill_name: str | None, skill_content: str) -> tuple[str, str]:
    raw_slug = (skill_name or "draft-skill").strip().strip("/")
    fm: dict[str, Any] = {}
    body = skill_content.strip()
    if m := _FRONTMATTER_RE.match(skill_content):
        parsed = yaml.safe_load(m.group(1))
        if isinstance(parsed, dict):
            fm = parsed
        body = m.group(2).strip()
    name = str(fm.get("name") or raw_slug).strip()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-") or "draft-skill"
    title = str(fm.get("title") or slug).strip()
    domain = str(fm.get("domain") or "general").strip()
    description = str(fm.get("description") or f"Skill {slug}").strip()
    native_md = (
        f"---\n"
        f"name: {json.dumps(slug, ensure_ascii=False)}\n"
        f"title: {json.dumps(title, ensure_ascii=False)}\n"
        f"kind: reference\n"
        f"domain: {json.dumps(domain, ensure_ascii=False)}\n"
        f"description: {json.dumps(description, ensure_ascii=False)}\n"
        f"---\n"
        f"{body}\n"
    )
    return f"{slug}.md", native_md


@dataclass(frozen=True)
class GatewaySettings:
    mode: InferenceMode
    hub_url: str
    t3_url: str
    b2e_url: str
    b2e_user: str
    b2e_password: str
    b2e_employee_id: str
    b2e_config_ref: str
    max_concurrent_executors: int
    catalog_cache_ttl_s: float
    state_dir: str
    circuit_failure_threshold: int = 5
    circuit_recovery_s: float = 30.0
    max_retries: int = 2
    retry_base_delay_s: float = 0.5

    @classmethod
    def from_env(cls) -> GatewaySettings:
        raw_mode = os.environ.get("SKILLFACTORY_INFERENCE_MODE", "live").strip().lower()
        mode: InferenceMode = "mock" if raw_mode == "mock" else "live"
        return cls(
            mode=mode,
            hub_url=os.environ.get("SKILL_HUB_URL", "http://127.0.0.1:4790").rstrip("/"),
            t3_url=os.environ.get("SKILLFACTORY_T3_URL", "http://127.0.0.1:3791").rstrip("/"),
            b2e_url=os.environ.get("B2E_AGENT_URL", "http://127.0.0.1:8082").rstrip("/"),
            b2e_user=os.environ.get("B2E_AGENT_USER", "researcher"),
            b2e_password=os.environ.get("B2E_AGENT_PASSWORD", ""),
            b2e_employee_id=os.environ.get("B2E_EMPLOYEE_ID", "100001"),
            b2e_config_ref=os.environ.get("B2E_CONFIG_REF", "agent_config_interactive"),
            max_concurrent_executors=max(1, int(os.environ.get("EXECUTOR_MAX_CONCURRENT", "4"))),
            catalog_cache_ttl_s=float(os.environ.get("CATALOG_CACHE_TTL_S", "10.0")),
            state_dir=os.environ.get("INFERENCE_STATE_DIR", ""),
        )


@dataclass(frozen=True)
class TryOutcome:
    session_id: str
    answer: str
    latency_ms: float
    skill_delivered: bool


class SkillFactoryBackend(Protocol):
    mode: InferenceMode
    circuit: CircuitBreaker

    async def check_dependencies(self) -> list[DependencyHealth]: ...

    async def list_catalog(self) -> tuple[list[CatalogItem], bool]: ...

    async def try_skill(
        self,
        *,
        question: str,
        skill_name: str | None,
        skill_content: str | None,
        employee_id: str | None,
        timeout_s: float,
    ) -> TryOutcome: ...

    async def close(self) -> None: ...


class LiveBackend:
    """HTTP adapter talking to isolated Skill Hub, T3 server, and B2E assistant."""

    def __init__(self, settings: GatewaySettings) -> None:
        self.mode: InferenceMode = "live"
        self.settings = settings
        self.circuit = CircuitBreaker(
            failure_threshold=settings.circuit_failure_threshold,
            recovery_timeout_s=settings.circuit_recovery_s,
        )
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
        self._client = httpx.AsyncClient(limits=limits, follow_redirects=False)

    def _b2e_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.settings.b2e_password:
            creds = f"{self.settings.b2e_user}:{self.settings.b2e_password}".encode()
            headers["Authorization"] = f"Basic {base64.b64encode(creds).decode('ascii')}"
        return headers

    async def _probe(
        self, name: str, url: str, headers: dict[str, str] | None = None
    ) -> DependencyHealth:
        t0 = time.perf_counter()
        try:
            resp = await self._client.get(url, headers=headers, timeout=3.0)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = 200 <= resp.status_code < 400
            return DependencyHealth(
                name=name,
                ok=ok,
                status_code=resp.status_code,
                latency_ms=elapsed,
                detail=None if ok else resp.text[:160],
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return DependencyHealth(
                name=name, ok=False, status_code=None, latency_ms=elapsed, detail=str(exc)[:160]
            )

    async def check_dependencies(self) -> list[DependencyHealth]:
        return list(
            await asyncio.gather(
                self._probe("skill_hub", f"{self.settings.hub_url}/healthz"),
                self._probe("t3_server", f"{self.settings.t3_url}/api/auth/session"),
                self._probe(
                    "b2e_assistant", f"{self.settings.b2e_url}/healthz", self._b2e_headers()
                ),
            )
        )

    async def list_catalog(self) -> tuple[list[CatalogItem], bool]:
        hub_probe = await self._probe("skill_hub", f"{self.settings.hub_url}/healthz")
        resp = await self._client.get(
            f"{self.settings.b2e_url}/skills", headers=self._b2e_headers(), timeout=10.0
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_items: list[Any] = []
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            for key in ("skills", "items", "data"):
                if isinstance(payload.get(key), list):
                    raw_items = payload[key]
                    break
        items: list[CatalogItem] = []
        for entry in raw_items:
            if isinstance(entry, str):
                items.append(CatalogItem(name=entry))
            elif isinstance(entry, dict):
                name = str(entry.get("name") or entry.get("slug") or entry.get("id") or "").strip()
                if name:
                    items.append(
                        CatalogItem(
                            name=name,
                            domain=str(entry["domain"]) if entry.get("domain") else None,
                            description=str(entry["description"])[:240]
                            if entry.get("description")
                            else None,
                        )
                    )
        return items, hub_probe.ok

    async def _post_with_retry(
        self,
        url: str,
        json_body: dict[str, Any],
        *,
        deadline: float,
        step_timeout_s: float,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise httpx.ReadTimeout("End-to-end request deadline exceeded")
            attempt_timeout = min(remaining, step_timeout_s)
            try:
                resp = await self._client.post(
                    url, headers=self._b2e_headers(), json=json_body, timeout=attempt_timeout
                )
                if resp.status_code >= 500:
                    delay = self.settings.retry_base_delay_s * (2**attempt)
                    if (
                        attempt < self.settings.max_retries
                        and (deadline - time.monotonic()) > delay
                    ):
                        await asyncio.sleep(delay)
                        continue
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else {"raw": data}
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                delay = self.settings.retry_base_delay_s * (2**attempt)
                if attempt < self.settings.max_retries and (deadline - time.monotonic()) > delay:
                    await asyncio.sleep(delay)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def try_skill(
        self,
        *,
        question: str,
        skill_name: str | None,
        skill_content: str | None,
        employee_id: str | None,
        timeout_s: float,
    ) -> TryOutcome:
        if not self.circuit.allow_request():
            raise CircuitOpenError("Upstream assistant circuit breaker is OPEN")

        t0 = time.perf_counter()
        deadline = time.monotonic() + timeout_s
        emp = employee_id or self.settings.b2e_employee_id
        session_body: dict[str, Any] = {
            "employee_id": emp,
            "metadata": {"source": "skillfactory-inference-api"},
        }
        if self.settings.b2e_config_ref:
            session_body["config_ref"] = self.settings.b2e_config_ref

        expected_sha: str | None = None
        skill_path: str | None = None
        if skill_content:
            skill_path, native_content = _to_b2e_native_skill(skill_name, skill_content)
            expected_sha = hashlib.sha256(native_content.encode("utf-8")).hexdigest()
            session_body["extra_skills"] = [{"filename": skill_path, "content": native_content}]

        session_id: str | None = None
        try:
            created = await self._post_with_retry(
                f"{self.settings.b2e_url}/sessions",
                session_body,
                deadline=deadline,
                step_timeout_s=min(30.0, timeout_s),
            )
            session_id = str(created.get("session_id") or "")
            if not session_id:
                raise RuntimeError("B2E assistant returned no session_id")

            delivered = False
            if skill_path and expected_sha:
                evidence = created.get("catalog_evidence")
                native = evidence.get("native_skills") if isinstance(evidence, dict) else None
                if isinstance(native, list):
                    delivered = any(
                        isinstance(e, dict)
                        and e.get("filename") == skill_path
                        and e.get("sha256") == expected_sha
                        for e in native
                    )

            reply = await self._post_with_retry(
                f"{self.settings.b2e_url}/sessions/{session_id}/messages",
                {"content": question},
                deadline=deadline,
                step_timeout_s=timeout_s,
            )
            raw_answer = str(
                reply.get("answer") or reply.get("content") or reply.get("message") or ""
            )
            answer = _ANSWER_FENCE_RE.sub("", raw_answer).strip() or raw_answer.strip()
            self.circuit.record_success()
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return TryOutcome(
                session_id=session_id,
                answer=answer,
                latency_ms=elapsed,
                skill_delivered=delivered or (skill_content is None),
            )
        except Exception:
            self.circuit.record_failure()
            raise
        finally:
            if session_id:
                with contextlib.suppress(Exception):
                    await self._client.delete(
                        f"{self.settings.b2e_url}/sessions/{session_id}",
                        headers=self._b2e_headers(),
                        timeout=5.0,
                    )

    async def close(self) -> None:
        await self._client.aclose()


class MockBackend:
    """Deterministic local backend so reviewers can verify and load-test without server access."""

    def __init__(self, latency_s: float = 0.02) -> None:
        self.mode: InferenceMode = "mock"
        self.latency_s = latency_s
        self.circuit = CircuitBreaker()

    async def check_dependencies(self) -> list[DependencyHealth]:
        return [
            DependencyHealth(name="skill_hub", ok=True, status_code=200, latency_ms=0.4),
            DependencyHealth(name="t3_server", ok=True, status_code=200, latency_ms=0.5),
            DependencyHealth(name="b2e_assistant", ok=True, status_code=200, latency_ms=0.6),
        ]

    async def list_catalog(self) -> tuple[list[CatalogItem], bool]:
        items = [
            CatalogItem(
                name="procurement-registry-summary",
                domain="procurement",
                description="Сводка по реестру закупок с учётом статусов и валют",
            ),
            CatalogItem(
                name="admission-magistracy-registry",
                domain="education",
                description="Проверка конкурсных списков магистратуры без смешения с MBA",
            ),
        ]
        return items, True

    async def try_skill(
        self,
        *,
        question: str,
        skill_name: str | None,
        skill_content: str | None,
        employee_id: str | None,
        timeout_s: float,
    ) -> TryOutcome:
        if not self.circuit.allow_request():
            raise CircuitOpenError("Mock circuit breaker is OPEN")
        t0 = time.perf_counter()
        await asyncio.sleep(min(self.latency_s, timeout_s))
        self.circuit.record_success()
        label = skill_name or "default-catalog"
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return TryOutcome(
            session_id=f"mock-{uuid.uuid4().hex[:10]}",
            answer=f"[mock:{label}] Ответ подготовлен для запроса: {question[:120]}",
            latency_ms=elapsed,
            skill_delivered=True,
        )

    async def close(self) -> None:
        return None
