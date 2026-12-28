from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import yaml

from inference.models import CircuitState, RouteMetrics, SkillVerifyResponse

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.I)


class CircuitOpenError(RuntimeError):
    """Raised when the upstream circuit breaker refuses a call."""


@dataclass
class _CircuitRecord:
    state: CircuitState = "CLOSED"
    consecutive_failures: int = 0
    opened_at: float = 0.0


class CircuitBreaker:
    """Three-state circuit breaker guarding slow or failing upstream dependencies."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._rec = _CircuitRecord()
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if (
                self._rec.state == "OPEN"
                and time.monotonic() - self._rec.opened_at >= self.recovery_timeout_s
            ):
                self._rec.state = "HALF_OPEN"
            return self._rec.state

    def allow_request(self) -> bool:
        return self.state != "OPEN"

    def record_success(self) -> None:
        with self._lock:
            self._rec.state = "CLOSED"
            self._rec.consecutive_failures = 0

    def record_failure(self) -> None:
        with self._lock:
            self._rec.consecutive_failures += 1
            if (
                self._rec.state == "HALF_OPEN"
                or self._rec.consecutive_failures >= self.failure_threshold
            ):
                self._rec.state = "OPEN"
                self._rec.opened_at = time.monotonic()


class _RouteBucket:
    def __init__(self, max_samples: int = 2048) -> None:
        self.requests = 0
        self.errors = 0
        self.latencies: deque[float] = deque(maxlen=max_samples)

    def add(self, latency_ms: float, is_error: bool) -> None:
        self.requests += 1
        if is_error:
            self.errors += 1
        self.latencies.append(latency_ms)

    def summary(self) -> RouteMetrics:
        vals = sorted(self.latencies)
        return RouteMetrics(
            requests=self.requests,
            errors=self.errors,
            p50_ms=round(_percentile(vals, 50.0), 2),
            p95_ms=round(_percentile(vals, 95.0), 2),
            p99_ms=round(_percentile(vals, 99.0), 2),
        )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


class MetricsRegistry:
    """In-memory operational metrics exported in JSON and Prometheus text formats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._buckets: dict[str, _RouteBucket] = {}

    @property
    def uptime_s(self) -> float:
        return round(time.monotonic() - self._started_at, 2)

    def observe(self, route: str, latency_ms: float, status_code: int) -> None:
        with self._lock:
            bucket = self._buckets.setdefault(route, _RouteBucket())
            bucket.add(latency_ms, is_error=status_code >= 500)

    def snapshot_routes(self) -> dict[str, RouteMetrics]:
        with self._lock:
            return {route: bucket.summary() for route, bucket in sorted(self._buckets.items())}

    def render_prometheus(
        self,
        *,
        circuit_state: CircuitState,
        in_flight: int,
        max_concurrent: int,
        queued_jobs: int,
    ) -> str:
        lines = [
            "# HELP skillfactory_uptime_seconds Process uptime in seconds.",
            "# TYPE skillfactory_uptime_seconds gauge",
            f"skillfactory_uptime_seconds {self.uptime_s}",
            "# HELP skillfactory_executor_in_flight Active executor requests.",
            "# TYPE skillfactory_executor_in_flight gauge",
            f"skillfactory_executor_in_flight {in_flight}",
            "# HELP skillfactory_executor_max_concurrent Configured executor concurrency limit.",
            "# TYPE skillfactory_executor_max_concurrent gauge",
            f"skillfactory_executor_max_concurrent {max_concurrent}",
            "# HELP skillfactory_queued_jobs Pending async session jobs.",
            "# TYPE skillfactory_queued_jobs gauge",
            f"skillfactory_queued_jobs {queued_jobs}",
            "# HELP skillfactory_circuit_open Upstream circuit breaker open flag (1=open).",
            "# TYPE skillfactory_circuit_open gauge",
            f"skillfactory_circuit_open {1 if circuit_state == 'OPEN' else 0}",
            "# HELP skillfactory_http_requests_total Total HTTP requests per route.",
            "# TYPE skillfactory_http_requests_total counter",
            "# HELP skillfactory_http_errors_total Total 5xx responses per route.",
            "# TYPE skillfactory_http_errors_total counter",
            "# HELP skillfactory_http_latency_ms Request latency percentiles in ms.",
            "# TYPE skillfactory_http_latency_ms summary",
        ]
        for route, stats in self.snapshot_routes().items():
            esc = route.replace('"', '\\"')
            lines.append(f'skillfactory_http_requests_total{{route="{esc}"}} {stats.requests}')
            lines.append(f'skillfactory_http_errors_total{{route="{esc}"}} {stats.errors}')
            lines.append(
                f'skillfactory_http_latency_ms{{route="{esc}",quantile="0.5"}} {stats.p50_ms}'
            )
            lines.append(
                f'skillfactory_http_latency_ms{{route="{esc}",quantile="0.95"}} {stats.p95_ms}'
            )
            lines.append(
                f'skillfactory_http_latency_ms{{route="{esc}",quantile="0.99"}} {stats.p99_ms}'
            )
        return "\n".join(lines) + "\n"


def _token_set(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) >= 3}


def validate_skill_markdown(
    content: str,
    *,
    reference_queries: list[str] | None = None,
    max_tokens: int = 6000,
) -> SkillVerifyResponse:
    """Validate SKILL.md frontmatter, body constraints, token budget, and query leakage."""
    errors: list[str] = []
    warnings: list[str] = []
    skill_name: str | None = None
    description: str | None = None

    char_count = len(content)
    estimated_tokens = max(1, math.ceil(char_count / 3.5))
    if estimated_tokens > max_tokens:
        errors.append(f"Estimated token count {estimated_tokens} exceeds limit {max_tokens}")

    match = _FRONTMATTER_RE.match(content)
    if not match:
        errors.append("Missing YAML frontmatter delimited by ---")
        body = content.strip()
    else:
        raw_fm, body = match.group(1), match.group(2).strip()
        try:
            fm = yaml.load(raw_fm, Loader=_YAML_LOADER)
        except yaml.YAMLError as exc:
            errors.append(f"Invalid YAML frontmatter: {exc}")
            fm = None
        if not isinstance(fm, dict):
            errors.append("Frontmatter must be a YAML mapping")
        else:
            raw_name = fm.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                skill_name = raw_name.strip()
                if not _SLUG_RE.match(skill_name):
                    warnings.append("Skill name should be lowercase kebab-case (a-z, 0-9, hyphens)")
            else:
                errors.append("Frontmatter must include non-empty 'name'")
            raw_desc = fm.get("description")
            if isinstance(raw_desc, str) and raw_desc.strip():
                description = raw_desc.strip()
                if len(description) < 20:
                    warnings.append("Description is very short and may hurt catalog retrieval")
            else:
                errors.append("Frontmatter must include non-empty 'description'")

    if len(body) < 40:
        errors.append("Skill instruction body is too short (< 40 characters)")

    if reference_queries:
        body_lines = [ln.strip() for ln in body.splitlines() if len(ln.strip()) >= 12]
        ref_sets = [_token_set(q) for q in reference_queries if q.strip()]
        for ln in body_lines:
            lset = _token_set(ln)
            if len(lset) < 4:
                continue
            for qset in ref_sets:
                if not qset:
                    continue
                overlap = len(lset & qset) / len(lset | qset)
                if overlap >= 0.5:
                    warnings.append(
                        f"Possible benchmark query leakage (Jaccard {overlap:.2f}): {ln[:60]}"
                    )
                    break

    return SkillVerifyResponse(
        valid=not errors,
        skill_name=skill_name,
        description=description,
        char_count=char_count,
        estimated_tokens=estimated_tokens,
        warnings=warnings,
        errors=errors,
    )
