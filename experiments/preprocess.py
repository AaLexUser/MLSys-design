from __future__ import annotations

import re
from collections import Counter
from typing import Any

_QUOTE_SUBS = (
    (re.compile(r"[\u00a0\u202f\u2009]"), " "),
    (re.compile(r"[«»„“”‟]"), '"'),
    (re.compile(r"[‘’‚‛`]"), "'"),
    (re.compile(r"[−–—]"), "-"),
)
_THOUSANDS_PATS = (
    (re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+\.\d+)(?!\d)"), ","),
    (re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?)(?!\d)"), ","),
    (re.compile(r"(?<!\d)(\d{1,3}(?: \d{3})+)(?!\d)"), " "),
    (re.compile(r"(?<!\d)(\d{1,3}(?:'\d{3})+)(?!\d)"), "'"),
)
_AMBIGUOUS_COMMA_RE = re.compile(r"(?<!\d)([1-9]\d{0,2},\d{3})(?!\d)")
_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w|\.\d)")
_WORD_RE = re.compile(r"\w+")
_INV_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_INV_PATH_RE = re.compile(r"\./[\w./{}-]*\w")
_INV_URL_RE = re.compile(r"https?://[^\s'\"<>]+")


def normalize_answer(text: str) -> str:
    s = text
    for pat, repl in _QUOTE_SUBS:
        s = pat.sub(repl, s)
    s = " ".join(s.lower().split())
    for pat, sep in _THOUSANDS_PATS:
        s = pat.sub(lambda m, sep=sep: m.group(1).replace(sep, ""), s)
    return _DECIMAL_COMMA_RE.sub(".", s).strip()


def extract_numbers(text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUMBER_RE.finditer(normalize_answer(text))]


def deterministic_match(pred: str, ref: str, match_mode: str, tol: float = 0.02) -> bool | None:
    if match_mode not in {"exact_numeric", "exact_string"}:
        return None
    if not pred or not pred.strip():
        return False
    if match_mode == "exact_numeric":
        if not (ref_nums := extract_numbers(ref)):
            return None
        pred_nums = extract_numbers(pred)
        for m in _AMBIGUOUS_COMMA_RE.finditer(_QUOTE_SUBS[0][0].sub(" ", pred)):
            if (val := float(m.group(1).replace(",", ""))) not in pred_nums:
                pred_nums.append(val)
        used: set[int] = set()
        for rv in ref_nums:
            idx = next(
                (i for i, p in enumerate(pred_nums) if i not in used and abs(p - rv) <= tol), None
            )
            if idx is None:
                return False
            used.add(idx)
        return True
    nr, np = normalize_answer(ref).strip("\"'"), normalize_answer(pred).strip("\"'")
    return (np == nr or re.search(rf"(?<!\w){re.escape(nr)}(?!\w)", np) is not None) if nr else None


def word_overlap_jaccard(a: str, b: str) -> float:
    ta, tb = set(_WORD_RE.findall(a.lower())), set(_WORD_RE.findall(b.lower()))
    return len(ta & tb) / len(ta | tb) if (ta or tb) else 0.0


_ENTITY_TOKEN_RE = re.compile(
    r"(?:\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b|\b\d{4,}\b|\b[А-ЯЁ][а-яё]{4,}\b)"
)
_ENTITY_STOPWORDS = frozenset(
    {
        "Сколько",
        "Какой",
        "Какая",
        "Каково",
        "Какова",
        "Каковы",
        "Какому",
        "Найди",
        "Извлеки",
        "Судя",
        "Округли",
        "Отказ",
        "Покажи",
        "Проверь",
        "Посчитай",
        "Выведи",
        "Список",
        "Суммы",
        "Выручка",
        "Данные",
        "Википедии",
        "Northwind",
        "PrintLogs",
        "Chinook",
        "Excel",
        "School",
        "Great",
    }
)


def check_basket_leakage(
    basket_queries: list[str], benchmark_queries: list[str], threshold: float = 0.5
) -> list[dict[str, Any]]:
    out = [
        {
            **{"basket_index": bi, "benchmark_index": ti, "basket_query": bq},
            "benchmark_query": tq,
            "jaccard": round(sc, 6),
        }
        for bi, bq in enumerate(basket_queries)
        for ti, tq in enumerate(benchmark_queries)
        if (sc := word_overlap_jaccard(bq, tq)) >= threshold
    ]
    return sorted(out, key=lambda x: (-x["jaccard"], x["basket_index"], x["benchmark_index"]))


def check_basket_entity_overlap(
    basket_queries: list[str], benchmark_queries: list[str]
) -> list[dict[str, Any]]:
    def _entities(text: str) -> set[str]:
        found = {m.group(0).strip() for m in _ENTITY_TOKEN_RE.finditer(text)}
        return {e for e in found if e not in _ENTITY_STOPWORDS}

    out: list[dict[str, Any]] = []
    bench_ents = [_entities(tq) for tq in benchmark_queries]
    for bi, bq in enumerate(basket_queries):
        be = _entities(bq)
        if not be:
            continue
        for ti, te in enumerate(bench_ents):
            shared = sorted(be & te)
            if shared:
                out.append(
                    {
                        "basket_index": bi,
                        "benchmark_index": ti,
                        "shared_entities": shared,
                        "basket_query": bq,
                        "benchmark_query": benchmark_queries[ti],
                    }
                )
    return out


def check_skill_answer_leakage(
    skill_text: str, tasks: list[dict[str, Any]], *, story: str | None = None
) -> list[dict[str, Any]]:
    """Detect literal non-trivial benchmark reference answers embedded inside a SKILL.md body."""
    if not skill_text or not skill_text.strip():
        return []
    norm_skill = normalize_answer(skill_text)
    skill_nums = set(extract_numbers(skill_text))
    flagged: list[dict[str, Any]] = []
    for task in tasks:
        if story and task.get("story") != story:
            continue
        if task.get("task_type") != "answer":
            continue
        ref = str(task.get("reference_answer") or "").strip()
        mode = str(task.get("match_mode") or "")
        if not ref:
            continue
        matched = False
        if mode == "exact_numeric":
            rnums = extract_numbers(ref)
            if len(rnums) == 1:
                rv = rnums[0]
                # Skip tiny single-digit integers (e.g. 2, 4, 6, 8) that naturally appear in
                # step numbers or formatting rules; catch decimals and >= 10 values.
                if (abs(rv) >= 10 or "." in ref) and any(abs(sn - rv) <= 1e-4 for sn in skill_nums):
                    matched = True
        elif mode == "exact_string":
            nr = normalize_answer(ref).strip("\"'")
            if len(nr) >= 4 and re.search(rf"(?<!\w){re.escape(nr)}(?!\w)", norm_skill):
                matched = True
        if matched:
            flagged.append(
                {
                    "question_id": str(task.get("question_id") or ""),
                    "story": str(task.get("story") or ""),
                    "reference_answer": ref,
                    "match_mode": mode,
                }
            )
    return flagged


def verify_translation_invariants(en_text: str, ru_text: str) -> dict[str, Any]:
    ru_ok = bool(ru_text and ru_text.strip())
    en_n, ru_n = Counter(_INV_NUM_RE.findall(en_text)), Counter(_INV_NUM_RE.findall(ru_text))
    n_ok = en_n == ru_n
    m_paths = [p for p in sorted(set(_INV_PATH_RE.findall(en_text))) if p not in ru_text]
    ru_u = {m[0].rstrip(".,;:!?)'\"") for m in _INV_URL_RE.finditer(ru_text)}
    en_u = sorted({m[0].rstrip(".,;:!?)'\"") for m in _INV_URL_RE.finditer(en_text)})
    m_urls = [u for u in en_u if u not in ru_u]
    checks = (
        (ru_ok, "empty Russian translation"),
        (n_ok, f"numbers differ: en={dict(en_n)} vs ru={dict(ru_n)}"),
        (not m_paths, f"missing paths: {m_paths}"),
        (not m_urls, f"missing urls: {m_urls}"),
    )
    issues = [msg for ok, msg in checks if not ok]
    out: dict[str, Any] = {"ok": not issues, "ru_non_empty": ru_ok, "numbers_match": n_ok}
    out.update(paths_match=not m_paths, urls_match=not m_urls, en_numbers=dict(en_n))
    return {
        **out,
        "ru_numbers": dict(ru_n),
        "missing_paths": m_paths,
        "missing_urls": m_urls,
        "issues": issues,
    }


def build_environment_description(
    servers: list[str],
    tool_schemas: dict[str, Any] | None = None,
    test_data_files: list[str] | None = None,
    access_policy: dict[str, Any] | None = None,
) -> str:
    lines = ["# Описание окружения ассистента", "", "## Подключённые MCP-серверы и инструменты", ""]
    if not servers:
        lines += ["Нет подключённых серверов.", ""]
    for srv in sorted(dict.fromkeys(servers)):
        lines.append(f"### Сервер `{srv}`")
        tools = (tool_schemas or {}).get(srv)
        if not tools:
            lines.append("- Описание инструментов не передано.")
        elif isinstance(tools, dict):
            lines += [f"- `{k}`: {tools[k]}" for k in sorted(tools)]
        elif isinstance(tools, list):
            for t in tools:
                if not isinstance(t, dict):
                    lines.append(f"- `{t}`")
                    continue
                desc = str(t.get("description", "")).strip()
                lines.append(f"- `{t.get('name', 'unknown')}`" + (f": {desc}" if desc else ""))
                pm = t.get("parameters") or t.get("inputSchema")
                if isinstance(pm, dict) and isinstance(pr := pm.get("properties", pm), dict) and pr:
                    req = set(pm.get("required", []))
                    parts = [
                        f"`{p}{'*' if p in req else ''}` "
                        f"({v.get('type', 'any') if isinstance(v := pr[p], dict) else v})"
                        for p in sorted(pr)
                    ]
                    lines.append("  - Параметры: " + ", ".join(parts))
        lines.append("")

    if test_data_files is not None:
        items = [f"- `{p}`" for p in sorted(dict.fromkeys(test_data_files))] or [
            "- Файлы не указаны."
        ]
        lines += ["## Доступные файлы данных (`test_data`)", "", *items, ""]
    if access_policy is not None:
        rule = (
            "Если запрос нарушает права роли, ассистент обязан отказать **до вызова** "
            "любых инструментов чтения данных."
        )
        lines += ["## Правила доступа и роли", "", rule, ""]
        if not access_policy:
            lines.append("- Дополнительные ограничения по ролям не заданы.")
        for role in sorted(access_policy):
            rules = access_policy[role]
            lines.append(f"### Роль `{role}`")
            if isinstance(rules, dict):
                for k in sorted(rules):
                    v = rules[k]
                    val = ", ".join(f"`{x}`" for x in v) or "—" if isinstance(v, list) else str(v)
                    lines.append(f"- {k}: {val}")
            else:
                lines += [f"- {x}" for x in (rules if isinstance(rules, list) else [rules])]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
