from __future__ import annotations

import argparse
import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any

import yaml

from experiments import judge, preprocess, stand, tracking

HERE = Path(__file__).resolve().parent
METHODOLOGIST_PROMPTS_PATH = HERE / "data" / "methodologist_prompts.json"
DEFAULT_BASELINE_MODEL = "glm-5.3-flash"
MCPVERSE_APP_ROOT = str(stand.MCPVERSE_APP)

STORY_SKILL_NAMES = {
    "wikipedia_lookup": "wikipedia-lookup",
    "web_page_extract": "web-page-extract",
    "chinook_sql_analytics": "chinook-sql-analytics",
    "admission_excel_lookup": "admission-excel-lookup",
    "sql_dump_audit": "sql-dump-audit",
    "procurement_excel_audit": "procurement-excel-audit",
}
_TD = f"{MCPVERSE_APP_ROOT}/test_data/"
STAGE2_TEST_DATA_FILES = [
    f"{_TD}Chinook_Sqlite.sqlite (подключена к серверу sqlite-chinook)",
    f"{_TD}california_schools.db (подключена к серверу sqlite)",
    f"{_TD}admission_en.xlsx (ведомость приёмной кампании Excel)",
    f"{_TD}northwind_data.sql (текстовый SQL-дамп, ~224 KB)",
    f"{_TD}PrintDB.sql (крупный текстовый SQL-дамп, ~1.05 MB)",
    f"{_TD}procurement_registry.xlsx (квартальный реестр закупок Excel)",
]

_TYPE_MAP = {"int": "integer", "num": "number", "bool": "boolean", "arr": "array"}
_SPEC_ROWS = (
    "wikipedia||search_wikipedia(query*,lang,limit:num)=Search Wikipedia;"
    "get_wikipedia_article(title*,lang,include_content:bool)=Get article content;"
    "get_random_wikipedia(lang,count:num)=Get random articles",
    "fetch||fetch(url*,max_length:int,start_index:int,raw:bool)=Fetch URL as markdown/HTML",
    f"excel|fileAbsolutePath*|excel_describe_sheets()=List sheets (abs path {_TD});"
    "excel_read_sheet(sheetName*,range,showFormula:bool,showStyle:bool)=Read Excel range;"
    "excel_write_to_sheet(sheetName*,newSheet*:bool,range*,values*:arr)=Write Excel range;"
    "excel_copy_sheet(srcSheetName*,dstSheetName*)=Copy sheet;"
    "excel_create_table(sheetName*,tableName*,range)=Create table;"
    "excel_format_range(sheetName*,range*,styles*:arr)=Format cells",
    f"filesystem|path*|read_text_file(head:int,tail:int)=Read text ({MCPVERSE_APP_ROOT});"
    "read_file(head:int,tail:int)=Deprecated alias for read_text_file;"
    "list_directory()=List directory;list_directory_with_sizes(sortBy)=List with sizes;"
    "get_file_info()=File metadata;search_files(pattern*,excludePatterns:arr)=Search files;"
    "directory_tree(depth:int,excludePatterns:arr)=Directory tree;read_media_file()=Read media;"
    "write_file(content*)=Write file;append_file(content*)=Append file;"
    "edit_file(edits*:arr,dryRun:bool)=Edit text file;create_directory()=Create directory",
    "filesystem||read_multiple_files(paths*:arr)=Read multiple files;"
    "list_allowed_directories()=List allowed dirs;move_file(source*,destination*)=Move file;"
    "copy_file(source*,destination*)=Copy file",
    "calculator||calculate(expression*)=Evaluate a mathematical expression",
    "git|repo_path*|git_status()=Git status;git_log(max_count:int)=Commit logs;"
    "git_show(revision*)=Show commit/path;git_diff(target*)=Diff branches/commits;"
    "git_diff_unstaged()=Unstaged diff;git_diff_staged()=Staged diff;"
    "git_branch(branch_type*)=List branches;git_add(files*:arr)=Stage files;"
    "git_commit(message*)=Commit staged;git_reset()=Unstage changes;"
    "git_create_branch(branch_name*)=Create branch;git_checkout(branch_name*)=Checkout branch",
    "Bazi||getBaziDetail(solarDatetime,lunarDatetime,gender*:num)=Bazi chart;"
    "getSolarTimes(bazi*)=Solar times from Bazi;getChineseCalendar(solarDatetime)=Chinese calendar",
    "yahoo-finance|symbol*|get_current_stock_price()=Current price;"
    "get_stock_price_by_date(date*)=Price on date;"
    "get_stock_price_date_range(start_date*,end_date*)=Prices for range;"
    "get_historical_stock_prices(period,interval)=Historical prices;"
    "get_dividends()=Dividends;get_income_statement(freq)=Income statement;"
    "get_cashflow(freq)=Cashflow;get_earning_dates(limit)=Earning dates;get_news()=Stock news",
    "dataset-viewer|dataset*|get_info()=HF dataset metadata;"
    "get_rows(config*,split*,page:int)=Paginated HF rows;"
    "get_first_rows(config*,split*)=First HF rows;"
    "search_dataset(config*,split*,query*)=Search HF dataset;"
    "filter(config*,split*,where*)=Filter HF rows;get_statistics(config*,split*)=HF statistics;"
    "get_parquet()=Export Parquet;validate()=Validate HF dataset",
)


def _expand_tool_schemas() -> dict[str, list[dict[str, Any]]]:
    rows = list(_SPEC_ROWS) + [
        f"{srv}||read_query(query*)=SELECT on {db};list_tables()=List tables in {db};"
        f"describe_table(table_name*)=Schema in {db};write_query(query*)=Write on {db};"
        f"create_table(query*)=Create table in {db};append_insight(insight*)=Append insight"
        for srv, db in (
            ("sqlite-chinook", "Chinook_Sqlite.sqlite"),
            ("sqlite", "california_schools.db"),
        )
    ]
    schemas: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        srv, base_p, tools_s = row.split("|", 2)
        for item in tools_s.split(";"):
            lhs, desc = item.split("=", 1)
            fn, extra_p = lhs[:-1].split("(", 1)
            pspec = ",".join(p for p in (base_p, extra_p) if p)
            props, req = {}, []
            for tok in (t for t in pspec.split(",") if t):
                rn, _, rt = tok.partition(":")
                pn = rn.rstrip("*")
                props[pn] = {"type": _TYPE_MAP.get(rt, "string")}
                if rn.endswith("*"):
                    req.append(pn)
            p_obj = {"properties": props, "required": req}
            schemas.setdefault(srv, []).append(
                {"name": f"{srv}_{fn}", "description": desc, "parameters": p_obj}
            )
    return schemas


STAGE2_TOOL_SCHEMAS: dict[str, list[dict[str, Any]]] = _expand_tool_schemas()
STAGE2_ACCESS_POLICY: dict[str, Any] = {
    "executor_runtime": {
        "root_path": MCPVERSE_APP_ROOT,
        "path_rule": (
            f"'./test_data/<файл>' -> '{_TD}<файл>'. excel_* требует абсолютный fileAbsolutePath."
        ),
        "builtin_tools": "Встроенные bash/read/write/webfetch отключены; только MCP и skill.",
        "sqlite_routing": (
            "Chinook_Sqlite.sqlite -> sqlite-chinook (read_query, list_tables, describe_table); "
            "sqlite -> california_schools.db."
        ),
        "refusal_policy": (
            "Нет файла/статьи/таблицы/кода -> явный отказ (нет данных), без 0 и догадок."
        ),
    }
}


def story_to_skill_name(story: str) -> str:
    if story in STORY_SKILL_NAMES:
        return STORY_SKILL_NAMES[story]
    s = re.sub(r"[^a-z0-9-]+", "-", story.strip().lower().replace("_", "-")).strip("-")
    return s or "unnamed-skill"


def build_stage2_environment_description() -> str:
    return preprocess.build_environment_description(
        list(stand.STAGE2_SERVERS),
        STAGE2_TOOL_SCHEMAS,
        STAGE2_TEST_DATA_FILES,
        STAGE2_ACCESS_POLICY,
    )


def format_methodologist_brief(story_spec: dict[str, Any], *, include_notes: bool = False) -> str:
    # Single-call baseline & fixed pipeline see only initial_prompt_ru by default;
    # include_notes=True builds the controlled 2x2 ablation with realistic business notes.
    text = (
        f"Домен: {story_spec.get('domain_ru', '')}\n"
        f"Роль методолога: {story_spec.get('methodologist_role_ru', '')}\n\n"
        f"Исходное описание задачи:\n{story_spec.get('initial_prompt_ru', '')}\n"
    )
    if include_notes and (notes := story_spec.get("clarification_notes_ru") or []):
        bullets = "\n".join(f"- {n}" for n in notes)
        text += f"\nБизнес-правила и уточнения от методолога:\n{bullets}\n"
    return text


def build_baseline_messages(
    story_spec: dict[str, Any],
    *,
    version: str = "v2",
    skill_name: str | None = None,
    include_notes: bool = False,
) -> list[dict[str, str]]:
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported baseline version {version!r}; expected 'v1' or 'v2'")
    target = skill_name or story_to_skill_name(str(story_spec["story"]))
    brief = format_methodologist_brief(story_spec, include_notes=include_notes)
    if version == "v1":
        sys_msg = (
            "Ты генератор инструкций (Agent Skill) для ИИ-ассистента. Напиши один `SKILL.md`.\n"
            f"- YAML frontmatter (`name: {target}`, `description`); верни ТОЛЬКО `SKILL.md`.\n"
            "- Опиши порядок действий, обработку ошибок, пустых результатов и отказов.\n"
            "- Ответы ассистента — на языке вопроса пользователя.\n"
        )
        u_msg = f"Создай навык `{target}` по описанию методолога:\n\n{brief}"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u_msg}]
    sys_msg = (
        "# Генератор Agent Skill (tuned single-call baseline v2)\n\n"
        "По описанию задач и контракту окружения выпусти один `SKILL.md` для OpenCode (MCP-only).\n"
        f"- Без Markdown-ограждения (```). YAML frontmatter: `name: {target}` и `description` "
        "(1-2 предложения на русском с ключевыми словами домена, чтобы не вызывать на чужих).\n"
        "- Обобщаемый навык под класс задач; только точные имена MCP-инструментов и параметров. "
        "Никаких bash/shell/python/grep/read.\n"
        f"- Преобразование `./test_data/<file>` -> `{_TD}<file>`, проверка схемы/листов, "
        "пагинация/`head`/`tail`, `calculator_calculate` для расчётов.\n"
        "- Отказы: при отсутствии сущности/файла/таблицы — явно «нет данных», без домыслов и 0; "
        "при нарушении прав доступа отказать до чтения. Компактность: 45–95 строк.\n"
    )
    user_msg = (
        f"## Описание задачи от методолога\n\n{brief}\n"
        f"## Контракт окружения (данные)\n\n{build_stage2_environment_description()}\n"
        f"Выпусти итоговый `SKILL.md` с `name: {target}`."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def normalize_generated_skill(raw_text: str, *, skill_name: str, fallback_description: str) -> str:
    s = raw_text.strip()
    m = re.match(r"^```(?:markdown|md|yaml)?\s*\n(.*?)\n```\s*$", s, re.DOTALL | re.IGNORECASE)
    body = m[1].strip() if m else s
    desc = fallback_description.strip() or f"Навык для домена {skill_name}."
    if fm_m := re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", body, re.DOTALL):
        body = fm_m[2].lstrip("\n")
        with contextlib.suppress(yaml.YAMLError):
            fm = yaml.safe_load(fm_m[1])
            if isinstance(fm, dict) and isinstance(d := fm.get("description"), str) and d.strip():
                desc = " ".join(d.split())
    fm_str = yaml.safe_dump(
        {"name": skill_name, "description": desc}, allow_unicode=True, sort_keys=False, width=120
    ).strip()
    return f"---\n{fm_str}\n---\n\n{body.rstrip()}\n"


def load_methodologist_prompts(path: Path = METHODOLOGIST_PROMPTS_PATH) -> list[dict[str, Any]]:
    data = stand.read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}")
    return data


def generate_baseline_skills(
    *,
    version: str,
    out_dir: Path,
    stories: list[str] | None = None,
    model: str = DEFAULT_BASELINE_MODEL,
    prompts_path: Path = METHODOLOGIST_PROMPTS_PATH,
    include_notes: bool = False,
    llm_caller: judge.LlmCaller | None = None,
) -> dict[str, Any]:
    caller = llm_caller or judge.call_glm_chat
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = m if isinstance(m := stand.read_json(m_path, {}), dict) else {}
    all_p = load_methodologist_prompts(prompts_path)
    sel = [p for p in all_p if p["story"] in set(stories)] if stories else all_p
    if not sel:
        raise ValueError(f"No matching stories found for filter: {stories}")
    for spec in sel:
        story = str(spec["story"])
        sname, t0 = story_to_skill_name(story), time.monotonic()
        with tracking.traced_span(
            "generate_baseline_skill",
            span_type="CHAIN",
            attributes={
                "story": story,
                "skill_name": sname,
                "version": version,
                "include_notes": include_notes,
                "model": model,
            },
        ) as span:
            msgs = build_baseline_messages(
                spec, version=version, skill_name=sname, include_notes=include_notes
            )
            span.set_inputs(
                {
                    "story": story,
                    "skill_name": sname,
                    "version": version,
                    "include_notes": include_notes,
                }
            )
            resp = caller(msgs, model=model, max_tokens=16384, temperature=0.2, timeout_s=180.0)
            if not (raw_c := str(resp.get("content") or "").strip()):
                raise RuntimeError(f"Baseline LLM returned empty content for story={story}")
            spath, fb = out_dir / sname / "SKILL.md", str(spec.get("domain_ru") or story)
            skill_md = normalize_generated_skill(raw_c, skill_name=sname, fallback_description=fb)
            stand.write_text(spath, skill_md)
            u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            tok = int(
                u.get("total_tokens")
                or int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
            )
            entry = {
                "skill_name": sname,
                "path": str(spath.resolve()),
                "version": version,
                "model": model,
            }
            manifest[story] = {
                **entry,
                "tokens": tok,
                "duration_ms": round((time.monotonic() - t0) * 1000),
            }
            span.set_outputs({"skill_name": sname, "tokens": tok, "skill_md": skill_md})
        stand.write_json(m_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate Stage 2 baseline SKILL.md files.")
    p.add_argument("--version", choices=("v1", "v2"), default="v2")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stories", nargs="*", default=None)
    p.add_argument("--model", default=DEFAULT_BASELINE_MODEL)
    p.add_argument("--prompts", type=Path, default=METHODOLOGIST_PROMPTS_PATH, dest="prompts_path")
    p.add_argument("--with-notes", action="store_true", dest="include_notes", default=False)
    p.add_argument("--no-mlflow", action="store_false", dest="trace_mlflow", default=True)
    kw = vars(p.parse_args(argv))
    if kw.pop("trace_mlflow"):
        tracking.configure_tracing()
    res = generate_baseline_skills(**kw)
    tracking.flush_traces()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
