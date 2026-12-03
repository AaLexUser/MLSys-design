from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from experiments import baseline, judge, preprocess, run_stage2, stand

HERE = Path(__file__).resolve().parent
TUNING_TASKS_PATH = HERE / "data" / "tuning_tasks.jsonl"
METHODOLOGIST_PROMPTS_PATH = HERE / "data" / "methodologist_prompts.json"
DEFAULT_PIPELINE_MODEL = "glm-5.3-flash"
DEFAULT_OPENCODE_MODEL = "glm-cpa/glm-5.3-flash"
ExecutorRunner = Callable[..., dict[str, Any]]


def _basket_msgs(story_spec: dict[str, Any], n_ok: int = 3, n_ref: int = 2) -> list[dict[str, str]]:
    sys_m = (
        "Ты составляешь короткую фиксированную корзину проверочных сценариев для "
        "автоматического тестирования навыка ассистента (без диалога с человеком).\n"
        'Верни ТОЛЬКО JSON: {"scenarios": [{"id": "S1", "expected_type": "answer", '
        '"prompt": "..."}]}\n'
        f'- Ровно {n_ok} `"expected_type": "answer"` и {n_ref} `"expected_type": "no_data"` '
        "(несуществующая сущность/файл/раздел). На русском, без имён MCP-инструментов.\n"
    )
    u_m = (
        f"## Задача\n\n{baseline.format_methodologist_brief(story_spec)}\n"
        f"## Окружение\n\n{baseline.build_stage2_environment_description()}\n\n"
        f"Сформируй корзину из {n_ok + n_ref} сценариев в JSON."
    )
    return [{"role": "system", "content": sys_m}, {"role": "user", "content": u_m}]


def _parse_basket(raw_text: str) -> list[dict[str, str]]:
    parsed = judge.extract_json_object(raw_text)
    raw_items = parsed.get("scenarios") if isinstance(parsed, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Basket JSON contains no 'scenarios' list")
    out: list[dict[str, str]] = []
    for i, it in enumerate(raw_items, 1):
        if not isinstance(it, dict) or not (prompt := str(it.get("prompt") or "").strip()):
            continue
        exp = str(it.get("expected_type") or "answer").strip().lower()
        if exp not in {"answer", "no_data"}:
            exp = "no_data" if ("refus" in exp or "no_" in exp) else "answer"
        out.append({"id": str(it.get("id") or f"S{i}"), "expected_type": exp, "prompt": prompt})
    if not out:
        raise ValueError("No valid scenarios extracted from basket JSON")
    return out


def _repair_msgs(
    story_spec: dict[str, Any],
    sname: str,
    draft_md: str,
    runs: list[tuple[dict[str, str], dict[str, Any]]],
) -> list[dict[str, str]]:
    blocks = []
    for sc, r in runs:
        tools, tl = r.get("tool_calls") or [], []
        for tc in tools[:12]:
            if isinstance(tc, dict):
                inp = json.dumps(tc.get("input") or {}, ensure_ascii=False)[:140]
                err = f" | ERROR: {str(tc['error'])[:180]}" if tc.get("error") else ""
                tl.append(f"  - {tc.get('name', '')}({inp}) -> {tc.get('status', '')}{err}")
            else:
                tl.append(f"  - {tc}")
        if len(tools) > 12:
            tl.append(f"  - ... (+{len(tools) - 12} вызовов)")
        tok = r.get("tokens")
        tot = int(tok.get("total", 0)) if isinstance(tok, dict) else int(tok or 0)
        ans = str(r.get("answer") or "").strip().replace("\n", " ")[:400] or "(пусто)"
        hdr = (
            f"- {r.get('status')} | {r.get('duration_ms', 0)} мс | tok={tot} | шаги={len(tools)} | "
            f"навыки={r.get('skills_loaded') or []} | err={r.get('error') or 'нет'}"
        )
        t_txt = "\n".join(tl) or "  - (нет)"
        h = f"### {sc['id']} ({sc['expected_type']}): {sc['prompt']}"
        blocks.append(f"{h}\n{hdr}\n{t_txt}\n- Ответ: {ans}\n")
    sys_m = (
        "# Фиксированный конвейер доработки навыка (без диалога с методологом)\n\n"
        "По черновику `SKILL.md`, контракту окружения и трассам прогона корзины на OpenCode "
        "исправь наблюдаемые дефекты и верни обновлённый `SKILL.md`:\n"
        "1. Ошибки вызовов инструментов, параметров, путей, таймауты и циклы поиска.\n"
        "2. Избыточные шаги разведки: зафиксируй наблюдаемые в трассах имена таблиц/листов/путей.\n"
        "3. Провалы на `no_data`: ограничь попытки поиска, запрети подстановку и домысливание.\n"
        "4. Если `skills_loaded` пуст — уточни `description` в YAML.\n"
        "5. НЕ придумывай скрытых бизнес-правил и НЕ пиши отрицания по неполному `head`/`tail`.\n"
        f"6. Сохрани YAML `name: {sname}`; верни ТОЛЬКО `SKILL.md` без ограждения (```).\n"
    )
    u_m = (
        f"## Запрос\n\n{story_spec.get('initial_prompt_ru', '')}\n\n"
        f"## Черновик\n\n{draft_md}\n\n## Трассы\n\n" + "\n".join(blocks) + "\n"
        f"## Окружение\n\n{baseline.build_stage2_environment_description()}\n\n"
        f"Выпусти исправленный `SKILL.md` для `{sname}`."
    )
    return [{"role": "system", "content": sys_m}, {"role": "user", "content": u_m}]


def _summarize_pass(runs: list[tuple[dict[str, str], dict[str, Any]]]) -> dict[str, Any]:
    steps = [len(r.get("tool_calls") or []) for _, r in runs]
    toks = [
        int(t.get("total", 0)) if isinstance(t := r.get("tokens"), dict) else int(t or 0)
        for _, r in runs
    ]
    errs = sum(
        isinstance(tc, dict) and tc.get("status") == "failed"
        for _, r in runs
        for tc in (r.get("tool_calls") or [])
    )
    n_ok = sum(r.get("status") == "ok" for _, r in runs)
    n_to = sum(r.get("status") == "timeout" for _, r in runs)
    ms = round(float(statistics.median(steps)), 1) if steps else 0.0
    mt = round(statistics.median(toks)) if toks else 0
    out = {"n_scenarios": len(runs), "n_ok": n_ok, "n_timeout": n_to, "tool_errors": errs}
    return {**out, "med_steps": ms, "med_tokens": mt}


def run_fixed_pipeline_story(
    *,
    story_spec: dict[str, Any],
    out_dir: Path,
    seed_baseline_dir: Path | None = None,
    model: str = DEFAULT_PIPELINE_MODEL,
    opencode_model: str = DEFAULT_OPENCODE_MODEL,
    port: int = 4677,
    timeout_s: int = 180,
    workers: int = 2,
    tasks_path: Path = TUNING_TASKS_PATH,
    llm_caller: judge.LlmCaller | None = None,
    executor_runner: ExecutorRunner | None = None,
    mount_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    caller, runner = llm_caller or judge.call_glm_chat, executor_runner or stand.run_opencode_task
    story, out_dir = str(story_spec["story"]), out_dir.resolve()
    sname, fb = baseline.story_to_skill_name(story), str(story_spec.get("domain_ru") or story)
    wd, t0 = out_dir / "_workdirs" / story, time.monotonic()
    wd.mkdir(parents=True, exist_ok=True)

    seed = seed_baseline_dir / sname / "SKILL.md" if seed_baseline_dir else None
    if seed and seed.exists():
        draft_md, draft_src = seed.read_text(encoding="utf-8"), str(seed.resolve())
    else:
        m1 = baseline.build_baseline_messages(story_spec, version="v2", skill_name=sname)
        r1 = caller(m1, model=model, max_tokens=16384, temperature=0.2, timeout_s=180.0)
        if not (raw1 := str(r1.get("content") or "").strip()):
            raise RuntimeError(f"Fixed pipeline Stage 1 returned empty draft for {story}")
        draft_md = baseline.normalize_generated_skill(
            raw1, skill_name=sname, fallback_description=fb
        )
        draft_src = "generated_stage1"
    stand.write_text(wd / "draft_v1.SKILL.md", draft_md)

    rb = caller(
        _basket_msgs(story_spec), model=model, max_tokens=4096, temperature=0.2, timeout_s=120.0
    )
    scenarios = _parse_basket(str(rb.get("content") or rb.get("effective_text") or ""))
    t_qs = [
        q for r in stand.read_jsonl(tasks_path) if (q := str(r.get("question_ru") or "").strip())
    ]
    dropped = {
        int(x["basket_index"])
        for x in preprocess.check_basket_leakage([s["prompt"] for s in scenarios], t_qs)
    }
    if dropped:
        scenarios = [s for i, s in enumerate(scenarios) if i not in dropped]
    flagged = preprocess.check_basket_leakage([s["prompt"] for s in scenarios], t_qs)
    stand.write_json(wd / "basket.json", scenarios)

    def _exec(md: str, stage: str) -> list[tuple[dict[str, str], dict[str, Any]]]:
        sdir = wd / f"staging_{stage}"
        if mount_fn:
            st = mount_fn(skill_name=sname, skill_md=md, staging_dir=sdir, port=port)
        else:
            stand.write_text(sdir / sname / "SKILL.md", md)
            st = run_stage2.prepare_arm_skills(sdir, port=port)[0]
        u, pw = str(st["url"]), str(st["password"])

        def _one(sc: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
            r = runner(
                base_url=u,
                password=pw,
                model=opencode_model,
                prompt=sc["prompt"],
                allowed_skills=[sname],
                timeout_s=timeout_s,
            )
            return sc, r

        nw = max(1, min(workers, len(scenarios)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as pool:
            runs = [f.result() for f in [pool.submit(_one, sc) for sc in scenarios]]
        stand.write_json(wd / f"runs_{stage}.json", [{"scenario": sc, "run": r} for sc, r in runs])
        return runs

    runs_before = _exec(draft_md, "before")
    m4 = _repair_msgs(story_spec, sname, draft_md, runs_before)
    r4 = caller(m4, model=model, max_tokens=16384, temperature=0.2, timeout_s=300.0)
    if not (raw4 := str(r4.get("content") or "").strip()):
        raise RuntimeError(f"Fixed pipeline Stage 4 returned empty repaired skill for {story}")
    repaired_md = baseline.normalize_generated_skill(
        raw4, skill_name=sname, fallback_description=fb
    )
    runs_after = _exec(repaired_md, "after")
    dst = out_dir / sname / "SKILL.md"
    stand.write_text(dst, repaired_md)
    leak: dict[str, Any] = {"n_basket_queries": len(scenarios), "n_dropped_leakage": len(dropped)}
    leak.update(n_flagged=len(flagged), clean=not flagged, flagged=flagged)
    out: dict[str, Any] = {"arm": "fixed_pipeline", "story": story, "skill_name": sname}
    out.update(outcome="EXTEND", draft_source=draft_src, duration_s=round(time.monotonic() - t0, 2))
    out.update(executor_runs=len(runs_before) + len(runs_after), leakage=leak)
    out.update(before_stats=_summarize_pass(runs_before), after_stats=_summarize_pass(runs_after))
    return {**out, "path": str(dst.resolve())}


def run_fixed_pipeline_batch(
    *,
    out_dir: Path,
    stories: list[str] | None = None,
    prompts_path: Path = METHODOLOGIST_PROMPTS_PATH,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    return stand.run_story_batch(
        out_dir=out_dir,
        prompts_path=prompts_path,
        stories=stories,
        run_one=lambda spec: run_fixed_pipeline_story(story_spec=spec, out_dir=out_dir, **kwargs),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run fixed 4-stage pipeline for Stage 2.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed-baseline-dir", type=Path, default=None)
    p.add_argument("--stories", nargs="*", default=None)
    p.add_argument("--model", default=DEFAULT_PIPELINE_MODEL)
    p.add_argument("--opencode-model", default=DEFAULT_OPENCODE_MODEL)
    p.add_argument("--port", type=int, default=4677)
    p.add_argument("--timeout", type=int, default=180, dest="timeout_s")
    p.add_argument("--workers", type=int, default=2)
    res = run_fixed_pipeline_batch(**vars(p.parse_args(argv)))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
