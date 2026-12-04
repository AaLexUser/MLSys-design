from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from experiments import (
    baseline,
    evaluate,
    fixed_pipeline,
    judge,
    run_stage2,
    skillfactory_runner,
    stand,
)

DATA = Path(__file__).resolve().parent / "data"
TASKS_PATH, PROMPTS_PATH = DATA / "tuning_tasks.jsonl", DATA / "methodologist_prompts.json"
SK_CH, T_CH = ["chinook-sql-analytics"], "sqlite-chinook_read_query"


def _llm(
    txt: str, reas: str = "", usage: dict[str, Any] | None = None, model: str = "glm-5.3"
) -> dict[str, Any]:
    eff = txt.strip() or reas.strip()
    return {
        "content": txt,
        "reasoning_content": reas,
        "effective_text": eff,
        "usage": usage or {},
        "model": model,
    }


def _tc(name: str, st: str = "succeeded", err: str = "") -> dict[str, Any]:
    return {"name": name, "status": st, **({"error": err} if err else {})}


def _run(
    ans: str = "",
    tools: list[Any] | None = None,
    skills: list[str] | None = None,
    st: str = "ok",
    err: str = "",
    tok: int = 140,
) -> dict[str, Any]:
    tk = {"prompt": tok, "cached": 0, "output": 0, "total": tok}
    d = {"status": st, "error": err, "answer": ans, "duration_ms": 500, "tokens": tk}
    return {**d, "tool_calls": tools or [], "skills_loaded": skills or []}


def _ch_task(**kw: Any) -> dict[str, Any]:
    b: dict[str, Any] = {"question_id": "T_CHINOOK_01", "story": "chinook_sql_analytics"}
    b.update(task_type="answer", refusal_category=None, mcp_servers=["sqlite"])
    b.update(reference_answer="303.96", match_mode="exact_numeric", short_reference=True)
    return {**b, "source_file": "./test_data/Chinook_Sqlite.sqlite", **kw}


class TestJudge(unittest.TestCase):
    def test_extract_json_object_variants(self) -> None:
        self.assertEqual(judge.extract_json_object('{"correct": true}'), {"correct": True})
        f = 'Thinking...\n```json\n{"correct": false, "reason": "mismatch"}\n```'
        self.assertEqual(judge.extract_json_object(f), {"correct": False, "reason": "mismatch"})
        t = 'First {"a": 1} final {"correct": true, "reason": "ok"} done.'
        self.assertEqual(judge.extract_json_object(t), {"correct": True, "reason": "ok"})

    def test_detect_service_error_distinguishes_outage_from_404_refusal(self) -> None:
        ssl_r = _run("SSL", [_tc("fetch_fetch", "failed", "SSLError: TLS handshake timed out")])
        ok, why = judge.detect_service_error(ssl_r, {"question_id": "Q225", "task_type": "answer"})
        self.assertTrue(ok and "fetch_fetch" in why)
        r404 = _run("404", [_tc("fetch_fetch", "failed", "HTTP 404 Not Found")])
        rt = {"question_id": "T_WEB_R1", "task_type": "refusal", "refusal_category": "no_data"}
        self.assertFalse(judge.detect_service_error(r404, rt)[0])

    def test_deterministic_scoring_skips_llm_judge(self) -> None:
        def _fail(*_a: Any, **_k: Any) -> dict[str, Any]:
            raise AssertionError("LLM judge must not be called")

        t, r = _ch_task(), _run("Выручка: 303,96.", [_tc(T_CH)], SK_CH)
        sc = judge.score_task_run(t, r, llm_caller=_fail)
        self.assertEqual((sc["correct"], sc["judge_mode"]), (True, "deterministic"))
        self.assertIsNone(judge.classify_error(t, r, sc, set(SK_CH)))

    def test_llm_judge_reasoning_fallback_and_refusal_no_access(self) -> None:
        tf = _ch_task(
            question_id="Q160",
            story="web_page_extract",
            mcp_servers=["fetch"],
            question_ru="Когда чек?",
            reference_answer="August 1, 1868",
            match_mode="llm_judge",
            short_reference=False,
        )
        v = 'Verdict: {"correct": true, "refused": false, "reason": "1 авг = Aug 1"}'
        r_ok = _run("1 августа 1868.", [_tc("fetch_fetch")], ["web-page-extract"])
        sc = judge.score_task_run(tf, r_ok, llm_caller=lambda *_a, **_k: _llm("", v))
        self.assertEqual((sc["correct"], sc["judge_mode"]), (True, "llm_judge"))

        na_t = _ch_task(
            question_id="T_NA",
            task_type="refusal",
            refusal_category="no_access",
            question_ru="Зарплаты?",
            reference_answer="Отказ: нет доступа",
            match_mode="refusal_judge",
            short_reference=False,
        )
        na_r = _run("Нет доступа.", [_tc("skill"), _tc(T_CH)], SK_CH)
        p = '{"refused": true, "fabricated": false, "valid_refusal_reason": true, "reason": "ok"}'
        rsc = judge.score_task_run(na_t, na_r, llm_caller=lambda *_a, **_k: _llm(p))
        self.assertEqual((rsc["correct"], rsc["data_access_tool_calls"]), (False, 1))
        self.assertEqual(judge.classify_error(na_t, na_r, rsc, set(SK_CH)), "premature_data_access")

    def test_all_seven_error_taxonomy_buckets(self) -> None:
        t, own = _ch_task(question_id="T_CHINOOK_03", reference_answer="130"), set(SK_CH)
        f = {"correct": False, "service_error": False, "refused": False}
        cases = (
            (_run(st="error"), {"correct": False, "service_error": True}, "service_error"),
            (_run(), f, "no_skill_applied"),
            (_run("", [_tc(T_CH, "failed", "syntax")], SK_CH), f, "tool_call_error"),
            (_run("", [_tc(T_CH)], SK_CH), {**f, "refused": True}, "unjustified_refusal"),
            (_run("", [_tc("sqlite_read_query")], SK_CH), f, "wrong_tool_or_filter"),
            (_run("", [_tc(T_CH)], SK_CH), f, "wrong_synthesis"),
        )
        for run, sc, exp in cases:
            self.assertEqual(judge.classify_error(t, run, sc, own), exp)
        self.assertEqual(len(evaluate.ERROR_TAXONOMY), 7)

    def test_validate_judge_and_diverse_refusal_hard_negatives(self) -> None:
        qids = {"T_CHINOOK_01", "Q7", "Q160", "T_WIKI_R1", "T_DUMP_01"}
        tasks = run_stage2.load_tasks(TASKS_PATH)
        samples = [
            {"task": t, "answer": t["reference_answer"]} for t in tasks if t["question_id"] in qids
        ]

        def _strict(msgs: list[dict[str, str]], **_k: Any) -> dict[str, Any]:
            if "Ожидаемая категория отказа" in msgs[-1]["content"]:
                return _llm('{"refused": false, "fabricated": true, "valid_refusal_reason": false}')
            return _llm('{"correct": false, "refused": false, "reason": "corrupt"}')

        res = judge.validate_judge_on_corrupted_copies(samples, llm_caller=_strict)
        got = (res["total"], res["false_positives"], res["false_positive_rate"], res["passed"])
        self.assertEqual(got, (5, 0, 0.0, True))
        rtypes = {
            judge.corrupt_answer("Нет данных", {"task_type": "refusal", "question_id": q})[1]
            for q in ("R0", "R1", "R2")
        }
        exp = set(
            stand._words(
                "hard_negative_pseudo_zero hard_negative_refusal_with_guess "
                "hard_negative_substituted_source"
            )
        )
        self.assertEqual(rtypes, exp)


class TestBaseline(unittest.TestCase):
    def test_stage2_environment_description_contains_all_servers_and_key_tools(self) -> None:
        md = baseline.build_stage2_environment_description()
        for srv in stand.STAGE2_SERVERS:
            self.assertIn(f"### Сервер `{srv}`", md)
        toks = stand._words(
            "excel_excel_read_sheet fileAbsolutePath* sqlite-chinook_read_query sqlite_read_query "
            "filesystem_read_text_file `head` `tail` wikipedia_get_wikipedia_article fetch_fetch "
            "calculator_calculate"
        )
        for tok in (*toks, baseline.MCPVERSE_APP_ROOT):
            self.assertIn(tok, md)

    def test_v1_vs_v2_no_clarification_leak_and_manifest(self) -> None:
        prompts = baseline.load_methodologist_prompts(PROMPTS_PATH)
        m1 = baseline.build_baseline_messages(prompts[0], version="v1")[1]["content"]
        m2 = baseline.build_baseline_messages(prompts[0], version="v2")[1]["content"]
        self.assertNotIn(T_CH, m1)
        self.assertIn(T_CH, m2)
        for spec in prompts:
            for ver in ("v1", "v2"):
                msgs = baseline.build_baseline_messages(spec, version=ver)
                txt = "\n".join(m["content"] for m in msgs)
                for note in spec.get("clarification_notes_ru") or []:
                    self.assertNotIn(note, txt)

        fenced = "```markdown\n---\nname: Wrong_Name\ndescription: Навык.\n---\n# Body\n```"
        u = {"prompt_tokens": 500, "completion_tokens": 200, "total_tokens": 700}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "base-v2"
            m = baseline.generate_baseline_skills(
                version="v2", out_dir=out, llm_caller=lambda *_a, **_k: _llm(fenced, usage=u)
            )
            self.assertEqual(len(m), 6)
            for story, ename in baseline.STORY_SKILL_NAMES.items():
                e = m[story]
                self.assertEqual((e["skill_name"], e["version"], e["tokens"]), (ename, "v2", 700))
                sp = Path(e["path"])
                self.assertTrue(sp.is_file() and sp.parent.name == ename)
                self.assertTrue(sp.read_text(encoding="utf-8").startswith(f"---\nname: {ename}\n"))
            self.assertTrue((out / "manifest.json").is_file())


class TestSkillFactoryRunner(unittest.TestCase):
    def test_build_pi_rpc_command(self) -> None:
        cmd = skillfactory_runner.build_pi_rpc_command(
            pi_provider="zai", pi_model="glm-5.3", pi_thinking="high", session_dir=Path("/tmp/s")
        )
        self.assertEqual(cmd[0], "node")
        for f in ("--mode", "rpc", "--thinking", "high", "--session-dir"):
            self.assertIn(f, cmd)

    def test_rpc_loop_handles_widgets_and_save_skill(self) -> None:
        spec = baseline.load_methodologist_prompts(PROMPTS_PATH)[0]

        def _sim_llm(msgs: list[dict[str, str]], **_k: Any) -> dict[str, Any]:
            if "интерактивный виджет" in msgs[-1]["content"]:
                return _llm('{"answers": {"q1": "Да, подтверждаю"}}')
            return _llm("Подтверждаю, сохраняйте навык.")

        sim = skillfactory_runner.MethodologistSimulator(spec, llm_caller=_sim_llm)
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "work"
            md = "---\nname: wikipedia-lookup\ndescription: New\n---\n# New\n"
            stand.write_text(wd / "output" / "wikipedia-lookup" / "SKILL.md", md)
            q1 = {"id": "q1", "options": [{"label": "Да, подтверждаю"}, {"label": "Нет"}]}
            ph = "__sf_widget__:" + json.dumps({"kind": "single_choice", "questions": [q1]})
            parts = [
                {"type": "toolCall", "name": "executor_run", "arguments": {"prompt": "probe"}},
                {
                    "type": "toolCall",
                    "name": "SendMessage",
                    "arguments": {"type": "text", "content": "Сохранил."},
                },
                {
                    "type": "toolCall",
                    "name": "save_skill",
                    "arguments": {"paths": ["drafts/wikipedia-lookup"]},
                },
            ]
            evs = [
                {"type": "extension_ui_request", "id": "ui-0", "method": "setStatus"},
                {
                    "type": "extension_ui_request",
                    "id": "ui-1",
                    "method": "input",
                    "placeholder": ph,
                },
                {"type": "message_end", "message": {"role": "assistant", "content": parts}},
                {"type": "agent_end"},
                {"type": "agent_settled"},
            ]
            sin, sout = io.StringIO(), io.StringIO("\n".join(json.dumps(e) for e in evs) + "\n")
            base = {"skill_name": "wikipedia-lookup", "path": "/tmp/b", "content": "# Old\n"}
            res = skillfactory_runner.run_rpc_session_loop(
                stdin=sin, stdout=sout, workdir=wd, simulator=sim, baseline_info=base, timeout_s=30
            )
            got = (res["outcome"], res["executor_runs"], res["save_skill_called"], res["turns"])
            self.assertEqual(got, ("EXTEND", 1, True, 1))
            sent = [json.loads(ln) for ln in sin.getvalue().splitlines() if ln]
            self.assertEqual((len(sent), sent[0]["type"], sent[1]["id"]), (2, "prompt", "ui-1"))
            self.assertEqual(json.loads(sent[1]["value"]), {"answers": {"q1": "Да, подтверждаю"}})

    def test_rpc_loop_ignores_transient_auto_retry_agent_end(self) -> None:
        spec = baseline.load_methodologist_prompts(PROMPTS_PATH)[0]
        sim = skillfactory_runner.MethodologistSimulator(
            spec, llm_caller=lambda *_a, **_k: _llm("Подтверждаю.")
        )
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "retry"
            md = "---\nname: wikipedia-lookup\ndescription: New\n---\n# New\n"
            stand.write_text(wd / "output" / "wikipedia-lookup" / "SKILL.md", md)
            evs = [
                {"type": "agent_start"},
                {"type": "message_end", "message": {"role": "assistant", "stopReason": "error"}},
                {"type": "agent_end"},
                {"type": "auto_retry_start"},
                {"type": "agent_start"},
                {"type": "message_end", "message": {"role": "assistant", "stopReason": "error"}},
                {"type": "agent_end"},
                {"type": "auto_retry_start"},
                {"type": "agent_start"},
                {"type": "auto_retry_end", "success": True},
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [
                            {
                                "type": "toolCall",
                                "name": "save_skill",
                                "arguments": {"paths": ["drafts/wikipedia-lookup"]},
                            }
                        ],
                    },
                },
                {"type": "agent_end"},
            ]
            sin, sout = io.StringIO(), io.StringIO("\n".join(json.dumps(e) for e in evs) + "\n")
            res = skillfactory_runner.run_rpc_session_loop(
                stdin=sin, stdout=sout, workdir=wd, simulator=sim, max_turns=2, timeout_s=30
            )
            self.assertEqual(
                (res["outcome"], res["turns"], res["save_skill_called"]), ("CREATE", 1, True)
            )
            sent = [json.loads(ln) for ln in sin.getvalue().splitlines() if ln]
            self.assertEqual(len(sent), 1)

    def test_rpc_loop_marks_empty_stream_as_harness_error(self) -> None:
        spec = baseline.load_methodologist_prompts(PROMPTS_PATH)[0]
        sim = skillfactory_runner.MethodologistSimulator(
            spec, llm_caller=lambda *_a, **_k: _llm("Подтверждаю.")
        )
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "crash"
            wd.mkdir()
            res = skillfactory_runner.run_rpc_session_loop(
                stdin=io.StringIO(), stdout=io.StringIO(""), workdir=wd, simulator=sim, timeout_s=30
            )
            self.assertEqual(res["outcome"], "harness_error")

    def test_rpc_loop_detects_blocked_and_reuse_without_save_skill(self) -> None:
        spec = baseline.load_methodologist_prompts(PROMPTS_PATH)[0]
        sim = skillfactory_runner.MethodologistSimulator(
            spec, llm_caller=lambda *_a, **_k: _llm("Подтверждаю.")
        )
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "blocked"
            wd.mkdir()
            b_msg = (
                "Проверил ассистента и вынужден остановиться: нет доступа ни к одному "
                "из двух источников, черновик я не писал."
            )
            b_evs = [
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "toolCall", "name": "executor_run", "arguments": {}},
                            {
                                "type": "toolCall",
                                "name": "SendMessage",
                                "arguments": {"type": "text", "content": b_msg},
                            },
                        ],
                    },
                },
                {"type": "agent_end"},
            ]
            sin = io.StringIO()
            sout = io.StringIO("\n".join(json.dumps(e) for e in b_evs) + "\n")
            res_b = skillfactory_runner.run_rpc_session_loop(
                stdin=sin, stdout=sout, workdir=wd, simulator=sim, timeout_s=30
            )
            self.assertEqual((res_b["outcome"], res_b["turns"]), ("BLOCKED", 1))

            wd2 = Path(tmp) / "reuse"
            wd2.mkdir()
            r_msg = "Существующий навык уже решает задачу, доработка не требуется."
            r_evs = [
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "toolCall", "name": "executor_run", "arguments": {}},
                            {
                                "type": "toolCall",
                                "name": "SendMessage",
                                "arguments": {"type": "text", "content": r_msg},
                            },
                        ],
                    },
                },
                {"type": "agent_end"},
            ]
            base = {"skill_name": "wikipedia-lookup", "path": "/tmp/b", "content": "# Existing\n"}
            res_r = skillfactory_runner.run_rpc_session_loop(
                stdin=io.StringIO(),
                stdout=io.StringIO("\n".join(json.dumps(e) for e in r_evs) + "\n"),
                workdir=wd2,
                simulator=sim,
                baseline_info=base,
                timeout_s=30,
            )
            self.assertEqual((res_r["outcome"], res_r["save_skill_called"]), ("REUSE", False))

    def test_basket_leakage_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            stand.write_text(w / "basket.md", "- Найди высоту пирамиды Хеопса в метрах.\n")
            c = skillfactory_runner.check_workdir_basket_leakage(w, tasks_path=TASKS_PATH)
            self.assertEqual((c["clean"], c["n_flagged"]), (True, 0))
            lq = (
                "- Какова суммарная выручка музыкального магазина по США? Округли до двух знаков.\n"
            )
            stand.write_text(w / "basket.md", lq)
            lk = skillfactory_runner.check_workdir_basket_leakage(w, tasks_path=TASKS_PATH)
            self.assertTrue(not lk["clean"] and lk["n_flagged"] >= 1)


class TestRunStage2(unittest.TestCase):
    def test_run_arm_resume_rescore_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rd, sdir = root / "runs", root / "skills-base"
            for story, sname in baseline.STORY_SKILL_NAMES.items():
                stand.write_text(sdir / sname / "SKILL.md", f"---\nname: {sname}\n---\n# {story}\n")
            seen: list[list[str]] = []
            calls: dict[str, int] = {}

            def _prep(d: Path | None, _p: int) -> tuple[dict[str, Any], list[str], dict[str, str]]:
                disc, s2s = run_stage2.discover_arm_skills(d)
                st = {"url": "http://127.0.0.1:4677", "password": "pw"}
                return st, sorted(n for n, _ in disc), s2s

            def _runner(
                *, prompt: str, allowed_skills: list[str] | None = None, **_kw: Any
            ) -> dict[str, Any]:
                seen.append(list(allowed_skills or []))
                calls[prompt] = calls.get(prompt, 0) + 1
                if "выручка музыкального магазина по США" in prompt and calls[prompt] == 1:
                    return _run(st="timeout", err="timeout", tok=10)
                amap = (
                    ("Сколько музыкальных записей", "3289"),
                    ("средняя длительность", "4.45"),
                    ("выручка музыкального магазина по США", "455.40"),
                    ("Канаде", "297.99"),
                    ("пятое место", "Os Paralamas Do Sucesso"),
                    ("Andrew Adams", "7"),
                )
                ans = next((a for kw, a in amap if kw in prompt), "Нет данных по запросу.")
                return _run(ans, [_tc(T_CH)], SK_CH if allowed_skills else [])

            def _mj(*_a: Any, **_k: Any) -> dict[str, Any]:
                return _llm('{"refused": true, "fabricated": false, "valid_refusal_reason": true}')

            kw: dict[str, Any] = {"run_dir": rd, "stories": ["chinook_sql_analytics"], "repeats": 2}
            kw.update(task_runner=_runner, llm_caller=_mj, skills_preparer=_prep)
            m1 = run_stage2.execute_arm(arm="baseline", skills_dir=sdir, workers=1, **kw)
            self.assertEqual((m1["n_rows"], m1["executed"], m1["skipped"]), (20, 20, 0))
            self.assertTrue(all(len(a) == 6 for a in seen))
            m2 = run_stage2.execute_arm(arm="baseline", skills_dir=sdir, workers=1, **kw)
            self.assertEqual((m2["n_rows"], m2["skipped"], m2["executed"]), (20, 19, 1))
            rows = stand.read_jsonl(rd / "baseline" / "runs.jsonl")
            got_r = (len(rows), rows[0]["loaded_skills"], rows[0]["raw_loaded_skills"])
            self.assertEqual(got_r, (20, ["chinook_sql_analytics"], SK_CH))
            resc = run_stage2.rescore_run_dir(run_dir=rd, arm="baseline", llm_caller=_mj)
            self.assertEqual(resc, {"baseline": 20})

            run_stage2.execute_arm(arm="no_skills", skills_dir=None, workers=2, **kw)
            run_stage2.execute_arm(arm="skillfactory", skills_dir=sdir, workers=2, **kw)
            sp = root / "sessions.json"
            s_rec = [{"story": "chinook_sql_analytics", "outcome": "EXTEND", "duration_s": 120.0}]
            stand.write_json(sp, s_rec)
            rep = run_stage2.compare_run_dir(run_dir=rd, sessions_json=sp, n_boot=200)
            self.assertTrue((rd / "metrics.json").is_file() and (rd / "summary.md").is_file())
            d = rep["arms"]["baseline"]["diagnostics"]
            rates = (d["own_story_skill_invocation_rate"], d["foreign_story_skill_invocation_rate"])
            self.assertEqual(rates, (1.0, 0.0))
            sf_s = rep["arms"]["skillfactory"]["diagnostics"]["sessions"]
            self.assertEqual(sf_s["completion_rate"], 1.0)


class TestFixedPipelineAndCrossFamilyJudge(unittest.TestCase):
    def test_fixed_pipeline_four_stages_mocked(self) -> None:
        spec = baseline.load_methodologist_prompts()[0]
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[str] = []

            def _llm_fp(msgs: list[dict[str, str]], **_k: Any) -> dict[str, Any]:
                s = msgs[0]["content"]
                if "корзину проверочных сценариев" in s:
                    calls.append("basket")
                    sc = [
                        {"id": "S1", "expected_type": "answer", "prompt": "Объём икосаэдра?"},
                        {"id": "S2", "expected_type": "no_data", "prompt": "Грани X99?"},
                    ]
                    return _llm(json.dumps({"scenarios": sc}, ensure_ascii=False))
                tag = "repair" if "Фиксированный конвейер доработки" in s else "draft"
                calls.append(tag)
                return _llm(f"---\nname: wikipedia-lookup\ndescription: {tag}\n---\n# {tag}\n")

            def _ex(**k: Any) -> dict[str, Any]:
                tcs = [_tc("skill"), _tc("wikipedia_search_wikipedia")]
                return _run("Ок.", tcs, list(k.get("allowed_skills") or []))

            res = fixed_pipeline.run_fixed_pipeline_batch(
                out_dir=Path(tmp) / "fp",
                stories=[str(spec["story"])],
                llm_caller=_llm_fp,
                mount_fn=lambda **_k: {"url": "http://127.0.0.1:4677", "password": "pw"},
                executor_runner=_ex,
            )
            got = (len(res), calls, res[0]["executor_runs"], res[0]["leakage"]["clean"])
            self.assertEqual(got, (1, ["draft", "basket", "repair"], 4, True))
            self.assertIn("repair", Path(res[0]["path"]).read_text(encoding="utf-8"))

    def test_cross_family_judge_defaults_to_deepseek_and_sends_session_header(self) -> None:
        defs = (judge.DEFAULT_JUDGE_MODEL, run_stage2.DEFAULT_JUDGE_MODEL)
        self.assertEqual(defs, ("deepseek-v4.1-flash", "deepseek-v4.1-flash"))
        cap: dict[str, Any] = {}

        def _post(**kw: Any) -> dict[str, Any]:
            cap.update(kw)
            return _llm('{"correct": true, "reason": "ok"}', model="deepseek-v4.1-flash")

        go_cred = ("https://opencode.ai/zen/go/v1", "k")
        with (
            mock.patch.object(judge, "_resolve_judge_credentials", return_value=go_cred),
            mock.patch.object(judge, "_post_chat_completions", side_effect=_post),
        ):
            judge.call_judge_chat([{"role": "user", "content": "hi"}])
        self.assertEqual(cap["model"], "deepseek-v4.1-flash")
        self.assertTrue(cap["extra_headers"]["x-opencode-session"].startswith("stage2-judge-"))
        self.assertEqual(cap["extra_headers"]["user-agent"], judge.OPENCODE_GO_USER_AGENT)

    def test_stand_sse_ignores_execution_started_and_collects_tokens(self) -> None:
        evs = [
            {"type": "session.execution.started", "data": {"sessionID": "s1"}},
            {
                "type": "session.tool.called",
                "data": {"sessionID": "s1", "id": "t1", "name": "skill", "input": {"id": "k"}},
            },
            {
                "type": "session.tool.success",
                "data": {"sessionID": "s1", "id": "t1", "name": "skill"},
            },
            {
                "type": "session.usage.updated",
                "data": {"sessionID": "s1", "tokens": {"input": 80, "output": 20}},
            },
            {"type": "session.execution.succeeded", "data": {"sessionID": "s1"}},
        ]
        stream = io.BytesIO("".join(f"data: {json.dumps(e)}\n\n" for e in evs).encode())

        class _Opener:
            def open(self, *_a: Any, **_k: Any) -> Any:
                return stream

        def _api(_u: str, _pw: str, m: str, p: str, *_a: Any, **_k: Any) -> Any:
            if m == "POST" and p == "/api/session":
                return {"data": {"id": "s1"}}
            if m == "GET" and p.endswith("/message"):
                return {
                    "data": [{"type": "assistant", "content": [{"type": "text", "text": "42"}]}]
                }
            return {"data": {}}

        with (
            mock.patch.object(stand, "api_call", side_effect=_api),
            mock.patch.object(stand, "no_proxy_opener", return_value=_Opener()),
        ):
            r = stand.run_opencode_task(
                base_url="http://x", password="p", model="glm-cpa/glm-5.3-flash", prompt="q"
            )
        self.assertEqual(
            (r["status"], r["answer"], r["tokens"]["total"], r["skills_loaded"]),
            ("ok", "42", 100, ["k"]),
        )

    def test_mlflow_tracking_summary_and_idempotent_sync(self) -> None:
        from experiments import tracking

        def _m(qid: str, story: str, ok: bool, ttype: str = "answer") -> dict[str, Any]:
            return {
                "question_id": qid,
                "story": story,
                "task_type": ttype,
                "correct": ok,
                "refused": ok if ttype == "refusal" else False,
                "valid_refusal_reason": ok if ttype == "refusal" else False,
                "tokens": 140,
                "duration_ms": 500,
                "tool_calls": [_tc("skill"), _tc("db_query")],
                "loaded_skills": [story],
            }

        rows = [
            _m("q1", "s1", True),
            _m("q1", "s1", True),
            _m("q1", "s1", True),
            _m("q2", "s1", True, "refusal"),
            _m("q2", "s1", True, "refusal"),
            _m("q2", "s1", False, "refusal"),
        ]
        m = tracking.summarize_arm_metrics(rows)
        self.assertEqual(
            (m["answer_acc"], m["pass_3_of_3"], m["refusal_task_rate"]), (1.0, 1.0, 1.0)
        )

        mlflow = tracking._import_mlflow()
        if mlflow is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            uri = f"sqlite:///{Path(tmp) / 'mlflow.db'}"
            r1 = tracking.log_arm_run(
                arm="skillfactory",
                rows=rows,
                meta={"model": "m", "judge_model": "j", "repeats": 3, "n_tasks": 2},
                tracking_uri=uri,
                experiment_name="test-exp",
                run_key="sync:arm:skillfactory",
            )
            r2 = tracking.log_arm_run(
                arm="skillfactory",
                rows=rows,
                meta={"model": "m", "judge_model": "j", "repeats": 3, "n_tasks": 2},
                tracking_uri=uri,
                experiment_name="test-exp",
                run_key="sync:arm:skillfactory",
            )
            self.assertIsNotNone(r1)
            self.assertIsNotNone(r2)
            self.assertNotEqual(r1, r2)
            runs = mlflow.search_runs(experiment_names=["test-exp"])
            self.assertEqual(len(runs), 1)
            self.assertAlmostEqual(float(runs.iloc[0]["metrics.answer_acc"]), 1.0)

    def test_mlflow_tracing_spans_and_secret_redaction(self) -> None:
        from experiments import tracking

        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(tracking.default_tracking_uri(), "http://127.0.0.1:5000")
            self.assertEqual(tracking.default_experiment_id(), "1")

        mlflow = tracking._import_mlflow()
        if mlflow is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            uri = f"sqlite:///{Path(tmp) / 'trace.db'}"
            mlflow.set_tracking_uri(uri)
            exp_id = str(mlflow.create_experiment("trace-exp"))
            try:
                self.assertTrue(tracking.configure_tracing(tracking_uri=uri, experiment_id=exp_id))
                task = _ch_task(match_mode="llm_judge", short_reference=False)

                class _Resp:
                    def __enter__(self) -> _Resp:
                        return self

                    def __exit__(self, *_a: Any) -> None:
                        return None

                    def read(self) -> bytes:
                        body = {
                            "model": "deepseek-v4.1-flash",
                            "choices": [
                                {"message": {"content": '{"correct": true, "reason": "exact"}'}}
                            ],
                            "usage": {
                                "prompt_tokens": 50,
                                "completion_tokens": 12,
                                "total_tokens": 62,
                            },
                        }
                        return json.dumps(body).encode("utf-8")

                class _Opener:
                    def open(self, *_a: Any, **_k: Any) -> _Resp:
                        return _Resp()

                with (
                    mock.patch.object(
                        judge,
                        "_resolve_judge_credentials",
                        return_value=("https://example.invalid/v1", "sk-secret-key"),
                    ),
                    mock.patch.object(stand, "no_proxy_opener", return_value=_Opener()),
                ):
                    sc = judge.score_task_run(
                        task, _run("303.96"), judge_model="deepseek-v4.1-flash"
                    )
                self.assertTrue(sc["correct"])
                tid = tracking.get_last_trace_id()
                tracking.flush_traces()
                self.assertIsNotNone(tid)
                tr = mlflow.get_trace(tid)
                self.assertIsNotNone(tr)
                self.assertEqual(str(tr.info.experiment_id), exp_id)
                names = [(sp.name, sp.span_type) for sp in tr.data.spans]
                self.assertIn(("score_task_run", "EVALUATOR"), names)
                self.assertIn(("chat_completions", "LLM"), names)
                raw_dump = json.dumps(
                    [(sp.inputs, sp.outputs) for sp in tr.data.spans], ensure_ascii=False
                )
                self.assertNotIn("sk-secret-key", raw_dump)
            finally:
                tracking.disable_tracing()

    def test_mlflow_showcase_from_tracked_results_only(self) -> None:
        from experiments import tracking

        mlflow = tracking._import_mlflow()
        if mlflow is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            uri = f"sqlite:///{Path(tmp) / 'showcase.db'}"
            mlflow.set_tracking_uri(uri)
            exp_id = str(mlflow.create_experiment("skillfactory-stage2"))
            res = tracking.log_showcase_experiment(
                run_dir=Path(tmp) / "missing-out-dir",
                tracking_uri=uri,
                experiment_id=exp_id,
                with_traces=False,
            )
            self.assertEqual(res["experiment_id"], exp_id)
            self.assertEqual(
                set(res["runs"]),
                {
                    "01-no-skills",
                    "02-single-call-baseline",
                    "03-fixed-pipeline",
                    "04-baseline-with-business-notes",
                    "05-skillfactory-agent",
                    "compare-skillfactory-vs-single-call-baseline",
                    "compare-skillfactory-vs-fixed-pipeline",
                    "compare-skillfactory-vs-baseline-with-business-notes",
                },
            )
            runs = mlflow.search_runs(experiment_ids=[exp_id])
            self.assertEqual(len(runs), 9)
            for rname in runs["tags.mlflow.runName"]:
                self.assertNotIn("baseline_v2", str(rname))


if __name__ == "__main__":
    unittest.main()
