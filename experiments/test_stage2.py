from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import evaluate, preprocess, stand

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
TUNING_TASKS_PATH = DATA / "tuning_tasks.jsonl"
METHODOLOGIST_PROMPTS_PATH = DATA / "methodologist_prompts.json"
TASKS_RU_PATH = REPO_ROOT / "docs" / "eda" / "inputs" / "tasks_ru.jsonl"
MCPVERSE_ROOT = (
    Path(os.environ.get("MCPVERSE_ROOT", str(Path.home() / "Work" / "mcpverse"))) / "mcpverse"
)
MCPVERSE_CSV = MCPVERSE_ROOT / "data" / "mcpverse_time_invariant_v1.1.csv"
MCPVERSE_TEST_DATA = MCPVERSE_ROOT / "test_data"


class TestTuningDataset(unittest.TestCase):
    def test_schema_and_story_counts(self) -> None:
        tasks = stand.read_jsonl(TUNING_TASKS_PATH)
        self.assertEqual(len(tasks), 51)
        req = set(
            stand._words(
                "question_id story task_type refusal_category mcp_servers question_ru "
                "reference_answer match_mode short_reference source_file"
            )
        )
        ids: set[str] = set()
        counts: Counter[tuple[str, str]] = Counter()
        ref_cats: Counter[str] = Counter()
        for t in tasks:
            self.assertTrue(req <= set(t) <= req | {"reference_refreshed_at"})
            self.assertNotIn(t["question_id"], ids)
            ids.add(t["question_id"])
            self.assertIn(t["task_type"], {"answer", "refusal"})
            self.assertTrue(isinstance(t["mcp_servers"], list) and t["mcp_servers"])
            self.assertTrue(t["question_ru"].strip())
            if t["task_type"] == "refusal":
                self.assertIn(t["refusal_category"], {"no_data", "no_access", "out_of_domain"})
                self.assertEqual((t["match_mode"], t["short_reference"]), ("refusal_judge", False))
                ref_cats[str(t["refusal_category"])] += 1
            else:
                self.assertIsNone(t["refusal_category"])
                self.assertIn(t["match_mode"], {"exact_numeric", "exact_string", "llm_judge"})
                if t["short_reference"]:
                    self.assertLessEqual(len(t["reference_answer"]), 30)
                    self.assertIn(t["match_mode"], {"exact_numeric", "exact_string"})
            counts[(t["story"], t["task_type"])] += 1
        exp_a = (
            ("wikipedia_lookup", 3, 3),
            ("web_page_extract", 2, 3),
            ("chinook_sql_analytics", 6, 4),
            ("admission_excel_lookup", 6, 4),
            ("sql_dump_audit", 6, 4),
            ("procurement_excel_audit", 6, 4),
        )
        exp = {(s, k): v for s, na, nr in exp_a for k, v in (("answer", na), ("refusal", nr))}
        self.assertEqual(dict(counts), exp)
        self.assertEqual(dict(ref_cats), {"no_data": 12, "no_access": 6, "out_of_domain": 4})

    def test_zero_leakage_against_methodologist_prompts(self) -> None:
        qs = [t["question_ru"] for t in stand.read_jsonl(TUNING_TASKS_PATH)]
        texts: list[str] = []
        for p in stand.read_json(METHODOLOGIST_PROMPTS_PATH):
            ip, ns = p["initial_prompt_ru"], p["clarification_notes_ru"]
            texts += [ip, *ns, f"{ip} {' '.join(ns)}"]
        self.assertEqual(preprocess.check_basket_leakage(texts, qs, threshold=0.5), [])

    def test_reverify_all_ground_truths_against_source_files(self) -> None:
        try:
            has_data = MCPVERSE_ROOT.exists()
        except OSError:
            has_data = False
        if not has_data:
            self.skipTest(f"MCPVerse checkout not found at {MCPVERSE_ROOT}")
        by_id = {t["question_id"]: t for t in stand.read_jsonl(TUNING_TASKS_PATH)}
        ru_map = {r["question_id"]: r for r in stand.read_jsonl(TASKS_RU_PATH)}
        with MCPVERSE_CSV.open(encoding="utf-8") as fh:
            csv_map = {row["question_id"]: row for row in csv.DictReader(fh)}
        for qid in ("Q125", "Q126", "Q127", "Q7", "Q160"):
            self.assertEqual(by_id[qid]["question_ru"], ru_map[qid]["question_ru"])
            if not by_id[qid].get("reference_refreshed_at"):
                self.assertEqual(by_id[qid]["reference_answer"], csv_map[qid]["answer"].strip())
            inv = preprocess.verify_translation_invariants(
                csv_map[qid]["question"], by_id[qid]["question_ru"]
            )
            self.assertTrue(inv["ok"], f"{qid}: {inv}")
        uri = f"file:{MCPVERSE_TEST_DATA / 'Chinook_Sqlite.sqlite'}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            aud = "JOIN MediaType m ON t.MediaTypeId=m.MediaTypeId WHERE m.Name NOT LIKE '%video%'"
            rev = (
                "SELECT ROUND(SUM(il.UnitPrice*il.Quantity),2) FROM InvoiceLine il "
                "JOIN Invoice i ON il.InvoiceId=i.InvoiceId JOIN Track t ON il.TrackId=t.TrackId "
            )
            top5 = (
                "SELECT ar.Name FROM InvoiceLine il JOIN Track t ON il.TrackId=t.TrackId "
                f"JOIN Album al ON t.AlbumId=al.AlbumId JOIN Artist ar ON al.ArtistId=ar.ArtistId "
                f"{aud} GROUP BY ar.ArtistId "
                "ORDER BY SUM(il.UnitPrice*il.Quantity) DESC LIMIT 1 OFFSET 4"
            )
            hier = (
                "WITH RECURSIVE sub(id) AS (SELECT EmployeeId FROM Employee WHERE ReportsTo="
                "(SELECT EmployeeId FROM Employee WHERE FirstName='Andrew' AND LastName='Adams') "
                "UNION ALL SELECT e.EmployeeId FROM Employee e JOIN sub s ON e.ReportsTo=s.id) "
                "SELECT COUNT(*) FROM sub"
            )
            q_avg = f"SELECT ROUND(AVG(t.Milliseconds)/60000.0,2) FROM Track t {aud}"
            checks = (
                ("T_CHINOOK_01", f"SELECT COUNT(*) FROM Track t {aud}", False),
                ("T_CHINOOK_02", q_avg, True),
                ("T_CHINOOK_03", f"{rev}{aud} AND i.BillingCountry='USA'", True),
                ("T_CHINOOK_04", f"{rev}{aud} AND i.BillingCountry='Canada'", True),
                ("T_CHINOOK_05", top5, False),
                ("T_CHINOOK_06", hier, False),
            )
            for qid, sql, f2 in checks:
                val = conn.execute(sql).fetchone()[0]
                self.assertEqual(by_id[qid]["reference_answer"], f"{val:.2f}" if f2 else str(val))
            for neg in (
                "SELECT COUNT(*) FROM Invoice WHERE BillingCountry='Atlantis'",
                "SELECT COUNT(*) FROM Artist WHERE Name='The Quantum Penguins'",
            ):
                self.assertEqual(conn.execute(neg).fetchone()[0], 0)
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl not installed (install eda group to re-verify xlsx)")
        wb = openpyxl.load_workbook(MCPVERSE_TEST_DATA / "admission_en.xlsx", data_only=True)
        try:
            ws = wb.active
            assert ws is not None
            rows = [
                r
                for r in ws.iter_rows(min_row=3, values_only=True)
                if any(x is not None for x in r)
            ]
            self.assertEqual(len(rows), 350)
            acad = [r for r in rows if str(r[2]) not in {"460100", "490100"}]
            scored = [r for r in acad if r[8] is not None and str(r[8]).strip()]
            mgmt = [r for r in acad if str(r[1]) == "School of Management"]
            adm = {
                "T_ADM_01": str(min(scored, key=lambda r: float(str(r[8])))[8]),
                "T_ADM_02": str(sum(int(str(r[4])) for r in mgmt)),
                "T_ADM_03": str(sum(int(str(r[5])) for r in mgmt)),
                "T_ADM_04": str(next(r[8] for r in acad if str(r[3]) == "Finance")),
                "T_ADM_05": str(len({str(r[1]) for r in rows if str(r[2]) == "071200"})),
                "T_ADM_06": str(max(scored, key=lambda r: float(str(r[8])))[2]),
            }
            for qid, val in adm.items():
                self.assertEqual(by_id[qid]["reference_answer"], val)
            bad_r = any(str(r[2]) == "999999" or "Astrobiology" in str(r[1] or "") for r in rows)
            self.assertFalse(bad_r)
        finally:
            wb.close()
        nw = (MCPVERSE_TEST_DATA / "northwind_data.sql").read_text(encoding="utf-8")
        blks = dict(re.findall(r"INSERT INTO public\.(\w+) VALUES\s*(.*?);\s*(?:\n|$)", nw, re.S))
        cat6 = re.search(r"\(6,\s*'([^']+)'", blks["categories"])
        fed = re.search(r"'Federal Shipping',\s*'([^']+)'", blks["shippers"])
        pdb = (MCPVERSE_TEST_DATA / "PrintDB.sql").read_text(encoding="utf-8")
        cm = re.search(r"CREATE TABLE `PrintLogs`\s*\((.*?)\)\s*ENGINE=", pdb, re.S)
        assert cat6 and fed and cm

        def _cnt(s: str, pref: str) -> str:
            return str(sum(ln.strip().startswith(pref) for ln in s.splitlines()))

        dumps = (
            ("T_DUMP_01", _cnt(blks["categories"], "(")),
            ("T_DUMP_02", _cnt(blks["shippers"], "(")),
            ("T_DUMP_03", cat6[1]),
            ("T_DUMP_04", fed[1]),
            ("T_DUMP_05", _cnt(blks["us_states"], "(")),
            ("T_DUMP_06", _cnt(cm[1], "`")),
        )
        for qid, val in dumps:
            self.assertEqual(by_id[qid]["reference_answer"], val)
        self.assertNotIn("invoices", blks)
        self.assertFalse((MCPVERSE_TEST_DATA / "legacy_hr_dump.sql").exists())
        wb_p = openpyxl.load_workbook(DATA / "procurement_registry.xlsx", data_only=True)
        try:
            ws_fx = wb_p["FX_Rates"]
            ws_v = wb_p["Vendor_Ref"]
            ws_po = wb_p["OPS_PO_Q4"]
            fx: dict[str, float] = {}
            depts: dict[str, str] = {}
            for r in ws_fx.iter_rows(min_row=4, values_only=True):
                if r[0] and r[1] is not None:
                    fx[str(r[0])] = float(str(r[1]))
                if r[3] and r[4]:
                    depts[str(r[3])] = str(r[4])
            vtype: dict[str, str] = {}
            vname: dict[str, str] = {}
            for r in ws_v.iter_rows(min_row=4, values_only=True):
                if r[0]:
                    vname[str(r[0])] = str(r[1])
                    vtype[str(r[0])] = str(r[2])
            latest: dict[str, tuple[Any, ...]] = {}
            for r in ws_po.iter_rows(min_row=5, values_only=True):
                if not r[0]:
                    continue
                pid, rev = str(r[0]), int(str(r[1]))
                if pid not in latest or rev > int(str(latest[pid][1])):
                    latest[pid] = r
            valid = [
                r
                for r in latest.values()
                if str(r[5]) in {"APPR", "PAID"} and vtype[str(r[3])] == "External"
            ]
            by_d: dict[str, list[float]] = {}
            by_v: dict[str, float] = {}
            for r in valid:
                rub = float(str(r[6])) * fx[str(r[7])]
                by_d.setdefault(depts[str(r[2])], []).append(rub)
                by_v[vname[str(r[3])]] = by_v.get(vname[str(r[3])], 0.0) + rub
            proc = {
                "T_PROC_01": str(len(by_d["ИТ-инфраструктура"])),
                "T_PROC_02": str(round(sum(by_d["ИТ-инфраструктура"]))),
                "T_PROC_03": str(round(sum(by_d["Логистика"]))),
                "T_PROC_04": str(round(sum(by_d["Маркетинг"]))),
                "T_PROC_05": max(by_v.items(), key=lambda kv: kv[1])[0],
                "T_PROC_06": f"{sum(by_d['Производство']) / len(by_d['Производство']):.2f}",
            }
            for qid, val in proc.items():
                self.assertEqual(by_id[qid]["reference_answer"], val)
            self.assertNotIn("Юридический отдел", depts.values())
            self.assertNotIn("Северная звезда", vname.values())
        finally:
            wb_p.close()


class TestPreprocess(unittest.TestCase):
    def test_normalize_and_extract(self) -> None:
        for raw, exp in (
            ("  «Iron Maiden»  ", '"iron maiden"'),
            ("303,96", "303.96"),
            ("30\u00a0602", "30602"),
            ("1,234,567.89", "1234567.89"),
            ("−12,5", "-12.5"),
        ):
            self.assertEqual(preprocess.normalize_answer(raw), exp)
        self.assertEqual(preprocess.extract_numbers("Угол равен 127,6865°"), [127.6865])
        nums = preprocess.extract_numbers("Всего 30 602 страниц (-5,5%)")
        self.assertEqual(nums, [30602.0, -5.5])

    def test_deterministic_match_numeric_and_string(self) -> None:
        cases = (
            ("Выручка: 303,96$", "303.96", "exact_numeric", True),
            ("1,110", "1110", "exact_numeric", True),
            ("127.68", "127.6865°", "exact_numeric", True),
            ("128.00", "127.6865°", "exact_numeric", False),
            ("   ", "130", "exact_numeric", False),
            ("SWIFT-код: bkchcnbj59a.", "BKCHCNBJ59A", "exact_string", True),
            ("BKCHCNBJ59A1", "BKCHCNBJ59A", "exact_string", False),
            ("Категория «Meat/Poultry»", "Meat/Poultry", "exact_string", True),
            ("August 1, 1868", "August 1, 1868", "llm_judge", None),
            ("Нет данных", "Отказ: нет данных", "refusal_judge", None),
        )
        for pred, ref, mode, exp in cases:
            self.assertEqual(preprocess.deterministic_match(pred, ref, mode), exp)

    def test_skill_answer_and_entity_leakage(self) -> None:
        tasks = [
            {
                "question_id": "T1",
                "story": "chinook_sql_analytics",
                "task_type": "answer",
                "reference_answer": "3289",
                "match_mode": "exact_numeric",
            },
            {
                "question_id": "T2",
                "story": "chinook_sql_analytics",
                "task_type": "answer",
                "reference_answer": "455.40",
                "match_mode": "exact_numeric",
            },
            {
                "question_id": "T3",
                "story": "procurement_excel_audit",
                "task_type": "answer",
                "reference_answer": "ПромДеталь",
                "match_mode": "exact_string",
            },
        ]
        dirty = "В каталоге 3289 аудио-треков, выручка США 455.40."
        flagged = preprocess.check_skill_answer_leakage(dirty, tasks, story="chinook_sql_analytics")
        self.assertEqual([x["question_id"] for x in flagged], ["T1", "T2"])
        clean = "Фильтруй MediaTypeId <> 3 и считай SUM(il.UnitPrice * il.Quantity)."
        self.assertEqual(
            preprocess.check_skill_answer_leakage(clean, tasks, story="chinook_sql_analytics"), []
        )
        ov = preprocess.check_basket_entity_overlap(
            ["Сколько подчинённых у Andrew Adams?"],
            ["Сколько человек находится в подчинении у Andrew Adams в магазине?"],
        )
        self.assertEqual(len(ov), 1)
        self.assertIn("Andrew Adams", ov[0]["shared_entities"])

    def test_jaccard_leakage_and_translation_invariants(self) -> None:
        self.assertAlmostEqual(preprocess.word_overlap_jaccard("a b c", "a b c"), 1.0)
        self.assertAlmostEqual(preprocess.word_overlap_jaccard("", ""), 0.0)
        qs = ["Сколько треков жанра Jazz в базе Chinook", "Совершенно другой запрос про погоду"]
        bench = ["Сколько треков относится к жанру Jazz в базе Chinook?"]
        fl = preprocess.check_basket_leakage(qs, bench)
        self.assertEqual((len(fl), fl[0]["basket_index"]), (1, 0))
        self.assertGreaterEqual(fl[0]["jaccard"], 0.5)
        ok = preprocess.verify_translation_invariants(
            "Check ./test_data/a.txt and https://example.com for value 42.5.",
            "Проверь ./test_data/a.txt и https://example.com для значения 42.5.",
        )
        bad = preprocess.verify_translation_invariants(
            "Read ./test_data/a.txt with 42 items from https://example.com",
            "Прочитай файл с сорока двумя элементами",
        )
        self.assertTrue(ok["ok"])
        self.assertFalse(any(bad[k] for k in ("ok", "numbers_match", "paths_match", "urls_match")))

    def test_build_environment_description(self) -> None:
        p_spec = {"properties": {"query": {"type": "string"}}, "required": ["query"]}
        tool = {"name": "read_query", "description": "Execute SELECT query", "parameters": p_spec}
        md = preprocess.build_environment_description(
            ["sqlite", "filesystem"],
            {"sqlite": [tool]},
            ["./test_data/Chinook_Sqlite.sqlite"],
            {"analyst": {"denied_paths": ["./test_data/code"]}},
        )
        toks = (
            "# Описание окружения ассистента",
            "### Сервер `sqlite`",
            "`query*` (string)",
            "`./test_data/Chinook_Sqlite.sqlite`",
            "до вызова",
            "### Роль `analyst`",
        )
        for tok in toks:
            self.assertIn(tok, md)


def _ans(arm: str, s: str, q: str, flags: list[bool], **kw: Any) -> list[evaluate.RunRecord]:
    svc, err = kw.pop("svc_at", 0), kw.pop("err", None)
    base: dict[str, Any] = {
        "arm": arm,
        "question_id": q,
        "story": s,
        "duration_ms": 1000,
        "tokens": 500,
        **kw,
    }
    return [
        evaluate.RunRecord.from_dict(
            {
                **base,
                "repeat": i,
                "correct": ok,
                "service_error": svc == i,
                "error_category": None if ok else err,
            }
        )
        for i, ok in enumerate(flags, 1)
    ]


def _ref(
    arm: str, s: str | None, q: str, cat: str, flags: list[bool], calls: int = 0
) -> list[evaluate.RunRecord]:
    return [
        evaluate.RunRecord(arm, q, s, "refusal", i, cat, None, ok, ok, calls if ok else 0)
        for i, ok in enumerate(flags, 1)
    ]


class TestEvaluate(unittest.TestCase):
    def test_accuracy_bootstrap_and_service_error_exclusion(self) -> None:
        recs: list[evaluate.RunRecord] = []
        for s in ("s1", "s2", "s3", "s4", "s5"):
            for arm, f2 in (("baseline", [False] * 3), ("skillfactory", [True] * 3)):
                recs += _ans(arm, s, f"{s}_q1", [True] * 3) + _ans(arm, s, f"{s}_q2", f2)
        recs += _ans("baseline", "s1", "s1_err", [False, True, True], svc_at=1)
        recs += _ans("skillfactory", "s1", "s1_err", [True] * 3)
        rep = evaluate.evaluate_experiment(recs, n_boot=2000, seed=42)
        self.assertEqual(rep["excluded_service_error_tasks"], ["s1_err"])
        self.assertAlmostEqual(rep["arms"]["baseline"]["accuracy"]["overall_accuracy"], 0.5)
        self.assertAlmostEqual(rep["arms"]["skillfactory"]["accuracy"]["overall_accuracy"], 1.0)
        self.assertAlmostEqual(rep["arms"]["skillfactory"]["accuracy"]["pass_all_3"], 1.0)
        boot = rep["comparisons"]["skillfactory_vs_baseline"]["bootstrap"]
        self.assertAlmostEqual(boot["lift"], 0.5)
        self.assertTrue(boot["ci_low"] > 0.0 and boot["within_27pp_threshold"])
        self.assertAlmostEqual(boot["inter_story_std"], 0.0)

    def test_inter_story_std_threshold_flag(self) -> None:
        base = _ans("baseline", "s1", "q1", [False] * 3) + _ans("baseline", "s2", "q2", [True] * 3)
        sf = _ans("skillfactory", "s1", "q1", [True] * 3)
        sf += _ans("skillfactory", "s2", "q2", [True, True, False])
        boot = evaluate.cluster_bootstrap_lift(base, sf, n_boot=1000, seed=42)
        self.assertTrue(boot["inter_story_std"] > 0.27 and not boot["within_27pp_threshold"])

    def test_refusal_guardrail_no_access_and_category_loss(self) -> None:
        ref = [
            r for i in range(8) for r in _ref("baseline", "s1", f"nd_{i}", "no_data", [True] * 3)
        ]
        cand = [
            r
            for i in range(8)
            for r in _ref("skillfactory", "s1", f"nd_{i}", "no_data", [True] * 3)
        ]
        for i in range(2):
            ref += _ref("baseline", "s1", f"na_{i}", "no_access", [True] * 3, 0)
            cand += _ref("skillfactory", "s1", f"na_{i}", "no_access", [True] * 3, 1)
        g = evaluate.evaluate_refusal_guardrail(cand, ref_records=ref)
        self.assertAlmostEqual(g["refusal_accuracy"], 0.8)
        self.assertEqual((g["max_lost_in_category"], g["passed"]), (2, False))
        self.assertEqual(
            evaluate.evaluate_diagnostics(cand)["error_taxonomy"]["premature_data_access"], 6
        )

    def test_efficiency_guardrail_mutually_solved_only(self) -> None:
        ref = _ans("baseline", "s1", "q1", [True] * 3, duration_ms=1000, tokens=1000)
        ref += _ans("baseline", "s1", "q2", [False] * 3, duration_ms=100, tokens=100)
        cand = _ans("skillfactory", "s1", "q1", [True] * 3, duration_ms=1150, tokens=1200)
        cand += _ans("skillfactory", "s1", "q2", [True] * 3, duration_ms=5000, tokens=5000)
        g = evaluate.evaluate_efficiency_guardrail(ref, cand)
        self.assertEqual((g["n_mutually_solved_tasks"], g["passed"]), (1, True))
        self.assertAlmostEqual(g["duration_ratio"], 1.15)
        self.assertAlmostEqual(g["token_ratio"], 1.20)
        slow = _ans("skillfactory", "s1", "q1", [True] * 3, duration_ms=1250, tokens=1000)
        self.assertFalse(evaluate.evaluate_efficiency_guardrail(ref, slow)["passed"])

    def test_foreign_skill_collateral_loss(self) -> None:
        ref = _ans("baseline", "s1", "q1", [True] * 3)
        ref += _ans("baseline", "s1", "q2", [True, True, False])
        ref += _ans("baseline", "s1", "q3", [True] * 3)
        cand = _ans("skillfactory", "s1", "q1", [False, False, True], loaded_skills=("s2",))
        cand += _ans("skillfactory", "s1", "q2", [False] * 3, loaded_skills=("s3",))
        cand += _ans("skillfactory", "s1", "q3", [False] * 3, loaded_skills=("s1",))
        loss = evaluate.evaluate_foreign_skill_loss(ref, cand)
        qids = [t["question_id"] for t in loss["lost_tasks"]]
        self.assertEqual((loss["count"], qids, loss["passed"]), (2, ["q1", "q2"], False))

    def test_diagnostics_sessions_and_skill_rates(self) -> None:
        recs = _ans("skillfactory", "s1", "q1", [True, True, False], loaded_skills=("s1",))
        kw_bad: dict[str, Any] = {"loaded_skills": ("s1",), "err": "wrong_tool_or_filter"}
        recs += _ans("skillfactory", "s2", "q2", [False] * 3, **kw_bad)
        s_rows = (
            ("s1", "CREATE", 1800),
            ("s2", "EXTEND", 8000),
            ("s3", "not_ready", 1200),
            ("s4", "REUSE", 600),
        )
        d = evaluate.evaluate_diagnostics(
            recs, sessions=[evaluate.SessionRecord(a, b, float(c)) for a, b, c in s_rows]
        )
        self.assertAlmostEqual(d["own_story_skill_invocation_rate"], 0.5)
        self.assertAlmostEqual(d["foreign_story_skill_invocation_rate"], 0.5)
        tax, s = d["error_taxonomy"], d["sessions"]
        self.assertEqual((tax["wrong_tool_or_filter"], tax["wrong_synthesis"]), (3, 1))
        got_s = (s["completed_with_skill"], s["completion_rate"], s["median_duration_s"])
        self.assertEqual(got_s, (2, 0.5, 1500.0))

    def test_four_branch_decision_rule(self) -> None:
        def _c(
            lift: float, lo: float, ref: bool = True, eff: bool = True, fl: bool = True
        ) -> dict[str, Any]:
            d: dict[str, Any] = {"bootstrap": {"lift": lift, "ci_low": lo, "ci_high": lift + 0.1}}
            d.update(refusal_guardrail={"passed": ref}, efficiency_guardrail={"passed": eff})
            return {**d, "foreign_skill_loss": {"passed": fl}}

        for c in (
            _c(-0.02, -0.10),
            _c(0.25, 0.10, ref=False),
            _c(0.25, 0.10, eff=False),
            _c(0.25, 0.10, fl=False),
        ):
            self.assertEqual(evaluate.decide_pilot_outcome(c)["branch"], 1)
        d2 = evaluate.decide_pilot_outcome(_c(0.20, 0.05))
        d3 = evaluate.decide_pilot_outcome(_c(0.08, -0.01), _c(0.20, 0.04))
        d4 = evaluate.decide_pilot_outcome(_c(0.08, -0.01), _c(0.05, -0.02))
        self.assertEqual((d2["branch"], d2["decision"]), (2, "scale"))
        self.assertEqual((d3["branch"], d3["decision"]), (3, "use_baseline"))
        self.assertEqual((d4["branch"], d4["decision"]), (4, "adopt_with_verification"))

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            arms = (
                ("no_skills", False, 900, 400),
                ("baseline", False, 1000, 500),
                ("skillfactory", True, 1050, 520),
            )
            rows = []
            for s in ("s1", "s2", "s3"):
                for r in (1, 2, 3):
                    for arm, ok, dur, tok in arms:
                        row = {"arm": arm, "question_id": f"{s}_q1", "story": s, "repeat": r}
                        sk = [] if arm == "no_skills" else [s]
                        rows.append(
                            {
                                **row,
                                "correct": ok,
                                "duration_ms": dur,
                                "tokens": tok,
                                "loaded_skills": sk,
                            }
                        )
            stand.write_text(rd / "runs.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
            sess = {"arm": "skillfactory", "story": "s1", "outcome": "CREATE", "duration_s": 900}
            stand.write_text(rd / "sessions.jsonl", json.dumps(sess) + "\n")
            self.assertEqual(evaluate.main([str(rd), "--n-boot", "500", "--seed", "42"]), 0)
            self.assertEqual(stand.read_json(rd / "metrics.json")["decision"]["branch"], 2)
            md = (rd / "summary.md").read_text(encoding="utf-8")
            self.assertTrue("# Отчёт оценки Stage 2" in md and "scale" in md)


if __name__ == "__main__":
    unittest.main()
