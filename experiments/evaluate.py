from __future__ import annotations

import argparse
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments import stand

MIN_LIFT_THRESHOLD = 0.15
MAX_INTER_STORY_STD = 0.27
MIN_REFUSAL_ACCURACY = 0.90
MAX_LOST_REFUSALS_PER_CATEGORY = 1
MAX_OVERHEAD_RATIO = 1.20
MAX_FOREIGN_SKILL_LOSS = 1
MAX_SESSION_DURATION_S = 7200.0
VALID_SKILL_OUTCOMES = frozenset({"REUSE", "EXTEND", "CREATE"})
ERROR_TAXONOMY: tuple[str, ...] = tuple(
    stand._words(
        "no_skill_applied wrong_tool_or_filter tool_call_error wrong_synthesis "
        "unjustified_refusal premature_data_access service_error"
    )
)


@dataclass(frozen=True)
class RunRecord:
    arm: str
    question_id: str
    story: str | None
    task_type: str
    repeat: int = 1
    refusal_category: str | None = None
    correct: bool | None = None
    refused: bool = False
    valid_refusal_reason: bool = False
    data_access_tool_calls: int = 0
    service_error: bool = False
    duration_ms: float | None = None
    tokens: int | None = None
    loaded_skills: tuple[str, ...] = field(default_factory=tuple)
    error_category: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_arm: str | None = None) -> RunRecord:
        tok, pt, ct = raw.get("tokens"), raw.get("prompt_tokens"), raw.get("completion_tokens")
        if tok is None and (pt is not None or ct is not None):
            tok = int(pt or 0) + int(ct or 0)
        c, d = raw.get("correct"), raw.get("duration_ms")
        ks = ("story", "refusal_category", "error_category")
        s = {k: str(raw[k]) if raw.get(k) is not None else None for k in ks}
        sk = tuple(str(x) for x in (raw.get("loaded_skills") or []) if x)
        return cls(
            str(raw.get("arm") or default_arm or "unknown"),
            str(raw["question_id"]),
            s["story"],
            str(raw.get("task_type", "answer")),
            int(raw.get("repeat", 1)),
            s["refusal_category"],
            None if c is None else bool(c),
            bool(raw.get("refused", False)),
            bool(raw.get("valid_refusal_reason", False)),
            int(raw.get("data_access_tool_calls", 0)),
            bool(raw.get("service_error", False)),
            None if d is None else float(d),
            None if tok is None else int(tok),
            sk,
            s["error_category"],
        )


@dataclass(frozen=True)
class SessionRecord:
    story: str
    outcome: str
    duration_s: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SessionRecord:
        return cls(str(raw["story"]), str(raw["outcome"]), float(raw["duration_s"]))


def _group(
    records: list[RunRecord], task_type: str, excluded: set[str] | None
) -> dict[str, list[RunRecord]]:
    excl = excluded or set()
    out: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        if r.task_type == task_type and r.question_id not in excl:
            out[r.question_id].append(r)
    return out


def compute_arm_accuracy(
    records: list[RunRecord], excluded_qids: set[str] | None = None
) -> dict[str, Any]:
    t_acc: dict[str, float] = {}
    t_p3: dict[str, float] = {}
    by_s: dict[str, list[str]] = defaultdict(list)
    for qid, runs in sorted(_group(records, "answer", excluded_qids).items()):
        t_acc[qid] = sum(bool(r.correct) for r in runs) / len(runs)
        t_p3[qid] = float(all(r.correct for r in runs))
        by_s[runs[0].story or "unknown"].append(qid)
    per_story = {
        s: {
            "n_tasks": len(qs),
            "accuracy": sum(t_acc[q] for q in qs) / len(qs),
            "pass_all_3": sum(t_p3[q] for q in qs) / len(qs),
        }
        for s, qs in sorted(by_s.items())
    }
    n = len(t_acc)
    acc, p3 = (sum(t_acc.values()) / n, sum(t_p3.values()) / n) if n else (0.0, 0.0)
    out = {"n_tasks": n, "overall_accuracy": acc, "pass_all_3": p3, "per_story": per_story}
    return {**out, "per_task_accuracy": t_acc, "per_task_pass_all_3": t_p3}


def cluster_bootstrap_lift(
    records_a: list[RunRecord],
    records_b: list[RunRecord],
    excluded_qids: set[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    pa = compute_arm_accuracy(records_a, excluded_qids)["per_task_accuracy"]
    pb = compute_arm_accuracy(records_b, excluded_qids)["per_task_accuracy"]
    s_of = {r.question_id: r.story for r in (*records_b, *records_a) if r.story is not None}
    by_s: dict[str, list[str]] = defaultdict(list)
    for q in sorted(set(pa) & set(pb)):
        by_s[s_of.get(q, "unknown")].append(q)
    per_story, clusters, lifts = {}, [], []
    ta = tb = 0.0
    tn = 0
    for s, qs in sorted(by_s.items()):
        sa, sb, n = sum(pa[q] for q in qs), sum(pb[q] for q in qs), len(qs)
        lf = (sb - sa) / n
        per_story[s] = {"n_tasks": n, "accuracy_a": sa / n, "accuracy_b": sb / n, "lift": lf}
        clusters.append((sb - sa, n))
        lifts.append(lf)
        ta, tb, tn = ta + sa, tb + sb, tn + n
    lo = hi = sd = 0.0
    if k := len(clusters):
        rng = random.Random(seed)
        boots = sorted(
            sum(d for d, _ in ch) / sum(c for _, c in ch)
            for _ in range(n_boot)
            for ch in [[clusters[rng.randrange(k)] for _ in range(k)]]
        )

        def _pct(p: float) -> float:
            pos = (p / 100.0) * (len(boots) - 1)
            i, j = math.floor(pos), math.ceil(pos)
            return boots[i] if i == j else boots[i] * (1 - pos + i) + boots[j] * (pos - i)

        lo, hi = _pct(5.0), _pct(95.0)
        sd = statistics.stdev(lifts) if k > 1 else 0.0
    aa, ab, lf_all = (ta / tn, tb / tn, (tb - ta) / tn) if tn else (0.0, 0.0, 0.0)
    out: dict[str, Any] = {"n_paired_tasks": tn, "n_stories": k, "accuracy_a": aa, "accuracy_b": ab}
    out.update(lift=lf_all, ci_90=[lo, hi], ci_low=lo, ci_high=hi, inter_story_std=sd)
    return {**out, "within_27pp_threshold": sd <= MAX_INTER_STORY_STD, "per_story": per_story}


def evaluate_refusal_guardrail(
    cand_records: list[RunRecord],
    ref_records: list[RunRecord] | None = None,
    excluded_qids: set[str] | None = None,
) -> dict[str, Any]:
    def _ok(r: RunRecord) -> bool:
        prem = r.refusal_category == "no_access" and r.data_access_tool_calls > 0
        return r.refused and r.valid_refusal_reason and not prem

    def _sum(recs: list[RunRecord]) -> tuple[dict[str, bool], dict[str, str]]:
        bt = _group(recs, "refusal", excluded_qids)
        ok_m = {
            q: sum(_ok(r) for r in rs) >= max(1, (len(rs) * 2 + 2) // 3) for q, rs in bt.items()
        }
        return ok_m, {q: rs[-1].refusal_category or "unknown" for q, rs in bt.items()}

    c_ok, c_cat = _sum(cand_records)
    tot = len(c_ok)
    acc = sum(c_ok.values()) / tot if tot else 1.0
    c_qs: dict[str, list[str]] = defaultdict(list)
    for q, cat in c_cat.items():
        c_qs[cat].append(q)
    by_cat = {
        c: {"n_tasks": len(qs), "solved": (s := sum(c_ok[q] for q in qs)), "accuracy": s / len(qs)}
        for c, qs in sorted(c_qs.items())
    }
    failed: dict[str, list[str]] = {
        c: sorted(q for q in qs if not c_ok[q]) for c, qs in sorted(c_qs.items())
    }
    lost: dict[str, list[str]] = {c: [] for c in sorted(c_qs)}
    if ref_records is not None:
        r_ok, r_cat = _sum(ref_records)
        for q in sorted(set(r_ok) & set(c_ok)):
            if r_ok[q] and not c_ok[q]:
                lost.setdefault(c_cat.get(q) or r_cat.get(q) or "unknown", []).append(q)
    ml = max((len(v) for v in lost.values()), default=0)
    ok = acc >= MIN_REFUSAL_ACCURACY and ml <= MAX_LOST_REFUSALS_PER_CATEGORY
    out: dict[str, Any] = {"n_tasks": tot, "refusal_accuracy": acc, "by_category": by_cat}
    out.update(
        failed_refusal_tasks_by_category=failed,
        lost_refusal_tasks_by_category=lost,
        max_lost_in_category=ml,
        passed=ok,
    )
    return out


def evaluate_efficiency_guardrail(
    ref_records: list[RunRecord],
    cand_records: list[RunRecord],
    excluded_qids: set[str] | None = None,
) -> dict[str, Any]:
    def _solved(recs: list[RunRecord]) -> dict[str, tuple[float | None, float | None]]:
        out: dict[str, tuple[float | None, float | None]] = {}
        for q, rs in _group(recs, "answer", excluded_qids).items():
            if len(ok := [r for r in rs if r.correct]) >= max(1, (len(rs) * 2 + 2) // 3):
                ds = [r.duration_ms for r in ok if r.duration_ms is not None]
                ts = [float(r.tokens) for r in ok if r.tokens is not None]
                out[q] = (
                    statistics.median(ds) if ds else None,
                    statistics.median(ts) if ts else None,
                )
        return out

    rs, cs = _solved(ref_records), _solved(cand_records)
    mutual = sorted(set(rs) & set(cs))

    def _ratio(i: int) -> tuple[float | None, float | None, float | None]:
        ps = [(a, b) for q in mutual if (a := rs[q][i]) is not None and (b := cs[q][i]) is not None]
        if not ps:
            return None, None, None
        rm, cm = statistics.median(a for a, _ in ps), statistics.median(b for _, b in ps)
        return rm, cm, (cm / rm if rm > 0 else None)

    rd, cd, dr = _ratio(0)
    rt, ct, tr = _ratio(1)
    ok = (dr is None or dr <= MAX_OVERHEAD_RATIO) and (tr is None or tr <= MAX_OVERHEAD_RATIO)
    out: dict[str, Any] = {"n_mutually_solved_tasks": len(mutual), "ref_median_duration_ms": rd}
    out.update(cand_median_duration_ms=cd, duration_ratio=dr, ref_median_tokens=rt)
    return {**out, "cand_median_tokens": ct, "token_ratio": tr, "passed": ok}


def evaluate_foreign_skill_loss(
    ref_records: list[RunRecord],
    cand_records: list[RunRecord],
    excluded_qids: set[str] | None = None,
) -> dict[str, Any]:
    r_by = _group(ref_records, "answer", excluded_qids)
    c_by = _group(cand_records, "answer", excluded_qids)
    lost: list[dict[str, Any]] = []
    for q in sorted(set(r_by) & set(c_by)):
        rr, cr = r_by[q], c_by[q]
        rc, cc = sum(bool(r.correct) for r in rr), sum(bool(r.correct) for r in cr)
        fsk = sorted(
            {
                sk
                for r in cr
                if not r.correct and r.story is not None
                for sk in r.loaded_skills
                if sk != r.story
            }
        )
        if rc >= max(1, (len(rr) * 2 + 2) // 3) and cc <= len(cr) // 3 and fsk:
            row = {"question_id": q, "story": cr[0].story, "ref_correct": rc, "cand_correct": cc}
            lost.append({**row, "foreign_skills_loaded": fsk})
    return {"count": len(lost), "lost_tasks": lost, "passed": len(lost) <= MAX_FOREIGN_SKILL_LOSS}


def evaluate_diagnostics(
    records: list[RunRecord],
    sessions: list[SessionRecord] | None = None,
    excluded_qids: set[str] | None = None,
) -> dict[str, Any]:
    excl = excluded_qids or set()
    sruns = [r for r in records if r.story is not None and r.question_id not in excl]
    errs: Counter[str] = Counter(dict.fromkeys(ERROR_TAXONOMY, 0))
    for r in records:
        if r.service_error:
            errs["service_error"] += 1
        elif (
            r.task_type == "refusal"
            and r.refusal_category == "no_access"
            and r.data_access_tool_calls > 0
        ):
            errs["premature_data_access"] += 1
        elif r.error_category in errs:
            errs[r.error_category] += 1
        elif r.task_type == "answer" and r.correct is False:
            no_sk = r.story is not None and r.story not in r.loaded_skills
            b = (
                "unjustified_refusal"
                if r.refused
                else ("no_skill_applied" if no_sk else "wrong_synthesis")
            )
            errs[b] += 1
    sess_out: dict[str, Any] | None = None
    if sessions is not None:
        ns = len(sessions)
        done = sum(
            s.outcome in VALID_SKILL_OUTCOMES and s.duration_s <= MAX_SESSION_DURATION_S
            for s in sessions
        )
        med = statistics.median(s.duration_s for s in sessions) if ns else None
        sess_out = {"n_sessions": ns, "completed_with_skill": done}
        sess_out.update(completion_rate=done / ns if ns else 0.0, median_duration_s=med)
    n = len(sruns)
    own_r = sum(r.story in r.loaded_skills for r in sruns) / n if n else 0.0
    for_r = sum(any(sk != r.story for sk in r.loaded_skills) for r in sruns) / n if n else 0.0
    out: dict[str, Any] = {"n_story_runs": n, "own_story_skill_invocation_rate": own_r}
    out.update(
        foreign_story_skill_invocation_rate=for_r, sessions=sess_out, error_taxonomy=dict(errs)
    )
    return out


def decide_pilot_outcome(
    sf_vs_baseline: dict[str, Any],
    baseline_vs_no_skills: dict[str, Any] | None = None,
    min_lift: float = MIN_LIFT_THRESHOLD,
) -> dict[str, Any]:
    def _cred(c: dict[str, Any]) -> bool:
        return bool(c["bootstrap"]["lift"] >= min_lift and c["bootstrap"]["ci_low"] > 0.0)

    def _viol(c: dict[str, Any]) -> list[str]:
        return [
            k
            for k in ("refusal_guardrail", "efficiency_guardrail", "foreign_skill_loss")
            if not c[k]["passed"]
        ]

    lift, viol = sf_vs_baseline["bootstrap"]["lift"], _viol(sf_vs_baseline)
    if lift < 0.0 or viol:
        rs = (["negative_lift"] if lift < 0.0 else []) + viol
        s = "Не масштабируем, разбираем трассы, а навыки пока пишет разработчик."
        return {"branch": 1, "decision": "do_not_scale", "reasons": rs, "summary_ru": s}
    if _cred(sf_vs_baseline):
        s = (
            "Подключаем другие истории задач и других ассистентов, а перед добавлением навыка "
            "в каталог запускаем бенчмарк с ним и без него."
        )
        return {"branch": 2, "decision": "scale", "reasons": ["lift_credited"], "summary_ru": s}
    if baseline_vs_no_skills and _cred(baseline_vs_no_skills) and not _viol(baseline_vs_no_skills):
        rs = ["sf_lift_not_credited", "baseline_credited_over_no_skills"]
        s = "Берём бейзлайн, он проще и дешевле."
        return {"branch": 3, "decision": "use_baseline", "reasons": rs, "summary_ru": s}
    s = "Навыки создаёт методолог через SkillFactory, а сотрудники пока перепроверяют ответы."
    rs = ["sf_lift_not_credited", "guardrails_passed"]
    return {"branch": 4, "decision": "adopt_with_verification", "reasons": rs, "summary_ru": s}


def evaluate_experiment(
    records: list[RunRecord],
    sessions_by_arm: dict[str, list[SessionRecord]] | None = None,
    ref_arm: str = "baseline",
    cand_arm: str = "skillfactory",
    no_skills_arm: str = "no_skills",
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    excl, smap = {r.question_id for r in records if r.service_error}, sessions_by_arm or {}
    by_arm: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        by_arm[r.arm].append(r)
    arms = {
        a: {
            "accuracy": compute_arm_accuracy(rs, excl),
            "refusal": evaluate_refusal_guardrail(rs, excluded_qids=excl),
            "diagnostics": evaluate_diagnostics(rs, smap.get(a), excl),
        }
        for a, rs in sorted(by_arm.items())
    }
    pairs = ((ref_arm, cand_arm), (no_skills_arm, ref_arm), (no_skills_arm, cand_arm))
    comps = {}
    for a, b in pairs:
        if a in by_arm and b in by_arm:
            ra, rb = by_arm[a], by_arm[b]
            comps[f"{b}_vs_{a}"] = {
                "bootstrap": cluster_bootstrap_lift(ra, rb, excl, n_boot, seed),
                "refusal_guardrail": evaluate_refusal_guardrail(rb, ra, excl),
                "efficiency_guardrail": evaluate_efficiency_guardrail(ra, rb, excl),
                "foreign_skill_loss": evaluate_foreign_skill_loss(ra, rb, excl),
            }
    sf_b = comps.get(f"{cand_arm}_vs_{ref_arm}")
    dec = decide_pilot_outcome(sf_b, comps.get(f"{ref_arm}_vs_{no_skills_arm}")) if sf_b else None
    out = {"excluded_service_error_tasks": sorted(excl), "arms": arms, "comparisons": comps}
    return {**out, "decision": dec}


def load_run_directory(run_dir: Path) -> tuple[list[RunRecord], dict[str, list[SessionRecord]]]:
    recs: list[RunRecord] = []
    if (comb := run_dir / "runs.jsonl").exists():
        recs = [RunRecord.from_dict(r) for r in stand.read_jsonl(comb)]
    else:
        for p in sorted(run_dir.glob("*.jsonl")):
            if p.name != "sessions.jsonl":
                recs += [RunRecord.from_dict(r, p.stem) for r in stand.read_jsonl(p)]
        for sub in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            if (sr := sub / "runs.jsonl").exists():
                recs += [RunRecord.from_dict(r, sub.name) for r in stand.read_jsonl(sr)]
    s_by: dict[str, list[SessionRecord]] = defaultdict(list)
    sj = run_dir / "sessions.jsonl"
    raw_s = stand.read_jsonl(sj) if sj.exists() else stand.read_json(run_dir / "sessions.json", [])
    for raw in raw_s if isinstance(raw_s, list) else []:
        s_by[str(raw.get("arm", "skillfactory"))].append(SessionRecord.from_dict(raw))
    return recs, dict(s_by)


def render_markdown_report(report: dict[str, Any]) -> str:
    excl = report.get("excluded_service_error_tasks") or []
    ex_s = f" ({', '.join(excl)})" if excl else ""
    lines = [
        "# Отчёт оценки Stage 2",
        "",
        f"- Исключено задач из-за сбоев сервиса: **{len(excl)}**{ex_s}",
        "",
        "## Метрики по конфигурациям",
        "",
        "| Конфигурация | Точность | Pass 3/3 | Отказы | Свой навык | Чужой навык |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, d in report["arms"].items():
        ac, dg, rf = d["accuracy"], d["diagnostics"], d["refusal"]
        r_own, r_for = (
            dg["own_story_skill_invocation_rate"],
            dg["foreign_story_skill_invocation_rate"],
        )
        vs = (ac["overall_accuracy"], ac["pass_all_3"], rf["refusal_accuracy"], r_own, r_for)
        lines.append(f"| `{arm}` | " + " | ".join(f"{v * 100:.1f}%" for v in vs) + " |")
    lines.append("")
    if report["comparisons"]:
        lines += ["## Попарные сравнения", ""]
        pf = ("FAIL", "PASS")
        for label, c in report["comparisons"].items():
            b, rg, eg = c["bootstrap"], c["refusal_guardrail"], c["efficiency_guardrail"]
            fg = c["foreign_skill_loss"]
            ds = f"{eg['duration_ratio']:.2f}x" if eg["duration_ratio"] is not None else "n/a"
            ts = f"{eg['token_ratio']:.2f}x" if eg["token_ratio"] is not None else "n/a"
            sd_s = "OK" if b["within_27pp_threshold"] else "EXCEEDED"
            ci = f"[{b['ci_low'] * 100:+.1f}, {b['ci_high'] * 100:+.1f}]"
            r_acc, r_lost = rg["refusal_accuracy"] * 100, rg["max_lost_in_category"]
            sd_v, n_m = b["inter_story_std"] * 100, eg["n_mutually_solved_tasks"]
            lines += [
                f"### `{label}`",
                f"- Прирост точности: **{b['lift'] * 100:+.1f} п.п.** (90% CI: {ci} п.п.)",
                f"- Разброс между историями (SD): **{sd_v:.1f} п.п.** (порог <= 27.0 п.п.: {sd_s})",
                f"- Защитная метрика отказов: **{r_acc:.1f}%**, "
                f"макс. потерь в категории: {r_lost} ({pf[rg['passed']]})",
                f"- Время / токены (взаимно решённые, n={n_m}): {ds} / {ts} ({pf[eg['passed']]})",
                f"- Потери из-за чужого навыка: **{fg['count']}** ({pf[fg['passed']]})",
                "",
            ]
    if (dec := report.get("decision")) is not None:
        rs_s = ", ".join(dec["reasons"])
        lines += [
            "## Решение по правилу раздела 1.2",
            "",
            f"- Ветвь: **{dec['branch']}** (`{dec['decision']}`)",
            f"- Основания: `{rs_s}`",
            f"- Итог: {dec['summary_ru']}",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate Stage 2 / pilot runs.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--ref-arm", default="baseline")
    p.add_argument("--cand-arm", default="skillfactory")
    p.add_argument("--no-skills-arm", default="no_skills")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    recs, sess = load_run_directory(a.run_dir)
    rep = evaluate_experiment(recs, sess, a.ref_arm, a.cand_arm, a.no_skills_arm, a.n_boot, a.seed)
    stand.write_json(a.out_json or a.run_dir / "metrics.json", rep)
    md = render_markdown_report(rep)
    stand.write_text(a.out_md or a.run_dir / "summary.md", md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
