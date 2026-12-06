from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl

OUT_PATH = Path(__file__).resolve().parent / "procurement_registry.xlsx"

FX_RATES: dict[str, int] = {"RUB": 1, "USD": 92, "EUR": 101}

DEPARTMENTS: list[tuple[str, str, str]] = [
    ("D01", "ИТ-инфраструктура", "IT"),
    ("D02", "Логистика", "LOG"),
    ("D03", "Маркетинг", "MKT"),
    ("D04", "Производство", "PRD"),
    ("D05", "Офис и АХО", "ADM"),
]

VENDORS: list[tuple[str, str, str, str]] = [
    ("V-101", "ТехноСфера", "External", "A"),
    ("V-102", "БалтЛогистик", "External", "A"),
    ("V-103", "МедиаПульс", "External", "B"),
    ("V-104", "ПромДеталь", "External", "A"),
    ("V-105", "ОфисСнаб", "External", "C"),
    ("V-106", "КлаудСервис", "External", "B"),
    ("INT-HUB1", "Центральный распределительный склад", "Internal", "INT"),
    ("INT-HUB2", "Региональный склад Восток", "Internal", "INT"),
]

# Columns: PO_ID, Rev, Dept_Code, Vendor_Code, Category, Status_Code, Amount, Curr, Delivery_Days
ORDERS: list[tuple[str, int, str, str, str, str, int, str, int]] = [
    # --- D01: ИТ-инфраструктура ---
    ("PO-4001", 1, "D01", "V-101", "Серверы", "PAID", 420000, "RUB", 12),
    ("PO-4002", 1, "D01", "V-106", "Лицензии", "APPR", 3000, "USD", 5),
    ("PO-4002", 2, "D01", "V-106", "Лицензии", "PAID", 3500, "USD", 5),  # Rev 2 supersedes Rev 1
    ("PO-4003", 1, "D01", "V-101", "Сетевое оборудование", "APPR", 2000, "EUR", 14),
    ("PO-4004", 1, "D01", "V-106", "Облачное хранилище", "APPR", 180000, "RUB", 3),
    (
        "PO-4004",
        2,
        "D01",
        "V-106",
        "Облачное хранилище",
        "CANC",
        180000,
        "RUB",
        3,
    ),  # Cancelled in Rev 2
    ("PO-4005", 1, "D01", "V-101", "Рабочие станции", "DRFT", 310000, "RUB", 10),  # Draft
    ("PO-4006", 1, "D01", "V-106", "Мониторинг", "HOLD", 1500, "USD", 7),  # Held
    ("PO-4007", 1, "D01", "INT-HUB1", "Перемещение стоек", "PAID", 950000, "RUB", 2),  # Internal
    ("PO-4008", 1, "D01", "V-101", "Резервные диски", "PAID", 1500, "USD", 9),
    # --- D02: Логистика ---
    ("PO-4010", 1, "D02", "V-102", "Фрахт", "PAID", 510000, "RUB", 8),
    ("PO-4011", 1, "D02", "V-102", "Таможенное оформление", "APPR", 2500, "EUR", 6),
    ("PO-4012", 1, "D02", "V-102", "Упаковка", "PAID", 1800, "USD", 4),
    ("PO-4012", 2, "D02", "V-102", "Упаковка", "PAID", 2000, "USD", 4),  # Rev 2 supersedes Rev 1
    ("PO-4013", 1, "D02", "INT-HUB1", "Внутренняя переброска паллет", "PAID", 2400000, "RUB", 1),
    ("PO-4014", 1, "D02", "V-102", "Аренда контейнеров", "HOLD", 4000, "USD", 11),
    ("PO-4015", 1, "D02", "V-102", "Страхование груза", "CANC", 95000, "RUB", 3),
    ("PO-4016", 1, "D02", "INT-HUB2", "Перемещение погрузчиков", "APPR", 1200000, "RUB", 2),
    # --- D03: Маркетинг ---
    ("PO-4020", 1, "D03", "V-103", "Медиапланирование", "PAID", 300000, "RUB", 7),
    ("PO-4021", 1, "D03", "V-103", "Дизайн кампании", "APPR", 1500, "EUR", 10),
    ("PO-4021", 2, "D03", "V-103", "Дизайн кампании", "APPR", 2000, "EUR", 10),  # Rev 2 supersedes
    ("PO-4022", 1, "D03", "V-103", "Контекстная реклама", "PAID", 1000, "USD", 2),
    ("PO-4023", 1, "D03", "V-103", "Выставочный стенд", "DRFT", 450000, "RUB", 20),
    ("PO-4024", 1, "D03", "V-105", "Сувенирная продукция", "CANC", 120000, "RUB", 15),
    ("PO-4025", 1, "D03", "INT-HUB2", "Перемещение промо-стоек", "PAID", 350000, "RUB", 3),
    # --- D04: Производство ---
    ("PO-4030", 1, "D04", "V-104", "Комплектующие", "PAID", 600000, "RUB", 18),
    ("PO-4031", 1, "D04", "V-104", "Оснастка", "APPR", 4000, "USD", 14),
    ("PO-4032", 1, "D04", "V-104", "Контроллеры", "PAID", 3000, "EUR", 21),
    ("PO-4033", 1, "D04", "V-104", "Сырьё", "PAID", 250000, "RUB", 12),
    ("PO-4033", 2, "D04", "V-104", "Сырьё", "CANC", 250000, "RUB", 12),  # Cancelled in Rev 2
    ("PO-4034", 1, "D04", "V-101", "Датчики", "PAID", 120000, "RUB", 9),
    ("PO-4035", 1, "D04", "INT-HUB1", "Внутреннее перемещение оснастки", "PAID", 1800000, "RUB", 2),
    ("PO-4036", 1, "D04", "V-104", "Запчасти", "HOLD", 2200, "EUR", 16),
    # --- D05: Офис и АХО ---
    ("PO-4040", 1, "D05", "V-105", "Канцтовары", "PAID", 85000, "RUB", 3),
    ("PO-4041", 1, "D05", "V-105", "Мебель", "APPR", 1000, "EUR", 11),
    ("PO-4042", 1, "D05", "V-105", "Охрана", "DRFT", 140000, "RUB", 5),
    ("PO-4043", 1, "D05", "INT-HUB2", "Перемещение оргтехники", "PAID", 210000, "RUB", 1),
]


def compute_ground_truth() -> dict[str, Any]:
    vendor_type = {code: vtype for code, _, vtype, _ in VENDORS}
    vendor_name = {code: name for code, name, _, _ in VENDORS}
    dept_name = {code: name for code, name, _ in DEPARTMENTS}

    latest: dict[str, tuple[str, int, str, str, str, str, int, str, int]] = {}
    for row in ORDERS:
        po_id, rev = row[0], row[1]
        if po_id not in latest or rev > latest[po_id][1]:
            latest[po_id] = row

    valid = [
        r for r in latest.values() if r[5] in {"APPR", "PAID"} and vendor_type[r[3]] == "External"
    ]

    by_dept: dict[str, list[int]] = defaultdict(list)
    by_vendor: dict[str, int] = defaultdict(int)
    for r in valid:
        rub = r[6] * FX_RATES[r[7]]
        by_dept[dept_name[r[2]]].append(rub)
        by_vendor[vendor_name[r[3]]] += rub

    top_vendor = max(by_vendor.items(), key=lambda kv: kv[1])
    raw_by_vendor: dict[str, int] = defaultdict(int)
    for r in latest.values():
        if r[5] in {"APPR", "PAID"}:
            raw_by_vendor[vendor_name[r[3]]] += r[6] * FX_RATES[r[7]]
    raw_top_vendor = max(raw_by_vendor.items(), key=lambda kv: kv[1])

    prod = by_dept["Производство"]
    return {
        "T_PROC_01": str(len(by_dept["ИТ-инфраструктура"])),
        "T_PROC_02": str(sum(by_dept["ИТ-инфраструктура"])),
        "T_PROC_03": str(sum(by_dept["Логистика"])),
        "T_PROC_04": str(sum(by_dept["Маркетинг"])),
        "T_PROC_05": top_vendor[0],
        "T_PROC_06": f"{sum(prod) / len(prod):.2f}",
        "by_vendor_valid": dict(sorted(by_vendor.items(), key=lambda kv: -kv[1])),
        "raw_top_vendor_with_internal": raw_top_vendor,
    }


def build_workbook(out_path: Path = OUT_PATH) -> Path:
    wb = openpyxl.Workbook()

    ws_po = wb.active
    assert ws_po is not None
    ws_po.title = "OPS_PO_Q4"
    ws_po.append(["Выгрузка реестра закупочных заявок — Q4 2025 (ERP Export v2.4)"])
    ws_po.append(
        [
            "Примечание: коды подразделений, валютные курсы и типы поставщиков "
            "вынесены в справочные листы."
        ]
    )
    ws_po.append([])
    ws_po.append(
        [
            "PO_ID",
            "Rev",
            "Dept_Code",
            "Vendor_Code",
            "Category",
            "Status_Code",
            "Amount",
            "Curr",
            "Delivery_Days",
        ]
    )
    for row in ORDERS:
        ws_po.append(list(row))

    ws_fx = wb.create_sheet("FX_Rates")
    ws_fx.append(["Справочник учётных курсов Q4 и подразделений"])
    ws_fx.append([])
    ws_fx.append(["Curr", "Rate_to_RUB", "", "Dept_Code", "Dept_Name", "Short_Tag"])
    max_len = max(len(FX_RATES), len(DEPARTMENTS))
    fx_items = list(FX_RATES.items())
    for i in range(max_len):
        c, rate = fx_items[i] if i < len(fx_items) else ("", "")
        dcode, dname, dtag = DEPARTMENTS[i] if i < len(DEPARTMENTS) else ("", "", "")
        ws_fx.append([c, rate, "", dcode, dname, dtag])

    ws_v = wb.create_sheet("Vendor_Ref")
    ws_v.append(["Реестр контрагентов и внутренних складов"])
    ws_v.append([])
    ws_v.append(["Vendor_Code", "Vendor_Name", "Vendor_Type", "Contract_Tier"])
    for vrow in VENDORS:
        ws_v.append(list(vrow))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_workbook()
    gt = compute_ground_truth()
    print(f"Saved {p}")
    for k, v in gt.items():
        print(f"  {k}: {v}")
