"""Hand-laid SVG flowcharts for the SkillFactory design doc."""

import sys
from xml.sax.saxutils import escape

FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
INK = "#1f2328"
PANEL = {
    "grey": "#eef0f3",
    "green": "#ebfbee",
    "blue": "#e7f5ff",
    "mint": "#e3faf3",
    "pink": "#fff0f6",
    "yellow": "#fff8db",
}
FILL = {"white": "#ffffff", "bad": "#ffe3e3", "good": "#d3f9d8"}


class Svg:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.back, self.mid, self.front = [], [], []
        self.has_muted = False

    def panel(self, x1, y1, x2, y2, title, color):
        self.back.append(
            f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" rx="18" '
            f'fill="{PANEL[color]}"/>'
        )
        self.back.append(self._text([title], x1 + 20, y1 + 30, 20, "start", weight="600"))

    def _text(self, lines, x, y, size, anchor="middle", weight="400", cls="t"):
        out = [
            f'<text class="{cls}" x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">'
        ]
        for i, line in enumerate(lines):
            dy = 0 if i == 0 else round(size * 1.25, 1)
            out.append(f'<tspan x="{x}" dy="{dy}">{escape(line)}</tspan>')
        out.append("</text>")
        return "".join(out)

    def _centered(self, lines, cx, cy, size, cls):
        first = cy - (len(lines) - 1) * size * 1.25 / 2 + size * 0.35
        return self._text(lines, cx, round(first, 1), size, cls=cls)

    def box(self, x, y, w, h, lines, fill="white", size=16):
        self.front.append(
            f'<g class="node" data-shape="rect" data-x="{x}" data-y="{y}" '
            f'data-w="{w}" data-h="{h}">'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{FILL[fill]}" '
            f'stroke="{INK}" stroke-width="1.8"/>'
            + self._centered(lines, x + w / 2, y + h / 2, size, "t")
            + "</g>"
        )

    def diamond(self, cx, cy, w, h, lines, size=16):
        pts = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        self.front.append(
            f'<g class="node" data-shape="diamond" data-x="{cx - w / 2}" data-y="{cy - h / 2}" '
            f'data-w="{w}" data-h="{h}">'
            f'<polygon points="{pts}" fill="#ffffff" stroke="{INK}" stroke-width="1.8"/>'
            + self._centered(lines, cx, cy, size, "t")
            + "</g>"
        )

    def cylinder(self, x, y, w, h, lines, fill="white", size=16):
        ry = 14
        top = y + ry
        bot = y + h - ry
        body_d = f"M{x},{top} L{x},{bot} A{w / 2},{ry} 0 0,0 {x + w},{bot} L{x + w},{top}"
        self.front.append(
            f'<g class="node" data-shape="cylinder" data-x="{x}" data-y="{y}" '
            f'data-w="{w}" data-h="{h}">'
            f'<path d="{body_d}" fill="{FILL[fill]}" stroke="{INK}" stroke-width="1.8"/>'
            f'<ellipse cx="{x + w / 2}" cy="{top}" rx="{w / 2}" ry="{ry}" '
            f'fill="{FILL[fill]}" stroke="{INK}" stroke-width="1.8"/>'
            + self._centered(lines, x + w / 2, y + h / 2 + 6, size, "t")
            + "</g>"
        )

    def end(self, cx, cy):
        self.front.append(
            f'<circle cx="{cx}" cy="{cy}" r="20" fill="#ffffff" stroke="{INK}" stroke-width="2"/>'
            f'<circle cx="{cx}" cy="{cy}" r="12" fill="{INK}"/>'
        )

    def arrow(self, *pts, head=True, dashed=False, color=None, bridge=False):
        d = " ".join(f"{x},{y}" for x, y in pts)
        stroke = color or INK
        if color:
            self.has_muted = True
        marker_id = "head-muted" if color else "head"
        marker = f' marker-end="url(#{marker_id})"' if head else ""
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        if bridge:
            self.mid.append(
                f'<polyline points="{d}" fill="none" stroke="#ffffff" stroke-width="5.5" '
                f'stroke-linejoin="round"/>'
            )
        self.mid.append(
            f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="1.8" '
            f'stroke-linejoin="round"{dash}{marker}/>'
        )

    def label(self, lines, x, y, anchor="start", size=15):
        if isinstance(lines, str):
            lines = [lines]
        self.front.append(self._text(lines, x, y, size, anchor, cls="lbl"))

    def render(self):
        muted_marker = (
            '<marker id="head-muted" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="9" '
            'markerHeight="9" orient="auto-start-reverse">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#6e7781"/>'
            "</marker>"
            if self.has_muted
            else ""
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
            "<defs>"
            '<marker id="head" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="9" '
            'markerHeight="9" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/>'
            f"</marker>{muted_marker}</defs>"
            f'<rect width="100%" height="100%" fill="#ffffff"/>'
            f"<style>.t,.lbl{{fill:{INK}}} .lbl{{fill:#3d444d}}</style>"
            + "".join(self.back + self.mid + self.front)
            + "</svg>\n"
        )


def agent():
    s = Svg(2480, 1520)
    s.panel(20, 20, 640, 240, "1. Исследуй", "grey")
    s.panel(20, 270, 640, 660, "2. Вникни", "green")
    s.panel(680, 20, 1340, 400, "3. Переиспользуй", "blue")
    s.panel(680, 430, 1760, 800, "4. Наблюдай", "mint")
    s.panel(1000, 830, 1760, 1075, "5. Напиши", "pink")
    s.panel(1800, 430, 2460, 1075, "6. Проверь", "yellow")
    s.panel(20, 1110, 2460, 1500, "Результат", "grey")

    s.box(60, 80, 250, 120, ["Методолог описывает", "повторяющуюся задачу"])
    s.box(
        360,
        80,
        250,
        120,
        ["Агент через сессии", "ассистента изучает", "его инструменты,", "данные и права"],
    )
    s.arrow((310, 140), (360, 140))

    s.arrow((485, 200), (485, 320))
    s.box(
        360,
        320,
        250,
        110,
        ["Уточнить цель и требования,", "согласовать с методологом", "корзину сценариев"],
    )
    s.arrow((485, 430), (485, 480))
    s.diamond(485, 550, 240, 140, ["Задача", "выполнима?"])
    s.arrow((365, 550), (200, 550), (200, 375), (360, 375))
    s.label(["нужны", "уточнения"], 188, 455, "end")
    s.arrow((605, 550), (660, 550), (660, 140), (720, 140))
    s.label("да", 614, 538)

    s.box(720, 90, 240, 100, ["Каталог возвращает", "навыки ассистента"])
    s.box(1060, 90, 240, 100, ["Найти близкие", "навыки"])
    s.arrow((960, 140), (1060, 140))
    s.arrow((1180, 190), (1180, 230))
    s.diamond(1180, 305, 260, 150, ["Какой путь", "подходит?"])
    s.arrow((1050, 305), (880, 305), (880, 480))
    s.label("переиспользовать", 965, 293, "middle")
    s.arrow((1180, 380), (1180, 480))
    s.label("доработать", 1190, 420)
    s.arrow((1310, 305), (1600, 305), (1600, 480))
    s.label("создать новый", 1455, 293, "middle")

    s.box(760, 480, 240, 110, ["Запустить готовый", "навык на корзине"])
    s.arrow((880, 590), (880, 630))
    s.diamond(880, 700, 230, 140, ["Сценарии", "пройдены?"])
    s.box(1060, 480, 240, 110, ["Запустить", "существующий навык", "перед доработкой"])
    s.box(1480, 480, 240, 110, ["Запустить ассистента", "без черновика"])
    s.arrow((995, 700), (1030, 700), (1030, 535), (1060, 535))
    s.label("нет", 1000, 690)

    s.arrow((1180, 590), (1180, 890))
    s.arrow((1600, 590), (1600, 890))
    s.box(1060, 890, 240, 110, ["Скопировать навык", "и сохранить имя"])
    s.box(1480, 890, 240, 110, ["Написать новый", "навык с новым", "именем"])

    s.box(1880, 480, 260, 120, ["Новая сессия", "ассистента", "с черновиком"])
    s.arrow((1180, 1000), (1180, 1045), (1830, 1045), (1830, 540), (1880, 540))
    s.arrow((1720, 945), (1830, 945), head=False)
    s.arrow((2010, 600), (2010, 680))
    s.diamond(2010, 750, 230, 140, ["Черновик", "готов?"])
    s.arrow((2125, 750), (2185, 750))
    s.label("нет", 2136, 738)
    s.diamond(2300, 750, 230, 140, ["Лимит запусков", "исчерпан?"], size=15)
    s.arrow((2300, 680), (2300, 590))
    s.label("нет", 2310, 642)
    s.box(2200, 490, 200, 100, ["Исправить", "черновик"])
    s.arrow((2200, 540), (2140, 540))

    s.arrow((485, 620), (485, 1160))
    s.label("нет", 495, 648)
    s.box(385, 1160, 200, 70, ["BLOCKED"], "bad")
    s.arrow((880, 770), (880, 1160))
    s.label("да", 890, 796)
    s.box(780, 1160, 200, 70, ["REUSE"], "good")
    s.arrow((1895, 750), (1850, 750), (1850, 1160))
    s.label(["да,", "прежнее", "имя"], 1860, 800)
    s.box(1760, 1160, 180, 70, ["EXTEND"], "good")
    s.arrow((2010, 820), (2010, 1120), (2090, 1120), (2090, 1160))
    s.label(["да,", "новое имя"], 2020, 860)
    s.box(1990, 1160, 200, 70, ["CREATE"], "good")
    s.arrow((2300, 820), (2300, 1160))
    s.label("да", 2310, 850)
    s.box(2210, 1160, 230, 70, ["Черновик и отчёт", '"не готов"'], "bad")

    s.arrow((1850, 1230), (1850, 1270), (1610, 1270))
    s.arrow((2090, 1230), (2090, 1270), (1850, 1270), head=False)
    s.diamond(1450, 1270, 320, 160, ["Методолог одобряет", "изменение", "каталога?"])
    s.arrow((1290, 1270), (1230, 1270))
    s.label("да", 1248, 1258)
    s.box(1000, 1235, 230, 70, ["Ответственный добавляет", "или обновляет навык"], size=15)
    s.arrow((1450, 1350), (1450, 1385), (1230, 1385))
    s.label("нет", 1460, 1372)
    s.box(1000, 1350, 230, 70, ["Сохранить без", "изменения каталога"])

    s.end(1700, 1460)
    s.arrow((485, 1230), (485, 1460), (1680, 1460))
    s.arrow((880, 1230), (880, 1460), head=False)
    s.arrow((1000, 1270), (960, 1270), (960, 1460), head=False)
    s.arrow((1115, 1420), (1115, 1460), head=False)
    s.arrow((2325, 1230), (2325, 1460), (1720, 1460))
    s.label("конец", 1700, 1497, "middle")
    return s


def baseline():
    s = Svg(1100, 320)
    s.box(20, 20, 280, 110, ["Методолог описывает", "задачу"])
    s.box(20, 190, 280, 110, ["Описание инструментов,", "данных и прав ассистента"])
    s.box(420, 105, 260, 110, ["Языковая модель,", "один вызов"])
    s.box(800, 105, 260, 110, ["Сгенерированный", "навык"])
    s.arrow((300, 75), (360, 75), (360, 140), (420, 140))
    s.arrow((300, 245), (360, 245), (360, 180), (420, 180))
    s.arrow((680, 160), (800, 160))
    return s


def fixed_pipeline():
    s = Svg(1760, 420)
    s.panel(20, 20, 360, 400, "Вход", "grey")
    s.panel(390, 20, 1400, 400, "Фиксированный конвейер (без диалога)", "blue")
    s.panel(1430, 20, 1740, 400, "Выход", "mint")

    s.box(50, 85, 280, 110, ["Описание задачи", "и окружения"])
    s.box(50, 245, 280, 110, ["Черновик навыка", "из бейзлайна"])

    s.box(430, 85, 270, 110, ["1. Генерация корзины", "из 5 сценариев", "(проверка на утечки)"])
    s.box(760, 85, 270, 110, ["2. Прогон корзины", "на стенде", "(5 запусков ассистента)"])
    s.box(760, 245, 270, 110, ["3. Один проход правки", "навыка по трассам", "и ошибкам вызовов"])
    s.box(
        1090, 245, 270, 110, ["4. Повторный прогон", "корзины на стенде", "(5 запусков ассистента)"]
    )

    s.box(1465, 245, 240, 110, ["Исправленный навык", "(без вопросов", "методологу)"], fill="good")

    s.arrow((330, 140), (430, 140))
    s.arrow((330, 300), (725, 300), (725, 165), (760, 165))
    s.arrow((700, 140), (760, 140))
    s.arrow((895, 195), (895, 245))
    s.arrow((1030, 300), (1090, 300))
    s.arrow((1360, 300), (1465, 300))
    return s


def deployment_architecture():
    s = Svg(1580, 790)
    s.panel(520, 24, 930, 480, "Контур SkillFactory", "blue")
    s.panel(970, 24, 1556, 480, "Исполнение и модель", "green")

    # Left: Users & Edge Proxy
    s.box(24, 118, 206, 84, ["Методолог и", "владелец каталога"], size=16)
    s.box(24, 310, 206, 84, ["Внешние клиенты", "и автопроверки"], size=16)
    s.box(296, 202, 188, 108, ["Обратный прокси", "(вход, авторизация)"], size=16)

    s.arrow((230, 160), (266, 160), (266, 232), (296, 232))
    s.label("веб", 246, 148, "middle", size=14)
    s.arrow((230, 352), (266, 352), (266, 278), (296, 278))
    s.label("API", 246, 340, "middle", size=14)

    # Core SkillFactory
    s.box(580, 78, 250, 84, ["Сервер сессий", "(диалоги методолога)"], size=16)
    s.box(580, 214, 250, 84, ["Шлюз инференса", "(API, кэш, защита)"], size=16)
    s.box(580, 354, 250, 84, ["Реестр навыков", "(версии и согласование)"], size=16)

    s.arrow((484, 226), (508, 226), (508, 120), (580, 120))
    s.arrow((484, 256), (580, 256))
    s.arrow((484, 286), (508, 286), (508, 396), (580, 396))
    s.arrow((705, 298), (705, 354))
    s.label("каталог", 715, 330, size=14)

    # Execution & Model
    s.box(1005, 78, 225, 84, ["Песочница агента", "(цикл SkillFactory)"], size=16)
    s.box(1005, 214, 225, 84, ["Адаптер и ассистент", "(изолированные сессии)"], size=16)
    s.box(1305, 78, 225, 84, ["Внешняя языковая", "модель (API)"], size=16)
    s.box(1305, 214, 225, 84, ["Прослойка прав", "и сервисы данных"], size=16)

    # Core -> Execution
    s.arrow((830, 120), (1005, 120))
    s.label("сессия", 918, 108, "middle", size=14)
    s.arrow((1230, 120), (1305, 120))
    s.label("модель", 1267, 108, "middle", size=14)
    s.arrow((1117, 162), (1117, 214))
    s.label("проверки", 1106, 196, "end", size=14)
    s.arrow((830, 256), (1005, 256))
    s.label("прогон", 918, 244, "middle", size=14)
    s.arrow((1055, 162), (1055, 186), (878, 186), (878, 378), (830, 378), bridge=True)
    s.label("сохранение", 965, 176, "middle", size=14)
    s.arrow((830, 412), (1025, 412), (1025, 298))
    s.label("проба навыка", 928, 400, "middle", size=14)
    s.arrow((1230, 256), (1305, 256))
    s.label("данные", 1267, 244, "middle", size=14)
    s.arrow((1170, 214), (1170, 184), (1417, 184), (1417, 162))
    s.label("API модели", 1294, 174, "middle", size=14)

    # Bottom: Storage & Monitoring (start x1=566 so vertical session-DB drop runs cleanly outside)
    s.panel(566, 534, 1556, 766, "Хранение и мониторинг", "yellow")
    s.cylinder(600, 608, 224, 118, ["Хранилище сессий", "и версий навыков"], size=16)
    s.cylinder(875, 608, 215, 118, ["Каталог навыков", "(Git)"], size=16)
    s.box(1180, 616, 285, 102, ["Мониторинг", "и трассировка"], size=16)

    # Downward arrows to storage & monitoring (dashed slate for telemetry, bridged storage path)
    s.arrow((580, 146), (540, 146), (540, 667), (600, 667), bridge=True)
    s.arrow((712, 438), (712, 608))
    s.arrow((795, 438), (795, 512), (955, 512), (955, 609))
    s.label("публикация", 875, 502, "middle", size=14)
    s.arrow(
        (930, 464),
        (1145, 464),
        (1145, 667),
        (1180, 667),
        dashed=True,
        color="#6e7781",
    )
    s.label("метрики", 1135, 578, "end", size=14)
    s.arrow((1055, 612), (1055, 298), bridge=True)
    s.label("чтение навыков", 1065, 360, size=14)
    s.arrow(
        (1215, 298),
        (1215, 512),
        (1322, 512),
        (1322, 616),
        dashed=True,
        color="#6e7781",
    )
    s.label("трассы", 1272, 502, "middle", size=14)

    return s


def rollout_pipeline():
    s = Svg(1480, 340)
    s.panel(20, 20, 1460, 320, "Конвейер обновления модели, промптов и навыков", "blue")

    s.box(50, 100, 210, 96, ["Кандидат", "(модель, промпт", "или пакет навыков)"], size=15)
    s.box(315, 100, 215, 96, ["Контрольный прогон", "(бенчмарк и", "матрица режимов)"], size=15)
    s.diamond(665, 148, 170, 118, ["Пороги 1.2", "пройдены?"], size=15)
    s.box(820, 100, 190, 96, ["Теневой прогон", "(прошлые запросы)"], size=15)
    s.box(1065, 100, 190, 96, ["Канареечный", "запуск (1 отдел)"], size=15)
    s.box(1305, 100, 130, 96, ["Релиз", "в каталог"], fill="good", size=15)
    s.box(570, 238, 190, 62, ["Отклонить кандидата"], fill="bad", size=15)
    s.box(1065, 238, 190, 62, ["Откат версии в Git"], fill="bad", size=15)

    s.arrow((260, 148), (315, 148))
    s.arrow((530, 148), (580, 148))
    s.arrow((750, 148), (820, 148))
    s.label("да", 782, 136, "middle", size=14)
    s.arrow((665, 207), (665, 238))
    s.label("нет", 682, 226, size=14)
    s.arrow((1010, 148), (1065, 148))
    s.arrow((1255, 148), (1305, 148))
    s.label("ок", 1280, 136, "middle", size=14)
    s.arrow((1160, 196), (1160, 238))
    s.label("сбой", 1172, 222, size=14)

    return s


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/diagrams"
    for name, fn in [
        ("skill-factory-agent", agent),
        ("skill-factory-baseline", baseline),
        ("skill-factory-fixed-pipeline", fixed_pipeline),
        ("skill-factory-deployment-architecture", deployment_architecture),
        ("skill-factory-rollout-pipeline", rollout_pipeline),
    ]:
        with open(f"{out}/{name}.svg", "w", encoding="utf-8") as f:
            f.write(fn().render())
