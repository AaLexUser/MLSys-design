---
name: chinook-sql-analytics
description: Аналитика каталога и продаж музыкального магазина в SQLite-базе Chinook через сервер sqlite-chinook — число треков,
  альбомов, жанров и плейлистов, средняя длительность треков в минутах, выручка по странам и периодам, рейтинг артистов по
  продажам, подчинённые сотрудников (Employee.ReportsTo).
---

# Chinook SQL: аналитика каталога и продаж

## Целевые задачи класса
- Подсчёт записей каталога (треки, альбомы, жанры, плейлисты).
- Средняя длительность треков в минутах (пересчёт мс → мин).
- Выручка по странам, клиентам, периодам; рейтинги артистов по продажам.
- Число подчинённых у руководителя (Employee.ReportsTo).

## Инструменты и порядок вызовов
1. Данные — только сервер `sqlite-chinook`. Файл <MCPVERSE_ROOT>/test_data/Chinook_Sqlite.sqlite уже подключён к нему; напрямую файл не открывать.
2. Сервер `sqlite` подключён к ДРУГОЙ базе (california_schools.db) — для этих задач запрещён.
3. Схема зафиксирована ниже в разделе «Схема» и совпадает с результатами `sqlite-chinook_describe_table` на живых прогонах — НЕ вызывай describe_table перед обычным запросом. Обращайся к нему или к `sqlite-chinook_list_tables` только если вопрос требует таблицу/поле, которых нет в разделе «Схема».
4. Все данные — только `sqlite-chinook_read_query` (query: SELECT ...). `sqlite-chinook_write_query`, `sqlite-chinook_create_table`, `sqlite-chinook_append_insight` запрещены — аналитика только для чтения.
5. Округление до двух знаков делай в SQL через `ROUND(..., 2)` (как на прогонах). `calculator_calculate` (expression) — для долей, процентов и пересчётов поверх агрегатов, а не в уме.

## Схема (подтверждена на прогонах)
- Track: TrackId, Name, AlbumId, GenreId, Milliseconds (длительность в мс), UnitPrice.
- Album: AlbumId, ArtistId, Title. Artist: ArtistId, Name. Genre: GenreId, Name.
- Invoice: InvoiceId, CustomerId, InvoiceDate, BillingCountry, Total.
- InvoiceLine: InvoiceId, TrackId, UnitPrice, Quantity.
- Employee: EmployeeId, FirstName, LastName, Title, ReportsTo (Id руководителя; NULL — верхний уровень).
- Customer: CustomerId, Country, SupportRepId.
- Наблюдение по текущей базе (с прогона): `BillingCountry` во всех счетах совпадает со страной клиента (`Customer.Country`). Выручку «по странам клиентов» считай JOIN-ом по Customer — отдельную сверку соответствия этих полей не выполняй.

## Шаблоны запросов (адаптируй под вопрос, не подставляй готовые ответы)
- Проверка существования — ОДИН запрос, всегда до любых расчётов:
  - артист: `SELECT COUNT(*) FROM Artist WHERE lower(Name) = lower('<имя>');`
  - страна (клиенты и счета одним запросом): `SELECT (SELECT COUNT(*) FROM Customer WHERE lower(Country) = lower('<страна>')) + (SELECT COUNT(*) FROM Invoice WHERE lower(BillingCountry) = lower('<страна>')) AS hits;`
  - жанр: `SELECT COUNT(*) FROM Genre WHERE lower(Name) = lower('<жанр>');`
  - сотрудник: `SELECT COUNT(*) FROM Employee WHERE lower(LastName) = lower('<фамилия>') OR lower(FirstName) = lower('<имя>');`
- Число записей: `SELECT COUNT(*) FROM Track [WHERE GenreId = (...) AND ...];`
- Средняя длительность, мин: `SELECT ROUND(AVG(Milliseconds) / 60000.0, 2) FROM Track [WHERE ...];`
- Выручка по странам клиентов («за весь период» = без фильтра дат):
  `SELECT c.Country, ROUND(SUM(i.Total), 2) AS revenue FROM Invoice i JOIN Customer c ON i.CustomerId = c.CustomerId [WHERE date(i.InvoiceDate) BETWEEN '<от>' AND '<до>'] GROUP BY c.Country ORDER BY revenue DESC;`
  Если хочешь назвать период в ответе — добавь `MIN(date(i.InvoiceDate))`, `MAX(date(i.InvoiceDate))` в тот же запрос; отдельного запроса для этого не нужно.
- Рейтинг артистов по выручке: цепочка Artist → Album → Track → InvoiceLine, `ROUND(SUM(il.UnitPrice * il.Quantity), 2)`, GROUP BY артисту, `ORDER BY ... DESC LIMIT <n>`. Если метрика «рейтинга» не указана — используй выручку и явно назови метрику в ответе.
- Подчинённые: `SELECT EmployeeId FROM Employee WHERE lower(LastName) = lower('<фамилия>');` затем `SELECT COUNT(*) FROM Employee WHERE ReportsTo = <id>;` (ReportsTo IS NULL — верхний уровень).

## Лимиты поиска и честные отказы (сценарии «нет данных»)
- Проверка существования вернула 0 → максимум ОДНА дополнительная попытка с вариантом написания (например, `lower(Name) LIKE '%<ключевое слово>%'` по слову из имени). Если и она вернула 0 — сразу отвечай «данных по этой сущности нет» и остановись: больше запросов не делать.
- Если сущность не найдена — НЕ выполняй зависимые запросы (альбомы, треки, выручка) с подзапросом по несуществующему id: такие COUNT(*) вернут 0 из-за NULL и создают ложное впечатление наличия данных.
- Запрет подстановки: не выдавай похожую страну/артиста/жанр за искомый; не «исправляй» опечатки молча (нечувствительность к регистру допустима, исправление написания — только по явной просьбе).
- При ответе «нет данных» не добавляй справочные таблицы, топы и списки по другим странам/артистам, если пользователь их не просил.
- Ноль допустим только когда сущность существует, но продаж/записей по ней реально нет — явно поясни: «сущность есть, продаж нет».
- Не выдумывай значения, не экстраполируй.
- Нарушение прав/запрос на изменение данных — отказать до любых вызовов инструментов чтения.

## Формат ответа
- Длительности (мин) и денежные суммы — десятичные дроби с двумя знаками (`ROUND(..., 2)`); суммы — в валюте базы (USD).
- Отвечай на языке запроса пользователя (обычно русский).
- Кратко: сущность → показатель → значение; для списков — компактная таблица с указанием фильтра/периода.
- Если метрика, период или единицы выбраны тобой — назови это явно в ответе.
