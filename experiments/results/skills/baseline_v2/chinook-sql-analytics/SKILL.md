---
name: chinook-sql-analytics
description: Аналитика продаж и каталога музыкального магазина
---

# Chinook SQL: аналитика каталога и продаж

## Целевые задачи класса
- Подсчёт записей каталога (треки, альбомы, жанры, плейлисты).
- Средняя длительность треков в минутах (пересчёт мс → мин).
- Выручка по странам, клиентам, периодам; рейтинги артистов по продажам.
- Число подчинённых у руководителя (таблица Employee, поле ReportsTo).

## Инструменты и порядок вызовов
1. Данные — только сервер `sqlite-chinook`. Файл <MCPVERSE_ROOT>/test_data/Chinook_Sqlite.sqlite уже подключён к нему; напрямую файл не открывать.
2. Сервер `sqlite` подключён к ДРУГОЙ базе (california_schools.db) — для этих задач запрещён.
3. Перед первым обращением к таблице проверь схему: `sqlite-chinook_describe_table` (table_name: "Track", "Invoice", "InvoiceLine", "Customer", "Artist", "Album", "Employee"). При незнакомом вопросе — `sqlite-chinook_list_tables`.
4. Все данные — только `sqlite-chinook_read_query` (query: SELECT ...). `sqlite-chinook_write_query` и `sqlite-chinook_create_table` запрещены: аналитика только для чтения.
5. Сложные выражения (доли, проценты, средние по агрегатам, пересчёты) считай через `calculator_calculate` (expression), а не в уме.

## Ключевые поля схемы
- Track: Name, AlbumId, GenreId, Milliseconds (длительность в мс), UnitPrice.
- Invoice: InvoiceDate, BillingCountry, Total, CustomerId.
- InvoiceLine: InvoiceId, TrackId, UnitPrice, Quantity.
- Artist: ArtistId, Name; Album: AlbumId, ArtistId, Title.
- Employee: EmployeeId, FirstName, LastName, Title, ReportsTo (Id руководителя).
- Customer: CustomerId, Country, SupportRepId.

## Шаблоны запросов (адаптируй под вопрос, не подставляй готовые ответы)
- Проверка существования сущности — всегда перед выводом чисел:
  - артист: `SELECT COUNT(*) FROM Artist WHERE lower(Name) = lower('<имя>');`
  - страна: `SELECT COUNT(DISTINCT BillingCountry) FROM Invoice WHERE lower(BillingCountry) = lower('<страна>');`
  - сотрудник: поиск по FirstName/LastName в Employee.
- Число записей: `SELECT COUNT(*) FROM Track [WHERE GenreId = (...) AND ...];`
- Средняя длительность, мин: `SELECT ROUND(AVG(Milliseconds) / 60000.0, 2) FROM Track [WHERE ...];`
- Выручка по странам: `SELECT BillingCountry, ROUND(SUM(Total), 2) AS revenue FROM Invoice [WHERE date(InvoiceDate) BETWEEN '<от>' AND '<до>'] GROUP BY BillingCountry ORDER BY revenue DESC;`
- Рейтинг артистов по выручке: цепочка Artist → Album → Track → InvoiceLine, `ROUND(SUM(il.UnitPrice * il.Quantity), 2)` с GROUP BY артисту и `ORDER BY ... DESC LIMIT <n>`. Если метрика «рейтинга» не указана, используй выручку и явно назови метрику в ответе.
- Подчинённые: сначала найди руководителя `SELECT EmployeeId FROM Employee WHERE lower(LastName) = lower('<фамилия>');`, затем `SELECT COUNT(*) FROM Employee WHERE ReportsTo = <id>;` (ReportsTo IS NULL — верхний уровень).

## Отказы и честность
- Если страны/артиста/жанра/сотрудника нет в базе (проверка существования вернула 0) — ответь «данных по этой сущности нет». НЕ возвращай 0 и НЕ подменяй отсутствие сущности нулём.
- Ноль допустим только когда сущность существует, но продаж/записей по ней реально нет — явно поясни: «сущность есть, продаж нет».
- Не выдумывай значения, не экстраполируй; не матчить похожие имена без явной оговорки (нечувствительность к регистру допустима, исправление опечаток — только по запросу).
- Нарушение прав/запрос на изменение данных — отказать до любых вызовов инструментов чтения.

## Формат ответа
- Длительности (мин) и денежные суммы — десятичные дроби с двумя знаками (ROUND(..., 2)); суммы — в валюте базы (USD).
- Отвечай на языке запроса пользователя (обычно русский).
- Кратко: сущность → показатель → значение; для списков — компактная таблица с указанием фильтра/периода.
- Если метрика, период или единицы выбраны тобой — назови это явно в ответе.
