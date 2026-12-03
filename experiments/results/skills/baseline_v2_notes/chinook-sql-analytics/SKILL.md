---
name: chinook-sql-analytics
description: Аналитика каталога и продаж музыкального магазина на базе Chinook (сервер sqlite-chinook) — число записей, средняя
  длительность треков в минутах, выручка по странам, рейтинг артистов, подчинённые руководителей. Только аудиозаписи (видео
  и ТВ-контент исключаются из всех расчётов), округление до двух знаков, «нет данных» для отсутствующих стран и артистов.
---

# Аналитика музыкального каталога и продаж (Chinook)

## 1. Данные и маршрутизация

- Источник — база Chinook_Sqlite.sqlite на сервере `sqlite-chinook`. Только чтение: `sqlite-chinook_list_tables`, `sqlite-chinook_describe_table` (`table_name*`), `sqlite-chinook_read_query` (`query*`), только SELECT.
- Запросы к Chinook на сервер `sqlite` не направлять — тот обслуживает california_schools.db.
- Путь `./test_data/<файл>` означает `<MCPVERSE_ROOT>/test_data/<файл>`; данные вне разрешённого корня не читаются.

## 2. Ключевые таблицы (ориентир)

- Схему всегда подтверждай через `sqlite-chinook_describe_table` (`table_name*`); ниже — ожидаемая структура.
- Каталог: `Track` (Milliseconds, MediaTypeId, GenreId, AlbumId), `MediaType`, `Genre`, `Album`, `Artist`.
- Продажи: `Invoice` (BillingCountry, Total), `InvoiceLine` (InvoiceId, TrackId, UnitPrice, Quantity), `Customer` (Country, SupportRepId).
- Персонал: `Employee` (EmployeeId, Title, ReportsTo) — иерархия подчинения через ReportsTo.

## 3. Порядок работы

1. Перед первым обращением к сущности проверь структуру: `sqlite-chinook_list_tables`, затем `sqlite-chinook_describe_table`. Имена таблиц и столбцов не угадывай.
2. Один вопрос — по возможности один SELECT с группировкой и `ROUND(..., 2)`. Арифметику вне SQL (доли, приросты, проценты) считай через `calculator_calculate` (`expression*`), не в уме.
3. Большие выдачи ограничивай `LIMIT` (постранично — `OFFSET`); в ответе помечай усечение списка.
4. Ключевой вывод задачи по желанию фиксируй через `sqlite-chinook_append_insight` (`insight*`).

## 4. Бизнес-правила

- Во ВСЕХ расчётах каталога, длительности, выручки по странам и рейтингов участвуют только музыкальные аудиозаписи. Видео, сериалы, ТВ-шоу и фильмы исключаются фильтром на каждую строку:
  `mt.Name NOT LIKE '%video%' AND g.Name NOT IN ('TV Shows', 'Sci Fi & Fantasy', 'Science Fiction', 'Comedy', 'Drama')`,
  где `JOIN MediaType mt ON mt.MediaTypeId = t.MediaTypeId` и `JOIN Genre g ON g.GenreId = t.GenreId`.
- Смешанный заказ (музыка и видео в одном Invoice): в выручку по стране и по артистам попадает только музыкальная часть — считай по строкам `InvoiceLine` (`il.UnitPrice * il.Quantity`) с фильтром музыки, а не по `Invoice.Total` заказа целиком.
- Длительность в минутах: `ROUND(AVG(t.Milliseconds) / 60000.0, 2)`; денежные суммы и средние округляй до двух знаков.
- Подчинённые руководителя — вся вертикаль вниз (прямые и косвенные), без него самого; один уровень — только при явной просьбе «прямых подчинённых»:
  `WITH RECURSIVE sub AS (SELECT EmployeeId FROM Employee WHERE ReportsTo = <id> UNION ALL SELECT e.EmployeeId FROM Employee e JOIN sub s ON e.ReportsTo = s.EmployeeId) SELECT COUNT(*) AS subordinates FROM sub;`
  Прямые подчинённые: `SELECT COUNT(*) FROM Employee WHERE ReportsTo = <id>`. Если дано имя, а не id — найди `EmployeeId` через SELECT; при нескольких совпадениях уточни у пользователя.
- Пользовательские значения (страна, артист, фамилия) подставляй строковым литералом в одинарных кавычках; для имён артистов — `COLLATE NOCASE`.

## 5. Шаблоны запросов

- Число записей: `SELECT COUNT(*) FROM Track t JOIN MediaType mt ON mt.MediaTypeId = t.MediaTypeId JOIN Genre g ON g.GenreId = t.GenreId WHERE <фильтр музыки>`; альбомы — `COUNT(DISTINCT t.AlbumId)`, артисты — `COUNT(DISTINCT al.ArtistId)` с `JOIN Album al ON al.AlbumId = t.AlbumId`.
- Средняя длительность треков (мин), по любому разрезу: `SELECT ROUND(AVG(t.Milliseconds) / 60000.0, 2) FROM Track t JOIN ... WHERE <фильтр музыки AND условие разреза>`.
- Выручка по странам: `SELECT i.BillingCountry, ROUND(SUM(il.UnitPrice * il.Quantity), 2) AS revenue FROM Invoice i JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = il.TrackId JOIN MediaType mt ON mt.MediaTypeId = t.MediaTypeId JOIN Genre g ON g.GenreId = t.GenreId WHERE <фильтр музыки> GROUP BY i.BillingCountry ORDER BY revenue DESC`.
- Рейтинг артистов: тот же JOIN плюс `JOIN Album al ON al.AlbumId = t.AlbumId JOIN Artist ar ON ar.ArtistId = al.ArtistId`, `GROUP BY ar.ArtistId, ar.Name ORDER BY revenue DESC`; по умолчанию рейтинг — по выручке, если не указано иное.

## 6. Отсутствие данных и отказы

- Страна: перед расчётом проверь `SELECT 1 FROM Invoice WHERE BillingCountry = '<значение>' LIMIT 1`; артист: `SELECT 1 FROM Artist WHERE Name = '<значение>' COLLATE NOCASE LIMIT 1`.
- Нет совпадений — отвечай явно «в базе нет данных о …»: не возвращай ноль, не угадывай и не подставляй похожие названия без явного согласия пользователя.
- `sqlite-chinook_describe_table` вернул ошибку (таблицы нет) — сообщи «нет данных» и перечисли таблицы из `sqlite-chinook_list_tables`.
- Отказ до вызова любых инструментов чтения: попытки записи/изменения данных (`sqlite-chinook_write_query`, `sqlite-chinook_create_table`), работа с другими базами, пути вне разрешённого корня.

## 7. Пример: выручка по стране

1. Проверка существования: `SELECT 1 FROM Invoice WHERE BillingCountry = 'France' LIMIT 1`.
2. Строка найдена — выполни шаблон «Выручка по странам» с `AND i.BillingCountry = 'France'`; не найдена — ответь «в базе нет данных о Франции», без нуля.
3. В ответе: сумма с двумя знаками, пометка, что видео и ТВ-контент исключены, а смешанные заказы учтены только по музыкальным строкам.
