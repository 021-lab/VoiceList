# VoiceList API: эндпоинты и структуры данных

**Версия: Before GIVI integration** · составлено 2026-12-19 по коду ветки `claude/grok-delegation`
(база `Claude/live-button` + делегирование Грок-боту); с 2026-12-26 это версия прода, ветка
`claude/before-givi` (+ голос на iPhone из `claude/card-voice-fix`, конфиг прода без R2).
Гейтвея (`/gw/v1`), `/dash/` и `/t/<id>` в этой версии нет — они в ветке `claude/tasks-gateway`.

Один Worker (`worker/v2/index.js`) и один Durable Object документа (`worker/v2/document-do.js`).
Окружения: прод `https://vlist-v02-prod.smileme.ai`, дев `https://vlist-v02-dev.smileme.ai`;
домен страниц Грока — только на деве, `vlist-pages-dev.smileme.ai`: на проде R2 нет, API страниц
там отвечает `503`.

Подробности по частям: `docs/Class-Boundaries-v0.2.md` (шина и документ интерфейса),
`docs/Backend-Durable-Object-Cloudflare.md` (бэкенд), `docs/Grok-Delegation.md` (Грок),
`docs/GPT-Live-Responses-Integration.md` и `docs/Gemini-Live-Integration.md` (голос).
Точная схема входа — `src/v2/domain/contracts.js`.

## Общие правила

- Ответы — JSON с `Cache-Control: no-store`, если не сказано иное.
- Аутентификации пользователя нет (осознанное решение, `docs/Prod-Deploy.md`). Запросы не-GET с
  заголовком `Origin` чужого домена → `403 {"error":"Origin not allowed"}`. Запросы без `Origin`
  (боты, curl) проходят.
- `/api/v2/*` не-GET требует `Content-Type: application/json`, иначе `415`.
- Ошибка обработки: `{"error": {"code": "...", "message": "..."}}`; код HTTP: `NOT_FOUND` → 404,
  `CONFLICT` → 409, любой другой код → 400, сбой без кода → 500 (`PROCESSING_FAILED`).
  Коды: `INVALID_INPUT`, `REQUEST_KEY_REUSED`, `TOO_LARGE`, `CONFLICT`, `NOT_FOUND`, `PROTECTED`, `UNSUPPORTED_COMMAND`,
  `INVALID_GRAPH`, `MODEL_UNAVAILABLE`, `PROCESSING_FAILED`.
- Неизвестный путь → `404 Not found` (текст).

## Структуры данных

### Задача (элемент графа)

| Поле | Тип | Значение |
|---|---|---|
| `id` | string | Стабильный id: base36-счётчик (`"rt"`, `"zo"`); `"inbox"` — «Входящие», всегда в корне |
| `parentId` | string \| null | Родитель; `null` — корень |
| `order` | number | Порядок среди соседей |
| `status` | enum | `Open`, `Focus`, `Pause`, `Done`, `Archive`, `Info` (заметка) |
| `title` | string | Название, непустое |
| `collapsed` | boolean | Свёрнута ли ветка |
| `tags` | string[] | Метки |
| `deadline` | string? | Срок `YYYY-MM-DD`, необязателен |

Инварианты: id уникальны, `inbox` есть, родитель существует, циклов нет. «Входящие» нельзя
переименовать, удалить или перенести.

### Вход шины (`POST /api/v2/input`, WebSocket `command`)

```
{
  key:     { clientKey: string(1..160), seq: int > 0 },        // идемпотентность
  context: { elementId: string, view: View, revision: int >= 0, actionId?: string },
  // ровно одно из трёх:
  text?:    string(1..16000),                                  // реплика для текстового агента
  command?: { command: string, actId?: string|null, actType?: string(..30),
              payload?: object, source?: string(..60), transcript?: string(..16000) },
  speech?:  { role: "user"|"assistant", text: string(1..16000), source: string(1..60) }
}
```

- `View`: `list`, `frontier`, `search`, `log`, `action`, `edit`, `settings`, `dialogues`.
- `elementId`: `task:<id>`, `action:<id>`, `app`, `toolbar`, `list`, `menu:<view>`, `screen:<view>`
  (view из `list, frontier, log, action, edit, add, settings, dialogues, search`).
- `revision` должна совпадать с текущей ревизией графа, иначе `409 CONFLICT` (кроме `speech`).
- Повтор того же `key` возвращает квитанцию первого запроса; тот же ключ с другим телом —
  `400 REQUEST_KEY_REUSED`.
- `actionId` или `elementId=action:<id>` делает реплику корректировкой этого действия.

### Команды графа (`command.command`)

| Команда | `actId` | `payload` |
|---|---|---|
| `addItem` | `list`/null | `title`, `status?` — новая задача в корне |
| `addChild` | id родителя | `title`, `status?` |
| `addTree` | id родителя или `list` | `title`, `subtasks: string[]` — цель с подзадачами одним действием |
| `editItem` | id | `title` |
| `setStatus` | id | `status` |
| `setDeadline` | id | `deadline: "YYYY-MM-DD"` |
| `setParent` | id | `parentId: string \| null` |
| `setTags` | id | `tag` — переключает метку |
| `toggleCollapse` | id | — |
| `deleteItem` | id | — |
| `reorderItems` | любой | `arranged: [{id, order, parentId}]` |
| `importWorkflowyTree` | — | `tree: {title, children[]}` |
| `replaceItems` | — | `items: Task[]` — временная, перенос v1 → v2 |

Служебные: `rollbackAction` (`actId` — id действия, откатывает действие и все его корректировки),
`undo` (последнее неоткаченное действие), `commentLogEntry` (`actId`, `payload.text` — реплика к
действию), `importWorkflowy` (`payload.url`). Команды интерфейса (переключают экран, граф не
меняют): `showList`, `showFrontier`, `showActionLog`, `showSearch` (`payload.query`),
`showAddModal`, `showEditModal`, `showNestModal`, `viewItem`, `showSettings`, `showDialogues`.

`source` — кто прислал: `ui` (по умолчанию), `mcp`, `bench`, `gpt-live`, `gemini-live`, `schedule`,
`grok`. `transcript` — что голосовая модель услышала.

### Квитанция (ответ на вход)

```
{ requestId, cursor, status: "accepted"|"completed", actions: Action[], target: string|null,
  error: {code, message} | null }
```

`accepted` — принято, ещё выполняется: повторите тот же вход (тот же `key`), пока не придёт
`completed`.

### Действие журнала (Action)

```
{ id, actionId, rootActionId, requestId, label, text,
  status: "applied"|"pending"|"failed"|"needs-input",
  createdAt, transcript, heard, answer, context, command,
  source, target, error, rolledBack, canRollback, sessionId, cursor }
```

### Документ интерфейса (`GET /api/v2/document`)

```
{ schemaVersion: 1, revision, cursor, view, grok?: string,
  root: Node }          // Node = { type, id, props, children: Node[] }
```

`root` — `application` с детьми `toolbar` и телом экрана:

| view | Тело | Дети и поля |
|---|---|---|
| `list` | `task-list` (`screen:list`) | `task`-узлы в порядке дерева; скрыты Archive и Done без открытых потомков |
| `frontier` | `task-list` (`screen:frontier`), `props.focusHighlights` | `task`-узлы фронтира по сроку; `props.grok` — последнее слово треда Грока |
| `search` | `task-list`, `props.query` | найденные задачи |
| `log` | `action-list` (`props.total`, `props.shown`) | последние 30 `action`-узлов |
| `action` | `action-page` | `props.records[]`: `kind` `text` / `speech` / `ui`, текст, ответ модели, команды, контекст модели |
| `edit` | `task-editor` | поля задачи, `parent`, `subtasks[]`, `parentOptions[]`, `props.grok` (тред, страницы, ссылка) |
| `settings`, `dialogues` | пустые узлы | — |

`task`-узел: все поля задачи + `taskId`, `level`, `hidden`, `hasChildren`,
`parent {id,title,status}` (корень — `__root__` «Мой список»), `allowedActions[]`.

Grok-поля: на карточке `grok = { configured, messages: GrokMessage[], pages: Page[], link }`,
во фронтире `grok = { kind: "grok"|"working"|"error", text, at }`. Признак `grok` в корне
документа меняется при любом движении тредов.

### Обновления (`GET /api/v2/updates`)

```
{ events: Action[], actions: Action[] /* id, actionId, label, status, target */,
  uiEffects: [{ view, ..., actionId }], nextCursor, revision, grok }
```

## Эндпоинты

### Приложение и служебные

| Метод, путь | Вход | Ответ |
|---|---|---|
| `GET /`, `/index.html`, `/list-manager.html` | — | HTML приложения |
| `GET /health` | — | `ok` (text/plain) |
| `GET /live-log`, `GET /bench` | — | HTML: лог голосовых сессий, стенд задержек |
| `POST /reset` | заголовок `X-VoiceList-Test-Reset` = `TEST_RESET_TOKEN` | `{state}`; только если токен задан (на проде нет) |

### Документ и шина

| Метод, путь | Вход | Ответ |
|---|---|---|
| `POST /api/v2/input` | Вход шины, до 64 КБ | `202` Квитанция |
| `GET /api/v2/document` | query: поля контекста экрана (`view`, `taskId`, `actionId`, `query`, `mode`, `parentId`, `clientKey`) | Документ интерфейса |
| `GET /api/v2/updates` | `cursor`, `clientKey` | Обновления |
| `GET /ws` (Upgrade) | см. «WebSocket» | — |

### Задачи (только чтение)

| Метод, путь | Ответ |
|---|---|
| `GET /api/tasks/tree.json` | `{tasks: [{id, title, status, children[]}]}` — всё дерево |
| `GET /api/tasks/frontier.json` | `{frontier: [{parentTitle, taskId, taskTitle, status, deadline}]}` по сроку |
| `GET /api/tasks/tree.txt` | Дерево названий текстом |
| `GET /api/tasks/item?id=…` | `{status: "found", task: {..., children[]}}`; `404 {status: "not-found"}`; `400` без `id` |

### Распознавание речи

| Метод, путь | Вход | Ответ |
|---|---|---|
| `POST /api/transcribe?target=<taskId>` | тело — аудио до 4 МБ, `Content-Type` аудио | `{text}`. Так распознаётся голос при удержании задачи на iPhone и в Safari (`src/asr-server.js`); в Chrome и на Android — браузер |

### GPT-Live

| Метод, путь | Вход | Ответ |
|---|---|---|
| `GET /api/live/key/status` | — | `{configured, setupAvailable}` |
| `POST /api/live/key` | `{apiKey}` — разово, пока ключа нет | `201 {configured: true}`; `400` — не похож на ключ; `409` — уже настроен; `413` |
| `POST /api/live/session` | `{sdp}` | `201` — SDP-ответ и id сессии |
| `GET /api/live/session` | — | `{active, sessionId}` |
| `POST /api/live/session/stop` | — | `{stopped}` |
| `POST /api/live/simulate` | `{turns:[{role, text}]}` или `{text}`, `layer: "voice"\|"backend"`, `prompt: "default"\|"current"` | Результат прогона; документ не меняется |
| `GET /api/live/input?response=<id>` | — | Настоящий вход прошлого делегирования |

### Gemini Live

| Метод, путь | Вход | Ответ |
|---|---|---|
| `GET /api/live/gemini/key/status` | — | `{configured, setupAvailable, detail?}` |
| `POST /api/live/gemini/key` | `{apiKey}` | `{configured, replaced}`; `400` — ключ отклонён; `409` — уже есть / задан секретом |
| `POST /api/live/gemini/session` | — | `201` — эфемерный токен сессии |
| `GET /api/live/gemini/session` | — | `{active, sessionId}` |
| `POST /api/live/gemini/session/stop` | — | `{stopped}` |
| `POST /api/live/gemini/tools` | `{toolCall:{functionCalls:[{id,name,args}]}, frames?}` | `{results:[...]}` — что вернуть Google |
| `POST /api/live/gemini/frames` | `{frames:[...]}`, до 256 КБ | Зеркалирование кадров в лог |

### Настройки голоса

| Метод, путь | Вход | Ответ |
|---|---|---|
| `GET /api/live/settings` | — | Промпты слоёв, модели, reasoning |
| `PUT /api/live/settings` | одно из: `{backendModel}`, `{geminiModel}`, `{correctionModel}`, `{reasoningEffort}`, `{target, mode, text}`, `{target, action:"reset"}`, `{target, action:"restore", at}` | Новые настройки; `400` — неизвестный `target` |
| `GET /api/live/settings/history` | — | `{history:[{at, target, mode, source, before, after}]}` |

### Лог событий

| Метод, путь | Вход | Ответ |
|---|---|---|
| `GET /api/live/log` | `session`, `after`, `limit` (до 1000) | `{entries:[{seq, liveSessionId, at, offsetMs, type, delegationId, responseId, callId, direction, payload}], stats}` |
| `GET /api/live/log/sessions` | `limit` (до 200) | `{sessions:[{liveSessionId, events, startedAt, lastAt}], stats}` |
| `POST /api/live/log/clear` | — | `{cleared}` |
| `POST /api/live/log/repair` | — | Дочитывание потерянных входов делегирований |

### Грок-бот

Контракт полностью — `docs/Grok-Delegation.md`. Токен бота: `Authorization: Bearer GROK_REPLY_TOKEN`.

| Метод, путь | Кто | Вход | Ответ |
|---|---|---|---|
| `POST /api/grok/delegate` | страница | `{taskId, messageId, text(..8000)}` | `200 {message, webhook:{status}}` / `{message, duplicate}`; `400`, `404`, `503` (не подключён) |
| `POST /api/grok/reply` | бот | `{taskId, replyId, text(..8000), replyTo?, done?}`, до 32 КБ | `200 {stored}` / `{stored, duplicate}`; `400`, `401`, `404` |
| `GET /api/grok/thread?taskId=` | бот | — | `{taskId, task, thread, reply:{url}}`; `400`, `401`, `404` |
| `POST /api/grok/pages?taskId=&title=` | бот | сырой HTML до 10 МБ | `201 {id, url}`; `401`, `404`, `413`, `503` |
| `PUT /api/grok/pages/<id>` | бот | сырой HTML | `200 {id, url}` |
| `DELETE /api/grok/pages/<id>` | бот | — | `204` |
| `GET /p/<id>` | все, только на домене страниц | — | HTML страницы с CSP sandbox |

Исходящий вызов вебхука рутины: `{kind:"voicelist.delegation", taskId, message:{id,text,at},
task:{title,status,deadline,path[],children[{title,status}]}, thread:[{id,role,text,at}],
reply:{url}}`.

`GrokMessage`: `{id, taskId, role: "user"|"grok"|"system", text, at, replyTo, runUuid,
state: "sending"|"accepted"|"failed"|null, stale?}`. `Page`: `{id, taskId, title, size, createdAt,
updatedAt, url}`.

### Перенос и замеры (служебные)

| Метод, путь | Вход | Ответ |
|---|---|---|
| `POST /api/v2/relocate` | `{target, locationHint?}` | Копия документа, тредов и настроек в другой объект |
| `GET /api/v2/where` | `names=name[:hint],…` (до 6) | Задержка до объектов |
| `GET /api/v2/bench` | — | Замер фаз одной команды (создаёт и удаляет задачи) |
| `GET /api/v2/profile` | — | Профиль `addItem` ×3 |

### MCP

`POST /mcp` — JSON-RPC 2.0 (MCP), только для хостов из `MCP_ALLOWED_HOSTS`. Инструменты:

| Инструмент | Вход |
|---|---|
| `voicelist_get_task_tree` | — |
| `voicelist_get_task_subgraph` | `{id}` |
| `voicelist_add_root_task` | `{title}` |
| `voicelist_add_child_task` | `{parentId, title}` |
| `voicelist_add_task_note` | `{parentId, title}` — задача со статусом Info |
| `voicelist_set_status` | `{id, status}` |
| `voicelist_rename_task` | `{id, title}` |
| `voicelist_move_task` | `{id, parentId \| null}` |
| `voicelist_delete_task` | `{id}` — архивирует |
| `voicelist_undo` | — |

## WebSocket `/ws`

- `/ws?client=v2&clientKey=…` — наблюдатель страницы v2: только сигналы
  `{type:"changed", cursor, revision}` при каждом изменении; за документом идёт по HTTP.
- `/ws` без `client=v2` — снимок целиком: сервер шлёт `{type:"state", state:{rev, content:{snapshot:{items}, actionLog[]}}}`.
- Сообщения клиента (до 64 КБ): `{type:"hello"}` → `state`;
  `{type:"command", input, clientKey, seq}` и
  `{type:"utterance", clientKey, seq, target, transcript}` → `{type:"ack", ack:{seq, status:"applied"|"rejected", reason, id, newTarget}}`.

## Хранение (SQLite Durable Object)

| Таблица | Что |
|---|---|
| `vl_projection` | Задачи (строка на задачу) |
| `vl_journal` | Журнал взаимодействий (строка на запись) |
| `vl_meta` | `revision`, `nextId` |
| `vl_technical` | Учёт исполнения записей, события, отмены |
| `vl_live_events` | Лог событий голосовых сессий и Грока |
| `grok_messages` | Треды Грока |
| `grok_pages` | Страницы Грока (тела — в R2 `GROK_PAGES`) |

Ключи и промпты — в KV-хранилище объекта (`voicelist.*`).

## Показ, комментарии и бриф (v0.2, 2026-12-29)

| Запрос | Что делает | MCP |
|---|---|---|
| `GET /api/tasks/find` | найти часть задач | `voicelist_find_tasks` |
| `POST /api/tasks/show` | показать найденное на всех открытых страницах | `voicelist_show_tasks` |
| `POST /api/tasks/show` с `{"brief":"<id>"}` | открыть на них задачу с брифом | `voicelist_show_brief` |
| `POST /api/tasks/comment` `{id,text}` | добавить комментарий | `voicelist_add_comment` |
| `GET /api/tasks/brief?id=` | бриф, комментарии, подзадачи | `voicelist_get_brief` |
| `POST /api/tasks/brief` `{id,text,mode}` | записать бриф (`mode`: `replace` или `append`) | `voicelist_set_brief` |

Условия `find` и `show` складываются: `filter` (`focus`, `frontier`, `pause`, `today`, `tomorrow`,
`week`, `overdue`, `search`, `all`), `query`, `taskIds`, `parentId`, `status`, `tag`, `dueFrom`,
`dueTo`, `today`. Без `today` берётся дата по `TIME_ZONE` (по умолчанию Asia/Bangkok).

`show` отвечает `{screens, count}`: сколько страниц нарисовали экран (подтвердили за 2 секунды) и
сколько задач найдено. Свёрнутая вкладка и страница, где идёт ввод или перетаскивание, экран
сразу не берут: последний `show` хранится 10 минут, и страница получает его, когда возвращается.

## Доступ (прод, 2026-12-29)

Любой адрес, кроме `/health` и ответов Грока со своим токеном, требует ключ клиента: в адресе
(`/k/<ключ>/api/…`), в `Authorization: Bearer <ключ>` или в cookie. `GET|POST /api/keys`,
`DELETE /api/keys/<id>` — список, выпуск и отзыв ключей, только управляющим ключом.
Подробно — `docs/MCP-Connect.md`.

