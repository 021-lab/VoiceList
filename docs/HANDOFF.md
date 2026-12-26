# Хэндофф VoiceList v0.2

Состояние на 2026-12-26. Читать первым в новой сессии.

## Где что

| Что | Адрес |
|---|---|
| Прод | https://vlist-v02-prod.smileme.ai — воркер `vlist-v02-prod`, конфиг `wrangler.prod.jsonc` |
| Дев | https://vlist-v02-dev.smileme.ai — воркер `vlist-v02-dev`, конфиг `wrangler.dev.jsonc` |
| MCP прода | https://vlist-v02-prod.smileme.ai/mcp (Streamable HTTP, JSON-RPC, без авторизации) |
| MCP дева | https://vlist-v02-dev.smileme.ai/mcp |
| Репозиторий | https://github.com/021-lab/VoiceList |

**Ветки.** На проде версия «Before GIVI integration» из ветки `claude/before-givi`: коммит `2f20aa5` (список с перетаскиваемыми карточками, тред Грока на карточке, спецификация API `docs/API-Spec.md`) + голос на iPhone из `claude/card-voice-fix` + конфиг прода без R2. **Новую работу начинать от `claude/before-givi`.**

| Ветка | Что в ней | Где |
|---|---|---|
| `claude/before-givi` | Версия прода | прод |
| `Claude/live-button` | Основная, отстаёт: нет голоса iPhone, Грока и спецификации | — |
| `claude/card-voice-fix` | Голос на iPhone; влита в `claude/before-givi` | — |
| `claude/grok-delegation` | Делегирование Грок-боту и `docs/API-Spec.md`; влита в `claude/before-givi` до `2f20aa5` | — |
| `claude/health-version` | Грок + заголовок `X-VoiceList-Service` у `/health` (тест другой сессии) | дев |
| `claude/tasks-gateway` | Гейтвей `/gw/v1`, дашборд `/dash/`, страницы агентов `/t/<id>`; был на проде #52, снят 2026-12-26 | — |

Дев (`vlist-v02-dev`) сейчас на `claude/health-version`. Грок там подключён к тестовой рутине (эхо): адрес вебхука, ключ и токен переданы при выкате как `--var`, обычный `npm run deploy:cloudflare` их сбросит — переложить в секреты.

## Правила работы

- Ветвиться от актуальной ветки прода (см. выше), не от `main`: `main` отстаёт, его выкат роняет прод.
- Своя ветка `claude/<2–4-слова>` в отдельном `git worktree`; в `Claude/live-button` вливать только по просьбе владельца.
- Выкат: `npm run deploy:prod` (чистое дерево, юнит-тесты, сборка, выкат). Дев — только по прямой просьбе: `npm run deploy:cloudflare`.
- Откат: `npm run rollback:prod -- --list`, затем `npm run rollback:prod -- <version-id>`. Подробно — `docs/Prod-Deploy.md`.
- Решения и их причины — `docs/DECISIONS.md`; новое решение дописывать туда же.

## MCP: инструменты

`voicelist_get_task_tree`, `voicelist_get_task_subgraph`, `voicelist_add_root_task`, `voicelist_add_child_task`, `voicelist_add_task_note`, `voicelist_set_status`, `voicelist_rename_task`, `voicelist_move_task`, `voicelist_delete_task` (архив, не удаление), `voicelist_undo`. Код — `worker/v2/mcp.js`. Доступ ограничен только списком хостов `MCP_ALLOWED_HOSTS`. Голос и текстовый агент MCP не используют: вызывают инструменты на сервере напрямую (через MCP ~6 с на ответ, решение от 2026-10-22).

Проверка: `curl -X POST https://vlist-v02-prod.smileme.ai/mcp -H 'content-type: application/json' -H 'accept: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'`

## Служебные адреса для диагностики

- Журнал документа: `/api/v2/document?view=log` (последние 30 действий), `/api/v2/document?view=action&actionId=eNNN` (цепочка одного действия).
- Задача: `/api/tasks/item?id=<id>`.
- Лог живого голоса: `/api/live/log/sessions`, `/api/live/log?session=<id>`.

## Тесты

- Юнит: `npm test` (vitest), 398 из 398 на `claude/before-givi`.
- Браузерные: `npm run dev:v2:test` (порт 4511), затем `npm run test:v2:browser`. В облачной сессии Chromium запускать с `executablePath: '/opt/pw-browsers/chromium'`. 6 из 12 падают и до последних правок — давняя поломка, не разобрана.

## Голос на iPhone (`claude/card-voice-fix`, на проде)

- Страница открывается на фронтире.
- Голос при удержании задачи: запись с касания, ещё секунда после отпускания, «Говорите…» — когда микрофон реально слушает.
- На iPhone и в Safari голос распознаёт сервер (`src/asr-server.js` → `/api/transcribe`, OpenAI `gpt-4o-transcribe` с подсказкой названий из списка). Причина: браузерный распознаватель Safari возвращает слова только при первом запуске. В Chrome и на Android — браузерный.

## Грок-бот

Контракт — `docs/Grok-Delegation.md`, инструкция боту — `docs/Grok-Bot-Routine.md`, все эндпоинты — `docs/API-Spec.md`. На проде секретов Грока нет: блок на карточке пишет «Грок не подключён». Страницы Грока (R2) на проде выключены, на деве работают.

## Открытые вопросы

- Голос на iPhone (#51) на живом устройстве владельцем ещё не подтверждён.
- Влить `claude/before-givi` в `Claude/live-button` — ждёт решения владельца.
- Гейтвей и `/dash/` (`claude/tasks-gateway`) — вернуть на прод или дорабатывать: ждёт решения владельца.
- Кнопка «Открыть в Гроке» без `GROK_BOT_ID` открывает основного бота; id бота не задан.
- Кнопка ↩ в шапке откатывает любое последнее действие одним касанием, а подсказка у неё «Отменить последнее перетаскивание». Так случайно удалилась задача про аккаунт в Telegram (запись e574). Предложено: показывать «Отменено · Вернуть» или спрашивать подтверждение — не выбрано.
- Текстовый путь пишет названия почти дословно («научить игрок бота…»), «Верни…» понимается как переименование.
- MCP и сайт без авторизации.
