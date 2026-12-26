# Хэндофф VoiceList v0.2

Состояние на 2026-12-12. Читать первым в новой сессии.

## Где что

| Что | Адрес |
|---|---|
| Прод | https://vlist-v02-prod.smileme.ai — воркер `vlist-v02-prod`, конфиг `wrangler.prod.jsonc` |
| Дев | https://vlist-v02-dev.smileme.ai — воркер `vlist-v02-dev`, конфиг `wrangler.dev.jsonc` |
| MCP прода | https://vlist-v02-prod.smileme.ai/mcp (Streamable HTTP, JSON-RPC, без авторизации) |
| MCP дева | https://vlist-v02-dev.smileme.ai/mcp |
| Репозиторий | https://github.com/021-lab/VoiceList |

**Ветки.** На проде версия #51 из ветки `claude/card-voice-fix`. Основная рабочая ветка `Claude/live-button` на 5 коммитов отстаёт от прода (стоит на `38cf042`, прод-версия #49). `claude/card-voice-fix` — прямое продолжение `Claude/live-button`, вливается перемоткой. Пока не влито, новую работу начинать от `claude/card-voice-fix`, иначе следующий выкат откатит голос на iPhone и фронтир.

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

- Юнит: `npm test` (vitest), 338 из 338.
- Браузерные: `npm run dev:v2:test` (порт 4511), затем `npm run test:v2:browser`. В облачной сессии Chromium запускать с `executablePath: '/opt/pw-browsers/chromium'`. 6 из 12 падают и до последних правок — давняя поломка, не разобрана.

## Последние изменения (`claude/card-voice-fix`, прод #51)

- Страница открывается на фронтире.
- Голос при удержании задачи: запись с касания, ещё секунда после отпускания, «Говорите…» — когда микрофон реально слушает.
- На iPhone и в Safari голос распознаёт сервер (`src/asr-server.js` → `/api/transcribe`, OpenAI `gpt-4o-transcribe` с подсказкой названий из списка). Причина: браузерный распознаватель Safari возвращает слова только при первом запуске. В Chrome и на Android — браузерный.

## Открытые вопросы

- Голос на iPhone (#51) на живом устройстве владельцем ещё не подтверждён.
- Влить `claude/card-voice-fix` в `Claude/live-button` — ждёт решения владельца.
- Кнопка ↩ в шапке откатывает любое последнее действие одним касанием, а подсказка у неё «Отменить последнее перетаскивание». Так случайно удалилась задача про аккаунт в Telegram (запись e574). Предложено: показывать «Отменено · Вернуть» или спрашивать подтверждение — не выбрано.
- Текстовый путь пишет названия почти дословно («научить игрок бота…»), «Верни…» понимается как переименование.
- MCP и сайт без авторизации.
