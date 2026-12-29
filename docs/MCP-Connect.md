# Подключение агента к VoiceList по MCP

| | |
|---|---|
| Адрес | `https://vlist-v02-prod.smileme.ai/mcp` |
| Транспорт | Streamable HTTP (JSON-RPC 2.0 через `POST`, ответ — JSON, без сессий; `GET` отвечает 405) |
| Авторизация | нет. Любой, кто знает адрес, может читать и менять список: не публикуйте его |

Это боевой список: всё, что агент меняет, владелец видит сразу.

## Подключить

**Claude Code**

```bash
claude mcp add --transport http voicelist https://vlist-v02-prod.smileme.ai/mcp
claude mcp list
```

Либо файл `.mcp.json` в корне проекта:

```json
{ "mcpServers": { "voicelist": { "type": "http", "url": "https://vlist-v02-prod.smileme.ai/mcp" } } }
```

**Codex CLI** — `~/.codex/config.toml`:

```toml
[mcp_servers.voicelist]
url = "https://vlist-v02-prod.smileme.ai/mcp"
```

**claude.ai и приложения Claude** — в настройках раздел Connectors (или Customize → Connectors),
«Add custom connector», вставить адрес, аутентификацию не включать.

**Другой клиент** — указать адрес как удалённый MCP-сервер с транспортом Streamable HTTP.

**Облачной среде агента** нужен сетевой доступ к `vlist-v02-prod.smileme.ai`.

## Проверить

```bash
curl -s -X POST https://vlist-v02-prod.smileme.ai/mcp \
  -H 'content-type: application/json' -H 'accept: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

## Инструменты

`?` — необязательный аргумент. `id` и `parentId` — точные id задач из дерева или поиска.

| Инструмент | Аргументы | Что делает |
|---|---|---|
| `voicelist_get_task_tree` | — | дерево задач без архива |
| `voicelist_get_task_subgraph` | `id` | путь, свойства задачи и прямые подзадачи |
| `voicelist_find_tasks` | условия ниже | найти часть задач |
| `voicelist_add_root_task` | `title` | новая задача в корне |
| `voicelist_add_child_task` | `parentId`, `title` | новая подзадача |
| `voicelist_add_task_note` | `parentId`, `title` | заметка (подзадача со статусом Info) |
| `voicelist_set_status` | `id`, `status` | `Open`, `Focus`, `Pause`, `Done`, `Archive`, `Info` |
| `voicelist_rename_task` | `id`, `title` | переименовать |
| `voicelist_move_task` | `id`, `parentId` | перенести; `parentId: null` — в корень |
| `voicelist_delete_task` | `id` | в архив |
| `voicelist_add_comment` | `id`, `text` | комментарий к задаче |
| `voicelist_get_brief` | `id` | бриф, комментарии, подзадачи |
| `voicelist_set_brief` | `id`, `text`, `mode?` | записать бриф; `mode`: `replace` (по умолчанию) или `append` |
| `voicelist_show_tasks` | условия ниже | показать найденное на открытой странице пользователя |
| `voicelist_show_brief` | `id` | открыть на ней задачу с брифом |
| `voicelist_undo` | — | отменить последнее изменение, чьим бы оно ни было |

Условия для `find_tasks` и `show_tasks` складываются: `filter?` (`focus`, `frontier`, `pause`,
`today`, `tomorrow`, `week`, `overdue`, `search`, `all`), `query?`, `taskIds?`, `parentId?`,
`status?`, `tag?`, `dueFrom?`, `dueTo?`, `today?` (даты `YYYY-MM-DD`).

## Правила для агента

- Перед изменением найдите задачу (`find_tasks` или `get_task_tree`); id не выдумывайте.
- Бриф перед правкой прочитайте: `replace` заменяет его целиком.
- `show_*` переключает экран человека — только по его просьбе. Ответ `screens: 0` означает, что
  открытой страницы нет и никто ничего не увидел.
- `undo` отменяет последнее действие всего списка, в том числе сделанное человеком.
