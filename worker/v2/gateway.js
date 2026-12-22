/** «Задачи» as an interface of the Gateway.
 *
 *  The tree in this object stays the one place where tasks live. This module is the face the
 *  Gateway shows to its clients: the Dashboard bookmark, Claude and bots. A client calls with a
 *  key the Gateway issued (Policies on the phone decide who gets one); the Dashboard page is
 *  served from this same origin and is let in as the client «dashboard», like the VoiceList
 *  page itself. A person talks to a task: the line goes to the task's executor, which is the
 *  text agent of the list, or the external agent the task was delegated to.
 *  Contract: docs/Gateway-Tasks.md. */

export const OPEN_STATUSES = new Set(['Open', 'Focus', 'Pause']);
export const STATUSES = ['Open', 'Focus', 'Pause', 'Done', 'Archive', 'Info'];
export const STATUS_TITLES = { Open: 'открыта', Focus: 'в фокусе', Pause: 'на паузе', Done: 'сделана', Archive: 'в архиве', Info: 'заметка' };
export const MAX_LINE = 4000;
const CLIENT_NAME = /^[a-z][a-z0-9-]{1,31}$/;
export const SCOPES = { read: ['read'], talk: ['read', 'talk'], write: ['read', 'talk', 'write', 'delegate'] };

export async function sha256(value) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value));
  return [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, '0')).join('');
}
const randomKey = () => 'gw_' + [...crypto.getRandomValues(new Uint8Array(24))].map(byte => byte.toString(16).padStart(2, '0')).join('');

/** Clients of the interface. The key is shown once, at issue; only its hash is kept. */
export class GatewayClients {
  constructor({ sql, now = () => new Date().toISOString() }) {
    Object.assign(this, { sql, now });
    sql.exec(`CREATE TABLE IF NOT EXISTS gw_clients (
      name TEXT PRIMARY KEY, key_hash TEXT NOT NULL, scope TEXT NOT NULL,
      created_at TEXT NOT NULL, revoked_at TEXT)`);
  }
  list() { return this.sql.exec('SELECT name, scope, created_at, revoked_at FROM gw_clients ORDER BY name').toArray(); }
  async issue({ name, scope = 'talk' } = {}) {
    if (!CLIENT_NAME.test(name || '')) return { status: 400, body: { error: 'name: латиница, цифры, дефис, 2–32 знака' } };
    if (!SCOPES[scope]) return { status: 400, body: { error: 'scope: read, talk или write' } };
    const key = randomKey();
    // Issuing again under the same name replaces the key: that is how a leaked one is rotated.
    this.sql.exec('INSERT OR REPLACE INTO gw_clients (name, key_hash, scope, created_at, revoked_at) VALUES (?,?,?,?,NULL)', name, await sha256(key), scope, this.now());
    return { status: 201, body: { name, scope, key } };
  }
  revoke(name) {
    const found = this.sql.exec('SELECT name FROM gw_clients WHERE name = ? AND revoked_at IS NULL', name).toArray()[0];
    if (!found) return { status: 404, body: { error: 'клиент не найден' } };
    this.sql.exec('UPDATE gw_clients SET revoked_at = ? WHERE name = ?', this.now(), name);
    return { status: 200, body: { name, revoked: true } };
  }
  async check(key) {
    if (typeof key !== 'string' || !key.startsWith('gw_')) return null;
    const found = this.sql.exec('SELECT name, scope FROM gw_clients WHERE key_hash = ? AND revoked_at IS NULL', await sha256(key)).toArray()[0];
    return found ? { name: found.name, rights: SCOPES[found.scope] } : null;
  }
}

/** The conversation of a person with a task. A line to the list's agent keeps the id of the
 *  journal entry it became; its answer is read from the journal, so it is never copied. */
export class TaskDialog {
  constructor({ sql, now = () => new Date().toISOString() }) {
    Object.assign(this, { sql, now });
    sql.exec(`CREATE TABLE IF NOT EXISTS gw_dialog (
      n INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL,
      at TEXT NOT NULL, client TEXT, request_id TEXT, agent_task TEXT)`);
    sql.exec('CREATE INDEX IF NOT EXISTS gw_dialog_task ON gw_dialog (task_id, n)');
  }
  add({ taskId, role, text, client = null, requestId = null, agentTask = null }) {
    this.sql.exec('INSERT INTO gw_dialog (task_id, role, text, at, client, request_id, agent_task) VALUES (?,?,?,?,?,?,?)', taskId, role, text, this.now(), client, requestId, agentTask);
    return this.sql.exec('SELECT MAX(n) AS n FROM gw_dialog WHERE task_id = ?', taskId).toArray()[0].n;
  }
  rows(taskId) { return this.sql.exec('SELECT * FROM gw_dialog WHERE task_id = ? ORDER BY n', taskId).toArray(); }
  counts() {
    const counts = new Map();
    for (const row of this.sql.exec('SELECT task_id, COUNT(*) AS c, MAX(at) AS last FROM gw_dialog GROUP BY task_id').toArray()) counts.set(row.task_id, { count: row.c, last: row.last });
    return counts;
  }
}

// ---------- the tree as clients see it ----------

export function pathOf(items, id) {
  const byId = new Map(items.map(item => [item.id, item]));
  const path = [];
  for (let current = byId.get(byId.get(id)?.parentId); current; current = byId.get(current.parentId)) path.unshift(current.title);
  return path;
}
export function childrenOf(items, id) {
  return items.filter(item => item.parentId === id).sort((a, b) => a.order - b.order);
}
/** Tree order: a parent before its children, siblings by `order`. */
export function treeOrder(items) {
  const out = [];
  const walk = (parentId, level) => { for (const item of childrenOf(items, parentId)) { out.push({ item, level }); walk(item.id, level + 1); } };
  walk(null, 0);
  return out;
}
export function taskSummary(items, item, extra = {}) {
  const children = childrenOf(items, item.id);
  return {
    id: item.id, title: item.title, status: item.status, deadline: item.deadline || null, tags: item.tags || [],
    parentId: item.parentId ?? null, path: pathOf(items, item.id),
    openChildren: children.filter(child => OPEN_STATUSES.has(child.status)).length, children: children.length, ...extra
  };
}
/** What «покажи задачи» shows: the open tasks, focus first, then by deadline, then tree order. */
export function listTasks(items, { all = false, dialog = new Map(), agents = new Map() } = {}) {
  const ordered = treeOrder(items).filter(({ item }) => item.id !== 'inbox' && (all || OPEN_STATUSES.has(item.status)));
  const rank = (item) => (item.status === 'Focus' ? 0 : item.status === 'Open' ? 1 : 2);
  return ordered.map(({ item, level }, index) => ({ entry: taskSummary(items, item, { level, talk: dialog.get(item.id) || null, agent: agents.get(item.id) || null }), index }))
    .sort((a, b) => rank(a.entry) - rank(b.entry) || (a.entry.deadline || '9999').localeCompare(b.entry.deadline || '9999') || a.index - b.index)
    .map(({ entry }) => entry);
}
/** The task as an external agent reads it: plain text, no ids it could misuse. */
export function taskText(items, id) {
  const item = items.find(entry => entry.id === id);
  if (!item) return null;
  const lines = [`Задача: ${item.title}`, `Статус: ${STATUS_TITLES[item.status] || item.status}`];
  const path = pathOf(items, id);
  if (path.length) lines.push(`Входит в: ${path.join(' → ')}`);
  if (item.deadline) lines.push(`Срок: ${item.deadline}`);
  if (item.tags?.length) lines.push(`Метки: ${item.tags.join(', ')}`);
  const children = childrenOf(items, id).filter(child => child.status !== 'Archive');
  if (children.length) { lines.push('Подзадачи:'); for (const child of children) lines.push(`- ${child.title} (${STATUS_TITLES[child.status] || child.status})`); }
  return lines.join('\n');
}

/** The agent task a delegation creates: the list task becomes its instruction and context. */
export function delegationBody(items, id, note = '') {
  const item = items.find(entry => entry.id === id);
  const path = pathOf(items, id);
  const context = [];
  if (path.length) context.push(`Входит в: ${path.join(' → ')}`);
  if (item.deadline) context.push(`Срок: ${item.deadline}`);
  const open = childrenOf(items, id).filter(child => OPEN_STATUSES.has(child.status)).map(child => child.title);
  if (open.length) context.push('Открытые подзадачи: ' + open.join('; '));
  return {
    instruction: note ? `${item.title}\n\n${note}` : item.title,
    context,
    tools: ['task'],
    done_when: 'Ссылка Ответа вернула «ПРИНЯТО». Если задачу нельзя сделать — ответ с done=нет и одной фразой, что мешает.',
    answer_schema: [
      { name: 'text', type: 'string', required: true, min: 2, max: MAX_LINE, title: 'текст ответа', help: 'что сделано или что нужно от пользователя' },
      { name: 'done', type: 'enum', enum: ['да', 'нет'], required: false, title: 'да или нет', help: 'да — задача выполнена целиком' }
    ]
  };
}

/** The dialog as a page draws it: the person's lines, the list agent's answers read from the
 *  journal, and the external agent's accepted answers. */
export function dialogView(rows, readAnswer) {
  const out = [];
  for (const row of rows) {
    out.push({ n: row.n, role: row.role, text: row.text, at: row.at, ...(row.client ? { client: row.client } : {}) });
    if (row.role === 'user' && row.request_id) {
      const answer = readAnswer(row.request_id);
      out.push({ n: row.n, role: 'assistant', replyTo: row.n, at: answer.at || row.at, text: answer.text, state: answer.state });
    }
  }
  return out;
}

const normalize = (text) => String(text || '').toLowerCase().replace(/ё/g, 'е').replace(/[^\p{L}\p{N} ]+/gu, ' ').replace(/\s+/g, ' ').trim();
const STOP = new Set(['задачу', 'задача', 'задачи', 'про', 'для', 'как', 'что', 'это', 'мне', 'найди', 'покажи', 'открой', 'где']);
/** Voice search: words of a phrase against titles and paths. A word matches by its stem, so
 *  «сауну» finds «Сауна»; a title that holds the whole phrase ranks first. */
export function searchTasks(list, query) {
  const phrase = normalize(query);
  const words = phrase.split(' ').filter(word => word.length > 2 && !STOP.has(word));
  if (!phrase || !words.length) return [];
  const stem = (word) => word.slice(0, Math.max(3, word.length - 2));
  return list.map(task => {
    const title = normalize(task.title), path = normalize(task.path.join(' '));
    const inTitle = words.filter(word => title.includes(stem(word))).length;
    const inPath = words.filter(word => path.includes(stem(word))).length;
    const score = (title.includes(phrase) ? 100 : 0) + 40 * inTitle / words.length + 10 * inPath / words.length;
    return { task, score };
  }).filter(hit => hit.score >= 20).sort((a, b) => b.score - a.score).map(hit => ({ ...hit.task, score: Math.round(hit.score) }));
}
