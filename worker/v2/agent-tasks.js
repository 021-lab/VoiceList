/** Server of tasks for external agents.
 *
 *  An agent that can only open links or run a shell gets one text page per task (YAML): the
 *  task, its context, its tools as GET links, when it is done, and the link of the answer with
 *  the conversation so far. A tool call is a GET of its own and its result is the body of that
 *  response; the page never changes because of it. An answer is checked and only an accepted
 *  one joins the conversation; after it the server refuses another until the user writes again.
 *
 *  Specification: Claude Doc «Формат взаимодействия с внешними агентами» (YRZQ3L9TfLrKyXsbJiitnj),
 *  kept in docs/Agent-Tasks.md. Storage is the object's SQLite; `sql.exec(query, ...params)`
 *  returning `{ toArray() }` is all this module needs of it. */

export const ID_ALPHABET = 'abcdefghijklmnopqrstuvwxyz23456789';
export const ID_LENGTH = 16;
export const MAX_QUERY_BYTES = 8 * 1024;
export const RATE_PER_MINUTE = 60;
export const STATUS_WAITING = 'ждёт ответа агента';
export const STATUS_ANSWERED = 'ответ принят';
const TYPES = new Set(['string', 'integer', 'number', 'enum']);
const ROLE_TITLES = { user: 'пользователь', agent: 'агент' };
/** Words a reader of YAML would take for something other than a string. */
const YAML_WORDS = new Set(['true', 'false', 'null', 'yes', 'no', 'on', 'off', 'y', 'n', '~']);
const ENCODING_HELP = [
  'python: urllib.parse.quote(value, safe="")',
  'shell:  curl -sG "<ссылка>" --data-urlencode "имя=значение"',
  '# открой ссылку, подставив значения вместо {…}; результат вернётся ответом сервера'
].join('\n');

export const isAgentTaskId = (value) => typeof value === 'string' && /^[a-z2-9]{12,32}$/.test(value);
export function newAgentTaskId(length = ID_LENGTH) {
  const bytes = crypto.getRandomValues(new Uint8Array(length));
  // 256 is a multiple of 32 and 34 is not, so a plain modulo would favour the first letters;
  // the bias is small, but rejection keeps every letter equally likely.
  let id = '';
  for (let index = 0; id.length < length; index++) {
    const byte = index < bytes.length ? bytes[index] : crypto.getRandomValues(new Uint8Array(1))[0];
    if (byte < 238) id += ID_ALPHABET[byte % ID_ALPHABET.length];
  }
  return id;
}

// ---------- YAML ----------

/** A free text as a literal block. Only this form is safe for text a person or an agent wrote:
 *  a colon or a hash in a plain scalar breaks the page for every reader. */
export function block(text, indent) {
  const value = String(text ?? '');
  const pad = ' '.repeat(indent);
  const indicator = /^[ \t]/.test(value) || value.startsWith('\n') ? '|2-' : '|-';
  if (value === '') return '""';
  return indicator + '\n' + value.split('\n').map(line => (line ? pad + line : '')).join('\n');
}
const plainSafe = (value) => typeof value === 'string' && /^[\p{L}_][\p{L}\p{N}_.@-]*$/u.test(value) && !YAML_WORDS.has(value.toLowerCase());
/** One field of an answer: a short identifier stays plain, any other string is a block. */
export function scalar(value, indent) {
  if (typeof value === 'number') return String(value);
  return plainSafe(value) ? value : block(value, indent);
}

/** Labels written into the page as keys or link placeholders: ours, but checked so that a
 *  careless one cannot break the YAML. */
const LABEL = /^[\p{L}\p{N}][\p{L}\p{N} ,.()«»/-]{0,59}$/u;

// ---------- tools ----------

const letters = [
  { id: 'm101', date: '2026-12-19T09:12:00Z', from: 'Олег Смирнов <oleg.smirnov@mock-mail.test>', subject: 'Встреча на следующей неделе', text: 'Привет! Когда тебе удобно встретиться на следующей неделе? Предложи пару слотов.\n\nОлег' },
  { id: 'm102', date: '2026-12-18T15:40:00Z', from: 'Анна Ковалёва <anna.kovaleva@mock-mail.test>', subject: 'Счёт за декабрь', text: 'Добрый день! Пришлите, пожалуйста, счёт за декабрь до пятницы.\n\nАнна' },
  { id: 'm103', date: '2026-12-17T08:05:00Z', from: 'Олег Смирнов <oleg.smirnov@mock-mail.test>', subject: 'Материалы к проекту', text: 'Скинул материалы в общую папку, посмотри, когда будет время.' },
  { id: 'm104', date: '2026-12-16T19:22:00Z', from: 'Рассылка <news@mock-mail.test>', subject: 'Новости недели', text: 'Подборка новостей за неделю.' },
  { id: 'm105', date: '2026-12-15T11:00:00Z', from: 'Мария Петрова <maria.petrova@mock-mail.test>', subject: 'Фото с выходных', text: 'Держи фото с выходных!' }
];

/** Tools a task may name. Each is a plugin; the core knows only its name, title and params.
 *  `run` gets the decoded query and returns { status, body }. `validateAnswer` adds the rules
 *  of its subject to the schema check. */
export function builtinTools({ readSourceTask = async () => null } = {}) {
  return {
    mail: {
      title: 'Поиск в почте', params: [{ name: 'from', title: 'отправитель' }, { name: 'subject', title: 'тема' }],
      run: async (query) => {
        const from = (query.get('from') || '').toLowerCase(), subject = (query.get('subject') || '').toLowerCase();
        const found = letters.filter(item => item.from.toLowerCase().includes(from) && item.subject.toLowerCase().includes(subject))
          .sort((a, b) => b.date.localeCompare(a.date));
        if (!found.length) return { status: 200, body: 'Писем не найдено.' };
        return { status: 200, body: [`Найдено: ${found.length}`, ...found.map(item => `${item.id} | ${item.date} | ${item.from} | ${item.subject}`)].join('\n') };
      },
      validateAnswer: (fields) => fields.reply_to !== undefined && fields.reply_to !== 'none' && !letters.some(item => item.id === fields.reply_to)
        ? [`reply_to: нет такого письма «${fields.reply_to}»; укажи id из результата mail или none`] : []
    },
    read: {
      title: 'Прочитать письмо', params: [{ name: 'id', title: 'id письма' }],
      run: async (query) => {
        const id = query.get('id') || '';
        if (!id) return { status: 400, body: 'ошибка: id: обязательный параметр, возьми id из результата mail' };
        if (!/^m\d+$/.test(id)) return { status: 400, body: 'ошибка: id: вида m101, возьми id из результата mail' };
        const letter = letters.find(item => item.id === id);
        if (!letter) return { status: 400, body: 'ошибка: id: нет такого письма, возьми id из результата mail' };
        return { status: 200, body: `id: ${letter.id}\nОт: ${letter.from}\nДата: ${letter.date}\nТема: ${letter.subject}\n\n${letter.text}` };
      }
    },
    task: {
      title: 'Задача целиком', params: [],
      run: async (_query, task) => {
        const source = task.source_task ? await readSourceTask(task.source_task) : null;
        if (!source) return { status: 404, body: 'ошибка: задача списка не найдена или удалена' };
        return { status: 200, body: source };
      }
    }
  };
}

// ---------- schema ----------

export function checkSchema(schema) {
  if (!Array.isArray(schema) || !schema.length) return ['answer_schema: нужен непустой список полей'];
  const errors = [], names = new Set();
  for (const field of schema) {
    if (!field || typeof field.name !== 'string' || !/^[a-z_][a-z0-9_]{0,30}$/.test(field.name)) { errors.push('answer_schema: поле без name или с недопустимым именем'); continue; }
    if (names.has(field.name)) errors.push(`answer_schema: ${field.name}: повтор имени`);
    names.add(field.name);
    if (!TYPES.has(field.type)) errors.push(`answer_schema: ${field.name}: неизвестный тип «${field.type}»`);
    if (field.type === 'enum' && (!Array.isArray(field.enum) || !field.enum.length || !field.enum.every(plainSafe))) errors.push(`answer_schema: ${field.name}: enum — список простых значений`);
    if (field.pattern !== undefined) { try { new RegExp(field.pattern, 'u'); } catch { errors.push(`answer_schema: ${field.name}: pattern не регулярное выражение`); } }
    if (field.title !== undefined && !LABEL.test(field.title)) errors.push(`answer_schema: ${field.name}: title — короткая подпись без двоеточий`);
  }
  return errors;
}

/** Every field checked, every error reported: the agent fixes them all in one more try. */
export function validateFields(schema, query) {
  const fields = {}, errors = [];
  for (const field of schema) {
    const raw = query.get(field.name);
    const help = field.help ? ` (${field.help})` : '';
    if (raw === null || raw === '') {
      if (field.required) errors.push(`${field.name}: обязательное поле${rangeText(field)}${help}`);
      continue;
    }
    if (field.type === 'string') {
      const length = [...raw].length;
      if (field.min !== undefined && length < field.min || field.max !== undefined && length > field.max) { errors.push(`${field.name}: длина ${length}, нужно${rangeText(field, true)}`); continue; }
      if (field.pattern && !new RegExp(field.pattern, 'u').test(raw)) { errors.push(`${field.name}: «${short(raw)}» не подходит под ${field.pattern}${help}`); continue; }
      fields[field.name] = raw;
    } else if (field.type === 'enum') {
      if (!field.enum.includes(raw)) { errors.push(`${field.name}: одно из ${field.enum.join(', ')}`); continue; }
      fields[field.name] = raw;
    } else {
      const number = Number(raw);
      if (!Number.isFinite(number) || field.type === 'integer' && !Number.isInteger(number) || !/^-?\d+(\.\d+)?$/.test(raw.trim())) { errors.push(`${field.name}: нужно ${field.type === 'integer' ? 'целое число' : 'число'}`); continue; }
      if (field.min !== undefined && number < field.min || field.max !== undefined && number > field.max) { errors.push(`${field.name}: ${number} вне диапазона${rangeText(field, true)}`); continue; }
      fields[field.name] = number;
    }
  }
  return { fields, errors };
}
function rangeText(field, bare = false) {
  if (field.min === undefined && field.max === undefined) return '';
  const unit = field.type === 'string' ? ' символов' : '';
  const range = field.min !== undefined && field.max !== undefined ? `${field.min}–${field.max}` : field.min !== undefined ? `от ${field.min}` : `до ${field.max}`;
  return (bare ? ' ' : ', ') + range + unit;
}
const short = (text) => (text.length > 40 ? text.slice(0, 40) + '…' : text);

/** The chat fallback: «ОТВЕТ: reply_to=m101; text=…», text last and free to span lines. */
export function parseChatAnswer(raw, schema) {
  const body = String(raw || '').replace(/^\s*ОТВЕТ:\s*/u, '');
  const params = new URLSearchParams();
  const names = schema.map(field => field.name);
  let rest = body;
  while (rest) {
    const match = /^\s*([a-z_][a-z0-9_]*)=/.exec(rest);
    if (!match || !names.includes(match[1])) break;
    rest = rest.slice(match[0].length);
    if (match[1] === 'text') { params.set('text', rest.replace(/\s+$/u, '')); break; }
    const end = rest.indexOf(';');
    params.set(match[1], (end === -1 ? rest : rest.slice(0, end)).trim());
    rest = end === -1 ? '' : rest.slice(end + 1);
  }
  return params;
}

// ---------- the server ----------

export class AgentTasks {
  constructor({ sql, tools, now = () => new Date().toISOString(), onAccepted = async () => {} }) {
    Object.assign(this, { sql, tools, now, onAccepted });
    this.hits = new Map();
    sql.exec(`CREATE TABLE IF NOT EXISTS agent_tasks (
      id TEXT PRIMARY KEY, created_at TEXT NOT NULL, instruction TEXT NOT NULL, context TEXT NOT NULL,
      tools TEXT NOT NULL, done_when TEXT NOT NULL, answer_schema TEXT NOT NULL,
      source_task TEXT, agent TEXT, client TEXT)`);
    sql.exec(`CREATE TABLE IF NOT EXISTS agent_messages (
      n INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, role TEXT NOT NULL,
      body TEXT NOT NULL, created_at TEXT NOT NULL)`);
    sql.exec('CREATE INDEX IF NOT EXISTS agent_messages_task ON agent_messages (task_id, n)');
    sql.exec(`CREATE TABLE IF NOT EXISTS agent_log (
      n INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, task_id TEXT, kind TEXT NOT NULL,
      query TEXT, status INTEGER NOT NULL, user_agent TEXT, ip TEXT)`);
  }

  get(id) {
    const found = this.sql.exec('SELECT * FROM agent_tasks WHERE id = ?', id).toArray()[0];
    if (!found) return null;
    return { ...found, context: JSON.parse(found.context), tools: JSON.parse(found.tools), answer_schema: JSON.parse(found.answer_schema) };
  }
  messages(id) {
    return this.sql.exec('SELECT * FROM agent_messages WHERE task_id = ? ORDER BY n', id).toArray()
      .map(item => ({ n: item.n, role: item.role, at: item.created_at, ...(item.role === 'agent' ? { fields: JSON.parse(item.body) } : { text: item.body }) }));
  }
  status(id) { return this.messages(id).at(-1)?.role === 'agent' ? STATUS_ANSWERED : STATUS_WAITING; }
  bySource(sourceTask) { return this.sql.exec('SELECT id FROM agent_tasks WHERE source_task = ? ORDER BY created_at', sourceTask).toArray().map(item => item.id); }
  log(entry) {
    this.sql.exec('INSERT INTO agent_log (ts, task_id, kind, query, status, user_agent, ip) VALUES (?,?,?,?,?,?,?)',
      this.now(), entry.taskId ?? null, entry.kind, entry.query ?? null, entry.status, entry.userAgent ?? null, entry.ip ?? null);
  }
  readLog(id) { return this.sql.exec('SELECT * FROM agent_log WHERE task_id = ? ORDER BY n', id).toArray(); }

  /** POST /api/tasks. */
  create(body, { sourceTask = null, agent = null, client = null } = {}) {
    const errors = [];
    if (typeof body?.instruction !== 'string' || !body.instruction.trim()) errors.push('instruction: обязательный текст задачи');
    if (typeof body?.done_when !== 'string' || !body.done_when.trim()) errors.push('done_when: обязательный текст');
    const context = body?.context ?? [];
    if (!Array.isArray(context) || !context.every(item => typeof item === 'string')) errors.push('context: список строк');
    const tools = body?.tools ?? [];
    if (!Array.isArray(tools)) errors.push('tools: список инструментов');
    else for (const tool of tools) {
      const name = typeof tool === 'string' ? tool : tool?.name;
      if (!this.tools[name]) errors.push(`tools: инструмент «${name}» не зарегистрирован на сервере`);
    }
    errors.push(...checkSchema(body?.answer_schema));
    if (errors.length) return { status: 400, body: { errors } };
    const id = newAgentTaskId();
    // Only the names are stored: title and params belong to the plugin, so the page always
    // describes the tool the server actually runs.
    const names = [...new Set(tools.map(tool => (typeof tool === 'string' ? tool : tool.name)))];
    this.sql.exec('INSERT INTO agent_tasks (id, created_at, instruction, context, tools, done_when, answer_schema, source_task, agent, client) VALUES (?,?,?,?,?,?,?,?,?,?)',
      id, this.now(), body.instruction.trim(), JSON.stringify(context), JSON.stringify(names), body.done_when.trim(), JSON.stringify(body.answer_schema), sourceTask, agent, client);
    return { status: 201, body: { id } };
  }

  /** The page: five keys in this order, the conversation inside the answer. */
  page(id, host) {
    const task = this.get(id);
    if (!task) return null;
    const base = `${host}/t/${id}`;
    const lines = [];
    lines.push('Задача: ' + block(task.instruction, 2), '');
    lines.push(task.context.length ? 'Контекст:' : 'Контекст: []');
    for (const item of task.context) lines.push('  - ' + block(item, 4));
    lines.push('', 'Инструменты:');
    for (const name of task.tools) {
      const tool = this.tools[name];
      const query = tool.params.map(param => `${param.name}={${param.title || param.name}}`).join('&');
      lines.push(`  ${tool.title}: ${base}/${name}${query ? '?' + query : ''}`);
    }
    lines.push('  Кодирование значений: ' + block(ENCODING_HELP, 4), '');
    lines.push('Готово когда: ' + block(task.done_when, 2), '');
    const answerQuery = task.answer_schema.map(field => `${field.name}={${field.title || field.name}}`).join('&');
    lines.push('Ответ:', `  Ссылка: ${base}/answer?${answerQuery}`, '  Поля:');
    for (const field of task.answer_schema) lines.push(`    ${field.name}: ` + block(fieldHelp(field), 6));
    lines.push(`  Статус: ${this.status(id)}`);
    const thread = this.messages(id);
    lines.push(thread.length ? '  Переписка:' : '  Переписка: []');
    for (const message of thread) {
      lines.push(`    - от: ${ROLE_TITLES[message.role]}`, `      время: ${message.at}`);
      if (message.role === 'user') lines.push('      text: ' + block(message.text, 8));
      else for (const [name, value] of Object.entries(message.fields)) lines.push(`      ${name}: ` + scalar(value, 8));
    }
    return lines.join('\n') + '\n';
  }

  /** Every request an agent makes: page, tool or answer. Returns { status, body } as text. */
  async agentRequest({ id, name, query, rawQuery = '', host, userAgent = null, ip = null }) {
    const kind = !name ? 'page' : name === 'answer' ? 'answer' : 'tool:' + name;
    const done = (status, body) => { this.log({ taskId: isAgentTaskId(id) ? id : null, kind, query: safeDecode(rawQuery), status, userAgent, ip }); return { status, body }; };
    if (new TextEncoder().encode(rawQuery).length > MAX_QUERY_BYTES) return done(400, 'ошибка: запрос: длиннее 8 Кб, сократи текст');
    const task = isAgentTaskId(id) ? this.get(id) : null;
    if (!task) return done(404, 'ошибка: задача не найдена');
    if (!this.allow(id)) return done(429, `ошибка: слишком часто, повтори через ${this.retryAfter(id)} секунд`);
    if (!name) return done(200, this.page(id, host));
    if (name === 'answer') return done(...await this.answer(task, query));
    if (!task.tools.includes(name)) return done(404, 'ошибка: нет такого инструмента');
    const result = await this.tools[name].run(query, task);
    return done(result.status, result.body);
  }

  async answer(task, query) {
    if (this.status(task.id) === STATUS_ANSWERED) return [409, 'ошибка: ответ уже принят, жди нового сообщения пользователя'];
    const { fields, errors } = validateFields(task.answer_schema, query);
    if (errors.length) return [400, errors.map(error => 'ошибка: ' + error).join('\n')];
    const domain = task.tools.flatMap(name => this.tools[name].validateAnswer?.(fields, task) || []);
    if (domain.length) return [400, domain.map(error => 'ошибка: ' + error).join('\n')];
    // Nothing above awaits between the state check and this write, and an object runs one
    // request at a time between awaits; the state is checked again here all the same, so the
    // rule survives a change that adds an await above.
    if (this.status(task.id) === STATUS_ANSWERED) return [409, 'ошибка: ответ уже принят, жди нового сообщения пользователя'];
    this.sql.exec('INSERT INTO agent_messages (task_id, role, body, created_at) VALUES (?,?,?,?)', task.id, 'agent', JSON.stringify(fields), this.now());
    const echo = Object.entries(fields).map(([name, value]) => `${name}: ` + scalar(value, 2)).join('\n');
    const about = fields.reply_to && fields.reply_to !== 'none' ? ` на ${fields.reply_to}` : '';
    await this.onAccepted(task, fields);
    return [200, `ПРИНЯТО. Ответ${about} сохранён.\nСохранено:\n${echo}\n`];
  }

  /** POST /api/tasks/<id>/messages: a user's line; the server takes an answer again after it. */
  addMessage(id, text) {
    if (!this.get(id)) return { status: 404, body: { error: 'задача не найдена' } };
    const value = typeof text === 'string' ? text.trim() : '';
    if (!value) return { status: 400, body: { error: 'text: обязательный текст реплики' } };
    if ([...value].length > 4000) return { status: 400, body: { error: 'text: до 4000 символов' } };
    this.sql.exec('INSERT INTO agent_messages (task_id, role, body, created_at) VALUES (?,?,?,?)', id, 'user', value, this.now());
    const n = this.sql.exec('SELECT MAX(n) AS n FROM agent_messages WHERE task_id = ?', id).toArray()[0].n;
    return { status: 201, body: { n } };
  }

  /** GET /api/tasks/<id>. */
  read(id, host) {
    const task = this.get(id);
    if (!task) return { status: 404, body: { error: 'задача не найдена' } };
    return { status: 200, body: { task: { ...task, url: `${host}/t/${id}` }, status: this.status(id), thread: this.messages(id), log: this.readLog(id) } };
  }

  /** POST /api/tasks/<id>/chat-answer: the same checks, logged as an answer that came by chat. */
  async chatAnswer(id, raw, meta = {}) {
    const task = this.get(id);
    if (!task) return { status: 404, body: 'ошибка: задача не найдена' };
    const query = parseChatAnswer(raw, task.answer_schema);
    const [status, body] = await this.answer(task, query);
    this.log({ taskId: id, kind: 'answer:chat', query: String(raw || '').slice(0, 8000), status, userAgent: meta.userAgent ?? null, ip: meta.ip ?? null });
    return { status, body };
  }

  allow(id) {
    const now = Date.now(), list = (this.hits.get(id) || []).filter(at => now - at < 60_000);
    if (list.length >= RATE_PER_MINUTE) { this.hits.set(id, list); return false; }
    list.push(now); this.hits.set(id, list);
    return true;
  }
  retryAfter(id) { const first = (this.hits.get(id) || [Date.now()])[0]; return Math.max(1, Math.ceil((60_000 - (Date.now() - first)) / 1000)); }
}

function fieldHelp(field) {
  const parts = [field.help || ''];
  if (field.type === 'enum') parts.push('одно из: ' + field.enum.join(', '));
  if (field.type === 'string' && (field.min !== undefined || field.max !== undefined)) parts.push(rangeText(field, true).trim());
  if (field.required) parts.push('обязательно'); else parts.push('можно не указывать');
  return parts.filter(Boolean).join('; ');
}
function safeDecode(raw) { try { return decodeURIComponent(String(raw).replace(/\+/g, ' ')); } catch { return String(raw); } }
