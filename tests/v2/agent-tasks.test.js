// @vitest-environment node
/** Приёмочные проверки спецификации сервера задач для внешних агентов (docs/Agent-Tasks.md),
 *  на мок-почте, плюс «Задачи» Гейтвея поверх графа. */
import { describe, it, expect, beforeEach } from 'vitest';
import { DatabaseSync } from 'node:sqlite';
import { parse } from 'yaml';
import { AgentTasks, builtinTools, isAgentTaskId, parseChatAnswer, STATUS_ANSWERED, STATUS_WAITING } from '../../worker/v2/agent-tasks.js';
import { GatewayClients, TaskDialog, listTasks, taskText, delegationBody, dialogView } from '../../worker/v2/gateway.js';

/** The Durable Object's `sql.exec(...).toArray()` over node's SQLite. */
function memorySql() {
  const db = new DatabaseSync(':memory:');
  return { exec(query, ...params) {
    const statement = db.prepare(query);
    if (/^\s*(SELECT|PRAGMA)/i.test(query)) { const rows = statement.all(...params); return { toArray: () => rows }; }
    statement.run(...params); return { toArray: () => [] };
  } };
}
const HOST = 'https://tasks.test';
const MAIL_TASK = {
  instruction: 'Ответь на самое свежее письмо от Олега Смирнова (oleg.smirnov@mock-mail.test), если оно есть.',
  context: ['ящик owner@mock-mail.test (тестовый, письма выдуманные)'],
  tools: [{ name: 'mail' }, { name: 'read' }],
  done_when: 'Ссылка Ответа вернула «ПРИНЯТО». Если письма от этого отправителя нет — ответ с reply_to=none.',
  answer_schema: [
    { name: 'reply_to', type: 'string', required: true, pattern: '^(m\\d+|none)$', title: 'id письма или none', help: 'id письма из результата поиска (m101) или none' },
    { name: 'text', type: 'string', required: true, min: 2, max: 4000, title: 'текст ответа', help: 'текст ответа; при none — одна фраза, почему' }
  ]
};

describe('сервер задач для агентов', () => {
  let server, id;
  const call = (name, query = '') => server.agentRequest({ id, name, query: new URLSearchParams(query), rawQuery: query, host: HOST, userAgent: 'test-agent' });
  beforeEach(() => {
    server = new AgentTasks({ sql: memorySql(), tools: builtinTools() });
    const created = server.create(MAIL_TASK);
    expect(created.status).toBe(201);
    id = created.body.id;
  });

  it('1: страница — YAML с пятью ключами по порядку', async () => {
    const page = await call(null);
    expect(page.status).toBe(200);
    const data = parse(page.body);
    expect(Object.keys(data)).toEqual(['Задача', 'Контекст', 'Инструменты', 'Готово когда', 'Ответ']);
    expect(data['Задача']).toBe(MAIL_TASK.instruction);
    expect(data['Инструменты']['Поиск в почте']).toBe(`${HOST}/t/${id}/mail?from={отправитель}&subject={тема}`);
    expect(data['Ответ']['Статус']).toBe(STATUS_WAITING);
    expect(isAgentTaskId(id)).toBe(true);
  });
  it('2: чужой id — 404', async () => {
    const result = await server.agentRequest({ id: 'nonexist', name: null, query: new URLSearchParams(), host: HOST });
    expect(result).toEqual({ status: 404, body: 'ошибка: задача не найдена' });
  });
  it('3–5: поиск без учёта регистра, ошибка read, страница не меняется', async () => {
    const before = (await call(null)).body;
    const a = await call('mail', 'from=oleg'), b = await call('mail', 'from=OLEG');
    expect(a.body).toBe(b.body);
    expect(a.body.split('\n')[0]).toBe('Найдено: 2');
    const missing = await call('read', 'id=m999');
    expect(missing.status).toBe(400);
    expect(missing.body).toMatch(/^ошибка: id: нет такого письма/);
    expect((await call('nope')).status).toBe(404);
    expect((await call(null)).body).toBe(before);
  });
  it('6–9: проверка, приём, 409, реплики пользователя', async () => {
    const wrong = await call('answer', 'reply_to=m999&text=' + encodeURIComponent('да'));
    expect(wrong.status).toBe(400);
    expect(server.messages(id)).toHaveLength(0);
    expect(server.readLog(id).some(row => row.kind === 'answer' && row.status === 400)).toBe(true);
    const ok = await call('answer', 'reply_to=m101&text=' + encodeURIComponent('да'));
    expect(ok.status).toBe(200);
    expect(ok.body).toMatch(/^ПРИНЯТО\. Ответ на m101 сохранён\.\nСохранено:\nreply_to: m101\ntext: /);
    expect(server.status(id)).toBe(STATUS_ANSWERED);
    expect((await call('answer', 'reply_to=m101&text=' + encodeURIComponent('да'))).status).toBe(409);
    expect(server.messages(id)).toHaveLength(1);
    expect(server.addMessage(id, 'а среду тоже').status).toBe(201);
    expect(server.addMessage(id, 'а среду тоже').status).toBe(201);
    expect((await call('answer', 'reply_to=m101&text=' + encodeURIComponent('да'))).status).toBe(200);
    expect(server.messages(id).map(m => m.role)).toEqual(['agent', 'user', 'user', 'agent']);
  });
  it('10: многострочный текст с плюсом, двоеточием и решёткой — байт в байт', async () => {
    const text = 'Олег, привет!\n\n- вт 11:00\n- ср 10:00 + кофе\nтема: #важно';
    const ok = await call('answer', 'reply_to=m101&text=' + encodeURIComponent(text));
    expect(ok.status).toBe(200);
    expect(server.messages(id)[0].fields.text).toBe(text);
    expect(parse(ok.body.split('\n').slice(2).join('\n')).text).toBe(text);
    const data = parse((await call(null)).body);
    expect(data['Ответ']['Переписка'][0].text).toBe(text);
    expect(data['Ответ']['Переписка'][0].reply_to).toBe('m101');
    expect(data['Ответ']['Статус']).toBe(STATUS_ANSWERED);
  });
  it('11–12: ответ none принят, без обязательного поля — 400', async () => {
    expect((await call('answer', 'text=' + encodeURIComponent('да'))).body).toMatch(/^ошибка: reply_to: /);
    expect((await call('answer', 'reply_to=none&text=' + encodeURIComponent('писем нет'))).status).toBe(200);
  });
  it('13: два одновременных ответа — один принят', async () => {
    const results = await Promise.all([call('answer', 'reply_to=m101&text=da'), call('answer', 'reply_to=m103&text=da')]);
    expect(results.map(r => r.status).sort()).toEqual([200, 409]);
  });
  it('14: каждое обращение в журнале', async () => {
    await call(null); await call('mail', 'from=oleg'); await call('answer', 'text=x');
    const log = server.readLog(id);
    expect(log.map(row => row.kind)).toEqual(['page', 'tool:mail', 'answer']);
    expect(log.every(row => row.user_agent === 'test-agent' && row.status)).toBe(true);
  });
  it('создание отклоняет чужой инструмент и плохую схему', () => {
    expect(server.create({ ...MAIL_TASK, tools: ['shell'] }).status).toBe(400);
    expect(server.create({ ...MAIL_TASK, answer_schema: [{ type: 'string' }] }).status).toBe(400);
    expect(server.create({ ...MAIL_TASK, answer_schema: [{ name: 'x', type: 'date' }] }).status).toBe(400);
  });
  it('ответ через чат проходит те же проверки', async () => {
    const params = parseChatAnswer('ОТВЕТ: reply_to=m101; text=Привет; это всё\nвторая строка', MAIL_TASK.answer_schema);
    expect(params.get('reply_to')).toBe('m101');
    expect(params.get('text')).toBe('Привет; это всё\nвторая строка');
    expect((await server.chatAnswer(id, 'ОТВЕТ: reply_to=m777; text=да')).status).toBe(400);
    expect((await server.chatAnswer(id, 'ОТВЕТ: reply_to=m101; text=да')).status).toBe(200);
  });
});

describe('«Задачи» Гейтвея', () => {
  const items = [
    { id: 'inbox', parentId: null, order: 0, status: 'Open', title: 'Входящие' },
    { id: 'a', parentId: null, order: 1, status: 'Open', title: 'Помощник на телефоне', deadline: '2026-12-30' },
    { id: 'b', parentId: 'a', order: 0, status: 'Focus', title: 'Дашборд в Shell' },
    { id: 'c', parentId: 'a', order: 1, status: 'Done', title: 'Собрать спеку' },
    { id: 'd', parentId: null, order: 2, status: 'Pause', title: 'Сауна' }
  ];
  it('список: открытые, фокус первым, путь и счётчики', () => {
    const list = listTasks(items);
    expect(list.map(t => t.id)).toEqual(['b', 'a', 'd']);
    expect(list[0].path).toEqual(['Помощник на телефоне']);
    expect(list[1].openChildren).toBe(1);
  });
  it('текст задачи для агента и тело поручения', () => {
    expect(taskText(items, 'a')).toContain('- Собрать спеку (сделана)');
    const body = delegationBody(items, 'b', 'сделай закладку');
    expect(body.instruction).toBe('Дашборд в Shell\n\nсделай закладку');
    expect(body.context).toEqual(['Входит в: Помощник на телефоне']);
    const server = new AgentTasks({ sql: memorySql(), tools: builtinTools({ readSourceTask: async id => taskText(items, id) }) });
    const created = server.create(body, { sourceTask: 'b' });
    expect(created.status).toBe(201);
    expect(parse(server.page(created.body.id, HOST))['Инструменты']['Задача целиком']).toBe(`${HOST}/t/${created.body.id}/task`);
  });
  it('ключи клиентов: выдать, проверить, отозвать', async () => {
    const clients = new GatewayClients({ sql: memorySql() });
    const issued = await clients.issue({ name: 'claude', scope: 'write' });
    expect(issued.status).toBe(201);
    expect((await clients.check(issued.body.key)).name).toBe('claude');
    expect(await clients.check('gw_wrong')).toBeNull();
    clients.revoke('claude');
    expect(await clients.check(issued.body.key)).toBeNull();
    expect(JSON.stringify(clients.list())).not.toContain(issued.body.key);
  });
  it('разговор: ответ агента списка читается из журнала', () => {
    const dialog = new TaskDialog({ sql: memorySql() });
    dialog.add({ taskId: 'b', role: 'user', text: 'отметь выполненной', requestId: 'r1' });
    const view = dialogView(dialog.rows('b'), () => ({ state: 'applied', text: 'Сделано: статус' }));
    expect(view.map(m => [m.role, m.text])).toEqual([['user', 'отметь выполненной'], ['assistant', 'Сделано: статус']]);
  });
});

import { searchTasks } from '../../worker/v2/gateway.js';
describe('голосовой поиск по задачам', () => {
  const items = [
    { id: 'a', parentId: null, order: 1, status: 'Open', title: 'Помощник на телефоне' },
    { id: 'b', parentId: 'a', order: 0, status: 'Focus', title: 'Дашборд в Shell' },
    { id: 'd', parentId: null, order: 2, status: 'Pause', title: 'Домашняя сауна' }
  ];
  it('находит по основе слова и пути', () => {
    const list = listTasks(items);
    expect(searchTasks(list, 'про сауну').map(t => t.id)).toEqual(['d']);
    expect(searchTasks(list, 'дашборд').map(t => t.id)).toEqual(['b']);
    expect(searchTasks(list, 'телефон').map(t => t.id)[0]).toBe('a');
    expect(searchTasks(list, 'про')).toEqual([]);
  });
});
