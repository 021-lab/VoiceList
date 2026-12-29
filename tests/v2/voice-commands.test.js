import { describe, expect, it } from 'vitest';
import { DocumentRuntime } from '../../src/v2/domain/document-runtime.js';
import { selectTasks, showContext, todayIn } from '../../src/v2/domain/show-tasks.js';
import { toTaskCommand } from '../../src/v2/domain/live-session.js';
import { geminiFunctionDeclarations } from '../../src/v2/domain/gemini-live.js';
import { CompatibilityPort } from '../../worker/v2/compatibility.js';
import { TaskActions } from '../../worker/v2/task-actions.js';
import { handleMcpRequest } from '../../worker/v2/mcp.js';

const item = (id, title, extra = {}) => ({ id, title, order: 1, status: 'Open', parentId: null, tags: [], collapsed: false, ...extra });
const seedItems = () => [
  item('p', 'Ремонт'), item('a', 'Купить краску', { parentId: 'p', deadline: '2026-12-29' }),
  item('b', 'Позвонить электрику', { parentId: 'p', deadline: '2027-01-02', status: 'Pause' }),
  item('c', 'Купить билет', { deadline: '2026-12-30' })
];
const make = () => {
  const runtime = new DocumentRuntime({ initialState: { graph: { items: seedItems(), revision: 0 } }, seed: { items: [] } });
  const port = new CompatibilityPort(runtime);
  const pushed = [];
  const actions = new TaskActions({
    port: () => port, items: () => runtime.graph.read().items, today: () => '2026-12-29',
    compose: context => ({ count: selectTasks(runtime.graph.read().items, context).length }), push: context => { pushed.push(context); return 1; }
  });
  return { runtime, port, actions, pushed };
};
const editor = (runtime, taskId) => runtime.getDocument({ view: 'edit', taskId }).root.children[1].props;

describe('показ по условиям', () => {
  const ids = args => selectTasks(seedItems(), showContext(args, '2026-12-29')).map(task => task.id);
  it('combines a ready filter with search conditions', () => {
    expect(ids({ filter: 'today' })).toEqual(['a']);
    expect(ids({ filter: 'tomorrow' })).toEqual(['c']);
    expect(ids({ filter: 'week' })).toEqual(['a', 'c', 'b']);
    expect(ids({ filter: 'week', parentId: 'p' })).toEqual(['a', 'b']);
    expect(ids({ filter: 'week', query: 'краску' })).toEqual(['a']);
    expect(ids({ parentId: 'p', status: 'Pause' })).toEqual(['b']);
    expect(ids({ dueFrom: '2026-12-30', dueTo: '2026-12-31' })).toEqual(['c']);
  });
  it('refuses what it cannot read and takes today from the time zone', () => {
    expect(() => showContext({ filter: 'search' })).toThrow();
    expect(() => showContext({ dueTo: 'завтра' })).toThrow();
    expect(todayIn('Asia/Bangkok', new Date('2026-12-28T20:00:00Z'))).toBe('2026-12-29');
  });
});

describe('комментарии и бриф', () => {
  it('writes both to the task, keeps long texts out of the list and rolls them back', async () => {
    const { runtime, port, actions } = make();
    await actions.comment({ id: 'a', text: 'белая, матовая' });
    await actions.setBrief({ id: 'a', text: 'Цель: стены в спальне' });
    const read = await actions.setBrief({ id: 'a', text: 'Срок: до января', mode: 'append' });
    expect(read).toMatchObject({ brief: 'Цель: стены в спальне\nСрок: до января', path: ['Ремонт'] });
    expect(read.comments.map(comment => comment.text)).toEqual(['белая, матовая']);
    const row = runtime.getDocument({ view: 'list' }).root.children[1].children.find(node => node.props.taskId === 'a').props;
    expect(row).not.toHaveProperty('brief');
    expect(editor(runtime, 'a')).toMatchObject({ brief: read.brief });
    await port.undoLastAction({ clientKey: 'u', seq: 1, source: 'api' });
    expect(actions.getBrief({ id: 'a' }).brief).toBe('Цель: стены в спальне');
    // Written over the API, so not a row of the voice journal.
    expect(runtime.journal.actions()).toEqual([]);
  });
  it('refuses an unknown task and an empty text', async () => {
    const { actions } = make();
    await expect(actions.comment({ id: 'нет', text: 'x' })).rejects.toThrow('Задача не найдена');
    await expect(actions.comment({ id: 'a', text: ' ' })).rejects.toThrow();
  });
  it('gives the voice the tools', () => {
    const names = geminiFunctionDeclarations().map(tool => tool.name);
    expect(names).toEqual(expect.arrayContaining(['showTasks', 'showBrief', 'addComment', 'setBrief', 'getBrief']));
    expect(toTaskCommand('setBrief', { taskId: 'a', text: 'x' }).payload).toEqual({ text: 'x', mode: 'replace' });
  });
});

describe('MCP', () => {
  const call = async (world, name, args) => {
    const response = await handleMcpRequest(new Request('http://localhost/mcp', { method: 'POST',
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } }) }), world.port, world.actions);
    return (await response.json()).result;
  };
  it('finds, shows, comments and keeps the brief', async () => {
    const world = make();
    expect((await call(world, 'voicelist_find_tasks', { filter: 'today' })).structuredContent.tasks[0].id).toBe('a');
    expect((await call(world, 'voicelist_show_tasks', { filter: 'week', parentId: 'p' })).structuredContent).toEqual({ screens: 1, count: 2 });
    await call(world, 'voicelist_set_brief', { id: 'c', text: 'Окно у прохода' });
    await call(world, 'voicelist_add_comment', { id: 'c', text: 'дешевле во вторник' });
    expect((await call(world, 'voicelist_get_brief', { id: 'c' })).structuredContent).toMatchObject({ brief: 'Окно у прохода' });
    expect((await call(world, 'voicelist_show_brief', { id: 'c' })).structuredContent.screens).toBe(1);
    expect(world.pushed.at(-1)).toEqual({ view: 'edit', taskId: 'c', focus: 'brief' });
    expect((await call(world, 'voicelist_show_brief', { id: 'нет' })).isError).toBe(true);
  });
});
