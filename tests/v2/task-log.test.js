import { describe, it, expect } from 'vitest';
import { DocumentRuntime } from '../../src/v2/domain/document-runtime.js';

const item = (id, title, order) => ({ id, title, order, status: 'Open', parentId: null, tags: [], deadline: '', collapsed: false });
const runtimeWith = (resolveModel) => new DocumentRuntime({ initialState: { graph: { items: [item('a', 'Молоко', 1), item('b', 'Хлеб', 2)], revision: 0 } }, seed: { items: [] }, resolveModel });
const say = (runtime, id, text, seq) => runtime.executeAndWait({ key: { clientKey: 'c', seq }, context: { elementId: 'task:' + id, view: 'list', revision: runtime.graph.revision }, text });
const threadOf = (runtime, taskId) => runtime.getDocument({ view: 'edit', taskId }).root.children.find(node => node.type === 'task-editor').props.thread;

describe('task thread', () => {
  it('keeps what was said holding the task, oldest first, whatever came of it', async () => {
    const runtime = runtimeWith(async context => { if (context.text === 'сбой') throw new Error('boom'); return JSON.stringify({ answer: 'Не понял', commands: [] }); });
    await say(runtime, 'a', 'мысли вслух', 1);
    await say(runtime, 'a', 'сбой', 2);
    expect(threadOf(runtime, 'a').entries.map(entry => entry.text)).toEqual(['мысли вслух', 'сбой']);
    expect(threadOf(runtime, 'b').entries).toEqual([]);
  });

  it('leaves Gemini Live speech and changes to the journal', async () => {
    const runtime = runtimeWith();
    const phrase = await runtime.recordSpeech({ role: 'user', text: 'хлеб на паузу', source: 'gemini-live', sessionId: 's' });
    await runtime.executeAndWait({ key: { clientKey: 'g', seq: 1 }, context: { elementId: 'app', view: 'list', revision: runtime.graph.revision, actionId: phrase.requestId },
      command: { command: 'setStatus', actId: 'b', actType: 'task', payload: { status: 'Pause' }, source: 'gemini-live', transcript: 'поставь хлеб на паузу' } });
    expect(threadOf(runtime, 'b')).toEqual({ total: 0, entries: [] });
  });
});

describe('task thread after Gemini took over held cards', () => {
  it('shows a held phrase that became no command and hides the ones that did', async () => {
    const runtime = runtimeWith(async () => JSON.stringify({ commands: [{ command: 'setStatus', actId: 'a', actType: 'task', payload: { status: 'Pause' } }] }));
    await say(runtime, 'a', 'на паузу', 1);
    await runtime.submit({ key: { clientKey: 'c', seq: 2 }, context: { elementId: 'task:a', view: 'list', revision: 0 }, speech: { role: 'user', text: 'купить хлеб', source: 'hold' } });
    expect(threadOf(runtime, 'a').entries.map(entry => entry.text)).toEqual(['купить хлеб']);
  });
});
