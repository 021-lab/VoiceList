import { describe, it, expect } from 'vitest';
import { DocumentRuntime } from '../../src/v2/domain/document-runtime.js';

const item = (id, title, order) => ({ id, title, order, status: 'Open', parentId: null, tags: [], deadline: '', collapsed: false });
const runtimeWith = (resolveModel) => new DocumentRuntime({ initialState: { graph: { items: [item('a', 'Молоко', 1), item('b', 'Хлеб', 2)], revision: 0 } }, seed: { items: [] }, resolveModel });
const say = (runtime, id, text, seq) => runtime.executeAndWait({ key: { clientKey: 'c', seq }, context: { elementId: 'task:' + id, view: 'list', revision: runtime.graph.revision }, text });
const logOf = (runtime, taskId) => {
  const body = runtime.getDocument({ view: 'edit', taskId }).root.children.find(node => node.type === 'task-editor');
  return body.props.log;
};

describe('task log', () => {
  it('keeps every held phrase, newest first, with what the model did', async () => {
    const runtime = runtimeWith(async context => JSON.stringify(context.text === 'готово'
      ? { answer: '', commands: [{ command: 'setStatus', actId: context.target, actType: 'task', payload: { status: 'Done' } }] }
      : { answer: 'Не понял', commands: [] }));
    await say(runtime, 'a', 'мысли вслух', 1);
    await say(runtime, 'a', 'готово', 2);
    const log = logOf(runtime, 'a');
    expect(log.entries.map(entry => entry.lines[0].text)).toEqual(['готово', 'мысли вслух']);
    expect(log.entries[0].lines[1]).toMatchObject({ kind: 'command', who: 'Gemini', actionLabel: 'Изменить статус' });
    expect(log.entries[1].lines.map(line => line.kind)).toEqual(['said', 'answer', 'note']);
    expect(logOf(runtime, 'b').entries).toEqual([]);
  });

  it('shows a failed phrase with the reason', async () => {
    const runtime = runtimeWith(async () => { throw new Error('boom'); });
    await say(runtime, 'a', 'что-то', 1);
    expect(logOf(runtime, 'a').entries[0].lines.at(-1).kind).toBe('error');
  });

  it('includes a Gemini Live change of the task with the phrase, and leaves buttons out', async () => {
    const runtime = runtimeWith();
    const phrase = await runtime.recordSpeech({ role: 'user', text: 'хлеб на паузу', source: 'gemini-live', sessionId: 's' });
    const pause = (source, seq) => ({ key: { clientKey: source, seq }, context: { elementId: 'app', view: 'list', revision: runtime.graph.revision, ...(source === 'gemini-live' ? { actionId: phrase.requestId } : {}) },
      command: { command: 'setStatus', actId: 'b', actType: 'task', payload: { status: seq === 1 ? 'Pause' : 'Open' }, source, ...(source === 'gemini-live' ? { transcript: 'поставь хлеб на паузу' } : {}) } });
    await runtime.executeAndWait(pause('gemini-live', 1));
    await runtime.executeAndWait(pause('ui', 2));
    const log = logOf(runtime, 'b');
    expect(log.total).toBe(1);
    expect(log.entries[0].lines.map(line => line.kind)).toEqual(['said', 'heard', 'command']);
  });

  it('shows only its own change when one Gemini Live phrase changed several tasks', async () => {
    const runtime = runtimeWith();
    const phrase = await runtime.recordSpeech({ role: 'user', text: 'из лета на Бангкок', source: 'gemini-live', sessionId: 's' });
    const add = (title, seq) => runtime.executeAndWait({ key: { clientKey: 'g', seq }, context: { elementId: 'app', view: 'list', revision: runtime.graph.revision, actionId: phrase.requestId },
      command: { command: 'addItem', actId: 'list', actType: 'list', payload: { title }, source: 'gemini-live', transcript: title } });
    await add('Консульство', 1);
    const tickets = await add('Билеты', 2);
    await runtime.recordSpeech({ role: 'assistant', text: 'Done.', source: 'gemini-live', sessionId: 's', answers: phrase.requestId });
    const [entry] = logOf(runtime, tickets.target).entries;
    expect(entry.lines.map(line => line.kind)).toEqual(['heard', 'command']);
    expect(entry.lines[0].text).toBe('Билеты');
  });
});
