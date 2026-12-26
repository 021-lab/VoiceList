import { describe, expect, it } from 'vitest';
import { selectTasks, showContext } from '../../src/v2/domain/show-tasks.js';
import { buildGeminiSetup, geminiFunctionDeclarations } from '../../src/v2/domain/gemini-live.js';

const task = (id, status, title, deadline) => ({ id, status, title, deadline, parentId: null, order: 10, tags: [] });
const items = [
  task('a', 'Focus', 'Паспорт', '2026-12-26'), task('b', 'Pause', 'Идеи'), task('c', 'Open', 'Звонок', '2026-12-20'),
  task('d', 'Done', 'Отель', '2026-12-20'), task('e', 'Open', 'Купить билет'), task('f', 'Archive', 'Старый билет')
];
const ids = (context) => selectTasks(items, context).map(item => item.id);
const show = (args) => showContext(args, '2026-12-26');

describe('покажи', () => {
  it('selects by status and by date as the page counts it', () => {
    expect(ids(show({ filter: 'focus' }))).toEqual(['a']);
    expect(ids(show({ filter: 'pause' }))).toEqual(['b']);
    expect(ids(show({ filter: 'today' }))).toEqual(['a']);
    expect(ids(show({ filter: 'overdue' }))).toEqual(['c']);
  });
  it('takes the tasks the model matched by meaning, and falls back to the words', () => {
    expect(ids(show({ filter: 'search', query: 'поездки', taskIds: ['e', 'd', 'f', 'nope'] }))).toEqual(['e', 'd']);
    expect(ids(show({ filter: 'search', query: 'билет' }))).toEqual(['e']);
  });
  it('uses the existing screens for the frontier and the whole list', () => {
    expect(show({ filter: 'frontier' })).toEqual({ view: 'frontier' });
    expect(show({ filter: 'all' })).toEqual({ view: 'list' });
    expect(() => show({ filter: 'x' })).toThrow();
  });
  it('gives Gemini the tool and the rule to stay silent, whatever the saved prompt', () => {
    expect(geminiFunctionDeclarations().map(tool => tool.name)).toContain('showTasks');
    const setup = buildGeminiSetup({ items, prompt: 'Свой промпт' });
    expect(setup.systemInstruction.parts[0].text).toContain('Молчи');
  });
});
