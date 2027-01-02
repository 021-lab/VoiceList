// A held phrase goes to the Gemini pipeline; only what became no command goes to the thread.
import { describe, it, expect, vi } from 'vitest';
import { Client } from '../../src/v2/client/client.js';

const client = (run) => {
  const made = new Client({ document, fetch: vi.fn(), storage: sessionStorage });
  made.holdAgent = { run };
  made.handleInput = vi.fn(async () => ({}));
  made.pollNow = vi.fn();
  made.showToast = vi.fn();
  return made;
};
const target = { id: 'task:a', taskId: 'a', node: { props: { title: 'Молоко' } } };

describe('held card', () => {
  it('asks Gemini with the task under the finger and records nothing when a command ran', async () => {
    const run = vi.fn(async () => ({ recognized: true, say: '' }));
    const made = client(run);
    await made.sendHeld('поставь на паузу', target);
    expect(run).toHaveBeenCalledWith('поставь на паузу', { taskId: 'a', title: 'Молоко' });
    expect(made.handleInput).not.toHaveBeenCalled();
  });

  it.each([
    ['no command', async () => ({ recognized: false, say: '' })],
    ['Gemini unreachable', async () => { throw new Error('нет связи'); }]
  ])('keeps the phrase in the thread: %s', async (_, run) => {
    const made = client(run);
    await made.sendHeld('купить хлеб', target);
    expect(made.handleInput).toHaveBeenCalledWith(expect.objectContaining({
      speech: { role: 'user', text: 'купить хлеб', source: 'hold' },
      context: expect.objectContaining({ elementId: 'task:a' })
    }));
  });
});
