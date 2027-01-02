import { describe, expect, it } from 'vitest';
import { ShellASR } from '../../src/asr-shell.js';

function fakeShell({ on = false } = {}) {
  const handlers = {};
  const calls = [];
  const state = { on };
  return {
    calls,
    contract: 1,
    has: (cap) => cap === 'listener',
    listener: {
      state: async () => ({ on: state.on }),
      start: async () => { calls.push('start'); state.on = true; },
      stop: async () => { calls.push('stop'); state.on = false; }
    },
    on(type, fn) { (handlers[type] ||= []).push(fn); return () => { handlers[type] = handlers[type].filter(f => f !== fn); }; },
    say(type, data) { for (const fn of [...(handlers[type] || [])]) fn({ data }); }
  };
}
const listen = (shell) => {
  const heard = { interim: [], final: [], errors: [] };
  const asr = new ShellASR({ shell });
  asr.start({ onInterim: t => heard.interim.push(t), onFinal: t => heard.final.push(t), onError: c => heard.errors.push(c) });
  return { asr, heard };
};
const tick = () => new Promise(resolve => setTimeout(resolve, 0));

describe('ShellASR', () => {
  it('needs the listener capability', () => {
    expect(ShellASR.supported({ shell: fakeShell() })).toBe(true);
    expect(ShellASR.supported({ shell: { contract: 1, listener: {}, has: () => false } })).toBe(false);
    expect(ShellASR.supported({})).toBe(false);
  });

  it('shows the text while holding and hands over every phrase on release', async () => {
    const shell = fakeShell();
    const { asr, heard } = listen(shell);
    expect(shell.calls).toEqual([]);
    asr.speak(); await tick();
    shell.say('listener.partial', { text: 'купить' });
    shell.say('listener.utterance', { text: 'Купить молоко.' });
    shell.say('listener.partial', { text: 'и хлеб' });
    expect(heard.interim.at(-1)).toBe('Купить молоко. и хлеб');
    await asr.stop();
    expect(heard.final).toEqual(['Купить молоко. и хлеб']);
    expect(shell.calls).toEqual(['start', 'stop']);
  });

  it('never opens the listener for a tap and sends nothing after a cancel', async () => {
    const shell = fakeShell();
    await listen(shell).asr.abort();
    expect(shell.calls).toEqual([]);
    const { asr, heard } = listen(shell);
    asr.speak();
    await asr.abort();
    expect(heard.final).toEqual([]);
    expect(shell.calls).toEqual(['start', 'stop']);
  });

  it('leaves a listener the person switched on themselves', async () => {
    const shell = fakeShell({ on: true });
    const { asr } = listen(shell);
    asr.speak(); await tick();
    await asr.stop();
    expect(shell.calls).toEqual([]);
  });

  it('keeps the words of two quick holds apart', async () => {
    const shell = fakeShell();
    const first = listen(shell);
    first.asr.speak(); await tick();
    shell.say('listener.partial', { text: 'первое' });
    const second = listen(shell);
    second.asr.speak(); await tick();
    shell.say('listener.partial', { text: 'второе' });
    await first.asr.stop();
    await second.asr.stop();
    expect(first.heard.final).toEqual(['первое']);
    expect(second.heard.final).toEqual(['второе']);
    expect(shell.calls).toEqual(['start', 'stop', 'start', 'stop']);
  });
});
