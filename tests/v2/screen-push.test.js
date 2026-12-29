import { describe, expect, it } from 'vitest';
import { ScreenPush } from '../../worker/v2/screen-push.js';

const make = () => {
  const data = new Map(); const open = [];
  const push = new ScreenPush({ storage: { get: async key => structuredClone(data.get(key)), put: async (key, value) => { data.set(key, structuredClone(value)); } },
    watchers: () => open, confirmMs: 20 });
  const page = (screen, { draws = true } = {}) => ({ id: screen, uri: `https://list.example/ws?client=v2&clientKey=tab&screen=${screen}`,
    send: raw => { if (draws) setTimeout(() => push.confirm(screen, JSON.parse(raw).id), 1); } });
  return { push, open, page };
};

describe('show on the person\'s page', () => {
  it('counts the pages that drew it', async () => {
    const world = make(); world.open.push(world.page('a'), world.page('b', { draws: false }));
    expect(await world.push.push({ view: 'list' })).toBe(1);
  });
  it('keeps the flag for a screen until that screen draws it, even if another already has', async () => {
    const world = make();
    await world.push.pending('phone');
    world.open.push(world.page('laptop'));
    expect(await world.push.push({ view: 'show', filter: 'focus' })).toBe(1);
    const waiting = await world.push.pending('phone');
    expect(waiting.context).toEqual({ view: 'show', filter: 'focus' });
    await world.push.confirm('phone', waiting.id);
    expect(await world.push.pending('phone')).toBeNull();
    expect(await world.push.pending('laptop')).toBeNull();
    expect(await world.push.pending('someone new')).toBeNull();
  });
  it('gives a new screen an update that nobody has drawn', async () => {
    const world = make();
    expect(await world.push.push({ view: 'frontier' })).toBe(0);
    expect((await world.push.pending('phone')).context).toEqual({ view: 'frontier' });
  });
});
