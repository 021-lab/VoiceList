import { describe, expect, it } from 'vitest';
import { ScreenPush, SHOW_TTL_MS } from '../../worker/v2/screen-push.js';

const make = () => {
  const data = new Map(); let time = 0; const open = [];
  const push = new ScreenPush({ storage: { get: async key => structuredClone(data.get(key)), put: async (key, value) => { data.set(key, structuredClone(value)); } },
    watchers: () => open, now: () => time, confirmMs: 20 });
  const page = (clientKey, { draws = true } = {}) => {
    const sent = [];
    const connection = { id: clientKey, uri: `https://list.example/ws?client=v2&clientKey=${clientKey}`,
      send: raw => { const message = JSON.parse(raw); sent.push(message); if (draws) setTimeout(() => push.confirm(connection, message.id), 1); } };
    return { connection, sent };
  };
  return { push, open, page, later: ms => { time += ms; } };
};

describe('show on the open page', () => {
  it('counts the pages that drew it', async () => {
    const world = make(); world.open.push(world.page('a').connection, world.page('b', { draws: false }).connection);
    expect(await world.push.push({ view: 'list' })).toBe(1);
  });
  it('gives a page that was away the last screen, once, for ten minutes', async () => {
    const world = make();
    expect(await world.push.push({ view: 'show', filter: 'focus' })).toBe(0);
    const phone = world.page('phone');
    await world.push.deliver(phone.connection);
    expect(phone.sent[0].context).toEqual({ view: 'show', filter: 'focus' });
    await new Promise(resolve => setTimeout(resolve, 5));
    await world.push.deliver(phone.connection);
    expect(phone.sent).toHaveLength(1);
    world.later(SHOW_TTL_MS + 1);
    const late = world.page('late');
    await world.push.deliver(late.connection);
    expect(late.sent).toEqual([]);
  });
});
