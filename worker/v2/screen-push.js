/** A «show» sent over the API or MCP to the person's pages.
 *
 *  A phone puts the page to sleep, or unloads it, the moment the person switches to the app
 *  where they talk to the agent, so a signal sent only to open connections is lost exactly
 *  when it is used. The server therefore keeps a flag, «this screen has an update to draw»,
 *  and a page that becomes active asks for it. The flag has no time limit: it is lowered for a
 *  screen when that screen has drawn the update, and replaced by the next «show».
 *
 *  A screen is one browser, named by an id the page keeps in its storage. A browser that was
 *  already known when the «show» came gets it whenever it returns; one never seen before gets
 *  it only while nobody has drawn it, so that a new device does not jump to an old screen. */
export const SHOW_STORAGE = 'voicelist.show.v2';
export const SCREENS_STORAGE = 'voicelist.screens.v1';
const KEPT_SCREENS = 30;
/** How long the caller waits for the open pages to confirm. */
export const CONFIRM_MS = 2_000;

export const screenOf = (connection) => {
  const query = new URL(connection.uri || '/', 'http://page').searchParams;
  return query.get('screen') || query.get('clientKey') || connection.id;
};

export class ScreenPush {
  constructor({ storage, watchers, confirmMs = CONFIRM_MS }) {
    Object.assign(this, { storage, watchers, confirmMs });
    this.waiting = null;
  }

  async screens() { return await this.storage.get(SCREENS_STORAGE) || []; }
  async remember(screen) {
    const known = await this.screens();
    if (!known.includes(screen)) await this.storage.put(SCREENS_STORAGE, [...known, screen].slice(-KEPT_SCREENS));
  }

  /** Returns how many pages confirmed that they drew the screen. */
  async push(context) {
    const show = { id: crypto.randomUUID(), context, drawn: [], known: await this.screens() };
    await this.storage.put(SHOW_STORAGE, show);
    const expected = new Set();
    const signal = JSON.stringify({ type: 'show', id: show.id, context });
    for (const connection of this.watchers()) {
      try { connection.send(signal); expected.add(screenOf(connection)); } catch {}
    }
    if (!expected.size) return 0;
    return new Promise(resolve => {
      const done = () => { clearTimeout(timer); this.waiting = null; resolve(waiting.confirmed.size); };
      const waiting = this.waiting = { id: show.id, expected, confirmed: new Set(), done };
      const timer = setTimeout(done, this.confirmMs);
    });
  }

  /** The update this screen still has to draw, or null. Asked by a page that became active. */
  async pending(screen) {
    if (!screen) return null;
    const show = await this.storage.get(SHOW_STORAGE);
    await this.remember(screen);
    if (!show || show.drawn.includes(screen)) return null;
    if (show.drawn.length && !show.known.includes(screen)) return null;
    return { id: show.id, context: show.context };
  }

  async confirm(screen, id) {
    const show = await this.storage.get(SHOW_STORAGE);
    if (show?.id === id && !show.drawn.includes(screen)) await this.storage.put(SHOW_STORAGE, { ...show, drawn: [...show.drawn, screen].slice(-KEPT_SCREENS) });
    const waiting = this.waiting;
    if (waiting?.id !== id) return;
    waiting.confirmed.add(screen);
    if ([...waiting.expected].every(key => waiting.confirmed.has(key))) waiting.done();
  }
}
