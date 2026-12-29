/** A «show» sent over the API or MCP to the open pages.
 *
 *  A phone closes the page's socket the moment the person switches to the app where they talk
 *  to the agent, so a signal sent only to open sockets is lost exactly when it is used. The
 *  last «show» is therefore kept, and a page takes it when it comes back. Each page confirms
 *  what it really drew, and gets one «show» once. */
export const SHOW_STORAGE = 'voicelist.show.v1';
/** After this the screen the person left is theirs again. */
export const SHOW_TTL_MS = 10 * 60_000;
/** How long the caller waits for the open pages to confirm. */
export const CONFIRM_MS = 2_000;

const clientOf = (connection) => new URL(connection.uri || '/', 'http://page').searchParams.get('clientKey') || connection.id;

export class ScreenPush {
  constructor({ storage, watchers, now = () => Date.now(), confirmMs = CONFIRM_MS }) {
    Object.assign(this, { storage, watchers, now, confirmMs });
    this.waiting = null;
  }

  signal(show) { return JSON.stringify({ type: 'show', id: show.id, context: show.context }); }

  /** Returns how many pages confirmed that they drew the screen. */
  async push(context) {
    const show = { id: crypto.randomUUID(), context, at: this.now(), seen: [] };
    await this.storage.put(SHOW_STORAGE, show);
    const expected = new Set();
    for (const connection of this.watchers()) {
      try { connection.send(this.signal(show)); expected.add(clientOf(connection)); } catch {}
    }
    if (!expected.size) return 0;
    return new Promise(resolve => {
      const done = () => { clearTimeout(timer); this.waiting = null; resolve(waiting.confirmed.size); };
      const waiting = this.waiting = { id: show.id, expected, confirmed: new Set(), done };
      const timer = setTimeout(done, this.confirmMs);
    });
  }

  /** A page connected: it missed the last «show» unless it has confirmed it. */
  async deliver(connection) {
    const show = await this.storage.get(SHOW_STORAGE);
    if (!show || this.now() - show.at > SHOW_TTL_MS || show.seen.includes(clientOf(connection))) return;
    connection.send(this.signal(show));
  }

  async confirm(connection, id) {
    const client = clientOf(connection);
    const show = await this.storage.get(SHOW_STORAGE);
    if (show?.id === id && !show.seen.includes(client)) await this.storage.put(SHOW_STORAGE, { ...show, seen: [...show.seen, client].slice(-50) });
    const waiting = this.waiting;
    if (waiting?.id !== id) return;
    waiting.confirmed.add(client);
    if ([...waiting.expected].every(key => waiting.confirmed.has(key))) waiting.done();
  }
}
