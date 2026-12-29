/** What the API and MCP can do with tasks besides editing the tree: find a part of them, show
 *  it on the open pages, comment a task, read and write its brief. One implementation for
 *  both, so they cannot drift apart. */
import { selectTasks, showContext } from '../../src/v2/domain/show-tasks.js';
import { readBrief, pathOf } from '../../src/v2/domain/task-brief.js';
import { toTaskCommand } from '../../src/v2/domain/live-session.js';
import { fail } from '../../src/v2/domain/contracts.js';

export class TaskActions {
  constructor({ port, items, today, compose, push }) { Object.assign(this, { port, items, today, compose, push }); }

  context(args = {}) { return showContext(args, args.today || this.today()); }

  find(args = {}) {
    const items = this.items();
    const context = this.context(args);
    const byId = new Map(items.map(item => [item.id, item]));
    const rows = context.view === 'show' ? selectTasks(items, context)
      : selectTasks(items, { ...context, filter: context.view === 'frontier' ? 'frontier' : 'all', today: this.today() });
    return { count: rows.length, tasks: rows.map(task => ({ id: task.id, title: task.title, status: task.status, deadline: task.deadline ?? null, path: pathOf(byId, task) })) };
  }

  /** Opens the found tasks on the person's pages. `screens` counts the pages that drew it now;
   *  with 0 the screen waits for a page to come back. */
  async show(args = {}) {
    const context = this.context(args);
    const { count } = this.compose(context);
    return { ...await this.delivered(context), count };
  }

  async showBrief({ id } = {}) {
    const { taskId } = readBrief(this.items(), id);
    return { ...await this.delivered({ view: 'edit', taskId, focus: 'brief' }), taskId };
  }

  async delivered(context) {
    const screens = await this.push(context);
    return screens ? { screens } : { screens, note: 'Открытой страницы сейчас нет: экран покажется, как только пользователь откроет или вернёт свою страницу.' };
  }

  getBrief({ id } = {}) { return readBrief(this.items(), id); }

  async apply(name, args, source) {
    if (typeof args.text !== 'string') fail('INVALID_INPUT', 'Нет текста');
    readBrief(this.items(), args.id);
    const command = toTaskCommand(name, { taskId: args.id, text: args.text, mode: args.mode }, source);
    const ack = await this.port().applyCommand(command);
    if (ack.status !== 'applied') fail('REJECTED', ack.reason || 'Команда не применена');
    return readBrief(this.items(), args.id);
  }

  comment(args = {}) { return this.apply('addComment', args, args.source === 'mcp' ? 'mcp' : 'api'); }
  setBrief(args = {}) { return this.apply('setBrief', args, args.source === 'mcp' ? 'mcp' : 'api'); }
}
