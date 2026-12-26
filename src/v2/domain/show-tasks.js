/** «Покажи …»: what the screen is asked to show, and which tasks that is.
 *  Pure, so the voice tool and the document view select by the same rules. */
import { findCandidates } from '../../resolver.js';
import { adaptSnapshot } from '../../snapshot-adapter.js';
import { compareByDeadline, isDeadline } from '../../task-deadline.js';
import { fail } from './contracts.js';

export const SHOW_FILTERS = ['focus', 'frontier', 'pause', 'today', 'overdue', 'search', 'all'];
const MAX_IDS = 60;
const open = (item) => !['Done', 'Archive'].includes(item.status);
const CAPTIONS = { focus: 'В фокусе', pause: 'На паузе', today: 'На сегодня', overdue: 'Просроченные' };

/** The view context for one request. `today` comes from the page: the server's own date is
 *  UTC and calls the morning in Bangkok yesterday. */
export function showContext(args = {}, today) {
  const filter = String(args.filter || '');
  if (!SHOW_FILTERS.includes(filter)) fail('INVALID_INPUT', 'Неизвестный список для показа');
  if (filter === 'all') return { view: 'list' };
  if (filter === 'frontier') return { view: 'frontier' };
  const context = { view: 'show', filter, today: isDeadline(today) ? today : new Date().toISOString().slice(0, 10) };
  if (filter === 'search') {
    const ids = Array.isArray(args.taskIds) ? args.taskIds.map(String).slice(0, MAX_IDS) : [];
    const query = String(args.query || '').trim().slice(0, 200);
    if (!ids.length && !query) fail('INVALID_INPUT', 'Не сказано, что искать');
    Object.assign(context, { ids: ids.join(','), query });
  }
  return context;
}

export function selectTasks(items, context) {
  const { filter, today } = context;
  if (filter === 'focus') return items.filter(item => item.status === 'Focus');
  if (filter === 'pause') return items.filter(item => item.status === 'Pause');
  if (filter === 'today') return items.filter(item => open(item) && item.deadline === today);
  if (filter === 'overdue') {
    return items.filter(item => open(item) && isDeadline(item.deadline) && item.deadline < today)
      .sort((a, b) => compareByDeadline(a, b));
  }
  const byId = new Map(items.map(item => [item.id, item]));
  // The model matched by meaning («поездки» → билеты, отель); the words are the fallback.
  const ids = String(context.ids || '').split(',').filter(id => byId.has(id));
  const found = ids.length ? [...new Set(ids)]
    : findCandidates(context.query || '', adaptSnapshot(items)).map(candidate => candidate.id);
  return found.map(id => byId.get(id)).filter(item => item && item.status !== 'Archive');
}

export function showCaption(context, count) {
  const name = context.filter === 'search' ? `Поиск: ${context.query || 'найденное'}` : CAPTIONS[context.filter] || 'Задачи';
  return `${name} · ${count}`;
}
