/** «Покажи …»: what the screen is asked to show, and which tasks that is.
 *  Pure, so the voice tool, the API, MCP and the document view select by the same rules. */
import { findCandidates } from '../../resolver.js';
import { adaptSnapshot } from '../../snapshot-adapter.js';
import { calculateFrontier } from '../../list-frontier.js';
import { compareByDeadline, isDeadline } from '../../task-deadline.js';
import { fail, statuses } from './contracts.js';

export const SHOW_FILTERS = ['focus', 'frontier', 'pause', 'today', 'tomorrow', 'week', 'overdue', 'search', 'all'];
const MAX_IDS = 60;
const open = (item) => !['Done', 'Archive'].includes(item.status);
const CAPTIONS = { focus: 'В фокусе', frontier: 'Фронтир', pause: 'На паузе', today: 'На сегодня', tomorrow: 'На завтра', week: 'На неделю', overdue: 'Просроченные', all: 'Все' };

const addDays = (day, days) => new Date(Date.parse(`${day}T00:00:00Z`) + days * 86_400_000).toISOString().slice(0, 10);

/** «Today» for a caller that did not say: the person's time zone, not the server's UTC, which
 *  calls the morning in Bangkok yesterday. */
export function todayIn(timeZone = 'Asia/Bangkok', now = new Date()) {
  return new Intl.DateTimeFormat('en-CA', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(now);
}

/** The view context for one request. Every value is a string: the context travels in the
 *  address of the document request. */
export function showContext(args = {}, today) {
  const text = (value, size = 200) => String(value ?? '').trim().slice(0, size);
  const narrow = {};
  const ids = Array.isArray(args.taskIds) ? args.taskIds.map(String).slice(0, MAX_IDS) : [];
  if (ids.length) narrow.ids = ids.join(',');
  if (text(args.query)) narrow.query = text(args.query);
  if (text(args.parentId)) narrow.parentId = text(args.parentId, 160);
  if (text(args.tag)) narrow.tag = text(args.tag);
  if (args.status) {
    if (!statuses.includes(args.status)) fail('INVALID_INPUT', 'Неизвестный статус');
    narrow.status = args.status;
  }
  for (const key of ['dueFrom', 'dueTo']) {
    if (!args[key]) continue;
    if (!isDeadline(args[key])) fail('INVALID_INPUT', 'Дата нужна в формате YYYY-MM-DD');
    narrow[key] = args[key];
  }
  const filter = String(args.filter || (Object.keys(narrow).length ? 'search' : ''));
  if (!SHOW_FILTERS.includes(filter)) fail('INVALID_INPUT', 'Неизвестный список для показа');
  if (filter === 'search' && !Object.keys(narrow).length) fail('INVALID_INPUT', 'Не сказано, что искать');
  // The whole list and the frontier have screens of their own until something narrows them.
  if (!Object.keys(narrow).length && filter === 'all') return { view: 'list' };
  if (!Object.keys(narrow).length && filter === 'frontier') return { view: 'frontier' };
  return { view: 'show', filter, today: isDeadline(today) ? today : todayIn(), ...narrow };
}

function underParent(items, parentId) {
  const inside = new Set([parentId]);
  for (let grown = true; grown;) {
    grown = false;
    for (const item of items) if (!inside.has(item.id) && inside.has(item.parentId)) { inside.add(item.id); grown = true; }
  }
  inside.delete(parentId);
  return inside;
}

function byWords(items, context) {
  const byId = new Map(items.map(item => [item.id, item]));
  // The model matched by meaning («поездки» → билеты, отель); the words are the fallback.
  const ids = String(context.ids || '').split(',').filter(id => byId.has(id));
  if (ids.length) return [...new Set(ids)].map(id => byId.get(id));
  // Titles that carry every word first: the fuzzy search matches on two letters, and «краску»
  // would bring «купить билет» with it. It is what is left when nothing carries the words.
  const plain = (value) => String(value || '').toLowerCase().replace(/ё/g, 'е');
  const stems = plain(context.query).split(/[^\p{L}\p{N}]+/u).filter(Boolean).map(word => word.length > 4 ? word.slice(0, -2) : word);
  const exact = stems.length ? items.filter(item => stems.every(stem => plain(item.title).includes(stem))) : [];
  if (exact.length) return exact;
  return findCandidates(context.query || '', adaptSnapshot(items)).map(candidate => byId.get(candidate.id)).filter(Boolean);
}

export function selectTasks(items, context) {
  const { filter, today, status } = context;
  // A status asked for by name shows that status, even a finished one.
  const live = (item) => status ? true : open(item);
  const dated = (test) => items.filter(item => live(item) && isDeadline(item.deadline) && test(item.deadline))
    .sort((a, b) => compareByDeadline(a, b));
  const worded = Boolean(context.ids || context.query);
  let rows;
  if (filter === 'focus') rows = items.filter(item => item.status === 'Focus');
  else if (filter === 'pause') rows = items.filter(item => item.status === 'Pause');
  else if (filter === 'today') rows = items.filter(item => live(item) && item.deadline === today);
  else if (filter === 'tomorrow') rows = items.filter(item => live(item) && item.deadline === addDays(today, 1));
  else if (filter === 'week') rows = dated(day => day >= today && day <= addDays(today, 6));
  else if (filter === 'overdue') rows = dated(day => day < today);
  else if (filter === 'frontier') rows = [...calculateFrontier(items).frontier].sort(compareByDeadline);
  else if (filter === 'search' && worded) rows = byWords(items, context).filter(item => item.status !== 'Archive' || status === 'Archive');
  else rows = items.filter(item => live(item) && item.id !== 'inbox');
  if (worded && filter !== 'search') {
    const found = new Set(byWords(items, context).map(item => item.id));
    rows = rows.filter(item => found.has(item.id));
  }
  if (context.parentId) {
    const inside = underParent(items, context.parentId);
    rows = rows.filter(item => inside.has(item.id));
  }
  if (status) rows = rows.filter(item => item.status === status);
  if (context.tag) rows = rows.filter(item => (item.tags || []).includes(context.tag));
  if (context.dueFrom) rows = rows.filter(item => isDeadline(item.deadline) && item.deadline >= context.dueFrom);
  if (context.dueTo) rows = rows.filter(item => isDeadline(item.deadline) && item.deadline <= context.dueTo);
  return rows;
}

export function showCaption(context, count, items = []) {
  const parts = [];
  if (context.filter !== 'search') parts.push(CAPTIONS[context.filter] || 'Задачи');
  const parent = context.parentId && items.find(item => item.id === context.parentId)?.title;
  if (parent) parts.push(`в «${parent}»`);
  if (context.query) parts.push(`Поиск: ${context.query}`);
  if (context.status) parts.push(context.status);
  if (context.tag) parts.push(`#${context.tag}`);
  if (context.dueFrom) parts.push(`с ${context.dueFrom}`);
  if (context.dueTo) parts.push(`по ${context.dueTo}`);
  return `${parts.join(' · ') || 'Поиск: найденное'} · ${count}`;
}
