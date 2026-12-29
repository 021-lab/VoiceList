/** The brief of a task and the comments on it. Both live on the task itself, so they travel
 *  with the document, go through the journal and can be rolled back like any other change. */
import { fail } from './contracts.js';

export const MAX_BRIEF = 8000;
export const MAX_COMMENT = 4000;

/** What a list row, a model context or a parent reference needs to know about a task: all of
 *  it except the long texts. */
export const withoutNotes = ({ brief: _brief, comments: _comments, ...task }) => task;

export function commentText(value) {
  const text = String(value ?? '').trim();
  if (!text) fail('INVALID_INPUT', 'Пустой комментарий');
  if (text.length > MAX_COMMENT) fail('TOO_LARGE', `Комментарий длиннее ${MAX_COMMENT} символов`);
  return text;
}

/** The brief as it will be after the change. An empty replacement removes it. */
export function nextBrief(current, value, mode = 'replace') {
  const added = String(value ?? '').trim();
  if (mode === 'append' && !added) fail('INVALID_INPUT', 'Нечего дописать в бриф');
  const text = mode === 'append' && current ? `${current}\n${added}` : added;
  if (text.length > MAX_BRIEF) fail('TOO_LARGE', `Бриф длиннее ${MAX_BRIEF} символов`);
  return text;
}

/** «Получить бриф»: the task with what is written about it and what is under it. */
export function readBrief(items, taskId) {
  const byId = new Map(items.map(item => [item.id, item]));
  const task = byId.get(String(taskId ?? '').trim());
  if (!task) fail('NOT_FOUND', 'Задача не найдена');
  return {
    taskId: task.id, title: task.title, status: task.status, deadline: task.deadline ?? null,
    path: pathOf(byId, task),
    brief: task.brief?.text || '', briefUpdatedAt: task.brief?.at || null,
    comments: (task.comments || []).map(({ at, text }) => ({ at, text })),
    subtasks: items.filter(item => item.parentId === task.id && item.status !== 'Archive')
      .sort((a, b) => (a.order ?? 0) - (b.order ?? 0)).map(item => ({ id: item.id, title: item.title, status: item.status }))
  };
}

export function pathOf(byId, task) {
  const path = [];
  for (let parent = byId.get(task.parentId), seen = new Set(); parent && !seen.has(parent.id); parent = byId.get(parent.parentId)) {
    seen.add(parent.id); path.unshift(parent.title);
  }
  return path;
}
