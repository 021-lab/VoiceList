/** The task's thread: what the person said while holding the task, read from the journal.
 *
 *  Nothing new is stored: every held phrase is already a journal entry addressed at
 *  `task:<id>`. What the model made of it, and everything Gemini Live hears and does, stays in
 *  the journal (owner, 2026-12-26). */
import { clone } from './contracts.js';

/** How many phrases the card carries, the latest ones. */
export const TASK_THREAD_SIZE = 50;

export function taskThread(journal, taskId) {
  const said = journal.entries.filter(entry => entry.kind === 'text' && entry.context?.elementId === 'task:' + taskId);
  const entries = said.slice(-TASK_THREAD_SIZE).map(entry => ({
    actionId: journal.rootFor(entry.id).id, entryId: entry.id, at: entry.at, text: entry.text
  }));
  return clone({ total: said.length, entries });
}
