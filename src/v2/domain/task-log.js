/** The task's thread: what the person said while holding the task, read from the journal.
 *
 *  Only what did not become a command (owner, 2027-01-02): the page records such a held phrase
 *  as `speech` with the source `hold`. Older held phrases are journal texts; those that ran
 *  commands are left out too. Everything Gemini Live hears and does stays in the journal. */
import { clone } from './contracts.js';

/** How many phrases the card carries, the latest ones. */
export const TASK_THREAD_SIZE = 50;

export function taskThread(journal, taskId) {
  const said = journal.entries.filter(entry => entry.context?.elementId === 'task:' + taskId &&
    ((entry.kind === 'speech' && entry.source === 'hold') || (entry.kind === 'text' && !entry.commands?.length)));
  const entries = said.slice(-TASK_THREAD_SIZE).map(entry => ({
    actionId: journal.rootFor(entry.id).id, entryId: entry.id, at: entry.at, text: entry.text
  }));
  return clone({ total: said.length, entries });
}
