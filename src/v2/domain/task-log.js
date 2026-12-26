/** What was said about one task and what the model did with it, read from the journal.
 *
 *  Nothing new is stored: every held phrase is already a journal entry addressed at
 *  `task:<id>`, and every change carries the command that made it. This only picks out the
 *  chains that belong to one card — spoken at it, or changing it — and lays them out. */
import { clone } from './contracts.js';
import { sourceOf } from './interaction-journal.js';

/** How many conversations the card carries, newest first. */
export const TASK_LOG_SIZE = 50;

/** Buttons and other programs are not speech: a chain made of them alone stays out. */
const spoken = (entry) => entry.kind !== 'ui' || ['gemini-live', 'gpt-live'].includes(entry.command?.source);

const modelName = (entry) => {
  if (entry.kind === 'text') return entry.corrects ? 'Модель исправлений' : 'Gemini';
  return sourceOf(entry) === 'gpt-live' ? 'GPT-Live' : 'Gemini';
};

const commandsOf = (entry) => entry.commands || (entry.command ? [entry.command] : []);
const atCard = (entry, taskId) => entry.context?.elementId === 'task:' + taskId;

/** Whether the command at this place in the entry named the task or made it. */
const touches = (command, index, entry, taskId, technical) =>
  command.actId === taskId || technical.executor?.[entry.id]?.outcomes?.[index]?.target === taskId;

const concerns = (entry, taskId, technical) =>
  atCard(entry, taskId) || commandsOf(entry).some((command, index) => touches(command, index, entry, taskId, technical));

/** The lines of one chain that belong to this card.
 *
 *  A phrase spoken at the card is all about it. Elsewhere one chain can change several tasks:
 *  Gemini Live hangs every call on the last phrase it transcribed. Then only the commands on
 *  this task are shown, and the chain's speech only when nothing in it went to another task,
 *  since there is no telling which of the words were about which. */
function cardLines(chain, taskId, journal, describe) {
  if (chain.some(entry => atCard(entry, taskId))) return chain.flatMap(entry => lines(entry, journal, describe));
  const technical = journal.technical;
  const mixed = chain.some(entry => commandsOf(entry).some((command, index) =>
    !['rollbackAction', 'undo'].includes(command.command) && !touches(command, index, entry, taskId, technical)));
  if (!mixed) return chain.flatMap(entry => lines(entry, journal, describe));
  return chain.flatMap(entry => {
    if (entry.kind === 'speech') return [];
    const own = commandsOf(entry).filter((command, index) => touches(command, index, entry, taskId, technical));
    if (!own.length) return [];
    if (entry.kind === 'ui') return lines(entry, journal, describe);
    // A typed or held phrase is one utterance, so it stays; the other tasks' commands do not.
    return [{ kind: 'said', who: 'Вы', text: entry.text }, ...own.map(command => ({ kind: 'command', who: modelName(entry), ...describe(entry, command) }))];
  });
}

function lines(entry, journal, describe) {
  const technical = journal.technical;
  const error = technical.executor?.[entry.id]?.error || technical.harness?.[entry.id]?.error || null;
  const failed = error ? [{ kind: 'error', text: `Не выполнено: ${error.message}` }] : [];
  if (entry.kind === 'speech') {
    return entry.role === 'assistant'
      ? [{ kind: 'answer', who: modelName(entry), text: entry.text }]
      : [{ kind: 'said', who: 'Вы', text: entry.text }];
  }
  if (entry.kind === 'text') {
    const said = { kind: 'said', who: 'Вы', text: entry.text };
    if (!journal.processed(entry) && !error) return [said, { kind: 'note', text: 'Обрабатывается…' }];
    const commands = entry.commands || [];
    return [
      said,
      ...(entry.answer ? [{ kind: 'answer', who: modelName(entry), text: entry.answer }] : []),
      ...commands.map(command => ({ kind: 'command', who: modelName(entry), ...describe(entry, command) })),
      ...(!commands.length && !error ? [{ kind: 'note', text: 'Список не изменён' }] : []),
      ...failed
    ];
  }
  // A button pressed on a spoken action (undo) is told by the «Отменено» mark, not as speech.
  if (!spoken(entry)) return [];
  const heard = entry.command.transcript;
  return [
    ...(heard ? [{ kind: 'heard', who: modelName(entry), text: heard }] : []),
    { kind: 'command', who: modelName(entry), ...describe(entry, entry.command) },
    ...failed
  ];
}

export function taskLog(journal, taskId, describe) {
  const chains = [...journal.chains().entries()].filter(([, chain]) =>
    chain.some(spoken) && chain.some(entry => concerns(entry, taskId, journal.technical)));
  chains.sort(([, a], [, b]) => b.at(-1).cursor - a.at(-1).cursor);
  const entries = chains.slice(0, TASK_LOG_SIZE).map(([rootId, chain]) => ({
    actionId: rootId,
    at: chain[0].at,
    rolledBack: Boolean(journal.technical.undoneEntries?.[rootId]),
    // The same remark heard by several commands is said once.
    lines: cardLines(chain, taskId, journal, describe)
      .filter((line, index, all) => line.kind !== 'heard' || all.findIndex(other => other.kind === 'heard' && other.text === line.text) === index)
  }));
  return clone({ total: chains.length, entries });
}
