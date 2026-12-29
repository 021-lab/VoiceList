import { test, expect } from '@playwright/test';

const api = async (request, path, data) => {
  const response = data ? await request.post(path, { data }) : await request.get(path);
  expect(response.ok(), `${path}: ${response.status()} ${await response.text()}`).toBe(true);
  return response.json();
};
const mcp = async (request, name, args) => (await api(request, '/mcp', { jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } })).result.structuredContent;

test('a show sent over the API or MCP redraws the open page', async ({ page, request }) => {
  const mark = `Показ ${Date.now()}`;
  const made = await mcp(request, 'voicelist_add_root_task', { title: mark });
  const child = await mcp(request, 'voicelist_add_child_task', { parentId: made.id, title: `${mark} шаг` });
  await page.goto('/');
  await expect(page.locator('#list-container')).toBeVisible();

  const shown = await api(request, '/api/tasks/show', { parentId: made.id });
  expect(shown).toEqual({ screens: 1, count: 1 });
  await expect(page.locator('.search-summary')).toContainText(`в «${mark}» · 1`);
  await expect(page.locator('#list-container .list-item-wrapper')).toHaveCount(1);
  await page.screenshot({ path: 'test-results/show-list.png' });

  await api(request, '/api/tasks/brief', { id: child.id, text: 'Цель: проверить бриф' });
  await api(request, '/api/tasks/comment', { id: child.id, text: 'первый комментарий' });
  expect((await api(request, `/api/tasks/brief?id=${child.id}`)).brief).toBe('Цель: проверить бриф');
  expect((await mcp(request, 'voicelist_show_brief', { id: child.id })).screens).toBe(1);
  await expect(page.locator('#task-page')).toHaveClass(/open/);
  await expect(page.locator('#task-brief-text')).toHaveText('Цель: проверить бриф');
  await expect(page.locator('#task-comment-list')).toContainText('первый комментарий');
  // A change to the shown task reaches the open card without another «show».
  await api(request, '/api/tasks/brief', { id: child.id, text: 'дописано', mode: 'append' });
  await expect(page.locator('#task-brief-text')).toContainText('дописано');
  await page.screenshot({ path: 'test-results/show-brief.png' });

  const found = await api(request, `/api/tasks/find?parentId=${made.id}`);
  expect(found.tasks.map(task => task.id)).toEqual([child.id]);
  expect((await request.get('/api/tasks/brief?id=nope')).status()).toBe(404);
  // The person switches to the agent's app: the page is hidden while the «show» is sent.
  const visibility = (state) => page.evaluate((value) => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => value });
    document.dispatchEvent(new Event('visibilitychange'));
  }, state);
  await visibility('hidden');
  await expect.poll(async () => (await api(request, '/api/tasks/show', { filter: 'all' })).screens).toBe(0);
  await api(request, '/api/tasks/show', { parentId: made.id });
  await visibility('visible');
  await expect(page.locator('.search-summary')).toContainText(`в «${mark}» · 1`);
  await mcp(request, 'voicelist_delete_task', { id: made.id });
});
