import { test, expect, devices } from '@playwright/test';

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

// The phone's ways of putting a page away, as far as a desktop engine can stage them.
test('a phone page catches up the moment it becomes active', async ({ browser, request, baseURL }) => {
  const context = await browser.newContext({ ...devices['iPhone 13'], defaultBrowserType: undefined, baseURL });
  const mark = `Телефон ${Date.now()}`;
  const made = await mcp(request, 'voicelist_add_root_task', { title: mark });
  await mcp(request, 'voicelist_add_child_task', { parentId: made.id, title: `${mark} шаг` });
  const show = () => api(request, '/api/tasks/show', { parentId: made.id });
  const caption = (page) => expect(page.locator('.search-summary')).toContainText(`в «${mark}» · 1`, { timeout: 4000 });
  const away = () => api(request, '/api/tasks/show', { filter: 'frontier' });

  let page = await context.newPage();
  await page.goto('/');
  await expect(page.locator('#frontier-tab-btn')).toHaveClass(/active/);
  // The browser is closed or the tab unloaded; the show comes; the page is opened again.
  await page.close();
  expect((await show()).screens).toBe(0);
  page = await context.newPage();
  await page.goto('/');
  await caption(page);

  // Asleep with a dead connection, and only «visible» on return.
  await away();
  await expect(page.locator('#frontier-tab-btn')).toHaveClass(/active/);
  await context.setOffline(true);
  const visibility = (state) => page.evaluate((value) => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => value });
    document.dispatchEvent(new Event('visibilitychange'));
  }, state);
  await visibility('hidden');
  await show();
  await context.setOffline(false);
  await visibility('visible');
  await caption(page);

  // Drawn once: a reload does not jump there again.
  await page.reload();
  await expect(page.locator('#frontier-tab-btn')).toHaveClass(/active/);
  await page.waitForTimeout(1000);
  await expect(page.locator('#frontier-tab-btn')).toHaveClass(/active/);
  await mcp(request, 'voicelist_delete_task', { id: made.id });
  await context.close();
});
