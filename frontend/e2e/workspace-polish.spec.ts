// Walkthrough gaps in the Document workspace, its dialogs, and the Library (#221, #222).
import { expect, test } from '@playwright/test';
import { makeDocument, makeRun, MockApi } from './support/mockApi';
import { availableSummary, nodeDetail, rangeOf, SMALL_SOURCE, treeNode } from './support/workspaceFixtures';

const DOC = 'doc-polish';
const RUN = 'run-polish';

test('Escape closes node detail and returns to the tree', async ({ page }) => {
	test.skip((page.viewportSize()?.width ?? 1280) < 640, 'Phones show node detail in a sheet that Escape already closes.');
	const run = makeRun({ run_id: RUN, document_id: DOC, document_title: 'Field notes', state: 'completed' });
	const leaf = treeNode({ node_id: 'L0N0001', label: 'Segment 1' });
	await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Field notes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		runs: [run],
		trees: { [RUN]: [leaf] },
		nodes: { [`${RUN}/L0N0001`]: nodeDetail(leaf) }
	});

	await page.goto(`/documents/${DOC}?run=${RUN}&tab=tree`);
	const tree = page.getByRole('tree', { name: 'Summary tree' });
	await tree.getByRole('treeitem', { name: /Segment 1/ }).click();
	await expect(page).toHaveURL(/[?&]node=L0N0001/);
	await expect(page.getByRole('article').filter({ hasText: 'Summary of Segment 1.' })).toBeVisible();

	await page.keyboard.press('Escape');
	await expect(page).not.toHaveURL(/[?&]node=/);
	await expect(page.getByText('Summary of Segment 1.')).toHaveCount(0);
	await expect(tree).toBeFocused();
});

test('selecting a sentence highlights all of its source passages', async ({ page }) => {
	test.skip((page.viewportSize()?.width ?? 1280) < 640, 'Phones show the Source as its own tab.');
	const run = makeRun({ run_id: RUN, document_id: DOC, document_title: 'Harbour minutes', state: 'completed' });
	const phrases = ['dredging budget', 'northern channel', 'final vote'];
	const evidence = phrases.map((phrase) => ({
		segment_id: 'D000001',
		quote: phrase,
		quote_found: true,
		...rangeOf(phrase),
		page_start: null,
		page_end: null
	}));
	await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Harbour minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		runs: [run],
		summaries: {
			[RUN]: availableSummary({
				text: 'The commission planned channel work.',
				sentences: [{ index: 0, paragraph: 0, text: 'The commission planned channel work.', verdict: 'supported', evidence }]
			})
		}
	});

	await page.goto(`/documents/${DOC}?run=${RUN}&tab=summary`);
	await page.getByRole('button', { name: 'The commission planned channel work.' }).click();
	const marks = page.getByRole('region', { name: 'Document text' }).locator('mark');
	await expect(marks).toHaveText(phrases);
	await expect(page.getByTestId('source-focus')).toContainText('Evidence: 3 passages');

	// One evidence item still shows its own passage.
	await page.getByRole('article', { name: 'Summary' }).getByRole('button', { name: /northern channel/ }).click();
	await expect(marks).toHaveText(['northern channel']);
	await page.getByRole('button', { name: 'Show all 3 passages' }).click();
	await expect(marks).toHaveText(phrases);
});

test('the Export dialog focuses the selected format', async ({ page }) => {
	const run = makeRun({ run_id: RUN, document_id: DOC, document_title: 'Harbour minutes', state: 'completed' });
	const mock = await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Harbour minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		runs: [run],
		summaries: { [RUN]: availableSummary() }
	});
	mock.on('GET', '/runs/:id/export/:format', ({ params }) => ({
		body: `${params.format} export`,
		contentType: 'text/plain; charset=utf-8'
	}));

	await page.goto(`/documents/${DOC}?run=${RUN}&tab=summary`);
	await page.getByRole('button', { name: 'Export…' }).click();
	const dialog = page.getByRole('dialog', { name: 'Export the summary' });
	const markdown = dialog.getByRole('tab', { name: 'Markdown' });
	await expect(markdown).toHaveAttribute('aria-selected', 'true');
	await expect(markdown).toBeFocused();
	await expect(dialog).not.toContainText('page-cited');
});

test('deleting a Run names it, warns it cannot be undone, and keeps focus in the list', async ({ page }) => {
	const runs = ['2026-09-24T10:00:00Z', '2026-09-23T10:00:00Z', '2026-09-22T10:00:00Z'].map((created_at, index) =>
		makeRun({ run_id: `run-${index}`, document_id: DOC, document_title: 'History', state: 'completed', created_at })
	);
	await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'History', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		runs
	});

	await page.goto(`/documents/${DOC}?run=run-0&tab=runs`);
	const middle = page.locator('[data-run-id="run-1"]');
	await middle.getByRole('button', { name: /^Delete the Run from / }).click();
	const dialog = page.getByRole('dialog', { name: /^Delete the Run from Sep 2[23], 2026/ });
	await expect(dialog).toBeVisible();
	await expect(dialog).toContainText('This cannot be undone.');
	await expect(dialog).toContainText('llama3.1:8b');
	await dialog.getByRole('button', { name: 'Delete Run' }).click();
	await expect(dialog).toBeHidden();
	await expect(page.locator('[data-run-id="run-1"]')).toHaveCount(0);
	// Focus moves to the Run that took the deleted Run's place.
	await expect(page.locator('[data-run-id="run-2"]').getByRole('button', { name: 'Open' })).toBeFocused();
});

test('the Summary tab offers to start a Run instead of naming another tab', async ({ page }) => {
	await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Field notes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE }
	});

	await page.goto(`/documents/${DOC}?tab=summary`);
	const panel = page.getByRole('tabpanel');
	await expect(panel).toContainText('No summary yet');
	await expect(panel).not.toContainText('Status tab');
	await panel.getByRole('button', { name: 'Start a Run' }).click();
	await expect(page).toHaveURL(/[?&]tab=status/);
	await expect(page.getByRole('heading', { name: 'Start a Run' })).toBeVisible();
	await expect(page.getByRole('link', { name: 'Download original file' })).toHaveAttribute('download', '');
});

test('the Source steps to the previous and next page', async ({ page }) => {
	test.skip((page.viewportSize()?.width ?? 1280) < 640, 'The page controls are checked on the side pane.');
	const pageTexts = ['First page text.', 'Second page text.', 'Third page text.'].map((line) => `${line}\n`.repeat(80));
	const text = pageTexts.join('');
	let start = 0;
	const pages = pageTexts.map((pageText, index) => {
		const item = { page: index + 1, start, end: start + pageText.length, ocr: false, blank: false };
		start += pageText.length;
		return item;
	});
	const run = makeRun({ run_id: RUN, document_id: DOC, document_title: 'Paged', state: 'completed' });
	await MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Paged', char_count: text.length, page_count: 3 })],
		sources: { [DOC]: text },
		pages: { [DOC]: pages },
		runs: [run]
	});

	await page.goto(`/documents/${DOC}?run=${RUN}`);
	const source = page.getByRole('region', { name: 'Source text' });
	const previous = source.getByRole('button', { name: 'Previous page' });
	const next = source.getByRole('button', { name: 'Next page' });
	await expect(source).toContainText('p. 1 of 3');
	await expect(previous).toBeDisabled();
	await next.click();
	await expect(source).toContainText('p. 2 of 3');
	await next.click();
	await expect(source).toContainText('p. 3 of 3');
	await expect(next).toBeDisabled();
	await previous.click();
	await expect(source).toContainText('p. 2 of 3');
});

test('the Paste dialog starts empty again after Escape', async ({ page }) => {
	await MockApi.install(page, { documents: [] });

	await page.goto('/');
	await page.getByRole('button', { name: 'Paste text' }).first().click();
	const dialog = page.getByRole('dialog', { name: 'Paste text' });
	await dialog.getByRole('button', { name: 'Import text' }).click();
	await expect(dialog).toContainText('Paste or type the text to import.');
	await dialog.getByLabel('Title').fill('Draft title');
	await dialog.getByLabel('Text', { exact: true }).fill('Some draft text.');
	await page.keyboard.press('Escape');
	await expect(dialog).toBeHidden();

	await page.getByRole('button', { name: 'Paste text' }).first().click();
	await expect(dialog.getByLabel('Title')).toHaveValue('');
	await expect(dialog.getByLabel('Text', { exact: true })).toHaveValue('');
	await expect(dialog).not.toContainText('Paste or type the text to import.');
	await expect(dialog.getByRole('button', { name: 'Cancel' })).toBeVisible();
});

test('the Library sorts and filters Documents by name', async ({ page }) => {
	const documents = [
		makeDocument({ document_id: 'doc-b', title: 'Budget report', size_bytes: 500, created_at: '2026-12-01T10:00:00Z', updated_at: '2026-12-08T10:00:00Z' }),
		makeDocument({ document_id: 'doc-a', title: 'Annual review', size_bytes: 9_000, created_at: '2026-12-03T10:00:00Z', updated_at: '2026-12-07T10:00:00Z' }),
		makeDocument({ document_id: 'doc-c', title: 'Canal survey', size_bytes: 2_000, created_at: '2026-12-02T10:00:00Z', updated_at: '2026-12-06T10:00:00Z' })
	];
	await MockApi.install(page, { documents });

	await page.goto('/');
	const titles = page.getByRole('list', { name: 'Documents' }).locator('a.title');
	await expect(titles).toHaveText(['Budget report', 'Annual review', 'Canal survey']);
	const sort = page.getByRole('combobox', { name: 'Sort Documents' });
	await sort.selectOption({ label: 'Title (A to Z)' });
	await expect(titles).toHaveText(['Annual review', 'Budget report', 'Canal survey']);
	await sort.selectOption({ label: 'Largest first' });
	await expect(titles).toHaveText(['Annual review', 'Canal survey', 'Budget report']);
	await sort.selectOption({ label: 'Recently added' });
	await expect(titles).toHaveText(['Annual review', 'Canal survey', 'Budget report']);

	await page.getByRole('searchbox', { name: 'Filter Documents by name' }).fill('survey');
	await expect(titles).toHaveText(['Canal survey']);
});
