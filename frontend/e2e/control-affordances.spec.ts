// Every control on the main screens says what it does and answers the pointer:
// a tooltip, a pointer cursor, a hover look, a pressed look, a transition
// between them, and a hover fill that stays 8 px clear of the content around it.
import { expect, test, type Page } from '@playwright/test';
import { makeDocument, makeRun, MockApi } from './support/mockApi';
import { availableSummary, nodeDetail, rangeOf, SMALL_SOURCE, treeNode } from './support/workspaceFixtures';

const DOC = 'doc-controls';
const RUN = 'run-controls';

const CONTROLS =
	'button, a[href], summary, select, [role="tab"], [role="treeitem"], [role="button"], label.checkbox-field, label.button';
/** The current tab, page or row already looks chosen, so it shows no hover. */
const CURRENT = '[aria-current], [aria-selected="true"], [aria-pressed="true"], .selected';
/** The least space, in px, between a hover fill and the nearest content. */
const CLEARANCE = 8;

interface Look {
	name: string;
	title: string | null;
	cursor: string;
	transition: number;
	current: boolean;
	inline: boolean;
	background: string;
	signature: string;
	inset: number;
	outside: number;
	/** The text nearest to the control's box, for the failure message. */
	nearest: string;
}

/** Reads how a control looks now, and how far its box is from text inside and outside it. */
async function lookOf(page: Page, index: number): Promise<Look | null> {
	return page.evaluate(
		([current, position]) => {
			const element = document.querySelector<HTMLElement>(`[data-control="${position}"]`);
			if (!element) return null;
			const read = (item: Element) => {
				const style = getComputedStyle(item);
				return [
					style.backgroundColor,
					style.color,
					style.borderTopColor,
					style.borderBottomColor,
					style.textDecorationColor,
					style.boxShadow,
					style.opacity,
					style.transform
				].join('|');
			};
			const style = getComputedStyle(element);
			const box = element.getBoundingClientRect();
			let inset = Infinity;
			let outside = Infinity;
			let nearest = '';
			const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
			for (let node = walker.nextNode(); node; node = walker.nextNode()) {
				const parent = node.parentElement;
				if (!node.textContent?.trim() || !parent || parent.closest('.visually-hidden')) continue;
				// Leaves out text that is not drawn, such as the body of a closed <details>.
				if (!parent.checkVisibility({ visibilityProperty: true })) continue;
				const range = document.createRange();
				range.selectNodeContents(node);
				for (const rect of range.getClientRects()) {
					if (rect.width === 0 || rect.height === 0) continue;
					if (element.contains(node)) {
						inset = Math.min(inset, rect.left - box.left, box.right - rect.right, rect.top - box.top, box.bottom - rect.bottom);
					} else {
						const dx = Math.max(box.left - rect.right, rect.left - box.right, 0);
						const dy = Math.max(box.top - rect.bottom, rect.top - box.bottom, 0);
						if (Math.hypot(dx, dy) < outside) {
							outside = Math.hypot(dx, dy);
							nearest = node.textContent.trim().slice(0, 30);
						}
					}
				}
			}
			return {
				name: `<${element.tagName.toLowerCase()}> ${(element.getAttribute('aria-label') ?? element.textContent ?? '').replace(/\s+/g, ' ').trim().slice(0, 40)}`,
				title: element.getAttribute('title') ?? element.closest('label')?.getAttribute('title') ?? null,
				cursor: style.cursor,
				transition: Math.max(
					...[element, ...element.querySelectorAll('*')].flatMap((item) =>
						getComputedStyle(item).transitionDuration.split(',').map((part) => parseFloat(part))
					)
				),
				current: element.matches(current),
				inline: style.display === 'inline',
				background: style.backgroundColor,
				signature: [element, ...element.querySelectorAll('*')].map(read).join('#'),
				inset,
				outside,
				nearest
			};
		},
		[CURRENT, index] as const
	);
}

/**
 * Numbers the enabled, drawn controls inside `scope` with data-control, so the
 * test hovers and measures the same element; returns how many there are.
 */
async function markControls(page: Page, scope: string): Promise<number> {
	return page.evaluate(
		([selector, root]) => {
			let count = 0;
			for (const element of document.querySelector(root)?.querySelectorAll<HTMLElement>(selector) ?? []) {
				if (element.matches(':disabled, .skip-link') || element.getClientRects().length === 0) continue;
				if (!element.checkVisibility({ visibilityProperty: true })) continue;
				element.dataset.control = String(count);
				count += 1;
			}
			return count;
		},
		[CONTROLS, scope] as const
	);
}

/**
 * Waits for a control to look different from `before`; null when it never does.
 * Browsers apply :hover and :active a frame after the mouse event.
 */
async function nextLook(page: Page, index: number, before: Look): Promise<Look | null> {
	for (let attempt = 0; attempt < 20; attempt += 1) {
		const look = await lookOf(page, index);
		if (look && look.signature !== before.signature) return look;
		await page.waitForTimeout(50);
	}
	return null;
}

/** Checks every visible control inside `scope` and returns what breaks the rules. */
async function problemsOn(page: Page, scope = 'body'): Promise<string[]> {
	const problems: string[] = [];
	// Keep clicks from doing anything, so a press can be released in place.
	await page.evaluate(() =>
		window.addEventListener(
			'click',
			(event) => {
				event.preventDefault();
				event.stopImmediatePropagation();
			},
			true
		)
	);
	const count = await markControls(page, scope);
	expect(count).toBeGreaterThan(0);
	for (let index = 0; index < count; index += 1) {
		await page.mouse.move(0, 0);
		const control = page.locator(`[data-control="${index}"]`);
		await control.scrollIntoViewIfNeeded();
		const rest = await lookOf(page, index);
		if (!rest) continue;
		if (!rest.title) problems.push(`${rest.name}: no tooltip`);
		if (rest.cursor !== 'pointer') problems.push(`${rest.name}: cursor is ${rest.cursor}`);
		if (rest.transition <= 0) problems.push(`${rest.name}: no transition`);

		await control.hover();
		let hovered = rest;
		if (!rest.current) {
			const look = await nextLook(page, index, rest);
			if (look) hovered = look;
			else problems.push(`${rest.name}: looks the same on hover`);
		}
		// A fill that appears on hover must not crowd its own text or its neighbours.
		if (hovered.background !== rest.background && !hovered.inline) {
			if (hovered.inset < CLEARANCE - 0.5) problems.push(`${rest.name}: text is ${hovered.inset.toFixed(1)} px from its hover fill edge`);
			if (hovered.outside < CLEARANCE - 0.5) problems.push(`${rest.name}: hover fill is ${hovered.outside.toFixed(1)} px from “${hovered.nearest}”`);
		}

		// A native select opens its menu on mouse down, so it is not held here.
		if (await control.evaluate((element) => element.tagName === 'SELECT')) continue;
		await page.mouse.down();
		if (!(await nextLook(page, index, hovered))) problems.push(`${rest.name}: looks the same while pressed`);
		await page.mouse.up();
	}
	return problems;
}

test.beforeEach(async ({ page }) => {
	test.skip((page.viewportSize()?.width ?? 1280) < 1024, 'Hover is a desktop pointer behaviour.');
	const run = makeRun({ run_id: RUN, document_id: DOC, document_title: 'Harbour minutes', state: 'completed' });
	const leaf = treeNode({ node_id: 'L0N0001', label: 'Segment 1' });
	const evidence = ['dredging budget', 'northern channel'].map((phrase) => ({
		segment_id: 'D000001',
		quote: phrase,
		quote_found: true,
		...rangeOf(phrase),
		page_start: null,
		page_end: null
	}));
	await MockApi.install(page, {
		documents: [
			makeDocument({ document_id: DOC, title: 'Harbour minutes', char_count: SMALL_SOURCE.length }),
			makeDocument({ document_id: 'doc-other', title: 'Budget report' })
		],
		sources: { [DOC]: SMALL_SOURCE },
		runs: [run],
		trees: { [RUN]: [leaf] },
		nodes: { [`${RUN}/L0N0001`]: nodeDetail(leaf) },
		summaries: {
			[RUN]: availableSummary({
				text: 'The commission planned channel work. A vote follows in March.',
				sentences: [
					{ index: 0, paragraph: 0, text: 'The commission planned channel work.', verdict: 'supported', evidence },
					{ index: 1, paragraph: 0, text: 'A vote follows in March.', verdict: 'supported', evidence: [] }
				]
			})
		}
	});
});

test('the Library: every control has a tooltip, a pointer, and hover and pressed looks', async ({ page }) => {
	await page.goto('/');
	await expect(page.getByRole('list', { name: 'Documents' })).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);
});

test('Settings: every control has a tooltip, a pointer, and hover and pressed looks', async ({ page }) => {
	await page.goto('/settings');
	await expect(page.getByRole('checkbox', { name: /Verify summary sentences/ })).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);
});

test('the Summary and its evidence: every control has a tooltip, a pointer, and hover and pressed looks', async ({ page }) => {
	await page.goto(`/documents/${DOC}?run=${RUN}&tab=summary`);
	await page.getByRole('button', { name: 'The commission planned channel work.' }).click();
	await expect(page.getByRole('button', { name: 'Show all 2 passages' })).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);
});

test('the Tree and node detail: every control has a tooltip, a pointer, and hover and pressed looks', async ({ page }) => {
	await page.goto(`/documents/${DOC}?run=${RUN}&tab=tree&node=L0N0001`);
	await expect(page.getByText('Summary of Segment 1.')).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);
});

test('the Run history and the Start a Run form: every control has a tooltip, a pointer, and hover and pressed looks', async ({
	page
}) => {
	await page.goto(`/documents/${DOC}?run=${RUN}&tab=runs`);
	await expect(page.getByRole('region', { name: 'Runs' })).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);

	await page.goto(`/documents/doc-other?tab=status`);
	await expect(page.getByRole('heading', { name: 'Start a Run' })).toBeVisible();
	expect(await problemsOn(page)).toEqual([]);
});

test('the Import and Paste dialogs: every control has a tooltip, a pointer, and hover and pressed looks', async ({ page }) => {
	await page.goto('/');
	await page.getByRole('button', { name: 'Import files' }).click();
	await expect(page.getByRole('dialog')).toBeVisible();
	expect(await problemsOn(page, 'dialog[open]')).toEqual([]);

	await page.goto('/');
	await page.getByRole('button', { name: 'Paste text' }).click();
	await expect(page.getByRole('dialog', { name: 'Paste text' })).toBeVisible();
	expect(await problemsOn(page, 'dialog[open]')).toEqual([]);
});
