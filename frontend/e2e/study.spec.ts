import { expect, test, type Page } from '@playwright/test';
import type { StudyItem, StudySummary } from '../src/lib/api/types';
import { defaultRunConfig, makeDocument, makeRun, MockApi, type MockSeed } from './support/mockApi';
import { layoutOf } from './support/workspaceFixtures';

const DOC = 'doc-study';
const RUN = 'run-study';
const SOURCE = [
	'Chapter one tells how the harbor was built.',
	'Chapter two. The lighthouse was painted white in 1950.',
	'The keeper sleeps by day unless a storm is coming.'
].join('\n\n');
const range = (phrase: string) => ({ start: SOURCE.indexOf(phrase), end: SOURCE.indexOf(phrase) + phrase.length });
const KEY_SET = { key_set: true, message: 'A Claude API key is set.' };

function passage(phrase: string, page: number) {
	return { quote: phrase, ...range(phrase), page_start: page, page_end: page };
}

function item(n: number, text: string, overrides: Partial<StudyItem> = {}): StudyItem {
	return { n, text, cells: [], mark: null, passages: [], ...overrides };
}

const WHITE = passage('The lighthouse was painted white in 1950.', 2);
const KEEPER = passage('The keeper sleeps by day unless a storm is coming.', 3);

const STUDY: StudySummary = {
	available: true,
	title: 'Chapter two',
	level: 'balanced',
	checked: true,
	page_start: 2,
	page_end: 3,
	unread_pages: [4],
	pictured_pages: [2, 3],
	reading_words: 900,
	word_count: 40,
	blocks: [
		{ kind: 'heading', level: 2, items: [item(1, 'The lighthouse')], header: [], entries: [] },
		{
			kind: 'paragraph',
			level: 0,
			items: [item(2, 'It was painted **white** in 1950.', { passages: [WHITE] })],
			header: [],
			entries: []
		},
		{
			kind: 'list',
			level: 0,
			items: [],
			header: [],
			entries: [
				{
					depth: 0,
					marker: '-',
					items: [
						item(3, 'The keeper sleeps by day.', {
							passages: [KEEPER, WHITE],
							mark: { label: 'lost_condition', reading_says: 'unless a storm is coming' }
						})
					]
				}
			]
		},
		{
			kind: 'table',
			level: 0,
			header: ['Year', 'Event'],
			items: [item(4, '1950 Painted', { cells: ['1950', 'Painted'], passages: [WHITE] })],
			entries: []
		}
	],
	removed: [{ text: 'It was painted green.', mark: { label: 'wrong', reading_says: 'It was painted white.' }, correction: 'It was painted **white**.' }],
	models: ['claude-sonnet-5-6'],
	cost_usd: 0.24
};

function seed(overrides: MockSeed = {}): MockSeed {
	return {
		documents: [makeDocument({ document_id: DOC, title: 'Harbors', char_count: SOURCE.length, page_count: 4 })],
		sources: { [DOC]: SOURCE },
		pages: {
			[DOC]: [
				{ page: 1, ...range('Chapter one tells how the harbor was built.'), ocr: false, blank: false },
				{ page: 2, ...range('Chapter two. The lighthouse was painted white in 1950.'), ocr: false, blank: false },
				{ page: 3, ...range('The keeper sleeps by day unless a storm is coming.'), ocr: false, blank: false }
			]
		},
		anthropic: KEY_SET,
		outlines: {
			[DOC]: [
				{ title: 'Chapter one', level: 1, start: 0, end: 45, page_start: 1, page_end: 1, word_count: 9 },
				{ title: 'Chapter two', level: 1, start: 45, end: SOURCE.length, page_start: 2, page_end: 3, word_count: 900 }
			]
		},
		preflight: {
			ok: true,
			selected_strategy: 'study',
			context_window_tokens: null,
			context_window_source: null,
			provider: 'anthropic',
			token_counts_estimated: null,
			usable_input_capacity: null,
			document_tokens: null,
			estimated_leaf_count: null,
			estimated_model_calls: null,
			estimated_seconds: 90,
			model_installed: null,
			reading_words: 900,
			estimated_summary_words: 360,
			estimated_cost_usd: 0.03,
			estimated_cost_high_usd: 0.05,
			page_pictures: 2,
			errors: [],
			warnings: []
		},
		...overrides
	};
}

function studyRun() {
	return makeRun({
		run_id: RUN,
		document_id: DOC,
		document_title: 'Harbors',
		requested_strategy: 'study',
		selected_strategy: 'study',
		config: defaultRunConfig({ strategy: 'study', provider: 'anthropic', reading_title: 'Chapter two' })
	});
}

async function openSummary(page: Page, study: StudySummary = STUDY) {
	const mock = await MockApi.install(page, seed({ runs: [studyRun()], studies: { [RUN]: study } }));
	await page.goto(`/documents/${DOC}`);
	await expect(page.getByRole('article', { name: 'Study summary' })).toBeVisible();
	return mock;
}

test('a section is chosen, priced and sent', async ({ page }) => {
	const mock = await MockApi.install(page, seed());
	mock.on('POST', '/runs', () => {
		const run = { ...studyRun(), state: 'queued' as const };
		mock.runs = [run];
		return { status: 201, json: run };
	});
	await page.goto(`/documents/${DOC}`);

	await expect(page.getByRole('radio', { name: 'Study summary' })).toBeChecked();
	await expect(page.getByRole('radio', { name: 'The whole Document' })).toBeChecked();
	await page.getByRole('radio', { name: 'One section' }).check();
	const start = page.getByRole('button', { name: 'Write the summary' });
	await expect(start).toBeDisabled();
	await expect(page.locator('#study-reasons')).toHaveText('Choose a section.');

	await page.getByLabel('Section', { exact: true }).selectOption({ label: 'Chapter two (pp. 2–3, 900 words)' });
	await page.getByRole('radio', { name: 'Quality' }).check();
	await expect(page.getByTestId('study-cost')).toHaveText('$0.03 to $0.05');
	await expect(page.getByTestId('study-pictures')).toHaveText('2 pages');
	await expect(page.getByText('is sent to Anthropic')).toBeVisible();
	await start.click();

	await expect(page.getByTestId('run-attempt')).toBeVisible();
	const sent = mock.requests.find((request) => request.method === 'POST' && request.path === '/runs');
	expect((sent?.body as { config: unknown }).config).toEqual({
		strategy: 'study',
		provider: 'anthropic',
		study_level: 'quality',
		reading_start: 45,
		reading_end: SOURCE.length,
		reading_title: 'Chapter two'
	});
});

test('pages must exist before the summary can start', async ({ page }) => {
	await MockApi.install(page, seed());
	await page.goto(`/documents/${DOC}`);
	await page.getByRole('radio', { name: 'Some pages' }).check();
	await page.getByLabel('First page').fill('3');
	await page.getByLabel('Last page').fill('2');
	await expect(page.locator('#study-reasons')).toHaveText('Enter pages from 1 to 3, the first one first.');
	await page.getByLabel('First page').fill('2');
	await expect(page.getByRole('button', { name: 'Write the summary' })).toBeEnabled();
});

test('a Document with one section offers its pages instead', async ({ page }) => {
	const base = seed();
	base.outlines![DOC] = base.outlines![DOC].slice(0, 1);
	base.documents![0].char_count = 200_000;
	await MockApi.install(page, base);
	await page.goto(`/documents/${DOC}`);
	await expect(page.getByRole('radio', { name: 'Some pages' })).toBeChecked();
	await expect(page.getByRole('radio', { name: 'One section' })).toHaveCount(0);
});

test('without a key the prose form opens, and the study form says what is missing', async ({ page }) => {
	const mock = await MockApi.install(page, seed({ anthropic: { key_set: false, message: 'No key.' } }));
	await page.goto(`/documents/${DOC}`);
	await expect(page.getByRole('radio', { name: 'Prose summary' })).toBeChecked();
	await expect(page.getByLabel('Provider', { exact: true })).toBeVisible();

	mock.preflight = {
		...mock.preflight,
		ok: false,
		errors: [{ code: 'anthropic_key_missing', message: 'Set ANTHROPIC_API_KEY.', severity: 'error' }]
	};
	await page.getByRole('radio', { name: 'Study summary' }).check();
	await expect(page.locator('#study-reasons')).toHaveText('Set ANTHROPIC_API_KEY.');
	await expect(page.getByRole('button', { name: 'Write the summary' })).toBeDisabled();
});

test('a sentence opens its best passage, and a marked one says why', async ({ page }) => {
	await openSummary(page);
	await expect(page.getByRole('heading', { name: 'The lighthouse' })).toBeVisible();
	await expect(page.getByTestId('unread-pages')).toHaveText('Page 4 has no readable text, so the summary leaves it out.');
	await expect(page.getByRole('tab', { name: 'Tree' })).toHaveCount(0);
	await expect(page.locator('strong', { hasText: 'white' })).toBeVisible();

	await page.getByRole('button', { name: 'The keeper sleeps by day.' }).click();
	const panel = page.getByTestId('study-panel');
	await expect(panel).toContainText('This may say more than the reading does.');
	await expect(panel).toContainText('unless a storm is coming');
	await expect(panel.getByRole('button')).toHaveCount(2);

	if (layoutOf(page) === 'phone') await panel.getByRole('button').first().click();
	await expect(page.locator('mark').filter({ hasText: 'The keeper sleeps' })).toBeInViewport();
});

test('a table row opens its passage, and corrected sentences are listed', async ({ page }) => {
	await openSummary(page);
	await page.getByRole('cell', { name: 'Painted' }).click();
	await expect(page.getByTestId('study-panel')).toContainText('painted white in 1950');
	await page.getByRole('button', { name: '1950', exact: true }).press('Enter');
	await expect(page.getByTestId('study-panel')).toHaveCount(0);
	await page.getByText('1 sentence was corrected because the reading contradicts it').click();
	await expect(page.getByText('Now: It was painted white.')).toBeVisible();
	await expect(page.getByText('It was painted green.')).toBeVisible();
});

test('a tab switch keeps the open sentence, and Back returns to it', async ({ page }) => {
	const filler = Array.from({ length: 60 }, (_, n) => ({
		kind: 'paragraph' as const,
		level: 0,
		items: [item(100 + n, `Filler sentence ${n}.`)],
		header: [],
		entries: []
	}));
	const last = { ...STUDY.blocks[2], entries: [{ depth: 0, marker: '-', items: [item(500, 'The very last one.', { passages: [KEEPER], mark: { label: 'wrong' as const, reading_says: '' } })] }] };
	await openSummary(page, { ...STUDY, blocks: [...STUDY.blocks, ...filler, last] });
	const sentence = page.getByRole('button', { name: 'The very last one.' });
	await sentence.click();
	await expect(page.getByTestId('study-panel')).toBeInViewport();
	if (layoutOf(page) === 'phone') {
		await page.getByTestId('study-panel').getByTitle('Show this passage in the source text').click();
		await expect(page.getByRole('tab', { name: 'Source' })).toHaveAttribute('aria-selected', 'true');
		await page.goBack();
	} else {
		await page.getByRole('tab', { name: 'Status' }).click();
		await page.getByRole('tab', { name: 'Summary' }).click();
	}
	await expect(sentence).toBeInViewport();
	await expect(page.getByTestId('study-panel')).toBeVisible();
	// The hidden text of the marks must not make the page itself taller than the window.
	expect(await page.evaluate(() => document.documentElement.scrollHeight - window.innerHeight)).toBeLessThanOrEqual(1);
});

test('words in a table stay whole', async ({ page }) => {
	const words = ['Supportive', 'Unconditional', 'Reinforcement', 'Conditioning', 'Psychodynamic'];
	await openSummary(page, {
		...STUDY,
		blocks: [
			{ kind: 'table', level: 0, header: words, items: [item(1, words.join(' '), { cells: words })], entries: [] }
		]
	});
	const heights = await page.locator('td').evaluateAll((cells) => cells.map((cell) => cell.getBoundingClientRect().height));
	expect(Math.max(...heights)).toBeLessThan(70);
	await page.getByRole('button', { name: words[0] }).click();
	const right = await page.getByTestId('study-panel').evaluate((panel) => panel.getBoundingClientRect().right);
	expect(right).toBeLessThanOrEqual(page.viewportSize()!.width);
	expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
});

test('a look at the prose form keeps the choices of the study form', async ({ page }) => {
	await MockApi.install(page, seed());
	await page.goto(`/documents/${DOC}`);
	await page.getByRole('radio', { name: 'Quality' }).check();
	await page.getByRole('radio', { name: 'Prose summary' }).check();
	await expect(page.getByRole('button', { name: 'Write the summary' })).toBeHidden();
	await page.getByRole('radio', { name: 'Study summary' }).check();
	await expect(page.getByRole('radio', { name: 'Quality' })).toBeChecked();
});

test('an unchecked summary says so', async ({ page }) => {
	await openSummary(page, { ...STUDY, level: 'speed', checked: false, removed: [] });
	await expect(page.getByText('Nothing checked these sentences')).toBeVisible();
});
