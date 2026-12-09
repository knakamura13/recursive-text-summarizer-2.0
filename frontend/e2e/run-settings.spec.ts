import { expect, test, type Locator, type Page } from '@playwright/test';
import { apiError, defaultRunConfig, makeDocument, makeSettings, MockApi, type MockSeed } from './support/mockApi';
import { SMALL_SOURCE } from './support/workspaceFixtures';

// The run settings: the Start form on a Document and the Run defaults on Settings.

const DOC = 'doc-settings';

function setup(page: Page, seed: MockSeed = {}) {
	return MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		...seed
	});
}

/** Types one key at a time, the way a person does, so every keystroke renders the form. */
async function typeInto(page: Page, field: Locator, text: string) {
	await field.click();
	await field.press('ControlOrMeta+a');
	await field.press('Delete');
	await page.keyboard.type(text, { delay: 30 });
}

async function expectAdvancedStaysOpenWhileTyping(page: Page, scope: Locator) {
	const advanced = scope.locator('details.advanced');
	await scope.getByText('Advanced', { exact: true }).click();
	await expect(advanced).toHaveJSProperty('open', true);

	// Context window passes through values below its minimum (6, 65, …) before a valid one.
	const contextWindow = scope.getByLabel('Context window (tokens)');
	await typeInto(page, contextWindow, '65536');
	await expect(contextWindow).toHaveValue('65536');
	await expect(contextWindow).toBeFocused();
	await expect(advanced).toHaveJSProperty('open', true);

	const maxOutput = scope.getByLabel('Max output tokens');
	await typeInto(page, maxOutput, '2048');
	await expect(maxOutput).toHaveValue('2048');
	await expect(maxOutput).toBeFocused();
	await expect(advanced).toHaveJSProperty('open', true);
}

test('Advanced stays open and keeps focus while typing in the Start form (#218)', async ({ page }) => {
	await setup(page);
	await page.goto(`/documents/${DOC}`);
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeEnabled();

	await expectAdvancedStaysOpenWhileTyping(page, page.locator('form.start-form'));
});

test('Advanced stays open and keeps focus while typing in the Run defaults (#218)', async ({ page }) => {
	await setup(page);
	await page.goto('/settings');

	await expectAdvancedStaysOpenWhileTyping(page, page.getByRole('region', { name: 'Run defaults' }));
});

test('saving invalid defaults opens a closed Advanced and focuses the invalid field', async ({ page }) => {
	const mock = await setup(page);
	await page.goto('/settings');
	const defaults = page.getByRole('region', { name: 'Run defaults' });
	const advanced = defaults.locator('details.advanced');

	await defaults.getByText('Advanced', { exact: true }).click();
	await typeInto(page, defaults.getByLabel('Max output tokens'), '5');
	await defaults.getByText('Advanced', { exact: true }).click();
	await expect(advanced).toHaveJSProperty('open', false);

	// Saving reveals every error and moves focus to the first invalid field, inside Advanced.
	await defaults.getByRole('button', { name: 'Save defaults' }).click();
	await expect(advanced).toHaveJSProperty('open', true);
	await expect(defaults.getByLabel('Max output tokens')).toBeFocused();
	await expect(defaults.getByText('Enter a value from 128 to 131,072.')).toBeVisible();
	expect(mock.calls('PATCH', '/settings')).toHaveLength(0);
});

test('the Start form shows no errors before the user touches a field', async ({ page }) => {
	await setup(page, {
		models: [],
		llamacpp: { connected: true, message: 'Connected.', host: 'http://127.0.0.1:8080', models: [], context_length: 32_768 },
		settings: makeSettings({ defaults: defaultRunConfig({ model: '' }) })
	});
	await page.goto(`/documents/${DOC}`);

	const form = page.locator('form.start-form');
	await expect(page.locator('#start-reasons')).toContainText('No models are installed in Ollama.');
	await expect(form.locator('.field-error')).toHaveCount(0);
	await expect(form.locator('[aria-invalid="true"]')).toHaveCount(0);

	// A value is checked once the user leaves its field, not at every keystroke.
	const target = form.getByLabel('Target length (words)');
	await typeInto(page, target, '5');
	await expect(form.getByText('Enter a value from 25 to 5,000.')).toHaveCount(0);
	await target.press('Tab');
	await expect(form.getByText('Enter a value from 25 to 5,000.')).toBeVisible();
	await expect(target).toHaveAttribute('aria-invalid', 'true');
});

test('the reasons name the field to fix, and the field is above them', async ({ page }) => {
	await setup(page);
	await page.goto(`/documents/${DOC}`);
	const form = page.locator('form.start-form');

	await form.getByText('Advanced', { exact: true }).click();
	await typeInto(page, form.getByLabel('Max output tokens'), '5');
	await form.getByText('Advanced', { exact: true }).click();

	const reasons = page.locator('#start-reasons');
	await expect(reasons).toContainText('Fix this setting: Max output tokens in Advanced.');
	await expect(reasons).not.toContainText('marked below');

	// The named field is a button that opens Advanced and moves focus to the field.
	await reasons.getByRole('button', { name: 'Max output tokens' }).click();
	await expect(form.locator('details.advanced')).toHaveJSProperty('open', true);
	await expect(form.getByLabel('Max output tokens')).toBeFocused();
});

test('a context window above the server limit shows at its field and opens Advanced', async ({ page }) => {
	const mock = await setup(page);
	const message = '131,072 tokens is more than llama-server’s context of 65,536 tokens per request.';
	mock.on('POST', '/preflight', () => ({
		json: {
			...mock.preflight,
			ok: false,
			errors: [{ code: 'invalid_config', message, severity: 'error', field: 'context_window' }]
		}
	}));
	await page.goto(`/documents/${DOC}`);
	const form = page.locator('form.start-form');

	const contextWindow = form.getByLabel('Context window (tokens)');
	await expect(form.locator('details.advanced')).toHaveJSProperty('open', true);
	await expect(contextWindow).toHaveAttribute('aria-invalid', 'true');
	await expect(form.locator('#start-context_window-error')).toHaveText(message);
	// Said once, at the field; the reasons below Start name the field instead.
	await expect(page.getByText(message)).toHaveCount(1);
	await expect(page.locator('#start-reasons')).toContainText(
		'Fix this setting: Context window (tokens) in Advanced.'
	);
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
});

test('the OpenRouter key message appears once in the Start form, in the server’s words', async ({ page }) => {
	const message = 'OpenRouter needs an API key. Set OPENROUTER_API_KEY, then restart the server.';
	await setup(page, { openrouter: { key_set: false, message } });
	await page.goto(`/documents/${DOC}`);

	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');
	await expect(page.locator('#start-reasons')).toContainText(message);
	await expect(page.getByText(message)).toHaveCount(1);
	// The hint, the reason and the check all call it a model ID.
	await expect(page.getByText('An OpenRouter model ID, for example')).toBeVisible();
	await expect(page.locator('#start-reasons')).toContainText('Enter an OpenRouter model ID such as vendor/model.');
});

test('a Direct preflight does not count segments', async ({ page }) => {
	const mock = await setup(page);
	mock.preflight = { ...mock.preflight, selected_strategy: 'direct', estimated_leaf_count: 1, estimated_model_calls: 2 };
	await page.goto(`/documents/${DOC}`);

	const facts = page.locator('.facts');
	await expect(facts.getByText('Direct', { exact: true })).toBeVisible();
	await expect(facts.getByText('Segments')).toHaveCount(0);
	await expect(facts.getByText('Model calls')).toBeVisible();
});

test('every run setting has a short label and its own hint', async ({ page }) => {
	await setup(page);
	await page.goto(`/documents/${DOC}`);
	const form = page.locator('form.start-form');

	for (const [label, hint] of [
		['Model', 'A model installed in Ollama.'],
		['Target length (words)', 'The final summary aims for about this many words.'],
		['Verify summary sentences', 'Checks every summary sentence against the source'],
		['Keep numbers exactly', 'Numbers stay as the source writes them.'],
		['Keep names exactly', 'Multi-word names stay as the source writes them.'],
		['Summarize each section too', 'For a Document with headings']
	]) {
		const control = form.getByLabel(label, { exact: true });
		await expect(control).toHaveAccessibleDescription(new RegExp(`^${hint.replace(/[.()]/g, '\\$&')}`));
		// A checkbox takes the tooltip of its label.
		await expect(control.locator('xpath=ancestor-or-self::*[@title][1]')).toHaveAttribute('title', /.+/);
	}
	for (const label of await form.locator('.checkbox-field span').allTextContents()) {
		expect(label.trim().split(/\s+/).length).toBeLessThanOrEqual(5);
	}
});

test('Settings gives each server address its own hint and labels Test connection as shown', async ({ page }) => {
	await setup(page);
	await page.goto('/settings');

	const ollama = page.getByLabel('Ollama address');
	const llama = page.getByLabel('llama-server address');
	await expect(ollama).toHaveAccessibleDescription(/Ollama provider/);
	await expect(llama).toHaveAccessibleDescription(/llama\.cpp provider/);

	for (const region of ['Ollama', 'llama.cpp']) {
		const button = page.getByRole('region', { name: region, exact: true }).getByRole('button', { name: 'Test connection' });
		await expect(button).toHaveAccessibleName('Test connection');
		await expect(button).toHaveText('Test connection');
	}
	// A default-model button's name starts with its visible label.
	await expect(page.getByRole('button', { name: 'Use as default: qwen2.5:14b' })).toBeVisible();
	// The Run defaults sit below the addresses, so their hint points up, not to Settings.
	await expect(page.locator('#defaults-provider-hint')).toHaveText('Runs on the Ollama address above.');
});

test('starting a Run moves focus to the new Run’s status', async ({ page }) => {
	await setup(page);
	await page.goto(`/documents/${DOC}`);
	const start = page.getByRole('button', { name: 'Start Run' });
	await expect(start).toBeEnabled();
	await start.focus();
	await page.keyboard.press('Enter');

	await expect(page).toHaveURL(/[?&]run=run-/);
	const panel = page.getByRole('tabpanel', { name: 'Status' });
	await expect(panel).toBeFocused();
	await expect(panel.getByRole('region', { name: 'Run status' })).toBeVisible();
});

test('a rejected Start gives focus back to the Start button', async ({ page }) => {
	const mock = await setup(page);
	mock.on('POST', '/runs', () => apiError(503, 'ollama_unreachable', 'Ollama stopped answering.'));
	await page.goto(`/documents/${DOC}`);
	const start = page.getByRole('button', { name: 'Start Run' });
	await expect(start).toBeEnabled();
	await start.focus();
	await page.keyboard.press('Enter');

	await expect(page.getByRole('alert').filter({ hasText: 'Ollama stopped answering.' })).toBeVisible();
	await expect(start).toBeFocused();
});

test('an overlap above the typed segment size shows at Segment size and blocks Start', async ({ page }) => {
	await setup(page, { settings: makeSettings({ defaults: defaultRunConfig({ overlap_tokens: 256 }) }) });
	await page.goto(`/documents/${DOC}`);
	const form = page.locator('form.start-form');
	const start = page.getByRole('button', { name: 'Start Run' });
	await expect(start).toBeEnabled();

	await form.getByText('Advanced', { exact: true }).click();
	const segment = form.getByLabel('Segment size (tokens)');
	await typeInto(page, segment, '128');
	await segment.press('Tab');

	await expect(form.locator('#start-chunk_tokens-error')).toHaveText('Enter more than the segment overlap of 256 tokens.');
	await expect(page.locator('#start-reasons')).toContainText('Fix this setting: Segment size (tokens) in Advanced.');
	await expect(start).toBeDisabled();
});

test('an invalid setting the form does not show still blocks Start with a reason', async ({ page }) => {
	await setup(page, { settings: makeSettings({ defaults: defaultRunConfig({ safety_margin_fraction: 0.9 }) }) });
	await page.goto(`/documents/${DOC}`);

	await expect(page.locator('#start-reasons')).toContainText('Safety margin fraction: Enter a value from 0 to 0.5.');
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
});
