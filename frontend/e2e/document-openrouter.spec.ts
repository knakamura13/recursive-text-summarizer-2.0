import { expect, test } from '@playwright/test';
import { defaultRunConfig, makeDocument, makeSettings, MockApi } from './support/mockApi';
import { SMALL_SOURCE } from './support/workspaceFixtures';

const DOC = 'doc-openrouter';
const MODEL = 'meta-llama/llama-3.3-70b-instruct';

function seed() {
	return {
		documents: [makeDocument({ document_id: DOC, title: 'Minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE }
	};
}

test('choosing OpenRouter swaps the model list for a typed name and an upstream field', async ({ page }) => {
	const mock = await MockApi.install(page, seed());
	mock.on('POST', '/preflight', () => ({
		json: {
			ok: true,
			selected_strategy: 'direct',
			context_window_tokens: 131_072,
			context_window_source: 'model',
			provider: 'openrouter',
			token_counts_estimated: true,
			usable_input_capacity: 120_000,
			document_tokens: 600,
			estimated_leaf_count: 1,
			estimated_model_calls: 2,
			model_installed: null,
			errors: [],
			warnings: [
				{ code: 'token_counts_estimated', message: 'Token counts are an upper bound.', severity: 'warning' }
			]
		}
	}));

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');

	const model = page.getByLabel('Model', { exact: true });
	await expect(model).toHaveJSProperty('tagName', 'INPUT');
	await expect(model).toHaveValue('');
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
	await expect(page.locator('#start-reasons')).toContainText('vendor/model');

	await model.fill(MODEL);
	await page.getByLabel('Upstream provider (optional)').fill('deepinfra');

	await expect(page.getByText('listed by OpenRouter')).toBeVisible();
	await expect(page.getByText('(upper bound)')).toBeVisible();
	await expect(page.getByText('Token counts are an upper bound.')).toBeVisible();
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeEnabled();

	await page.getByRole('button', { name: 'Start Run' }).click();
	const [created] = mock.calls('POST', '/runs');
	expect(created.body).toMatchObject({
		config: { provider: 'openrouter', model: MODEL, openrouter_upstream: 'deepinfra' }
	});
	expect(JSON.stringify(created.body)).not.toMatch(/sk-or-/);
});

test('a server without a key says so and an invalid upstream blocks Start', async ({ page }) => {
	await MockApi.install(page, {
		...seed(),
		openrouter: { key_set: false, message: 'OpenRouter needs an API key.' }
	});

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');

	await expect(page.locator('#start-reasons')).toContainText('OpenRouter needs an API key.');

	await page.getByLabel('Model', { exact: true }).fill(MODEL);
	await page.getByLabel('Upstream provider (optional)').fill('two words');
	// The field shows its error once the user leaves it.
	await page.getByLabel('Upstream provider (optional)').press('Tab');
	await expect(page.getByText('Use a provider name such as deepinfra')).toBeVisible();
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
});

test('switching providers keeps what was typed for each one and drops the upstream for Ollama', async ({ page }) => {
	await MockApi.install(page, seed());

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');
	await page.getByLabel('Model', { exact: true }).fill(MODEL);
	await page.getByLabel('Upstream provider (optional)').fill('deepinfra');
	await page.getByLabel('Provider', { exact: true }).selectOption('ollama');

	await expect(page.getByLabel('Model', { exact: true })).toHaveJSProperty('tagName', 'SELECT');
	await expect(page.getByLabel('Upstream provider (optional)')).toHaveCount(0);

	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');
	await expect(page.getByLabel('Model', { exact: true })).toHaveValue(MODEL);
	await expect(page.getByLabel('Upstream provider (optional)')).toHaveValue('deepinfra');
});

test('a server without a key blocks Start with a reason and no duplicate', async ({ page }) => {
	await MockApi.install(page, {
		...seed(),
		openrouter: { key_set: false, message: 'OpenRouter needs an API key.' }
	});

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');
	await page.getByLabel('Model', { exact: true }).fill(MODEL);

	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
	await expect(page.locator('#start-reasons').getByText('OpenRouter needs an API key.')).toHaveCount(1);
});

test('the upper-bound label is separated from the token count', async ({ page }) => {
	const mock = await MockApi.install(page, seed());
	mock.on('POST', '/preflight', () => ({
		json: {
			ok: true,
			selected_strategy: 'direct',
			context_window_tokens: 131_072,
			context_window_source: 'model',
			provider: 'openrouter',
			token_counts_estimated: true,
			usable_input_capacity: 120_000,
			document_tokens: 600,
			estimated_leaf_count: 1,
			estimated_model_calls: 2,
			model_installed: null,
			errors: [],
			warnings: []
		}
	}));

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('openrouter');
	await page.getByLabel('Model', { exact: true }).fill(MODEL);

	await expect(page.locator('.facts')).toContainText('about 600 tokens (upper bound)');
});

test('Settings reports whether the server has a key and never asks for it', async ({ page }) => {
	await MockApi.install(page, {
		openrouter: { key_set: false, message: 'OpenRouter needs an API key.' }
	});

	await page.goto('/settings');

	await expect(page.getByRole('heading', { name: 'OpenRouter' })).toBeVisible();
	await expect(page.getByText('OpenRouter needs an API key.')).toBeVisible();
	await expect(page.getByLabel(/api key/i)).toHaveCount(0);
});

test('making an Ollama model the default selects Ollama when OpenRouter was the default', async ({ page }) => {
	const mock = await MockApi.install(page, {
		settings: makeSettings({
			defaults: defaultRunConfig({ provider: 'openrouter', model: MODEL, openrouter_upstream: 'deepinfra' })
		})
	});

	await page.goto('/settings');
	await page.getByRole('button', { name: 'Use as default: qwen2.5:14b' }).click();

	await expect.poll(() => mock.calls('PATCH', '/settings').length).toBe(1);
	const [patch] = mock.calls('PATCH', '/settings');
	expect(patch.body).toEqual({ defaults: { provider: 'ollama', model: 'qwen2.5:14b' } });
	await expect(page.getByText('Default', { exact: true })).toBeVisible();
});
