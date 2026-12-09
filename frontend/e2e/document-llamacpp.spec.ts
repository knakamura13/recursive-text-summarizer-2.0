import { expect, test } from '@playwright/test';
import { makeDocument, MockApi } from './support/mockApi';
import { SMALL_SOURCE } from './support/workspaceFixtures';

const DOC = 'doc-llamacpp';
const MODEL = 'qwen4-35b-a3b-ud-q4-k-m';

function seed() {
	return {
		documents: [makeDocument({ document_id: DOC, title: 'Minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		llamacpp: {
			connected: true,
			message: `Connected to llama-server at http://127.0.0.1:8080. It serves ${MODEL} with a context of 32,768 tokens per request.`,
			host: 'http://127.0.0.1:8080',
			models: [MODEL],
			context_length: 32_768
		}
	};
}

test('choosing llama.cpp preselects the served model and starts a llamacpp Run', async ({ page }) => {
	const mock = await MockApi.install(page, seed());
	mock.on('POST', '/preflight', () => ({
		json: {
			ok: true,
			selected_strategy: 'direct',
			context_window_tokens: 32_768,
			context_window_source: 'model',
			provider: 'llamacpp',
			token_counts_estimated: false,
			usable_input_capacity: 27_000,
			document_tokens: 600,
			estimated_leaf_count: 1,
			estimated_model_calls: 2,
			model_installed: true,
			errors: [],
			warnings: []
		}
	}));

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('llamacpp');

	const model = page.getByLabel('Model', { exact: true });
	await expect(model).toHaveJSProperty('tagName', 'SELECT');
	await expect(model).toHaveValue(MODEL);
	await expect(page.getByText('per request on llama-server')).toBeVisible();
	await expect(page.getByText('(upper bound)')).toHaveCount(0);
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeEnabled();

	await page.getByRole('button', { name: 'Start Run' }).click();
	const [created] = mock.calls('POST', '/runs');
	expect(created.body).toMatchObject({
		config: { provider: 'llamacpp', model: MODEL, openrouter_upstream: '' }
	});
});

test('an unreachable llama-server blocks Start with its message', async ({ page }) => {
	const message = 'llama-server is not reachable at http://127.0.0.1:8080. Start llama-server, or check the llama-server address.';
	await MockApi.install(page, {
		...seed(),
		llamacpp: { connected: false, message, host: 'http://127.0.0.1:8080', models: [], context_length: null }
	});

	await page.goto(`/documents/${DOC}`);
	await page.getByLabel('Provider', { exact: true }).selectOption('llamacpp');

	await expect(page.locator('#start-reasons')).toContainText(message);
	await expect(page.getByRole('button', { name: 'Start Run' })).toBeDisabled();
});

test('Settings tests a typed llama-server address, saves it and makes its model the default', async ({ page }) => {
	const mock = await MockApi.install(page, seed());

	await page.goto('/settings');
	const address = page.getByLabel('llama-server address');
	await expect(address).toHaveValue('http://127.0.0.1:8080');
	await expect(page.getByText(`It serves ${MODEL}`)).toBeVisible();

	await address.fill('http://127.0.0.1:8090');
	await page
		.getByRole('region', { name: 'llama.cpp' })
		.getByRole('button', { name: 'Test connection' })
		.click();
	expect(mock.calls('GET', '/llamacpp/health').at(-1)?.query.get('host')).toBe('http://127.0.0.1:8090');

	await page.getByRole('region', { name: 'llama.cpp' }).getByRole('button', { name: 'Save address' }).click();
	await expect.poll(() => mock.settings.llamacpp_host).toBe('http://127.0.0.1:8090');
	expect(mock.settings.ollama_host).toBe('http://localhost:11434');

	await page.getByRole('button', { name: `Use as default: ${MODEL} on llama-server` }).click();
	await expect.poll(() => mock.settings.defaults.provider).toBe('llamacpp');
	expect(mock.settings.defaults.model).toBe(MODEL);
});

test('with no Ollama the form starts on the model llama-server serves and says why', async ({ page }) => {
	const mock = await MockApi.install(page, {
		...seed(),
		ollama: { connected: false, message: 'Ollama is not reachable at http://localhost:11434.', host: 'http://localhost:11434', version: null }
	});

	await page.goto(`/documents/${DOC}`);

	await expect(page.getByLabel('Provider', { exact: true })).toHaveValue('llamacpp');
	await expect(page.getByLabel('Model', { exact: true })).toHaveValue(MODEL);
	await expect(page.getByText('Ollama has no model to run, so this Run uses the model llama-server serves.')).toBeVisible();
	await expect(page.getByText('Could not list the installed models')).toHaveCount(0);
	// Health answers for an absent Ollama, so the model list is never asked for and never fails.
	expect(mock.calls('GET', '/ollama/models')).toHaveLength(0);

	// A choice of Ollama by the user stays, and its error shows once in the form.
	await page.getByLabel('Provider', { exact: true }).selectOption('ollama');
	await expect(page.getByLabel('Provider', { exact: true })).toHaveValue('ollama');
	await expect(page.getByText('Ollama has no model to run')).toHaveCount(0);
	await expect(page.locator('#start-reasons')).toContainText('Choose a model once Ollama is reachable.');
	await expect(page.getByText('Ollama is not reachable at http://localhost:11434.')).toHaveCount(1);

	await page.getByLabel('Provider', { exact: true }).selectOption('llamacpp');
	await expect(page.getByLabel('Model', { exact: true })).toHaveValue(MODEL);
	await expect(page.getByText('Ollama has no model to run')).toHaveCount(0);
});

test('a reachable Ollama with a model keeps the saved Ollama default', async ({ page }) => {
	await MockApi.install(page, seed());

	await page.goto(`/documents/${DOC}`);

	await expect(page.getByLabel('Provider', { exact: true })).toHaveValue('ollama');
	await expect(page.getByText('so this Run uses the model llama-server serves')).toHaveCount(0);
});
