import { expect, test, type Page } from '@playwright/test';
import { makeDocument, makeProgress, makeRun, MockApi, type MockSeed } from './support/mockApi';
import { openTab, SMALL_SOURCE } from './support/workspaceFixtures';

const DOC = 'doc-times';
const minutesAgo = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString();

function setup(page: Page, seed: MockSeed = {}) {
	return MockApi.install(page, {
		documents: [makeDocument({ document_id: DOC, title: 'Harbour minutes', char_count: SMALL_SOURCE.length })],
		sources: { [DOC]: SMALL_SOURCE },
		...seed
	});
}

test('a resumed Run dates its Attempt by when it started and shows the time of all Attempts', async ({ page }) => {
	const resumed = makeRun({
		run_id: 'run-resumed',
		document_id: DOC,
		document_title: 'Harbour minutes',
		state: 'running',
		created_at: minutesAgo(23),
		attempt: {
			attempt_id: 'attempt-2',
			attempt_number: 2,
			state: 'running',
			started_at: minutesAgo(5),
			ended_at: null,
			failure: null
		},
		attempt_count: 2,
		progress: makeProgress({ attempt_number: 2, elapsed_seconds: 300, earlier_attempts_seconds: 336 })
	});
	await setup(page, { runs: [resumed] });
	await page.goto(`/documents/${DOC}?run=run-resumed&tab=status`);

	const status = page.getByRole('region', { name: 'Run status' });
	await expect(status.getByTestId('run-attempt')).toHaveText('Attempt 2, Hierarchical, started 5 min ago');
	await expect(status.getByText('This Attempt', { exact: true })).toBeVisible();
	await expect(status.getByTestId('run-total')).toHaveText(/^10 min 3\d s$/);
	await openTab(page, 'Runs');
	await expect(page.getByRole('region', { name: 'Runs' }).getByText('started 5 min ago')).toBeVisible();
});

test('a stopped Run shows where it stopped instead of an active stage', async ({ page }) => {
	const progress = makeProgress({
		stage: 'verifying',
		stages: makeProgress().stages.map((stage) =>
			stage.stage === 'verifying'
				? { ...stage, state: 'active', completed: 5, total: 54, detail: 'Assessing claims' }
				: stage.state === 'pending' || stage.state === 'active'
					? { ...stage, state: 'completed' }
					: stage
		)
	});
	const stopped = makeRun({
		run_id: 'run-stopped',
		document_id: DOC,
		document_title: 'Harbour minutes',
		state: 'stopped',
		progress
	});
	await setup(page, { runs: [stopped] });
	await page.goto(`/documents/${DOC}?run=run-stopped&tab=status`);

	const stages = page.getByRole('list', { name: 'Stages' });
	const verifying = stages.getByRole('listitem').filter({ hasText: 'Verifying' });
	await expect(verifying).toContainText('stopped here');
	await expect(stages).not.toContainText('(active)');
	await expect(page.getByTestId('run-strip')).toContainText('ended 1 min ago');
});

test('preflight shows a time estimate when earlier Runs measured the model', async ({ page }) => {
	const mock = await setup(page);
	mock.preflight = { ...mock.preflight, estimated_seconds: 540 };
	await page.goto(`/documents/${DOC}`);

	await expect(page.getByTestId('preflight-time')).toHaveText('about 9 min');
});
