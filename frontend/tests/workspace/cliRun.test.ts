// Command-line Runs (origin `cli`) are continued from the command line, so no
// view tells the user to Resume them in the app.
import { render, screen } from '@testing-library/svelte';
import { describe, expect, it, vi } from 'vitest';
import type { Run, RunFailure, RunState } from '../../src/lib/api/types';
import RunHistory from '../../src/lib/components/workspace/RunHistory.svelte';
import RunStatus from '../../src/lib/components/workspace/RunStatus.svelte';
import SummaryView from '../../src/lib/components/workspace/SummaryView.svelte';
import { CLI_CONTINUE, CLI_RERUN, failureHint } from '../../src/lib/components/workspace/runDisplay';

function makeRun(state: RunState, overrides: Partial<Run> = {}): Run {
	return {
		run_id: 'run-1',
		document_id: 'doc-1',
		document_title: 'Report',
		state,
		requested_strategy: 'auto',
		selected_strategy: null,
		config: { model: 'm', provider: 'ollama', target_words: 300, strategy: 'auto', verify: true } as Run['config'],
		origin: 'web',
		created_at: '2026-09-23T10:00:00Z',
		updated_at: '2026-09-23T10:00:00Z',
		attempt: null,
		attempt_count: 1,
		failure: null,
		can_stop: false,
		can_resume: false,
		progress: null,
		...overrides
	};
}

const FAILURE: RunFailure = {
	code: 'provider_timeout',
	message: 'The model did not answer within 600 s.',
	stage: null,
	item: null,
	detail: null,
	hint: 'Resume, or raise the timeout for a new Run.'
} as RunFailure;

function renderStatus(run: Run) {
	render(RunStatus, { props: { run, progress: null, progressAt: 0 } });
}

function renderHistory(run: Run) {
	render(RunHistory, {
		props: {
			runs: [run],
			error: null,
			selectedRunId: null,
			activeRun: null,
			resumingRunId: null,
			onretry: vi.fn(),
			onopen: vi.fn(),
			onresume: vi.fn(),
			ondelete: vi.fn(async () => {}),
			onnew: vi.fn()
		}
	});
}

describe('failureHint', () => {
	it('keeps a web Run hint and replaces a Resume hint of a command-line Run', () => {
		expect(failureHint(makeRun('failed', { failure: FAILURE }))).toBe(FAILURE.hint);
		expect(failureHint(makeRun('failed', { failure: FAILURE, origin: 'cli' }))).toBe(CLI_CONTINUE);
		const other = { ...FAILURE, hint: 'Lower max output tokens.' };
		expect(failureHint(makeRun('failed', { failure: other, origin: 'cli' }))).toBe('Lower max output tokens.');
	});
});

describe('RunStatus for a command-line Run', () => {
	it('shows the command-line hint instead of Resume for a failure', () => {
		renderStatus(makeRun('failed', { failure: FAILURE, origin: 'cli' }));
		expect(screen.getByText(CLI_CONTINUE)).toBeInTheDocument();
		expect(screen.queryByText(/Resume/)).toBeNull();
	});

	it.each(['stopped', 'interrupted'] as const)('does not mention Resume when %s', (state) => {
		renderStatus(makeRun(state, { origin: 'cli' }));
		expect(screen.getByText((text) => text.includes(CLI_RERUN))).toBeInTheDocument();
		expect(screen.queryByText(/Resume/)).toBeNull();
	});

	it.each(['stopped', 'interrupted'] as const)('still offers Resume in the note of a %s web Run', (state) => {
		renderStatus(makeRun(state));
		expect(screen.getByText(/Resume continues/)).toBeInTheDocument();
	});
});

describe('SummaryView for a command-line Run', () => {
	it('says to continue an ended Run from the command line', () => {
		render(SummaryView, {
			props: {
				run: makeRun('failed', { origin: 'cli' }),
				summary: null,
				loading: false,
				error: null,
				onretry: vi.fn(),
				onshow: vi.fn(),
				showOnSelect: false
			}
		});
		expect(
			screen.getByText(`This command-line Run ended before the summary was written. ${CLI_RERUN}`)
		).toBeInTheDocument();
		expect(screen.queryByText(/Resume/)).toBeNull();
	});
});

describe('RunHistory', () => {
	it('labels a command-line Run and offers no Resume for it', () => {
		renderHistory(makeRun('failed', { origin: 'cli' }));
		expect(screen.getByText('Command line')).toBeInTheDocument();
		expect(screen.queryByRole('button', { name: 'Resume' })).toBeNull();
	});

	it('offers Resume and no label for a web Run', () => {
		renderHistory(makeRun('failed'));
		expect(screen.queryByText('Command line')).toBeNull();
		expect(screen.getByRole('button', { name: 'Resume' })).toBeInTheDocument();
	});
});
