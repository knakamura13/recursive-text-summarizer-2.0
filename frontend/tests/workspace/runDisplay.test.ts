import { describe, expect, it } from 'vitest';
import type { Run, RunConfig, RunProgress } from '../../src/lib/api/types';
import {
	activeStageBar,
	attemptLine,
	describeConfig,
	evidenceLabel,
	failureWhere,
	liveElapsed,
	liveEta,
	reaskNote,
	runAnnouncement,
	runTimeLabel,
	stageRows,
	totalSeconds
} from '../../src/lib/components/workspace/runDisplay';

function progress(overrides: Partial<RunProgress> = {}): RunProgress {
	return {
		cursor: 1,
		attempt_number: 1,
		started_at: null,
		elapsed_seconds: 30,
		stage: 'summarizing',
		stages: [
			{ stage: 'preparing', state: 'completed', completed: null, total: null, detail: 'hierarchical' },
			{ stage: 'segmenting', state: 'completed', completed: null, total: null, detail: null },
			{ stage: 'summarizing', state: 'active', completed: 12, total: 40, detail: null }
		],
		leaves: { done: 12, total: 40, reused: 3, failed: 1 },
		merges: { done: 0, total: null, reused: 0, failed: 0 },
		merge_levels: [],
		claims: { done: 0, total: null, reused: 0, failed: 0 },
		current_items: [],
		eta_seconds: 90,
		eta_basis: null,
		...overrides
	};
}

describe('live elapsed and ETA', () => {
	it('ticks elapsed forward from the snapshot while the Run is live', () => {
		expect(liveElapsed(30, 1_000, 6_500, true)).toBe(35.5);
		expect(liveElapsed(30, 1_000, 6_500, false)).toBe(30);
		expect(liveElapsed(null, 1_000, 6_500, true)).toBeNull();
	});

	it('counts the ETA down and never below zero', () => {
		expect(liveEta(90, 0, 30_000, true)).toBe(60);
		expect(liveEta(10, 0, 30_000, true)).toBe(0);
		expect(liveEta(90, 0, 30_000, false)).toBe(90);
		expect(liveEta(null, 0, 30_000, true)).toBeNull();
	});

	it('ignores a clock reading taken before the snapshot arrived', () => {
		expect(liveElapsed(30, 5_000, 4_000, true)).toBe(30);
		expect(liveEta(90, 5_000, 4_000, true)).toBe(90);
	});
});

describe('stageRows', () => {
	it('lists every stage in pipeline order with counts and details', () => {
		const rows = stageRows(progress());
		expect(rows.map((row) => row.stage)).toEqual([
			'preparing',
			'segmenting',
			'summarizing',
			'merging',
			'writing',
			'verifying',
			'publishing'
		]);
		expect(rows[0].notes[0]).toBe('Strategy: Hierarchical (segments, then merges)');
		expect(rows[2]).toMatchObject({ state: 'active', counts: '12 of 40 segments' });
		expect(rows[2].notes).toEqual(['3 reused from earlier work', '1 failed']);
		expect(rows[3].state).toBe('pending');
	});

	it('shows merge progress per level and verification progress in claims', () => {
		const rows = stageRows(
			progress({
				stage: 'verifying',
				merges: { done: 11, total: 11, reused: 0, failed: 0 },
				merge_levels: [
					{ level: 1, done: 9, total: 9 },
					{ level: 2, done: 2, total: 2 }
				],
				claims: { done: 5, total: 18, reused: 0, failed: 0 },
				stages: [{ stage: 'verifying', state: 'active', completed: 5, total: 18, detail: 'Repair pass 1' }]
			})
		);
		expect(rows[3].counts).toBe('11 of 11 merges');
		expect(rows[3].notes).toEqual(['Level 1: 9 of 9', 'Level 2: 2 of 2']);
		expect(rows[5]).toMatchObject({ counts: '5 of 18 claims checked', notes: ['Repair pass 1'] });
	});

	it('shows the stage a stopped Attempt ended in as stopped there, not active', () => {
		const stopped = progress({
			stage: 'verifying',
			stages: [{ stage: 'verifying', state: 'active', completed: 5, total: 18, detail: null }]
		});
		const verifying = stageRows(stopped, 'stopped')[5];
		expect(verifying).toMatchObject({ state: 'ended', stateText: 'stopped here' });
		expect(stageRows(stopped, 'failed')[5].stateText).toBe('failed here');
		expect(stageRows(stopped, 'running')[5]).toMatchObject({ state: 'active', stateText: 'active' });
		expect(stageRows(stopped, 'completed')[6]).toMatchObject({ state: 'skipped', stateText: 'skipped' });
	});

	it('counts segments, never items', () => {
		const rows = stageRows(
			progress({
				stages: [
					{ stage: 'segmenting', state: 'completed', completed: 40, total: 40, detail: null },
					{ stage: 'writing', state: 'active', completed: 1, total: 1, detail: null }
				]
			})
		);
		expect(rows[1].counts).toBe('40 of 40 segments');
		expect(rows[4].counts).toBeNull();
	});

	it('shows all stages pending before the first snapshot', () => {
		expect(stageRows(null).every((row) => row.state === 'pending' && row.counts === null)).toBe(true);
	});
});

describe('activeStageBar', () => {
	it('fills for counted stages and is indeterminate otherwise', () => {
		expect(activeStageBar(progress())).toEqual({ label: 'Summarizing', value: 12, max: 40 });
		expect(
			activeStageBar(
				progress({ stage: 'writing', stages: [{ stage: 'writing', state: 'active', completed: null, total: null, detail: null }] })
			)
		).toEqual({ label: 'Writing', value: 0, max: null });
		expect(activeStageBar(progress({ stage: null }))).toBeNull();
	});
});

describe('reaskNote', () => {
	it('notes re-asks after invalid output but not first tries', () => {
		const item = { kind: 'leaf', work_id: 'L0N0003', label: 'Segment 3', started_at: null };
		expect(reaskNote({ ...item, attempt: 2 })).toBe('Re-asked after invalid output (try 2 of 3)');
		expect(reaskNote({ ...item, attempt: 1 })).toBeNull();
		expect(reaskNote({ ...item, attempt: null })).toBeNull();
	});
});

describe('evidenceLabel', () => {
	it('names passages the way a reader would, with pages when known', () => {
		expect(evidenceLabel('S000012', 40, 41)).toBe('Segment 12, pp. 40–41');
		expect(evidenceLabel('S000003', null, null)).toBe('Segment 3');
		expect(evidenceLabel('D000001', null, null)).toBe('Whole Document');
		expect(evidenceLabel('custom-id', 2, 2)).toBe('custom-id, p. 2');
	});

	it("prefers the server's segment label, which names a verification passage by its leaf segment", () => {
		expect(evidenceLabel('S000003', null, null, 'Segment 2')).toBe('Segment 2');
		expect(evidenceLabel('S000003', 4, 4, 'Segment 2')).toBe('Segment 2, p. 4');
		expect(evidenceLabel('S000003', null, null, null)).toBe('Segment 3');
	});
});

describe('describeConfig', () => {
	it('names the provider with the model', () => {
		const config = {
			provider: 'llamacpp',
			model: 'qwen4-35b-a3b-ud-q3-k-xl',
			target_words: 300,
			strategy: 'auto',
			verify: true
		} as RunConfig;
		expect(describeConfig(config)).toBe('qwen4-35b-a3b-ud-q3-k-xl on llama.cpp, 300 words, Automatic strategy, verified');
		expect(describeConfig({ ...config, strategy: 'direct', verify: false })).toMatch(/, Direct strategy, not verified$/);
		expect(describeConfig({ ...config, provider: 'ollama', model: 'gemma3:4b' })).toMatch(/^gemma3:4b on Ollama, /);
	});
});

function run(overrides: Partial<Run> = {}): Run {
	return {
		run_id: 'r1',
		document_id: 'd1',
		document_title: 'Bridge Report',
		state: 'running',
		requested_strategy: 'auto',
		selected_strategy: 'direct',
		config: { provider: 'ollama', model: 'm', target_words: 300, strategy: 'auto', verify: true } as RunConfig,
		origin: 'web',
		created_at: '2026-12-08T01:00:00Z',
		updated_at: '2026-12-08T01:59:00Z',
		attempt: {
			attempt_id: 'a2',
			attempt_number: 2,
			state: 'running',
			started_at: '2026-12-08T01:50:00Z',
			ended_at: null,
			failure: null
		},
		attempt_count: 2,
		failure: null,
		can_stop: true,
		can_resume: false,
		progress: null,
		...overrides
	} as Run;
}

describe('Run times', () => {
	const now = Date.parse('2026-12-08T02:00:00Z');

	it('dates a live Run by its current Attempt, not by when the Run was created', () => {
		expect(runTimeLabel(run(), now)).toBe('started 10 min ago');
		expect(attemptLine(run(), now)).toBe('Attempt 2, Direct, started 10 min ago');
	});

	it('dates a finished Run by when its last Attempt ended', () => {
		const ended = run({
			state: 'stopped',
			attempt: { ...run().attempt!, state: 'stopped', ended_at: '2026-12-08T01:55:00Z' }
		});
		expect(runTimeLabel(ended, now)).toBe('ended 5 min ago');
		expect(runTimeLabel(run({ attempt: null }), now)).toBe('created 1 h ago');
	});

	it('adds the earlier Attempts to the total time', () => {
		expect(totalSeconds(progress({ earlier_attempts_seconds: 336 }), 600)).toBe(936);
		expect(totalSeconds(progress({ earlier_attempts_seconds: 0 }), 600)).toBeNull();
		expect(totalSeconds(progress(), 600)).toBeNull();
		expect(totalSeconds(null, 600)).toBeNull();
	});
});

describe('announcements and failure text', () => {
	it('announces a Run state change in words', () => {
		expect(runAnnouncement('running', 'Bridge Report')).toBe('Run in progress on Bridge Report');
		expect(runAnnouncement('queued', 'Bridge Report')).toBe('Run waiting to start on Bridge Report');
		expect(runAnnouncement('stopping', 'Bridge Report')).toBe('Stopping the Run on Bridge Report');
	});

	it('says where an Attempt failed without a middle dot', () => {
		expect(failureWhere('Summarizing', 'Segment 3')).toBe('In the Summarizing stage, on Segment 3.');
		expect(failureWhere('Verifying', null)).toBe('In the Verifying stage.');
		expect(failureWhere(null, null)).toBeNull();
	});
});
