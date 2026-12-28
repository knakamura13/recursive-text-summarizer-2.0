// Pure helpers that turn a Run's progress snapshot into what the status panel shows.
import { formatCount, formatPages, formatRelativeTime, runStateLabel, stageLabel } from '$lib/format';
import { PROVIDER_LABEL } from '$lib/runConfig';
import { studyLevelLabel } from '$lib/study';
import type {
	CurrentItem,
	Run,
	RunConfig,
	RunProgress,
	RunState,
	StageName,
	StageProgress,
	StrategyName
} from '$lib/api/types';

/** Stage order of the pipeline, used when the server has not sent stage rows yet. */
export const STAGE_ORDER: readonly StageName[] = [
	'preparing',
	'segmenting',
	'summarizing',
	'merging',
	'writing',
	'verifying',
	'publishing'
];

/** The stages of a study Run, which writes and checks the summary in single requests. */
const STUDY_STAGES: readonly StageName[] = ['preparing', 'writing', 'verifying', 'publishing'];

/** The stages a Run of this configuration goes through. The Speed setting checks nothing. */
export function stagesOf(config: RunConfig): readonly StageName[] {
	if (config.strategy !== 'study') return STAGE_ORDER;
	return config.study_level === 'speed' ? STUDY_STAGES.filter((stage) => stage !== 'verifying') : STUDY_STAGES;
}

/** One model call plus up to two re-asks with the validation error (D12). */
export const MAX_ITEM_TRIES = 3;

/**
 * Seconds shown for a server value measured at `receivedAt`, counted forward on the local clock
 * while the Run is live so the timer ticks without refetching.
 */
export function liveElapsed(base: number | null, receivedAt: number, now: number, live: boolean): number | null {
	if (base === null) return null;
	return live ? base + Math.max(0, now - receivedAt) / 1000 : base;
}

/** Remaining seconds counted down from the server's estimate, never below zero. */
export function liveEta(eta: number | null, receivedAt: number, now: number, live: boolean): number | null {
	if (eta === null) return null;
	return live ? Math.max(0, eta - Math.max(0, now - receivedAt) / 1000) : eta;
}

/** Strategy names as UI text shows them. */
export const STRATEGY_LABEL: Record<StrategyName, string> = {
	auto: 'Automatic',
	direct: 'Direct',
	hierarchical: 'Hierarchical',
	study: 'Study summary'
};

export function strategyLabel(strategy: string): string {
	return STRATEGY_LABEL[strategy as StrategyName] ?? strategy;
}

/** A stage that was in progress when its Attempt stopped, failed or was interrupted is "ended". */
export type StageRowState = StageProgress['state'] | 'ended';

export interface StageRow {
	stage: StageName;
	label: string;
	state: StageRowState;
	/** The state as words for screen readers: "active", "stopped here". */
	stateText: string;
	/** "12 of 40 segments" style count, when the stage has one. */
	counts: string | null;
	/** Extra lines: stage detail, reused/failed counts, per-level merge progress. */
	notes: string[];
}

function countText(done: number, total: number | null, noun: string): string {
	return total === null ? `${formatCount(done)} ${noun}` : `${formatCount(done)} of ${formatCount(total)} ${noun}`;
}

const ENDED_TEXT: Partial<Record<RunState, string>> = {
	stopped: 'stopped here',
	failed: 'failed here',
	interrupted: 'interrupted here'
};

/**
 * Stepper rows with counts and details for every stage. With the Run's state, a finished Run
 * shows no stage as active: the stage its Attempt ended in reads "stopped here" (or failed,
 * interrupted), and a completed Run's stages that never ran read as skipped.
 */
export function stageRows(progress: RunProgress | null, runState?: RunState, stages = STAGE_ORDER): StageRow[] {
	const byStage = new Map((progress?.stages ?? []).map((row) => [row.stage, row]));
	return stages.map((stage) => {
		const row = byStage.get(stage);
		const state = row?.state ?? 'pending';
		const notes: string[] = [];
		let counts: string | null = null;
		const stageCount = (noun: string) =>
			row && row.completed !== null ? countText(row.completed, row.total, noun) : null;
		switch (stage) {
			case 'preparing':
				if (row?.detail === 'direct') notes.push('Strategy: Direct (one pass over the whole Document)');
				else if (row?.detail === 'hierarchical') notes.push('Strategy: Hierarchical (segments, then merges)');
				else if (row?.detail === 'study') notes.push('Claude reads the chosen text in one request');
				else if (row?.detail) notes.push(row.detail);
				break;
			case 'summarizing': {
				const leaves = progress?.leaves;
				counts = leaves ? countText(leaves.done, leaves.total, 'segments') : stageCount('segments');
				if (leaves && leaves.reused > 0) notes.push(`${formatCount(leaves.reused)} reused from earlier work`);
				if (leaves && leaves.failed > 0) notes.push(`${formatCount(leaves.failed)} failed`);
				if (row?.detail) notes.push(row.detail);
				break;
			}
			case 'merging': {
				const merges = progress?.merges;
				counts =
					merges && (merges.done > 0 || merges.total !== null)
						? countText(merges.done, merges.total, 'merges')
						: stageCount('merges');
				for (const level of progress?.merge_levels ?? []) {
					notes.push(`Level ${level.level}: ${formatCount(level.done)} of ${formatCount(level.total)}`);
				}
				if (merges && merges.reused > 0) notes.push(`${formatCount(merges.reused)} reused from earlier work`);
				if (row?.detail) notes.push(row.detail);
				break;
			}
			case 'verifying': {
				const claims = progress?.claims;
				counts =
					claims && (claims.done > 0 || claims.total !== null)
						? countText(claims.done, claims.total, 'claims checked')
						: stageCount('claims checked');
				if (row?.detail) notes.push(row.detail);
				break;
			}
			case 'segmenting':
				counts = stageCount('segments');
				if (row?.detail) notes.push(row.detail);
				break;
			default:
				// Writing and publishing have no count of their own.
				if (row?.detail) notes.push(row.detail);
		}
		let shown: StageRowState = state;
		if (runState === 'completed' && state === 'pending') shown = 'skipped';
		else if (runState && ENDED_TEXT[runState] && state === 'active') shown = 'ended';
		const stateText = shown === 'ended' ? (ENDED_TEXT[runState as RunState] ?? 'ended') : shown;
		return { stage, label: stageLabel(stage), state: shown, stateText, counts, notes };
	});
}

export interface StageBar {
	label: string;
	value: number;
	/** Null draws an indeterminate bar. */
	max: number | null;
}

/** Progress bar for the active stage: counted stages fill, the others are indeterminate. */
export function activeStageBar(progress: RunProgress | null): StageBar | null {
	if (progress === null || progress.stage === null) return null;
	const stage = progress.stage;
	const row = progress.stages.find((item) => item.stage === stage);
	const counter =
		stage === 'summarizing' ? progress.leaves : stage === 'merging' ? progress.merges : stage === 'verifying' ? progress.claims : null;
	const total = row?.total ?? counter?.total ?? null;
	const done = row?.completed ?? counter?.done ?? 0;
	const label = stageLabel(stage);
	if (total === null || total <= 0) return { label, value: 0, max: null };
	return { label, value: Math.min(done, total), max: total };
}

/** A note for items being re-asked after invalid output, or null for a first try. */
export function reaskNote(item: CurrentItem): string | null {
	if (item.attempt === null || item.attempt < 2) return null;
	return `Re-asked after invalid output (try ${item.attempt} of ${MAX_ITEM_TRIES})`;
}

/** One-line description of a Run configuration for the Runs list. */
export function describeConfig(config: RunConfig): string {
	if (config.strategy === 'study') {
		const reading = config.reading_title || 'the whole Document';
		return `Study summary of ${reading}, ${studyLevelLabel(config.study_level)} setting, by ${PROVIDER_LABEL.anthropic}`;
	}
	const provider = PROVIDER_LABEL[config.provider] ?? config.provider;
	const parts = [
		`${config.model || 'no model'} on ${provider}`,
		`${formatCount(config.target_words)} words`,
		`${strategyLabel(config.strategy)} strategy`,
		config.verify ? 'verified' : 'not verified'
	];
	return parts.join(', ');
}

function isLive(state: RunState): boolean {
	return state === 'queued' || state === 'running' || state === 'stopping';
}

/**
 * The one time a Run shows wherever it appears: when its current Attempt started while it is
 * live, when that Attempt ended once it is not, and its creation time before any Attempt.
 */
export function runTimeLabel(run: Run, now: number = Date.now()): string {
	const attempt = run.attempt;
	if (attempt?.ended_at && !isLive(run.state)) return `ended ${formatRelativeTime(attempt.ended_at, now)}`;
	if (attempt?.started_at) return `started ${formatRelativeTime(attempt.started_at, now)}`;
	return `created ${formatRelativeTime(run.created_at, now)}`;
}

/** "Attempt 2, Direct, started 5 min ago" for the status panel. */
export function attemptLine(run: Run, now: number = Date.now()): string {
	const number = run.attempt?.attempt_number ?? run.attempt_count;
	const strategy = run.selected_strategy ? `, ${strategyLabel(run.selected_strategy)}` : '';
	return `Attempt ${number}${strategy}, ${runTimeLabel(run, now)}`;
}

/** Seconds across every Attempt, or null when the Run has had only one. */
export function totalSeconds(progress: RunProgress | null, elapsed: number | null): number | null {
	if (progress === null || elapsed === null || !((progress.earlier_attempts_seconds ?? 0) > 0)) return null;
	return (progress.earlier_attempts_seconds ?? 0) + elapsed;
}

const ANNOUNCED: Partial<Record<RunState, string>> = {
	queued: 'Run waiting to start',
	running: 'Run in progress',
	stopping: 'Stopping the Run',
	completed: 'Run completed'
};

/** What the header's live region says when the active Run changes state. */
export function runAnnouncement(state: RunState, title: string): string {
	const phrase = ANNOUNCED[state] ?? `Run ${runStateLabel(state).toLowerCase()}`;
	return `${phrase} on ${title}`;
}

/** What to do after a command-line Run ends: the app does not Resume it. */
export const CLI_RERUN = 'Run the command again to start a new Run; with the same --cache-dir it reuses finished work.';
export const CLI_CONTINUE = `This Run was started from the command line. ${CLI_RERUN}`;

/** The failure's hint, except that a command-line Run is not told to Resume here. */
export function failureHint(run: Run): string | null {
	const hint = run.failure?.hint ?? null;
	return run.origin === 'cli' && hint !== null && /\bresume\b/i.test(hint) ? CLI_CONTINUE : hint;
}

/** Where a failed Attempt stopped: "In the Summarizing stage, on Segment 3." */
export function failureWhere(stage: string | null | undefined, item: string | null | undefined): string | null {
	if (stage && item) return `In the ${stage} stage, on ${item}.`;
	if (stage) return `In the ${stage} stage.`;
	if (item) return `On ${item}.`;
	return null;
}

/** "Segment 12" for S000012, "Whole Document" for the Direct strategy's D000001, as the server names them. */
export function segmentName(segmentId: string): string {
	const match = /^([DS])0*(\d+)$/.exec(segmentId);
	if (!match) return segmentId;
	return match[1] === 'D' ? 'Whole Document' : `Segment ${match[2]}`;
}

/**
 * "Segment 3, pp. 4–5" style label for an evidence reference. `segmentLabel` is the server's
 * name for the segment, which resolves verification passages to their leaf segment; the id is
 * only a fallback for data from older servers.
 */
export function evidenceLabel(
	segmentId: string,
	pageStart: number | null,
	pageEnd: number | null,
	segmentLabel?: string | null
): string {
	const pages = formatPages(pageStart, pageEnd);
	const name = segmentLabel || segmentName(segmentId);
	return pages ? `${name}, ${pages}` : name;
}
