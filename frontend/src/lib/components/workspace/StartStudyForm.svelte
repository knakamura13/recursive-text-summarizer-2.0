<script lang="ts">
	import { tick } from 'svelte';
	import ChoiceCards from '$lib/components/common/ChoiceCards.svelte';
	import ErrorBanner from '$lib/components/common/ErrorBanner.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import { api, errorMessage, isAbortError } from '$lib/api/client';
	import type { DocumentDetail, OutlineSection, Preflight, Run, SourcePage, StudyLevel, StudyRunConfig } from '$lib/api/types';
	import { formatCount, formatEta } from '$lib/format';
	import { newIdempotencyKey } from '$lib/idempotencyKey';
	import { activity } from '$lib/stores/activity.svelte';
	import {
		formatCost,
		pagesReading,
		sectionLabel,
		sectionReading,
		STUDY_LEVELS,
		WHOLE_READING,
		type Reading,
		type ReadingKind
	} from '$lib/study';

	interface Props {
		doc: DocumentDetail;
		pages: readonly SourcePage[];
		onstarted: (run: Run) => void;
	}

	let { doc, pages, onstarted }: Props = $props();

	const PREFLIGHT_DELAY_MS = 350;
	/** A Document longer than one long chapter opens on the section list. */
	const LONG_DOCUMENT_CHARACTERS = 100_000;

	let level = $state<StudyLevel>('balanced');
	let chosenKind = $state<ReadingKind | null>(null);
	let sectionIndex = $state('');
	let firstPage = $state<number | null>(null);
	let lastPage = $state<number | null>(null);

	let sections = $state.raw<OutlineSection[] | null>(null);
	let outlineError = $state<unknown>(null);
	let outlineReload = $state(0);

	$effect(() => {
		void outlineReload;
		const controller = new AbortController();
		outlineError = null;
		api.getOutline(doc.document_id, controller.signal).then(
			(result) => (sections = result),
			(error: unknown) => {
				if (isAbortError(error)) return;
				outlineError = error;
				sections = [];
			}
		);
		return () => controller.abort();
	});

	const kinds = $derived([
		{ id: 'whole' as const, label: 'The whole Document', hint: 'Best for one article or one chapter.' },
		// A single section is the whole Document again, so there is nothing to pick.
		...(sections && sections.length > 1
			? [{ id: 'section' as const, label: 'One section', hint: 'Pick a chapter or section by its heading.' }]
			: []),
		...(pages.length > 1
			? [{ id: 'pages' as const, label: 'Some pages', hint: 'Give the first and the last page.' }]
			: [])
	]);
	const kind = $derived.by((): ReadingKind => {
		if (chosenKind !== null && kinds.some((option) => option.id === chosenKind)) return chosenKind;
		if ((doc.char_count ?? 0) <= LONG_DOCUMENT_CHARACTERS) return 'whole';
		return kinds.find((option) => option.id !== 'whole')?.id ?? 'whole';
	});
	const topLevel = $derived(Math.min(...(sections ?? []).map((section) => section.level)));
	const lastPageNumber = $derived(Math.max(0, ...pages.map((page) => page.page)));

	const reading = $derived.by((): Reading | null => {
		if (kind === 'whole') return WHOLE_READING;
		if (kind === 'section') {
			const section = sectionIndex === '' ? undefined : sections?.[Number(sectionIndex)];
			return section ? sectionReading(section) : null;
		}
		return firstPage === null || lastPage === null ? null : pagesReading(pages, firstPage, lastPage);
	});
	const pagesProblem = $derived(
		kind === 'pages' && firstPage !== null && lastPage !== null && reading === null
			? `Enter pages from 1 to ${formatCount(lastPageNumber)}, the first one first.`
			: null
	);
	const config = $derived<StudyRunConfig | null>(
		reading && { strategy: 'study', provider: 'anthropic', study_level: level, ...reading }
	);
	const configKey = $derived(config ? JSON.stringify(config) : null);

	let preflight = $state.raw<Preflight | null>(null);
	let preflightError = $state<unknown>(null);
	let checkedKey = $state<string | null>(null);
	const checked = $derived(configKey !== null && checkedKey === configKey);

	$effect(() => {
		const key = configKey;
		if (key === null || doc.import_state !== 'ready') return;
		const controller = new AbortController();
		const settle = (result: Preflight | null, error: unknown) => {
			preflight = result;
			preflightError = error;
			checkedKey = key;
		};
		const timer = setTimeout(() => {
			api.preflight(doc.document_id, JSON.parse(key) as StudyRunConfig, controller.signal).then(
				(result) => settle(result, null),
				(error: unknown) => {
					if (!isAbortError(error)) settle(null, error);
				}
			);
		}, PREFLIGHT_DELAY_MS);
		return () => {
			clearTimeout(timer);
			controller.abort();
		};
	});

	let submitting = $state(false);
	let submitError = $state<unknown>(null);
	let startButton: HTMLButtonElement | undefined = $state();
	const activeRun = $derived(activity.activeRun);

	const reasons = $derived.by((): { text: string; pending?: boolean }[] => {
		if (submitting) return [{ text: 'Starting…', pending: true }];
		if (config === null) {
			if (pagesProblem) return [{ text: pagesProblem }];
			return [{ text: kind === 'section' ? 'Choose a section.' : 'Enter the first and the last page.' }];
		}
		if (activeRun) return [];
		if (!checked) return [{ text: 'Checking the reading…', pending: true }];
		if (preflightError) return [{ text: `The check failed: ${errorMessage(preflightError)}` }];
		if (preflight && !preflight.ok) return preflight.errors.map((error) => ({ text: error.message }));
		return [];
	});

	async function start(event: SubmitEvent) {
		event.preventDefault();
		if (reasons.length > 0 || activeRun || config === null) return;
		submitting = true;
		submitError = null;
		try {
			onstarted(await api.createRun(doc.document_id, config, newIdempotencyKey()));
		} catch (error) {
			submitError = error;
			submitting = false;
			// The button was disabled while starting, which dropped focus. Give it back.
			await tick();
			startButton?.focus();
		} finally {
			submitting = false;
		}
	}
</script>

<form class="study-form" onsubmit={start} aria-label="Study summary" novalidate>
	{#if outlineError}
		<ErrorBanner
			error={outlineError}
			title="Could not list the sections"
			onretry={() => (outlineReload += 1)}
		/>
	{/if}

	{#if sections === null}
		<p class="muted"><Spinner size="sm" label="" /> Looking for chapters and sections…</p>
	{:else}
		<ChoiceCards
			legend="What to read"
			name="reading-kind"
			options={kinds}
			value={kind}
			disabled={submitting}
			onchange={(id) => (chosenKind = id)}
		/>
		{#if kind === 'section'}
			<div class="field">
				<label for="study-section">Section</label>
				<select
					id="study-section"
					bind:value={sectionIndex}
					disabled={submitting}
					title="The section to summarize, with everything under it"
				>
					<option value="">Choose a section</option>
					{#each sections as section, index (index)}
						<option value={String(index)}>{sectionLabel(section, topLevel)}</option>
					{/each}
				</select>
			</div>
		{:else if kind === 'pages'}
			<div class="page-fields">
				<div class="field">
					<label for="study-first-page">First page</label>
					<input
						id="study-first-page"
						type="number"
						inputmode="numeric"
						min="1"
						max={lastPageNumber}
						bind:value={firstPage}
						disabled={submitting}
						title="The first page to summarize"
						aria-describedby="study-pages-hint"
						aria-invalid={pagesProblem ? 'true' : undefined}
					/>
				</div>
				<div class="field">
					<label for="study-last-page">Last page</label>
					<input
						id="study-last-page"
						type="number"
						inputmode="numeric"
						min="1"
						max={lastPageNumber}
						bind:value={lastPage}
						disabled={submitting}
						title="The last page to summarize"
						aria-describedby="study-pages-hint"
						aria-invalid={pagesProblem ? 'true' : undefined}
					/>
				</div>
				<p class="field-hint" id="study-pages-hint">
					Count from the first page of the file, which has {formatCount(lastPageNumber)} pages. Printed page numbers can differ.
				</p>
			</div>
		{/if}
	{/if}

	<ChoiceCards
		legend="Setting"
		name="study-level"
		options={STUDY_LEVELS}
		value={level}
		disabled={submitting}
		onchange={(id) => (level = id)}
	/>

	<section class="estimate" aria-live="polite" aria-label="Estimate">
		{#if checked && preflight && preflight.estimated_cost_usd != null}
			<dl>
				<div><dt>Reading</dt><dd>{formatCount(preflight.reading_words ?? 0)} words</dd></div>
				{#if preflight.page_pictures}
					<div><dt>Pictures</dt><dd data-testid="study-pictures">{formatCount(preflight.page_pictures)} {preflight.page_pictures === 1 ? 'page' : 'pages'}</dd></div>
				{/if}
				<div><dt>Summary</dt><dd>about {formatCount(preflight.estimated_summary_words ?? 0)} words</dd></div>
				<div><dt>Cost</dt><dd data-testid="study-cost">{preflight.estimated_cost_usd < 0.01 ? '' : 'about '}{formatCost(preflight.estimated_cost_usd)}</dd></div>
				{#if preflight.estimated_seconds != null}
					<div><dt>Time</dt><dd>{formatEta(preflight.estimated_seconds).replace(/ left$/, '')}</dd></div>
				{/if}
			</dl>
			{#if preflight.page_pictures}
				<p class="muted">Claude also sees a picture of each page that is a scan or whose formulas or figures are missing from the text.</p>
			{/if}
			{#each preflight.warnings as warning (warning.code)}
				<p class="warning">{warning.message}</p>
			{/each}
		{/if}
		<p class="muted">The part you choose is sent to Anthropic, which bills the API key of this server.</p>
	</section>

	{#if submitError}
		<ErrorBanner error={submitError} title="The Run did not start" ondismiss={() => (submitError = null)} />
	{/if}

	<div class="submit">
		<button
			bind:this={startButton}
			type="submit"
			class="button primary"
			disabled={reasons.length > 0 || activeRun !== null}
			title="Write a study summary of the chosen text"
			aria-describedby="study-reasons">{submitting ? 'Starting…' : 'Write the summary'}</button
		>
		<ul class="reasons" id="study-reasons" aria-live="polite">
			{#if activeRun && !submitting}
				<li>
					Another Run is active:
					<a
						title="Open the Run that is active now"
						href="/documents/{encodeURIComponent(activeRun.document_id)}?run={encodeURIComponent(activeRun.run_id)}"
						>{activeRun.document_title}</a
					>. Only one Run can be active at a time.
				</li>
			{/if}
			{#each reasons as reason (reason.text)}
				<li class:pending={reason.pending}>{reason.text}</li>
			{/each}
		</ul>
	</div>
</form>

<style>
	.study-form,
	.estimate {
		display: flex;
		flex-direction: column;
		gap: var(--space-5);
	}

	.estimate {
		gap: var(--space-3);
	}

	.page-fields {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 9rem));
		gap: var(--space-2) var(--space-4);
	}

	.page-fields .field-hint {
		grid-column: 1 / -1;
		margin: 0;
	}

	dl {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-3) var(--space-6);
		margin: 0;
	}

	dt {
		font-size: 0.8125rem;
		color: var(--color-text-muted);
	}

	dd {
		margin: 0;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
	}

	.muted {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		margin: 0;
		font-size: 0.875rem;
		color: var(--color-text-muted);
	}

	.warning {
		margin: 0;
		padding-left: var(--space-3);
		border-left: 3px solid var(--color-amber);
		font-size: 0.875rem;
	}

	.submit {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-3) var(--space-4);
	}

	.reasons {
		flex: 1 1 14rem;
		margin: 0;
		padding: 0;
		list-style: none;
		font-size: 0.875rem;
	}

	.reasons .pending {
		color: var(--color-text-muted);
	}
</style>
