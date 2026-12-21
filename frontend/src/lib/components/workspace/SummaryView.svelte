<script lang="ts">
	import EmptyState from '$lib/components/common/EmptyState.svelte';
	import ErrorBanner from '$lib/components/common/ErrorBanner.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import type { FinalSummary, Run, SummaryHeading, SummarySentence } from '$lib/api/types';
	import { formatCount } from '$lib/format';
	import type { TextRange } from '$lib/source/sourceModel';
	import { toasts } from '$lib/stores/toasts.svelte';
	import EvidenceList from './EvidenceList.svelte';
	import ExportDialog from './ExportDialog.svelte';
	import { CLI_RERUN, evidenceLabel } from './runDisplay';

	interface Props {
		run: Run;
		summary: FinalSummary | null;
		loading: boolean;
		error: unknown;
		onretry: () => void;
		/** Highlight cited passages in the Source (one, or all of a sentence's passages). */
		onshow: (range: TextRange | readonly TextRange[], label: string) => void;
		/** Also highlight a sentence's first evidence when it is selected (Source visible beside). */
		showOnSelect: boolean;
	}

	let { run, summary, loading, error, onretry, onshow, showOnSelect }: Props = $props();

	const VERDICT: Record<SummarySentence['verdict'], string> = {
		supported: 'Supported by the cited source passages',
		unchecked: 'Not checked (verification was off)',
		not_meaningfully_verifiable: 'Not checkable against the source'
	};
	// Other publication kinds arrive as server notices (verified_sentence_subset, verified_content_unit_fallback).
	const passedAsWritten = $derived(summary?.publication === 'editorial' && summary.verification_state === 'completed');

	let selected = $state<number | null>(null);
	let exportOpen = $state(false);

	type Note = { key: string; message: string; severity: 'info' | 'warning' | 'error' };
	const SEVERITY_RANK = { error: 0, warning: 1, info: 2 } as const;
	// Notes about the summary, most severe first. Only the first stays in view above the
	// text, so the summary itself starts near the top of a phone screen; the rest fold away.
	const notes = $derived.by((): Note[] => {
		const all: Note[] = (summary?.notices ?? []).map((notice) => ({
			key: notice.code + notice.message,
			message: notice.message,
			severity: notice.severity
		}));
		if (passedAsWritten) all.push({ key: 'passed', message: 'The written summary passed verification.', severity: 'info' });
		return all
			.map((note, order) => ({ note, order }))
			.sort((a, b) => SEVERITY_RANK[a.note.severity] - SEVERITY_RANK[b.note.severity] || a.order - b.order)
			.map(({ note }) => note);
	});
	const leadNote = $derived(notes[0] ?? null);
	const moreNotes = $derived(notes.slice(1));

	type Block =
		| { kind: 'heading'; heading: SummaryHeading; tag: string }
		| { kind: 'paragraph'; sentences: SummarySentence[] };

	// The summary in reading order: heading lines between paragraphs of sentences.
	// The view's own sections ("Sources") are h3, so the summary's top heading
	// level renders as h3 and deeper levels nest under it, down to h6.
	const blocks = $derived.by(() => {
		const sentences = summary?.sentences ?? [];
		const headings = summary?.headings ?? [];
		const top = Math.min(...headings.map((heading) => heading.level));
		const result: Block[] = [];
		let next = 0;
		const placeHeadings = (position: number) => {
			while (next < headings.length && headings[next].before_sentence <= position) {
				const heading = headings[next++];
				result.push({ kind: 'heading', heading, tag: `h${Math.min(6, 3 + heading.level - top)}` });
			}
		};
		sentences.forEach((sentence, position) => {
			placeHeadings(position);
			const last = result[result.length - 1];
			if (last?.kind === 'paragraph' && last.sentences[last.sentences.length - 1].paragraph === sentence.paragraph) {
				last.sentences.push(sentence);
			} else {
				result.push({ kind: 'paragraph', sentences: [sentence] });
			}
		});
		placeHeadings(Infinity);
		return result;
	});
	const selectedSentence = $derived(summary?.sentences.find((sentence) => sentence.index === selected) ?? null);
	const plainText = $derived(summary?.text ?? summary?.sentences.map((sentence) => sentence.text).join(' ') ?? '');

	/** The source ranges of a sentence's evidence that could be located. */
	function passages(sentence: SummarySentence): TextRange[] {
		return sentence.evidence.flatMap((ref) =>
			ref.start !== null && ref.end !== null ? [{ start: ref.start, end: ref.end }] : []
		);
	}

	/** Highlight every located passage of the sentence; one passage keeps its own label. */
	function showPassages(sentence: SummarySentence) {
		const ranges = passages(sentence);
		const first = sentence.evidence.find((ref) => ref.start !== null && ref.end !== null);
		if (!first || ranges.length === 0) return;
		if (ranges.length === 1) {
			onshow(ranges[0], `Evidence: ${evidenceLabel(first.segment_id, first.page_start, first.page_end, first.segment_label)}`);
		} else {
			onshow(ranges, `Evidence: ${ranges.length} passages`);
		}
	}

	function select(sentence: SummarySentence) {
		selected = selected === sentence.index ? null : sentence.index;
		if (selected !== null && showOnSelect) showPassages(sentence);
	}

	function onSentenceKey(event: KeyboardEvent, sentence: SummarySentence) {
		if (event.key !== 'Enter' && event.key !== ' ') return;
		event.preventDefault();
		select(sentence);
	}

	async function copy() {
		try {
			await navigator.clipboard.writeText(plainText);
			toasts.success('Summary copied.');
		} catch {
			toasts.error('Copying is not available here. Select the text and copy it instead.');
		}
	}
</script>

{#if error}
	<ErrorBanner {error} title="Could not load the summary" {onretry} />
{:else if run.state !== 'completed'}
	<EmptyState
		title="No summary yet"
		message={run.state === 'failed' || run.state === 'stopped' || run.state === 'interrupted'
			? run.origin === 'cli'
				? `This command-line Run ended before the summary was written. ${CLI_RERUN}`
				: 'This Run ended before the summary was written. Resume it to finish the summary.'
			: 'The summary appears here when the Run completes. Watch the Tree tab to see it being built.'}
		headingLevel={3}
	/>
{:else if loading && !summary}
	<p class="muted"><Spinner size="sm" label="" /> Loading the summary…</p>
{:else if summary && !summary.available}
	<EmptyState title="The summary is not available" message="This Run completed without a published summary." headingLevel={3} />
{:else if summary}
	<article class="summary" aria-label="Summary">
		<div class="toolbar">
			<p class="words" class:short={summary.short_of_target}>
				{#if summary.word_count !== null}{formatCount(summary.word_count)} words{/if}{#if summary.target_words !== null}{` of ${formatCount(summary.target_words)} targeted`}{/if}
			</p>
			<div class="actions">
				<button title="Copy the summary to the clipboard" type="button" class="button small" onclick={copy}>Copy</button>
				<button title="Choose a format and export the summary" type="button" class="button small" onclick={() => (exportOpen = true)}>Export…</button>
			</div>
		</div>

		{#if leadNote}
			<div class="notes">
				<p class="notice severity-{leadNote.severity}">{leadNote.message}</p>
				{#if moreNotes.length > 0}
					<details class="more-notes">
						<summary title="Show or hide the other notes">{moreNotes.length === 1 ? '1 more note' : `${moreNotes.length} more notes`}</summary>
						<ul class="notices">
							{#each moreNotes as note (note.key)}
								<li class="notice severity-{note.severity}">{note.message}</li>
							{/each}
						</ul>
					</details>
				{/if}
			</div>
		{/if}

		{#if summary.verification_state === 'completed'}
			<p class="legend">
				<span class="sample verdict-supported">Underlined</span> sentences are supported by the source. Select a sentence
				to see its evidence.
			</p>
		{/if}

		<div class="text">
			{#each blocks as block, b (b)}
				{#if block.kind === 'heading'}
					<svelte:element this={block.tag} class="heading">{block.heading.text}</svelte:element>
				{:else}
					<p>
						{#each block.sentences as sentence (sentence.index)}
							<span
								class="sentence verdict-{sentence.verdict}"
								class:selected={selected === sentence.index}
								role="button"
								tabindex="0"
								aria-pressed={selected === sentence.index}
								title={VERDICT[sentence.verdict]}
								onclick={() => select(sentence)}
								onkeydown={(event) => onSentenceKey(event, sentence)}>{sentence.text}</span
							>{' '}
						{/each}
					</p>
					{#if selectedSentence && block.sentences.includes(selectedSentence)}
						<div class="evidence-panel" aria-live="polite">
							<p class="verdict">{VERDICT[selectedSentence.verdict]}</p>
							{#if passages(selectedSentence).length > 1}
								{@const current = selectedSentence}
								<button
									type="button"
									class="button small show-all"
									title="Highlight every source passage of this sentence"
									onclick={() => showPassages(current)}>Show all {passages(current).length} passages</button
								>
							{/if}
							{#if selectedSentence.evidence.length > 0}
								<EvidenceList evidence={selectedSentence.evidence} {onshow} />
							{:else}
								<p class="muted">No evidence is recorded for this sentence.</p>
							{/if}
						</div>
					{/if}
				{/if}
			{/each}
		</div>

		{#if summary.citations.length > 0}
			<section class="citations">
				<h3>Sources</h3>
				<ul>
					{#each summary.citations as citation (citation.citation_id)}
						{@const label = `[${citation.citation_id}] ${evidenceLabel(citation.segment_id, citation.page_start, citation.page_end, citation.segment_label)}`}
						<li>
							{#if citation.start !== null && citation.end !== null}
								{@const range = { start: citation.start, end: citation.end }}
								<button title="Show this passage in the source text" type="button" class="citation" onclick={() => onshow(range, label)}>{label}</button>
							{:else}
								<span class="citation static">{label}</span>
							{/if}
						</li>
					{/each}
				</ul>
			</section>
		{/if}

		{#if summary.removed_sentences.length > 0}
			<details class="removed">
				<summary title="Show or hide the removed sentences">
					{summary.removed_sentences.length === 1
						? '1 sentence was removed by verification'
						: `${summary.removed_sentences.length} sentences were removed by verification`}
				</summary>
				<ul>
					{#each summary.removed_sentences as removed, i (i)}
						<li>
							<p class="removed-text">{removed.text}</p>
							<p class="removed-why">{removed.reason ?? `Verdict: ${removed.verdict}`}</p>
						</li>
					{/each}
				</ul>
			</details>
		{/if}
	</article>
	<ExportDialog bind:open={exportOpen} runId={run.run_id} />
{/if}

<style>
	.summary {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
		max-width: 44rem;
	}

	.toolbar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
		padding-bottom: var(--space-3);
		border-bottom: 1px solid var(--color-border);
	}

	.words {
		margin: 0;
		color: var(--color-text-muted);
		font-size: 0.875rem;
		font-variant-numeric: tabular-nums;
	}

	.words.short {
		color: var(--color-amber-strong);
	}

	.actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-1);
	}

	.notes {
		display: flex;
		flex-direction: column;
		gap: var(--space-1);
	}

	.notes > .notice {
		margin: 0;
	}

	.more-notes summary {
		display: inline-flex;
		align-items: center;
		min-height: 2.25rem;
		padding: 0 var(--space-2);
		border-radius: var(--radius-sm);
		cursor: pointer;
		font-size: 0.8125rem;
		color: var(--color-text-muted);
		transition: background-color 120ms ease;
	}

	.more-notes summary:hover {
		background: var(--color-surface);
	}

	.more-notes summary:active {
		background: var(--color-border);
	}

	.more-notes .notices {
		margin-top: var(--space-2);
	}

	.notices {
		margin: 0;
		padding: 0;
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
	}

	.show-all {
		align-self: flex-start;
	}

	.notice {
		padding: 0.1rem 0 0.1rem var(--space-3);
		border-left: 3px solid var(--color-border-strong);
		color: var(--color-text-muted);
		font-size: 0.875rem;
	}

	.severity-info {
		border-left-color: var(--color-success);
	}

	.severity-warning {
		border-left-color: var(--color-amber);
		color: var(--color-text);
	}

	.severity-error {
		border-left-color: var(--color-danger);
		color: var(--color-danger);
	}

	.legend {
		margin: 0;
		font-size: 0.8125rem;
		color: var(--color-text-subtle);
	}

	.text p {
		margin: 0 0 var(--space-4);
		font-family: var(--font-serif);
		font-size: 1.1875rem;
		line-height: 1.7;
		color: var(--color-text);
	}

	.text .heading {
		margin: var(--space-6) 0 var(--space-3);
		font-family: var(--font-serif);
		font-weight: 600;
		line-height: 1.3;
		letter-spacing: -0.005em;
		color: var(--color-text);
	}

	.text .heading:first-child {
		margin-top: 0;
	}

	.text h3.heading {
		font-size: 1.5rem;
	}

	.text h4.heading {
		font-size: 1.3125rem;
	}

	.text h5.heading {
		font-size: 1.1875rem;
	}

	.text h6.heading {
		font-size: 1.0625rem;
		color: var(--color-text-muted);
	}

	.sentence {
		cursor: pointer;
		border-radius: 2px;
		transition: background-color 120ms ease;
	}

	.sentence:hover {
		background: var(--color-amber-soft);
	}

	.sentence.selected {
		background: var(--color-highlight);
	}

	.sentence:active,
	.sentence.selected:active {
		background: var(--color-amber-border);
	}

	.verdict-supported {
		text-decoration: underline;
		text-decoration-color: var(--color-success-border);
		text-decoration-thickness: 2px;
		text-underline-offset: 0.22em;
	}

	.verdict-supported:hover,
	.verdict-supported.selected {
		text-decoration-color: var(--color-success);
	}

	.verdict-not_meaningfully_verifiable {
		text-decoration: underline dotted;
		text-decoration-color: var(--color-text-subtle);
		text-underline-offset: 0.22em;
	}

	.evidence-panel {
		margin: calc(-1 * var(--space-2)) 0 var(--space-4);
		padding: var(--space-3) var(--space-4);
		border-left: 3px solid var(--color-highlight);
		background: var(--color-surface-elevated);
		border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
	}

	.verdict {
		margin: 0;
		font-size: 0.72rem;
		font-weight: 600;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--color-success);
	}

	.muted {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		margin: 0;
		color: var(--color-text-muted);
		font-size: 0.9rem;
	}

	.citations {
		padding-top: var(--space-3);
		border-top: 1px solid var(--color-border);
	}

	.citations h3 {
		margin: 0 0 var(--space-2);
		font-size: 0.72rem;
		font-weight: 600;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--color-text-subtle);
	}

	.citations ul {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-1) var(--space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.citation {
		min-height: 2.25rem;
		padding: 0 var(--space-3);
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		background: var(--color-surface-elevated);
		color: inherit;
		font: inherit;
		font-size: 0.8125rem;
		cursor: pointer;
		transition:
			background-color 120ms ease,
			border-color 120ms ease;
	}

	button.citation:hover {
		border-color: var(--color-border-strong);
		background: var(--color-surface);
	}

	button.citation:active {
		background: var(--color-surface-pressed);
	}

	.citation.static {
		display: inline-flex;
		align-items: center;
		cursor: default;
	}

	.removed {
		padding-top: var(--space-3);
		border-top: 1px solid var(--color-border);
	}

	.removed summary {
		min-height: 44px;
		display: flex;
		align-items: center;
		cursor: pointer;
		font-size: 0.875rem;
		color: var(--color-text-muted);
		transition: color 120ms ease;
	}

	.removed summary:hover {
		color: var(--color-accent);
	}

	.removed summary:active {
		opacity: 0.7;
	}

	.removed ul {
		margin: 0;
		padding-left: 1.2rem;
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
	}

	.removed-text {
		margin: 0;
		font-family: var(--font-serif);
		text-decoration: line-through;
		text-decoration-color: var(--color-accent);
		color: var(--color-text-muted);
	}

	.removed-why {
		margin: 0.15rem 0 0;
		font-size: 0.8125rem;
		color: var(--color-text-subtle);
	}

	@media (max-width: 639px) {
		.text p {
			font-size: 1.0625rem;
		}
	}
</style>
