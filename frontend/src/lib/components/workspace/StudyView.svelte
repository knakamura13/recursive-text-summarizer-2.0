<script lang="ts">
	import { onMount, tick } from 'svelte';
	import EmptyState from '$lib/components/common/EmptyState.svelte';
	import ErrorBanner from '$lib/components/common/ErrorBanner.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import type { Run, StudyItem, StudyPassage, StudySummary } from '$lib/api/types';
	import { formatCount, formatPages } from '$lib/format';
	import type { TextRange } from '$lib/source/sourceModel';
	import { formatCost, inlineParts, MARK_TEXT, plainInline, removedText, studyItems, studyLevelLabel, type InlinePart } from '$lib/study';
	import ExportDialog from './ExportDialog.svelte';

	interface Props {
		run: Run;
		summary: StudySummary | null;
		loading: boolean;
		error: unknown;
		onretry: () => void;
		/** Highlight passages in the Source and scroll to the first one given. */
		onshow: (passages: readonly TextRange[], label: string) => void;
		/** Also highlight an item's passages when it is selected (Source visible beside). */
		showOnSelect: boolean;
		/** Number of the open item, so that its place survives a switch of tabs. */
		selected?: number | null;
	}

	let { run, summary, loading, error, onretry, onshow, showOnSelect, selected = $bindable(null) }: Props = $props();

	let exportOpen = $state(false);

	const items = $derived(studyItems(summary?.blocks ?? []));
	const marked = $derived(items.filter((item) => item.mark !== null));
	const topLevel = $derived(
		Math.min(...(summary?.blocks ?? []).filter((block) => block.kind === 'heading').map((block) => block.level))
	);
	const pageRange = $derived(formatPages(summary?.page_start ?? null, summary?.page_end ?? null));

	function passageLabel(passage: StudyPassage): string {
		return formatPages(passage.page_start, passage.page_end) || 'In the reading';
	}

	/** Numbers stay as written; every other list mark becomes a dot. */
	function bullet(marker: string): string {
		return /\d/.test(marker) ? marker : '•';
	}

	function hint(item: StudyItem): string {
		return item.mark ? 'Doubtful: show why and where to look' : 'Show where the reading says this';
	}

	function show(item: StudyItem) {
		if (item.passages.length > 0) onshow(item.passages, `Source: ${passageLabel(item.passages[0])}`);
	}

	function select(item: StudyItem) {
		selected = selected === item.n ? null : item.n;
		if (selected === null) return;
		if (showOnSelect) show(item);
		void reveal(null, 'nearest');
	}

	/** Brings an item, or the open panel, into view. */
	async function reveal(n: number | null, block: ScrollLogicalPosition) {
		await tick();
		document.getElementById(n === null ? 'study-panel' : `study-item-${n}`)?.scrollIntoView({ block });
	}

	onMount(() => {
		if (selected !== null) void reveal(selected, 'center');
	});

	function onItemKey(event: KeyboardEvent, item: StudyItem) {
		if (event.key !== 'Enter' && event.key !== ' ') return;
		event.preventDefault();
		select(item);
	}

	/** Opens the next marked sentence after the selected one, and starts again at the end. */
	function nextMarked() {
		const next = marked.find((item) => selected !== null && item.n > selected) ?? marked[0];
		selected = next.n;
		if (showOnSelect) show(next);
		void reveal(next.n, 'center');
	}
</script>

{#snippet lowered(part: InlinePart)}{#if part.sub}<sub>{part.text}</sub>{:else}{part.text}{/if}{/snippet}

{#snippet inline(markdown: string)}
	{#each inlineParts(markdown) as part, i (i)}{#if part.strong && part.em}<strong><em>{@render lowered(part)}</em></strong
			>{:else if part.strong}<strong>{@render lowered(part)}</strong>{:else if part.em}<em>{@render lowered(part)}</em
			>{:else}{@render lowered(part)}{/if}{/each}
{/snippet}

{#snippet markNote(item: StudyItem)}
	{#if item.mark}<span class="flag" aria-hidden="true">?</span><span class="visually-hidden"> (marked as doubtful)</span>{/if}
{/snippet}

{#snippet sentence(item: StudyItem)}
	<span
		id="study-item-{item.n}"
		class="item"
		class:marked={item.mark !== null}
		class:selected={selected === item.n}
		role="button"
		tabindex="0"
		aria-expanded={selected === item.n}
		title={hint(item)}
		onclick={() => select(item)}
		onkeydown={(event) => onItemKey(event, item)}>{@render inline(item.text)}{@render markNote(item)}</span
	>{' '}
{/snippet}

{#snippet panel(item: StudyItem)}
	<div class="panel" id="study-panel" data-testid="study-panel">
		{#if item.mark}
			<p class="why">{MARK_TEXT[item.mark.label]}</p>
			{#if item.mark.reading_says}
				<p class="says"><span>The check noted:</span> {item.mark.reading_says}</p>
			{/if}
			{#if marked.length > 1}
				<button type="button" class="button small next" title="Go to the next doubtful sentence" onclick={nextMarked}>Next mark</button>
			{/if}
		{/if}
		{#if item.passages.length > 0}
			<ul>
				{#each item.passages as passage, i (i)}
					<li>
						<button
							type="button"
							class="passage"
							title="Show this passage in the source text"
							onclick={() => onshow([passage], `Source: ${passageLabel(passage)}`)}
						>
							<q>{passage.quote}</q>
							<span class="where">{passageLabel(passage)}</span>
						</button>
					</li>
				{/each}
			</ul>
		{:else}
			<p class="muted">No passage of the reading shares enough words with this.</p>
		{/if}
	</div>
{/snippet}

{#if error}
	<ErrorBanner {error} title="Could not load the summary" {onretry} />
{:else if run.state !== 'completed'}
	<EmptyState
		title="No summary yet"
		message={run.state === 'failed' || run.state === 'stopped' || run.state === 'interrupted'
			? 'This Run ended before the summary was written. Resume it to finish the summary.'
			: 'The summary appears here when the Run completes.'}
		headingLevel={3}
	/>
{:else if loading && !summary}
	<p class="muted"><Spinner size="sm" label="" /> Loading the summary…</p>
{:else if summary && !summary.available}
	<EmptyState title="The summary is not available" message="This Run completed without a published summary." headingLevel={3} />
{:else if summary}
	<article class="study" aria-label="Study summary">
		<div class="toolbar">
			<div class="about">
			<h3 class="title">{summary.title.charAt(0).toUpperCase() + summary.title.slice(1)}</h3>
			<p class="facts">
				{formatCount(summary.word_count)} words from {formatCount(summary.reading_words)}{pageRange ? `, ${pageRange}` : ''}. {studyLevelLabel(
					summary.level
				)} setting{summary.pictured_pages.length > 0
					? `, with pictures of ${formatCount(summary.pictured_pages.length)} ${summary.pictured_pages.length === 1 ? 'page' : 'pages'}`
					: ''}{summary.cost_usd !== null ? `, ${formatCost(summary.cost_usd)}` : ''}.
			</p>
			</div>
			<button title="Preview, copy or download the summary" type="button" class="button small" onclick={() => (exportOpen = true)}
				>Copy or export…</button
			>
		</div>

		{#if summary.unread_pages.length > 0}
			<p class="notice warning" data-testid="unread-pages">
				{summary.unread_pages.length === 1 ? 'Page' : 'Pages'}
				{summary.unread_pages.map(formatCount).join(', ')}
				{summary.unread_pages.length === 1 ? 'has' : 'have'} no readable text, so the summary leaves
				{summary.unread_pages.length === 1 ? 'it' : 'them'} out.
			</p>
		{/if}
		{#if !summary.checked}
			<p class="notice warning">Nothing checked these sentences against the reading. Select one to compare it yourself.</p>
		{:else if marked.length > 0}
			<div class="marks">
				<p class="notice">
					{marked.length === 1 ? '1 sentence is' : `${formatCount(marked.length)} sentences are`} marked
					<span class="flag" aria-hidden="true">?</span> as doubtful. Select any sentence to see where the reading says it.
				</p>
				<button type="button" class="button small" title="Go to the next doubtful sentence" onclick={nextMarked}>Next mark</button>
			</div>
		{:else}
			<p class="notice">The check found nothing doubtful. Select any sentence to see where the reading says it.</p>
		{/if}

		<div class="text">
			{#each summary.blocks as block, b (b)}
				{#if block.kind === 'heading'}
					<svelte:element this={`h${Math.min(6, 4 + block.level - topLevel)}`} class="heading">
						{#each block.items as item (item.n)}{#if item.mark}{@render sentence(item)}{:else}{@render inline(item.text)}{/if}{/each}
					</svelte:element>
					{#each block.items as item (item.n)}{#if item.n === selected && item.mark}{@render panel(item)}{/if}{/each}
				{:else if block.kind === 'paragraph'}
					<!-- Not a <p>, because the panel opens between its sentences. -->
					<div class="paragraph">
						{#each block.items as item (item.n)}{@render sentence(item)}{#if item.n === selected}{@render panel(item)}{/if}{/each}
					</div>
				{:else if block.kind === 'list'}
					<ul class="list">
						{#each block.entries as entry, e (e)}
							<li style:--depth={entry.depth}>
								<span class="bullet">{bullet(entry.marker)}</span>
								<div class="entry">
									{#each entry.items as item (item.n)}{@render sentence(item)}{#if item.n === selected}{@render panel(item)}{/if}{/each}
								</div>
							</li>
						{/each}
					</ul>
				{:else}
					<!-- A wide table scrolls inside its own box, which takes focus so that keys can scroll it. -->
					<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
					<div class="table" role="region" aria-label="Table" tabindex="0">
						<table>
							{#if block.header.length > 0}
								<thead>
									<tr>{#each block.header as cell, c (c)}<th scope="col">{@render inline(cell)}</th>{/each}</tr>
								</thead>
							{/if}
							<tbody>
								{#each block.items as row (row.n)}
									<!-- The first cell holds the button for keys and screen readers. A click works on the whole row. -->
									<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
									<tr
										id="study-item-{row.n}"
										class="row"
										class:marked={row.mark !== null}
										class:selected={selected === row.n}
										title={hint(row)}
										onclick={() => select(row)}
									>
										{#each row.cells as cell, c (c)}
											<td>
												{#if c === 0}
													<span
														role="button"
														tabindex="0"
														aria-expanded={selected === row.n}
														title={hint(row)}
														onkeydown={(event) => onItemKey(event, row)}>{@render inline(cell || '…')}{@render markNote(row)}</span
													>
												{:else}
													{@render inline(cell)}
												{/if}
											</td>
										{/each}
									</tr>
									{#if row.n === selected}
										<tr><td class="panel-cell" colspan={row.cells.length}>{@render panel(row)}</td></tr>
									{/if}
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			{/each}
		</div>

		{#if summary.removed.length > 0}
			<details class="removed">
				<summary title="Show or hide the contradicted sentences">
					{removedText(summary.removed)}
				</summary>
				<ul>
					{#each summary.removed as removed, i (i)}
						<li>
							<p class="removed-text">{plainInline(removed.text)}</p>
							{#if removed.correction}
								<p class="removed-now">Now: {plainInline(removed.correction)}</p>
							{/if}
							<p class="removed-why">{removed.mark.reading_says}</p>
						</li>
					{/each}
				</ul>
			</details>
		{/if}
	</article>
	<ExportDialog bind:open={exportOpen} runId={run.run_id} study />
{/if}

<style>
	.study {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
		max-width: 46rem;
	}

	.toolbar,
	.marks {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2) var(--space-4);
	}

	.toolbar {
		padding-bottom: var(--space-3);
		border-bottom: 1px solid var(--color-border);
	}

	.marks {
		justify-content: flex-start;
	}

	.facts,
	.notice,
	.muted {
		margin: 0;
		color: var(--color-text-muted);
		font-size: 0.875rem;
	}

	.notice.warning {
		padding-left: var(--space-3);
		border-left: 3px solid var(--color-amber);
		color: var(--color-text);
	}

	.text {
		font-family: var(--font-serif);
		font-size: 1.125rem;
		line-height: 1.65;
	}

	.about {
		flex: 1 1 16rem;
		min-width: 0;
	}

	.paragraph {
		margin: 0 0 var(--space-4);
	}

	.title {
		margin: 0 0 var(--space-1);
		font-size: 1rem;
		overflow-wrap: anywhere;
	}

	.heading {
		margin: var(--space-6) 0 var(--space-3);
		font-family: var(--font-serif);
		font-weight: 600;
		line-height: 1.3;
		overflow-wrap: anywhere;
	}

	.heading:first-child {
		margin-top: 0;
	}

	h4.heading {
		font-size: 1.375rem;
	}

	h5.heading {
		font-size: 1.1875rem;
	}

	h6.heading {
		font-size: 1.0625rem;
	}

	.list {
		margin: 0 0 var(--space-4);
		padding: 0;
		list-style: none;
	}

	.list li {
		display: flex;
		gap: var(--space-2);
		margin: 0 0 var(--space-2) calc(var(--depth) * 1.25rem);
	}

	.bullet {
		flex: none;
		min-width: 1rem;
		color: var(--color-text-subtle);
	}

	.entry {
		flex: 1;
		min-width: 0;
	}

	.item {
		cursor: pointer;
		border-radius: 2px;
		overflow-wrap: anywhere;
		transition: background-color 120ms ease;
	}

	.item:hover {
		background: var(--color-amber-soft);
	}

	.item.selected {
		background: var(--color-highlight);
	}

	.item:active {
		background: var(--color-amber-border);
	}

	.item.marked {
		text-decoration: underline dotted var(--color-amber);
		text-decoration-thickness: 2px;
		text-underline-offset: 0.22em;
	}

	/* A lowered letter must not push the lines of a paragraph apart. */
	sub {
		font-size: 0.75em;
		line-height: 0;
	}
	.flag {
		display: inline-block;
		min-width: 1.1em;
		margin-left: 0.2em;
		border-radius: 999px;
		background: var(--color-amber-soft);
		color: var(--color-amber-strong);
		font-family: var(--font-sans);
		font-size: 0.75rem;
		font-weight: 700;
		line-height: 1.4;
		text-align: center;
	}

	.panel {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		margin: var(--space-2) 0 var(--space-4);
		padding: var(--space-3) var(--space-4);
		border-left: 3px solid var(--color-highlight);
		border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
		background: var(--color-surface-elevated);
		font-family: var(--font-sans);
		font-size: 0.9rem;
		line-height: 1.5;
	}

	.panel p {
		margin: 0;
	}

	.panel ul,
	.removed ul {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.next {
		align-self: flex-start;
	}

	.why {
		font-weight: 600;
		color: var(--color-amber-strong);
	}

	.says {
		overflow-wrap: anywhere;
	}

	.says span {
		color: var(--color-text-muted);
	}

	.passage {
		display: flex;
		flex-direction: column;
		gap: 0.15rem;
		width: 100%;
		min-height: 44px;
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		background: var(--color-bg);
		color: inherit;
		font: inherit;
		text-align: left;
		cursor: pointer;
		transition:
			background-color 120ms ease,
			border-color 120ms ease;
	}

	.passage:hover {
		border-color: var(--color-amber);
		background: var(--color-amber-soft);
	}

	.passage:active {
		background: var(--color-amber-border);
	}

	.passage q {
		font-family: var(--font-serif);
		font-size: 1rem;
		overflow-wrap: anywhere;
	}

	.where {
		font-size: 0.8rem;
		color: var(--color-text-muted);
	}

	.table {
		margin: 0 0 var(--space-4);
		overflow-x: auto;
		container-type: inline-size;
	}

	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 1rem;
		line-height: 1.5;
		/* Whole words set the width of a column, and a wide table scrolls. */
		overflow-wrap: normal;
	}

	th,
	td {
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--color-border);
		text-align: left;
		vertical-align: top;
	}

	th {
		background: var(--color-surface);
		font-weight: 600;
	}

	.row {
		cursor: pointer;
	}

	.row > td {
		transition: background-color 120ms ease;
	}

	.row:hover:not(.selected) > td {
		background: var(--color-amber-soft);
	}

	tr.marked > td:first-child {
		box-shadow: inset 3px 0 0 var(--color-amber);
	}

	tr.selected > td {
		background: var(--color-highlight);
	}

	.row:active > td {
		background: var(--color-amber-border);
	}

	.panel-cell {
		padding: 0;
	}

	/* As wide as the visible part of the table, and it stays there while the table scrolls. */
	.panel-cell .panel {
		position: sticky;
		left: 0;
		width: 100cqi;
		margin: 0;
		overflow-wrap: anywhere;
	}

	.removed {
		padding-top: var(--space-3);
		border-top: 1px solid var(--color-border);
	}

	.removed summary {
		min-height: 44px;
		display: flex;
		align-items: center;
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

	.removed-text {
		margin: 0;
		font-family: var(--font-serif);
		text-decoration: line-through;
		color: var(--color-text-muted);
	}

	.removed-now {
		margin: 0.15rem 0 0;
		font-family: var(--font-serif);
	}

	.removed-why {
		margin: 0.15rem 0 0;
		font-size: 0.8125rem;
		color: var(--color-text-subtle);
	}

	@media (max-width: 639px) {
		.text {
			font-size: 1.0625rem;
		}
	}
</style>
