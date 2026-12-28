<script lang="ts">
	import { onMount } from 'svelte';
	import ChoiceCards from '$lib/components/common/ChoiceCards.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import type { DocumentDetail, Run, SourcePage } from '$lib/api/types';
	import { anthropic } from '$lib/stores/anthropic.svelte';
	import StartRunForm from './StartRunForm.svelte';
	import StartStudyForm from './StartStudyForm.svelte';

	interface Props {
		doc: DocumentDetail;
		pages: readonly SourcePage[];
		onstarted: (run: Run) => void;
		/** Shown when the Document has Runs, to go back to the latest one. */
		oncancel?: () => void;
	}

	let { doc, pages, onstarted, oncancel }: Props = $props();

	type Kind = 'study' | 'prose';
	const KINDS = [
		{
			id: 'study' as const,
			label: 'Study summary',
			hint: 'Claude writes headings, lists and tables that can stand in for the reading.'
		},
		{
			id: 'prose' as const,
			label: 'Prose summary',
			hint: 'Your own model or OpenRouter writes plain text to a length you set.'
		}
	];

	let chosen = $state<Kind | null>(null);
	onMount(() => void anthropic.refresh());

	/** A study summary is the first choice once the server has a key for it. */
	const kind = $derived.by((): Kind | null => {
		if (chosen !== null) return chosen;
		if (anthropic.keySet !== null) return anthropic.keySet ? 'study' : 'prose';
		return anthropic.error ? 'prose' : null;
	});

	const seen = $state({ study: false, prose: false });
	function choose(id: Kind) {
		if (kind !== null) seen[kind] = true;
		chosen = id;
	}
</script>

<section class="start" aria-labelledby="start-run-title">
	<div class="head">
		<h2 id="start-run-title">Start a Run</h2>
		{#if oncancel}
			<button
				type="button"
				class="button ghost small"
				title="Leave this form and show the latest Run"
				onclick={oncancel}>Back to the latest Run</button
			>
		{/if}
	</div>

	{#if kind === null}
		<Spinner label="Loading the choices" />
	{:else}
		<ChoiceCards legend="Kind of summary" name="summary-kind" options={KINDS} value={kind} onchange={choose} />
		<!-- A form that was opened stays, so a look at the other kind loses no choices. -->
		{#if kind === 'study' || seen.study}
			<div hidden={kind !== 'study'}><StartStudyForm {doc} {pages} {onstarted} /></div>
		{/if}
		{#if kind === 'prose' || seen.prose}
			<div hidden={kind !== 'prose'}><StartRunForm {doc} {onstarted} /></div>
		{/if}
	{/if}
</section>

<style>
	.start {
		display: flex;
		flex-direction: column;
		gap: var(--space-5);
	}

	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
	}

	h2 {
		margin: 0;
		font-size: 1.1rem;
	}
</style>
