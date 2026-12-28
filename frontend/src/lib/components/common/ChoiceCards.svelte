<script lang="ts" generics="Id extends string">
	// A radio group whose options are cards with a label and a line of explanation.
	interface Props {
		legend: string;
		/** Name shared by the radio inputs; unique on the page. */
		name: string;
		options: readonly { id: Id; label: string; hint: string }[];
		value: Id;
		disabled?: boolean;
		onchange: (id: Id) => void;
	}

	let { legend, name, options, value, disabled = false, onchange }: Props = $props();
</script>

<fieldset {disabled}>
	<legend>{legend}</legend>
	<div class="cards">
		{#each options as option (option.id)}
			<label class="card" class:chosen={option.id === value} title={option.hint}>
				<input
					type="radio"
					title={option.hint}
					{name}
					value={option.id}
					checked={option.id === value}
					aria-labelledby="{name}-{option.id}-label"
					aria-describedby="{name}-{option.id}-hint"
					onchange={() => onchange(option.id)}
				/>
				<span class="label" id="{name}-{option.id}-label">{option.label}</span>
				<span class="hint" id="{name}-{option.id}-hint">{option.hint}</span>
			</label>
		{/each}
	</div>
</fieldset>

<style>
	fieldset {
		margin: 0;
		padding: 0;
		border: 0;
		min-width: 0;
	}

	legend {
		padding: 0;
		margin-bottom: var(--space-2);
		font-weight: 500;
	}

	.cards {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 13rem), 1fr));
		gap: var(--space-3);
	}

	.card {
		display: grid;
		grid-template-columns: auto 1fr;
		align-content: start;
		align-items: center;
		gap: var(--space-1) var(--space-2);
		min-height: var(--touch-target);
		padding: var(--space-3);
		border: 1px solid var(--color-border-strong);
		border-radius: var(--radius-md);
		background: var(--color-surface-elevated);
		transition:
			background-color 120ms ease,
			border-color 120ms ease,
			box-shadow 120ms ease;
	}

	.card:hover {
		border-color: var(--color-text);
		background: var(--color-bg);
	}

	.card:active {
		background: var(--color-surface-pressed);
	}

	.card.chosen {
		border-color: var(--color-ink);
		box-shadow: inset 0 0 0 1px var(--color-ink);
	}

	.card:has(input:focus-visible) {
		outline: 2px solid var(--color-focus);
		outline-offset: 2px;
	}

	fieldset:disabled .card {
		opacity: 0.6;
		cursor: not-allowed;
	}

	input {
		width: 1.125rem;
		height: 1.125rem;
		margin: 0;
		accent-color: var(--color-ink);
	}

	input:focus-visible {
		outline: none;
	}

	.label {
		font-weight: 600;
	}

	.hint {
		grid-column: 1 / -1;
		font-size: 0.875rem;
		color: var(--color-text-muted);
	}

	@media (prefers-reduced-motion: reduce) {
		.card {
			transition: none;
		}
	}
</style>
