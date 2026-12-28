<script lang="ts">
	import type { OllamaModel, ProviderName, RunConfig } from '$lib/api/types';
	import {
		ADVANCED_FIELDS,
		FIELD_LABEL,
		fieldLabel,
		type NumericRunConfigField,
		type RunConfigErrors,
		type RunConfigField
	} from '$lib/runConfig';
	import { canSummarize } from '$lib/stores/models.svelte';

	// Edits a RunConfig in place: provider, model, target words, strategy,
	// verification, and an Advanced section. Empty "automatic" fields hold null.
	let {
		config = $bindable(),
		models = [],
		errors = {},
		reportedErrors = {},
		revealErrors = false,
		disabled = false,
		openrouterKeyProblem = null,
		llamacppModels = [],
		llamacppProblem = null,
		inSettings = false,
		idPrefix
	}: {
		config: RunConfig;
		/** Installed models for the select; a configured model that is missing stays selectable. */
		models?: OllamaModel[];
		/** Names the saved llama-server serves; a configured name it no longer serves stays selectable. */
		llamacppModels?: string[];
		/** Why the served names are unknown, such as an unreachable llama-server; null when known. */
		llamacppProblem?: string | null;
		/**
		 * The form's own checks of the values. A field shows its message once the
		 * user has changed or left that field, or once `revealErrors` is set.
		 */
		errors?: RunConfigErrors;
		/** Messages from the server or the configuration check, shown at once. */
		reportedErrors?: RunConfigErrors;
		/** Shows every message of `errors`, for example after an attempt to save. */
		revealErrors?: boolean;
		disabled?: boolean;
		/** Why OpenRouter cannot run, shown at the Provider field while it is chosen; null for none. */
		openrouterKeyProblem?: string | null;
		/** On the Settings page the server addresses are above, so the hints say so. */
		inSettings?: boolean;
		idPrefix: string;
	} = $props();

	const openrouter = $derived(config.provider === 'openrouter');
	const llamacpp = $derived(config.provider === 'llamacpp');

	// A model name belongs to one provider, and an upstream pin only to
	// OpenRouter, so changing the provider swaps both for what was last entered
	// for the other provider (empty at first) instead of carrying them across.
	const remembered: Record<ProviderName, { model: string; upstream: string }> = {
		ollama: { model: '', upstream: '' },
		llamacpp: { model: '', upstream: '' },
		openrouter: { model: '', upstream: '' },
		// Only a study summary uses Claude, and it has a form of its own.
		anthropic: { model: '', upstream: '' }
	};

	function setProvider(provider: ProviderName) {
		if (config.provider === provider) return;
		remembered[config.provider] = { model: config.model, upstream: config.openrouter_upstream };
		config.provider = provider;
		config.model = remembered[provider].model;
		config.openrouter_upstream = provider === 'openrouter' ? remembered[provider].upstream : '';
	}

	// Fields the user has changed or left. A field's own check stays quiet until
	// then, so a form that has just opened shows no errors.
	let touched = $state<Partial<Record<RunConfigField, true>>>({});

	function markTouched(event: Event) {
		const target = event.target;
		if (!(target instanceof HTMLElement) || !target.id.startsWith(`${idPrefix}-`)) return;
		const field = target.id.slice(idPrefix.length + 1) as RunConfigField;
		if (FIELD_LABEL[field] !== undefined && !touched[field]) touched[field] = true;
	}

	/** The message each field shows now: its own check once touched, else a reported one. */
	const shown = $derived.by((): RunConfigErrors => {
		const result: RunConfigErrors = { ...reportedErrors };
		for (const [field, message] of Object.entries(errors) as [RunConfigField, string | undefined][]) {
			if (message && (revealErrors || touched[field])) result[field] = message;
		}
		return result;
	});

	interface AdvancedField {
		field: NumericRunConfigField;
		hint: string;
		step?: string;
		placeholder?: string;
	}

	const ADVANCED_DETAILS: Record<(typeof ADVANCED_FIELDS)[number], Omit<AdvancedField, 'field'>> = {
		context_window: { hint: 'Empty: use the model’s own window.', placeholder: 'Automatic' },
		max_output_tokens: { hint: 'Longest answer per model call.' },
		max_concurrency: { hint: 'Calls sent to Ollama at the same time.' },
		timeout_seconds: { hint: 'How long one model call may take.', step: 'any' },
		max_retries: { hint: 'For connection errors and timeouts.' },
		max_repair_passes: { hint: 'Rewrites of summary sentences that fail verification.' },
		chunk_tokens: { hint: 'Empty: fit segments to the context window.', placeholder: 'Automatic' },
		max_merge_children: { hint: 'Empty: as many as fit the context window.', placeholder: 'Automatic' }
	};

	const ADVANCED: AdvancedField[] = ADVANCED_FIELDS.map((field) => ({ field, ...ADVANCED_DETAILS[field] }));

	function hintFor(item: AdvancedField): string {
		if (openrouter) {
			if (item.field === 'context_window') {
				return 'Empty: use the window OpenRouter lists for the model.';
			}
			if (item.field === 'max_concurrency') return 'Calls sent to OpenRouter at the same time.';
		}
		if (llamacpp) {
			if (item.field === 'context_window') {
				return 'Empty: use llama-server’s context per request (its -c divided by its slots).';
			}
			if (item.field === 'max_concurrency') {
				return 'Calls sent to llama-server at the same time. It answers one per slot (-np).';
			}
		}
		return item.hint;
	}

	interface Check {
		field: 'verify' | 'strict_numbers' | 'strict_names' | 'preserve_sections';
		hint: string;
	}

	const CHECKS: Check[] = [
		{
			field: 'verify',
			hint: 'Checks every summary sentence against the source and removes the unsupported ones.'
		},
		{
			field: 'strict_numbers',
			hint: 'Numbers stay as the source writes them. Off, a summary may round or omit them.'
		},
		{
			field: 'strict_names',
			hint: 'Multi-word names stay as the source writes them. Off, a summary may shorten them.'
		},
		{
			field: 'preserve_sections',
			hint: 'For a Document with headings, also writes verified prose for each section. This adds model calls.'
		}
	];

	const installed = $derived(models.some((model) => model.name === config.model));
	const served = $derived(llamacppModels.includes(config.model));

	const modelHint = $derived(
		openrouter
			? 'An OpenRouter model ID, for example meta-llama/llama-3.3-70b-instruct.'
			: llamacpp
				? (llamacppProblem ?? 'The name llama-server serves, as set by its --alias.')
				: 'A model installed in Ollama. Embedding models are not listed.'
	);
	const TARGET_HINT = 'The final summary aims for about this many words.';
	const STRATEGY_HINT = 'Automatic picks Direct when the Document fits the context window.';

	// The user opens and closes Advanced. It opens by itself when one of its
	// fields starts to show an error, so that error is never hidden.
	let advancedOpen = $state(false);
	const advancedInvalid = $derived(ADVANCED_FIELDS.some((field) => shown[field]));
	$effect(() => {
		if (advancedInvalid) advancedOpen = true;
	});

	const keyMissing = $derived(openrouter && openrouterKeyProblem !== null);

	/** Shown errors of fields this form has no control for, listed below it so none is silent. */
	const unshownErrors = $derived(
		(Object.entries(shown) as [RunConfigField, string | undefined][]).filter(
			([field, message]) => message && FIELD_LABEL[field] === undefined
		)
	);

	function describedBy(field: keyof RunConfigErrors, hasHint = true): string | undefined {
		const ids: string[] = [];
		if (hasHint) ids.push(`${idPrefix}-${field}-hint`);
		if (shown[field]) ids.push(`${idPrefix}-${field}-error`);
		if (field === 'model' && keyMissing) ids.push(`${idPrefix}-openrouter-key`);
		return ids.length > 0 ? ids.join(' ') : undefined;
	}
</script>

{#snippet error(field: keyof RunConfigErrors)}
	{#if shown[field]}
		<p class="field-error" id="{idPrefix}-{field}-error">{shown[field]}</p>
	{/if}
{/snippet}

{#snippet settingsPlace()}
	{#if inSettings}above{:else}saved in <a href="/settings" title="Open Settings to change the address">Settings</a>{/if}
{/snippet}

<!-- Change and focusout bubble here from every control, which marks it touched. -->
<div class="run-config" onchange={markTouched} onfocusout={markTouched}>
	<div class="basic">
		<div class="field">
			<label for="{idPrefix}-provider">{FIELD_LABEL.provider}</label>
			<select
				id="{idPrefix}-provider"
				value={config.provider}
				onchange={(event) => setProvider(event.currentTarget.value as ProviderName)}
				{disabled}
				title="Where the model calls of a Run go"
				aria-describedby="{idPrefix}-provider-hint"
			>
				<option value="ollama">Ollama</option>
				<option value="llamacpp">llama.cpp (llama-server)</option>
				<option value="openrouter">OpenRouter (hosted)</option>
			</select>
			<p class="field-hint" id="{idPrefix}-provider-hint">
				{#if config.provider === 'ollama'}
					Runs on the Ollama address {@render settingsPlace()}.
				{:else if config.provider === 'llamacpp'}
					Runs on the llama-server address {@render settingsPlace()}, with the model it serves.
				{:else}
					The Document’s text is sent to OpenRouter, which bills each request.
				{/if}
			</p>
			{#if keyMissing}
				<p class="field-error" id="{idPrefix}-openrouter-key" role="alert">{openrouterKeyProblem}</p>
			{/if}
		</div>

		<div class="field" class:span={openrouter}>
			<label for="{idPrefix}-model">{FIELD_LABEL.model}</label>
			{#if openrouter}
				<input
					id="{idPrefix}-model"
					type="text"
					autocomplete="off"
					spellcheck="false"
					placeholder="vendor/model"
					bind:value={config.model}
					{disabled}
					title={modelHint}
					aria-invalid={shown.model ? 'true' : undefined}
					aria-describedby={describedBy('model')}
				/>
			{:else if llamacpp}
				<select
					id="{idPrefix}-model"
					bind:value={config.model}
					{disabled}
					title={modelHint}
					aria-invalid={shown.model ? 'true' : undefined}
					aria-describedby={describedBy('model')}
				>
					<option value="">Choose a model</option>
					{#if config.model && !served}
						<option value={config.model}>{config.model} (not served now)</option>
					{/if}
					{#each llamacppModels as name (name)}
						<option value={name}>{name}</option>
					{/each}
				</select>
			{:else}
				<select
					id="{idPrefix}-model"
					bind:value={config.model}
					{disabled}
					title={modelHint}
					aria-invalid={shown.model ? 'true' : undefined}
					aria-describedby={describedBy('model')}
				>
					<option value="">Choose a model</option>
					{#if config.model && !installed}
						<option value={config.model}>{config.model} (not installed)</option>
					{/if}
					{#each models.filter(canSummarize) as model (model.name)}
						<option value={model.name}>
							{model.name}{model.parameter_size ? ` (${model.parameter_size})` : ''}
						</option>
					{/each}
				</select>
			{/if}
			<p class="field-hint" id="{idPrefix}-model-hint">{modelHint}</p>
			{@render error('model')}
		</div>

		{#if openrouter}
			<div class="field">
				<label for="{idPrefix}-openrouter_upstream">{FIELD_LABEL.openrouter_upstream} (optional)</label>
				<input
					id="{idPrefix}-openrouter_upstream"
					type="text"
					autocomplete="off"
					spellcheck="false"
					placeholder="Any"
					bind:value={config.openrouter_upstream}
					{disabled}
					title="Send every request only to this OpenRouter provider"
					aria-invalid={shown.openrouter_upstream ? 'true' : undefined}
					aria-describedby={describedBy('openrouter_upstream')}
				/>
				<p class="field-hint" id="{idPrefix}-openrouter_upstream-hint">
					Send every request only to this provider, for example deepinfra, and never fall back.
				</p>
				{@render error('openrouter_upstream')}
			</div>
		{/if}

		<div class="field">
			<label for="{idPrefix}-target_words">{FIELD_LABEL.target_words}</label>
			<input
				id="{idPrefix}-target_words"
				type="number"
				inputmode="numeric"
				min="25"
				max="5000"
				step="1"
				bind:value={config.target_words}
				{disabled}
				title={TARGET_HINT}
				aria-invalid={shown.target_words ? 'true' : undefined}
				aria-describedby={describedBy('target_words')}
			/>
			<p class="field-hint" id="{idPrefix}-target_words-hint">{TARGET_HINT}</p>
			{@render error('target_words')}
		</div>

		<div class="field">
			<label for="{idPrefix}-strategy">{FIELD_LABEL.strategy}</label>
			<select
				id="{idPrefix}-strategy"
				bind:value={config.strategy}
				{disabled}
				title={STRATEGY_HINT}
				aria-describedby="{idPrefix}-strategy-hint"
			>
				<option value="auto">Automatic</option>
				<option value="direct">Direct (whole Document in one call)</option>
				<option value="hierarchical">Hierarchical (segments, then merges)</option>
			</select>
			<p class="field-hint" id="{idPrefix}-strategy-hint">{STRATEGY_HINT}</p>
		</div>

		{#each CHECKS as check (check.field)}
			<div class="check span">
				<label class="checkbox-field" title={check.hint}>
					<input
						id="{idPrefix}-{check.field}"
						type="checkbox"
						bind:checked={config[check.field]}
						{disabled}
						aria-describedby="{idPrefix}-{check.field}-hint"
					/>
					<span>{FIELD_LABEL[check.field]}</span>
				</label>
				<p class="field-hint" id="{idPrefix}-{check.field}-hint">{check.hint}</p>
			</div>
		{/each}
	</div>

	<details class="advanced" bind:open={advancedOpen}>
		<summary title={advancedOpen ? 'Hide the advanced settings' : 'Show the advanced settings'}>Advanced</summary>
		<div class="grid">
			{#each ADVANCED as item (item.field)}
				<div class="field">
					<label for="{idPrefix}-{item.field}">{FIELD_LABEL[item.field]}</label>
					<input
						id="{idPrefix}-{item.field}"
						type="number"
						inputmode={item.step ? 'decimal' : 'numeric'}
						step={item.step ?? '1'}
						placeholder={item.placeholder}
						bind:value={config[item.field]}
						{disabled}
						title={hintFor(item)}
						aria-invalid={shown[item.field] ? 'true' : undefined}
						aria-describedby={describedBy(item.field)}
					/>
					<p class="field-hint" id="{idPrefix}-{item.field}-hint">{hintFor(item)}</p>
					{@render error(item.field)}
				</div>
			{/each}
		</div>
	</details>

	{#each unshownErrors as [field, message] (field)}
		<p class="field-error" role="alert">{fieldLabel(field)}: {message}</p>
	{/each}
</div>

<style>
	.run-config {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
	}

	.basic {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
		gap: var(--space-4);
		align-items: start;
	}

	.check.span,
	.field.span {
		grid-column: 1 / -1;
	}

	.check {
		display: flex;
		flex-direction: column;
	}

	.check .checkbox-field {
		align-self: flex-start;
	}

	/* The hint lines up with the label text, past the 1.25rem box and its gap. */
	.check .field-hint {
		margin: calc(-1 * var(--space-2)) 0 0;
		padding-left: calc(1.25rem + var(--space-3));
	}

	.advanced {
		border: 1px solid var(--color-border);
		border-radius: var(--radius-md);
		padding: 0 var(--space-4);
	}

	summary {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		min-height: var(--touch-target);
		font-weight: 600;
		cursor: pointer;
		list-style: none;
		transition: color 120ms ease;
	}

	summary::-webkit-details-marker {
		display: none;
	}

	/* A chevron that points down while open, since display: flex drops the native marker. */
	summary::before {
		content: '';
		width: 0.45rem;
		height: 0.45rem;
		border-right: 2px solid currentColor;
		border-bottom: 2px solid currentColor;
		transform: rotate(-45deg);
		transition: transform 120ms ease;
	}

	.advanced[open] > summary::before {
		transform: rotate(45deg);
	}

	summary:hover {
		color: var(--color-accent);
	}

	summary:active {
		opacity: 0.7;
	}

	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
		gap: var(--space-4);
		padding-bottom: var(--space-4);
	}

	@media (prefers-reduced-motion: reduce) {
		summary,
		summary::before {
			transition: none;
		}
	}
</style>
