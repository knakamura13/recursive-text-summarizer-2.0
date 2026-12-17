<script lang="ts">
	import { onMount, tick } from 'svelte';
	import ErrorBanner from '$lib/components/common/ErrorBanner.svelte';
	import RunConfigFields from '$lib/components/common/RunConfigFields.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import { api, errorMessage, isAbortError } from '$lib/api/client';
	import type { DocumentDetail, Preflight, Run, RunConfig } from '$lib/api/types';
	import { formatCount, formatEta, stageLabel } from '$lib/format';
	import {
		FIELD_LABEL,
		fieldErrorsFrom,
		fieldLabel,
		isAdvancedField,
		noticeFieldErrors,
		PROVIDER_LABEL,
		validateRunConfig,
		type RunConfigErrors,
		type RunConfigField
	} from '$lib/runConfig';
	import { activity } from '$lib/stores/activity.svelte';
	import { llamacpp } from '$lib/stores/llamacpp.svelte';
	import { canSummarize, models } from '$lib/stores/models.svelte';
	import { openrouter } from '$lib/stores/openrouter.svelte';
	import { settings } from '$lib/stores/settings.svelte';

	interface Props {
		doc: DocumentDetail;
		onstarted: (run: Run) => void;
		/** Shown when the Document has Runs, to go back to the latest one. */
		oncancel?: () => void;
	}

	let { doc, onstarted, oncancel }: Props = $props();

	const PREFLIGHT_DELAY_MS = 350;
	const WINDOW_SOURCE: Record<NonNullable<Preflight['context_window_source']>, string> = {
		configured: 'as set in Advanced',
		model: 'reported by the model',
		assumed: 'assumed, as the model did not report its window'
	};

	let config = $state<RunConfig | null>(settings.value ? { ...settings.value.defaults } : null);
	let settingsError = $state<unknown>(null);
	let preflight = $state.raw<Preflight | null>(null);
	let preflightError = $state<unknown>(null);
	/** The config (as JSON) that `preflight`/`preflightError` answer. */
	let checkedKey = $state<string | null>(null);
	let submitting = $state(false);
	let submitError = $state<unknown>(null);
	let serverFieldErrors = $state<Record<string, string>>({});
	let startButton: HTMLButtonElement | undefined = $state();

	function loadSettings() {
		settingsError = null;
		settings.load().then(
			(value) => {
				config ??= { ...value.defaults };
			},
			(error: unknown) => (settingsError = error)
		);
	}

	onMount(() => {
		if (config === null) loadSettings();
		if (models.list.length === 0) void models.refresh();
		void openrouter.refresh();
		void llamacpp.refresh();
	});

	// Preselect the only sensible choice when the settings name no model.
	// An OpenRouter model name is typed, so nothing is preselected for it.
	$effect(() => {
		if (config && config.provider === 'ollama' && !config.model) {
			const first = models.list.find(canSummarize);
			if (first) config.model = first.name;
		}
		if (config && config.provider === 'llamacpp' && !config.model && llamacpp.models.length > 0) {
			config.model = llamacpp.models[0];
		}
	});

	// Once both local servers have answered, a default Ollama with nothing to run
	// gives way to the model llama-server serves. This decides once per form, so a
	// later choice of Ollama by the user stays.
	let providerDecided = false;
	let switchedFrom = $state<'ollama' | null>(null);
	$effect(() => {
		if (providerDecided || !config) return;
		if (config.provider !== 'ollama') {
			providerDecided = true;
			return;
		}
		const llamaSettled = llamacpp.health !== null || llamacpp.error !== null;
		if (!models.settled || models.loading || !llamaSettled || llamacpp.loading) return;
		providerDecided = true;
		if (models.list.some(canSummarize) || llamacpp.models.length === 0) return;
		config.provider = 'llamacpp';
		config.model = llamacpp.models[0];
		config.openrouter_upstream = '';
		switchedFrom = 'ollama';
	});

	// The note explains the automatic choice only, so any change of provider clears it.
	$effect(() => {
		if (switchedFrom && config?.provider !== 'llamacpp') switchedFrom = null;
	});

	/** Why the llama-server's names are unknown, for the model field and the reasons list. */
	const llamacppProblem = $derived(
		llamacpp.error
			? `Could not ask llama-server: ${llamacpp.error}`
			: llamacpp.health && !llamacpp.health.connected
				? llamacpp.health.message
				: null
	);

	const localErrors = $derived(config ? validateRunConfig(config, { requireModel: true }) : {});
	const valid = $derived(Object.keys(localErrors).length === 0);
	const configKey = $derived(config ? JSON.stringify(config) : null);
	const ready = $derived(doc.import_state === 'ready');
	const checked = $derived(configKey !== null && checkedKey === configKey);
	/** Messages about one field, from the rejected Start or the configuration check, shown at that field. */
	const reportedErrors = $derived<RunConfigErrors>({
		...(serverFieldErrors as RunConfigErrors),
		...(checked && preflight && !preflight.ok ? noticeFieldErrors(preflight.errors) : {})
	});
	/** Fields to fix, named in the reasons because Advanced, where most of them sit, may be collapsed. */
	const fieldsToFix = $derived.by((): RunConfigField[] => {
		// A missing model has its own reason, which says how to get one.
		const local = (Object.keys(localErrors) as RunConfigField[]).filter((field) => field !== 'model');
		const fields = new Set([...local, ...(Object.keys(reportedErrors) as RunConfigField[])]);
		return [...fields].filter((field) => FIELD_LABEL[field] !== undefined);
	});
	/** Errors of fields this form does not show. They still block Start, so the reasons spell them out. */
	const unshownErrors = $derived(
		Object.entries({ ...reportedErrors, ...localErrors })
			.filter(([field, message]) => message && FIELD_LABEL[field as RunConfigField] === undefined)
			.map(([field, message]) => `${fieldLabel(field)}: ${message}`)
	);
	const activeRun = $derived(activity.activeRun);

	$effect(() => {
		const key = configKey;
		if (key === null || !ready || !valid) return;
		const snapshot = JSON.parse(key) as RunConfig;
		const controller = new AbortController();
		const timer = setTimeout(() => {
			api.preflight(doc.document_id, snapshot, controller.signal).then(
				(result) => {
					preflight = result;
					preflightError = null;
					checkedKey = key;
				},
				(error: unknown) => {
					if (isAbortError(error)) return;
					preflight = null;
					preflightError = error;
					checkedKey = key;
				}
			);
		}, PREFLIGHT_DELAY_MS);
		return () => {
			clearTimeout(timer);
			controller.abort();
		};
	});

	$effect(() => {
		// Server-side field errors describe the submitted values only.
		void configKey;
		serverFieldErrors = {};
	});

	type Reason = { text: string; pending?: boolean } | { run: Run } | { fields: RunConfigField[] };

	const reasons = $derived.by((): Reason[] => {
		const list: Reason[] = [];
		if (doc.import_state === 'importing') list.push({ text: 'The Document is still importing.' });
		if (doc.import_state === 'failed') list.push({ text: 'The Import failed, so there is no text to summarize.' });
		if (config === null) return [...list, { text: 'Loading the default settings…', pending: true }];
		if (!config.model && config.provider === 'openrouter') {
			list.push({ text: 'Enter an OpenRouter model ID such as vendor/model.' });
		} else if (!config.model && config.provider === 'llamacpp') {
			list.push({
				text:
					llamacppProblem ??
					(llamacpp.health === null || llamacpp.loading
						? 'Asking llama-server which model it serves…'
						: llamacpp.models.length > 0
							? 'Choose a model.'
							: 'llama-server lists no model name this app can record. Start it with --alias <name>.'),
				pending: llamacppProblem === null && (llamacpp.health === null || llamacpp.loading)
			});
		} else if (!config.model) {
			list.push({
				text:
					models.list.length > 0
						? 'Choose a model.'
						: models.error
							? 'Choose a model once Ollama is reachable.'
							: models.loading
								? 'Loading installed models…'
								: 'No models are installed in Ollama. Install one with “ollama pull <model>”.',
				pending: models.loading
			});
		}
		if (config.provider === 'openrouter' && openrouter.keySet === false) {
			list.push({ text: openrouter.status?.message ?? 'The server has no OpenRouter API key.' });
		}
		if (activeRun) list.push({ run: activeRun });
		if (fieldsToFix.length > 0) list.push({ fields: fieldsToFix });
		for (const text of unshownErrors) list.push({ text });
		if (ready && valid && !activeRun) {
			if (!checked) list.push({ text: 'Checking the configuration…', pending: true });
			else if (preflightError) {
				list.push({ text: 'The configuration check failed: ' + errorMessage(preflightError) });
			}
			else if (preflight && !preflight.ok) {
				for (const error of preflight.errors) {
					// The missing key is already listed above, from the status check.
					if (error.code === 'openrouter_key_missing' && openrouter.keySet === false) continue;
					// A message about one field shows at that field, and the field is named above.
					if (error.field && FIELD_LABEL[error.field as RunConfigField] !== undefined) continue;
					list.push({ text: error.message });
				}
				if (preflight.errors.length === 0) list.push({ text: 'The configuration check did not pass.' });
			}
		}
		if (submitting) list.push({ text: 'Starting…', pending: true });
		return list;
	});

	function newIdempotencyKey(): string {
		if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
		return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('');
	}

	async function start(event: SubmitEvent) {
		event.preventDefault();
		if (reasons.length > 0 || config === null) return;
		submitting = true;
		submitError = null;
		try {
			const run = await api.createRun(doc.document_id, $state.snapshot(config), newIdempotencyKey());
			// The parent replaces this form with the new Run's status and moves focus there.
			onstarted(run);
		} catch (error) {
			submitError = error;
			serverFieldErrors = fieldErrorsFrom(error);
			submitting = false;
			// The button was disabled while starting, which dropped focus. Give it back.
			await tick();
			startButton?.focus();
		} finally {
			submitting = false;
		}
	}

	/** Moves focus to a field named in the reasons, opening Advanced when it is there. */
	function focusField(field: RunConfigField) {
		const element = document.getElementById(`start-${field}`);
		const details = element?.closest('details');
		if (details && !details.open) details.open = true;
		element?.focus();
	}
</script>

<form class="start-form" onsubmit={start} aria-labelledby="start-run-title" novalidate>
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

	{#if settingsError}
		<ErrorBanner error={settingsError} title="Could not load the default settings" onretry={loadSettings} />
	{/if}
	{#if switchedFrom}
		<p class="switched">
			{PROVIDER_LABEL[switchedFrom]} has no model to run, so this Run uses the model llama-server serves.
		</p>
	{/if}
	{#if models.error && config?.provider === 'ollama'}
		<ErrorBanner error={models.error} title="Could not list the installed models" onretry={() => models.refresh()} />
	{/if}

	{#if openrouter.error && config?.provider === 'openrouter'}
		<ErrorBanner
			error={openrouter.error}
			title="Could not check for an OpenRouter key"
			onretry={() => openrouter.refresh()}
		/>
	{/if}

	{#if config}
		<!-- The missing OpenRouter key blocks Start, so the reasons below say it, once. -->
		<RunConfigFields
			bind:config
			models={models.list}
			errors={localErrors}
			{reportedErrors}
			disabled={submitting}
			llamacppModels={llamacpp.models}
			{llamacppProblem}
			idPrefix="start"
		/>
	{/if}

	<section class="preflight" aria-live="polite" aria-label="Configuration check">
		{#if !ready}
			<!-- The reasons list explains why nothing is checked. -->
		{:else if !valid}
			<p class="muted">The configuration is checked once every setting is valid.</p>
		{:else if !checked}
			<p class="muted"><Spinner size="sm" label="" /> Checking the configuration…</p>
		{:else if preflightError}
			<ErrorBanner error={preflightError} title="The configuration check failed" />
		{:else if preflight}
			<dl class="facts">
				{#if preflight.selected_strategy}
					<div><dt>Strategy</dt><dd>{preflight.selected_strategy === 'direct' ? 'Direct' : 'Hierarchical'}</dd></div>
				{/if}
				{#if preflight.context_window_tokens !== null}
					<div>
						<dt>Context window</dt>
						<dd>
							{formatCount(preflight.context_window_tokens)} tokens{#if preflight.context_window_source},
								{preflight.context_window_source === 'model' && preflight.provider === 'openrouter'
									? 'listed by OpenRouter'
									: preflight.context_window_source === 'model' && preflight.provider === 'llamacpp'
										? 'per request on llama-server'
										: WINDOW_SOURCE[preflight.context_window_source]}{/if}
						</dd>
					</div>
				{/if}
				{#if preflight.document_tokens !== null}
					<div>
						<dt>Document</dt>
						<dd>
							about {formatCount(preflight.document_tokens)} tokens{#if preflight.token_counts_estimated}{' '}(upper bound){/if}
						</dd>
					</div>
				{/if}
				<!-- Direct reads the whole Document in one call, so there are no segments to count. -->
				{#if preflight.estimated_leaf_count !== null && preflight.selected_strategy !== 'direct'}
					<div><dt>Segments</dt><dd>about {formatCount(preflight.estimated_leaf_count)}</dd></div>
				{/if}
				{#if preflight.estimated_model_calls !== null}
					<div><dt>Model calls</dt><dd>about {formatCount(preflight.estimated_model_calls)}</dd></div>
				{/if}
				{#if preflight.estimated_seconds != null}
					<div title="At the pace earlier Runs of this model measured">
						<dt>Time</dt><dd data-testid="preflight-time">{formatEta(preflight.estimated_seconds).replace(/ left$/, '')}</dd>
					</div>
				{/if}
			</dl>
			{#if preflight.warnings.length > 0}
				<ul class="notices">
					{#each preflight.warnings as warning (warning.code + warning.message)}
						<li class="warning">{warning.message}</li>
					{/each}
				</ul>
			{/if}
		{/if}
	</section>

	{#if submitError}
		<ErrorBanner error={submitError} title="The Run did not start" ondismiss={() => (submitError = null)} />
	{/if}

	<div class="submit">
		<button
			bind:this={startButton}
			type="submit"
			class="button primary"
			disabled={reasons.length > 0}
			title="Start summarizing this Document with these settings"
			aria-describedby="start-reasons"
		>
			{submitting ? 'Starting…' : 'Start Run'}
		</button>
		<ul class="reasons" id="start-reasons" aria-live="polite">
			{#each reasons as reason, i (i)}
				{#if 'run' in reason}
					<li class="blocked">
						Another Run is active:
						<a title="Open the Run that is active now" href="/documents/{encodeURIComponent(reason.run.document_id)}?run={encodeURIComponent(reason.run.run_id)}"
							>{reason.run.document_title}</a
						>{#if reason.run.progress?.stage}{`, ${stageLabel(reason.run.progress.stage)}`}{/if}{#if reason.run.progress?.eta_seconds != null}{`, ${formatEta(reason.run.progress.eta_seconds)}`}{/if}.
						Only one Run can be active at a time.
					</li>
				{:else if 'fields' in reason}
					<li>
						Fix {reason.fields.length === 1 ? 'this setting' : 'these settings'}:
						{#each reason.fields as field, index (field)}{index > 0 ? ', ' : ''}<button
								type="button"
								class="field-link"
								title="Go to {FIELD_LABEL[field]}"
								onclick={() => focusField(field)}>{FIELD_LABEL[field]}</button
							>{isAdvancedField(field) ? ' in Advanced' : ''}{/each}.
					</li>
				{:else}
					<li class:pending={reason.pending}>{reason.text}</li>
				{/if}
			{/each}
		</ul>
	</div>
</form>

<style>
	.start-form {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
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

	.preflight:empty {
		display: none;
	}

	.switched {
		margin: 0;
		color: var(--color-text-muted);
		font-size: 0.9rem;
	}

	.muted {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		margin: 0;
		color: var(--color-text-muted);
		font-size: 0.9rem;
	}

	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(min(100%, 11rem), 1fr));
		gap: var(--space-2) var(--space-4);
		margin: 0;
	}

	.facts dt {
		font-size: 0.75rem;
		color: var(--color-text-muted);
	}

	.facts dd {
		margin: 0;
	}

	.notices {
		margin: var(--space-2) 0 0;
		padding: 0;
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: var(--space-1);
	}

	.warning {
		padding: var(--space-2);
		border-radius: var(--radius-sm);
		background: var(--color-amber-soft);
		font-size: 0.9rem;
	}

	.submit {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--space-2);
	}

	.reasons {
		margin: 0;
		padding-left: 1.1rem;
		font-size: 0.9rem;
		color: var(--color-text-muted);
	}

	.reasons:empty {
		display: none;
	}

	.reasons .pending {
		font-style: italic;
	}

	.blocked {
		color: var(--color-text);
	}

	/* A field named in the reasons, styled as a link that moves focus to it. */
	.field-link {
		padding: 0;
		border: 0;
		background: none;
		color: var(--color-text);
		font: inherit;
		text-decoration: underline;
		text-decoration-color: var(--color-border-strong);
		text-underline-offset: 0.18em;
		cursor: pointer;
		transition: text-decoration-color 120ms ease;
	}

	.field-link:hover {
		text-decoration-color: var(--color-accent);
	}

	.field-link:active {
		opacity: 0.7;
	}
</style>
