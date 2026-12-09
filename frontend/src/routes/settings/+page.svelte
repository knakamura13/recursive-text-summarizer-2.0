<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { api, errorMessage } from '$lib/api/client';
	import type { LlamaCppHealth, OllamaHealth, ProviderName, RunConfig } from '$lib/api/types';
	import EmptyState from '$lib/components/common/EmptyState.svelte';
	import ErrorBanner from '$lib/components/common/ErrorBanner.svelte';
	import RunConfigFields from '$lib/components/common/RunConfigFields.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import ServerAddress from '$lib/components/settings/ServerAddress.svelte';
	import { formatBytes, formatCount, formatRelativeTime } from '$lib/format';
	import { fieldErrorsFrom, runConfigPatch, validateRunConfig } from '$lib/runConfig';
	import { llamacpp } from '$lib/stores/llamacpp.svelte';
	import { canSummarize, models } from '$lib/stores/models.svelte';
	import { openrouter } from '$lib/stores/openrouter.svelte';
	import { settings } from '$lib/stores/settings.svelte';
	import { toasts } from '$lib/stores/toasts.svelte';

	let loadError = $state.raw<unknown>(null);

	let health = $state.raw<OllamaHealth | null>(null);
	let healthError = $state.raw<unknown>(null);
	let llamaHealth = $state.raw<LlamaCppHealth | null>(null);
	let llamaHealthError = $state.raw<unknown>(null);

	let draft = $state<RunConfig | null>(null);
	let saving = $state(false);
	let saveError = $state.raw<unknown>(null);
	let serverErrors = $state.raw<Record<string, string>>({});
	let savedOnce = $state(false);
	/** Set by an attempt to save invalid defaults, so every field shows its error. */
	let saveAttempted = $state(false);
	let defaultsForm: HTMLFormElement | undefined = $state();

	const saved = $derived(settings.value);
	const clientErrors = $derived(draft ? validateRunConfig(draft) : {});
	const patch = $derived(saved && draft ? runConfigPatch(saved.defaults, draft) : null);
	const invalid = $derived(Object.keys(clientErrors).length > 0);
	const llamacppProblem = $derived(
		llamacpp.error
			? `Could not ask llama-server: ${llamacpp.error}`
			: llamacpp.health && !llamacpp.health.connected
				? llamacpp.health.message
				: null
	);

	async function load() {
		loadError = null;
		try {
			const value = await settings.load();
			draft = { ...value.defaults };
		} catch (error) {
			loadError = error;
			return;
		}
		void checkHealth();
		void checkLlama();
		void models.refresh();
		void openrouter.refresh();
	}

	onMount(() => {
		void load();
	});

	async function checkHealth(hostToTest?: string) {
		healthError = null;
		try {
			health = await api.ollamaHealth(hostToTest);
		} catch (error) {
			health = null;
			healthError = error;
		}
	}

	/** Checks a typed llama-server address, or the saved one (which also refreshes the Run form's list). */
	async function checkLlama(hostToTest?: string) {
		llamaHealthError = null;
		try {
			if (hostToTest === undefined) {
				await llamacpp.refresh();
				if (llamacpp.error) throw new Error(llamacpp.error);
				llamaHealth = llamacpp.health;
			} else {
				llamaHealth = await api.llamacppHealth(hostToTest);
			}
		} catch (error) {
			llamaHealth = null;
			llamaHealthError = error;
		}
	}

	async function saveOllamaHost(address: string) {
		healthError = null;
		try {
			const value = await settings.save({ ollama_host: address });
			toasts.success('Ollama address saved.');
			void models.refresh();
			return { address: value.ollama_host };
		} catch (error) {
			const fieldError = fieldErrorsFrom(error).ollama_host;
			if (fieldError) return { fieldError };
			healthError = error;
			return { address };
		}
	}

	async function saveLlamaHost(address: string) {
		llamaHealthError = null;
		try {
			const value = await settings.save({ llamacpp_host: address });
			toasts.success('llama-server address saved.');
			void checkLlama();
			return { address: value.llamacpp_host };
		} catch (error) {
			const fieldError = fieldErrorsFrom(error).llamacpp_host;
			if (fieldError) return { fieldError };
			llamaHealthError = error;
			return { address };
		}
	}

	let savingModel = $state<string | null>(null);

	async function makeDefault(provider: ProviderName, name: string) {
		savingModel = name;
		try {
			// A model name belongs to one provider, so making it the default selects that provider too.
			await settings.save({ defaults: { provider, model: name } });
			if (draft) {
				draft.provider = provider;
				draft.model = name;
				draft.openrouter_upstream = '';
			}
			toasts.success(`${name} is now the default model.`);
		} catch (error) {
			toasts.error(`Could not change the default model: ${errorMessage(error)}`);
		} finally {
			savingModel = null;
		}
	}

	async function saveDefaults(event: SubmitEvent) {
		event.preventDefault();
		if (!draft || !saved) return;
		if (invalid) {
			saveAttempted = true;
			await tick();
			const field = defaultsForm?.querySelector<HTMLElement>('[aria-invalid="true"]');
			// The field may sit in the collapsed Advanced section.
			const details = field?.closest('details');
			if (details && !details.open) details.open = true;
			field?.focus();
			return;
		}
		const update = runConfigPatch(saved.defaults, draft);
		if (!update) return;
		saving = true;
		saveError = null;
		serverErrors = {};
		try {
			const value = await settings.save({ defaults: update });
			draft = { ...value.defaults };
			savedOnce = true;
			toasts.success('Run defaults saved.');
		} catch (error) {
			saveError = error;
			serverErrors = fieldErrorsFrom(error);
		} finally {
			saving = false;
		}
	}
</script>

<svelte:head>
	<title>Settings · Recursive Summarizer</title>
</svelte:head>

<div class="settings">
	<h1>Settings</h1>

	{#if loadError}
		<ErrorBanner title="Settings could not be loaded" error={loadError} onretry={load} />
	{:else if !draft}
		<div class="loading"><Spinner size="lg" label="Loading settings" /></div>
	{:else}
		<section aria-labelledby="ollama-heading">
			<h2 id="ollama-heading">Ollama</h2>
			<ServerAddress
				id="ollama-host"
				label="Ollama address"
				hint="Where Ollama runs. Runs with the Ollama provider send their model calls here."
				placeholder="http://localhost:11434"
				saved={saved?.ollama_host ?? ''}
				test={checkHealth}
				save={saveOllamaHost}
			>
				{#snippet status()}
					{#if healthError}
						<ErrorBanner error={healthError} />
					{:else if health}
						<p class={health.connected ? 'ok' : 'bad'}>
							{health.connected
								? `Connected to Ollama${health.version ? ` ${health.version}` : ''} at ${health.host}.`
								: health.message}
						</p>
					{/if}
				{/snippet}
			</ServerAddress>
		</section>

		<section aria-labelledby="models-heading">
			<div class="section-head">
				<h2 id="models-heading">Installed models</h2>
				<button
					type="button"
					class="button small"
					disabled={models.loading}
					title="Ask Ollama again which models are installed"
					onclick={() => models.refresh()}
				>
					{#if models.loading}<Spinner size="sm" label="" />{/if}
					Refresh
				</button>
			</div>
			{#if models.error && health && !health.connected}
				<!-- The Ollama section above already says why. -->
				<p class="muted">Installed models are listed once Ollama is reachable.</p>
			{:else if models.error}
				<ErrorBanner error={models.error} onretry={() => models.refresh()} />
			{:else if models.list.length === 0 && !models.loading}
				<EmptyState
					headingLevel={3}
					title="No models installed"
					message="Install one with “ollama pull <model>”, then refresh."
				/>
			{/if}
			{#if models.list.length > 0}
				<ul class="models">
					{#each models.list as model (model.name)}
						<li>
							<div class="model-text">
								<span class="model-name">{model.name}</span>
								<span class="model-meta">
									{[
										model.parameter_size,
										model.family,
										model.quantization,
										model.size_bytes === null ? null : formatBytes(model.size_bytes),
										model.modified_at ? `updated ${formatRelativeTime(model.modified_at)}` : null
									]
										.filter(Boolean)
										.join(', ')}
								</span>
							</div>
							{#if saved?.defaults.provider === 'ollama' && saved.defaults.model === model.name}
								<span class="default-tag">Default</span>
							{:else if !canSummarize(model)}
								<span class="model-note">Embedding model</span>
							{:else}
								<button
									type="button"
									class="button small"
									aria-label="Use as default: {model.name}"
									title="New Runs use this model on Ollama"
									disabled={savingModel !== null}
									onclick={() => makeDefault('ollama', model.name)}
								>
									{#if savingModel === model.name}<Spinner size="sm" label="" />{/if}
									Use as default
								</button>
							{/if}
						</li>
					{/each}
				</ul>
			{/if}
		</section>

		<section aria-labelledby="llamacpp-heading">
			<h2 id="llamacpp-heading">llama.cpp</h2>
			<ServerAddress
				id="llamacpp-host"
				label="llama-server address"
				hint="Where your llama-server runs. Runs with the llama.cpp provider send their model calls here."
				placeholder="http://127.0.0.1:8080"
				saved={saved?.llamacpp_host ?? ''}
				test={checkLlama}
				save={saveLlamaHost}
			>
				{#snippet status()}
					{#if llamaHealthError}
						<ErrorBanner error={llamaHealthError} onretry={() => checkLlama()} />
					{:else if llamaHealth}
						<p class={llamaHealth.connected ? 'ok' : 'bad'}>{llamaHealth.message}</p>
					{:else}
						<p class="muted">Checking the connection…</p>
					{/if}
				{/snippet}
			</ServerAddress>
			{#if llamaHealth?.connected && llamaHealth.models.length > 0}
				<ul class="models" aria-label="Models llama-server serves">
					{#each llamaHealth.models as name (name)}
						<li>
							<div class="model-text">
								<span class="model-name">{name}</span>
								{#if llamaHealth.context_length !== null}
									<span class="model-meta">
										{formatCount(llamaHealth.context_length)} tokens per request
									</span>
								{/if}
							</div>
							{#if saved?.defaults.provider === 'llamacpp' && saved.defaults.model === name}
								<span class="default-tag">Default</span>
							{:else}
								<button
									type="button"
									class="button small"
									aria-label="Use as default: {name} on llama-server"
									title="New Runs use this model on llama-server"
									disabled={savingModel !== null}
									onclick={() => makeDefault('llamacpp', name)}
								>
									{#if savingModel === name}<Spinner size="sm" label="" />{/if}
									Use as default
								</button>
							{/if}
						</li>
					{/each}
				</ul>
			{/if}
			<p class="muted">
				Start llama-server yourself with the model to run, for example
				<code>llama-server -m model.gguf --alias my-model --jinja -c 32768</code>. Runs use the
				name set by <code>--alias</code>, and each request gets its <code>-c</code> context divided
				by its slots (<code>-np</code>).
			</p>
		</section>

		<section aria-labelledby="openrouter-heading">
			<div class="section-head">
				<h2 id="openrouter-heading">OpenRouter</h2>
				<button
					type="button"
					class="button small"
					title="Ask the server again whether it has an OpenRouter API key"
					onclick={() => openrouter.refresh()}
				>
					Check again
				</button>
			</div>
			<div class="health" aria-live="polite">
				{#if openrouter.error}
					<ErrorBanner error={openrouter.error} onretry={() => openrouter.refresh()} />
				{:else if openrouter.status}
					<p class={openrouter.status.key_set ? 'ok' : 'bad'}>{openrouter.status.message}</p>
				{:else}
					<p class="muted">Checking for an API key…</p>
				{/if}
			</div>
			<p class="muted">
				The key is read from the server’s environment only. It is never saved in these settings or
				in a Run. OpenRouter sends the Document’s text to a third party and bills each request, so
				give the key a spend cap.
			</p>
		</section>

		<section aria-labelledby="defaults-heading">
			<h2 id="defaults-heading">Run defaults</h2>
			<p class="muted">New Runs start with these settings. Each Run can change them.</p>
			<form bind:this={defaultsForm} class="defaults" novalidate onsubmit={saveDefaults}>
				<RunConfigFields
					bind:config={draft}
					models={models.list}
					errors={clientErrors}
					reportedErrors={serverErrors}
					revealErrors={saveAttempted}
					disabled={saving}
					openrouterKeyProblem={openrouter.keySet === false ? (openrouter.status?.message ?? null) : null}
					llamacppModels={llamacpp.models}
					{llamacppProblem}
					inSettings
					idPrefix="defaults"
				/>
				{#if saveError}
					<ErrorBanner title="The defaults were not saved" error={saveError} />
				{/if}
				<div class="form-actions">
					<p class="save-state" aria-live="polite">
						{#if patch}
							Unsaved changes
						{:else if savedOnce}
							All changes saved
						{/if}
					</p>
					<button
						type="button"
						class="button"
						disabled={saving || !patch}
						title="Go back to the saved defaults"
						onclick={() => {
							if (saved) draft = { ...saved.defaults };
							serverErrors = {};
							saveError = null;
							saveAttempted = false;
						}}>Discard changes</button
					>
					<button
						type="submit"
						class="button primary"
						disabled={saving || !patch}
						title="Save these settings as the defaults for new Runs"
					>
						{#if saving}<Spinner size="sm" label="" />{/if}
						Save defaults
					</button>
				</div>
			</form>
		</section>
	{/if}
</div>

<style>
	.settings {
		display: flex;
		flex-direction: column;
		gap: var(--space-6);
		max-width: 48rem;
		margin: 0 auto;
		padding: var(--space-8) var(--space-6) var(--space-8);
	}

	section {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
		padding: var(--space-5);
		border: 1px solid var(--color-border);
		border-radius: var(--radius-lg);
		background: var(--color-surface-elevated);
	}

	.loading {
		display: flex;
		justify-content: center;
		padding: var(--space-8);
		color: var(--color-text-muted);
	}

	.ok {
		color: var(--color-success);
		font-weight: 500;
	}

	.bad {
		color: var(--color-danger);
		font-weight: 500;
	}

	.muted {
		color: var(--color-text-muted);
	}

	.section-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-3);
	}

	.models {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
	}

	.models li {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2) var(--space-3);
		padding: var(--space-3) 0;
	}

	.models li + li {
		border-top: 1px solid var(--color-border);
	}

	.model-text {
		display: flex;
		flex-direction: column;
		min-width: 0;
	}

	.model-name {
		font-weight: 600;
		font-family: var(--font-mono);
		font-size: 0.875rem;
	}

	.model-meta {
		font-size: 0.875rem;
		color: var(--color-text-muted);
	}

	.model-note {
		font-size: 0.8125rem;
		color: var(--color-text-subtle);
	}

	.default-tag {
		padding: 0.125rem 0.625rem;
		border-radius: 999px;
		background: var(--color-success-soft);
		color: var(--color-success);
		font-size: 0.8125rem;
		font-weight: 600;
	}

	.defaults {
		display: flex;
		flex-direction: column;
		gap: var(--space-4);
	}

	.form-actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: flex-end;
		gap: var(--space-3);
	}

	.save-state {
		margin-right: auto;
		color: var(--color-text-muted);
	}

	@media (max-width: 639px) {
		.settings {
			padding: var(--space-4) var(--space-3) var(--space-8);
		}

		section {
			padding: var(--space-4);
		}

	}
</style>
