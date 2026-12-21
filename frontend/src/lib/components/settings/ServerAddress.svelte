<script lang="ts">
	import type { Snippet } from 'svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';

	// The address of a local model server with Test connection and Save address.
	// The page owns the request: `test` checks a typed address without saving
	// it, and `save` stores it, returning the stored address or a field error.
	let {
		id,
		label,
		hint,
		placeholder,
		saved,
		test,
		save,
		status
	}: {
		/** Prefix for element ids, such as "ollama-host". */
		id: string;
		label: string;
		/** What this address is for. Each server has its own. */
		hint: string;
		placeholder: string;
		/** The stored address; the field starts with it. */
		saved: string;
		test: (address: string) => Promise<void>;
		save: (address: string) => Promise<{ address: string } | { fieldError: string }>;
		/** The connection status, shown below the form when no check is running. */
		status: Snippet;
	} = $props();

	// The field starts from the stored address; later saves set it explicitly.
	// svelte-ignore state_referenced_locally
	let address = $state(saved);
	let addressError = $state<string | null>(null);
	let testing = $state(false);
	let saving = $state(false);

	const changed = $derived(address.trim() !== saved);

	function problem(value: string): string | null {
		try {
			const url = new URL(value.trim());
			return url.protocol === 'http:' || url.protocol === 'https:'
				? null
				: 'Use an http:// or https:// address.';
		} catch {
			return `Enter a URL such as ${placeholder}.`;
		}
	}

	async function onTest(event: SubmitEvent) {
		event.preventDefault();
		addressError = problem(address);
		if (addressError) return;
		testing = true;
		try {
			await test(address.trim());
		} finally {
			testing = false;
		}
	}

	async function onSave() {
		addressError = problem(address);
		if (addressError || !changed) return;
		saving = true;
		try {
			const result = await save(address.trim());
			if ('address' in result) address = result.address;
			else addressError = result.fieldError;
		} finally {
			saving = false;
		}
	}
</script>

<form class="host-form" novalidate onsubmit={onTest}>
	<div class="field">
		<label for={id}>{label}</label>
		<input title="The address this app uses to reach the server"
			{id}
			type="url"
			inputmode="url"
			autocomplete="off"
			spellcheck="false"
			{placeholder}
			bind:value={address}
			disabled={testing || saving}
			aria-invalid={addressError ? 'true' : undefined}
			aria-describedby={addressError ? `${id}-error` : `${id}-hint`}
		/>
		{#if addressError}
			<p class="field-error" id="{id}-error">{addressError}</p>
		{:else}
			<p class="field-hint" id="{id}-hint">{hint}</p>
		{/if}
	</div>
	<div class="host-actions">
		<button
			type="submit"
			class="button"
			disabled={testing || saving}
			title="Check this address without saving it"
		>
			{#if testing}<Spinner size="sm" label="" />{/if}
			Test connection
		</button>
		{#if changed}
			<button
				type="button"
				class="button primary"
				disabled={testing || saving}
				title="Save this address for new Runs"
				onclick={onSave}
			>
				{#if saving}<Spinner size="sm" label="" />{/if}
				Save address
			</button>
		{/if}
	</div>
</form>
<div class="health" aria-live="polite">
	{#if testing}
		<p class="muted">Checking the connection…</p>
	{:else}
		{@render status()}
	{/if}
</div>

<style>
	.host-form {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-start;
		gap: var(--space-3);
	}

	.host-form .field {
		flex: 1 1 18rem;
	}

	.host-form .button {
		margin-top: 1.625rem;
	}

	.host-actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-2);
	}

	.muted {
		color: var(--color-text-muted);
	}

	@media (max-width: 639px) {
		.host-form .button {
			margin-top: 0;
		}

		.host-actions {
			width: 100%;
		}

		.host-actions .button {
			flex: 1 1 auto;
		}
	}
</style>
