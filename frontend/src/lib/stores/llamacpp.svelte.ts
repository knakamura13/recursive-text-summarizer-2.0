// The saved llama-server: whether it answers, the names it serves and its
// per-slot context. `error` holds a failed request to this app's own API, not
// an unreachable llama-server, which `health.connected` reports.
import { api, errorMessage } from '$lib/api/client';
import type { LlamaCppHealth } from '$lib/api/types';

class LlamaCppStore {
	#health = $state.raw<LlamaCppHealth | null>(null);
	#error = $state<string | null>(null);
	#loading = $state(false);
	#pending: Promise<void> | null = null;

	get health(): LlamaCppHealth | null {
		return this.#health;
	}

	/** The served names; empty while unknown or unreachable. */
	get models(): string[] {
		return this.#health?.models ?? [];
	}

	get error(): string | null {
		return this.#error;
	}

	get loading(): boolean {
		return this.#loading;
	}

	/** Asks the saved llama-server again; concurrent calls share one request. */
	refresh(): Promise<void> {
		this.#pending ??= this.#load().finally(() => {
			this.#pending = null;
		});
		return this.#pending;
	}

	async #load(): Promise<void> {
		this.#loading = true;
		try {
			this.#health = await api.llamacppHealth();
			this.#error = null;
		} catch (error) {
			this.#error = errorMessage(error);
		} finally {
			this.#loading = false;
		}
	}
}

export const llamacpp = new LlamaCppStore();
