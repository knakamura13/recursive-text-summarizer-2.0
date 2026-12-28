// Whether the server has a Claude API key. Only the yes/no and a message are
// known here: the key lives in the server's environment and is never sent.
import { api, errorMessage } from '$lib/api/client';
import type { AnthropicStatus } from '$lib/api/types';

class AnthropicStore {
	#status = $state.raw<AnthropicStatus | null>(null);
	#error = $state<string | null>(null);
	#pending: Promise<void> | null = null;

	get status(): AnthropicStatus | null {
		return this.#status;
	}

	/** True or false once known; null while unknown. */
	get keySet(): boolean | null {
		return this.#status ? this.#status.key_set : null;
	}

	get error(): string | null {
		return this.#error;
	}

	/** Refetches the status; concurrent calls share one request. */
	refresh(): Promise<void> {
		this.#pending ??= this.#load().finally(() => {
			this.#pending = null;
		});
		return this.#pending;
	}

	async #load(): Promise<void> {
		try {
			this.#status = await api.anthropicStatus();
			this.#error = null;
		} catch (error) {
			this.#error = errorMessage(error);
		}
	}
}

export const anthropic = new AnthropicStore();
