// Models installed in Ollama. `error` holds why there is no list, such as an
// unreachable Ollama, and clears on the next successful refresh. Health is
// asked first, so an absent Ollama is not a failed request on every page.
import { api, errorMessage } from '$lib/api/client';
import type { OllamaModel } from '$lib/api/types';

/** Embedding models (nomic-embed-text, bge, ...) cannot write summaries. */
export function canSummarize(model: OllamaModel): boolean {
	return !/embed/i.test(model.name) && !/bert$/i.test(model.family ?? '');
}

class ModelsStore {
	#list = $state.raw<OllamaModel[]>([]);
	#error = $state<string | null>(null);
	#loading = $state(false);
	#settled = $state(false);
	#pending: Promise<void> | null = null;

	get list(): OllamaModel[] {
		return this.#list;
	}

	get error(): string | null {
		return this.#error;
	}

	get loading(): boolean {
		return this.#loading;
	}

	/** Whether one refresh has finished, with a list or an error. */
	get settled(): boolean {
		return this.#settled;
	}

	/** Refetches the list; concurrent calls share one request. */
	refresh(): Promise<void> {
		this.#pending ??= this.#load().finally(() => {
			this.#pending = null;
		});
		return this.#pending;
	}

	async #load(): Promise<void> {
		this.#loading = true;
		try {
			const health = await api.ollamaHealth();
			if (health.connected) {
				this.#list = await api.ollamaModels();
				this.#error = null;
			} else {
				this.#list = [];
				this.#error = health.message;
			}
		} catch (error) {
			this.#error = errorMessage(error);
		} finally {
			this.#loading = false;
			this.#settled = true;
		}
	}
}

export const models = new ModelsStore();
