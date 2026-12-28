// Client-side checks and merge patches for RunConfig, mirroring the limits of
// summarizer_web/models/api.py so forms can explain a bad value before saving.
import { ApiError } from '$lib/api/client';
import type { ClearableConfigField, Notice, ProviderName, RunConfig, RunConfigPatch } from '$lib/api/types';
import { formatCount } from '$lib/format';

export type RunConfigField = keyof RunConfig;
export type RunConfigErrors = Partial<Record<RunConfigField, string>>;

export interface NumberLimit {
	min: number;
	max?: number;
	integer: boolean;
	/** Empty means "automatic" (null). */
	nullable: boolean;
}

/** The provider's name as the app shows it. */
export const PROVIDER_LABEL: Record<ProviderName, string> = {
	ollama: 'Ollama',
	llamacpp: 'llama.cpp',
	openrouter: 'OpenRouter',
	anthropic: 'Claude'
};

export const RUN_CONFIG_LIMITS = {
	target_words: { min: 25, max: 5000, integer: true, nullable: false },
	max_repair_passes: { min: 0, max: 5, integer: true, nullable: false },
	context_window: { min: 1024, max: 4_194_304, integer: true, nullable: true },
	max_output_tokens: { min: 128, max: 131_072, integer: true, nullable: false },
	safety_margin_tokens: { min: 0, max: 131_072, integer: true, nullable: false },
	safety_margin_fraction: { min: 0, max: 0.5, integer: false, nullable: false },
	chunk_tokens: { min: 128, integer: true, nullable: true },
	overlap_tokens: { min: 0, integer: true, nullable: false },
	max_merge_children: { min: 2, max: 64, integer: true, nullable: true },
	max_concurrency: { min: 1, max: 16, integer: true, nullable: false },
	timeout_seconds: { min: 10, max: 3600, integer: false, nullable: false },
	max_retries: { min: 1, max: 20, integer: true, nullable: false }
} satisfies Partial<Record<RunConfigField, NumberLimit>>;

export type NumericRunConfigField = keyof typeof RUN_CONFIG_LIMITS;

/** The fields in the collapsible Advanced section of the run settings, in order. */
export const ADVANCED_FIELDS = [
	'context_window',
	'max_output_tokens',
	'max_concurrency',
	'timeout_seconds',
	'max_retries',
	'max_repair_passes',
	'chunk_tokens',
	'max_merge_children'
] as const satisfies readonly NumericRunConfigField[];

/** The label of each field the run settings show, as the form writes it. */
export const FIELD_LABEL: Partial<Record<RunConfigField, string>> = {
	provider: 'Provider',
	model: 'Model',
	openrouter_upstream: 'Upstream provider',
	target_words: 'Target length (words)',
	strategy: 'Strategy',
	verify: 'Verify summary sentences',
	strict_numbers: 'Keep numbers exactly',
	strict_names: 'Keep names exactly',
	preserve_sections: 'Summarize each section too',
	context_window: 'Context window (tokens)',
	max_output_tokens: 'Max output tokens',
	max_concurrency: 'Concurrent model calls',
	timeout_seconds: 'Timeout (seconds)',
	max_retries: 'Retries per call',
	max_repair_passes: 'Repair passes',
	chunk_tokens: 'Segment size (tokens)',
	max_merge_children: 'Max summaries per merge'
};

/** A field's label, or its name in words for a field the form does not show. */
export function fieldLabel(field: string): string {
	const label = FIELD_LABEL[field as RunConfigField];
	if (label !== undefined) return label;
	const words = field.replaceAll('_', ' ');
	return words.charAt(0).toUpperCase() + words.slice(1);
}

/** Whether a field sits in the Advanced section, which may be collapsed. */
export function isAdvancedField(field: string): boolean {
	return (ADVANCED_FIELDS as readonly string[]).includes(field);
}

const CLEARABLE: readonly RunConfigField[] = [
	'context_window',
	'chunk_tokens',
	'max_merge_children'
] satisfies ClearableConfigField[];

// Mirrors `normalize_openrouter_upstream` in summarizer/config.py.
const UPSTREAM_SLUG = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(?:\/[A-Za-z0-9][A-Za-z0-9._-]{0,63})?$/;

// Mirrors `MODEL_IDENTITY` in summarizer/config.py: a name the audit and the
// cache can both record.
const MODEL_IDENTITY =
	/^~?[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}){0,2}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?$/;

/** Messages keyed by field for every value the server would reject. */
export function validateRunConfig(
	config: RunConfig,
	options: { requireModel?: boolean } = {}
): RunConfigErrors {
	const errors: RunConfigErrors = {};
	if (options.requireModel && !config.model.trim()) {
		errors.model =
			config.provider === 'openrouter' ? 'Enter an OpenRouter model ID such as vendor/model.' : 'Choose a model.';
	}
	if (
		config.provider === 'openrouter' &&
		config.model.trim() &&
		!MODEL_IDENTITY.test(config.model.trim())
	) {
		errors.model = 'Use a model ID such as vendor/model, with at most one :variant tag.';
	}
	if (
		config.provider === 'llamacpp' &&
		config.model.trim() &&
		!MODEL_IDENTITY.test(config.model.trim())
	) {
		errors.model = 'Use the name llama-server serves, as set by its --alias.';
	}
	if (config.openrouter_upstream.trim()) {
		if (config.provider !== 'openrouter') {
			errors.openrouter_upstream = 'Only OpenRouter Runs can pin an upstream provider.';
		} else if (!UPSTREAM_SLUG.test(config.openrouter_upstream.trim())) {
			errors.openrouter_upstream = 'Use a provider name such as deepinfra or deepinfra/turbo.';
		}
	}
	for (const [field, limit] of Object.entries(RUN_CONFIG_LIMITS) as [
		NumericRunConfigField,
		NumberLimit
	][]) {
		const value = config[field] as number | null | undefined;
		if (value === null || value === undefined || Number.isNaN(value)) {
			if (!limit.nullable) errors[field] = 'Enter a number.';
		} else if (limit.integer && !Number.isInteger(value)) {
			errors[field] = 'Enter a whole number.';
		} else if (value < limit.min || (limit.max !== undefined && value > limit.max)) {
			errors[field] =
				limit.max === undefined
					? `Enter at least ${formatCount(limit.min)}.`
					: `Enter a value from ${formatCount(limit.min)} to ${formatCount(limit.max)}.`;
		}
	}
	// The form does not show the overlap, so the message goes to Segment size,
	// the field the user can change to fix it.
	if (
		!errors.overlap_tokens &&
		!errors.chunk_tokens &&
		config.chunk_tokens !== null &&
		config.overlap_tokens >= config.chunk_tokens
	) {
		errors.chunk_tokens = `Enter more than the segment overlap of ${formatCount(config.overlap_tokens)} tokens.`;
	}
	return errors;
}

/**
 * The merge patch that turns `saved` into `edited`, or null when nothing
 * changed. Nullable fields emptied by the user go to `clear` because null
 * means "unchanged" in a patch.
 */
export function runConfigPatch(saved: RunConfig, edited: RunConfig): RunConfigPatch | null {
	const patch: Record<string, unknown> = {};
	const clear: ClearableConfigField[] = [];
	for (const field of Object.keys(edited) as RunConfigField[]) {
		if (edited[field] === saved[field]) continue;
		if (edited[field] === null && CLEARABLE.includes(field)) {
			clear.push(field as ClearableConfigField);
		} else {
			patch[field] = edited[field];
		}
	}
	if (clear.length > 0) patch.clear = clear;
	return Object.keys(patch).length > 0 ? (patch as RunConfigPatch) : null;
}

/**
 * Messages from the configuration check that name a field the form shows,
 * keyed by that field, so they appear at the field and not in a list.
 */
export function noticeFieldErrors(notices: readonly Notice[]): RunConfigErrors {
	const result: RunConfigErrors = {};
	for (const notice of notices) {
		const field = notice.field as RunConfigField | null | undefined;
		if (field && FIELD_LABEL[field] !== undefined && !(field in result)) result[field] = notice.message;
	}
	return result;
}

/**
 * Field messages from a 422 invalid_request, keyed by the last named segment
 * of each validation error location (e.g. `target_words`, `ollama_host`).
 */
export function fieldErrorsFrom(error: unknown): Record<string, string> {
	if (!(error instanceof ApiError) || error.code !== 'invalid_request') return {};
	const items = error.details?.errors;
	if (!Array.isArray(items)) return {};
	const result: Record<string, string> = {};
	for (const item of items as { loc?: unknown; msg?: unknown }[]) {
		if (!Array.isArray(item?.loc) || typeof item.msg !== 'string') continue;
		const field = item.loc.findLast((part) => typeof part === 'string' && part !== 'body');
		if (typeof field === 'string' && !(field in result)) result[field] = item.msg;
	}
	return result;
}
