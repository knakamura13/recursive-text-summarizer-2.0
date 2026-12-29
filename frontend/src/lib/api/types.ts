// Mirrors summarizer_web/models/api.py. Offsets into document text are Python
// code-point offsets; convert with $lib/unicodeOffsets before slicing JS strings.
// Timestamps are ISO 8601 UTC strings.

export interface ErrorBody {
	code: string;
	message: string;
	retryable: boolean;
	details: Record<string, unknown> | null;
}

export interface Notice {
	code: string;
	message: string;
	severity: 'info' | 'warning' | 'error';
	/** The RunConfig field the message is about, so a form can show it at that field. */
	field?: string | null;
}

// --- Ollama ---------------------------------------------------------------

export interface OllamaHealth {
	connected: boolean;
	message: string;
	host: string;
	version: string | null;
}

/** A llama-server's answer: the names it serves and its per-slot context. */
export interface LlamaCppHealth {
	connected: boolean;
	message: string;
	host: string;
	models: string[];
	context_length: number | null;
}

export interface OpenRouterStatus {
	/** Whether the server's environment has a key. The key itself is never reported. */
	key_set: boolean;
	message: string;
}

export interface AnthropicStatus {
	/** Whether the server's environment has a Claude key. The key itself is never reported. */
	key_set: boolean;
	message: string;
}

export interface OllamaModel {
	name: string;
	size_bytes: number | null;
	parameter_size: string | null;
	family: string | null;
	quantization: string | null;
	modified_at: string | null;
}

// --- Run configuration and settings ---------------------------------------

/** `anthropic` and `study` belong together: a study summary written by Claude. */
export type ProviderName = 'ollama' | 'llamacpp' | 'openrouter' | 'anthropic';
export type StrategyName = 'auto' | 'direct' | 'hierarchical' | 'study';
export type SelectedStrategy = 'direct' | 'hierarchical' | 'study';
export type StudyLevel = 'speed' | 'balanced' | 'quality';

export interface RunConfig {
	provider: ProviderName;
	model: string;
	/** Pins every OpenRouter request to one upstream provider; empty for no pin. */
	openrouter_upstream: string;
	target_words: number;
	strategy: StrategyName;
	verify: boolean;
	max_repair_passes: number;
	citations: boolean;
	context_window: number | null;
	max_output_tokens: number;
	safety_margin_tokens: number;
	safety_margin_fraction: number;
	chunk_tokens: number | null;
	overlap_tokens: number;
	max_merge_children: number | null;
	max_concurrency: number;
	timeout_seconds: number;
	max_retries: number;
	strict_numbers: boolean;
	strict_names: boolean;
	preserve_sections: boolean;
	/** Study summaries only. The level decides the model. */
	study_level: StudyLevel;
	/** The part of the Document to read, as code points; null reads it all. */
	reading_start: number | null;
	reading_end: number | null;
	reading_title: string;
}

/** What a study Run needs; the server fills in the rest. */
export type StudyRunConfig = Pick<
	RunConfig,
	'strategy' | 'provider' | 'study_level' | 'reading_start' | 'reading_end' | 'reading_title'
>;

export type ClearableConfigField = 'context_window' | 'chunk_tokens' | 'max_merge_children';

export type RunConfigPatch = Partial<RunConfig> & { clear?: ClearableConfigField[] };

export interface Settings {
	ollama_host: string;
	llamacpp_host: string;
	defaults: RunConfig;
}

export interface SettingsUpdate {
	ollama_host?: string;
	llamacpp_host?: string;
	defaults?: RunConfigPatch;
}

// --- Documents -------------------------------------------------------------

export type DocumentFormat =
	| 'txt'
	| 'md'
	| 'pdf'
	| 'docx'
	| 'odt'
	| 'rtf'
	| 'html'
	| 'epub'
	| 'srt'
	| 'vtt'
	| 'png'
	| 'jpeg'
	| 'tiff';

export type ImportState = 'importing' | 'ready' | 'failed';
export type ImportPhase = 'uploading' | 'queued' | 'reading' | 'extracting' | 'ocr' | 'finalizing';

export type RunState =
	| 'queued'
	| 'running'
	| 'stopping'
	| 'stopped'
	| 'failed'
	| 'interrupted'
	| 'completed';

export interface ImportProgress {
	phase: ImportPhase;
	done: number;
	total: number | null;
	unit: 'pages' | 'bytes' | null;
	message: string | null;
}

export interface ImportReport {
	detected_format: DocumentFormat;
	encoding: string | null;
	page_count: number | null;
	text_layer_pages: number | null;
	ocr_pages: number[];
	blank_pages: number[];
	char_count: number;
	word_count: number;
	heading_count: number;
	unplaced_headings: number;
	notices: Notice[];
	preview: string;
	extraction_version: string;
	duration_seconds: number | null;
}

export interface RunBrief {
	run_id: string;
	state: RunState;
	created_at: string;
	updated_at: string;
}

export interface DocumentSummary {
	document_id: string;
	title: string;
	filename: string;
	format: DocumentFormat;
	origin: 'upload' | 'paste';
	size_bytes: number;
	import_state: ImportState;
	import_progress: ImportProgress | null;
	import_error: string | null;
	char_count: number | null;
	page_count: number | null;
	created_at: string;
	updated_at: string;
	latest_run: RunBrief | null;
}

export interface DocumentDetail extends DocumentSummary {
	source_sha256: string | null;
	import_report: ImportReport | null;
}

export interface DocumentCreated {
	document: DocumentSummary;
	already_imported: boolean;
}

export interface SourceSlice {
	text: string;
	offset: number;
	total_length: number;
	has_more: boolean;
}

export interface SourcePage {
	page: number;
	start: number;
	end: number;
	ocr: boolean;
	blank: boolean;
}

// --- Preflight and runs ----------------------------------------------------

export interface Preflight {
	ok: boolean;
	selected_strategy: SelectedStrategy | null;
	context_window_tokens: number | null;
	context_window_source: 'configured' | 'model' | 'assumed' | null;
	provider: ProviderName | null;
	/** True when the token counts are not exact; for OpenRouter they are a UTF-8 byte upper bound. */
	token_counts_estimated: boolean | null;
	usable_input_capacity: number | null;
	document_tokens: number | null;
	estimated_leaf_count: number | null;
	estimated_model_calls: number | null;
	/** Seconds at the pace earlier Runs of this provider and model measured; null before any. */
	estimated_seconds?: number | null;
	model_installed: boolean | null;
	/** Set for a study summary only. */
	reading_words?: number | null;
	estimated_summary_words?: number | null;
	estimated_cost_usd?: number | null;
	/** The same with the second check that a contradicted sentence calls for. */
	estimated_cost_high_usd?: number | null;
	/** Study summaries: how many pages Claude also reads as pictures. */
	page_pictures?: number | null;
	errors: Notice[];
	warnings: Notice[];
}

export interface RunFailure {
	code: string;
	message: string;
	stage: string | null;
	item: string | null;
	detail: string | null;
	hint: string | null;
}

export interface AttemptInfo {
	attempt_id: string;
	attempt_number: number;
	state: RunState;
	started_at: string | null;
	ended_at: string | null;
	failure: RunFailure | null;
}

export type StageName =
	| 'preparing'
	| 'segmenting'
	| 'summarizing'
	| 'merging'
	| 'writing'
	| 'verifying'
	| 'publishing';

export interface StageProgress {
	stage: StageName;
	state: 'pending' | 'active' | 'completed' | 'skipped';
	completed: number | null;
	total: number | null;
	detail: string | null;
}

export interface CountProgress {
	done: number;
	total: number | null;
	reused: number;
	failed: number;
}

export interface LevelProgress {
	level: number;
	done: number;
	total: number;
}

export interface CurrentItem {
	kind: string;
	work_id: string;
	label: string;
	started_at: string | null;
	attempt: number | null;
}

/** Model calls of one kind that an Attempt timed. */
export interface CallPace {
	kind: string;
	calls: number;
	seconds: number;
	items: number;
	call_seconds: number;
	recent_seconds: number | null;
}

export interface RunProgress {
	cursor: number;
	attempt_number: number | null;
	started_at: string | null;
	elapsed_seconds: number | null;
	/** Time the Run's earlier Attempts ran; total time is this plus elapsed. */
	earlier_attempts_seconds?: number;
	stage: StageName | null;
	stages: StageProgress[];
	leaves: CountProgress;
	merges: CountProgress;
	merge_levels: LevelProgress[];
	claims: CountProgress;
	current_items: CurrentItem[];
	eta_seconds: number | null;
	eta_basis: string | null;
	call_paces?: CallPace[];
}

/** Where a Run was started: the web app, or a command-line run that records itself. */
export type RunOrigin = 'web' | 'cli';

export interface Run {
	run_id: string;
	document_id: string;
	document_title: string;
	state: RunState;
	requested_strategy: StrategyName;
	selected_strategy: SelectedStrategy | null;
	config: RunConfig;
	origin: RunOrigin;
	created_at: string;
	updated_at: string;
	attempt: AttemptInfo | null;
	attempt_count: number;
	failure: RunFailure | null;
	can_stop: boolean;
	can_resume: boolean;
	progress: RunProgress | null;
}

export interface Activity {
	active_run: Run | null;
	importing: DocumentSummary[];
	cursor: number;
}

// --- Tree and nodes --------------------------------------------------------

export type NodeKind = 'leaf' | 'merge' | 'passthrough';
export type NodeState = 'pending' | 'active' | 'completed' | 'failed';

// The section a node belongs to in a section mode Run: the section whose
// reduction built it. is_root marks the node that summarizes the section.
// Pages are the section's own text. Null outside section mode, and on live
// nodes until the Run finishes.
export interface NodeSection {
	section_id: string;
	heading: string | null;
	level: number;
	page_start: number | null;
	page_end: number | null;
	parent_section_id: string | null;
	is_root: boolean;
}

export interface TreeNode {
	node_id: string;
	parent_id: string | null;
	level: number;
	order: number;
	kind: NodeKind;
	label: string;
	state: NodeState;
	child_count: number;
	page_start: number | null;
	page_end: number | null;
	duration_seconds: number | null;
	section: NodeSection | null;
}

export interface Tree {
	nodes: TreeNode[];
	cursor: number;
}

export interface EvidenceRef {
	segment_id: string;
	/** The segment as the tree names it; a verification passage takes its leaf segment's name. Absent from older servers. */
	segment_label?: string | null;
	quote: string | null;
	quote_found: boolean;
	start: number | null;
	end: number | null;
	page_start: number | null;
	page_end: number | null;
}

export interface NodeContentUnit {
	text: string;
	kind: string;
	uncertain: boolean;
	qualification: string | null;
	evidence: EvidenceRef[];
}

export interface NodeAnnotation {
	kind: 'qualification' | 'contradiction';
	text: string;
	evidence: EvidenceRef[];
}

export interface SegmentRef {
	segment_id: string;
	order: number;
	start: number;
	end: number;
	core_start: number;
	core_end: number;
	page_start: number | null;
	page_end: number | null;
}

export interface NodeDetail {
	node_id: string;
	parent_id: string | null;
	level: number;
	order: number;
	kind: NodeKind;
	label: string;
	state: NodeState;
	summary_text: string | null;
	content_units: NodeContentUnit[];
	annotations: NodeAnnotation[];
	entities: string[];
	quotations: EvidenceRef[];
	covered_segments: SegmentRef[];
	child_ids: string[];
	started_at: string | null;
	completed_at: string | null;
	duration_seconds: number | null;
	error: string | null;
	section: NodeSection | null;
}

// --- Final summary -----------------------------------------------------------

export interface SummaryCitation {
	citation_id: string;
	segment_id: string;
	/** As EvidenceRef.segment_label. */
	segment_label?: string | null;
	start: number | null;
	end: number | null;
	page_start: number | null;
	page_end: number | null;
}

export interface SummarySentence {
	index: number;
	paragraph: number;
	text: string;
	verdict: 'supported' | 'not_meaningfully_verifiable' | 'unchecked';
	evidence: EvidenceRef[];
}

export interface RemovedSentence {
	text: string;
	verdict: string;
	reason: string | null;
}

// One heading line of a summary assembled by section, in reading order. level is
// its Markdown level (1-6) and text the outline heading after its marks.
// before_sentence is the position in sentences of the first sentence after the
// line, or sentences.length when none follows.
export interface SummaryHeading {
	section_id: string;
	level: number;
	text: string;
	before_sentence: number;
}

// text is the published text as written, heading lines included; headings is
// empty for a summary written whole, and word_count leaves heading lines out.
export interface FinalSummary {
	available: boolean;
	text: string | null;
	sentences: SummarySentence[];
	headings: SummaryHeading[];
	removed_sentences: RemovedSentence[];
	citations: SummaryCitation[];
	word_count: number | null;
	target_words: number | null;
	short_of_target: boolean;
	notices: Notice[];
	verification_state: 'not_run' | 'in_progress' | 'completed' | 'failed';
	publication: 'editorial' | 'verified_subset' | 'content_unit_fallback' | null;
}

// --- Study summary --------------------------------------------------------------

// GET /api/v1/documents/{id}/outline. A section runs to the next heading of its
// level or a higher one, so it holds its subsections.
export interface OutlineSection {
	title: string;
	level: number;
	start: number;
	end: number;
	page_start: number | null;
	page_end: number | null;
	word_count: number;
}

export interface StudyPassage {
	quote: string;
	start: number;
	end: number;
	page_start: number | null;
	page_end: number | null;
}

export interface StudyMark {
	label: 'wrong' | 'lost_condition' | 'not_in_reading';
	reading_says: string;
}

/** One heading, sentence or table row as inline Markdown; `cells` is set for a table row. */
export interface StudyItem {
	n: number;
	text: string;
	cells: string[];
	mark: StudyMark | null;
	passages: StudyPassage[];
}

export interface StudyListEntry {
	depth: number;
	marker: string;
	items: StudyItem[];
}

export interface StudyBlock {
	kind: 'heading' | 'paragraph' | 'list' | 'table';
	level: number;
	items: StudyItem[];
	header: string[];
	entries: StudyListEntry[];
}

// GET /api/v1/runs/{id}/study. `checked` is false when no check ran, so a
// sentence without a mark then says nothing about its accuracy.
export interface StudyRemoved {
	text: string;
	mark: StudyMark;
	correction?: string | null;
}

export interface StudySummary {
	available: boolean;
	title: string;
	level: StudyLevel | null;
	checked: boolean;
	page_start: number | null;
	page_end: number | null;
	unread_pages: number[];
	/** Pages that Claude also read as a picture, for their formulas and figures. */
	pictured_pages: number[];
	reading_words: number;
	word_count: number;
	blocks: StudyBlock[];
	/** What two checks called wrong. `correction` is the text now in its place, if any. */
	removed: StudyRemoved[];
	models: string[];
	cost_usd: number | null;
}

// --- Section publications ------------------------------------------------------

// GET /api/v1/runs/{id}/sections. status is null for a section with no prose
// record. The prose is written from the section's own text only, not its
// subsections. verified prose passed verification against this section's own
// source only; unverified is the written draft (verification off); empty
// published nothing, and reason says why; heading_only means the section has no
// own text, or too little for one sentence of the target, so its heading stands
// alone and no model was called. Pages are the section's own text, and
// publication_page_* are the same span.
export type SectionStatus = 'verified' | 'unverified' | 'empty' | 'heading_only';

export interface RunSection {
	section_id: string;
	heading: string | null;
	level: number;
	page_start: number | null;
	page_end: number | null;
	parent_section_id: string | null;
	child_section_ids: string[];
	folded_headings: string[];
	node_id: string | null;
	status: SectionStatus | null;
	reason: string | null;
	text: string | null;
	sentences: SummarySentence[];
	removed_sentences: RemovedSentence[];
	citations: SummaryCitation[];
	publication_page_start: number | null;
	publication_page_end: number | null;
	target_words: number | null;
	word_count: number | null;
}

// available is false until the Run completes and when it was not summarized by
// section; notices then says why when the toggle was on (no headings found).
export interface RunSections {
	available: boolean;
	sections: RunSection[];
	notices: Notice[];
}

// --- Server-sent events ------------------------------------------------------

// One EventSource per browser tab (HTTP/1.1 allows ~6 connections per host
// across all tabs): GET /api/v1/activity/stream?after=<cursor>
//   event "activity" data: Activity (active_run includes progress)
//   event "nodes"    data: NodesEvent, changed nodes of the active Run
//   event "run"      data: Run (progress: null) whenever a Run changes state,
//                    including the active Run reaching a terminal state
// Close it while document.hidden; reconnect with the last cursor. Runs that
// are not active never change, so fetch their tree and summary once.
export interface NodesEvent {
	run_id: string;
	nodes: TreeNode[];
	cursor: number;
}

export type ExportFormat = 'txt' | 'md' | 'json';
