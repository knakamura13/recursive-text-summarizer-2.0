// Pure helpers of the study summary: the part of the Document to read, inline
// Markdown, and what a mark means.
import type { OutlineSection, SourcePage, StudyBlock, StudyItem, StudyLevel, StudyMark, StudyRemoved } from '$lib/api/types';
import { formatCount, formatPages } from '$lib/format';

export interface StudyLevelOption {
	id: StudyLevel;
	label: string;
	hint: string;
}

export const STUDY_LEVELS: readonly StudyLevelOption[] = [
	{ id: 'speed', label: 'Speed', hint: 'The cheapest. Nothing checks the sentences, and it can miss exceptions.' },
	{ id: 'balanced', label: 'Balanced', hint: 'About 40% of the reading. A check marks doubtful sentences.' },
	{ id: 'quality', label: 'Quality', hint: 'More than half of the reading, with more detail. Checked too.' }
];

export function studyLevelLabel(level: StudyLevel | null | undefined): string {
	return STUDY_LEVELS.find((option) => option.id === level)?.label ?? 'Study';
}

// --- What to read ----------------------------------------------------------

export type ReadingKind = 'whole' | 'section' | 'pages';

export interface Reading {
	reading_start: number | null;
	reading_end: number | null;
	reading_title: string;
}

export const WHOLE_READING: Reading = { reading_start: null, reading_end: null, reading_title: '' };

export function sectionReading(section: OutlineSection): Reading {
	return { reading_start: section.start, reading_end: section.end, reading_title: section.title.slice(0, 300) };
}

/** The text of pages `first` to `last`, or null when no such range has text. */
export function pagesReading(pages: readonly SourcePage[], first: number, last: number): Reading | null {
	const numbers = pages.map((page) => page.page);
	const known = [first, last].every((page) => Number.isInteger(page) && page >= 1 && page <= Math.max(...numbers));
	const chosen = pages.filter((page) => page.page >= first && page.page <= last);
	if (!known || chosen.length === 0) return null;
	const start = Math.min(...chosen.map((page) => page.start));
	const end = Math.max(...chosen.map((page) => page.end));
	if (start >= end) return null;
	return {
		reading_start: start,
		reading_end: end,
		reading_title: first === last ? `page ${first}` : `pages ${first} to ${last}`
	};
}

/** One line of the section list: indented by level, with pages and length. */
export function sectionLabel(section: OutlineSection, topLevel: number): string {
	const indent = '\u00a0\u00a0\u00a0'.repeat(Math.min(5, Math.max(0, section.level - topLevel)));
	const facts = [formatPages(section.page_start, section.page_end), `${formatCount(section.word_count)} words`]
		.filter(Boolean)
		.join(', ');
	return `${indent}${section.title} (${facts})`;
}

export function formatCost(dollars: number): string {
	if (dollars < 0.01) return 'less than $0.01';
	return `$${dollars.toFixed(2)}`;
}

/** The estimate of a Run: one figure, or a range when a second check may be needed. */
export function costRange(low: number, high?: number | null): string {
	const [from, to] = [formatCost(low), formatCost(high ?? low)];
	if (from !== to) return low < 0.01 ? `up to ${to}` : `${from} to ${to}`;
	return low < 0.01 ? from : `about ${from}`;
}

// --- The summary -------------------------------------------------------------

/** What the check did with the sentences that the reading contradicts. */
export function removedText(removed: StudyRemoved[]): string {
	const corrected = removed.filter((item) => item.correction).length;
	const gone = removed.length - corrected;
	const sentences = (count: number) => `${formatCount(count)} ${count === 1 ? 'sentence was' : 'sentences were'}`;
	const what =
		corrected && gone
			? `${sentences(corrected)} corrected and ${formatCount(gone)} removed`
			: corrected
				? `${sentences(corrected)} corrected`
				: `${sentences(gone)} removed`;
	return `${what} because the reading contradicts ${removed.length === 1 ? 'it' : 'them'}`;
}

export const MARK_TEXT: Record<StudyMark['label'], string> = {
	wrong: 'The reading may say something different.',
	lost_condition: 'This may say more than the reading does.',
	not_in_reading: 'The check did not find this in the reading.'
};

export interface InlinePart {
	text: string;
	strong: boolean;
	em: boolean;
	/** Lowered text of a formula, such as the g of k_g. */
	sub: boolean;
}

const INLINE = /(\*\*\*|\*\*|\*|__|`)/;
// One letter, an underscore, letters or digits: k_g, but not snake_case. The power of r_c² stays up.
const SUBSCRIPT = /(?<=(?<![\p{L}_])\p{L})_([\p{Lu}\p{Ll}\p{Lo}\p{Nd}]+′?)(?!_)/u;

/**
 * Bold, italic and lowered runs of one line of Markdown. A marker that is never closed
 * is shown as written when it could be text (a lone asterisk), so no word is
 * lost whatever the model wrote.
 */
export function inlineParts(markdown: string): InlinePart[] {
	const parts: InlinePart[] = [];
	const tokens = markdown.split(INLINE);
	let strong = false;
	let em = false;
	const add = (text: string, sub: boolean) => {
		if (!text) return;
		const last = parts[parts.length - 1];
		if (last && last.strong === strong && last.em === em && last.sub === sub) last.text += text;
		else parts.push({ text, strong, em, sub });
	};
	const push = (text: string) => text.split(SUBSCRIPT).forEach((piece, i) => add(piece, i % 2 === 1));
	tokens.forEach((token, index) => {
		const isMarker = index % 2 === 1;
		if (!isMarker) return push(token);
		if (token === '`') return;
		const open = token === '*' ? em : token === '***' ? strong && em : strong;
		const before = tokens[index - 1] ?? '';
		const after = tokens[index + 1] ?? '';
		const closes = tokens.some((other, at) => at > index && at % 2 === 1 && other === token);
		// "2 * 3" and a stray asterisk are text, not emphasis.
		const spaced = /(^|\s)$/.test(before) && /^(\s|$)/.test(after) && !(after === '' && index + 2 < tokens.length);
		if (!open && (!closes || spaced)) return push(token === '__' || token === '**' ? '' : token);
		if (token !== '*') strong = !open;
		if (token === '*' || token === '***') em = !open;
	});
	return parts;
}

/** The words of a line of Markdown without its markers. */
export function plainInline(markdown: string): string {
	return inlineParts(markdown)
		.map((part) => part.text)
		.join('');
}

/** Every heading, sentence and table row of the summary, in reading order. */
export function studyItems(blocks: readonly StudyBlock[]): StudyItem[] {
	return blocks.flatMap((block) => [...block.items, ...block.entries.flatMap((entry) => entry.items)]);
}
