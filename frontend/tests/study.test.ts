import { describe, expect, it } from 'vitest';
import type { OutlineSection } from '$lib/api/types';
import { formatCost, inlineParts, pagesReading, plainInline, sectionLabel, sectionReading } from '$lib/study';

const marked = (markdown: string) =>
	inlineParts(markdown)
		.map(({ text, strong, em, sub }) => `${strong ? 'B' : ''}${em ? 'I' : ''}${sub ? 'S' : ''}[${text}]`)
		.join('');

describe('inlineParts', () => {
	it.each([
		['The **lamp** burns *whale* oil.', '[The ]B[lamp][ burns ]I[whale][ oil.]'],
		['***Both*** here', 'BI[Both][ here]'],
		['**Bold with *italic* inside**', 'B[Bold with ]BI[italic]B[ inside]'],
		['__Bold__ and `code`', 'B[Bold][ and code]'],
		['Area is 2 * 3 * 4', '[Area is 2 * 3 * 4]'],
		['A lone * stays', '[A lone * stays]'],
		['snake_case <b>tags</b>', '[snake_case <b>tags</b>]'],
		['2k_g ΔT, **v_PS′** and r_max', '[2k]S[g][ ΔT, ]B[v]BS[PS′][ and r]S[max]'],
		['r_c² and x_iⁿ', '[r]S[c][² and x]S[i][ⁿ]'],
		['A field n_ or max_tokens', '[A field n_ or max_tokens]'],
		['', '']
	])('reads %s', (markdown, expected) => expect(marked(markdown)).toBe(expected));

	it('loses no word when a marker is never closed', () => {
		expect(plainInline('**Open and never closed')).toBe('Open and never closed');
	});
});

describe('the part to read', () => {
	const page = (number: number, start: number, end: number) => ({ page: number, start, end, ocr: false, blank: start === end });
	const pages = [page(1, 0, 10), page(2, 12, 12), page(3, 14, 30)];

	it('turns pages into a range of the text', () => {
		expect(pagesReading(pages, 1, 3)).toEqual({ reading_start: 0, reading_end: 30, reading_title: 'pages 1 to 3' });
		expect(pagesReading(pages, 3, 3)).toEqual({ reading_start: 14, reading_end: 30, reading_title: 'page 3' });
	});

	it.each([
		['the wrong way round', 3, 1],
		['outside the Document', 7, 9],
		['past its end', 3, 9],
		['before its start', 0, 1],
		['in halves', 1.5, 3],
		['without any text', 2, 2]
	])('refuses pages %s', (_name, first, last) => expect(pagesReading(pages, first, last)).toBeNull());

	it('names a section with its pages and length, indented below its parent', () => {
		const section: OutlineSection = {
			title: 'Lamps',
			level: 2,
			start: 5,
			end: 50,
			page_start: 4,
			page_end: 9,
			word_count: 1200
		};
		expect(sectionLabel(section, 1)).toBe('\u00a0\u00a0\u00a0Lamps (pp. 4–9, 1,200 words)');
		expect(sectionReading(section)).toEqual({ reading_start: 5, reading_end: 50, reading_title: 'Lamps' });
	});
});

it('formats a cost in dollars', () => {
	expect([0.004, 0.0132, 0.2241, 1].map(formatCost)).toEqual(['less than $0.01', '$0.01', '$0.22', '$1.00']);
});
