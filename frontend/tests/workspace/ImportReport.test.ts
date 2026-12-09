import { render, screen } from '@testing-library/svelte';
import { describe, expect, it } from 'vitest';
import type { ImportReport as Report } from '../../src/lib/api/types';
import ImportReport from '../../src/lib/components/workspace/ImportReport.svelte';

const REPORT: Report = {
	detected_format: 'pdf',
	encoding: null,
	page_count: 15,
	text_layer_pages: 15,
	ocr_pages: [],
	blank_pages: [],
	char_count: 39845,
	word_count: 6113,
	heading_count: 22,
	unplaced_headings: 0,
	notices: [],
	preview: 'Opening lines.',
	extraction_version: 'import/6',
	duration_seconds: 2
};

describe('ImportReport', () => {
	it('counts characters as the Library does and names the headings it found', () => {
		render(ImportReport, { props: { report: REPORT } });

		const headline = screen.getByText(/15 pages/);
		expect(headline).toHaveTextContent('39,845 characters');
		expect(headline).toHaveTextContent('22 headings');
		expect(headline).not.toHaveTextContent('words');
		expect(screen.getByText('Headings found').nextElementSibling).toHaveTextContent('22');
	});
});
