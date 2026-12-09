import { describe, expect, it } from 'vitest';
import type { DocumentSummary } from '../src/lib/api/types';
import { sortDocuments } from '../src/lib/library/sort';

function doc(title: string, created: string, updated: string, size: number): DocumentSummary {
	return {
		document_id: title,
		title,
		filename: `${title}.txt`,
		format: 'txt',
		origin: 'upload',
		size_bytes: size,
		import_state: 'ready',
		import_progress: null,
		import_error: null,
		char_count: 10,
		page_count: null,
		created_at: created,
		updated_at: updated,
		latest_run: null
	};
}

const LIST = [
	doc('beta', '2026-12-01T10:00:00Z', '2026-12-08T10:00:00Z', 200),
	doc('Alpha 10', '2026-12-03T10:00:00Z', '2026-12-04T10:00:00Z', 50),
	doc('alpha 9', '2026-12-02T10:00:00Z', '2026-12-06T10:00:00Z', 900)
];

describe('sortDocuments', () => {
	it.each([
		['updated', ['beta', 'alpha 9', 'Alpha 10']],
		['added', ['Alpha 10', 'alpha 9', 'beta']],
		['title', ['alpha 9', 'Alpha 10', 'beta']],
		['size', ['alpha 9', 'beta', 'Alpha 10']]
	] as const)('orders by %s', (sort, titles) => {
		expect(sortDocuments(LIST, sort).map((item) => item.title)).toEqual(titles);
	});

	it('leaves the list it was given unchanged', () => {
		sortDocuments(LIST, 'title');
		expect(LIST.map((item) => item.title)).toEqual(['beta', 'Alpha 10', 'alpha 9']);
	});
});
