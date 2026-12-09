// Orders of the Library list. The server returns Documents most recently
// updated first; the other orders are applied in the browser.
import type { DocumentSummary } from '$lib/api/types';

export type LibrarySort = 'updated' | 'added' | 'title' | 'size';

export const LIBRARY_SORTS: { id: LibrarySort; label: string }[] = [
	{ id: 'updated', label: 'Recently updated' },
	{ id: 'added', label: 'Recently added' },
	{ id: 'title', label: 'Title (A to Z)' },
	{ id: 'size', label: 'Largest first' }
];

const TITLE = new Intl.Collator('en', { sensitivity: 'base', numeric: true });

/** A sorted copy of `documents`; ties keep the server's order. */
export function sortDocuments(documents: readonly DocumentSummary[], sort: LibrarySort): DocumentSummary[] {
	const compare: Record<LibrarySort, (a: DocumentSummary, b: DocumentSummary) => number> = {
		updated: (a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at),
		added: (a, b) => Date.parse(b.created_at) - Date.parse(a.created_at),
		title: (a, b) => TITLE.compare(a.title, b.title),
		size: (a, b) => b.size_bytes - a.size_bytes
	};
	return [...documents].sort(compare[sort]);
}
