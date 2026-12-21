// Every control in the Svelte sources carries a tooltip (a title attribute)
// that says what it does. e2e/control-affordances.spec.ts checks the main
// screens as rendered; this reads the markup, so it also covers dialogs,
// error banners and other states those screens do not show.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';

const SOURCE = join(process.cwd(), 'src');
const CONTROL_TAGS = new Set(['button', 'a', 'summary', 'select', 'textarea', 'input']);
const CONTROL_ROLES = /\srole="(button|treeitem|tab)"/;
/** A checkbox or file input sits inside a label, and the label carries the tooltip. */
const LABELLED_INPUT = /\stype="(checkbox|file)"/;

function svelteFiles(directory: string): string[] {
	return readdirSync(directory).flatMap((name) => {
		const path = join(directory, name);
		if (statSync(path).isDirectory()) return svelteFiles(path);
		return path.endsWith('.svelte') ? [path] : [];
	});
}

/** Index of the `>` that closes the opening tag starting at `from`, skipping quotes and {expressions}. */
function openingTagEnd(text: string, from: number): number {
	let depth = 0;
	let quote: string | null = null;
	for (let index = from; index < text.length; index += 1) {
		const char = text[index];
		if (quote) {
			if (char === quote) quote = null;
		} else if (char === '"' || char === "'" || char === '`') quote = char;
		else if (char === '{') depth += 1;
		else if (char === '}') depth -= 1;
		else if (char === '>' && depth === 0) return index;
	}
	return text.length;
}

/** Opening tags of controls in a component's markup, as "file:line <tag ...>". */
function controlsWithoutTitle(path: string): string[] {
	const text = readFileSync(path, 'utf8');
	const markupStart = text.indexOf('</script>') + 1;
	const styleStart = text.lastIndexOf('<style');
	const markupEnd = styleStart === -1 ? text.length : styleStart;
	const missing: string[] = [];
	const opening = /<([a-z][a-z0-9]*)(?=[\s>])/g;
	opening.lastIndex = markupStart;
	for (let match = opening.exec(text); match && match.index < markupEnd; match = opening.exec(text)) {
		const end = openingTagEnd(text, match.index + 1);
		const tag = text.slice(match.index, end + 1).replace(/\s+/g, ' ');
		opening.lastIndex = end;
		const isControl = CONTROL_TAGS.has(match[1]) || CONTROL_ROLES.test(tag);
		if (!isControl || (match[1] === 'input' && LABELLED_INPUT.test(tag))) continue;
		if (/\stitle=/.test(tag)) continue;
		const line = text.slice(0, match.index).split('\n').length;
		missing.push(`${relative(SOURCE, path)}:${line} ${tag.slice(0, 80)}`);
	}
	return missing;
}

describe('tooltips', () => {
	const files = svelteFiles(SOURCE);

	it('reads the components', () => {
		expect(files.length).toBeGreaterThan(30);
	});

	it('every button, link, disclosure, field, tab and tree row has a title', () => {
		expect(files.flatMap(controlsWithoutTitle)).toEqual([]);
	});

	it('the labels that stand in for a checkbox or a file input have a title', () => {
		const untitled = files.flatMap((path) => {
			const text = readFileSync(path, 'utf8');
			return [...text.matchAll(/<label\s[^>]*class="(?:checkbox-field|button[^"]*)"[^>]*>/g)]
				.filter((match) => !/\stitle=/.test(match[0]))
				.map((match) => `${relative(SOURCE, path)} ${match[0]}`);
		});
		expect(untitled).toEqual([]);
	});
});
