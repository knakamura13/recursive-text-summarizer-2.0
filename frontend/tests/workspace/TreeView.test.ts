import { render, screen } from '@testing-library/svelte';
import { describe, expect, it, vi } from 'vitest';
import type { TreeNode } from '../../src/lib/api/types';
import TreeView from '../../src/lib/components/workspace/TreeView.svelte';
import { buildChildrenIndex } from '../../src/lib/tree/treeModel';

function node(overrides: Partial<TreeNode> & Pick<TreeNode, 'node_id'>): TreeNode {
	return {
		parent_id: null,
		level: 0,
		order: 0,
		kind: 'leaf',
		label: overrides.node_id,
		state: 'completed',
		child_count: 0,
		page_start: null,
		page_end: null,
		duration_seconds: 2,
		section: null,
		...overrides
	};
}

function setup(nodes: TreeNode[]) {
	// jsdom has no ResizeObserver; bind:clientHeight needs one.
	vi.stubGlobal(
		'ResizeObserver',
		class {
			observe() {}
			unobserve() {}
			disconnect() {}
		}
	);
	const map = new Map(nodes.map((item) => [item.node_id, item]));
	render(TreeView, { props: { nodes: map, children: buildChildrenIndex(map), selected: null, onselect: vi.fn() } });
}

describe('TreeView', () => {
	it('counts segments and merges apart', () => {
		setup([
			node({ node_id: 'L1N0001', level: 1, kind: 'merge', state: 'active', child_count: 3 }),
			node({ node_id: 'L0N0001', parent_id: 'L1N0001' }),
			node({ node_id: 'L0N0002', parent_id: 'L1N0001', order: 1 }),
			node({ node_id: 'L0N0003', parent_id: 'L1N0001', order: 2, state: 'pending' })
		]);

		expect(screen.getByText(/segments done/)).toHaveTextContent(
			'2 of 3 segments done, 0 of 1 merge done, 1 working'
		);
		expect(screen.getByRole('button', { name: 'Collapse all' })).toBeEnabled();
	});

	it('offers no Collapse all on a tree with one node', () => {
		setup([node({ node_id: 'L0N0001', label: 'Whole Document' })]);

		expect(screen.getByText(/done/)).toHaveTextContent('1 of 1 segment done');
		expect(screen.getByRole('button', { name: 'Collapse all' })).toBeDisabled();
		expect(screen.getByRole('button', { name: 'Expand all' })).toBeDisabled();
	});

	it('says in the tooltip why Expand all is disabled', () => {
		setup([
			node({ node_id: 'L1N0001', level: 1, kind: 'merge', child_count: 1 }),
			node({ node_id: 'L0N0001', parent_id: 'L1N0001' })
		]);
		const expand = screen.getByRole('button', { name: 'Expand all' });
		expect(expand).toBeDisabled();
		expect(expand).toHaveAttribute('title', 'Every node is already shown');
		expect(screen.getByRole('button', { name: 'Collapse all' })).toHaveAttribute('title', 'Show only the top of the tree');
	});
});
