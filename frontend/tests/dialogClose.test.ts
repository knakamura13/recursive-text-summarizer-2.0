import { fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { describe, expect, it } from 'vitest';
import ConfirmDialog from '../src/lib/components/common/ConfirmDialog.svelte';

describe('Dialog close button', () => {
	it('says why it is disabled while the dialog is busy', async () => {
		render(ConfirmDialog, {
			props: { open: true, title: 'Delete', message: 'Delete this?', onconfirm: () => new Promise<void>(() => {}) }
		});
		const close = screen.getByRole('button', { name: 'Close' });
		expect(close).toBeEnabled();
		expect(close).toHaveAttribute('title', 'Close this dialog (Escape)');

		await fireEvent.click(screen.getByRole('button', { name: 'Confirm' }));

		await waitFor(() => expect(close).toBeDisabled());
		expect(close).toHaveAttribute('title', 'Wait for this to finish before closing');
	});
});
