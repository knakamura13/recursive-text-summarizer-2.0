import { expect, test, type Locator, type Page } from '@playwright/test';
import { makeDocument, MockApi } from './support/mockApi';

// Shared control styles from src/lib/base.css: a pressed state on every
// button, a pointer on controls that toggle or open, not-allowed when disabled.

async function styleOf(locator: Locator) {
	return locator.evaluate((element) => {
		const style = getComputedStyle(element);
		return {
			background: style.backgroundColor,
			transform: style.transform,
			cursor: style.cursor
		};
	});
}

/**
 * Hold the mouse down on a control and read its style while pressed.
 * Chromium applies :hover and :active on the frame after the mouse event, so
 * each read waits for the color to leave the previous state first.
 */
async function pressedStyleOf(page: Page, locator: Locator) {
	const resting = await styleOf(locator);
	await locator.hover();
	await expect.poll(async () => (await styleOf(locator)).background).not.toBe(resting.background);
	const hovered = await styleOf(locator);
	await page.mouse.down();
	await expect.poll(async () => (await styleOf(locator)).background).not.toBe(hovered.background);
	const pressed = await styleOf(locator);
	await page.mouse.up();
	return { hovered, pressed };
}

test('buttons look different while pressed, from hover as well as rest', async ({ page }) => {
	// Reduced motion shortens the color transitions to nothing, so each read
	// sees the settled hover or pressed color rather than a blend.
	await page.emulateMedia({ reducedMotion: 'reduce' });
	await MockApi.install(page, { documents: [makeDocument({ title: 'Field notes' })] });
	await page.goto('/');

	// A primary button (Import files) darkens and sinks while held.
	const primary = page.getByRole('button', { name: 'Import files' });
	await expect(primary).toBeVisible();
	const { hovered, pressed } = await pressedStyleOf(page, primary);
	expect(pressed.background).not.toBe(hovered.background);
	expect(pressed.transform).not.toBe('none');
	expect(hovered.transform).toBe('none');
	expect(pressed.cursor).toBe('pointer');
});

test('checkboxes, their labels and selects show a pointer, and disabled controls show not-allowed', async ({
	page
}) => {
	await MockApi.install(page);
	await page.goto('/settings');

	const checkbox = page.getByRole('checkbox', { name: /Verify every summary sentence/ });
	await expect(checkbox).toBeVisible();
	expect((await styleOf(checkbox)).cursor).toBe('pointer');
	const label = page.locator('label', { has: checkbox });
	expect((await styleOf(label)).cursor).toBe('pointer');

	const select = page.locator('select:not(:disabled)').first();
	await expect(select).toBeVisible();
	expect((await styleOf(select)).cursor).toBe('pointer');

	// A checkbox beside a two-line label keeps its full 20 px box.
	const sizes = await page
		.getByRole('checkbox')
		.evaluateAll((boxes) => boxes.map((box) => Math.round(box.getBoundingClientRect().width)));
	expect(new Set(sizes)).toEqual(new Set([20]));

	await checkbox.evaluate((element) => ((element as HTMLInputElement).disabled = true));
	expect((await styleOf(checkbox)).cursor).toBe('not-allowed');
	expect((await styleOf(label)).cursor).toBe('not-allowed');
});

for (const width of [360, 390]) {
	test(`the header shows the full app name beside the navigation at ${width} px`, async ({ page }) => {
		await page.setViewportSize({ width, height: 700 });
		await MockApi.install(page);
		await page.goto('/');
		const brand = page.getByRole('link', { name: 'Recursive Summarizer, Library' });
		// innerText leaves out text hidden by CSS, so a shortened name would fail.
		await expect(brand).toHaveText(/^¶\s*Recursive Summarizer$/, { useInnerText: true });
		await expect(page).toHaveTitle('Library | Recursive Summarizer');
		const brandBox = await brand.boundingBox();
		const navBox = await page.getByRole('navigation', { name: 'Main' }).boundingBox();
		expect(brandBox && navBox && navBox.y < brandBox.y + brandBox.height / 2).toBe(true);
	});
}

test('below 360 px the header shows only the mark, never a shorter name', async ({ page }) => {
	await page.setViewportSize({ width: 320, height: 700 });
	await MockApi.install(page);
	await page.goto('/');
	const brand = page.getByRole('link', { name: 'Recursive Summarizer, Library' });
	await expect(brand).toBeVisible();
	await expect(brand.getByText('Recursive Summarizer')).toBeHidden();
	// The mark alone is still a full-size target.
	expect((await brand.boundingBox())?.width).toBeGreaterThanOrEqual(44);
});
