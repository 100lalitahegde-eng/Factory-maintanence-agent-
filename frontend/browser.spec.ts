import { test, expect } from '@playwright/test'

for (const decision of ['Approve', 'Reject'] as const) {
  test('live FastAPI review: ' + decision, async ({ page }) => {
    test.setTimeout(900_000)
    await page.goto('http://127.0.0.1:3000')
    await page.getByLabel('Machine ID').fill('CNC-02')
    await page.getByLabel('Problem description').fill('Spindle overheating alarm 409. What diagnostic checks and repair steps does the spindle overheating guide list?')
    await page.getByRole('button', {name: 'Run diagnosis'}).click()
    await expect(page.getByRole('status')).toHaveText('Awaiting review', {timeout: 840_000})
    const citation = page.getByRole('link').first()
    const [source] = await Promise.all([page.waitForEvent('popup'), citation.click()])
    await expect(source.locator('body')).toContainText('Synthetic')
    await source.close()
    await page.getByRole('button', {name: decision, exact: true}).click()
    await expect(page.getByRole('status')).toHaveText(decision === 'Approve' ? 'Work order created' : 'Rejected')
  })
}
