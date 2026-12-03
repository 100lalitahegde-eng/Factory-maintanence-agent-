import { test, expect, type Page } from '@playwright/test'

async function reachReview(page: Page) {
  for (let attempt = 0; attempt < 3; attempt++) {
    await page.goto('http://127.0.0.1:3000')
    await page.getByLabel('Machine ID').fill('CNC-02')
    await page.getByLabel('Problem description').fill('Spindle overheating alarm 409. What diagnostic checks and repair steps does the spindle overheating guide list?')
    await page.getByRole('button', {name: 'Run diagnosis'}).click()
    const status = page.getByRole('status')
    await expect(status).toHaveText(/Awaiting review|Insufficient evidence/, {timeout: 840_000})
    if (await status.textContent() === 'Awaiting review') return
  }
  throw new Error('Diagnosis did not produce a plan to review')
}

for (const decision of ['Approve', 'Reject'] as const) {
  test('live FastAPI review: ' + decision, async ({ page }) => {
    test.setTimeout(1_800_000)
    await reachReview(page)
    const citation = page.getByRole('link').first()
    const [source] = await Promise.all([page.waitForEvent('popup'), citation.click()])
    await expect(source.locator('body')).toContainText('Synthetic')
    await source.close()
    await page.getByRole('button', {name: decision, exact: true}).click()
    await expect(page.getByRole('status')).toHaveText(decision === 'Approve' ? 'Work order created' : 'Rejected')
  })
}
