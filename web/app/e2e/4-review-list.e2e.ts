import { expect, test } from "@playwright/test";
import { STAMP, assert, audit, check, startButton, topicInput, watchErrors } from "./helpers";

const sdRows = 'a[href*="/review/system-design/"]';
const tmRows = 'a[href*="/review/toastmasters/"]';

test("review list", async ({ page, browser }) => {
  const errors = await watchErrors(page);
  await page.goto("/#/review");
  await expect(page.getByLabel("Search sessions")).toBeVisible();
  await audit(page, "review list");

  await check("mode filters", async () => {
    await page.getByRole("link", { name: /^Speeches/ }).click();
    await page.waitForTimeout(800);
    const tm = await page.locator(tmRows).count();
    const sdInTm = await page.locator(sdRows).count();
    await page.getByRole("link", { name: /^Interviews/ }).click();
    await page.waitForTimeout(800);
    const sd = await page.locator(sdRows).count();
    assert(tm > 0 && sd > 0 && sdInTm === 0, `tm=${tm} sd=${sd} sdInTm=${sdInTm}`);
  });

  await check("search filters", async () => {
    const search = page.getByLabel("Search sessions");
    const before = await page.locator('a[href*="/review/"]').count();
    await search.fill("lighthouse");
    await page.waitForTimeout(600);
    const after = await page.locator(sdRows).count();
    await search.fill("");
    assert(after >= 1 && after < before, `${before} -> ${after}`);
  });

  await check("Import session opens a file picker", async () => {
    const [chooser] = await Promise.all([
      page.waitForEvent("filechooser", { timeout: 5_000 }),
      page.getByRole("button", { name: "Import session" }).click(),
    ]);
    assert(!chooser.isMultiple(), "accepts several files");
  });

  await check("Delete session removes it", async () => {
    const rows = page.locator(".sess-item");
    const before = await rows.count();
    const target = rows.filter({ hasText: "Design a lighthouse monitoring service" });
    const row = (await target.count()) ? target.first() : rows.last();
    await row.locator("summary").click();
    await audit(page, "review list with a menu open");
    await row.getByRole("button", { name: /^Delete / }).click();
    const confirm = page.getByRole("button", { name: /^(Delete|Delete session|Yes, delete)$/ });
    if (await confirm.count()) await confirm.last().click();
    await expect(rows).toHaveCount(before - 1);
  });

  await check("Resume reopens a paused session", async () => {
    const other = await browser.newContext({
      baseURL: test.info().project.use.baseURL,
      viewport: { width: 1440, height: 900 },
      permissions: ["microphone"],
    });
    const otherPage = await other.newPage();
    await otherPage.goto("/");
    await topicInput(otherPage).fill(`Design a museum ticketing service ${STAMP}`);
    await startButton(otherPage).click();
    await otherPage.waitForURL(/live\/system-design/, { timeout: 15_000 });
    await otherPage.waitForTimeout(4000);
    await other.close();
    await page.waitForTimeout(3000);
    await page.reload();
    const resume = page.getByRole("link", { name: "Resume" }).first();
    await expect(resume).toBeVisible({ timeout: 5_000 });
    await resume.click();
    await page.getByRole("link", { name: /Resume this session/ }).click();
    await page.waitForURL(/live\//, { timeout: 15_000 });
  });

  expect.soft(errors, "page errors").toEqual([]);
});
