import { expect, test, type Page } from "@playwright/test";
import {
  STAMP,
  assert,
  audit,
  check,
  ensureModelsLoaded,
  mainText,
  startButton,
  topicInput,
  watchErrors,
} from "./helpers";

const REVIEW_TABS = ["Overview", "Chat", "Image review", "Transcript"];

async function startSpeech(page: Page, title: string, tableTopics: boolean) {
  await page.goto("/");
  await page.getByRole("button", { name: /Toastmasters speech/ }).click();
  if (tableTopics) await page.getByRole("button", { name: /Table Topics/ }).click();
  await topicInput(page).fill(title);
  await page.waitForTimeout(1500);
  await startButton(page).click();
  await page.waitForURL(/live\/toastmasters/, { timeout: 15_000 });
}

test("toastmasters speech: live to review", async ({ page, request }) => {
  test.setTimeout(10 * 60_000);
  const errors = await watchErrors(page);
  await page.goto("/");
  await ensureModelsLoaded(page, request);
  await startSpeech(page, `A walk that changed my week ${STAMP}`, true);
  await page.waitForTimeout(4000);
  await audit(page, "live toastmasters");

  await check("live: no stat tiles before Finish", async () => {
    const text = await mainText(page);
    assert(!/Words per minute|Fillers/i.test(text), "stat tiles visible");
    assert(/Green at 1:00/.test(text), "pre-green card does not say when green comes");
  });

  await check("live: captions toggle", async () => {
    const box = page.getByLabel("Show live captions");
    const was = await box.isChecked();
    await box.click();
    assert((await box.isChecked()) !== was, "did not toggle");
    await box.click();
  });

  await check("live: Pause and Resume", async () => {
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByRole("button", { name: /^Resume/ }).click();
    await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  });

  await page.waitForTimeout(4000);
  await check("live: Finish speech shows the evaluation and tiles", async () => {
    await page.getByRole("button", { name: /Finish and hear evaluation/ }).click();
    await page
      .getByRole("button", { name: /End session and open review/ })
      .waitFor({ timeout: 60_000 });
    await expect(page.locator("main")).toContainText(/Words per minute/i);
  });

  await check("live: End session and open review", async () => {
    await page.getByRole("button", { name: /End session and open review/ }).click();
    await page.waitForURL(/review\/toastmasters/, { timeout: 20_000 });
  });
  await audit(page, "review toastmasters");

  for (const name of REVIEW_TABS) {
    await check(`review: tab ${name}`, async () => {
      await page.getByRole("tab", { name }).click();
      await expect(page.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
    });
  }

  await check("review: Play from here buttons", async () => {
    const buttons = page.getByRole("button", { name: /^Play from / });
    assert((await buttons.count()) > 0, "none");
    await buttons.last().click();
    await page.locator("audio").first().evaluate((a: HTMLAudioElement) => a.pause());
  });

  await check("review: Try it again starts the same speech", async () => {
    await page.getByRole("tab", { name: "Overview" }).click();
    await page.getByRole("link", { name: "Try it again" }).click();
    await page.waitForURL(/live\/toastmasters/);
    await expect(page.getByRole("button", { name: "Finish and hear evaluation" })).toBeVisible({
      timeout: 15_000,
    });
    await page.waitForTimeout(3000);
    await page.getByRole("button", { name: "Leave" }).click();
    await page.getByRole("button", { name: "Pause and leave" }).click();
  });

  await check("live: End session without finishing", async () => {
    await startSpeech(page, `Why I keep a paper notebook ${STAMP}`, false);
    await page.waitForTimeout(3000);
    await page.getByRole("button", { name: "End without evaluation" }).click();
    await page.getByRole("button", { name: "Keep speaking" }).click();
    assert(page.url().includes("/live/"), "ended without asking");
    await page.getByRole("button", { name: "End without evaluation" }).click();
    await page.getByRole("button", { name: "End session", exact: true }).click();
    await page.waitForURL(/review/, { timeout: 20_000 });
  });

  expect.soft(errors, "page errors").toEqual([]);
});
