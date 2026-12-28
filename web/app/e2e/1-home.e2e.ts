import { expect, test, type Page } from "@playwright/test";
import {
  STAMP,
  assert,
  audit,
  check,
  endLiveSession,
  mainText,
  readinessPill,
  startButton,
  topicInput,
  waitForModels,
  watchErrors,
} from "./helpers";

const isHome = (url: URL) => !url.hash || url.hash === "#/";

const topicChips = (page: Page) =>
  page
    .locator("button")
    .evaluateAll((buttons) =>
      buttons.map((b) => b.textContent?.trim() ?? "").filter((t) => /^Design /.test(t)),
    );

test("home page controls", async ({ page, request }) => {
  const errors = await watchErrors(page);
  await page.goto("/");
  await expect(readinessPill(page)).toBeVisible();

  await check("nav Review and Start links", async () => {
    await page.getByRole("link", { name: "Review", exact: true }).click();
    await page.waitForURL(/#\/review$/);
    await page.getByRole("link", { name: "Start", exact: true }).click();
    await page.waitForURL(isHome);
  });

  await check("Buddy logo goes home", async () => {
    await page.goto("/#/review");
    await page.getByRole("link", { name: "Buddy" }).click();
    await page.waitForURL(isHome);
  });

  await check("colour theme toggle cycles", async () => {
    const read = () =>
      page.evaluate(
        () =>
          `${document.documentElement.getAttribute("data-theme")}|${getComputedStyle(document.body).backgroundColor}`,
      );
    const before = await read();
    const button = page.getByRole("button", { name: /colour theme/i });
    const seen = new Set([before]);
    for (let i = 0; i < 3; i++) {
      await button.click();
      seen.add(await read());
    }
    assert(seen.size >= 2, "theme never changed");
    for (let i = 0; i < 6 && (await read()) !== before; i++) await button.click();
  });

  await check("readiness pill expands and collapses", async () => {
    const pill = readinessPill(page);
    const first = await pill.getAttribute("aria-expanded");
    await pill.click();
    const second = await pill.getAttribute("aria-expanded");
    assert(first !== second, `aria-expanded stayed ${first}`);
    if (second === "false") await pill.click();
    await expect(pill).toHaveAttribute("aria-expanded", "true");
  });

  await check("Unload after idle dropdown", async () => {
    const select = page.getByRole("combobox", { name: "Unload after idle" });
    const current = (await select.innerText()).trim();
    await select.click();
    const options = await page.getByRole("option").allInnerTexts();
    const next = options.find((value) => value !== current);
    assert(next, "only one option");
    await page.getByRole("option", { name: next, exact: true }).click();
    await expect(select).toHaveText(next);
    await select.click();
    await page.getByRole("option", { name: current, exact: true }).click();
    await expect(select).toHaveText(current);
  });

  await check("Microphone dropdown lists devices", async () => {
    const mic = page.getByRole("combobox", { name: "Microphone" });
    await mic.click();
    const options = await page.getByRole("option").allInnerTexts();
    assert(options.length >= 1, "no microphone options");
    await page.getByRole("option").last().click();
    await expect(mic).toHaveText(options[options.length - 1].trim());
    await mic.click();
    await page.getByRole("option").first().click();
  });

  await check("Check mic updates the panel", async () => {
    const panel = page.locator("#readiness-details");
    const before = await panel.innerText();
    await page.getByRole("button", { name: "Check mic" }).click();
    await page.waitForTimeout(2500);
    assert((await panel.innerText()) !== before, "nothing changed after Check mic");
  });

  await check("headphones toggle", async () => {
    const box = page.getByLabel(/headphones/i);
    const was = await box.isChecked();
    await box.click();
    assert((await box.isChecked()) !== was, "did not toggle");
    await box.click();
    assert((await box.isChecked()) === was, "did not toggle back");
  });

  await check("Unload models now: pill reports it and opens details", async () => {
    await readinessPill(page).click();
    if ((await readinessPill(page).getAttribute("aria-expanded")) !== "true") {
      await readinessPill(page).click();
    }
    await page.getByRole("button", { name: "Unload models now" }).click();
    await waitForModels(page, request, "unloaded");
    await expect(readinessPill(page)).not.toHaveText(/^Ready/);
    await expect(readinessPill(page)).toHaveAttribute("aria-expanded", "true");
  });

  await check("Start while models are unloaded shows why", async () => {
    await topicInput(page).fill(`Design a tide gauge network ${STAMP}`);
    await page.waitForTimeout(1500);
    await startButton(page).click();
    await page.waitForTimeout(800);
    assert(!page.url().includes("/live/"), "started anyway");
    const line = (await mainText(page))
      .split("\n")
      .find((l) => /model/i.test(l) && /load|unload|ready/i.test(l));
    assert(line, "no reason shown");
  });

  await check("Load models button", async () => {
    await page.getByRole("button", { name: /^Load models/ }).first().click();
    await waitForModels(page, request, "loaded", 60_000);
  });

  await check("top bar Unload models button", async () => {
    await page.goto("/#/review");
    await page.getByRole("button", { name: "Unload models", exact: true }).click();
    await waitForModels(page, request, "unloaded");
    await page.goto("/");
    await page.getByRole("button", { name: /^Load models/ }).first().click();
    await waitForModels(page, request, "loaded", 60_000);
  });

  await check("setup is remembered after a reload", async () => {
    await page.getByRole("button", { name: /Toastmasters speech/ }).click();
    await page.reload();
    await expect(page.getByRole("button", { name: /Toastmasters speech/ })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await page.getByRole("button", { name: /System design interview/ }).click();
  });

  await check("Toastmasters mode hides personas and shows presets", async () => {
    await page.getByRole("button", { name: /Toastmasters speech/ }).click();
    await expect(page.getByRole("button", { name: /Table Topics/ })).toBeVisible();
    await expect(page.getByRole("button", { name: /^Strict:/ })).toHaveCount(0);
    await page.getByRole("button", { name: /System design interview/ }).click();
    await expect(page.getByRole("button", { name: /^Strict:/ })).toBeVisible();
  });

  await check("Shuffle changes topic chips", async () => {
    const before = await topicChips(page);
    await page.getByRole("button", { name: "Shuffle" }).click();
    await page.waitForTimeout(600);
    assert((await topicChips(page)).join() !== before.join(), "chips unchanged");
  });

  await check("topic chip fills the input", async () => {
    const [first] = await topicChips(page);
    await page.getByRole("button", { name: first, exact: true }).click();
    await expect(topicInput(page)).toHaveValue(first);
  });

  await check("Write one for me uses the typed theme", async () => {
    await topicInput(page).fill("payments");
    await page.getByRole("button", { name: "Write one for me" }).click();
    await expect(topicInput(page)).not.toHaveValue("payments", { timeout: 30_000 });
  });

  await check("persona chips select", async () => {
    for (const name of ["Encouraging", "Neutral", "Strict"]) {
      const chip = page.getByRole("button", { name: new RegExp(`^${name}:`) });
      await chip.click();
      await expect(chip).toHaveAttribute("aria-pressed", "true");
    }
    expect(await page.locator("svg.persona-avatar").count()).toBeGreaterThanOrEqual(3);
  });

  for (const name of ["Neutral", "Strict", "Encouraging"]) {
    await check(`Hear ${name} voice`, async () => {
      const [response] = await Promise.all([
        page.waitForResponse((r) => r.url().includes("/preview"), { timeout: 15_000 }),
        page.getByRole("button", { name: `Hear ${name} voice` }).click(),
      ]);
      expect(response.status()).toBe(200);
      const chip = page.locator(`.home-persona-chip[data-persona=${name.toLowerCase()}]`);
      await expect(chip).toHaveClass(/playing/);
      await expect(chip).not.toHaveClass(/playing/, { timeout: 10_000 });
    });
  }

  await check("Start with an empty topic focuses the input", async () => {
    await topicInput(page).fill("");
    await startButton(page).click();
    await expect(topicInput(page)).toBeFocused();
    await expect(page.getByText("Pick or type a topic").first()).toBeVisible();
  });

  await check("Start fully visible at 1440x900", async () => {
    const box = await startButton(page).boundingBox();
    assert(box && box.y + box.height <= 900, `bottom at ${box && box.y + box.height}`);
  });

  await audit(page, "home");

  await check("Start right after typing a topic is not ignored", async () => {
    await topicInput(page).fill(`Design a lighthouse monitoring service ${STAMP}`);
    await startButton(page).click();
    await page.waitForURL(/live\//, { timeout: 5_000 });
    await endLiveSession(page, /review/);
  });

  expect.soft(errors, "page errors").toEqual([]);
});
