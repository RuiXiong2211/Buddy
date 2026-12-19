import { expect, test, type Page } from "@playwright/test";
import {
  STAMP,
  assert,
  audit,
  check,
  endLiveSession,
  ensureModelsLoaded,
  mainText,
  startButton,
  topicInput,
  watchErrors,
} from "./helpers";

const NOTE = "- cache hot garages";
const TEMPLATES = ["API and entities", "Functional", "Non-functional", "High level design", "Deep dives"];
const REVIEW_TABS: Array<[string, string | null]> = [
  ["Transcript", "transcript"],
  ["Chat", "chat"],
  ["Scorecard", "scorecard"],
  ["Notes and diagram", "work"],
  ["Image review", "image"],
  ["Overview", null],
];

const notes = (page: Page) => page.getByLabel("Notes", { exact: true }).last();
const audio = (page: Page) => page.locator("audio").first();

async function countUserTurns(page: Page): Promise<number> {
  return page.evaluate(
    () =>
      [...document.querySelectorAll("main *")].filter(
        (el) => el.children.length === 0 && /^you$/i.test(el.textContent?.trim() ?? ""),
      ).length,
  );
}

async function waitUntil(page: Page, timeoutMs: number, done: () => Promise<boolean>) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await done()) return true;
    await page.waitForTimeout(2000);
  }
  return false;
}

test("system design session: live to review", async ({ page, request }, testInfo) => {
  test.setTimeout(15 * 60_000);
  const errors = await watchErrors(page);
  await page.goto("/");
  await ensureModelsLoaded(page, request);

  await page.getByRole("button", { name: /^Strict:/ }).click();
  await topicInput(page).fill(`Design a parking garage occupancy service ${STAMP}`);
  await page.waitForTimeout(1500);
  await startButton(page).click();
  await page.waitForURL(/live\/system-design/, { timeout: 15_000 });
  await page.waitForTimeout(8000);

  await check("live: Strict persona carried into the session", async () => {
    await expect(page.getByTestId("live-persona")).toContainText("Strict");
  });

  await check("live: Pause and Resume", async () => {
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByRole("button", { name: /^Resume/ }).click();
    await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  });

  await check("live: notes save", async () => {
    await notes(page).click();
    await notes(page).pressSequentially(`${NOTE}\n`);
    await expect(page.locator("main")).toContainText("Saved", { timeout: 5_000 });
  });

  for (const name of TEMPLATES) {
    await check(`live: notes template "${name}"`, async () => {
      const before = await notes(page).inputValue();
      await page.getByRole("button", { name, exact: true }).click();
      assert((await notes(page).inputValue()).length > before.length, "notes unchanged");
    });
  }

  await check("live: Diagram tab shows the canvas, Notes returns", async () => {
    await page.getByRole("button", { name: "Diagram", exact: true }).click();
    await page.waitForSelector(".tl-container, .tl-canvas, canvas", { timeout: 15_000 });
    await page.getByRole("button", { name: "Notes", exact: true }).click();
    await expect(notes(page)).toBeVisible();
  });

  await check("live: enough user turns to be scored", async () => {
    const ok = await waitUntil(page, 240_000, async () => (await countUserTurns(page)) >= 8);
    assert(ok, `only ${await countUserTurns(page)} user turns`);
  });
  await audit(page, "live system design");

  await check("live: End session then Keep going stays live", async () => {
    await page.getByRole("button", { name: "End session" }).last().click();
    await page.getByRole("button", { name: "Keep going" }).click();
    expect(page.url()).toContain("/live/system-design");
    await expect(page.getByRole("button", { name: "Keep going" })).toHaveCount(0);
  });

  await endLiveSession(page, /review\/system-design/);
  const reviewUrl = page.url().replace(/\?.*$/, "");

  await check("review: Overview is the default tab", async () => {
    await expect(page.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
  });

  await check("review: scorecard arrives on Overview", async () => {
    const ok = await waitUntil(page, 120_000, async () => {
      const text = await mainText(page);
      if (/failed/i.test(text)) throw new Error(`scoring failed: ${text.slice(0, 200)}`);
      return /Requirements/.test(text) && /drill/i.test(text);
    });
    assert(ok, "no scorecard after 120 s");
  });
  await audit(page, "review system design overview");

  await check("review: evidence quote seeks the audio", async () => {
    const quotes = page.locator("main button").filter({ hasText: /"|“/ });
    assert((await quotes.count()) > 0, "no evidence buttons");
    await quotes.last().click();
  });

  await check("review: play, pause and speed", async () => {
    await audio(page).evaluate((a: HTMLAudioElement) => a.pause());
    await page.getByRole("button", { name: /^Play$|^Pause$/ }).first().click();
    await page.waitForTimeout(800);
    const playing = await audio(page).evaluate((a: HTMLAudioElement) => !a.paused);
    const speed = page.getByRole("combobox", { name: "Playback speed" }).first();
    await speed.click();
    await page.getByRole("option", { name: "1.5x" }).click();
    const rate = await audio(page).evaluate((a: HTMLAudioElement) => a.playbackRate);
    await audio(page).evaluate((a: HTMLAudioElement) => a.pause());
    assert(playing, "audio did not play");
    assert(rate === 1.5, `rate ${rate}`);
    await speed.click();
    await page.getByRole("option", { name: "1x", exact: true }).click();
  });

  for (const [name, param] of REVIEW_TABS) {
    await check(`review: tab ${name}`, async () => {
      await page.getByRole("tab", { name }).click();
      await expect(page.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
      if (param) expect(page.url()).toContain(`tab=${param}`);
    });
  }

  await check("review: Scorecard tab shows the axes", async () => {
    await page.getByRole("tab", { name: "Scorecard" }).click();
    await expect(page.locator("main")).toContainText("Capacity");
    await expect(page.locator("main")).toContainText("Communication");
  });

  await check("review: Notes and diagram shows my notes", async () => {
    await page.getByRole("tab", { name: "Notes and diagram" }).click();
    await expect(page.locator("main")).toContainText("cache hot garages");
  });

  await check("review: transcript search and turn play buttons", async () => {
    await page.getByRole("tab", { name: "Transcript" }).click();
    const turnButtons = page.getByRole("button", { name: /^Play (Agent|You) turn from/ });
    await expect(turnButtons.first()).toBeVisible({ timeout: 30_000 });
    const count = await turnButtons.count();
    assert(count > 0, "no turn play buttons");
    await turnButtons.last().click();
    await audio(page).evaluate((a: HTMLAudioElement) => a.pause());
    const search = page.getByLabel("Search this session");
    await search.fill("zzzz-no-match");
    const filtered = await turnButtons.count();
    await search.fill("");
    assert(filtered < count, `search did not filter (${count} -> ${filtered})`);
  });
  await audit(page, "review system design transcript");

  await check("review: chat suggestion and Clear chat", async () => {
    await page.getByRole("tab", { name: "Chat" }).click();
    await page.getByRole("button", { name: "What was my weakest answer?" }).click();
    const clear = page.getByRole("button", { name: "Clear chat" });
    await expect(clear).toBeEnabled({ timeout: 60_000 });
    await page.waitForTimeout(3000);
    await clear.click();
  });

  await check("review: typed chat message", async () => {
    await page.getByLabel("Chat message").fill("Give me one tip.");
    const send = page.getByRole("button", { name: "Send" });
    await expect(send).toBeEnabled();
    await send.click();
    await expect(page.locator("main")).toContainText("Give me one tip.", { timeout: 10_000 });
  });

  await check("review: image review upload", async () => {
    const image = testInfo.outputPath("upload.png");
    await page.screenshot({ path: image });
    await page.getByRole("tab", { name: "Image review" }).click();
    await page.getByLabel("Choose image file").setInputFiles(image);
    const review = page.getByRole("button", { name: "Review image" });
    await expect(review).toBeEnabled();
    await review.click();
    const ok = await waitUntil(page, 90_000, async () => {
      const section = (await mainText(page)).split("Image review").pop() ?? "";
      if (/\bFailed\b/.test(section)) throw new Error(`image review failed: ${section.slice(0, 160)}`);
      return /\bDone\b/.test(section);
    });
    assert(ok, "no result after 90 s");
  });

  await check("review: Export downloads", async () => {
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 15_000 }),
      page.getByRole("link", { name: "Export" }).click(),
    ]);
    assert(download.suggestedFilename(), "no file name");
  });

  await check("review: back link to the list", async () => {
    await page.getByRole("link", { name: /All system design sessions/ }).click();
    await page.waitForURL(/#\/review/);
  });

  await check("home: Next drill card after a scored session", async () => {
    await page.goto("/");
    await expect(page.locator("main")).toContainText(/Next drill/i, { timeout: 10_000 });
  });
  await audit(page, "home with history");

  await check("review: Delete session button", async () => {
    await page.goto(reviewUrl);
    const id = reviewUrl.split("/").pop() ?? "";
    await page.getByRole("button", { name: "Delete session" }).click();
    await page.getByRole("button", { name: /^(Delete|Delete session|Yes, delete)$/ }).last().click();
    await page.waitForURL((url) => !url.hash.includes(id), { timeout: 10_000 });
    const ids = await page.evaluate(async () =>
      ((await (await fetch("/api/sessions")).json()) as Array<{ id: string }>).map((s) => s.id),
    );
    assert(!ids.includes(id), "session still listed");
  });

  expect.soft(errors, "page errors").toEqual([]);
});
