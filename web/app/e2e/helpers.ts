import AxeBuilder from "@axe-core/playwright";
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

export const STAMP = Date.now();

const WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];
const TARGET_SELECTOR =
  "button, a[href], select, input:not([type=hidden]), [role=tab], [role=separator]";
const MIN_TARGET_PX = 24;

export function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

export async function check(name: string, fn: () => Promise<unknown>) {
  await test.step(name, async () => {
    try {
      await fn();
    } catch (err) {
      const message = String(err instanceof Error ? err.message : err).split("\n")[0];
      expect.soft(message, name).toBe("");
    }
  });
}

export async function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(`${page.url()} ${err.message}`));
  page.on("dialog", (dialog) => void dialog.accept());
  return errors;
}

export async function audit(page: Page, label: string) {
  await test.step(`accessibility: ${label}`, async () => {
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.waitForTimeout(300);
      const result = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze();
      const violations = result.violations.map(
        (v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).slice(0, 3).join(", ")}`,
      );
      expect.soft(violations, `axe ${label} [${scheme}]`).toEqual([]);
    }
    await page.emulateMedia({ colorScheme: "light" });
    const small = await page.locator(TARGET_SELECTOR).evaluateAll(
      (els, min) =>
        els
          .filter((el) => (el as HTMLElement).offsetParent !== null)
          .map((el) => ({
            rect: el.getBoundingClientRect(),
            name: (el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 40),
          }))
          .filter(({ rect }) => rect.width > 0 && (rect.width < min || rect.height < min))
          .map(({ rect, name }) => `"${name}" ${Math.round(rect.width)}x${Math.round(rect.height)}`),
      MIN_TARGET_PX,
    );
    expect.soft(small, `targets under ${MIN_TARGET_PX}px on ${label}`).toEqual([]);
  });
}

export async function waitForModels(
  page: Page,
  request: APIRequestContext,
  state: string,
  timeoutMs = 30_000,
) {
  const deadline = Date.now() + timeoutMs;
  let current = "";
  while (Date.now() < deadline) {
    current = (await (await request.get("/health")).json()).models;
    if (current === state) return;
    await page.waitForTimeout(500);
  }
  throw new Error(`models never became ${state} (now ${current})`);
}

export const topicInput = (page: Page) => page.getByPlaceholder(/Type a topic/i);
export const startButton = (page: Page) => page.getByRole("button", { name: "Start session" });
export const readinessPill = (page: Page) => page.getByTestId("readiness-badge");
export const mainText = (page: Page) => page.locator("main").innerText();

export async function ensureModelsLoaded(page: Page, request: APIRequestContext) {
  const state = (await (await request.get("/health")).json()).models;
  if (state === "loaded") return;
  await page.evaluate(() =>
    fetch("/api/models/load", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  );
  await waitForModels(page, request, "loaded", 60_000);
}

export async function openMenu(page: Page, name: string, role: "link" | "button") {
  await page.locator("summary", { hasText: "More" }).click();
  await page.getByRole(role, { name }).click();
}

export async function endLiveSession(page: Page, reviewPattern: RegExp) {
  await page.getByRole("button", { name: "End session" }).last().click();
  await page.getByRole("button", { name: "End session" }).first().click();
  await page.waitForURL(reviewPattern, { timeout: 20_000 });
}
