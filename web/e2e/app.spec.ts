import { expect, test, type Page } from "@playwright/test";

const open = async (page: Page) => {
  await page.goto(process.env.E2E_URL!);
  await expect(page.getByTestId("conn")).toHaveAttribute("data-state", "open");
};

test("opens the Signal board, then a row in Ticker view", async ({ page }) => {
  await open(page);
  // the token fragment is removed from the address bar after the first load
  expect(page.url()).not.toContain("token=");
  await expect(page.getByRole("heading", { name: "Signal board" })).toBeVisible();
  const row = page.locator("tr[data-symbol]").first();
  await expect(row).toBeVisible();
  const sym = await row.getAttribute("data-symbol");
  await row.click();
  await expect(page.getByRole("heading", { name: `Ticker view: ${sym}` })).toBeVisible();
  await expect(page.getByTestId("ticker-chart").locator("canvas").first()).toBeVisible();
  await expect(page.getByRole("table", { name: "Votes" })).toBeVisible();
  await expect(page.getByTestId("pane-rsi@14")).toBeVisible();
});

test("adds an indicator pane", async ({ page }) => {
  await open(page);
  await page.locator("tr[data-symbol]").first().click();
  await expect(page.getByTestId("pane-rsi@14")).toBeVisible();
  await page.getByText(/^momentum \(/).click();
  await page.getByTestId("pick-stoch").click();
  await expect(page.getByTestId("chip-stoch")).toBeVisible();
  await expect(page.getByTestId("ticker-chart").locator("[data-testid^=pane-stoch]")).toBeVisible();
});

test("runs a backtest and shows live progress and results", async ({ page }) => {
  await open(page);
  await page.getByRole("button", { name: "Backtest lab" }).click();
  await page.getByRole("button", { name: "Run backtest" }).click();
  const progress = page.getByTestId("bt-progress");
  await expect(progress).toBeVisible();
  await expect(progress).toContainText("done");
  await expect(page.getByTestId("bt-results")).toBeVisible();
  await expect(page.getByRole("table", { name: "Metrics" })).toBeVisible();
  // progress and completion arrived as WebSocket events, not only by polling
  await progress.locator("summary").click();
  await expect(page.getByTestId("bt-events")).toContainText("job.done");
  await expect(page.getByRole("table", { name: "Trades" }).locator("tr[data-row]").first()).toBeVisible();
});

test("opens a brief with the agent trace", async ({ page }) => {
  await open(page);
  await page.getByRole("button", { name: "Agents", exact: true }).click();
  await page.getByRole("button", { name: /^Explain / }).click();
  await expect(page.getByTestId("live-agent").first()).toBeVisible();
  await expect(page.getByTestId("brief-headline")).toBeVisible();
  await expect(page.getByTestId("grounding")).toContainText("Grounded");
  await expect(page.getByTestId("trace").locator(".agentcard").first()).toBeVisible();
  await expect(page.getByRole("meter", { name: "Briefs today" })).toBeVisible();
});

test("changes a setting and sees it persist", async ({ page }) => {
  await open(page);
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const fee = page.getByLabel("Fee in basis points");
  await expect(fee).toHaveValue("10");
  await fee.fill("12.5");
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByTestId("saved")).toBeVisible();
  await page.reload(); // token is kept for this tab only, so the app reconnects
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await expect(page.getByLabel("Fee in basis points")).toHaveValue("12.5");
  // the value is also what the engine serves
  const token = await page.evaluate(() => sessionStorage.getItem("yourtradinghelp.token"));
  const r = await page.request.get(`${process.env.E2E_BASE}api/v1/settings`, { headers: { Authorization: `Bearer ${token}` } });
  expect((await r.json()).costs.fee_bps).toBe(12.5);
});

test("reconnects after the WebSocket is killed", async ({ page }) => {
  await open(page);
  await page.evaluate(() => (window as unknown as { __yourtradinghelp: { dropSocket(): void } }).__yourtradinghelp.dropSocket());
  await expect(page.getByTestId("conn")).toHaveAttribute("data-state", /reconnecting|connecting/, { timeout: 5_000 }).catch(() => undefined);
  await expect(page.getByTestId("conn")).toHaveAttribute("data-state", "open", { timeout: 20_000 });
  // and it still receives events afterwards: a scan reports its progress
  await page.getByRole("button", { name: "Run scan" }).click();
  await expect(page.getByTestId("job-chip")).toContainText(/last job done|scan:/, { timeout: 30_000 });
});

test("keyboard: command palette and page shortcuts", async ({ page }) => {
  await open(page);
  await page.keyboard.press("Control+k");
  await page.keyboard.type("Leaderboard");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: /^Leaderboard/ })).toBeVisible();
  // Week 8: the statistics columns (DSR, PBO, trust badge) are in the table header
  const lb = page.getByRole("table", { name: "Strategy leaderboard" });
  await expect(lb.getByRole("columnheader", { name: "DSR" })).toBeVisible();
  await expect(lb.getByRole("columnheader", { name: "PBO" })).toBeVisible();
  await expect(lb.getByRole("columnheader", { name: "Trust" })).toBeVisible();
  await page.keyboard.press("g");
  await page.keyboard.press("s");
  await expect(page.getByRole("heading", { name: "Signal board" })).toBeVisible();
});

test("keyboard only: tab to a signal row and open it with Enter", async ({ page }) => {
  await open(page);
  const row = page.locator("tr[data-symbol]").first();
  await expect(row).toBeVisible();
  const sym = await row.getAttribute("data-symbol");
  await page.locator("body").press("Tab"); // skip link first
  await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
  for (let i = 0; i < 40; i++) {
    if (await row.evaluate((el) => el === document.activeElement)) break;
    await page.keyboard.press("Tab");
  }
  await expect(row).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: `Ticker view: ${sym}` })).toBeVisible();
  await page.keyboard.press("5"); // timeframe shortcut: 1h has no demo data and says so
  await expect(page.getByRole("alert")).toContainText("1h");
});

test("dark and light themes both render the board", async ({ page }) => {
  await open(page);
  await page.getByLabel("Theme").selectOption("light");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.getByLabel("Theme").selectOption("dark");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
});

test("profile selector brings its bar size to the Ticker view; the leaderboard names the profile", async ({ page }) => {
  await open(page);
  await page.locator("tr[data-symbol]").first().click();
  await expect(page.getByTestId("profile-tf")).toContainText(": 1d");
  await page.getByLabel("Profile").selectOption("day_equity");
  await expect(page.getByTestId("profile-tf")).toContainText("day_equity: 5m");
  await expect(page.getByRole("button", { name: "5m", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("shade")).toBeVisible(); // session shading is offered on intraday bars
  await expect(page.getByRole("alert")).toContainText("yth fetch --timeframe 5m"); // the demo holds daily bars only
  await page.getByRole("button", { name: "1d", exact: true }).click();
  await expect(page.getByTestId("ticker-chart").locator("canvas").first()).toBeVisible();
  await page.getByRole("navigation", { name: "Apps" }).getByRole("button", { name: "Leaderboard" }).click();
  await expect(page.getByTestId("lb-profile")).toContainText("day_equity");
});
