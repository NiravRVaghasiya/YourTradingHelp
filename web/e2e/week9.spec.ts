import { expect, test, type Page } from "@playwright/test";

const open = async (page: Page) => {
  await page.goto(process.env.E2E_URL!);
  await expect(page.getByTestId("conn")).toHaveAttribute("data-state", "open");
};
const nav = (page: Page, name: string) => page.getByRole("navigation", { name: "Apps" }).getByRole("button", { name, exact: true });

test("Signal board: the Portfolio plan panel shows volatility against target and exposure", async ({ page }) => {
  await open(page);
  const panel = page.getByTestId("plan-panel");
  await expect(panel.getByRole("heading", { name: "Portfolio plan" })).toBeVisible();
  await expect(panel.getByTestId("plan-vol")).toContainText("against the target");
  await expect(panel.getByTestId("plan-exposure")).toContainText("Gross");
  const clusters = panel.getByRole("group", { name: "Clusters" }).getByRole("button");
  if ((await clusters.count()) > 0) {
    await clusters.first().click();
    await expect(clusters.first()).toHaveAttribute("aria-pressed", "true");
    await expect(panel.locator("tr[data-highlight=yes]").first()).toBeVisible();
  }
});

test("Paper trading: start, sync, then the kill switch asks first and then flattens; reset clears it", async ({ page }) => {
  await open(page);
  await nav(page, "Paper trading").click();
  await expect(page.getByRole("heading", { name: "Paper trading" })).toBeVisible();
  await expect(page.getByText("Simulated orders only")).toBeVisible();
  await expect(page.getByTestId("paper-running")).toHaveText("stopped");
  await page.getByRole("button", { name: "Start session" }).click();
  await expect(page.getByTestId("paper-running")).toHaveText("running");
  await expect(page.getByTestId("paper-limits")).toContainText("Orders");
  await expect(page.getByRole("table", { name: "Paper positions" })).toBeVisible();
  await page.getByRole("button", { name: "Sync now" }).click();
  // the kill switch is always visible (top bar) and asks before it acts
  await page.getByTestId("kill-open").first().click();
  await expect(page.getByTestId("kill-confirm")).toContainText("flatten every paper position");
  await page.getByRole("button", { name: "No, keep trading" }).click();
  await expect(page.getByTestId("paper-kill-state")).toHaveText("clear");
  await page.getByTestId("kill-open").first().click();
  await page.getByTestId("kill-yes").click();
  await expect(page.getByTestId("paper-kill-state")).toContainText("TRIPPED");
  await expect(page.getByRole("button", { name: "Start session" })).toBeDisabled();
  await expect(page.getByTestId("paper-events")).toContainText("kill");
  await page.getByRole("button", { name: "Reset kill switch" }).click();
  await expect(page.getByTestId("paper-kill-state")).toHaveText("clear");
});

test("Backtest lab: robustness heatmap with smoothness, portfolio mode with caps, regime comparison", async ({ page }) => {
  test.setTimeout(240_000);
  await open(page);
  await nav(page, "Backtest lab").click();
  await page.getByRole("tab", { name: "Robustness" }).click();
  await page.getByRole("button", { name: "Run sweep" }).click();
  await expect(page.getByTestId("heatmap")).toBeVisible({ timeout: 120_000 });
  await expect(page.getByTestId("smoothness")).toContainText("Smoothness");
  await page.getByRole("tab", { name: "Portfolio" }).click();
  await page.getByRole("button", { name: "Run portfolio backtest" }).click();
  await expect(page.getByTestId("pbt-caps")).toContainText("every cap respected", { timeout: 180_000 });
  await expect(page.getByRole("table", { name: "Portfolio slices" })).toBeVisible();
  await page.getByRole("tab", { name: "Regime" }).click();
  await page.getByRole("button", { name: "Compare rules and HMM" }).click();
  await expect(page.getByTestId("regime-winner")).toContainText("Winner:", { timeout: 180_000 });
  await expect(page.getByRole("table", { name: "Regime comparison" })).toBeVisible();
  await expect(page.getByTestId("regime-now")).toContainText("now:");
});

test("Leaderboard lists the pairs; Ticker view draws the spread and z of a pair", async ({ page }) => {
  await open(page);
  await nav(page, "Leaderboard").click();
  await expect(page.getByRole("table", { name: "Pair screen" })).toBeVisible();
  await expect(page.getByRole("table", { name: "Pair screen" }).locator("tbody tr").first()).toContainText("/");
  await page.getByRole("tab", { name: /Indicator scorecard/ }).click();
  await page.getByRole("button", { name: "Compute scorecard" }).click();
  await expect(page.getByRole("table", { name: "Indicator scorecard" })).toBeVisible({ timeout: 120_000 });
  await expect(page.getByTestId("score-mt")).toContainText("Multiple testing");
  await nav(page, "Signal board").click();
  await page.locator("tr[data-symbol]").first().click();
  const view = page.getByTestId("pairs-view");
  await expect(view).toBeVisible();
  await expect(view.locator("canvas").first()).toBeVisible();
  await expect(page.getByTestId("pair-legs")).toBeVisible();
});

test("Settings: Portfolio and risk and Paper trading sections save", async ({ page }) => {
  await open(page);
  await nav(page, "Settings").click();
  await page.getByRole("tab", { name: "Portfolio and risk" }).click();
  await page.getByLabel("Target volatility").fill("0.1");
  await page.getByRole("button", { name: "Save portfolio settings" }).click();
  await expect(page.getByTestId("saved-portfolio")).toBeVisible();
  const tok = await page.evaluate(() => sessionStorage.getItem("yourtradinghelp.token"));
  const mid = await page.request.get(`${process.env.E2E_BASE}api/v1/settings`, { headers: { Authorization: `Bearer ${tok}` } });
  expect((await mid.json()).portfolio.target_vol).toBe(0.1);
  await page.getByRole("tab", { name: "Paper trading" }).click();
  await expect(page.getByLabel("Enable paper trading")).toBeChecked();
  await expect(page.getByTestId("paper-settings").getByText("simulated orders only", { exact: false })).toBeVisible();
  await page.getByLabel("Orders per day").fill("40");
  await page.getByRole("button", { name: "Save paper settings" }).click();
  await expect(page.getByTestId("saved-paper")).toBeVisible();
  const token = await page.evaluate(() => sessionStorage.getItem("yourtradinghelp.token"));
  const r = await page.request.get(`${process.env.E2E_BASE}api/v1/settings`, { headers: { Authorization: `Bearer ${token}` } });
  const j = await r.json();
  expect(j.paper.limits.max_orders_per_day).toBe(40);
  expect(j.portfolio.target_vol).toBe(0.1);
});
