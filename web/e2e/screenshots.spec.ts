import path from "node:path";
import { expect, test } from "@playwright/test";

// Saves one screenshot per main screen and theme under docs/screens. Run with E2E_SHOTS=1.
test.skip(!process.env.E2E_SHOTS, "set E2E_SHOTS=1 to save screenshots");
const out = path.resolve(import.meta.dirname, "..", "..", "docs", "screens");

for (const theme of ["dark", "light"] as const) {
  test(`screens in the ${theme} theme`, async ({ page }) => {
    await page.goto(process.env.E2E_URL!);
    await expect(page.getByTestId("conn")).toHaveAttribute("data-state", "open");
    await page.getByLabel("Theme").selectOption(theme);
    const shot = (n: string) => page.screenshot({ path: path.join(out, `${n}-${theme}.png`) });
    await expect(page.locator("tr[data-symbol]").first()).toBeVisible();
    await page.waitForTimeout(800);
    await shot("1-signal-board");
    await page.locator("tr[data-symbol]").first().click();
    await expect(page.getByTestId("pane-rsi@14")).toBeVisible();
    await page.waitForTimeout(1200);
    await shot("2-ticker");
    await page.getByRole("button", { name: "Backtest lab" }).click();
    await page.getByRole("button", { name: "Run backtest" }).click();
    await expect(page.getByTestId("bt-results")).toBeVisible();
    await page.waitForTimeout(800);
    await shot("3-backtest");
    await page.getByRole("button", { name: "Leaderboard" }).click();
    await expect(page.getByRole("table", { name: "Strategy leaderboard" })).toBeVisible();
    await shot("4-leaderboard");
    await page.getByRole("button", { name: "Agents", exact: true }).click();
    await expect(page.getByTestId("brief-headline")).toBeVisible();
    await shot("5-agents");
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    await shot("6-settings");
    await page.getByRole("button", { name: "Paper trading", exact: true }).click();
    await expect(page.getByTestId("paper-status")).toBeVisible();
    await page.waitForTimeout(600);
    await shot("7-paper-trading");
  });
}
