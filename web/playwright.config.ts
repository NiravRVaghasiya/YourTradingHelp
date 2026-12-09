import { defineConfig } from "@playwright/test";

// Drives the already-installed Microsoft Edge (`channel`), so no browser is downloaded.
// Set E2E_CHANNEL=chrome to use Chrome instead.
export default defineConfig({
  testDir: "e2e",
  globalSetup: "./e2e/global-setup.ts",
  timeout: 60_000,
  expect: { timeout: 15_000 },
  workers: 1,
  fullyParallel: false,
  reporter: [["list"]],
  use: { channel: process.env.E2E_CHANNEL ?? "msedge", headless: true, viewport: { width: 1400, height: 900 }, trace: "off" },
});
