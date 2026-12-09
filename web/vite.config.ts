import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Dev: the engine runs on 127.0.0.1:8000; the proxy keeps the browser same-origin.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 1500 },
  test: { include: ["tests/unit/**/*.test.ts"], environment: "node" },
});
