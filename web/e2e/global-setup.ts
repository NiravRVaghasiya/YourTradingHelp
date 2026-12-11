import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";

const repo = path.resolve(import.meta.dirname, "..", "..");
const exe = process.platform === "win32" ? "Scripts" : "bin";
const python = process.env.E2E_PYTHON ?? path.join(repo, ".venv", exe, process.platform === "win32" ? "python.exe" : "python");
const yourtradinghelp = path.join(repo, ".venv", exe, process.platform === "win32" ? "yth.exe" : "yth");
const PORT = process.env.E2E_PORT ?? "8765";

/** Build the demo sandbox (copy of config, synthetic data, demo provider), start `yth ui` on it, read its token. */
export default async function setup(): Promise<() => Promise<void>> {
  if (!existsSync(path.join(repo, "web", "dist", "index.html"))) throw new Error("run `npm run build` first: web/dist is missing");
  const root = path.join(repo, ".e2e");
  execFileSync(python, [path.join(repo, "scripts", "make_e2e_env.py"), root], { cwd: repo, stdio: "ignore", timeout: 300_000 });
  const child: ChildProcess = spawn(yourtradinghelp, ["ui", "--no-open", "--no-scheduler", "--port", PORT, "--config", path.join(root, "config", "yourtradinghelp.yaml")], {
    cwd: repo, env: { ...process.env, YOURTRADINGHELP_DATA_DIR: path.join(root, "data") }, stdio: ["ignore", "pipe", "pipe"],
  });
  const url = await new Promise<string>((resolve, reject) => {
    let buf = "";
    const t = setTimeout(() => reject(new Error(`engine did not print its app link: ${buf}`)), 60_000);
    child.stdout!.on("data", (d: Buffer) => {
      buf += d.toString();
      const m = /app:\s+(\S+)/.exec(buf);
      if (m) { clearTimeout(t); resolve(m[1]!); }
    });
    child.on("exit", (c) => reject(new Error(`engine exited ${c}: ${buf}`)));
  });
  process.env.E2E_URL = url;
  process.env.E2E_BASE = url.split("#")[0];
  // The link is printed before the engine listens; wait for /health so the first test cannot race it.
  const deadline = Date.now() + 60_000;
  for (;;) {
    try {
      if ((await fetch(`${process.env.E2E_BASE}health`)).ok) break;
    } catch {
      /* not listening yet */
    }
    if (Date.now() > deadline) throw new Error("engine did not answer /health within 60 s");
    await new Promise((r) => setTimeout(r, 250));
  }
  return async () => {
    child.removeAllListeners("exit");
    if (process.platform === "win32" && child.pid) execFileSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" });
    else child.kill();
  };
}
