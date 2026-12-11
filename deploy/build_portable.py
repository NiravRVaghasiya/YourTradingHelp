"""Build the portable Windows app (D169): no installer, unzip and double-click YourTradingHelp.exe.

    python deploy/build_portable.py              # engine + Rust shell + folder + zip
    python deploy/build_portable.py --skip-engine  # reuse dist/yourtradinghelp-engine

Output: dist/YourTradingHelp/ (YourTradingHelp.exe next to yourtradinghelp-engine/) and dist/YourTradingHelp-<version>-windows-x64.zip.
The shell finds the engine next to its own exe (Tauri's resource dir when not installed); data
and keys stay per user (%APPDATA%\\dev.yourtradinghelp.desktop, Windows Credential Manager), not in the
folder. Needs Node, Rust (MSVC) and the project venv with the `desktop` extra.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
TAURI = ROOT / "web" / "node_modules" / ".bin" / ("tauri.cmd" if os.name == "nt" else "tauri")


def run(*cmd: str | Path) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def main() -> None:
    if "--skip-engine" not in sys.argv:
        run(
            sys.executable, "-m", "PyInstaller", "deploy/yourtradinghelp-engine.spec", "--noconfirm"
        )
        run(sys.executable, "deploy/smoke_frozen.py")
    sidecar = ROOT / "src-tauri" / "binaries" / "yourtradinghelp-engine"
    shutil.rmtree(sidecar, ignore_errors=True)
    shutil.copytree(DIST / "yourtradinghelp-engine", sidecar)
    env_path = Path.home() / ".cargo" / "bin"
    os.environ["PATH"] = f"{env_path}{os.pathsep}{os.environ['PATH']}"
    run(TAURI, "build", "--no-bundle")  # builds the web app first (beforeBuildCommand)

    release = ROOT / "src-tauri" / "target" / "release"
    out = DIST / "YourTradingHelp"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy2(release / "yourtradinghelp-desktop.exe", out / "YourTradingHelp.exe")
    shutil.copytree(sidecar, out / "yourtradinghelp-engine")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE.txt")
    ver = json.loads((ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))[
        "version"
    ]
    zip_base = DIST / f"YourTradingHelp-{ver}-windows-x64"
    shutil.make_archive(str(zip_base), "zip", DIST, "YourTradingHelp")
    assert (out / "yourtradinghelp-engine" / "yourtradinghelp-engine.exe").is_file(), (
        "engine missing from folder"
    )
    print(f"portable app: {out}\nzip: {zip_base}.zip")


if __name__ == "__main__":
    main()
