"""Build the sandbox the end-to-end tests run against (spec 11.6: `tradeos demo` data, fake providers).

Creates `<root>/config` (a copy of `config/` with the synthetic data source and no LLM providers,
so only the built-in demo provider answers), `<root>/data` (filled by the demo scan) and
`<root>/web` (a junction or symlink to the repo's `web/`, so `tradeos ui` finds `web/dist`).
No network, no keys. Settings written by the tests land in the copy, never in `config/`.

    python scripts/make_e2e_env.py [root]        # default: .e2e
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def build(root: Path) -> Path:
    if root.exists():
        link = root / "web"
        if link.exists() or link.is_symlink():
            os.rmdir(link)  # a junction or symlink: removes the link only, never the repo's web/
        shutil.rmtree(root, ignore_errors=True)
    (root / "config").parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO / "config", root / "config")
    cfg_path = root / "config" / "tradeos.yaml"
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    doc.setdefault("data", {}).update({"primary": "synthetic", "fallback": None})
    doc["llm"].update({"providers": [], "aliases": {}, "max_briefs_per_scan": 3})
    # Week 9: the local paper broker is on for swing_equity (simulated, offline), so the Paper trading app shows
    doc["paper"] = {
        **doc.get("paper", {}),
        "enabled": True,
        "broker": "local",
        "profiles": ["swing_equity"],
    }
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    prof_path = root / "config" / "profiles.yaml"
    prof = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
    prof["profiles"]["swing_equity"]["paper_enabled"] = True
    prof_path.write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")
    web = root / "web"
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(web), str(REPO / "web")],
            check=True, capture_output=True,
        )  # fmt: skip
    else:
        web.symlink_to(REPO / "web", target_is_directory=True)
    env = {**os.environ, "TRADEOS_DATA_DIR": str(root / "data")}
    subprocess.run(
        [str(Path(sys.executable).with_name("tradeos")), "demo", "--config", str(cfg_path),
         "--data-dir", str(root / "data")],
        check=True, env=env, cwd=REPO,
    )  # fmt: skip
    subprocess.run(  # the pair screen, so the Leaderboard and Ticker view have pairs to show
        [str(Path(sys.executable).with_name("tradeos")), "pairs", "screen", "--profile", "swing_equity", "--config", str(cfg_path)],
        check=True, env=env, cwd=REPO, capture_output=True,
    )  # fmt: skip
    return cfg_path


if __name__ == "__main__":
    print(build(Path(sys.argv[1] if len(sys.argv) > 1 else ".e2e").resolve()))
