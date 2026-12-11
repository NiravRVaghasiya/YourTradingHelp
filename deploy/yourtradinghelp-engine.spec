# PyInstaller one-folder build of the engine sidecar (spec 8.5). Run from the repo root:
#     pip install -e ".[desktop]"  &&  pyinstaller deploy/yourtradinghelp-engine.spec --noconfirm
# `keyring` comes from the `desktop` extra: without it the frozen engine has no OS keychain.
# Output: dist/yourtradinghelp-engine/ (copied to src-tauri/binaries/yourtradinghelp-engine, see tauri.conf.json).
# torch, FinBERT and Chronos are excluded on purpose (optional "AI models pack", spec 8.5).
# Built on Windows with PyInstaller 6.22.3: 205 MB (target under 400 MB); smoke test:
# `python deploy/smoke_frozen.py`.
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hidden = (
    collect_submodules("yourtradinghelp")  # strategies and indicators are imported by discovery
    + collect_submodules("uvicorn")
    + ["websockets", "duckdb", "keyring.backends"]
)
datas = (
    collect_data_files("yourtradinghelp")
    + collect_data_files("exchange_calendars")
    + collect_data_files("tzdata")
    + [("../config", "config")]  # default config, seeded to <data-dir>/config on first run
)

a = Analysis(
    ["../src/yourtradinghelp/engine_main.py"],
    pathex=["../src"],
    hiddenimports=hidden,
    datas=datas,
    excludes=["torch", "transformers", "chronos", "tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="yourtradinghelp-engine", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="yourtradinghelp-engine")
