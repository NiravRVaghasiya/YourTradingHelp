# PyInstaller one-folder build of the engine sidecar (spec 8.5). Run from the repo root:
#     pip install -e ".[desktop]"  &&  pyinstaller deploy/tradeos-engine.spec --noconfirm
# `keyring` comes from the `desktop` extra: without it the frozen engine has no OS keychain.
# Output: dist/tradeos-engine/ (copied to src-tauri/binaries/tradeos-engine, see tauri.conf.json).
# torch, FinBERT and Chronos are excluded on purpose (optional "AI models pack", spec 8.5).
# Built on Windows with PyInstaller 6.22.3: 205 MB (target under 400 MB); smoke test:
# `python deploy/smoke_frozen.py` (docs/DESKTOP_BUILD_REPORT.md).
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hidden = (
    collect_submodules("tradeos")  # strategies and indicators are imported by discovery
    + collect_submodules("uvicorn")
    + ["websockets", "duckdb", "keyring.backends"]
)
datas = (
    collect_data_files("tradeos")
    + collect_data_files("exchange_calendars")
    + collect_data_files("tzdata")
    + [("../config", "config")]  # default config, seeded to <data-dir>/config on first run
)

a = Analysis(
    ["../src/tradeos/engine_main.py"],
    pathex=["../src"],
    hiddenimports=hidden,
    datas=datas,
    excludes=["torch", "transformers", "chronos", "tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="tradeos-engine", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="tradeos-engine")
