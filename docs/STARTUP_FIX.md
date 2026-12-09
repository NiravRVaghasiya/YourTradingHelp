# Sidecar start-up fix (Week 8, part 1)

Target (spec): `/health` under 8 s from a cold start. Week 7: 8.6-11.0 s.

## Measurement

`python -X importtime` on `engine_main` + `discover()` + `api.main` in the source venv (this machine
is slow on imports, so absolute numbers are only for comparison):

| | Cumulative import time |
|---|---|
| Before | 16.8 s warm (22.2 s cold). `scipy.stats` 7.2 s and `lightgbm` 2.9 s, both pulled in at module level by one strategy file (`strategies/ml/lgbm_direction.py`: `import lightgbm`, `from scipy.stats import rankdata`), plus `features/intraday.py` (`scipy.special.ndtr`) |
| After | 6.5 s. No scipy or LightGBM in the start-up path. What is left: pandas 2.1 s, `api.main` 2.3 s, DuckDB 0.4 s, numpy 0.4 s |

Cause: since the Week 6 fix, `engine_main` calls `discover()` before serving, and `discover()` imported
scipy and LightGBM (about 10 s of the 16.8 s here) for a single ML strategy and one indicator.

Not measured: a per-phase timeline of the frozen exe (process start, imports done, listening).
The end-to-end `/health` time of `deploy/smoke_frozen.py` was used instead.

## Fix

1. `lgbm_direction.py`: `lightgbm` imported inside `fit`; `rankdata` replaced by
   `pandas.Series.rank(method="average")` (same tie handling). `intraday.py`: `scipy.special.ndtr`
   imported inside `compute`.
2. `engine_main.preload_native()` imports `scipy.linalg.blas`, `scipy.special`, `scipy.stats` and
   `lightgbm` in a thread started right before `server.run()`. The stdin/parent watcher
   (`watch_orphan`) starts only after that thread has finished the imports, so no DLL load ever
   overlaps a thread blocked in `ReadFile` on stdin (the Week 6 deadlock). The only cost is that
   orphan detection starts a few seconds later; a shell that dies in that window is caught as soon as
   the watcher starts (it sees the dead parent PID or the closed pipe).
3. PyInstaller: spec unchanged. onedir already; no UPX is configured. The unused-module excludes
   (torch, transformers, matplotlib...) were already there; the remaining weight is needed code.

Guards: `tests/unit/test_startup_imports.py` (discovery imports no scipy/LightGBM; preload loads the
list; `preload_native()` precedes `watch_orphan(` in `run`), and the unchanged
`tests/integration/test_desktop_smoke.py` (4 tests, passes).

## Results (`deploy/smoke_frozen.py`, frozen exe, idle machine)

| Build | Runs | `/health` seconds | Smoke contract |
|---|---|---|---|
| Before (Week 7 build) | 5 | 9.9, 9.9, 12.1, 11.9, 12.4 (median 11.9) | 5/5 PASS |
| After (rebuilt) | 20 | sorted: 2.1 x2, 2.2 x6, 2.3 x4, 2.7, 2.8 x3, 3.4 x2, 3.5, 5.0. **Median 2.3 s, max 5.0 s** | **20/20 PASS**, every exit code 0 (exit 0.9-4.5 s) |

Cold: the first run after the rebuild (files not yet in the OS cache) was the 5.0 s one; warm runs
were 2.1-3.5 s. All 20 runs are under the 8 s target.

Remaining floor: Python start-up of the frozen exe plus pandas, FastAPI, uvicorn and DuckDB imports
(about 2 s on this machine). Not tested: a first request that needs LightGBM arriving before the
preload thread finishes (it would import it itself, which is safe because no stdin reader exists
yet).
