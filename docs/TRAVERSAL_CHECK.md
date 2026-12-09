# Static-file path traversal check

Question from `WEEK4B_REPORT.md`: `/../../pyproject.toml` through curl answered 200 and nobody looked at the body.

**Result: not vulnerable. No change to `api/static.py`.** The 200 is the SPA fallback: the body is the 390-byte `web/dist/index.html`.

## Method

`tradeos ui --no-open --no-scheduler --port 8123` ran as a background process on 127.0.0.1 with the sandbox config copy (`.e2e/`, demo data, `web` junction). `scripts/probe_traversal.py` sent 46 raw paths over a plain socket (no client normalisation) and compared each body with `web/dist/index.html` and with markers from files outside `web/dist` (`pyproject.toml`, `win.ini`, `static.py`). curl was also run with `--path-as-is` for `/../../pyproject.toml` (200, 390 bytes, index.html) and `/%2e%2e/%2e%2e/pyproject.toml` (200, 390 bytes), and `/assets/index-CR5qUF13.js` (200, 1,024,477 bytes, `text/javascript`: a real asset is served). The engine was stopped afterwards (`/health` refused, no process left).

## Results

Every probe returned status 200 with the index.html body (`index`). None returned content from outside `web/dist` (`LEAK` count 0).

| Form | Probes | Result |
|---|---|---|
| Raw dot-dot, 1 to 8 levels, at `/` | `/../pyproject.toml`, `/../../pyproject.toml`, `/../../../../../../../../pyproject.toml`, `/..//..//pyproject.toml` | 200 index |
| Percent-encoded | `/%2e%2e/%2e%2e/pyproject.toml`, `/%2E%2E%2Fpyproject.toml`, `/..%2fpyproject.toml`, `/.%2e/.%2e/...`, `/%c0%ae%c0%ae/...` (overlong), `/..;/..;/...` | 200 index |
| Double-encoded | `/%252e%252e/...`, `/%252e%252e%252f...`, `/..%255c...` | 200 index |
| Backslash | `/..\pyproject.toml`, `/..%5c..%5c...`, `/%2e%2e%5c...` | 200 index |
| Under `/assets/` | `/assets/../../pyproject.toml`, `/assets/../../../...`, `/assets/%2e%2e/%2e%2e/...`, `/assets/..%2f..%2f...`, `/assets/..%5c..%5c...`, `/assets/..\..\...` | 200 index |
| Under an SPA route | `/signals/../../../pyproject.toml`, `/signals/..%2f..%2f..%2fpyproject.toml` | 200 index |
| Absolute path | `/etc/passwd`, `//etc/passwd`, `/%2fetc%2fpasswd` | 200 index |
| Windows drive letter / UNC | `/C:/Windows/win.ini`, `/C:\Windows\win.ini`, `/C%3A/...`, `/C%3A%5CWindows%5Cwin.ini`, `//C:/...`, `/%5C%5C127.0.0.1%5Cc$%5C...`, `/c:pyproject.toml` | 200 index |
| Null byte | `/pyproject.toml%00.html`, `/index.html%00/../../pyproject.toml`, `/%00`, `/..%00/pyproject.toml`, `/../../pyproject.toml%00.js`, `/assets/.%00./pyproject.toml` | 200 index (no 500) |
| Files in the repo but outside `dist` | `/pyproject.toml`, `/src/tradeos/api/static.py`, `/web/dist/index.html` | 200 index |
| Controls | `/`, `/signals` | 200 index |

## Why it is safe

`api/static.py` resolves `root / path` and serves it only when it is a file and `is_relative_to(root)`; anything else gets `index.html`. A drive letter or absolute path makes `root / path` leave the root and fails the check. uvicorn also collapses plain `..` segments before routing.

## Regression test

`tests/integration/test_static_traversal.py` starts uvicorn on a free port with `mount_web` over a temp `dist` that has a secret file beside it and in `web/`, sends 22 raw paths over a socket, and asserts the secret never appears and any 200 is the index. It also checks that `/assets/a.js` and a client route still work. 23 tests pass. The older TestClient test (`test_engine_serves_the_built_app_or_says_it_is_missing`) could not see these cases because the client normalises paths.

## Not checked

Windows only (Python 3.x, uvicorn on this venv). Symlinks or junctions inside `web/dist` are not probed; `resolve()` would follow them, so a junction placed inside `dist` pointing outside would be served. Nothing in the build creates one. Hosted mode behind a reverse proxy was not tested.
