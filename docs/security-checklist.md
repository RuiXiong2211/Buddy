# Security checklist

State of the code on 2026-12-12 (line numbers drift as passes edit), single-user local app (Buddy). Every line was checked against the code and, where noted, against a live fake-model server on a throwaway port. PASS means verified and tested or observed; FAIL means a gap that is still open; PARTIAL means some of it holds; N/A means it does not apply here.

## Network exposure

| # | Item | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Bound to 127.0.0.1 only | PASS | `voice_agent/app_main.py:34` fixes `HOST = "127.0.0.1"` and `app_main.py:335` passes it to `uvicorn.run`; there is no CLI flag for another host. Observed with `lsof`: the listener is `127.0.0.1:<port>` only. Test: `tests/unit/test_gpu_watchdog.py::test_main_binds_loopback_and_caps_websocket_messages`. |
| 2 | Host header allow-list (DNS rebinding) | PASS | `voice_agent/http/middleware.py:19` `host_allowed`, applied to every HTTP request (`:80`) and every websocket (`:101`). Observed: `Host: evil.example` gets 403. Tests in `tests/integration/test_http.py`. |
| 3 | Origin check on `/api/*` | PASS | `middleware.py:83-93`: an `Origin` header, when present, must be an allow-listed loopback origin; every `/api` request, GET included, needs the session cookie; non-GET also needs an allow-listed Origin. Tests: `tests/integration/test_http.py` (`test_get_api_requires_session_cookie_even_with_allowed_origin_or_fetch_site`, `test_non_get_api_requires_allowlisted_origin_and_session_cookie`). |
| 4 | Origin check on `/ws` | PASS | `middleware.py:95-98` requires an allow-listed Origin and Host. |
| 5 | Session cookie required on `/ws` | PASS (fixed in the audio pass) | `_ws_allowed` (`middleware.py:95-98`) now requires the valid cookie as well as the Origin. The bench transport and harness (`bench/p1_transport.py`, `bench/p1_harness.py`), the soak script and the tests send the cookie. Test: `test_http.py::test_websocket_without_or_with_wrong_session_cookie_is_refused`. |
| 6 | Session cookie required on GET `/api/*` | PASS (fixed in the audio pass) | `middleware.py:83-93`: the cookie is required on every `/api` request, so another local process or macOS user can no longer read transcripts or audio with just a forged Origin. Test: `test_http.py::test_get_api_rejects_bogus_cookie_and_foreign_origin`. |
| 7 | Cookie flags | PASS | `voice_agent/http/app.py:86-93`: `HttpOnly`, `SameSite=Strict`, `Path=/`, set only when `/` or `index.html` is served. Observed `Set-Cookie: va_session=...; HttpOnly; Path=/; SameSite=strict`. The token is `secrets.token_urlsafe(32)` (`app.py:154`), new on every server start, compared with `secrets.compare_digest` (`middleware.py:45`). No `Secure` (plain HTTP on loopback) and no expiry (browser-session cookie): acceptable here. |
| 8 | HTTP request size limit | PASS | `BodyLimitMiddleware` (`middleware.py`) caps every HTTP body at 10 MiB by default (20 MiB on `/api/sessions/import`, 11 MiB on `/api/sessions/*/image-reviews` with an exact 10 MiB image check), by `Content-Length` and by counting chunks. Per-route caps stay: workspace 8 MiB (`sessions_api.py`), diagram PNG 6 MiB (`storage/sessions.py`), chat message 4000 chars (`chat_api.py`), image question 500 chars (`image_reviews_api.py`), topic fields 300/120 chars (`topics_api.py`). Tests: `tests/integration/test_body_limit.py`, `test_export_import.py`, `test_image_reviews.py`. |
| 9 | Websocket message size limit | PASS (fixed in this pass) | `app_main.py:35,335`: `ws_max_size` is 1 MiB (uvicorn's default is 16 MiB). Audio frames are about 640 bytes. |
| 10 | Websocket frame validation | PASS | `voice_agent/protocol/codec.py:74` rejects bad magic, type, flags and odd lengths; `ws_session.py:322-332` answers `bad_frame`. |

## Input handling

| # | Item | Result | Evidence |
| --- | --- | --- | --- |
| 11 | Path traversal through session ids | PASS | Ids must `fullmatch` `^\d{8}T\d{6}Z-[a-z0-9]{6}$` (`storage/sessions.py:36,90`); `SessionStore._session_dir` (`:190`) raises before any path is built; the API validates again (`sessions_api.py:24`, `chat_api.py:69-71`). A trailing newline does not slip through `fullmatch`. Tests: `test_sessions_store.py::test_store_rejects_traversal_and_invalid_ids`. The websocket resume id is only compared with the live session id (`ws.py:211-216`), never used as a path. |
| 12 | Path traversal through static files | PASS | `http/app.py:61` `_has_traversal` and `:71` `_resolve_static_file`; tests `test_http.py::test_static_serving_rejects_path_traversal` and `..._raw_asgi_traversal`. |
| 13 | Path traversal through backup archives | PASS | `ops/backup.py` `_safe_parts` skips absolute and `..` members and only regular files and directories are extracted; test `test_restore_rejects_path_traversal_members`. |
| 14 | Image / PNG validation | PARTIAL | Post-session image review (`storage/images.py`) checks magic bytes, Pillow decode, `<= 8,000 px` dimension cap, non-animated check, and downscales to `<= 1,024 px`. Workspace `diagram_png` (`sessions_api.py`) still checks base64, 6 MiB cap, and the 8-byte PNG signature only, leaving Pillow's default decompression-bomb limit as the guard in `models/qwen_vlm.py`. |
| 15 | HTML injection in the client | PASS | `grep -rn "innerHTML\|dangerouslySetInnerHTML\|outerHTML\|insertAdjacentHTML\|document.write\|eval(\|new Function" web/app/src` finds nothing. `web/app/src/components/SafeMarkdown.tsx` turns text into React nodes (code, bold, italic, lists, fenced code) and has no link or image syntax. |
| 16 | SSE injection | PASS | Chat events are JSON objects (`chat_api.py`), parsed on the client and rendered as text through `SafeMarkdown`. |
| 17 | CSP and other response headers | PASS (fixed in the audio pass, verified in a browser) | The index page carries an enforced `Content-Security-Policy` (`app.py:103-108`: `default-src 'self'`, `script-src 'self'`, `worker-src 'self' blob:`, `object-src 'none'`, `frame-ancestors 'none'`) and `X-Content-Type-Options: nosniff`. Checked in headless Chromium against a fake-model server: the app loaded, tldraw rendered and audio played with zero CSP violations; a control page with an inline script did report a violation. The Review page diagram tab was not exercised because the test session had no diagram. Test: `test_http.py::test_app_page_carries_content_security_policy_and_nosniff`. |

## Data at rest and processes

| # | Item | Result | Evidence |
| --- | --- | --- | --- |
| 18 | Data dir, `sessions/` and session dirs are 0700 | PASS (fixed in this pass) | `storage/sessions.py:125-133` `ensure_private_dir` creates missing directories 0700 and tightens a looser one when it writes into it; `SessionStore.secure_permissions` (`:180`) tightens the data dir, `sessions/` and every session dir at each server start (`app_main.py:264`). Tests: `tests/unit/test_storage_permissions.py`. Your existing `~/.voice-agent` is tightened the next time the server starts; the code did not touch it during this pass. |
| 19 | Session files, audio & search DB are 0600 | PASS | Every JSON/PNG write goes through `atomic_write_bytes` (`fsutil.py`), which uses `tempfile.mkstemp` (mode 0600) and `os.replace`; `storage/chat.py` and `storage/images.py` use the same writer. Session audio (`sessions/<id>/audio/`) is written 0600 in a 0700 dir; `conversation.opus` is chmod 0600 before rename. Recording is refused under 2 GB free. `index.sqlite` (and WAL/SHM) is set to 0600 (`search/index.py`). Tests: `test_storage_permissions.py`, `test_search.py`. |
| 20 | Backups are 0600 in a 0700 dir | PASS | `ops/backup.py` creates the dir with 0700 and the archive from `mkstemp`; test `test_backup_file_and_dir_are_private`. |
| 21 | Logs hold no transcript text | PASS | Greps of `logger.` calls show ids, counts and errors, no user speech. The per-turn latency log (`session/latency.py:73-82`) holds timings and the session id only. `~/Library/Logs/voice-agent` is created 0700 by `service.sh`. |
| 22 | launchd job touches only its own files | PASS | `scripts/service.sh` writes `~/Library/LaunchAgents/com.voice-agent.server.plist`, `com.voice-agent.backup.plist` and the log dir; `tests/unit/test_launchd.py` checks `--print` writes nothing and never calls `launchctl`. |
| 23 | Process exits instead of limping on after GPU failure | PASS | `gpu_worker.py` watchdog (exit 75) and out-of-memory path (exit 76); tests in `tests/unit/test_gpu_watchdog.py`. |

## Outbound network and dependencies

| # | Item | Result | Evidence |
| --- | --- | --- | --- |
| 24 | No outbound network at runtime (code) | PASS | `grep -rn "import requests\|import httpx\|from httpx\|urllib\|import socket\|aiohttp\|http.client" voice_agent` finds only `urllib.parse.unquote` (`http/app.py:7`). The only network-capable call is `huggingface_hub.snapshot_download(..., local_files_only=True)` in `models/_hf.py:18`. `httpx` is a declared dependency (`pyproject.toml`) used by tests and bench only. |
| 25 | Offline flag | PASS | `HF_HUB_OFFLINE=1` is set by the plist (`deploy/launchd/com.voice-agent.server.plist`), by `app_main.py:83,154` and `models/_hf.py:6` (`setdefault`, so a value you export yourself wins). |
| 26 | No outbound network at runtime (libraries) | NOT VERIFIED | mlx, mlx-lm, mlx-audio, mlx-vlm, misaki, spaCy, onnxruntime and tldraw were not run with the network blocked. To verify: run one session with a packet filter or Little Snitch denying the python and browser processes, and watch for attempts. The tldraw assets come from the local bundle (`web/app/src/components/TldrawCanvas.tsx:18`, `getAssetUrlsByImport`); whether tldraw performs a licence check over the network is unknown. |
| 27 | Python dependency pins | PARTIAL | `pyproject.toml` has lower bounds only; exact versions and hashes are in `uv.lock`, and the service uses `uv run --no-sync` so nothing is resolved at start. `en-core-web-sm` comes from a GitHub URL (`pyproject.toml`, `[tool.uv.sources]`), fetched only at install. `psycopg[binary,pool]` is only in the `bench` dependency group, for the P0 Postgres benchmarks (`bench/commit_path.py`, `bench/pg_setup.py`); the app does not use it. Model weights are loaded from the local Hugging Face cache without a pinned revision. |
| 28 | JavaScript dependency pins | PASS | `web/app/package.json` uses exact versions (no `^` or `~`), `package-lock.json` is committed, `scripts/check_web.sh` installs with `npm ci`. |
| 29 | tldraw licence | OPEN, your decision | `tldraw` 5.7.0 is source-available, not MIT (`web/app/package.json`). No `licenseKey` is set anywhere in `web/app/src`, so the editor runs unlicensed with the "made with tldraw" watermark. The plan (D-6, `voice-agent-implementation-plan.md`) says to confirm the free hobby licence terms before relying on it: personal, non-commercial use. Read the terms and decide; this checklist does not. |

## What is NOT protected

- Anyone who can run code as your macOS user can read everything: the data dir, the backups, the API, the websocket, the microphone-derived transcripts. Nothing here defends against that.
- Another macOS user on the same Mac cannot read the 0700 directories and, although they can reach `127.0.0.1:<port>`, cannot read transcripts, audio or drive a session without the session cookie (items 3, 5, 6).
- There is no encryption at rest. Sessions and backups are plain JSON, PNG and tar files, protected only by file permissions and by FileVault if you have it on. Backups sit on the same disk.
- There is no authentication beyond the local session cookie. The cookie is required on every `/api` route and on `/ws`; it is a per-start random token that lives in the browser.
- If you loosen the permissions on `~/.voice-agent` (or restore from a tool that does), it is tightened again only at the next server start.
- No rate limiting, no audit log. The CSP (item 17) covers the index page only, not API responses.
- Model files and the Python and Node dependency trees are trusted as installed; there is no signature check beyond the lock files' hashes.
