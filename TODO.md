# TODO

Tracked follow-ups for this fork. Day-to-day work happens on `dev`; changes
reach `main` through a PR.

## Upstream sync (recorded 2026-12-02; not urgent)

`origin/main` is 10 commits past the fork's merge base (`c4d7c36`), including
release 0.21.0: coding-agent integration, the MCP turn floor, installer changes,
a Rust 1.100 toolchain bump, and cloud-service failover.

- [ ] Review what changed: `git log --oneline c4d7c36..origin/main`.
- [ ] Merge `origin/main` into `dev`, resolve conflicts, run the gates.
- Dry run: `git merge-tree --write-tree dev origin/main` auto-merges everything
  except `docs/status.md`, where both sides prepended a session entry. Keep both
  entries, newest first.
- The merge bumps `rust-toolchain.toml`; install that toolchain before building.

## Release and mirror

- [ ] Publish `zh_pinyin.bin`, `NOTICE` and `SHA256SUMS` on the upstream
  `bogdanr/fono-voice` release `pinyin-1`. The fork release is live and Fono's
  pinyin-table default points at the fork; voices and dictionaries still use the
  upstream mirror.
- [ ] Decide the upstream `bogdanr/fono-voice` PR #1 (open). While it is open,
  the fork branch `add-pinyin-table` must stay: it is the PR's head branch.

## Chinese TTS follow-ups

- [x] **Done 2026-12-02:** Kokoro `v1.1-zh` shipped as the default Chinese
  voice with six audited voices (a clearly child-like male replaces the
  gentle-male slot). Design:
  `docs/plans/2026-12-02-kokoro-v1.1-zh-voices-design.md`; ADR 0044.
- [x] **Done 2026-12-02:** the fork mirrors the other mirror releases
  (`ort-1.24.2`, `espeak-ng-1.52`, `onnxruntime-*`), and the download constants
  are folded into one `DEFAULT_BASE_URL`.
- [x] **Done 2026-12-02:** `ensure_voice` detects pinyin with
  `PiperConfig::is_pinyin`, so a sidecar without `phoneme_type` fetches the
  table instead of the espeak dictionary.

## Other

- [ ] Polish occasionally translates instead of cleaning; it falls back to the
  raw transcript. See `dev/docs/open-issues.zh-CN.md` §2.
