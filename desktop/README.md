# Radiance Omni Desktop (Phase 1 MVP)

ChatGPT-first native desktop app for **Radiance Omni**, built with **Tauri v2 (Rust)** + **React 19** + **Tailwind CSS v4** — requiring **zero Node.js runtime** on end-user machines.

## Architecture

- **`crates/omni-desktop-core/`** — Pure-Rust workspace library (zero GTK/WebKit dependency so `cargo test` runs deterministically anywhere):
  - `engine.rs`: Hardware probe, zero-setup local engine supervisor (`127.0.0.1:8002` with silent `8003..=8010` fallback), stale PID recovery, seamless model swapping, Windows Job Object / Unix process cleanup, plain-English stderr advisory classification.
  - `steering.rs`: NimbleNewt-derived `L05` interruption & mid-flight steering (`contextRevision` monotonic fencing, `LateResult` digest drop, `cancel` vs `finish_and_hold` pause/resume, sealed deepest-first child stop).
  - `sse.rs`: `tokio` + `reqwest` streaming `/v1/chat/completions` client (`stream: true`, `control_vector`, `reasoning_effort`) and incremental parser for split `<think>...</think>` tags, tool calls, `omni_5` pills, and malformed chunks.
  - `db.rs`: Local SQLite store (`rusqlite` bundled) for conversations, messages, thinking blocks, tool pill logs, attachments, and preferences.
  - `pairing.rs`: 1-time 6-digit LAN/Tailscale pairing codes (5-minute TTL, constant-time compare, attempt lockout) + OS-Keychain-safe remote credential storage.
  - `connect_apps.rs`: One-click setup configs for Cursor, Cline, OpenCode, Pi, and Claude Code — keeping `omni_5` offline tools and HATS/CAST steering active by default.
  - `models.rs`: `omni_manifest.json` parser, plain-English hardware fit classifier, free disk space pre-check, resumable HTTP Range downloader with SHA-256 verification.
- **`src-tauri/`** — Thin Tauri v2 shell exposing typed IPC commands & streaming events to the React frontend.
- **`src/`** — React 19 + TypeScript + Tailwind CSS v4 ChatGPT-first UI with 2-click onboarding, streaming Markdown, collapsible thought process & `omni_5` pills, drag-and-drop file attachments, mid-flight steering controls, Connect Apps modal, and hidden Developer Drawer (`Ctrl/Cmd+Shift+D`).

## Local Verification

```bash
cd desktop
pnpm install --frozen-lockfile
pnpm typecheck
pnpm test
pnpm build
cargo test -p omni-desktop-core
```
