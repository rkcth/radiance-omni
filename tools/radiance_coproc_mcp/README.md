# `radiance-coproc-mcp`

> **OMNI-ONLY — DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

Pure Python stdlib (zero pip dependencies, 100% CPU-only, `0 B` VRAM) MCP JSON-RPC 2.0 stdio server, OpenAI `/v1/chat/completions` tool loop, and local OpenAI proxy (`radiance-omni-proxy`) wrapping Radiance's `cos_exec_cli` coprocessors and bundled offline primary-source `.skillpack` knowledge base (**5 clean domain bundles** compiling **85 source packs, 38,031 docs, 58,185 cross-linked edges, and 87 `.skillpack`s**).

All tool names strictly follow `omni_*` (`^[a-zA-Z0-9_-]{1,64}$`, zero dots) for 100% compatibility across OpenAI, Anthropic, Gemini, and MCP clients.

`radiance-coproc-mcp` and `radiance-omni-proxy` automatically locate `cos_exec_cli`, `coproc_kb/`, and `skillpacks/` relative to the installed prefix (`../share/radiance/{coproc_kb,skillpacks}`, `RADIANCE_HOME`, `RADIANCE_KB_PATH`, or `/opt/radiance` / `/usr/local`), so **zero CLI path flags are needed**.

---

## Tool Profiles & Exact Schema Token Counts

Token counts below use the deterministic `ceil(utf8_bytes / 4)` estimator (`cos_estimate_tokens`) over compact JSON.

| Profile | Tools | MCP JSON Bytes | MCP Est. Tokens | OpenAI JSON Bytes | OpenAI Est. Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `core` (default) | 6 | `2,391` | `~598` | `2,571` | `~643` |
| `core` (`--no-kb`) | 4 | `1,343` | `~336` | `1,459` | `~365` |
| `all` (`--profile all`) | 9 | `3,318` | `~830` | `3,588` | `~897` |

### Built-In 5 Domain Bundles (`coproc_kb/en/`, 11 Compiled Files)
- **`code`** (`19,857` docs) — Languages, frameworks, stdlibs, compilers, AI/ML/GPU, web/mobile, gamedev, embedded, shell, git, testing
- **`cloud_infra`** (`2,595` docs) — Cloud (AWS/GCP), Kubernetes, Docker/OCI, IaC, DevOps, networking/proxies, OS/concurrency, distributed, data eng
- **`db_security`** (`1,637` docs) — PostgreSQL, SQLite, DuckDB, Valkey, OpenSearch, ORMs, formats/RFCs, OWASP, NIST 800-63, CWE
- **`science_med`** (`9,128` docs) — Physics, chemistry, biology, math, astronomy, earth, materials, medicine, pharmacology, epidemiology, aerospace/safety
- **`world_ref`** (`4,814` docs) — History, humanities, economics, accounting/GAAP, banking, law, supply chain, ISO codes, music theory, culinary

### KB Filtering, Opt-Out & Custom Drop-In Packs
Supported across `radiance-coproc-mcp`, `radiance-omni-proxy`, and `cos_exec_cli`:
- `--no-kb` / `RADIANCE_KB_ENABLED=0` — Hides all KB tools (`omni_kb_*`) and skips KB index loading completely (`0 ms` KB startup) while keeping `omni_math`, `omni_sym`, `omni_lua`, and `omni_verify` active.
- `--disable-packs <csv>` / `RADIANCE_KB_DISABLE_PACKS=<csv>` — Excludes bundles (e.g. `world_ref`), individual subject packs (e.g. `medicine,law`), or jurisdictions (`region:US`, `region:EU`) at load time across search, `omni_kb_get`, `omni_kb_list_packs`, primers, and `LINKS:`.
- `--enable-packs <csv>` / `RADIANCE_KB_ENABLE_PACKS=<csv>` — Strict allowlist accepting bundle names, individual pack IDs, or custom drop-in pack stems (when combined with `--disable-packs`, allowlist is applied first then denylist subtracted).
- **Custom Drop-In `.jsonl` Packs:** Place any private or non-English `.jsonl` file directly in `coproc_kb/` alongside the 5 bundles — zero compile step, auto-indexed on startup, and controllable via `--enable-packs` / `--disable-packs`.
- **Multilingual & Jurisdiction Guidance:** Built-in packs are indexed primarily in English (`en`, plus `es`/`de` reference packs) with `"region"` tags (`US`, `EU`, `global`). `omni_kb_search` prompts models to translate non-English queries to English or Latin/scientific terms, note jurisdiction on law/finance topics, and reply in the user's language.

### Default `core` Profile (6 tools)
1. `omni_kb_search(query, pack?, limit?)` — BM25 search across offline primary-source KB packs (`limit` 1–8, default 3).
2. `omni_kb_get(doc_id)` — Fetch full KB doc by ID (or `id#section`), explicitly returning `LINKS:` neighbor IDs for 2-hop lookup.
3. `omni_math(expr)` — Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator (`<math>`).
4. `omni_sym(expr)` — Symbolic algebra / CAS (`simplify`, `expand`, `diff`, `integrate`, `solve`, `solve_sys`, `factor`; routed to `<math>` CAS engine).
5. `omni_lua(code)` — Sandboxed deterministic Lua 5.4 VM (`<lua>`).
6. `omni_verify(lang, code)` — Offline static / tree-sitter verifier (`py`, `rust`, `cpp`, `js`, `ts`, `go`, `java`, `csharp`, `lua`, `json`, `schema`, `sql`, `diff`, `logic`, `xml`).

### Extended `--profile all` (+3 tools, 9 total)
7. `omni_kb_list_packs(filter?)` — List available offline `.skillpack` IDs and descriptions (optional case-insensitive substring filter).
8. `omni_text(cmd)` — Exact text / word / char / regex / JSON analyzer (`<text>`).
9. `omni_music(xml)` — MusicXML validator (auto-prefixes raw XML with `verify_mxml`) and music-theory engine (`chord`, `scale`, `key`, `interval`, `satb`, `verify_abc`, `abc2mxml`).

---

## MCP Client Configuration

### Claude Desktop / Cursor / OpenCode / Paseo (`mcpServers` JSON)
```json
{
  "mcpServers": {
    "radiance-coproc": {
      "command": "radiance-coproc-mcp"
    }
  }
}
```
Pass `--profile all` for all 9 tools, `--no-kb` / `--disable-packs` / `--enable-packs` for KB scoping, and optionally `--kb-path`, `--skillpacks-dir`, `--cli-bin`, or `--timeout <sec>`.

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.radiance_coproc]
command = "radiance-coproc-mcp"
```

### Local OpenAI Proxy (`radiance-omni-proxy`)
```bash
radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8003
```
Supports `--mode omni_5|omni_5_scoped_v3|omni_6|passthrough`, `--final-answer-reserve-tokens N` (default `4096`), `--client-tools-exclusive` / `--no-client-tools-exclusive` (default: enabled — transparent pass-through whenever any non-`omni_*` client tool is declared), `--no-kb`, `--enable-packs`, `--disable-packs`, `--drop-prior-think auto|always|never`, `--max-model-len N`, and both streaming (`stream: true` — live SSE relay on passthrough/client-tools, buffered tool-loop SSE on multi-round `omni_*`) and non-streaming responses.

---

## OpenAI `/v1/chat/completions` Tool Loop (`openai_tool_loop.py`)

Use `run_with_omni_tools` to run bounded multi-turn tool evaluation against any OpenAI-compatible server (e.g., local `radiance` on port `8002` with `G5.2b` LoRA or stock `Qwen4` / `Qwen3.8-27B`):

```python
from radiance_coproc_mcp import CoprocBackend, run_with_omni_tools

with CoprocBackend(eager_start=True) as backend:
    res = run_with_omni_tools(
        messages=[{"role": "user", "content": "Compute 2^50 + 1 and differentiate x^3 + 2*x."}],
        model="qwen4",
        base_url="http://127.0.0.1:8002/v1",
        profile="core",
        backend=backend,
        max_tool_rounds=6,
        temperature=0.0,
    )
    print(res["content"])
    print(res["lat_s"], res["prompt_tokens"], res["completion_tokens"], res["tool_call_counts"])
```

### Client / Local Tool Override on Clash

Caller-supplied `client_tools` **ALWAYS win** over built-in `omni_*` tools:
1. **Exact & case-insensitive name clash:** `merge_with_client_tools(client_tools, profile=...)` omits any `omni_*` tool whose name appears in `client_tools` (e.g., a client-defined `omni_math` or `OMNI_MATH` replaces built-in `omni_math`).
2. **Never intercepted:** `run_with_omni_tools(..., client_tools=...)` NEVER intercepts or executes any tool call belonging to `client_tools`; caller-owned calls are returned directly in `res["pending_client_tool_calls"]` with `res["finish_reason"] == "client_tool_calls"`.
3. **Domain yielding / explicit overrides:**
   - Pass `yield_on_client_tools=True` to automatically yield overlapping `omni_*` domains when a differently named client tool covers that domain (e.g., client `math_factorial` yields `omni_math`).
   - Or pass `domain_overrides=["math", "kb"]` (or explicit `omni_*` tool names) for deterministic suppression.

```python
from radiance_coproc_mcp import merge_with_client_tools, run_with_omni_tools

client_tools = [
    {
        "type": "function",
        "function": {
            "name": "math_factorial",
            "description": "Compute exact n!",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        },
    }
]

tools = merge_with_client_tools(client_tools, profile="core", yield_on_client_tools=True)
# `omni_math` is omitted; `math_factorial` + the remaining 5 `omni_*` tools are exposed.
```

---

## Testing

```bash
ulimit -c 0
python3 tools/radiance_coproc_mcp/test_radiance_coproc_mcp.py
```
