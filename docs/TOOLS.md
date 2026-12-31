# CLI Tools & Recipe Syntax

Radiance installs **8 C++ binaries** (plus optional `rad-pdf` when built with `RAD_PDFIUM_DIR`) and the `rad-export` Python helper script, and builds 2 additional test/dev tools. Run `<tool> --help` for full option lists.

## Installed Tools

| Tool | Purpose |
|---|---|
| `rad-info` | Inspect `.rad` container metadata, tensors, vocab, recipes, unreferenced holes, or loaded plugins and their options (`--plugins`) |
| `rad-convert` | Convert and quantise Hugging Face / GGUF checkpoints (plus vision towers & drafters) into `.rad` containers |
| `rad-sidecar` | Quantise selected plain weights of an existing `.rad` into a sidecar `.rad` (`weight-sidecar`) |
| `rad-kbench` | Verify kernel correctness against `libref` and benchmark throughput/bandwidth (`--bench`, `--report`) |
| `rad-tune` | Auto-tune kernel `RadTunable` axes for a model's declared shapes on the local GPU |
| `rad-schemas` | Print and diff op schemas declared by kernel `.so` plugins |
| `rad-tokcheck` | Validate Radiance's tokenizer against `tokref` and Hugging Face token IDs |
| `rad-yaml` | Convert pre-2.0 `radiance` CLI flags into a `radiance.yaml` file |
| `rad-pdf` | *(Optional, when `RAD_PDFIUM_DIR` is set)* Render PDF document parts to images for VLM ingestion |
| `rad-export` | Python helper script to export a finetuned checkpoint to `.rad` using a stock recipe |

*(Build/test-only C++ tools, not installed: `rad-gbnf-check` for GBNF grammar mask differential checks, `rad-chatparse` for reply/tool parser checks. Offline Python utilities in `tools/`: `dashboard_embed.py`, `gen_grapheme_ucd.py`, `gg_mr_forms.py`, `gptoss_prep.py`, `pad_tp.py`, `pad_verify.py`, `vhead.py`.)*

---

## `rad-info`

```sh
rad-info model.rad                    # summary (arch, tensors, sizes, quant)
rad-info -v model.rad                 # list every tensor and encoding
rad-info --meta model.rad             # metadata table
rad-info --recipe model.rad           # embedded conversion recipe
rad-info --plugins                    # list all plugins found in $RADIANCE_HOME, with their options
rad-info --unreferenced model.rad     # byte ranges reclaimable after --in-place --replace
```

---

## `rad-convert`

Packs a `.gguf`, `.safetensors`, `index.json`, or Hugging Face checkpoint directory into a self-contained `.rad` file:

```sh
rad-convert <input> -o <model.rad> [options]
```

A GGUF split (`<name>-00001-of-0000N.gguf` .. `<name>-0000N-of-0000N.gguf`, as `gguf-split` writes it) is given by its first part: the other parts are read from beside it and the split converts as one checkpoint. A missing part, a part whose `split.*` keys disagree with the first's, a tensor in two parts, or naming a part other than the first stops the conversion.

**Common flags:**
- `--recipe FILE`: Quantisation recipe file (see syntax below).
- `--quant 'PATTERN=QUANTISER:k=v,...'`: Inline rule prepended ahead of `--recipe` (repeatable).
- `--expert-stats FILE`: Ranks the model's experts for the `rank:` recipe rules below. It reads a `radiance-expert-stats` JSON (the file `--expert-stats` serves at runtime) and adds up the `decode` counts of each expert over all layers. Rank 1 is the busiest. You need this flag if a rule names a rank.
- `--list-quantizers`: Print all loaded quantisers and their options.
- `--draft-model DIR`: Bundle a separate drafter repo (e.g. DFlash2) under `draft.`.
- `--add FILE`: Merge additional `.safetensors` files (e.g. separate VAE / text encoder).
- `--tokenizer F` / `--tokenizer2 F` / `--chat-template F`: Bake tokenizer(s) or override chat template.
- `--imatrix F`: Apply llama.cpp importance matrix for weighting and expert popularity profile.
- `--set K=V`: Set metadata key seen by declare and written into container (repeatable).
- `--max-ctx N` / `--max-tok N` / `--kv-cache-dtype bf16|i8`: Declare bounds used to verify kernel coverage.
- `--gpus 0,1`: GPUs used by HIP-accelerated quantisers (e.g. trellis GPTQ).
- `--reuse C --in-place [--replace]`: Append or replace weights in an existing container without rewriting untouched planes.

### Recipe syntax

Write one rule per line (`#` starts a comment). The **first** glob pattern that matches a logical weight name wins. Unmatched weights keep their checkpoint encoding. `$VAR` expands environment variables.

A pattern may instead be `rank:LO-HI`, a place in the expert order that `--expert-stats` gives. Ranks start at 1, and negative ranks count from the end (`rank:-128--1` is the 128 least used experts). `rank:*` is the whole order. It matches a routed expert's weights (a name with `_exps.<id>.`) when that expert's rank is in the range, and nothing else. `rank:LO-HI:GLOB` needs both the rank and a name that the glob matches, because one expert's gate_up and down share a rank but not their options.

You can use any number of ranges, to store one model at several rates. `--expert-stats` prints what each rule decides and a summary for each rate. The other rules decide the weights that no rank rule covers.

```text
# PATTERN                   QUANTISER   KEY=VALUE ...
*.embed_tokens.weight       cast        dtype=bf16
*.lm_head.weight            rtn         codes=i8 block=1x128 scale=bf16
*.self_attn.*_proj.weight   gptq        codes=i8 block=1x256 scale=bf16 transform=fwht256
*.experts.*.weight          gptq        tcq=4 tcq_code=mad block=1x128 scale=bf16
```

**Built-in quantisers (`libquant` + `plugin/exl3quant`):**
- `rtn`: Round-to-nearest (`rule=absmax|mx|fixed|search`).
- `gptq`: Hessian error feedback (`act_order=1`, `tcq_order=1`, `cd=N`, `rescale=1`, `dyn=1`).
- `gptqsim`: Runs `gptq` and stores decoded plain `bf16` (W16A16 simulation).
- `awq`, `autoround`, `paroquant`: Activation-aware / learned rounding / Givens rotation quantisers.
- `ggml`: 19 llama.cpp K-/I-quant and legacy formats (`q4_0`..`q8_0`, `q2_K`..`q6_K`, `iq1_s`..`iq4_xs`).
- `m2xfp4`, `bf16x12`, `cast`: Specialised formats and plain float casts.
- `exl3i` (`plugin/exl3quant`): EXL3-V3 trellis import at any 1/8-bit rate (`mad` codebook).

See `data/recipes/` for production recipes and [`docs/IQR.md`](IQR.md) / [`docs/MOE-W4.md`](MOE-W4.md) for format details.

---

## `rad-sidecar`

Quantises a subset of plain weights from an existing `.rad` into a small sidecar container that you load with `weight-sidecar:` in `radiance.yaml`:

```sh
rad-sidecar model.rad -o sidecar.rad --recipe sidecar.recipe
rad-sidecar model.rad -o adapter.rad --add extra.safetensors   # tensors the container lacks, as stored
```

`--add FILE` (repeatable) writes every plain bf16/f16/f32 tensor of a `.safetensors` under its own name, a weight a plugin declares beyond the container's, such as an out-of-tree architecture's adapter (all tensors in the file must meet the dtype, rank, and non-overlap constraints or the command rejects the file). The engine serves such added entries; an additions-only sidecar is not bound to the container it was written from.

---

## `rad-kbench` & `rad-tune`

**`rad-kbench`** checks kernel correctness against `libref` and benchmarks speed/bandwidth:

```sh
# Replay recorded fixtures (no weights needed)
rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb --bench

# Test kernels resolved for a specific container
rad-kbench -m model.rad --op gemm --bench --report report.md

# Record a minimal fixture from a model
rad-kbench -m model.rad --skeleton model.skel.rad
```

**`rad-tune`** sweeps `RadTunable` axes for a model's declared shapes and writes `<RADIANCE_HOME>/tune/<machine>.tune`:

```sh
rad-tune -m model.rad --tp 2 --kv-cache-dtype i8 --num-speculative-tokens auto
rad-tune -m model.rad --op gemm --dry-run
```

---

## `rad-schemas`, `rad-tokcheck`, `rad-yaml` & `rad-export`

```sh
# Diff op schemas across kernel plugins (used by ctest -R ops_doc)
rad-schemas build/radiance_home/kernels/libref.so build/radiance_home/kernels/libr4d.so

# Verify tokenizer against reference & HF IDs
rad-tokcheck tokenizer.json corpus.txt --hf-dir hf_ids/

# Migrate legacy CLI flags to YAML
rad-yaml --model model.rad --tp 2 --kv-cache-dtype i8 > radiance.yaml

# Export a finetune with a stock recipe
rad-export /path/to/hf-finetune -o out.rad --recipe data/recipes/q38-27b-iq8r.recipe
```

---

## `.omni` and `.hats` containers

- **`.hats` v1.0** (`<model>-v<N>.hats`) holds control vectors in one file: a UTF-8 JSON manifest and 64-byte aligned row-major tensors. SHA-256 covers the whole file, and `artifact_version` is at least 1 and only increases.
- **`.omni` v1.0** (`<model>-v<N>.omni`) is a 4 KiB-aligned, Merkle-rooted file. It contains:
  - an unchanged RAD2 `WEIGHTS` section at offset `4096`. The engine maps it with `RadFile::open_slice` `mmap`, so it copies no weights and keeps `O_DIRECT` alignment.
  - the `.hats` profiles (`auto` by default, `auto_uncensored` on request), which need no CLI flags.
  - memory metadata in `hardware.profiles[]`.
- **Tools:** `rad-info` reads `.rad`, `.omni` and `.hats` files. `omni-pack` builds `.omni` files. `omni-cvec` has `list`, `verify`, `extract`, `remove` and `add`. `add` appends a few MB and does not touch the weight bytes.

---

## Built-in engine modes

Configured under a model entry in `radiance.yaml`:
- **`diagnose: DIR`**: Runs the built-in latency, throughput, concurrency and parity measurement suite ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).
- **`calib-corpus` / `calib-dir`**: Records activation Hessians/Grams for GPTQ/IQR calibration.
- **`kld-record` / `kld-eval`**: Measures KL divergence between a reference container and a quantised container.
