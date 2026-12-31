# Radiance Omni

Radiance Omni ([`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni), [`codeberg.org/rkcth/radiance-omni`](https://codeberg.org/rkcth/radiance-omni)) is a multi-vendor community fork of [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance), written in C++20, HIP and CUDA. One process on one port serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation.

It runs on this hardware:

- AMD RDNA4, RDNA3, Strix Halo and RDNA2
- NVIDIA Ada Lovelace (`sm_89`: RTX 40-series, L40S) and Blackwell (`sm_120`: RTX 50-series, RTX PRO 6000)
- x86-64 CPU, for models that have CPU kernels (see [CPU only](docs/INSTALL_AMD_DOCKER.md#option-2b-docker-run-with-a-cpu-only))

![Radiance Omni v3.2.0 BetterBench 26.12.2.2 Speed Shootout](docs/assets/v320_betterbench_speed_shootout.jpg)

The current release is `v3.3.0` ([release notes](docs/RELEASE_NOTES_v3.3.0.md)).

Prebuilt packages and containers are available, so you do not need to compile anything. Start with the [Quick start](#quick-start).

The HTTP and WebSocket API has these endpoints:

- OpenAI-compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`
- Anthropic-compatible: `/v1/messages`
- Reranking and metrics: `/v1/rerank`, `/metrics`, `/tokenize`
- Legacy completion: `/completion`, `/infill`, `/props`

Architectures, kernel libraries and quantisers are `.so` plugins with a stable C ABI (ABI 53, [`docs/PLUGIN.md`](docs/PLUGIN.md)).

---

## Quick start

You need an x86-64 Linux machine. Choose Docker or native:

| | Docker | Native |
|---|---|---|
| Runs | In the background, and starts again after a reboot | In your terminal. To run it in the background, use a service manager |
| NVIDIA needs | Driver 570 or newer, Docker, [NVIDIA Container Toolkit](docs/INSTALL_NVIDIA_DOCKER.md#step-1-install-docker-and-the-nvidia-container-toolkit) | Driver 570 or newer, `zstd` |
| AMD needs | [Docker](docs/INSTALL_AMD_DOCKER.md#step-1-install-docker), your user in the `video` and `render` groups | `zstd`, your user in the `video` and `render` groups |

RX 9000 cards also need Linux 6.12 or newer. RTX 20 and 30 series cards are not supported.

### Install and start

1. Install the Docker or the native version.

   Docker:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
   ```

   Native:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.3.0
   ```

   Ubuntu, Mint and Debian also have a native `.deb` package: see the [AMD](docs/INSTALL_AMD_DOCKER.md) or [NVIDIA](docs/INSTALL_NVIDIA_DOCKER.md) guide.

2. Check the machine. Fix what `doctor` reports before you continue.

   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   radiance-omni doctor
   ```

3. Choose a model. This lists each model with its short name and the VRAM that it needs:

   ```bash
   radiance-omni list
   ```

   [Which `.omni` should I use?](#which-omni-should-i-use-v330) compares the models for each GPU size.

4. Create an API key. Keep the key that this prints.

   ```bash
   KEY="$(openssl rand -hex 32)"; echo "$KEY"
   ```

5. Start the server. Replace `<model>` with the short name, for example `muse` for Muse-Glimmer-1.5-30B. The first start downloads the model: 13 to 114 GiB, depending on the model.

   Docker. The second command makes the server start again after a crash or a reboot:

   ```bash
   radiance-omni run <model> --host 0.0.0.0 --extra-arg "--api-key $KEY" --runtime docker -d
   docker update --restart unless-stopped radiance-omni-8000
   ```

   Native:

   ```bash
   radiance-omni run <model> --host 0.0.0.0 --extra-arg "--api-key $KEY" --runtime native
   ```

   Other machines can connect to this server. To use it only on the same machine, skip step 4 and leave out `--host` and `--extra-arg`.

With Docker, `docker logs -f radiance-omni-8000` shows the progress while the model loads. To stop or restart the server, use `docker stop` or `docker restart` with the name `radiance-omni-8000`.

### Connect

When the model is loaded, send a test request on the server. Replace `<key>` with your API key:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

To connect from another machine, open port 8000 in the server's firewall. Then use these values:

| Setting | Value |
|---|---|
| Base URL in your client | `http://<server-ip>:8000/v1` |
| API key | The key from step 4. If you did not set one and the client requires it, enter any text |
| Dashboard | `http://<server-ip>:8000/` |

The connection is plain HTTP. For access over the internet, put the server behind a VPN or an HTTPS reverse proxy.

### Change a setting

Pass settings as flags to `radiance-omni run`. `--extra-arg` accepts any engine option. With Docker, remove the container first with `docker rm -f radiance-omni-8000`, then repeat step 5 with the new flags and the same key.

Do not edit `~/.cache/radiance-omni/configs/radiance-omni-8000.yaml`. The launcher writes that file from your flags at each launch and overwrites your changes. With Docker, do not delete it either, because the container reads it at each start.

To keep your settings in a file instead, write your own `radiance.yaml`. See the [guide](docs/GUIDE.md#2-configuration-radianceyaml).

### If it does not work

| Problem | Cause and fix |
|---|---|
| Other machines cannot connect | The default address is `127.0.0.1`. Add `--host 0.0.0.0` and open the port in the firewall. An API key does not change the address |
| `401`, or the client asks for a key | With `--api-key`, each request needs the key. Only `/health`, `/v1/health`, `/ping` and the dashboard page work without it. See [API key](docs/GUIDE.md#api-key) |
| The server stops when the terminal closes | A native install runs in the terminal. Use Docker, or run it under a service manager |
| `--runtime native bundle backend is ... which does not match` | The launcher found no supported GPU for the native install. Run `radiance-omni doctor`. Without `--runtime native`, the launcher uses Docker in this case |
| `--detach is only supported with --runtime docker` | Add `--runtime docker` |
| `radiance: command not found` | The Docker install has only `radiance-omni`. The `radiance` command comes with the native install |
| `unable to find group video` | The launcher is too old. Run the Docker `install.sh` line from step 1 again |

### Other commands

| Command | What it does |
|---|---|
| `radiance-omni run <model> --dry-run` | Shows the file, the flags and the exact command, and starts nothing |
| `radiance-omni run <model> --profile multi-agent` | Uses a [workload profile](docs/WORKLOAD_PROFILES.md) |
| `radiance-omni update --apply` | Updates model files with small patches |
| `radiance-omni self-update --apply` | Updates the engine. On native installs, `radiance-omni rollback` undoes it |

---

## Which `.omni` should I use? (`v3.3.0`)

An `.omni` bundle is one file that holds the weights, the drafter, the HATS profiles and the hardware metadata. It verifies itself, and the same file works on AMD and NVIDIA. `v3.2.0` files work with `v3.3.0`, so you do not need to download them again.

Start a model with `radiance-omni run <alias>`. The `v3.3.0` native install has an older model list, so its first `run nemochonk` selects the `v2` file. To get the `v3` file, add `--refresh`.

| Hardware and priority | Alias | Model | File (size) | QualityBench / Disjoint-Dev | Speed and fit, verified on `v3.2.0` / `v3.3.0` |
|---|---|---|---|---:|---|
| 16 GB GPU, highest quality (RTX 5070 Ti / 5060 Ti / 4070 Ti Super, RX 9070 / 9070 XT) | `muse` | [Muse-Glimmer-1.5-30B Calibrated SuperQuant](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` (17.24 GiB) | 91.25% (Disjoint-Dev 292/320; the 32 GB `m500` scores 90.00%) | 13.06 GiB VRAM with DFlash2, vision in RAM. 174.2 tok/s (`c=1`, +29.6%). 219.2K context (13.0× vs stock) with `i6-4r` |
| 16 GB GPU, fast dense all-rounder (RTX 5070 Ti / 5060 Ti / 4070 Ti Super, RX 9070 / 9070 XT) | `qwen3.8-27b` | [Qwen3.8-27B 3.50 bpw EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` (13.37 GiB, 3.8 KiB patch) | 71.75% (IQ8R reference; 104/120 Disjoint-Dev with `i6-4r`) | 12.07 GiB VRAM with DFlash2, vision in RAM. 130.1 tok/s (`c=1`), 311.7 tok/s (`c=8`). +90.9% context (47K at a 15 GiB cap with `i4r`, up to 70K with `i6-4r`) |
| 16 GB GPU and 64 GB RAM, most capable model (RTX 5070 Ti / 4080 / RX 9070) | `nemochonk` | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | 78.51% Macro / 83.16% Micro (`v3.3.0` Sealed-Vault: 98.33% AIME, 82.86% LCB6, 92.05% IFEval, 0 `vis_empty`) | `expert_tiered` (`fp8` KV, `tlwu` causal DFlash2 `d=3`, B2-Net loop guard). 48.8 tok/s (+6.9% vs MTP-3), verified on 16 GB |
| 32 GB GPU, highest benchmark quality (AMD R9700 / RTX 5090) | `muse` | [Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` (25.20 GiB, 3.9 KiB patch) | 80.16%, the highest local score so far (95.93% IFEval, 84.57% LCB6, 93.33% AIME, 92.50% BFCL) | `tp=1`, `i6-4r` KV (4.57 GiB for 1.05M tokens, 6.61 GiB VRAM free). 128.9 tok/s (`c=1`), 261.7 tok/s (`c=8`). `v3.3.0`: +84.3% on mixed `7T+1V`, +133.8% with `TP=2` |
| 32 GB GPU, fastest coding with native tools and vision (AMD R9700 / RTX 5090; 16 GB with `fp8ple`) | `qwen4` | [Qwen4-35B-A3B `SuperQuant RCO4.3`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni) | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni` (60.71 GiB, 7.37 MiB patch) | 68.80% Macro / 75.60% Micro (`v3.2.0` Sealed-Vault `N=1,324`, 0 truncations) | 358.3 tok/s (`c=1`), 984.4 tok/s (`c=8`, `TP=2`). `v3.3.0`: EWMA DF2 +8.2% at `c=4`, Rank-0 ViT (9.33× lower stall). Native C++ `omni_5`, `i6-4r` KV |
| 32 GB GPU, dense 31B with lossless `bf16` KV (AMD R9700 / RTX 5090 / 2× 32 GB) | `gemma4` | [Gemma-4-31B-it `W4A8 + DFlash`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni) | `gemma4-31b-it-w4a8-df-v3.omni` (21.90 GiB) | 70.00% SWE-60 (+5.00 pp) / 96.67% Hard-IF (Disjoint-Dev, 0 `vis_empty`) | DFlash `d=15`, vision. `v3.3.0`: 6.99× global `bf16` KV (327.8K tokens). Opt-in `PRO-KV` (AMD `libr4d`: 930K with `TP=2`, 401K on 1× 32 GB). 2 profiles (`auto`, `auto_uncensored`) |
| 32 GB GPU, dense `W8A8` all-rounder (AMD R9700 / RTX 5090) | `qwen3.8-27b` | [Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-iq8r-dflash-v3.omni` (28.76 GiB, 1.15 MiB patch) | 71.75% (81.67% AIME, 92.24% IFEval, 64.00% LCB6) | `tp=1`, BF16 vision, DFlash2, `i6-4r` KV (202.7K context on 1× 32 GB), runtime LoRA. 4 profiles |
| 2× 32 GB or 96 GB, fastest reasoning MoE (2× R9700 / 2× RTX 5090 / RTX PRO 6000) | `nemochonk` | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | 78.51% Macro / 83.16% Micro (`v3.3.0` Sealed-Vault `N=1,324`: 98.33% AIME, 82.86% LCB6, 92.05% IFEval, 88.25% BFCL) | `tp=2` or 1× 96 GB, `fp8` KV (958.8K context), `v3.3.0` EWMA DFlash2 (`d∈{3,5,7}`). 720.4 tok/s sustained in QualityBench (+62.8%), peak 429.5 tok/s (`c=1`) |
| 2× 32 GB or 96 GB, large vision and long-context MoE (2× R9700 / RTX PRO 6000) | `qwen3.8-flash-next` | [Qwen3.8-Flash-Next `IQR-v4` + `incoai` DF2](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni) | `qwen3.8-next-flash-iqr-v4-df2-v3.omni` (114.00 GiB) | 76.49% (95.00% AIME, 91.75% BFCL, 92.61% IFEval) | `TP=2` with 128 GB RAM, or 96 GB. `incoai` DFlash2 `hc_mean`, auto `i6r` KV. 260.9 tok/s (`c=1`, +18.7%), 469.1 tok/s (`c=4`, +54.8%), +37.0% `64K` prefill |

The engine selects the KV cache type for each model. The [AMD](docs/INSTALL_AMD_DOCKER.md) and [NVIDIA](docs/INSTALL_NVIDIA_DOCKER.md) guides list the types, the supported cards and the driver requirements.

---

## Built-in profiles

A profile is a set of control vectors that steers the model. Each `.omni` file contains its profiles, so you need no extra server flags.

Since `v3.2.0`, five Tier-1 models contain all four profiles: Muse-Glimmer-1.5-30B (16 GB and 32 GB), NemoChonk-Nano-95B-A7B, Qwen3.8-27B (16 GB and 32 GB), Qwen4-35B-A3B (BF16-PLE and FP8-PLE) and Qwen3.8-Flash-Next. By policy, Gemma-4-31B-it contains only `auto` and `auto_uncensored`.

| `control_vector` value | Effect |
|---|---|
| `"auto"` (default) | HATS CAST and `think_exit` for reasoning and coding quality. On Muse 1.5 it also sets `T=0.6` for coding and tool routes. The model's stock safety behaviour does not change, and there is no extra overhead. It also runs when `control_vector` is omitted, `null` or `true`. |
| `"auto_uncensored"` | Adds refusal projection to the request. Coding and math quality does not degrade. |
| `"prose_en"` | Natural English literary prose with fewer clichés. It is separate from `auto`, so it does not affect IFEval or coding. |
| `"prose_de"` | Natural, idiomatic German literary prose. |
| `false` | Turns all control vectors off. |

You choose the profile for each request, and the server does not restart:

```sh
# Normal mode (default — HATS CAST + think_exit, stock safety untouched):
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Solve ..."}]}'

# Uncensored mode on a single chat/stream (HATS CAST + think_exit + uncensored):
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","control_vector":"auto_uncensored","messages":[{"role":"user","content":"Write a noir thriller scene..."}]}'
```

### Use one profile for every request

Set `control-vector-default` on the server to choose the profile for requests that do not name one. `v3.3.0` and `v3.4.0-preview.1` do not have this option.

```sh
radiance-omni run nemochonk --extra-arg '--control-vector-default auto_uncensored'
```

In `radiance.yaml`, put it under the model:

```yaml
models:
  nemochonk:
    model: /models/nemochonk-nano-95b-a7b-iq8r-df2-v3.omni
    control-vector-default: auto_uncensored
```

- To combine up to three profiles, separate the names with commas.
- A request can still choose for itself. `"control_vector": "auto"` or `true` runs `auto`, and `false` runs no vector.
- If the model has no profile with that name, the server does not start, and the error gives the name.

On `v3.3.0` and `v3.4.0-preview.1`, the client must ask each time. Clients that cannot change the request body can send the header `X-Control-Vector: auto_uncensored`.

---

## Model support tiers

The tiers keep engineering and verification work on the strongest models for each hardware size.

| Tier | Models | Support |
|---|---|---|
| Tier 1, flagship | `Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B`, `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Gemma-4-31B-it` | Full `.omni` bundles (4 profiles, or 2 on Gemma-4), HATS/CAST updates, new Omni features, full QualityBench verification, priority bug fixes |
| Tier 2, supported | Notable models that upstream Radiance supports | Full engine support, automatic `omni_5` tools and offline knowledge bases, optional profile defaults. Smoke-tested, with no ongoing HATS work |
| Tier 3, maintenance only | Superseded models or models in lower demand, including `Ripple-65B` after `v3.0.0` | Bug fixes and smoke tests only. No HATS or feature updates after `v3.0.0` |

---

## Features

| Feature | Details |
|---|---|
| GPU and CPU backends | AMD, NVIDIA and x86-64 kernel libraries, chosen at start: [`docs/KERNELS.md`](docs/KERNELS.md) |
| `.omni` and `.hats` files | One verified file for weights, drafter and profiles: [`docs/TOOLS.md`](docs/TOOLS.md#omni-and-hats-containers) |
| Control vectors (HATS / CAST v3+) | Steering on the GPU, chosen by the prompt or by the request: [`docs/GUIDE.md`](docs/GUIDE.md#control-vectors) |
| Reasoning budget (`think_exit`) | Closes the thinking block when the budget runs out: [`docs/GUIDE.md`](docs/GUIDE.md#early-exit-from-thinking-think_exit) |
| Parallel test-time compute | Runs several branches of one answer and returns the best: [`docs/GUIDE.md`](docs/GUIDE.md#parallel-test-time-compute-ttc) |
| Automatic defaults (OMNI-ONLY) | KV cache type, prefix cache, sampling and drafting, set from the model and hardware: [`docs/OMNI_DEFAULTS.md`](docs/OMNI_DEFAULTS.md) |
| Workload profiles (OMNI-ONLY) | `--profile balanced\|quality\|multi-agent\|long-context`: [`docs/WORKLOAD_PROFILES.md`](docs/WORKLOAD_PROFILES.md) |
| Offline tools and knowledge base (OMNI-ONLY) | `omni_5` tools in the server, an MCP server and 38,406 docs: [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md#offline-tools-and-knowledge-base) |
| Multilingual guard (OMNI-ONLY) | Opt-in. Stops Qwen4-35B-A3B from putting stray Chinese characters in replies in other languages: [`docs/MULTILINGUAL_GUARD_QWEN4.md`](docs/MULTILINGUAL_GUARD_QWEN4.md) |

OMNI-ONLY features are not in upstream Radiance.

---

## Models and control vectors on Hugging Face

The full collection is at [https://huggingface.co/rkcth](https://huggingface.co/rkcth).

| Category | Model / bundle | Repository |
|---|---|---|
| Control vectors | Qwen3.8-Flash-Next and Qwen3.8-27B CAST v3+ (also in [`control-vectors/`](control-vectors/)) | [`rkcth/Radiance-Control-Vectors`](https://huggingface.co/rkcth/Radiance-Control-Vectors) |
| Multimodal MoE (Qwen4) | Qwen4-35B-A3B (QSA sparse attention, PLE n-gram table, vision, MTP): `IQ8R` / `IQ4R-v4` / `IQ3R-v4` | [`IQ8R`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ8R), [`IQ4R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`IQ3R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ3R-v4) |
| Text / MoE LLM | Swift-1.5 Qwen3.8-Flash-Next (AutoRound) | [`rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance`](https://huggingface.co/rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance) |
| Multimodal MoE | Huihui Gemma-4 26B-A4B-it Abliterated (INT8) | [`rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8`](https://huggingface.co/rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8) |
| Multimodal dense | Huihui Gemma-4 31B-it Abliterated (W4A8) | [`rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8`](https://huggingface.co/rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8) |
| Video (FL2VA) | MiniMax-H3 FL2VA (W4A8) | [`rkcth/MiniMax-H3-FL2VA-Radiance-W4A8`](https://huggingface.co/rkcth/MiniMax-H3-FL2VA-Radiance-W4A8) |
| Video (Ref2VA) | MiniMax-H3 Ref2VA (W4A8) | [`rkcth/MiniMax-H3-Ref2VA-Radiance-W4A8`](https://huggingface.co/rkcth/MiniMax-H3-Ref2VA-Radiance-W4A8) |
| Video (TI2V) | Wan 2.2 TI2V-5B (BF16) | [`rkcth/Wan-2.2-TI2V-5B-Radiance-BF16`](https://huggingface.co/rkcth/Wan-2.2-TI2V-5B-Radiance-BF16) |
| Image edit | Krea 2 Raw Edit (IQ8R) | [`rkcth/Krea-2-Raw-Radiance-Edit-IQ8R`](https://huggingface.co/rkcth/Krea-2-Raw-Radiance-Edit-IQ8R) |
| Image generation | Qwen-Image 2.1 Uncensored (IQ8R) | [`rkcth/Radiance-IQ8R-from-Qwen-Image-2.1-Uncensored`](https://huggingface.co/rkcth/Radiance-IQ8R-from-Qwen-Image-2.1-Uncensored) |

[`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) lists every supported architecture.

---

## Hardware requirements

The table in [Which `.omni` should I use?](#which-omni-should-i-use-v330) gives the hardware for each `.omni` file. For `.rad` models and recipes, [`data/recipes/VRAM_TIERS.md`](data/recipes/VRAM_TIERS.md) lists the valid VRAM and system RAM configurations.

---

## Build from source

You need Linux, git, CMake 3.21+, Ninja and a C++20 compiler (`clang` / `clang++`).

### AMD ROCm (RDNA4, RDNA3, Strix Halo) or CPU only

```sh
./build.sh                                                 # build for attached AMD GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only (libavx / libref)
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific AMD targets
```

### NVIDIA Ada (`sm_89`) and Blackwell (`sm_120`)

This build covers RTX 40/50-series, L40S and RTX PRO 6000 cards. You also need CUDA Toolkit 12.8+ (`nvcc` and `libcublasLt`), and Clang for the C++20 host code.

```sh
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CUDA_HOST_COMPILER=g++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADIANCE_CUDA=ON \
  -DRAD_WITH_HIP=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="89-real;120-real;120-virtual"

cmake --build build-cuda --target radiance libbw libref libavx bw_selftest -j"$(nproc)"

# Run live CUDA parity selftest vs libref:
build-cuda/bin/bw_selftest --require-gpu \
  build-cuda/radiance_home/kernels/libbw.so \
  build-cuda/radiance_home/kernels/libref.so
```

To build the Blackwell container instead, use [`deploy/blackwell/Dockerfile.blackwell`](deploy/blackwell/Dockerfile.blackwell):

```sh
docker build -f deploy/blackwell/Dockerfile.blackwell -t radiance-omni-blackwell:sm120 .
docker run --rm --gpus all --security-opt seccomp=unconfined --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 radiance-omni-blackwell:sm120
```

---

## Run a source build

Since `v3.1.0`, an `.omni` bundle starts with one command and needs no `radiance.yaml`. The engine sets the context length, concurrency, expert tiering in host RAM and vision placement from the available VRAM.

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance /models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni --port 8000
# Optional overrides: --tp N  --max-model-len N  --max-num-seqs N  --gpu-memory-mib N  --check
```

For several models, `.rad` files or your own settings, create a `radiance.yaml`. [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) list all keys.

```yaml
server:
  port: 8000

models:
  qwen38-flash-next:
    model: rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance
    tp: 2
    ttc-default-mode: auto
    max-ttc-seqs: 16
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

Then open the dashboard at `http://localhost:8000/`, or send a chat request:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-flash-next","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

---

## Convert a checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into one `.rad` file. Its recipes are in `data/recipes/`.

```sh
# Pack as-is (BF16)
build/bin/rad-convert /path/to/checkpoint -o model-bf16.rad --max-ctx 4096

# Convert Ripple-65B + DFlash2 drafter with IQR-V4 recipe
build/bin/rad-convert /path/to/Ripple-65B-Preview \
  --draft-model /path/to/Ripple-65B-Preview-DFlash2 \
  --recipe data/recipes/ripple-65b-iq4r-df2.recipe \
  -o ripple-65b-iq4r-df2.rad
# Pack a .rad + .hats profile into one versioned .omni v1.0 container (zero-copy WEIGHTS at @4096)
build/bin/omni-pack --weights model-bf16.rad --hats default=model-v1.hats --version 1 -o model-v1.omni

# Inspect any .rad, .omni, or .hats container (shows artifact_version & hardware.profiles[])
build/bin/rad-info model-v1.omni

# O(MB) append-only .hats v1 -> v2 swap without rewriting weight bytes
build/bin/omni-cvec add model-v1.omni model-v2.hats --name default --default -o model-v2.omni
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for the options of `rad-convert`, `rad-sidecar`, `rad-info`, `omni-pack`, `omni-cvec`, `rad-kbench` and `rad-tune`.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

### Install and run

| Document | Contents |
|---|---|
| [`docs/INSTALL_AMD_DOCKER.md`](docs/INSTALL_AMD_DOCKER.md) | Linux install, native or Docker, for AMD GPUs (RX 9000, RX 7000, Strix Halo) and CPU |
| [`docs/INSTALL_NVIDIA_DOCKER.md`](docs/INSTALL_NVIDIA_DOCKER.md) | Linux install, native or Docker, for NVIDIA Ada (`sm_89`, RTX 40-series, L40S) and Blackwell (`sm_120`, RTX 50-series, RTX PRO 6000) |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup of a multi-GPU AMD Linux host |
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, tuning (memory, TP, context, speculation, TTC), HTTP and WebSocket API reference |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Several models on one server: parking, eviction, pools, hot reload |
| [`docs/WORKLOAD_PROFILES.md`](docs/WORKLOAD_PROFILES.md) | Workload profiles (`balanced`, `quality`, `multi-agent`, `long-context`), override flags, auto-update and rollback (OMNI-ONLY) |
| [`docs/OMNI_DEFAULTS.md`](docs/OMNI_DEFAULTS.md) | Automatic defaults, how to turn them off, `/server_info` schema (OMNI-ONLY) |
| [`control-vectors/README.md`](control-vectors/README.md) | Bundled CAST v3+ control vectors, quick start and `radiance.yaml` example |
| [`docs/MULTILINGUAL_GUARD_QWEN4.md`](docs/MULTILINGUAL_GUARD_QWEN4.md) | Multilingual guard `v2` for Qwen4-35B-A3B: architecture, zero-sync GPU kernels, live A/B benchmarks (OMNI-ONLY) |
| [`docs/KNOWLEDGE_BASE_CATALOG.md`](docs/KNOWLEDGE_BASE_CATALOG.md) | All 87 offline knowledge packs, their libraries and versions, monthly refresh, how to request additions (OMNI-ONLY) |
| [`docs/omni_manifest.json`](docs/omni_manifest.json) | Catalog of `.omni` bundles that `radiance-omni` reads: SHA-256, size, VRAM tier, `min_engine_semver`, `container_abi` (OMNI-ONLY) |

### Tools and internals

| Document | Contents |
|---|---|
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml` and others) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and notes for each family |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | The built-in `diagnose` self-measurement mode |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | How to write kernel, architecture and quantiser `.so` plugins (ABI 53) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between architecture plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries (`libr4d`, `libhalo`, `libr3d`, `libbw`, `libavx`, `libref`) and `rad-kbench` |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1 to V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long context (KV streamed from the host, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Tensor parallelism on any number of cards (TP3/TP4), and LoRA on rotated trunks |
| [`spec.md`](spec.md) | Engine architecture specification |

### Release notes

[`v3.3.0`](docs/RELEASE_NOTES_v3.3.0.md), [`v3.2.0`](docs/RELEASE_NOTES_v3.2.0.md), [`v3.1.1`](docs/RELEASE_NOTES_v3.1.1.md), [`v3.1.0`](docs/RELEASE_NOTES_v3.1.0.md), [`v3.0.0`](docs/RELEASE_NOTES_v3.0.0.md) (with the QualityBench comparison against Claude Sonnet 5.5 and Opus 5.5), [`v2.9.0`](docs/RELEASE_NOTES_v2.9.0.md)

---

## Attribution and license

Radiance Omni is a community fork of [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance). You can support upstream development on [Patreon](https://patreon.com/StillDeadCode).

The license is [Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights and control vectors keep their own licenses.
