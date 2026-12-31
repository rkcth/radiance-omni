# Installing Radiance Omni on Linux (NVIDIA Ada & Blackwell GPUs)

This beginner-friendly guide walks you through running **Radiance Omni `v3.3.0`** on **Linux** (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an **NVIDIA RTX 40-series (Ada Lovelace `sm_89`)** or **RTX 50-series / RTX PRO 6000 (Blackwell `sm_120`)** GPU — with **zero compiling** and **no Docker required** (plus optional Docker instructions below if you prefer containers).

---

## Option 1 — Zero-Docker Native Linux (Recommended)

In **`v3.3.0`**, you do **not** need Docker, the NVIDIA Container Toolkit, or a host CUDA toolkit installed — just your normal NVIDIA Linux display driver (`>= 570`) and one of our self-contained native bundles.

### Option 1A — Zero-`sudo` Native Bundle (`.tar.zst` — Any x86-64 Linux Distro)

Installs the relocatable native CUDA 12.8 engine + `radiance-omni` CLI under `~/.local/share/radiance-omni/` and `~/.local/bin/` with SHA-256 verification, non-blocking background auto-update staging, and 1-command atomic rollback (`radiance-omni rollback`):

```bash
# Requires zstd (one-time if not already installed: sudo apt install -y zstd  /  sudo dnf install -y zstd  /  sudo pacman -S zstd)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.3.0
export PATH="$HOME/.local/bin:$PATH"

# Verify your NVIDIA driver (>= 570) and GPU architecture (Ada sm_89 / Blackwell sm_120)
radiance-omni doctor

# Browse models & launch (auto-picks the right VRAM tier, verifies SHA-256, launches natively!)
radiance-omni list
radiance-omni run muse            # 16 GB SuperQuant on 4070 Ti Super/4080/5070 Ti, or 32 GB m500 on 5090
radiance-omni run qwen4 --profile multi-agent  # native C++ omni_5 tools + i6-4r KV + multi-agent profile!
radiance-omni run gemma4          # Gemma-4-31B-it 2-profile .omni bundle (6.99x global bf16 KV in v3.3.0!)
```

*(Need to force the CUDA bundle on a headless/multi-vendor box? Add `--backend cuda12` to the `install.sh` line. Existing `v3.2.0` `.omni` files are 100% compatible with `v3.3.0` — zero model re-downloads needed! Already have `v3.1.x` `.omni` files? Run `radiance-omni update --apply` to upgrade in seconds via `< 8 MiB` `.omnipatch` deltas.)*

### Option 1B — Native `.deb` Package (Ubuntu 22.04+ / Linux Mint 21+ / Debian)

Installs `/opt/radiance-omni/` and links `radiance`, `radiance-omni`, `omni-cvec`, `omni-pack`, `rad-info`, `rad-convert`, and `cos_exec_cli` straight into `/usr/bin/` (no `PATH` export needed):

```bash
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-cuda_3.3.0-1_amd64.deb
sudo apt install ./radiance-omni-cuda_3.3.0-1_amd64.deb

radiance-omni doctor
radiance-omni list
radiance-omni run muse
```

*(All release packages and `SHA256SUMS.txt` are published at [`github.com/rkcth/radiance-omni/releases/tag/v3.3.0`](https://github.com/rkcth/radiance-omni/releases/tag/v3.3.0). Prefer launching a downloaded `.omni` file directly without the CLI? Run `radiance ~/models/<file>.omni --port 8000`!)*

---

## Supported Hardware & Driver Requirements

Both the **Zero-Docker Native Linux CUDA 12.8 bundles** (`.tar.zst` / `.deb`) and the unified Docker image **`ghcr.io/rkcth/radiance-omni:cuda-v3.3.0`** (`:cuda-latest` / `:blackwell-v3.3.0` / `:blackwell-latest` all point to the exact same unified `89-real;120-real;120-virtual` build) target **NVIDIA Ada Lovelace (`sm_89`)** and **NVIDIA Blackwell (`sm_120`)** GPUs:

- **Consumer Ada Lovelace (`sm_89`, Single-GPU):** RTX 4090 (24 GB), RTX 4080 / 4080 Super (16 GB), RTX 4070 Ti Super (16 GB), and 8–12 GB RTX 4060 / 4070 (via automatic layer/expert tiering)
- **Consumer Blackwell (`sm_120`):** RTX 5060 Ti (16 GB), RTX 5070 / RTX 5070 Ti (16 GB), RTX 5080 (16 GB), RTX 5090 (32 GB)
- **Workstation / Pro (`sm_89` & `sm_120`):** L40S / RTX 5000–6000 Ada (`sm_89`), RTX PRO 6000 (96 GB, `sm_120`)

> **Important:**
> - **NVIDIA Driver:** Requires **NVIDIA Linux driver `570` or newer** on the host (for CUDA 12.8 runtime & `cuBLASLt 12.8` on both Ada `sm_89` and Blackwell `sm_120`). On **Linux Mint**, open **Driver Manager** and select `nvidia-driver-570-open` (or newer). Verify in a terminal with `nvidia-smi`.
> - **Multi-GPU Ada (`2× 4090`) & Heterogeneous Mixes (`3090 + 4090`):** Marked **Experimental** until live multi-GPU P2P / host-mailbox verification passes. On heterogeneous hosts, `radiance-omni` automatically filters `CUDA_VISIBLE_DEVICES` to supported `sm_89`/`sm_120` GPUs, and the engine refuses unsupported cards at startup with an actionable `CUDA_VISIBLE_DEVICES` hint.
> - **Older NVIDIA GPUs (RTX 20 / 30 series, `sm_75`–`sm_86`):** Not supported by the `sm_89` + `sm_120` CUDA kernel library. (You can still run CPU-only using the AMD/CPU guide — see [`docs/INSTALL_AMD_DOCKER.md`](INSTALL_AMD_DOCKER.md#option-2b--cpu-only-docker-no-supported-gpu).)

---

## Which `.omni` Should I Use? (`v3.3.0`)

All Radiance Omni `.omni` bundles are **single-file, self-verifying containers** (weights + drafter + embedded HATS profiles + hardware metadata in one download) that run identically on **Zero-Docker Native Linux**, **NVIDIA CUDA Docker (`:cuda-v3.3.0`)**, and **AMD ROCm (`:v3.3.0`)**. `radiance-omni run <alias>` downloads and verifies the right file automatically, or you can download manually into `~/models/` from **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)**:

| Your Hardware & Priority | Best `.omni` Pick | Download File (Size) | QualityBench / Disjoint-Dev | Verified `v3.2.0` / `v3.3.0` Fit & Notes |
|---|---|---|---|---|
| **16 GB GPU — Highest Quality Spotlight** *(RTX 5070 Ti / 5060 Ti / 4070 Ti Super / 4080)* | **[Muse-Glimmer-1.5-30B Calibrated SuperQuant](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` (`17.24 GiB`) | **`91.25%`** *(Disjoint-Dev `292/320`)* | `13.06 GiB` VRAM w/ DFlash2 + Vision in RAM · auto `i6r` KV on NVIDIA · 4 profiles |
| **16 GB GPU — Fast Dense All-Rounder** *(RTX 5070 Ti / 5060 Ti / 4070 Ti Super / 4080)* | **[Qwen3.8-27B `3.50 bpw` EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` (`13.37 GiB`, `3.8 KiB` patch) | `71.75%` *(IQ8R ref; `104/120` Dev w/ `i6-4r`)* | `12.07 GiB` VRAM w/ DFlash2 + Vision in RAM · certified `i6-4r` / `i4r` KV on Ada & Blackwell · 4 profiles |
| **16 GB GPU + 64 GB RAM — Max Intelligence** *(RTX 5070 Ti / 4080)* | **[NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** | `nemochonk-nano-95b-a7b-iq8r-df2-v2.omni` (`54.15 GiB`) | **`78.51%` Macro / `83.16%` Micro** *(`v3.3.0` Sealed-Vault: `98.33%` AIME, `82.86%` LCB6, `92.05%` IFEval)* | `expert_tiered`, native `fp8` KV, `tlwu` causal DFlash2 `d=3`, B2-Net loop guard · 4 profiles |
| **32 GB GPU — Highest Benchmark Quality** *(RTX 5090)* | **[Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` (`25.20 GiB`, `3.9 KiB` patch) | **`80.16%`** 🏆 *(all-time local record: `95.93%` IFEval, `84.57%` LCB6, `93.33%` AIME, `92.50%` BFCL)* | `tp=1`, DFlash2 `d=15`, auto `i6r` KV on NVIDIA, universal runtime LoRA · 4 profiles |
| **32 GB GPU — Fastest Coding + Native Tools + Vision** *(RTX 5090; 16 GB w/ `fp8ple`)* | **[Qwen4-35B-A3B `SuperQuant RCO4.3`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni)** ⚡ | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni` (`60.71 GiB`, `7.37 MiB` patch) *(or `...rco43-df2-v4.omni`, `41.64 GiB` for 16 GB)* | **`68.80%` Macro / `75.60%` Micro** *(`v3.2.0` Sealed-Vault `N=1,324`, `0` truncations)* | Native C++ `omni_5` (`38,416` KB docs, zero proxy!) + certified `i6-4r` KV on Ada & Blackwell · 4 profiles |
| **32 GB GPU — Dense 31B Lossless `bf16` KV** *(RTX 5090 / 2× 32 GB)* | **[Gemma-4-31B-it `W4A8 + DFlash`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni)** ✨ | `gemma4-31b-it-w4a8-df-v3.omni` (`21.90 GiB`) | **`70.00%` SWE-60 / `96.67%` Hard-IF** *(Disjoint-Dev)* | Dense 31B + DFlash `d=15` + Vision · `v3.3.0` `6.99×` global `bf16` KV + universal W4A8 LoRA · **2 profiles (`auto` + `auto_uncensored`)** |
| **32 GB GPU — Dense `W8A8` All-Rounder** *(RTX 5090)* | **[Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-iq8r-dflash-v3.omni` (`28.76 GiB`, `1.15 MiB` patch) | **`71.75%`** (`81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6) | `tp=1` + BF16 Vision + DFlash2 + `i6-4r` KV · 4 profiles |
| **2× 32 GB / 96 GB — Ultra-Fast Reasoning MoE** *(2× RTX 5090 / RTX PRO 6000)* | **[NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** 🚀 | `nemochonk-nano-95b-a7b-iq8r-df2-v2.omni` (`54.15 GiB`) | **`78.51%` Macro / `83.16%` Micro** 🏆 *(`v3.3.0` Sealed-Vault: `98.33%` AIME, `82.86%` LCB6, `92.05%` IFEval)* | `tp=2` or `1× 96 GB`, native `fp8` KV, `v3.3.0` EWMA DFlash2 (`d∈{3,5,7}`) + B2-Net · 4 profiles |
| **2× 32 GB / 96 GB — Massive Vision + Long-Context MoE** *(RTX PRO 6000 / 2× RTX 5090)* | **[Qwen3.8-Flash-Next `IQR-v4` + `incoai` DF2](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni)** | `qwen3.8-next-flash-iqr-v4-df2-v3.omni` (`114.00 GiB`) | **`76.49%`** (`95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval) | `TP=2` + `128 GB` RAM or `96 GB` · `incoai` DFlash2 `hc_mean` + auto `i6r` KV · 4 profiles |

#### Built-In Per-Request Profiles & Native Tools

- **Certified NVIDIA KV Auto-Defaults & `v3.3.0` `libbw` Parity:** `v3.3.0` (`618/618` `bw_selftest --cpu-dry-run` PASS, `0 B` spills across all 94 kernels, full `gram_accum`, `gemma4_audio`, and quantization-universal runtime LoRA support) automatically selects **`i6-4r`** on Qwen4-35B-A3B and Qwen3.8-27B (or `i4r` on tight 16 GB VRAM), **`i6r`** on Muse-Glimmer-1.5-30B and Qwen3.8-Flash-Next, **`fp8`** on NemoChonk-Nano-95B, and lossless **`bf16`** on Gemma-4-31B-it — with zero config changes.
- **Native C++ `omni_5` Tools & `B2-Net` Loop Guard (Built In on `:8000`):** `omni_kb_search`, `omni_kb_get` (`38,416` offline docs), `omni_math`, `omni_sym`, sandboxed `omni_lua`, and the `v3.3.0` thinking-only loop breaker + safety net run **natively in C++ inside `radiance` on port `8000`** with zero Python proxy processes!
- **Per-Request Profiles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`):** Switch per request via `"control_vector": "<name>"` (or `false` for unsteered) with zero server restart (`Gemma-4-31B-it` ships with `auto` + `auto_uncensored` only).

---

## Connect Your Apps

Once `radiance-omni run <model>` (or `radiance /path/to/model.omni --port 8000`) is running:

1. **Built-in web dashboard:** Open **`http://localhost:8000`** in your browser.
2. **Any OpenAI- or Anthropic-compatible client** (Open WebUI, Cline, OpenCode, Continue, Pi, SillyTavern, etc.):
   - **OpenAI Base URL:** `http://localhost:8000/v1`
   - **Anthropic Base URL:** `http://localhost:8000` (`/v1/messages`)
   - **API Key:** any placeholder string (e.g. `local`), unless you configured `--api-key`.

---

## Option 2 — Docker Install (Optional)

Prefer containers instead of the native Linux bundles above? You can use either the 2-command CLI in Docker mode or raw `docker` commands.

### Docker Quick Install (CLI)

```bash
# 1. Install CLI only (Docker mode — pulls pinned :cuda-v3.3.0 automatically)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Check driver + container toolkit readiness and launch
radiance-omni doctor
radiance-omni list
radiance-omni run muse            # native C++ omni_5 tools included directly on :8000!
```

### Step 1 — Install Docker + NVIDIA Container Toolkit (One-Time Setup)

Open a terminal and run the block for your distro.

#### Linux Mint / Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y docker.io curl
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

#### Fedora
```bash
sudo dnf install -y moby-engine curl
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
  sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
sudo dnf install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

#### Arch Linux / CachyOS / EndeavourOS
```bash
sudo pacman -S --needed docker nvidia-container-toolkit curl
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**Important:** **Log out and log back in** (or reboot) so your user's `docker` group membership takes effect.

### Step 2 — Run the Built-In GPU Self-Test (No Model Needed)

Verify your Ada (`sm_89`) or Blackwell (`sm_120`) GPU + Docker + NVIDIA toolkit end-to-end with `bw_selftest`:

```bash
docker run --rm --gpus all --ulimit core=0:0 \
  --entrypoint bw_selftest \
  ghcr.io/rkcth/radiance-omni:cuda-v3.3.0 \
  --require-gpu /opt/radiance/share/radiance/kernels/libbw.so /opt/radiance/share/radiance/kernels/libref.so
```

If it finishes with all tests passing (`0 failed`), your Docker setup is 100% ready.

### Step 3 — Start Radiance Omni in Docker (Zero-YAML 1-Command Launch)

```bash
# Example — 16 GB RTX 4070 Ti Super / 4080 / 5060 Ti 16 GB / 5070 Ti (Muse-Glimmer-1.5-30B SuperQuant)
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined --gpus all \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:cuda-v3.3.0 \
  /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000
```

*(On a **32 GB RTX 5090** or **96 GB RTX PRO 6000**, swap the filename to any `.omni` from the table above — e.g., `/models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` or `/models/nemochonk-nano-95b-a7b-iq8r-df2-v2.omni`. Running **2 matching GPUs**? Append `--tp 2` after `--port 8000`!)*

> **Tip:** To validate your launch flags before starting, run the same command with `--rm` instead of `-d --name radiance` and add `--check` at the end.

#### Optional — Using `radiance.yaml` (Multi-Model, Custom Tuning, or `.rad` Files)

For multi-model fleets, custom YAML tuning, or `.rad` files (which still require `--config FILE`), create `~/radiance/radiance.yaml`:

```bash
mkdir -p ~/radiance
cat > ~/radiance/radiance.yaml <<'EOF'
server:
  port: 8000

models:
  default:
    model: /models/YOUR_MODEL.omni   # or /models/YOUR_MODEL.rad for .rad containers
EOF
```

Then mount `-v "$HOME/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro"` and replace `/models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000` with `--config /etc/radiance/radiance.yaml`.

> **Why these Docker flags matter:**
> - `--gpus all`: Exposes your NVIDIA GPU(s) to the container via the NVIDIA Container Toolkit. (To restrict to one card on a multi-GPU system, use `--gpus '"device=0"'`.)
> - `--security-opt seccomp=unconfined`: Allows Linux `io_uring` to stream SSD-backed tables (like Qwen4's lossless BF16 PLE) at full NVMe speed instead of falling back to slow synchronous reads.
> - `--ulimit core=0:0`: Prevents huge crash core dumps on your root drive if anything ever aborts.
> - `--ulimit memlock=-1`: Lets Radiance pin host RAM cleanly for fast PCIe transfers.

### Reach the Server From Another Machine

The server listens on `127.0.0.1` by default, so only the same machine can connect. `--network host` does not change that. To accept other machines, set the listen address and an API key in `~/radiance/radiance.yaml`:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key: your-secret-key
```

Keep the `models:` section from the example above, and start the container with `--config /etc/radiance/radiance.yaml`. Then open port `8000` in the firewall. To start the container again after a reboot, run `docker update --restart unless-stopped radiance`.

### Everyday Docker Cheat Sheet

| Action | Command |
|---|---|
| **View live logs** | `docker logs -f radiance` |
| **Stop the server** | `docker stop radiance` |
| **Start it again later** | `docker start radiance` |
| **Restart after editing `radiance.yaml`** *(when using YAML)* | `docker restart radiance` |
| **Remove container (to switch flags or upgrade)** | `docker rm -f radiance` |
| **Update to the newest release** | `docker pull ghcr.io/rkcth/radiance-omni:cuda-latest && docker rm -f radiance` *(then re-run Step 3)* |

---

## Common Troubleshooting

- **`zstd is required to extract native .tar.zst bundles`:** Install `zstd` (`sudo apt install -y zstd`, `sudo dnf install -y zstd`, or `sudo pacman -S zstd`) and re-run `install.sh --native --version v3.3.0` — or use the `.deb` package on Ubuntu/Mint/Debian.
- **CUDA driver version insufficient / GPU not recognized:** Run `nvidia-smi` on the host and ensure you are on **NVIDIA `570-open` or newer** with an **RTX 40-series (`sm_89`)** or **RTX 50-series / RTX PRO 6000 (`sm_120`)** card.
- **`docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]` (Docker mode):** The NVIDIA Container Toolkit isn't registered with Docker yet. Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` and try Step 2 again.
- **`permission denied` connecting to the Docker daemon socket (Docker mode):** Make sure you ran `sudo usermod -aG docker "$USER"` and **logged out & back in** (or rebooted).
- **Slow Qwen4 boot or `io_uring` warning in logs (Docker mode):** Ensure `--security-opt seccomp=unconfined` is included in your `docker run` command.
- **Want workload profiles, Compose, or advanced options?** See [`docs/WORKLOAD_PROFILES.md`](WORKLOAD_PROFILES.md), [`docs/DOCKER.md`](DOCKER.md), and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
