# Installing Radiance Omni on Linux (AMD GPUs & CPU)

This beginner-friendly guide walks you through running **Radiance Omni `v3.3.0`** on **Linux** (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an **AMD GPU** — or **CPU-only** — with **zero compiling** and **no Docker required** (plus optional Docker instructions below if you prefer containers).

---

## Option 1 — Zero-Docker Native Linux (Recommended)

In **`v3.3.0`**, you do **not** need Docker or a full host ROCm SDK installed — just a supported Linux kernel (`>= 6.12` for RX 9000 / RDNA4), membership in the `video` and `render` groups (`sudo usermod -aG video,render "$USER"`, then log out & back in), and one of our self-contained native bundles.

### Option 1A — Zero-`sudo` Native Bundle (`.tar.zst` — Any x86-64 Linux Distro)

Installs the relocatable native ROCm engine + `radiance-omni` CLI under `~/.local/share/radiance-omni/` and `~/.local/bin/` with SHA-256 verification, non-blocking background auto-update staging, and 1-command atomic rollback (`radiance-omni rollback`):

```bash
# Requires zstd (one-time if not already installed: sudo apt install -y zstd  /  sudo dnf install -y zstd  /  sudo pacman -S zstd)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.3.0
export PATH="$HOME/.local/bin:$PATH"

# Verify kernel, video/render groups, and GPU readiness
radiance-omni doctor

# Browse models & launch (auto-picks the right VRAM tier, verifies SHA-256, launches natively!)
radiance-omni list
radiance-omni run muse            # 16 GB SuperQuant on RX 9070 / 9070 XT, or 32 GB m500 on R9700
radiance-omni run qwen4 --profile multi-agent  # native C++ omni_5 tools + i6-4r KV + multi-agent profile!
radiance-omni run gemma4          # Gemma-4-31B-it 2-profile .omni bundle (6.99x global bf16 KV in v3.3.0!)
```

*(Need to force the ROCm bundle on a headless/multi-vendor box? Add `--backend rocm` to the `install.sh` line. Existing `v3.2.0` `.omni` files are 100% compatible with `v3.3.0` — zero model re-downloads needed! Already have `v3.1.x` `.omni` files? Run `radiance-omni update --apply` to upgrade in seconds via `< 8 MiB` `.omnipatch` deltas.)*

### Option 1B — Native `.deb` Package (Ubuntu 22.04+ / Linux Mint 21+ / Debian)

Installs `/opt/radiance-omni/` and links `radiance`, `radiance-omni`, `omni-cvec`, `omni-pack`, `rad-info`, `rad-convert`, and `cos_exec_cli` straight into `/usr/bin/` (no `PATH` export needed):

```bash
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-rocm_3.3.0-1_amd64.deb
sudo apt install ./radiance-omni-rocm_3.3.0-1_amd64.deb

radiance-omni doctor
radiance-omni list
radiance-omni run muse
```

*(All release packages and `SHA256SUMS.txt` are published at [`github.com/rkcth/radiance-omni/releases/tag/v3.3.0`](https://github.com/rkcth/radiance-omni/releases/tag/v3.3.0). Prefer launching a downloaded `.omni` file directly without the CLI? Run `radiance ~/models/<file>.omni --port 8000`!)*

---

## Supported Hardware

Both the **Zero-Docker Native Linux ROCm bundles** (`.tar.zst` / `.deb`) and the prebuilt Docker image **`ghcr.io/rkcth/radiance-omni:v3.3.0`** (`:latest`) include GPU kernels for:

- **AMD RDNA4:** Radeon RX 9070 / RX 9070 XT / Radeon AI PRO R9700 (`gfx1201`, `gfx12-generic`)
- **AMD RDNA3 & Strix Halo:** Radeon RX 7000 series (`gfx11-generic`) & Ryzen AI Max / Strix Halo (`gfx1151`)
- **x86-64 CPU:** Automatic fallback (`libavx` / `libref`) if no GPU is passed

> **Kernel & group note for AMD GPUs:**
> - **RX 9000 / RDNA4 GPUs:** Make sure your Linux kernel is **6.12 or newer** so the built-in `amdgpu` driver recognizes RDNA4 cards. On **Linux Mint 22+**, open **Update Manager → View → Linux Kernels** to install the latest HWE/6.12+ kernel in two clicks, then reboot.
> - **Device permissions:** Make sure your user is in the `video` and `render` groups (`sudo usermod -aG video,render "$USER"`, then log out & back in).

*(Using an **NVIDIA RTX 40-series Ada or RTX 50-series Blackwell GPU**? See the **[NVIDIA Install Guide](INSTALL_NVIDIA_DOCKER.md)** instead.)*

---

## Which `.omni` Should I Use? (`v3.3.0`)

All Radiance Omni `.omni` bundles are **single-file, self-verifying containers** (weights + drafter + embedded HATS profiles + hardware metadata in one download) that run identically on **Zero-Docker Native Linux**, **AMD ROCm Docker (`:v3.3.0`)**, and **NVIDIA CUDA (`:cuda-v3.3.0`)**. `radiance-omni run <alias>` downloads and verifies the right file automatically, or you can download manually into `~/models/` from **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)**:

| Your Hardware & Priority | Best `.omni` Pick | Download File (Size) | QualityBench / Disjoint-Dev | Verified `v3.2.0` / `v3.3.0` Speed & Fit |
|---|---|---|---|---|
| **16 GB GPU — Highest Quality Spotlight** *(RX 9070 / 9070 XT)* | **[Muse-Glimmer-1.5-30B Calibrated SuperQuant](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` (`17.24 GiB`) | **`91.25%`** *(Disjoint-Dev `292/320`, matches/beats 32 GB `m500`!)* | `13.06 GiB` VRAM w/ DFlash2 + Vision in RAM · **`174.2 tok/s` (`c=1`, `+29.6%`)** · **`219.2K` ctx** w/ `i6-4r` |
| **16 GB GPU — Fast Dense All-Rounder** *(RX 9070 / 9070 XT)* | **[Qwen3.8-27B `3.50 bpw` EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` (`13.37 GiB`, `3.8 KiB` patch) | `71.75%` *(IQ8R ref; `104/120` Dev w/ `i6-4r`)* | `12.07 GiB` VRAM w/ DFlash2 + Vision in RAM · **`130.1 tok/s` (`c=1`) / `311.7 tok/s` (`c=8`)** · **`+90.9%` ctx** w/ `i4r`/`i6-4r` |
| **16 GB GPU + 64 GB RAM — Max Intelligence** *(RX 9070 / 9070 XT)* | **[NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** | `nemochonk-nano-95b-a7b-iq8r-df2-v2.omni` (`54.15 GiB`) | **`78.51%` Macro / `83.16%` Micro** *(`v3.3.0` Sealed-Vault: `98.33%` AIME, `82.86%` LCB6, `92.05%` IFEval)* | `expert_tiered` (`fp8` KV, `tlwu` causal DFlash2 `d=3`, B2-Net loop guard) · **`48.8 tok/s`** verified on 16 GB! |
| **32 GB GPU — Highest Benchmark Quality** *(AMD R9700)* | **[Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` (`25.20 GiB`, `3.9 KiB` patch) | **`80.16%`** 🏆 *(all-time local record: `95.93%` IFEval, `84.57%` LCB6, `93.33%` AIME, `92.50%` BFCL)* | `tp=1`, `i6-4r` KV (`4.57 GiB` for `1.05M` tok) · **`128.9 tok/s` (`c=1`) / `261.7 tok/s` (`c=8`)** · `v3.3.0` **`+84.3%`** `7T+1V` & **`+133.8%`** `TP=2` |
| **32 GB GPU — Fastest Coding + Native Tools + Vision** *(AMD R9700; 16 GB w/ `fp8ple`)* | **[Qwen4-35B-A3B `SuperQuant RCO4.3`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni)** ⚡ | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni` (`60.71 GiB`, `7.37 MiB` patch) *(or `...rco43-df2-v4.omni`, `41.64 GiB` for 16 GB)* | **`68.80%` Macro / `75.60%` Micro** *(`v3.2.0` Sealed-Vault `N=1,324`, `0` truncations)* | **`358.3 tok/s` (`c=1`) / `984.4 tok/s` (`c=8` `TP=2`)** · `v3.3.0` EWMA DF2 **`+8.2%` `c=4`** + native C++ `omni_5` + `i6-4r` KV |
| **32 GB GPU — Dense 31B Lossless `bf16` KV** *(AMD R9700 / 2× 32 GB)* | **[Gemma-4-31B-it `W4A8 + DFlash`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni)** ✨ | `gemma4-31b-it-w4a8-df-v3.omni` (`21.90 GiB`) | **`70.00%` SWE-60 / `96.67%` Hard-IF** *(Disjoint-Dev)* | Dense 31B + DFlash `d=15` + Vision · `v3.3.0` **`6.99×` global `bf16` KV (`327.8K`)** + opt-in **`PRO-KV` (`930K` `TP=2`)** · **2 profiles** |
| **32 GB GPU — Dense `W8A8` All-Rounder** *(AMD R9700)* | **[Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-iq8r-dflash-v3.omni` (`28.76 GiB`, `1.15 MiB` patch) | **`71.75%`** (`81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6) | `tp=1` + BF16 Vision + DFlash2 + `i6-4r` KV (`202.7K` ctx on 1× 32 GB!) + universal runtime LoRA · 4 profiles |
| **2× 32 GB — Ultra-Fast Reasoning MoE** *(2× R9700)* | **[NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** 🚀 | `nemochonk-nano-95b-a7b-iq8r-df2-v2.omni` (`54.15 GiB`) | **`78.51%` Macro / `83.16%` Micro** 🏆 *(`v3.3.0` Sealed-Vault: **`98.33%` AIME**, **`82.86%` LCB6**, `92.05%` IFEval)* | `tp=2`, `fp8` KV (`958.8K` ctx), **`v3.3.0` EWMA DFlash2 (`d∈{3,5,7}`)** · **`720.4 tok/s`** QB sustained (`+62.8%`), peak **`429.5 tok/s`** |
| **2× 32 GB — Massive Vision + Long-Context MoE** *(2× R9700)* | **[Qwen3.8-Flash-Next `IQR-v4` + `incoai` DF2](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni)** | `qwen3.8-next-flash-iqr-v4-df2-v3.omni` (`114.00 GiB`) | **`76.49%`** (`95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval) | `TP=2` + `128 GB` RAM · `incoai` DFlash2 `hc_mean` + auto `i6r` KV · **`260.9 tok/s` (`c=1`) / `469.1 tok/s` (`c=4`)** |

#### Built-In Per-Request Profiles & Native Tools

- **Certified AMD KV Auto-Defaults & `v3.3.0` Upgrades:** `v3.3.0` automatically selects **`i6-4r`** on Muse-Glimmer-1.5-30B, Qwen4-35B-A3B, and Qwen3.8-27B (auto-promoting to `i4r` on tight 16 GB VRAM), **`i6r`** on Qwen3.8-Flash-Next, **`fp8`** on NemoChonk-Nano-95B, and lossless **`bf16`** on Gemma-4-31B-it (with opt-in **`PRO-KV`** `--kv-prokv on --kv-sliding-bf16 on --kv-sink-tokens 4 --kv-cache-dtype i4r` unlocking `930K` `TP=2` / `401K` `1× 32 GB` global KV).
- **Native C++ `omni_5` Tools & `B2-Net` Loop Guard (Built In on `:8000`):** `omni_kb_search`, `omni_kb_get` (`38,416` offline docs), `omni_math`, `omni_sym`, sandboxed `omni_lua`, and the `v3.3.0` thinking-only loop breaker + safety net run **natively in C++ inside `radiance` on port `8000`** in **both** the native bundles and the slim `:v3.3.0` Docker image — zero Python proxy processes!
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

## Option 2 — Docker Install (Optional — AMD GPU or CPU-Only)

Prefer containers instead of the native Linux bundles above? You can use either the 2-command CLI in Docker mode or raw `docker` commands.

### Docker Quick Install (CLI)

```bash
# 1. Install CLI only (Docker mode — pulls pinned :v3.3.0 automatically)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Check hardware/kernel/group readiness and launch
radiance-omni doctor
radiance-omni list
radiance-omni run muse            # native C++ omni_5 tools included directly on :8000!
```

### Step 1 — Install Docker (One-Time Setup)

Open a terminal and run the command for your distro:

#### Linux Mint / Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y docker.io curl
sudo systemctl enable --now docker
sudo usermod -aG docker,video,render "$USER"
```

#### Fedora
```bash
sudo dnf install -y moby-engine curl
sudo systemctl enable --now docker
sudo usermod -aG docker,video,render "$USER"
```

#### Arch Linux / CachyOS / EndeavourOS
```bash
sudo pacman -S --needed docker curl
sudo systemctl enable --now docker
sudo usermod -aG docker,video,render "$USER"
```

**Important:** **Log out and log back in** (or reboot) so the `docker`, `video`, and `render` group permissions take effect.

Verify Docker works without `sudo`:
```bash
docker --version
```

### Step 2 — Start Radiance Omni in Docker (Zero-YAML 1-Command Launch)

#### Option 2A — AMD GPU Docker (Single or Multi-GPU)
```bash
# Example: Muse-Glimmer-1.5-30B on 32 GB R9700 (replace filename with any .omni from the table above)
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  -e HSA_ENABLE_COREDUMP=0 \
  --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:v3.3.0 \
  /models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni --port 8000
```

*(Running on **16 GB RX 9070 / 9070 XT**? Swap the filename to `/models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni` or `/models/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni`! Running **2 matching GPUs**? Append `--tp 2` after `--port 8000`!)*

#### Option 2B — CPU-Only Docker (No Supported GPU)
Simply omit `--device /dev/kfd --device /dev/dri`:
```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:v3.3.0 \
  /models/YOUR_MODEL.omni --port 8000
```

> **Tip:** To validate your launch flags before starting, run the same command with `--rm` instead of `-d --name radiance` and add `--check` at the end.

#### Optional — Using `radiance.yaml` (Multi-Model, Custom Tuning, or `.rad` Files)

For multi-model fleets, custom YAML tuning, or `.rad` files (which still require `--config FILE`), create `~/radiance/radiance.yaml` and pass `--config /etc/radiance/radiance.yaml`:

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

Then mount `-v "$HOME/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro"` and replace `/models/YOUR_MODEL.omni --port 8000` with `--config /etc/radiance/radiance.yaml`.

> **Why these Docker flags matter:**
> - `--security-opt seccomp=unconfined`: Allows Linux `io_uring` to stream SSD-backed tables (like Qwen4's lossless BF16 PLE) at full NVMe speed instead of falling back to slow synchronous reads.
> - `--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0`: Prevents ROCm from writing huge crash core files to your root drive if anything ever aborts.
> - `--ulimit memlock=-1`: Lets Radiance pin host RAM cleanly for fast GPU transfers.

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
| **Update to the newest release** | `docker pull ghcr.io/rkcth/radiance-omni:latest && docker rm -f radiance` *(then re-run Step 2)* |

---

## Common Troubleshooting

- **`unable to find group video: no matching entries in group file`:** The image has no `video` or `render` group, so Docker needs the numeric group IDs of the GPU devices. The commands in this guide read them with `stat`. If `radiance-omni run` gives this error, run `install.sh --version main` again to update the launcher.
- **`zstd is required to extract native .tar.zst bundles`:** Install `zstd` (`sudo apt install -y zstd`, `sudo dnf install -y zstd`, or `sudo pacman -S zstd`) and re-run `install.sh --native --version v3.3.0` — or use the `.deb` package on Ubuntu/Mint/Debian.
- **`permission denied` on `/dev/kfd` (or Docker socket):** Make sure you ran `sudo usermod -aG video,render "$USER"` (plus `docker` if using Docker) and **logged out & back in** (or rebooted).
- **AMD RX 9000 / RDNA4 GPU not detected:** Run `uname -r` — RDNA4 requires Linux kernel **6.12+** (on Linux Mint, update via Update Manager → View → Linux Kernels).
- **Slow Qwen4 boot or `io_uring` warning in logs (Docker mode):** Ensure `--security-opt seccomp=unconfined` is included in your `docker run` command.
- **Want workload profiles, Compose, or advanced multi-GPU options?** See [`docs/WORKLOAD_PROFILES.md`](WORKLOAD_PROFILES.md), [`docs/DOCKER.md`](DOCKER.md), and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
