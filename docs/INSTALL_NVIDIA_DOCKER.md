# Installing Radiance Omni with Docker (NVIDIA Ada & Blackwell GPUs)

This beginner-friendly guide walks you through running our prebuilt **Radiance Omni** unified CUDA Docker container on **Linux** (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an **NVIDIA RTX 40-series (Ada Lovelace `sm_89`)** or **RTX 50-series / RTX PRO 6000 (Blackwell `sm_120`)** GPU — with zero compiling and no prior Docker experience required.

> **New to Docker?** Think of a Docker container like a self-contained app bundle (similar to a Flatpak). You don't need to install CUDA toolkits or compile C++ on your host — as long as your NVIDIA display driver is installed, Docker downloads our prebuilt image and runs it cleanly.

---

## Quick Install (2 Commands — Recommended)

Want the fastest setup on Linux Mint / Ubuntu / Fedora / Arch without memorizing Docker flags? Install the pure-stdlib `radiance-omni` Linux CLI (`~/.local/bin/radiance-omni`, zero `sudo` required):

```bash
# 1. Install CLI & check NVIDIA driver (>= 570), Blackwell sm_120, and container toolkit readiness
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Pick a model and launch (auto-selects 16 GB vs 32 GB variant, verifies SHA-256, pulls pinned :blackwell-v3.1.1)
radiance-omni doctor
radiance-omni list
radiance-omni run qwen3.8-27b --with-tools  # auto-picks 16gb EXL3 on RTX 5070 Ti / 32gb IQ8R on RTX 5090
radiance-omni update --check                # zero-telemetry compatibility-gated update check
```

*(Prefer running raw `docker` commands yourself? Follow Steps 1–5 below!)*

---

## Supported Hardware & Driver Requirements

The prebuilt unified CUDA image **`ghcr.io/rkcth/radiance-omni:cuda-latest`** / **`ghcr.io/rkcth/radiance-omni:blackwell-latest`** (both tags point to the exact same OCI manifest digest) targets **NVIDIA Ada Lovelace (`sm_89`)** and **NVIDIA Blackwell (`sm_120`)** GPUs:

- **Consumer Ada Lovelace (`sm_89`, Single-GPU):** RTX 4090 (24 GB), RTX 4080 / 4080 Super (16 GB), RTX 4070 Ti Super (16 GB), and 8–12 GB RTX 4060 / 4070 (via automatic layer/expert tiering)
- **Consumer Blackwell (`sm_120`):** RTX 5060 Ti (16 GB), RTX 5070 / RTX 5070 Ti (16 GB), RTX 5080 (16 GB), RTX 5090 (32 GB)
- **Workstation / Pro (`sm_89` & `sm_120`):** L40S / RTX 5000–6000 Ada (`sm_89`), RTX PRO 6000 (96 GB, `sm_120`)

> **Important:**
> - **NVIDIA Driver:** Requires **NVIDIA Linux driver `570` or newer** on the host (for CUDA 12.8 runtime & `cuBLASLt 12.8` on both Ada `sm_89` and Blackwell `sm_120`). On **Linux Mint**, open **Driver Manager** and select `nvidia-driver-570-open` (or newer). Verify in a terminal with `nvidia-smi`.
> - **Multi-GPU Ada (`2× 4090`) & Heterogeneous Mixes (`3090 + 4090`):** Marked **Experimental** until live multi-GPU P2P / host-mailbox verification passes. On heterogeneous hosts, `radiance-omni` automatically filters `CUDA_VISIBLE_DEVICES` to supported `sm_89`/`sm_120` GPUs, and the engine refuses unsupported cards at startup with an actionable `CUDA_VISIBLE_DEVICES` hint.
> - **Older NVIDIA GPUs (RTX 20 / 30 series, `sm_75`–`sm_86`):** Not supported by the `sm_89` + `sm_120` CUDA kernel library. (You can still run CPU-only using the standard image — see [`docs/INSTALL_AMD_DOCKER.md`](INSTALL_AMD_DOCKER.md#option-b--cpu-only-no-supported-gpu).)

---

## Step 1 — Install Docker + NVIDIA Container Toolkit (One-Time Setup)

Open a terminal and run the block for your distro.

### Linux Mint / Ubuntu / Debian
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

### Fedora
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

### Arch Linux / CachyOS / EndeavourOS
```bash
sudo pacman -S --needed docker nvidia-container-toolkit curl
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**Important:** **Log out and log back in** (or reboot) so your user's `docker` group membership takes effect.

---

## Step 2 — Run the Built-In GPU Self-Test (No Model Needed!)

Before downloading any large model files, verify your GPU + Docker + NVIDIA toolkit end-to-end with `bw_selftest`:

```bash
docker run --rm --gpus all --ulimit core=0:0 \
  --entrypoint bw_selftest \
  ghcr.io/rkcth/radiance-omni:blackwell-latest \
  --require-gpu /opt/radiance/share/radiance/kernels/libbw.so /opt/radiance/share/radiance/kernels/libref.so
```

The first run downloads our prebuilt Blackwell image once and runs `bw_selftest` directly on your GPU. If it finishes with all tests passing (`0 failed`), your setup is 100% ready!

---

## Step 3 — Download a `.omni` Model

Create a folder for your models:
```bash
mkdir -p ~/models
```

Download a plug-and-play `.omni` bundle into `~/models/` from **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)** (via your browser or `curl -L`).

### Which `.omni` Should I Use?

All Radiance Omni `.omni` bundles are **single-file, self-verifying containers** (weights + drafter + embedded HATS profiles + hardware metadata in one download) that run on both **AMD ROCm (`ghcr.io/rkcth/radiance-omni:v3.1.1`)** and **NVIDIA Blackwell (`ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1`)**.

| Your Hardware & Priority | Best `.omni` Pick | Download File (Size) | QualityBench 5-Benchmark Avg (`N=1,324`) | Verified Speed & Fit |
|---|---|---|---:|---|
| **16 GB GPU — Best Overall** *(RTX 5070 Ti / 5060 Ti 16 GB, RX 9070 / 9070 XT)* | **[Qwen3.8-27B `3.50 bpw` EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni` (`13.37 GiB`) | `71.75%` *(IQ8R ref; `90.0%` Dev-30 parity on EXL3)* | `12.07 GiB` VRAM w/ DFlash2 + Vision in RAM · **`102 tok/s` (`c=1`) / `259 tok/s` (`c=4`)** · `37K–63.6K` ctx (`i8`/`i6r`/`i4r`) |
| **16 GB GPU + 64 GB RAM — Max Intelligence** *(RTX 5070 Ti / 5060 Ti / RX 9070)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `expert_tiered` (`fp8` KV, `host_pool_mib: 57344`, `mbt: 512`) · **`47.3 tok/s`** verified engine decode! |
| **32 GB GPU — Highest Benchmark Quality** *(AMD R9700 / RTX 5090)* | **[Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni` (`25.20 GiB`) | **`80.16%`** 🏆 *(all-time local record, `+3.17 pp` vs `76.99%` same-quant stock; `v3.1.1` adds `+2.22 pp` SWE-60 per-route `T=0.6`)* | `22.88 GiB` VRAM (`tp=1`, `i8` KV, DFlash2 `block` verify, up to `128K` ctx) · **`80–128 tok/s`** (`106 tok/s` @ 63K ctx!) |
| **32 GB GPU — Fastest Coding + Tools + Vision** *(AMD R9700 / RTX 5090; also fits 16 GB tiered)* | **[Qwen4-35B-A3B `SuperQuant RCO4.3 BF16-PLE`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni)** ⚡ | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3.omni` (`60.72 GiB`, `0 B` VRAM/RAM disk PLE) | **`70.46%`** *(v3.1.0 record: `88.33%` AIME, `33.11%` BCB-Hard, `90.75%` BFCL)* | **`757 tok/s`** batch (`1.60×` faster than OpenCAST) · full `omni_5` co-processor tools & `38,406`-doc offline KB |
| **32 GB GPU — Dense All-Rounder (`W8A8` Full-Precision Quant)** *(AMD R9700 / RTX 5090)* | **[Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-iq8r-dflash-v2.omni` (`28.77 GiB`) | **`71.75%`** (`81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6) | `26.5 GiB` VRAM (`tp=1`) + BF16 Vision + DFlash2 (`tp=2` for `64K+` ctx) |
| **2× 32 GB / 96 GB — Ultra-Fast Reasoning MoE** *(2× R9700 / 2× RTX 5090 / RTX PRO 6000)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** 🚀 | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `28.3 GiB/card` (`tp=2`) or `1× 96 GB` (`tp=1`), native `fp8` KV · **`677 tok/s`** batch (`1.78×` faster vs stock; **`2.6×` faster** than Qwen3.8-Flash-Next!) |
| **2× 32 GB / 96 GB — Massive Vision + Long-Context MoE** *(2× R9700 / RTX PRO 6000; or 32 GB + 128 GB RAM)* | **[Qwen3.8-Flash-Next `IQR-v4`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni)** | `qwen3.8-next-flash-iqr-v4-v2.omni` (`113.36 GiB`) | **`76.49%`** (`95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval) | `TP=2` + `128 GB` RAM or `96 GB` workstation · Vision + native MTP + auto `i6r` KV (`171 tok/s` in `v3.1.0`) |

#### Platform & Mode Notes

- **AMD RDNA4 / RDNA3 / Strix Halo:** Use `ghcr.io/rkcth/radiance-omni:v3.1.1` (or `:latest`). Automatically selects verified `i6r` / `i4r` (on tight `16 GB` VRAM) / `i8` / `fp8` KV cache per model.
- **NVIDIA Blackwell (`sm_120` — RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 6000):** Use `ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1` (or `:blackwell-latest`). Verified on real 16 GB Blackwell desktop silicon; where a profile uses RDNA4 Hadamard-rotated `i6r`/`i4r` KV (such as `Qwen3.8-27B 3.50 bpw`), Blackwell automatically falls back cleanly to verified `i8` KV with zero config changes.
- **Built-In Per-Request Profiles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`):** The 3 `v3.1.1` repacked `.omni` bundles (`Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B`, `Qwen3.8-27B 16 GB EXL3`) embed all **4 profiles** (`auto` default, `auto_uncensored`, `prose_en`, `prose_de`); `Qwen4-35B-A3B`, `Qwen3.8-27B 32 GB IQ8R`, and `Qwen3.8-Flash-Next` ship with `auto` + `auto_uncensored`. Switch per request via `"control_vector": "<name>"` (or `"control_vector": false` for unsteered) with zero server restart.

---

## Step 4 — Start Radiance Omni (Zero-YAML 1-Command Launch)

> **Zero-YAML `.omni` Launch (`v3.1.0+`):** Self-contained `.omni` containers boot directly in **one command** without creating a `radiance.yaml` file (`radiance /models/<file>.omni --port 8000`). VRAM-aware auto-defaults automatically size context length (`--max-model-len`), concurrency (`--max-num-seqs`), activation arena, host-RAM MoE tiering, and vision-tower placement — with optional CLI overrides `--tp N`, `--max-model-len N`, `--max-num-seqs N`, and `--gpu-memory-mib N`.
>
> *(The `v3.1.0` Blackwell container uses `ENTRYPOINT ["radiance"]`, just like the AMD container. If you are using a legacy `:blackwell-v3.0.0` image, prefix `radiance` before the arguments.)*

### Example — 16 GB RTX 5070 Ti / 5060 Ti 16 GB (`Qwen3.8-27B 3.50 bpw` EXL3)
```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined --gpus all \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:blackwell-latest \
  /models/qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni --port 8000
```

*(On a **32 GB RTX 5090** or **96 GB RTX PRO 6000**, swap the filename to any `.omni` from the table above — e.g., `/models/muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni` or `/models/nemochonk-nano-95b-a7b-iq8r-v1.omni`. Running **2 matching Blackwell GPUs**? Append `--tp 2` after `--port 8000`!)*

> **Tip:** To validate your launch flags before starting, run the same command with `--rm` instead of `-d --name radiance` and add `--check` at the end.

### Optional — Using `radiance.yaml` (Multi-Model, Custom Tuning, or `.rad` Files)

For multi-model fleets, custom YAML tuning, `.rad` files (which still require `--config FILE`), or `v3.0.0` images, create `~/radiance/radiance.yaml`:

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

Then mount `-v "$HOME/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro"` and replace `/models/qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni --port 8000` with `--config /etc/radiance/radiance.yaml`.

> **Why these Docker flags matter:**
> - `--gpus all`: Exposes your NVIDIA GPU(s) to the container via the NVIDIA Container Toolkit. (To restrict to one card on a multi-GPU system, use `--gpus '"device=0"'`.)
> - `--security-opt seccomp=unconfined`: Allows Linux `io_uring` to stream SSD-backed tables (like Qwen4's lossless BF16 PLE) at full NVMe speed instead of falling back to slow synchronous reads.
> - `--ulimit core=0:0`: Prevents huge crash core dumps on your root drive if anything ever aborts.
> - `--ulimit memlock=-1`: Lets Radiance pin host RAM cleanly for fast PCIe transfers.

---

## Step 5 — Verify & Connect Your Apps

1. **Watch startup logs** (press `Ctrl+C` anytime to close the log view — the server keeps running in the background):
   ```bash
   docker logs -f radiance
   ```
2. **Open the built-in web dashboard:** Visit **`http://localhost:8000`** in your browser.
3. **Connect any OpenAI- or Anthropic-compatible client** (Open WebUI, Cline, OpenCode, Continue, Pi, SillyTavern, etc.):
   - **OpenAI Base URL:** `http://localhost:8000/v1`
   - **Anthropic Base URL:** `http://localhost:8000` (`/v1/messages`)
   - **API Key:** any placeholder string (e.g. `local`), unless you configured `--api-key`.
4. **Optional — Enable Built-In Offline Tools & Knowledge Bases (`omni_5` / `omni_4_nolua`):**
   Every image bundles `radiance-omni-proxy` with our 87 offline documentation & reference packs (`38,406` docs) plus sandboxed `omni_lua`, `omni_math`, and `omni_sym` tools (`0 B` GPU VRAM). Run it alongside `radiance` on port `8001` (use `--mode omni_4_nolua` or `--disable-tools omni_lua` to omit Lua while keeping KB + math + symbolic tools alongside your client's own tools):
   ```bash
   docker exec -d radiance radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8001
   ```
   Then point your client at **`http://localhost:8001/v1`** instead of `:8000/v1`.

---

## Everyday Docker Cheat Sheet

| Action | Command |
|---|---|
| **View live logs** | `docker logs -f radiance` |
| **Stop the server** | `docker stop radiance` |
| **Start it again later** | `docker start radiance` |
| **Restart after editing `radiance.yaml`** *(when using YAML)* | `docker restart radiance` |
| **Remove container (to switch flags or upgrade)** | `docker rm -f radiance` |
| **Update to the newest release** | `docker pull ghcr.io/rkcth/radiance-omni:blackwell-latest && docker rm -f radiance` *(then re-run Step 4)* |

---

## Common Troubleshooting

- **`docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]`:** The NVIDIA Container Toolkit isn't registered with Docker yet. Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` and try Step 2 again.
- **`permission denied` connecting to the Docker daemon socket:** Make sure you ran `sudo usermod -aG docker "$USER"` and **logged out & back in** (or rebooted).
- **CUDA driver version insufficient / GPU not recognized:** Run `nvidia-smi` on the host and ensure you are on **NVIDIA `570-open` or newer** with an **RTX 50-series (`sm_120`)** card.
- **Slow Qwen4 boot or `io_uring` warning in logs:** Ensure `--security-opt seccomp=unconfined` is included in your `docker run` command.
- **Want advanced Compose or custom build options?** See [`docs/DOCKER.md`](DOCKER.md) and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
