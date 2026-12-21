# Installing Radiance Omni with Docker (AMD GPUs & CPU)

This beginner-friendly guide walks you through running our prebuilt **Radiance Omni** Docker container on **Linux** (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an **AMD GPU** — or **CPU-only** — with zero compiling and no prior Docker experience required.

> **New to Docker?** Think of a Docker container like a self-contained app bundle (similar to a Flatpak). You don't need to compile C++ or install ROCm libraries on your host — Docker downloads our prebuilt image and runs it cleanly without cluttering your system.

---

## Supported Hardware

The prebuilt image **`ghcr.io/rkcth/radiance-omni:latest`** (and pinned tags such as `:v3.0.0`) includes GPU kernels for:

- **AMD RDNA4:** Radeon RX 9070 / RX 9070 XT / Radeon AI PRO R9700 (`gfx1201`, `gfx12-generic`)
- **AMD RDNA3 & Strix Halo:** Radeon RX 7000 series (`gfx11-generic`) & Ryzen AI Max / Strix Halo (`gfx1151`)
- **x86-64 CPU:** Automatic fallback (`libavx` / `libref`) if no GPU is passed

> **Kernel note for AMD RX 9000 / RDNA4 GPUs:** Make sure your Linux kernel is **6.12 or newer** so the built-in `amdgpu` driver recognizes RDNA4 cards. On **Linux Mint 22+**, open **Update Manager → View → Linux Kernels** to install the latest HWE/6.12+ kernel in two clicks, then reboot.

*(Using an **NVIDIA RTX 50-series Blackwell GPU**? See the **[NVIDIA Blackwell Docker Install Guide](INSTALL_NVIDIA_DOCKER.md)** instead.)*

---

## Step 1 — Install Docker (One-Time Setup)

Open a terminal and run the command for your distro:

### Linux Mint / Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y docker.io curl
sudo systemctl enable --now docker
sudo usermod -aG docker,video,render "$USER"
```

### Fedora
```bash
sudo dnf install -y moby-engine curl
sudo systemctl enable --now docker
sudo usermod -aG docker,video,render "$USER"
```

### Arch Linux / CachyOS / EndeavourOS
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

---

## Step 2 — Download a `.omni` Model

Create a folder for your models:
```bash
mkdir -p ~/models
```

Download a plug-and-play `.omni` bundle into `~/models/` from **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)** (via your browser or `curl -L`):

| Model Bundle | Hugging Face Repo | Recommended Hardware |
|---|---|---|
| **Qwen4-35B-A3B** *(fast MoE, great all-around)* | [`rkcth/Qwen4-35B-A3B-Radiance-Omni`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni) | **16 GB–32 GB+ VRAM** *(the `bf16ple` file streams its lossless n-gram table straight from NVMe SSD at `0 B` VRAM / `0 B` RAM)* |
| **Qwen3.8-27B** *(strong dense 27B)* | [`rkcth/Qwen3.8-27B-Radiance-Omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | **32 GB VRAM** (`IQ8R + DFlash`) |
| **Qwen3.8-Flash-Next** *(flagship large MoE)* | [`rkcth/Qwen3.8-Flash-Next-Radiance-Omni`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni) | **32 GB VRAM + 64 GB RAM** (`expert_tiered`) or **2× 32 GB VRAM** (`--tp 2`) |

> Every `.omni` bundle includes **two built-in modes** (`auto` default and per-request `"control_vector": "auto_uncensored"`) plus smart hardware auto-defaults — no extra flags needed!

---

## Step 3 — Start Radiance Omni

> **Starting in `v3.1.0`:** Self-contained `.omni` containers can launch directly in **one command** without creating a `radiance.yaml` file (`radiance /models/YOUR_MODEL.omni --port 8000`). Replace `YOUR_MODEL.omni` below with the exact filename you downloaded into `~/models/`.
>
> *(Using a pinned `v3.0.0` image, serving a `.rad` file, or configuring multi-model / custom fleet settings? See **Optional — Using `radiance.yaml`** below — `.rad` files still require `--config FILE`.)*

### Option A — AMD GPU (Single or Multi-GPU)
```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  -e HSA_ENABLE_COREDUMP=0 \
  --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:latest \
  /models/YOUR_MODEL.omni --port 8000
```

*(Running **2 matching GPUs**? Append `--tp 2` after `--port 8000`!)*

### Option B — CPU-Only (No Supported GPU)
Simply omit `--device /dev/kfd --device /dev/dri`:
```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:latest \
  /models/YOUR_MODEL.omni --port 8000
```

> **Tip:** To validate your launch flags before starting, run the same command with `--rm` instead of `-d --name radiance` and add `--check` at the end.

### Optional — Using `radiance.yaml` (Multi-Model, Custom Tuning, or `.rad` Files)

For multi-model fleets, custom YAML tuning, `.rad` files, or `v3.0.0` images, create `~/radiance/radiance.yaml` and pass `--config /etc/radiance/radiance.yaml`:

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

---

## Step 4 — Verify & Connect Your Apps

1. **Watch startup logs** (press `Ctrl+C` anytime to close the log view — the server keeps running in the background):
   ```bash
   docker logs -f radiance
   ```
2. **Open the built-in web dashboard:** Visit **`http://localhost:8000`** in your browser.
3. **Connect any OpenAI- or Anthropic-compatible client** (Open WebUI, Cline, OpenCode, Continue, Pi, SillyTavern, etc.):
   - **OpenAI Base URL:** `http://localhost:8000/v1`
   - **Anthropic Base URL:** `http://localhost:8000` (`/v1/messages`)
   - **API Key:** any placeholder string (e.g. `local`), unless you configured `--api-key`.
4. **Optional — Enable Built-In Offline Tools & Knowledge Bases (`omni_5`):**
   Every image bundles `radiance-omni-proxy` with our 87 offline documentation & reference packs plus sandboxed `omni_lua`, `omni_math`, and `omni_sym` tools (`0 B` GPU VRAM). Run it alongside `radiance` on port `8001`:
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
| **Update to the newest release** | `docker pull ghcr.io/rkcth/radiance-omni:latest && docker rm -f radiance` *(then re-run Step 3)* |

---

## Common Troubleshooting

- **`permission denied` on `/dev/kfd` or Docker socket:** Make sure you ran `sudo usermod -aG docker,video,render "$USER"` and **logged out & back in** (or rebooted).
- **AMD RX 9000 / RDNA4 GPU not detected:** Run `uname -r` — RDNA4 requires Linux kernel **6.12+** (on Linux Mint, update via Update Manager → View → Linux Kernels).
- **Slow Qwen4 boot or `io_uring` warning in logs:** Ensure `--security-opt seccomp=unconfined` is included in your `docker run` command.
- **Want advanced multi-GPU, Compose, or custom build options?** See [`docs/DOCKER.md`](DOCKER.md) and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
