# Installing Radiance Omni with Docker (NVIDIA Blackwell GPUs)

This beginner-friendly guide walks you through running our prebuilt **Radiance Omni** Blackwell Docker container on **Linux** (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an **NVIDIA RTX 50-series / Blackwell GPU** — with zero compiling and no prior Docker experience required.

> **New to Docker?** Think of a Docker container like a self-contained app bundle (similar to a Flatpak). You don't need to install CUDA toolkits or compile C++ on your host — as long as your NVIDIA display driver is installed, Docker downloads our prebuilt image and runs it cleanly.

---

## Supported Hardware & Driver Requirements

The prebuilt Blackwell image **`ghcr.io/rkcth/radiance-omni:blackwell-latest`** (and pinned tags such as `:blackwell-v3.0.0`) targets **NVIDIA Blackwell (`sm_120`)** GPUs:

- **Consumer Blackwell:** RTX 5060 Ti (16 GB), RTX 5070 / RTX 5070 Ti (16 GB), RTX 5080 (16 GB), RTX 5090 (32 GB)
- **Workstation / Pro Blackwell:** RTX PRO 6000 (96 GB) and other `sm_120` cards

> **Important:**
> - **NVIDIA Driver:** Requires **NVIDIA open-kernel driver `570` or newer** on the host. On **Linux Mint**, open **Driver Manager** and select the latest `nvidia-driver-570-open` (or newer). Verify in a terminal with `nvidia-smi` — it should list your RTX 50-series GPU.
> - **Older NVIDIA GPUs (RTX 20 / 30 / 40 series):** Not yet supported by the `sm_120` Blackwell kernel library. (You can still run CPU-only using the standard image — see [`docs/INSTALL_AMD_DOCKER.md`](INSTALL_AMD_DOCKER.md#option-b--cpu-only-no-supported-gpu).)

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

Before downloading any large model files, verify your GPU + Docker + NVIDIA toolkit end-to-end by running the container with no arguments:

```bash
docker run --rm --gpus all --ulimit core=0:0 \
  ghcr.io/rkcth/radiance-omni:blackwell-latest
```

The first run downloads our prebuilt Blackwell image once and runs `bw_selftest` directly on your GPU. If it finishes with all tests passing (`0 failed`), your setup is 100% ready!

---

## Step 3 — Download a `.omni` Model

Create a folder for your models:
```bash
mkdir -p ~/models
```

Download a plug-and-play `.omni` bundle into `~/models/` from **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)** (via your browser or `curl -L`):

| Model Bundle | Hugging Face Repo | Recommended Blackwell GPU |
|---|---|---|
| **Qwen4-35B-A3B** *(fast MoE, great all-around)* | [`rkcth/Qwen4-35B-A3B-Radiance-Omni`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni) | **16 GB VRAM (RTX 5060 Ti / 5070 Ti / 5080) + 32 GB RAM** or **32 GB+ VRAM (RTX 5090 / PRO 6000)** *(lossless `bf16ple` streams from NVMe SSD at `0 B` VRAM / `0 B` RAM)* |
| **Qwen3.8-27B** *(strong dense 27B)* | [`rkcth/Qwen3.8-27B-Radiance-Omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | **32 GB+ VRAM (RTX 5090 / PRO 6000)** (`IQ8R + DFlash`) |
| **Qwen3.8-Flash-Next** *(flagship large MoE)* | [`rkcth/Qwen3.8-Flash-Next-Radiance-Omni`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni) | **32 GB VRAM + 64 GB RAM** (`expert_tiered`) or **96 GB VRAM (RTX PRO 6000)** |

> Every `.omni` bundle includes **two built-in modes** (`auto` default and per-request `"control_vector": "auto_uncensored"`) plus smart hardware auto-defaults — no extra flags needed!

---

## Step 4 — Start Radiance Omni

> **Starting in `v3.1.0`:** Self-contained `.omni` containers can launch directly in **one command** without creating a `radiance.yaml` file (`radiance /models/YOUR_MODEL.omni --port 8000`). Replace `YOUR_MODEL.omni` below with the exact filename you downloaded into `~/models/`.
>
> **Note:** Unlike the AMD container, the Blackwell container's default command runs `bw_selftest`, so always include `radiance ...` at the end when serving a model.

```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined --gpus all \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:blackwell-latest \
  radiance /models/YOUR_MODEL.omni --port 8000
```

*(Running **2 matching Blackwell GPUs**? Append `--tp 2` after `--port 8000`!)*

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

Then mount `-v "$HOME/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro"` and replace `radiance /models/YOUR_MODEL.omni --port 8000` with `radiance --config /etc/radiance/radiance.yaml`.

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
