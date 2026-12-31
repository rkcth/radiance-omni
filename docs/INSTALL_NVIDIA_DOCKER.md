# Installing Radiance Omni on Linux (NVIDIA Ada and Blackwell GPUs)

This guide installs Radiance Omni `v3.3.0` on Linux (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an NVIDIA RTX 40-series (Ada Lovelace, `sm_89`), RTX 50-series or RTX PRO 6000 (Blackwell, `sm_120`) GPU. You do not need to compile anything. Docker is optional.

For an AMD GPU or a CPU only, use the [AMD and CPU install guide](INSTALL_AMD_DOCKER.md).

---

## Before you start

**Driver.** You need NVIDIA Linux driver `570` or newer, for the CUDA 12.8 runtime and `cuBLASLt 12.8`. Run `nvidia-smi` to see your version. On Linux Mint, open **Driver Manager** and select `nvidia-driver-570-open` or newer. You do not need a CUDA toolkit. The NVIDIA Container Toolkit is necessary only for Docker.

**GPU.** The native packages (`.tar.zst` and `.deb`) and the Docker image `ghcr.io/rkcth/radiance-omni:cuda-v3.3.0` support these cards:

| Cards | Models |
|---|---|
| Consumer Ada (`sm_89`), one GPU | RTX 4090 (24 GB), RTX 4080 / 4080 Super (16 GB), RTX 4070 Ti Super (16 GB). RTX 4060 / 4070 with 8 to 12 GB also work, with automatic layer and expert tiering |
| Consumer Blackwell (`sm_120`) | RTX 5060 Ti (16 GB), RTX 5070 / 5070 Ti (16 GB), RTX 5080 (16 GB), RTX 5090 (32 GB) |
| Workstation | L40S and RTX 5000 to 6000 Ada (`sm_89`), RTX PRO 6000 (96 GB, `sm_120`) |

The image tags `:cuda-latest`, `:blackwell-v3.3.0` and `:blackwell-latest` point to the same build (`89-real;120-real;120-virtual`).

**Limits:**

- **Several Ada cards (`2× 4090`) and mixed cards (`3090 + 4090`) are experimental**, until live tests of multi-GPU P2P and the host mailbox pass. On a mixed host, `radiance-omni` sets `CUDA_VISIBLE_DEVICES` to the supported `sm_89` and `sm_120` GPUs. The engine refuses to start on an unsupported card and prints a `CUDA_VISIBLE_DEVICES` hint.
- **RTX 20 and 30 series (`sm_75` to `sm_86`) are not supported.** Some models can run on the CPU: see [Option 2B in the AMD and CPU guide](INSTALL_AMD_DOCKER.md#option-2b-docker-run-with-a-cpu-only).

---

## Option 1: native Linux (recommended)

### Option 1A: `.tar.zst` bundle for any x86-64 distribution

This option does not need `sudo`. It installs the CUDA 12.8 engine and the `radiance-omni` CLI under `~/.local/share/radiance-omni/` and `~/.local/bin/`, and checks the download with SHA-256. The engine prepares updates in the background, and `radiance-omni rollback` returns to the previous version.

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

- On a machine without a display, or with GPUs from several vendors, add `--backend cuda12` to the `install.sh` line to select the CUDA bundle.
- Without `--runtime native`, `radiance-omni run` uses Docker if it finds no supported NVIDIA GPU. With it, the command stops with an error instead.
- The `v3.3.0` install has an older model list, so its first `run nemochonk` selects the `v2` file. To get the `v3` file, add `--refresh`.
- `v3.2.0` `.omni` files work with `v3.3.0`. You do not need to download them again.
- To upgrade `v3.1.x` `.omni` files, run `radiance-omni update --apply`. It downloads `.omnipatch` deltas under 8 MiB.

### Option 1B: `.deb` package (Ubuntu 22.04+, Linux Mint 21+, Debian)

The package installs to `/opt/radiance-omni/`. It links `radiance`, `radiance-omni`, `omni-cvec`, `omni-pack`, `rad-info`, `rad-convert` and `cos_exec_cli` into `/usr/bin/`, so you do not need to change `PATH`.

```bash
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-cuda_3.3.0-1_amd64.deb
sudo apt install ./radiance-omni-cuda_3.3.0-1_amd64.deb

radiance-omni doctor
radiance-omni list
radiance-omni run muse
```

All packages and `SHA256SUMS.txt` are at [`github.com/rkcth/radiance-omni/releases/tag/v3.3.0`](https://github.com/rkcth/radiance-omni/releases/tag/v3.3.0).

To start a downloaded `.omni` file without the CLI, run `radiance ~/models/<file>.omni --port 8000`.

---

## Which `.omni` should I use? (`v3.3.0`)

An `.omni` bundle is one file that holds the weights, the drafter, the HATS profiles and the hardware metadata. The same file works with the native install, NVIDIA CUDA Docker (`:cuda-v3.3.0`) and AMD ROCm (`:v3.3.0`).

`radiance-omni run <alias>` downloads and checks the right file. You can also download files yourself into `~/models/` from [https://huggingface.co/rkcth](https://huggingface.co/rkcth).

Benchmark scores for each file are in the [README](../README.md#which-omni-should-i-use-v330).

| Hardware and priority | Model | File (size) | Fit on NVIDIA |
|---|---|---|---|
| 16 GB, highest quality (RTX 5070 Ti / 5060 Ti / 4070 Ti Super / 4080) | [Muse-Glimmer-1.5-30B Calibrated SuperQuant](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` (17.24 GiB) | 13.06 GiB VRAM with DFlash2, vision in RAM, auto `i6r` KV. 4 profiles |
| 16 GB, fast dense all-rounder (RTX 5070 Ti / 5060 Ti / 4070 Ti Super / 4080) | [Qwen3.8-27B 3.50 bpw EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` (13.37 GiB, 3.8 KiB patch) | 12.07 GiB VRAM with DFlash2, vision in RAM, certified `i6-4r` / `i4r` KV on Ada and Blackwell. 4 profiles |
| 16 GB and 64 GB RAM, most capable model (RTX 5070 Ti / 4080) | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | `expert_tiered`, `fp8` KV, `tlwu` causal DFlash2 `d=3`, B2-Net loop guard. 4 profiles |
| 32 GB, highest benchmark quality (RTX 5090) | [Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` (25.20 GiB, 3.9 KiB patch) | `tp=1`, DFlash2 `d=15`, auto `i6r` KV, runtime LoRA. 4 profiles |
| 32 GB, fastest coding with native tools and vision (RTX 5090) | [Qwen4-35B-A3B `SuperQuant RCO4.3`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni) | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni` (60.71 GiB, 7.37 MiB patch). For 16 GB: `...rco43-df2-v4.omni` (41.64 GiB) | Native C++ `omni_5`, certified `i6-4r` KV on Ada and Blackwell. 4 profiles |
| 32 GB, dense 31B with lossless `bf16` KV (RTX 5090 / 2× 32 GB) | [Gemma-4-31B-it `W4A8 + DFlash`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni) | `gemma4-31b-it-w4a8-df-v3.omni` (21.90 GiB) | DFlash `d=15`, vision, 6.99× global `bf16` KV, W4A8 LoRA. 2 profiles (`auto`, `auto_uncensored`) |
| 32 GB, dense `W8A8` all-rounder (RTX 5090) | [Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-iq8r-dflash-v3.omni` (28.76 GiB, 1.15 MiB patch) | `tp=1`, BF16 vision, DFlash2, `i6-4r` KV. 4 profiles |
| 2× 32 GB or 96 GB, fastest reasoning MoE (2× RTX 5090 / RTX PRO 6000) | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | `tp=2` or 1× 96 GB, `fp8` KV, EWMA DFlash2 (`d∈{3,5,7}`), B2-Net. 4 profiles |
| 2× 32 GB or 96 GB, large vision and long-context MoE (RTX PRO 6000 / 2× RTX 5090) | [Qwen3.8-Flash-Next `IQR-v4` + `incoai` DF2](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni) | `qwen3.8-next-flash-iqr-v4-df2-v3.omni` (114.00 GiB) | `TP=2` with 128 GB RAM, or 96 GB. `incoai` DFlash2 `hc_mean`, auto `i6r` KV. 4 profiles |

### What the server sets for you

**KV cache type.** `v3.3.0` selects a certified type for each model on NVIDIA:

| Model | KV type |
|---|---|
| Qwen4-35B-A3B, Qwen3.8-27B | `i6-4r`, or `i4r` when 16 GB of VRAM is tight |
| Muse-Glimmer-1.5-30B, Qwen3.8-Flash-Next | `i6r` |
| NemoChonk-Nano-95B | `fp8` |
| Gemma-4-31B-it | lossless `bf16` |

The `libbw` kernels pass 618/618 checks in `bw_selftest --cpu-dry-run`, with `0 B` spills across all 94 kernels. They support `gram_accum`, `gemma4_audio` and runtime LoRA for every quantization.

**Tools (`omni_5`).** These tools run in C++ inside `radiance` on port `8000`, with no Python proxy: `omni_kb_search`, `omni_kb_get` (38,406 offline docs), `omni_math`, `omni_sym` and the sandboxed `omni_lua`.

**Loop guard.** `B2-Net` breaks loops in thinking blocks and adds a safety net against empty answers.

**Profiles.** To switch profile, put `"control_vector": "<name>"` in the request. The names are `auto`, `auto_uncensored`, `prose_en` and `prose_de`, and `false` turns steering off. `Gemma-4-31B-it` has only `auto` and `auto_uncensored`.

---

## Connect your apps

Start a model with `radiance-omni run <model>` or `radiance /path/to/model.omni --port 8000`. Then use one of these:

- **Dashboard:** open `http://localhost:8000` in a browser.
- **An OpenAI- or Anthropic-compatible client**, such as Open WebUI, Cline, OpenCode, Continue, Pi or SillyTavern:

| Client setting | Value |
|---|---|
| OpenAI base URL | `http://localhost:8000/v1` |
| Anthropic base URL | `http://localhost:8000` (`/v1/messages`) |
| API key | Any text, such as `local`, unless you set `--api-key` |

---

## Option 2: Docker

Install Docker and the NVIDIA Container Toolkit first (step 1). Then use the CLI or plain `docker` commands.

### Step 1: install Docker and the NVIDIA Container Toolkit

Run the commands for your distribution.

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

**Log out and log in again, or reboot.** The `docker` group does not take effect before that.

### Step 2: test the GPU

This self-test checks the GPU, Docker and the NVIDIA toolkit together. It needs no model.

```bash
docker run --rm --gpus all --ulimit core=0:0 \
  --entrypoint bw_selftest \
  ghcr.io/rkcth/radiance-omni:cuda-v3.3.0 \
  --require-gpu /opt/radiance/share/radiance/kernels/libbw.so /opt/radiance/share/radiance/kernels/libref.so
```

If the result shows `0 failed`, Docker is ready.

### Step 3: start the server

#### With the CLI

```bash
# 1. Install CLI only (Docker mode — pulls pinned :cuda-v3.3.0 automatically)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Check driver + container toolkit readiness and launch
radiance-omni doctor
radiance-omni list
radiance-omni run muse            # native C++ omni_5 tools included directly on :8000!
```

#### With `docker run`

Download an `.omni` file from the table above into `~/models/` first.

```bash
# Example — 16 GB RTX 4070 Ti Super / 4080 / 5060 Ti 16 GB / 5070 Ti (Muse-Glimmer-1.5-30B SuperQuant)
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined --gpus all \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:cuda-v3.3.0 \
  /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000
```

- On a 32 GB RTX 5090 or a 96 GB RTX PRO 6000, use another `.omni` from the table above, for example `/models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` or `/models/nemochonk-nano-95b-a7b-iq8r-df2-v3.omni`.
- With 2 matching GPUs, add `--tp 2` after `--port 8000`.
- To check your flags before you start the server, replace `-d --name radiance` with `--rm` and add `--check` at the end.

#### What the Docker flags do

- `--gpus all` gives the container your NVIDIA GPUs, through the NVIDIA Container Toolkit. To use one card on a multi-GPU system, use `--gpus '"device=0"'`.
- `--security-opt seccomp=unconfined` allows Linux `io_uring`. The engine then reads tables on the SSD, such as Qwen4's lossless BF16 PLE, at full NVMe speed. Without it, reads are synchronous and slow.
- `--ulimit core=0:0` prevents very large core files on the root drive after a crash.
- `--ulimit memlock=-1` lets the engine pin host RAM for fast PCIe transfers.

### Use a `radiance.yaml` file

You need a config file for several models, for your own settings and for `.rad` files. Create `~/radiance/radiance.yaml`:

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

Then change the `docker run` command:

1. Add `-v "$HOME/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro"`.
2. Replace `/models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000` with `--config /etc/radiance/radiance.yaml`.

### Reach the server from another machine

The server listens on `127.0.0.1` by default, so only the same machine can connect. `--network host` does not change that. To accept other machines, set the listen address and an API key in `~/radiance/radiance.yaml`:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key: your-secret-key
```

Keep the `models:` section from the example above, and start the container with `--config /etc/radiance/radiance.yaml`. Then open port `8000` in the firewall. To start the container again after a reboot, run `docker update --restart unless-stopped radiance`.

### Docker commands

| Action | Command |
|---|---|
| View live logs | `docker logs -f radiance` |
| Stop the server | `docker stop radiance` |
| Start it again | `docker start radiance` |
| Restart after an edit to `radiance.yaml` | `docker restart radiance` |
| Remove the container, to change flags or upgrade | `docker rm -f radiance` |
| Update to the newest release | `docker pull ghcr.io/rkcth/radiance-omni:cuda-latest && docker rm -f radiance`, then repeat step 3 |

---

## Troubleshooting

- **`zstd is required to extract native .tar.zst bundles`:** Install `zstd` (`sudo apt install -y zstd`, `sudo dnf install -y zstd` or `sudo pacman -S zstd`) and run `install.sh --native --version v3.3.0` again. On Ubuntu, Mint and Debian you can use the `.deb` package instead.
- **CUDA driver version insufficient, or GPU not recognized:** Run `nvidia-smi` on the host. You need driver `570-open` or newer, and an RTX 40-series (`sm_89`), RTX 50-series or RTX PRO 6000 (`sm_120`) card.
- **`docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]`:** The NVIDIA Container Toolkit is not registered with Docker. Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` and repeat step 2.
- **`permission denied` on the Docker daemon socket:** Run `sudo usermod -aG docker "$USER"`. Then log out and log in again, or reboot.
- **Slow Qwen4 start, or an `io_uring` warning in the log (Docker):** Add `--security-opt seccomp=unconfined` to the `docker run` command.

For workload profiles, Compose and other options, see [`docs/WORKLOAD_PROFILES.md`](WORKLOAD_PROFILES.md), [`docs/DOCKER.md`](DOCKER.md) and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
