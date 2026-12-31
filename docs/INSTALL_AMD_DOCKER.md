# Installing Radiance Omni on Linux (AMD GPUs and CPU)

This guide installs Radiance Omni `v3.3.0` on Linux (Linux Mint, Ubuntu, Debian, Fedora, Arch) with an AMD GPU or with a CPU only. You do not need to compile anything. Docker is optional.

For an NVIDIA RTX 40-series (Ada) or RTX 50-series (Blackwell) GPU, use the [NVIDIA install guide](INSTALL_NVIDIA_DOCKER.md).

---

## Before you start

The native packages (`.tar.zst` and `.deb`) and the Docker image `ghcr.io/rkcth/radiance-omni:v3.3.0` (`:latest`) contain GPU kernels for this hardware:

- **AMD RDNA4:** Radeon RX 9070, RX 9070 XT and Radeon AI PRO R9700 (`gfx1201`, `gfx12-generic`)
- **AMD RDNA3 and Strix Halo:** Radeon RX 7000 series (`gfx11-generic`) and Ryzen AI Max / Strix Halo (`gfx1151`)
- **x86-64 CPU:** used if no GPU is available, but only for models that have CPU kernels (see [Option 2B](#option-2b-docker-run-with-a-cpu-only))

An AMD GPU needs two things:

1. **Kernel:** RX 9000 (RDNA4) cards need Linux 6.12 or newer, because older `amdgpu` drivers do not recognize them. On Linux Mint 22+, open **Update Manager → View → Linux Kernels**, install the latest HWE/6.12+ kernel, and reboot.
2. **Groups:** your user must be in the `video` and `render` groups. Run `sudo usermod -aG video,render "$USER"`, then log out and log in again.

You do not need to install the ROCm SDK.

---

## Option 1: native Linux (recommended)

### Option 1A: `.tar.zst` bundle for any x86-64 distribution

This option does not need `sudo`. It installs the ROCm engine and the `radiance-omni` CLI under `~/.local/share/radiance-omni/` and `~/.local/bin/`, and checks the download with SHA-256. The engine prepares updates in the background, and `radiance-omni rollback` returns to the previous version.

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

- On a machine without a display, or with GPUs from several vendors, add `--backend rocm` to the `install.sh` line to select the ROCm bundle.
- Without `--runtime native`, `radiance-omni run` uses Docker if it finds no supported AMD GPU. With it, the command stops with an error instead.
- The `v3.3.0` install has an older model list, so its first `run nemochonk` selects the `v2` file. To get the `v3` file, add `--refresh`.
- `v3.2.0` `.omni` files work with `v3.3.0`. You do not need to download them again.
- To upgrade `v3.1.x` `.omni` files, run `radiance-omni update --apply`. It downloads `.omnipatch` deltas under 8 MiB.

### Option 1B: `.deb` package (Ubuntu 22.04+, Linux Mint 21+, Debian)

The package installs to `/opt/radiance-omni/`. It links `radiance`, `radiance-omni`, `omni-cvec`, `omni-pack`, `rad-info`, `rad-convert` and `cos_exec_cli` into `/usr/bin/`, so you do not need to change `PATH`.

```bash
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-rocm_3.3.0-1_amd64.deb
sudo apt install ./radiance-omni-rocm_3.3.0-1_amd64.deb

radiance-omni doctor
radiance-omni list
radiance-omni run muse
```

All packages and `SHA256SUMS.txt` are at [`github.com/rkcth/radiance-omni/releases/tag/v3.3.0`](https://github.com/rkcth/radiance-omni/releases/tag/v3.3.0).

To start a downloaded `.omni` file without the CLI, run `radiance ~/models/<file>.omni --port 8000`.

---

## Which `.omni` should I use? (`v3.3.0`)

An `.omni` bundle is one file that holds the weights, the drafter, the HATS profiles and the hardware metadata. The same file works with the native install, AMD ROCm Docker (`:v3.3.0`) and NVIDIA CUDA (`:cuda-v3.3.0`).

`radiance-omni run <alias>` downloads and checks the right file. You can also download files yourself into `~/models/` from [https://huggingface.co/rkcth](https://huggingface.co/rkcth).

Benchmark scores and speeds for each file are in the [README](../README.md#which-omni-should-i-use-v330).

| Hardware and priority | Model | File (size) | Fit on AMD |
|---|---|---|---|
| 16 GB, highest quality (RX 9070 / 9070 XT) | [Muse-Glimmer-1.5-30B Calibrated SuperQuant](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` (17.24 GiB) | 13.06 GiB VRAM with DFlash2, vision in RAM, 219.2K context with `i6-4r` |
| 16 GB, fast dense all-rounder (RX 9070 / 9070 XT) | [Qwen3.8-27B 3.50 bpw EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` (13.37 GiB, 3.8 KiB patch) | 12.07 GiB VRAM with DFlash2, vision in RAM, +90.9% context with `i4r`/`i6-4r` |
| 16 GB and 64 GB RAM, most capable model (RX 9070 / 9070 XT) | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | `expert_tiered`, `fp8` KV, `tlwu` causal DFlash2 `d=3`, B2-Net loop guard |
| 32 GB, highest benchmark quality (R9700) | [Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni` (25.20 GiB, 3.9 KiB patch) | `tp=1`, `i6-4r` KV (4.57 GiB for 1.05M tokens) |
| 32 GB, fastest coding with native tools and vision (R9700) | [Qwen4-35B-A3B `SuperQuant RCO4.3`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni) | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni` (60.71 GiB, 7.37 MiB patch). For 16 GB: `...rco43-df2-v4.omni` (41.64 GiB) | Native C++ `omni_5`, `i6-4r` KV |
| 32 GB, dense 31B with lossless `bf16` KV (R9700 / 2× 32 GB) | [Gemma-4-31B-it `W4A8 + DFlash`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni) | `gemma4-31b-it-w4a8-df-v3.omni` (21.90 GiB) | DFlash `d=15`, vision, 327.8K global `bf16` KV. Opt-in `PRO-KV` reaches 930K with `TP=2`. 2 profiles |
| 32 GB, dense `W8A8` all-rounder (R9700) | [Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `qwen3.8-27b-iq8r-dflash-v3.omni` (28.76 GiB, 1.15 MiB patch) | `tp=1`, BF16 vision, DFlash2, `i6-4r` KV (202.7K context), runtime LoRA. 4 profiles |
| 2× 32 GB, fastest reasoning MoE (2× R9700) | [NemoChonk-Nano-95B-A7B `IQ8R` + `tlwu` DF2](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `nemochonk-nano-95b-a7b-iq8r-df2-v3.omni` (54.15 GiB, 903.4 KiB patch) | `tp=2`, `fp8` KV (958.8K context), EWMA DFlash2 (`d∈{3,5,7}`) |
| 2× 32 GB, large vision and long-context MoE (2× R9700) | [Qwen3.8-Flash-Next `IQR-v4` + `incoai` DF2](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni) | `qwen3.8-next-flash-iqr-v4-df2-v3.omni` (114.00 GiB) | `TP=2` with 128 GB RAM, `incoai` DFlash2 `hc_mean`, auto `i6r` KV |

### What the server sets for you

**KV cache type.** `v3.3.0` selects a certified type for each model on AMD:

| Model | KV type |
|---|---|
| Muse-Glimmer-1.5-30B | `i6-4r` |
| Qwen4-35B-A3B, Qwen3.8-27B | `i6-4r`, or `i4r` when VRAM is tight |
| Qwen3.8-Flash-Next | `i6r` |
| NemoChonk-Nano-95B | `fp8` |
| Gemma-4-31B-it | lossless `bf16` |

For more context on Gemma-4, you can turn on `PRO-KV` with `--kv-prokv on --kv-sliding-bf16 on --kv-sink-tokens 4 --kv-cache-dtype i4r`. It gives 930K global KV with `TP=2`, or 401K on 1× 32 GB.

**Tools (`omni_5`).** These tools run in C++ inside `radiance` on port `8000`, with no Python proxy: `omni_kb_search`, `omni_kb_get` (38,406 offline docs), `omni_math`, `omni_sym` and the sandboxed `omni_lua`. The native bundles and the Docker image both include them.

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

## Option 2: Docker (AMD GPU or CPU only)

Install Docker first (step 1). Then use the CLI or plain `docker` commands.

### Step 1: install Docker

Run the commands for your distribution.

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

**Log out and log in again, or reboot.** The new groups do not take effect before that.

Then check Docker without `sudo`:
```bash
docker --version
```

### Step 2: start the server

#### With the CLI

```bash
# 1. Install CLI only (Docker mode — pulls pinned :v3.3.0 automatically)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Check hardware/kernel/group readiness and launch
radiance-omni doctor
radiance-omni list
radiance-omni run muse            # native C++ omni_5 tools included directly on :8000!
```

#### Option 2A: `docker run` with one or more AMD GPUs

Download an `.omni` file from the table above into `~/models/` first.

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

- On a 16 GB RX 9070 or 9070 XT, use `/models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni` or `/models/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni`.
- With 2 matching GPUs, add `--tp 2` after `--port 8000`.

#### Option 2B: `docker run` with a CPU only

Not every model runs on a CPU. If a model has operations without a fast CPU kernel, the server does not start, and the log says `resolve only to a reference implementation`. In a test of `v3.3.0`, `qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni` stopped with this error. The `--debug-accept-reference-kernels` option lets such a model start, but it is too slow for normal use.

This is the same command without `--device /dev/kfd --device /dev/dri` and the GPU groups:

```bash
docker run -d --name radiance \
  --network host --init --ulimit memlock=-1 --ulimit core=0:0 \
  --security-opt seccomp=unconfined \
  -v "$HOME/models:/models:ro" \
  ghcr.io/rkcth/radiance-omni:v3.3.0 \
  /models/YOUR_MODEL.omni --port 8000
```

To check your flags before you start the server, replace `-d --name radiance` with `--rm` and add `--check` at the end.

#### What the Docker flags do

- `--security-opt seccomp=unconfined` allows Linux `io_uring`. The engine then reads tables on the SSD, such as Qwen4's lossless BF16 PLE, at full NVMe speed. Without it, reads are synchronous and slow.
- `--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0` stops ROCm from writing very large core files to the root drive after a crash.
- `--ulimit memlock=-1` lets the engine pin host RAM for fast GPU transfers.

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
2. Replace `/models/YOUR_MODEL.omni --port 8000` with `--config /etc/radiance/radiance.yaml`.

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
| Update to the newest release | `docker pull ghcr.io/rkcth/radiance-omni:latest && docker rm -f radiance`, then repeat step 2 |

---

## Troubleshooting

- **`unable to find group video: no matching entries in group file`:** The image has no `video` or `render` group, so Docker needs the numeric group IDs of the GPU devices. The commands in this guide read them with `stat`. If `radiance-omni run` gives this error, run `curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh` to update the launcher.
- **`zstd is required to extract native .tar.zst bundles`:** Install `zstd` (`sudo apt install -y zstd`, `sudo dnf install -y zstd` or `sudo pacman -S zstd`) and run `install.sh --native --version v3.3.0` again. On Ubuntu, Mint and Debian you can use the `.deb` package instead.
- **`permission denied` on `/dev/kfd` or the Docker socket:** Run `sudo usermod -aG video,render "$USER"` (add `docker` if you use Docker). Then log out and log in again, or reboot.
- **RX 9000 / RDNA4 GPU not detected:** Run `uname -r`. RDNA4 needs Linux 6.12+. On Linux Mint, update it in Update Manager → View → Linux Kernels.
- **Slow Qwen4 start, or an `io_uring` warning in the log (Docker):** Add `--security-opt seccomp=unconfined` to the `docker run` command.

For workload profiles, Compose and multi-GPU options, see [`docs/WORKLOAD_PROFILES.md`](WORKLOAD_PROFILES.md), [`docs/DOCKER.md`](DOCKER.md) and [`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](PLUG_AND_PLAY_LAUNCH_GUIDE.md).
