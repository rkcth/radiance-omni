# Bundled control vectors (CAST v3+)

This directory has verified HATS / CAST v3+ control vectors for two models. They steer the model on the GPU and add these functions:

- They do not steer prompts that are unlike their training data (OOD abstention).
- They break loops and repeated tool retries (commit-only Leaky-PID).
- They close `</think>` early without extra KV cache (Stage-2 Zero-KV exit).

The full collection and its release notes are at [https://huggingface.co/rkcth/Radiance-Control-Vectors](https://huggingface.co/rkcth/Radiance-Control-Vectors).

---

## Packages

| Directory | Model | Architecture / streams | Routes / experts | Features |
|---|---|---|---|---|
| `qwen3.8-27b/` | Qwen3.8-27B | `qwen35` (`hc=1`, L20..58) | 9 routes / 8 experts (7 BiPO + coding-fast) | Per-token CAST v3+ ridge router (`98.7%` CV), Rank-32 OOD abstention (`tau=0.5991`) |
| `qwen3.8-flash-next/` | Qwen3.8-Flash-Next | `qwen4exp` (`hc=4`, L14..44) | 9 routes / 7 refusal-orthogonal experts | Sequence-latched L20 router (`100.0%` CV), Rank-32 OOD abstention (`tau=0.7652`), commit-only Leaky-PID loop & post-tool retry breakers, Stage-2 Zero-KV `</think>` exit |

All `.gguf` and `.json` files work with the AMD kernels (`libr4d`), the NVIDIA Blackwell kernels (`libbw`, `sm_120`) and the CPU kernels (`libref` / `libavx`).

---

## Quick start

`control-vector:` takes `on`, `off` or `disabled`. It does not take a file path. Radiance finds the vector by its file name, beside the model file.

1. Copy the `.gguf` and `.json` files to the directory of the model. Name both after the model file, without its extension:

   ```sh
   # For the model /path/to/qwen3.8-next-flash.rad
   cp control-vectors/qwen3.8-flash-next/qwen3.8-next-flash-fp8-iq4r-moe.control-vector.gguf \
      /path/to/qwen3.8-next-flash.control-vector.gguf
   cp control-vectors/qwen3.8-flash-next/qwen3.8-next-flash-fp8-iq4r-moe.control-vector.json \
      /path/to/qwen3.8-next-flash.control-vector.json
   ```

2. Turn the vector on in `radiance.yaml`:

   ```yaml
   server:
     port: 8000

   models:
     qwen38-flash-next:
       model: /path/to/qwen3.8-next-flash.rad
       tp: 2
       control-vector: on
       # Optional: parallel test-time compute, driven by the vector's router
       ttc-default-mode: auto
       max-ttc-seqs: 16
   ```

3. Start the server:

   ```sh
   radiance --config radiance.yaml
   ```

With `control-vector: on`, the server does not start if it finds no vector. The error lists the paths it searched.

`.omni` files already contain their vectors and need none of these steps. To choose which embedded profile runs by default, see [Use one profile for every request](../README.md#use-one-profile-for-every-request).

### Choose a control vector in a request

A client can select a control vector, or turn it off, with the `X-Control-Vector` HTTP header. It can also set `reasoning_effort`, which selects the `think_exit_by_effort` values and works with `ttc_route_n`. See [`docs/GUIDE.md`](../docs/GUIDE.md#control-vectors) for all options.
