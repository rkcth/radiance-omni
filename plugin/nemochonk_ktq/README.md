<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# nemochonk_ktq

Output plugin: `architectures/nemochonk_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

KTQ architecture plugin (`mad` codebook plus native OCP MXFP4 routed experts) for Mistral Large 5 (`mistrallarge5` arch ID, NemoChonk-Nano-95B-A7B-Preview). Registers `("mistrallarge5", "ktq")` and legacy `("mistrallarge5", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` so stock `mistrallarge5.so` remains unaffected.

## Capabilities

- **Hybrid 72-sublayer schedule (40 blocks):** Supports 32 Gated DeltaProduct (GDP) linear-attention mixers (`M`), 8 NoPE sparse-attention (SDSA) mixers (`*`), 4 dense clamped-ReLU^2 FFNs (`-`), and 28 shortcut latent MoE blocks (`E`) wired across a 3-stream wide residual (`rad_block_wide_resid.h`).
- **Mixed KTQ-v1 + MXFP4 + IQ8R precision:** Runs trunk linears in rotated int8 (`group = 128` or `256`) or plain BF16, and serves routed experts (`512` experts, top-10, latent `768`, expert width `4096`) in KTQ-v1 (`ktqi`), native OCP MXFP4 (`mxfp4a8`), or BF16.
- **Tensor parallelism (TP1 / TP2 / TP4):** Splits GDP heads and SDSA query heads evenly across ranks, supports width-split or expert-parallel routed MoE, shards dense and shared FFNs, and fuses TP2 wide-residual all-reduces with next-block reads and final readout when `libr4d_nemochonk` is loaded.
- **Long context and FP8 KV:** Supports BF16 and 528-byte FP8 (`fp8_ds`) core KV caches, tiered SDSA score planes, and exact short-context dense bypass (`<= 2048` keys) with full index-cache maintenance.
- **MTP draft head and Pixtral vision:** Declares the sequential/coupled MTP draft head (`mtp_layers.0.*`, optional 2-bit `DraftHeadQ2` with frequency shortlist and `logit_rerank`) with anchor-form GDP verify support, plus the complete BF16 Pixtral vision tower and Tekken v15 chat format (`[THINK]`, `[TOOL_CALLS]`).

## Upstream Reference

`nemochonk_ktq.cpp` and its block headers derive from upstream Radiance `mistrallarge5` (`StillDeadcode/radiance#1394`) by hazyumps, adapted for KTQ-v1, MXFP4, and `libr4d_nemochonk` fusions.

## Build and Test

```bash
cmake -S . -B build-nemochonk-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-nemochonk-ktq --target nemochonk_ktq nemochonk_ktq_test nemochonk_ktq_claim_test -j
ctest --test-dir build-nemochonk-ktq -R '^nemochonk_ktq' -L host --output-on-failure
```

## See Also

- [libr4d_nemochonk](../libr4d_nemochonk/README.md) | [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
