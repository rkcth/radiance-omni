/* config.cpp -- the command line. Every pool is budgeted explicitly, with no profiling pass,
 * utilisation fraction or workload inference. The KV-versus-weights trade is workload-dependent
 * and the operator's to make; re-optimising it quietly would make benchmarks irreproducible
 * (spec §6).
 */
#include "rad_core.h"
#include "sched/draft_depth.h"   /* the --draft-depth-load lists */
#include "kld.h"
#include "cvec.h"
#include "format/rope_override.h"
#include "sample/host_ref.h"
#include "server/oai.h"
#include "server/loras.h"
#include "server/http.h"
#include "diag/diag.h"
#include "fleet/config.h"
#include "util/kernel_list.h"
#include "place/planner.h"

#include "util/json.h"
#include "util/persist_fs.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

std::string default_radiance_home() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::error_code ec;
        const std::filesystem::path cand =
            (std::filesystem::path(buf).parent_path() / ".." / "share" / "radiance").lexically_normal();
        if (std::filesystem::is_directory(cand / "kernels", ec) ||
            std::filesystem::is_directory(cand / "architectures", ec) ||
            std::filesystem::is_regular_file(cand / "omni_manifest.json", ec)) {
            return cand.string();
        }
    }
#ifdef RAD_DEFAULT_HOME
    return RAD_DEFAULT_HOME;
#else
    return ".";
#endif
}

using Flag = ConfigFlag;

/* Built from kDraftWindowDefault so the default is stated once. Defined before the table that
 * points at it, which fixes their initialisation order. */
static const std::string g_draft_window_help =
    std::string("fixed | adaptive: how many drafts each sequence carries. fixed drafts\n"
                "                                    --num-speculative-tokens every step; adaptive makes that\n"
                "                                    the ceiling and follows each sequence's acceptance and the\n"
                "                                    measured step cost (a draft head, or prompt lookup alone). Default ") +
    draft_window_name(kDraftWindowDefault);

static const Flag g_flags[] = {
    { "--model",              "PATH",   "the .rad container, a checkpoint served as it stands, or a\n"
                                        "Hugging Face repo id (owner/name), fetched before startup" },
    { "--download-dir",       "DIR",    "where a repo id is fetched to; default\n"
                                        "$XDG_CACHE_HOME/radiance/hf, else ~/.cache/radiance/hf" },
    { "--model-revision",     "REV",    "the hub revision -- a branch, tag, full commit sha or refs/pr/N --\n"
                                        "a repo id is fetched at; default the repo's moving main branch" },
    { "--radiance-home",      "DIRS",   "where kernels/, architectures/ and quantizers/ live; several\n"
                                        "homes separated by ':' are searched in order, the first winning" },
    { "--kernels",            "LIST",   "the kernel libraries to use, separated by ',' or ':', first wins; unnamed ones are not loaded. Default: every library found" },

    { "--tp",                 "N",      "tensor-parallel ranks" },
    { "--tp-wire",            "MODE",   "cross-rank all-reduce payload: exact (default) or wht6, a\n"
                                        "lossy wire: rotated 6-bit at 2 ranks, tiered int8 at 3\n"
                                        "and 4, none at 8" },
    { "--tp-wire-min-kb",     "N",      "smallest all-reduce, in KiB, the lossy wire is used for" },
    { "--shard-trunk",        "MODE",   "auto (default) | on | off -- shard replicated shared expert\n"
                                        "across ranks (auto weighs bytes saved vs collectives; off when drafting)" },
    { "--shard-attn",         "MODE",   "auto (default) | on | off -- shard attention heads across\n"
                                        "attn_world (auto weighs bytes saved vs collectives; off when drafting)" },
    { "--tp-attn-split",      "MODE",   "heads (default) | rows -- how a prefill-sized step's\n"
                                        "attention splits over the ranks: rows gives each rank all\n"
                                        "heads of its rows, a faster prefill for the projections at\n"
                                        "full width on every card; not bit-identical to heads" },
    { "--weight-prefetch",    "MODE",   "on (default) | off -- read a GEMM's weight into the cache\n"
                                        "beside the collective before it; off for an engine that\n"
                                        "shares its cards with another server" },
    { "--p2p",                "MODE",   "how the collectives reach the other cards: auto (default)\n"
                                        "asks the driver, on requires peer access and stops without\n"
                                        "it, off exchanges through pinned host memory" },
    { "--max-num-batched-tokens", "N",  "the largest token count one step may carry" },
    { "--busy-prefill-chunk", "MODE",   "a prefill chunk's share of a step that has other work: auto\n"
                                        "(default) leaves decode rows and new requests their room,\n"
                                        "off takes the whole step, N holds the chunk to N tokens" },
    { "--prefill-interleave", "N",      "decode-only steps after each prefill chunk while other\n"
                                        "sequences decode, at most 64; auto fits them in a quarter\n"
                                        "of the chunk step's time, auto:SHARE in SHARE of it (0-4];\n"
                                        "0 lets every step carry a chunk; served default auto:1\n"
                                        "(0 under --deterministic, KL mode, generators)" },
    { "--mixed-step-target-ms", "N",    "soft duration target in milliseconds for a mixed prefill/decode\n"
                                        "step. The scheduler learns an aggregate prefill cap from\n"
                                        "completed mixed steps; 0 (default) is off" },
    { "--long-prefill-token-threshold", "N", "cap a long prefill's chunk at N tokens when other\n"
                                        "requests exist; adaptive floor budget/eligible; 0 (default) off" },
    { "--prefill-room-gate",  "MODE",   "on: a fresh prefill starts only when its whole prompt plus one\n"
                                        "decode position fits beside every runner; off (the default)\n"
                                        "admits a prompt when its first chunk fits" },
    { "--preempt-wait-ms",    "N",      "how long a preempted prefill may wait for the whole-\n"
                                        "recompute gate before reclaiming cache blocks and\n"
                                        "preempting the lowest-priority running request; 0\n"
                                        "(default 5000) falls back on the next step" },
    { "--sched-policy",       "MODE",   "latency (default): waiting requests are admitted in arrival\n"
                                        "order; throughput: the one with the least prefill left after\n"
                                        "its prefix-cache hit first, so cached sessions keep decoding.\n"
                                        "Request priority still comes first in both" },
    { "--sched-max-wait-ms",  "N",      "throughput: a request waiting this long goes ahead of\n"
                                        "every request of its priority (default 120000)" },
    { "--cache-aware-window", "N",      "reorder up to the first N same-priority waiting requests by\n"
                                        "deepest prefix-cache hit when KV pool utilisation reaches\n"
                                        "--cache-aware-threshold; 0 (default) is off" },
    { "--cache-aware-threshold", "F",   "KV pool utilisation in [0, 1] at which --cache-aware-window\n"
                                        "engages to protect cached prefixes (default 0.7)" },
    { "--cache-aware-max-skips", "N",   "maximum cache-aware bypasses a waiting request may incur\n"
                                        "before returning to strict FIFO front (default 4)" },
    { "--lpm-sibling-window", "N",      "sibling-aware bounded-window LPM admission over the first N\n"
                                        "eligible same-priority waiting requests: promotes warm prefix\n"
                                        "hits and admits one leader per shared-prefix group while\n"
                                        "deferring siblings until the leader publishes the shared\n"
                                        "prefix (honors --cache-aware-max-skips); 0 (default) is off" },
    { "--max-num-seqs",       "N",      "the largest number of sequences one step may carry" },
    { "--max-ttc-seqs",       "N",      "lightweight decode slot ceiling for parallel KV-shared TTC\n"
                                        "branches (decoupled from --max-num-seqs KV reservation;\n"
                                        "0 = auto: 2 x --max-num-seqs when TTC is enabled)" },
    { "--ttc-default-mode",   "MODE",   "off (default) | auto | math | general | patch | refine --\n"
                                        "native C++ KV-shared parallel Test-Time Compute mode" },
    { "--ttc-max-n",          "N",      "default/ceiling branch count for native TTC (1..16; default 1)" },
    { "--ttc-elastic",        "BOOL",   "true (default) | false -- dynamically clamp TTC N under live\n"
                                        "scheduler concurrency and KV headroom" },
    { "--ttc-early-cancel",   "BOOL",   "true (default) | false -- immediately cancel running sibling\n"
                                        "branches once a strict math majority forms" },
    { "--ttc-route-n",        "LIST",   "N0,N1,...: per-CAST-route branch counts (1..16 per route;\n"
                                        "overrides .control-vector.json cast.ttc_route_n)" },
    { "--ttc-route-mode",     "LIST",   "M0,M1,...: optional per-CAST-route TTC modes (off|auto|math|\n"
                                        "general|patch|refine; overrides cast.ttc_route_mode)" },
    { "--max-model-len",      "N",      "context bound; 0 takes the model's training context" },
    { "--rope-scaling",       "SPEC",   "yarn:FACTOR[:ORIG]: static YaRN over the container's own rotary\n"
                                        "keys, no reconvert (docs/YARN.md); none: off" },

    { "--gpu-memory-mib",     "N",      "VRAM claimed on every card; the rest is left unclaimed.\n"
                                        "Not with --gpu-headroom-mib" },
    { "--gpu-headroom-mib",   "N",      "VRAM left unclaimed on every card (default 96).\n"
                                        "Not with --gpu-memory-mib" },
    { "--kv-cache-dtype",     "T",      "bf16 (default) | i8 | i6r | "
#ifdef RAD_OMNI_ONLY
                                        "i6-4r | "
#endif
                                        "i4r | fp8 -- i8 halves what a\n"
                                        "token of context costs: K and V as int8 with one scale each per\n"
                                        "token and head. i4r halves i8's: K and V rotated (Hadamard) to\n"
                                        "int4, one scale each; i6r the same at int6 (3/4 of i8's);\n"
#ifdef RAD_OMNI_ONLY
                                        "i6-4r (OMNI-ONLY): asymmetric rotated 6-bit K / 4-bit V;\n"
#endif
                                        "Qwen3.8-Flash-Next only. fp8 (E4M3): GLM-5.3's latent cache;\n"
                                        "DeepSeek-V4.1's compressed latent and index keys, exact" },
#ifdef RAD_OMNI_ONLY
    { "--kv-sliding-bf16",    "[MODE]", "off (default) | on -- keep Gemma-4 sliding-window KV group in\n"
                                        "lossless bf16 while quantising only kv_global (bare flag = on)" },
    { "--kv-sink-tokens",     "N",      "0 (default) | 1..4 -- keep the first N tokens (pos < N, e.g. 4\n"
                                        "for <bos> attention sink) in lossless bf16 on Gemma-4 global layers" },
    { "--kv-prokv",           "[MODE]", "off (default) | on -- enable PRO-KV (arXiv:2612.19709)\n"
                                        "pre-RoPE K centering (mu_K = mu_V * w_kn) + V-centering on\n"
                                        "Gemma-4 global layers (bare flag = on)" },
    { "--head-screen",        "[MODE]", "off (default) | on | auto -- OMNI-ONLY Track A1 3-bit Lloyd-Max\n"
                                        "g=128 lm_head screening -> exact Top-K full-precision rescoring\n"
                                        "(restricts active support to Top-K; auto enables on global\n"
                                        "n_vocab >= 32768; bare flag = on)" },
    { "--head-screen-k",      "N",      "256 (default) | 16..256 -- exact Top-K candidate count for --head-screen" },
    { "--head-screen-max-m",  "N",      "16 (default) | 1..128 -- max batch rows M using --head-screen (larger M falls back)" },
    { "--head-screen-eval",   nullptr,  "opt-in: allow --head-screen during --kld-ref evaluation (never --kld-record;\n"
                                        "non-candidates are -inf so full-vocab KLD is +inf when tail mass > 0)" },
#endif
    { "--state-cache-dtype",  "T",      "f32 (default) | f16 | f16sr -- the recurrent state cache (delta net):\n"
                                        "f16 halves the state pool, its checkpoints and its traffic;\n"
                                        "f16sr adds deterministic Philox stochastic rounding on f16 state\n"
                                        "stores to eliminate cumulative rounding drift; the qwen35 plugins serve it" },
    { "--kv-resident",        "N",      "stream the sparse attention group's KV from host memory,\n"
    "                                    keeping N tokens of it in a VRAM ring (0, the default, is\n"
    "                                    off). Raised to 32768 and to what one decode step selects;\n"
    "                                    a ring that covers the context (sequences x\n"
    "                                    --max-model-len) streams nothing" },
    { "--kv-host-tokens",     "N",      "with --kv-resident: the tokens all sequences together keep in\n"
    "                                    the streamed group's host mirror (0, the default, is\n"
    "                                    --max-num-seqs x --max-model-len). At least --max-model-len\n"
    "                                    plus one step; a full mirror evicts the prefix cache, then\n"
    "                                    preempts" },
    { "--host-pool-mib",      "N",      "pinned host tier for weights, in all: the ranks of a model\n"
    "                                    pin equal shares of it (N / --tp each)" },
    { "--host-headroom-mib",  "N",      "host RAM to leave free for the system when radiance\n"
    "                                    pins its host memory at startup (default 4096)" },
    { "--embedding-placement", "WHERE", "ram (default) | vram: where the token embedding lives. ram\n"
    "                                    pins it in host memory beside --host-pool-mib, read over the\n"
    "                                    link in place; by default a model whose output head reads the\n"
    "                                    table, or a host without the memory, keeps it on the card" },
    { "--vision-tower-placement", "WHERE", "auto | vram (default) | ram: where the encoder towers live\n"
    "                                    (the vision tower; the audio encoder too). auto places\n"
    "                                    them in vram when live post-static headroom fits the safe\n"
    "                                    KV floor + 1.5 GiB margin with zero expert eviction, and\n"
    "                                    ram otherwise. ram pins them in host memory beside\n"
    "                                    --host-pool-mib, read over the link once an image" },
    { "--ngram-placement",    "WHERE",  "auto (default) | vram | ram | disk: where an n-gram\n"
    "                                    embedding table lives (Qwen3.8-Flash-Next: 47.7 GiB).\n"
    "                                    vram puts all of it on every card; ram copies it into\n"
    "                                    host memory at load, pinned for the cards to read\n"
    "                                    (locked, where only a host kernel reads it); disk reads\n"
    "                                    its rows from the container on the host. auto takes the\n"
    "                                    first of the three that holds it. ram=DIR makes the\n"
    "                                    pinned copy a file in DIR (a tmpfs) mapped shared, so\n"
    "                                    two engines on separate cards hold one table: the\n"
    "                                    first fills it, the last to exit deletes it" },
    { "--weights-disk-tier",  nullptr,  "read weights that fit neither VRAM nor the host pool from the\n"
    "                                    container on disk (O_DIRECT) -- the file tier, units on\n"
    "                                    Tier::SSD; a routed expert is read a layer at\n"
    "                                    a time, so a step is paced by the drive" },
    { "--prefix-cache-mib",   "N",      "copy finished conversations' KV to host memory, up to N MiB,\n"
    "                                    so their VRAM can go to experts and a return restores\n"
    "                                    instead of re-prefilling. A full tier drops its least\n"
    "                                    recently used entries. 0 is off. Off while a KV group\n"
    "                                    streams (--kv-resident)" },
    { "--prefix-cache-ttl",   "S",      "seconds a cached conversation no request uses is kept, in VRAM\n"
    "                                    or host memory (default 3600). 0 keeps it until the memory\n"
    "                                    is wanted" },
    { "--prefix-cache-ttl-stop", "BOOL", "true: when the last cached conversation would expire under\n"
    "                                    --prefix-cache-ttl, unload the idle model gracefully\n"
    "                                    (drain and write --prefix-cache-save); older expired\n"
    "                                    conversations still discard as usual. The next request\n"
    "                                    loads it again. Needs --prefix-cache-save and a\n"
    "                                    --prefix-cache-ttl above 0" },
    { "--prefix-cache-save",  "FILE",   "write-on-close persistence for the prefix cache across a\n"
    "                                    graceful restart: on SIGTERM/SIGINT/unload, atomically write\n"
    "                                    the host tier and checkpoint slots to FILE; at start, verify\n"
    "                                    and load it if model, build, config and KV layout match, then\n"
    "                                    unlink it (unless --prefix-cache-save-keep). Zero serving-time\n"
    "                                    disk writes. Needs --prefix-cache-mib" },
    { "--prefix-cache-save-keep", nullptr, "keep the verified --prefix-cache-save FILE on disk after\n"
    "                                    loading instead of unlinking it, so a post-restart crash does\n"
    "                                    not lose the warm cache (overwritten on next clean stop)" },
    { "--prefix-cache-media-skip", "BOOL", "true (default): a request whose media rows a prefix-cache hit\n"
    "                                    already covers skips the encoder; false always encodes\n"
    "                                    the media (for debugging)" },
    { "--prefill-model",      "NAME",   "disaggregated prefill: prompts of this model are computed by\n"
    "                                    the model NAME (the same container on other cards) and\n"
    "                                    generated from here, so a long prompt never holds up\n"
    "                                    the sequences decoding. Needs --prefix-cache-mib here\n"
    "                                    and there, and --handoff-pool-mib there" },
    { "--handoff-pool-mib",   "N",      "disaggregated prefill, the prefill end: N MiB of pinned host\n"
    "                                    memory for computed prompts on their way to the model\n"
    "                                    that generates from them. 0 is off" },
    { "--handoff-p2p-mib",    "N",      "disaggregated prefill, the decode end: N MiB per decode card\n"
    "                                    of VRAM staging for direct GPU-to-GPU P2P KV handoff\n"
    "                                    (posted writes from prefill into decode VRAM). 0 is off" },
    { "--handoff-min-tokens", "N",      "disaggregated prefill: the shortest prefix handed over\n"
    "                                    (default 1024); a shorter prompt is computed where it\n"
    "                                    is generated" },
    { "--handoff-mixed-quant", nullptr, "disaggregated quantization: allow --prefill-model to serve\n"
    "                                    a different container of the same architecture, vocabulary\n"
    "                                    and KV/state layout (default off)" },

    { "--lora",               "ADAPTER", "NAME=PATH: serve a LoRA adapter beside the base model\n"
    "                                    (repeatable). A text model takes a PEFT directory and\n"
    "                                    serves it as model NAME; an image or video generator takes\n"
    "                                    a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that\n"
    "                                    a request names in `loras`. The base stays as it is"},
    { "--lora-dir",           "DIR",    "image and video generators: a request may name any\n"
    "                                    NAME.safetensors under DIR in `loras`, opened when first\n"
    "                                    asked for"},
    { "--max-loras",          "N",      "adapter slots resident at once (default: the number of\n"
    "                                    --lora, 2 with --lora-dir alone). A text model's slot holds\n"
    "                                    one adapter, a generator's one request's combination"},
    { "--max-lora-rank",      "R",      "the rank each slot is sized for (default 16 for a text\n"
    "                                    model, 64 for a generator); a text model's larger adapter is\n"
    "                                    refused, a generator's larger combination truncated"},
    { "--lora-merge",         "MODE",   "image and video generators: off | on | auto. on adds each\n"
    "                                    request's combination into the bf16 base weights before\n"
    "                                    its passes (exact at any rank, no per-step cost; requests\n"
    "                                    with another combination wait for the swap); auto merges\n"
    "                                    only what the slots would truncate (default off)"},
    { "--edit-lora",          "ADAPTER", "image generators: NAME or NAME:SCALE, an adapter from\n"
    "                                    --lora or --lora-dir that every /v1/images/edits request\n"
    "                                    runs with; an edit that names adapters of its own is\n"
    "                                    refused. Generations are unchanged"},
    { "--lora-target-modules", "LIST",  "comma-separated HF module leaf names adapters may\n"
    "                                    target (q_proj,k_proj,...). Default: what the --lora\n"
    "                                    adapters target. Needed with --max-loras and no --lora"},

    { "--placement",          "MODE",   "all_vram | layer_offload | expert_tiered | auto" },
    { "--control-vector",     "MODE",   "off | on | disabled: load the control-vector file found\n"
    "                                    for this model and start requests off (off) or on (on).\n"
    "                                    disabled -- the default, also with no flag at all -- loads\n"
    "                                    nothing: no projection op is declared, and a request that\n"
    "                                    asks for the vector is refused" },
    { "--control-vector-slots", "N",    "hold N control vectors (1..64; 0, the default: one, found\n"
    "                                    at startup), uploaded, re-tuned and deleted while serving\n"
    "                                    (/admin/control-vectors); a request's `control_vector` names\n"
    "                                    one. A file found at startup fills the slot `default`.\n"
    "                                    Implies --control-vector off. Uploads are not kept across\n"
    "                                    a restart or an unload" },
    { "--control-vector-variant", "NAME", "list MODEL:NAME, a name of this model whose\n"
    "                                    requests run with the control vector on; the model's\n"
    "                                    own name keeps --control-vector's default. Needs\n"
    "                                    --control-vector off or on" },
#ifdef RAD_OMNI_ONLY
    { "--multilingual-guard", "PATH",   "opt-in HATS v3 Zero-KL Gated Rank-2 Margin multilingual\n"
    "                                    vocab guard binary (.bin), or 'auto' for bundled Qwen4\n"
    "                                    guard ($RADIANCE_HOME/vectors). Off by default (0% overhead)" },
    { "--cognitive-softshield", "PATH", "HATS v2 on-policy cognitive-state 4-head soft-shield\n"
    "                                    binary (.bin, Q4CS0001), 'auto' (auto-discovered for\n"
    "                                    Qwen4-35B-A3B with CAST .hats when omni-defaults is on),\n"
    "                                    or 'off' to disable" },
#else
    { "--multilingual-guard", "PATH",   "opt-in HATS v3 Zero-KL Gated Rank-2 Margin multilingual\n"
    "                                    vocab guard binary (.bin). Off by default (0% overhead)" },
    { "--cognitive-softshield", "PATH", "opt-in HATS v2 on-policy cognitive-state 4-head soft-shield\n"
    "                                    binary (.bin, Q4CS0001) with EMA + hysteresis, or 'off'\n"
    "                                    to override a .hats manifest. Off by default (0% overhead)" },
#endif
    { "--npack-socket",       "PATH",   "OMNI-ONLY: Universal Ring Bus socket binary (.nsock).\n"
    "                                    Off by default (0% overhead, zero ops declared)" },
    { "--npack-ring",         "SPEC",   "OMNI-ONLY: mount a .npack skill ring at startup as\n"
    "                                    [NAME=]PATH (repeatable, up to 16 rings)" },
    { "--npack-rings",        "LIST",   "OMNI-ONLY: comma-separated list of [NAME=]PATH rings to\n"
    "                                    mount at startup" },
    { "--npack-default",      "MODE",   "OMNI-ONLY: off (default) | auto | all | NAME[,NAME...]:\n"
    "                                    default ring activation for requests omitting npack/npacks" },
    { "--coproc",             "MODE",   "OMNI-ONLY: off (default) | on: enable inline <think>\n"
    "                                    co-processor bus (<math>, <cas>, <text>, optional <sym>)" },
    { "--coproc-tags",        "LIST",   "OMNI-ONLY: comma-separated co-processor tags to enable\n"
    "                                    (default: math,cas,text; adds sym if --coproc-sym-root set)" },
    { "--coproc-sym-root",    "PATH",   "OMNI-ONLY: read-only local project root for <sym> index" },
    { "--coproc-workers",     "N",      "OMNI-ONLY: CPU worker threads for co-processor bus (1..16,\n"
    "                                    default 2)" },
    { "--loop-breaker",       "MODE",   "off (default) | on | c1: opt-in Zero-VRAM pure-CPU\n"
    "                                    <think>-scoped loop-breaker (C1 cycle + C2 hesitation\n"
    "                                    spiral; c1 runs C1 only). Off by default (0% overhead)" },
    { "--loop-breaker-c2-exit", nullptr, "opt-in Stage-2 soft </think> exit ramp for sustained\n"
    "                                    Arm C2 hesitation spirals (default off: gentle nudge only)" },
    { "--deterministic",      nullptr,  "pin placement to the plan the loader made, so the resident\n"
    "                                    set cannot change under the heat engine. The sampler is\n"
    "                                    already order-independent and needs no pinning; note that\n"
    "                                    this does NOT make the engine bit-reproducible across\n"
    "                                    batch positions -- see spec §19" },
    { "--copyless-residents", nullptr,  "keep a host copy of every movable expert for life (seeded\n"
    "                                    at load), so a demotion is a copyless drop with no device-\n"
    "                                    to-host traffic. The host pool must hold the whole expert\n"
    "                                    plane. Off by default (classic overflow pool)" },
    { "--checkpoint-interval","N",      "linear-attention state checkpoint interval, in tokens" },
    { "--prefill-span",       "N",      "checkpoint intervals one step may carry of a prefill alone\n"
    "                                    in its step, from the prompt's second interval on (default\n"
    "                                    1); needs --max-num-batched-tokens of N intervals. Prompts\n"
    "                                    prefilling side by side with nothing decoding take such\n"
    "                                    steps one at a time, the fewest tokens left first. Every\n"
    "                                    other step is planned at the budget less the extra\n"
    "                                    intervals, and the checkpoints inside a span are not\n"
    "                                    written" },
    { "--prefill-span-pass",  "MODE",   "piece (default) | step -- the routed (MoE) block's pass of a\n"
    "                                    spanned step: a pass an interval, or one pass over the\n"
    "                                    whole step where the model runs such a step serially\n"
    "                                    (Flash-Next at one or two ranks). Each expert's weight is\n"
    "                                    then read once for all the step's rows; the arena grows by\n"
    "                                    the expert planes' extra rows and the output differs from\n"
    "                                    piece passes at tie level. Needs --prefill-span above 1" },
    { "--prefill-tail-snapshot", "MODE", "on (default): a prompt's last chunk ends where the\n"
    "                                    next turn's linear-state snapshot goes (prefix resume\n"
    "                                    nearest), leaving its last tokens a step of their own (a\n"
    "                                    lone spanned prefill on a model that snapshots inside a step\n"
    "                                    takes it inside the chunk, no step more); off: the last chunk\n"
    "                                    runs to the prompt's end, one step fewer, and a next turn\n"
    "                                    resumes up to an interval earlier" },
    { "--msg-boundary-ckpt", "MODE",    "off (default) | on -- place bounded linear-state checkpoints\n"
    "                                    at chat message boundaries (system+tools end and penultimate\n"
    "                                    turn boundary) on hybrid models so multi-turn branching and\n"
    "                                    last-turn edits hit the exact boundary" },
    { "--prefill-span-first", "MODE",   "off (default) | on -- whether a lone prefill may span from\n"
    "                                    its first token; on: the first interval rides the span (its\n"
    "                                    rows read QSA's selection, the same keys as the dense pass\n"
    "                                    below the exactness bound, summed in another order)" },
    { "--prefill-span-min",   "N",     "the shortest prompt, in tokens, a prefill spans for: auto\n"
    "                                    (default) is 8 intervals where routed experts are read from\n"
    "                                    host memory and 0 elsewhere; 0 spans every lone prefill" },
    /* A total, not per sequence: the snapshot store is one pool of N slots
     * (KVManager::set_checkpoint_store). */
    { "--checkpoint-slots",   "N",      "linear-state or sliding-window snapshots the server holds in\n"
    "                                    total, in pinned host memory. Default `auto`: what\n"
    "                                    --checkpoint-policy keeps for a --max-model-len session, plus\n"
    "                                    one, for each of --max-num-seqs, within an eighth of host\n"
    "                                    memory. N fixes the total; 0 keeps none" },
    { "--checkpoint-dtype",   "T",      "f32 (default) | bf16 | f16 -- the precision a snapshot\n"
    "                                    stores an f32 recurrent state in. bf16 and f16 about\n"
    "                                    halve a slot, so the same memory holds about twice the\n"
    "                                    snapshots; a resume then rounds the state once. The live\n"
    "                                    state is not narrowed" },
    { "--checkpoint-dir",     "DIR",    "back checkpoint slots with a named sparse file\n"
    "                                    radiance-ckpt-PID-N.bin in DIR instead of holding every\n"
    "                                    slot in pinned host RAM. Only a 2-slot pinned staging ring\n"
    "                                    uses host RAM; empty (default) keeps all slots in pinned\n"
    "                                    host RAM" },
    { "--checkpoint-io",      "MODE",   "I/O mode for --checkpoint-dir: direct (default, O_DIRECT)\n"
    "                                    or buffered (Linux page cache)" },
    { "--checkpoint-staging-slots", "N", "pinned staging ring depth for --checkpoint-dir (2..32,\n"
    "                                    default 2); larger rings prevent dropped checkpoints under\n"
    "                                    fast prefill or concurrent requests" },
    { "--no-prefix-cache",    nullptr,  "disable prefix caching" },
#ifdef RAD_OMNI_ONLY
    { "--checkpoint-draft-window", "BOOL", "keep a block drafter's own sliding-window KV in the checkpoint\n"
    "                                    slots of a model with linear state (auto-enabled by\n"
    "                                    omni-defaults when a block drafter is active; bare flag or\n"
    "                                    true/false accepted; --no-checkpoint-draft-window disables)" },
    { "--no-checkpoint-draft-window", nullptr, "disable block-drafter sliding-window checkpointing\n"
    "                                    (equivalent to --checkpoint-draft-window false)" },
#else
    { "--checkpoint-draft-window", nullptr, "keep a block drafter's own sliding-window KV in the checkpoint\n"
    "                                    slots of a model with linear state (no effect elsewhere), so\n"
    "                                    a prefix hit restores it rather than re-prefilling for it.\n"
    "                                    One drafter window more pinned host memory per slot (fewer\n"
    "                                    auto slots). Needs the prefix cache" },
#endif
    { "--prefix-resume",      "MODE",   "where a prefix hit resumes: exact (default) only where\n"
    "                                    an idle server's cold prefill of the prompt starts a\n"
    "                                    chunk, so the hit answers bit-identically to a cold run;\n"
    "                                    nearest at the deepest snapshot, up to a chunk less to\n"
    "                                    re-prefill" },
    { "--checkpoint-policy",  "NAME",   "which snapshots a session retains: geometric-backoff "
                                        "(default), tip-only, keep-all" },

    { "--num-speculative-tokens", "N",  "speculative window; 0 disables. Default `auto`: the drafter's\n"
    "                                    own operating point, which the plugin states. A container\n"
    "                                    with no draft head is unaffected -- auto resolves to 0." },
    { "--spec-ngram",         "K",      "speculate by prompt lookup alone: up to K drafts a step\n"
    "                                    copied from what followed the latest earlier occurrence of\n"
    "                                    the sequence's last n tokens (no weights, no draft pass).\n"
    "                                    Sets the window to K; a draft head the container carries is\n"
    "                                    not loaded. A proposal is verified only when its record\n"
    "                                    says it pays at the measured step cost. 0 (default) off" },
    { "--spec-ngram-min",     "N",      "shortest pattern prompt lookup matches (default 2)" },
    { "--spec-ngram-max",     "N",      "longest pattern prompt lookup matches, tried first\n"
                                        "(default 4, at most 15)" },
    { "--draft-window",       "MODE",   g_draft_window_help.c_str() },
    { "--draft-short-from",   "N",      "a block drafter that also serves a shorter block runs it\n"
                                        "from N decoding sequences on (0 never): the long block pays\n"
                                        "at one sequence, the short one at many. auto (the default):\n"
                                        "never for a chain, from 2 for a tree drafter" },
    { "--draft-max-lanes",    "K",      "a block drafter drafts only while at most K sequences decode;\n"
                                        "above K the scheduler runs the plain target step for all of\n"
                                        "them (the drafter's context pass still runs, so drafting\n"
                                        "resumes at once when load falls back to K). Steps gated off\n"
                                        "are counted in radiance:draft_gated_steps_total. 0 (default)\n"
                                        "never gates" },
    { "--draft-depth0",       "MODE",   "off (default) | on -- under --draft-window adaptive the window\n"
                                        "may also choose depth 0: no query pass and no verify row, the\n"
                                        "plain step (a block drafter's context pass still runs), where\n"
                                        "the measured plain step emits more tokens a millisecond than\n"
                                        "the drafting depth. The output is the same" },
    { "--draft-probe",        "N",      "with --draft-depth0 on, a step at the drafting depth every N\n"
                                        "cycles at depth 0 keeps its estimate measured (default 16,\n"
                                        "2 to 4096)" },
    { "--draft-probe-backoff", "N",     "with --draft-depth0 on, each probe that leaves depth 0 in place\n"
                                        "doubles the probe interval, up to N doublings; a move starts it\n"
                                        "over. 0 (default) keeps the interval, at most 8" },
    { "--draft-hybrid",       "MODE",   "off (default) | on -- beside a chain draft head (serial or\n"
                                        "block, not a tree), a sequence whose prompt lookup matches at\n"
                                        "least --draft-hybrid-match tokens back verifies the lookup's\n"
                                        "proposal instead of the head's, and its next step is planned\n"
                                        "after the commit. The output is the same" },
    { "--draft-hybrid-match", "N",      "the lookup match --draft-hybrid needs, in tokens (default 8,\n"
                                        "1 to 256)" },
    { "--dspark-walk",        "MODE",   "off (default) | on -- DeepSeek-V4.1's DSpark drafter walks its\n"
                                        "Markov tables over the whole vocabulary, as the reference\n"
                                        "implementation does, instead of re-ranking the draft head's top\n"
                                        "candidates. The trunk verifies, so the output is the same" },
    { "--draft-min-accept",   "X",      "a block drafter stops drafting for a sequence whose smoothed\n"
                                        "tokens per verify step (1 + accepted drafts) falls below X,\n"
                                        "and resumes above X + 0.4. A plain step gives 1 token, so X\n"
                                        "is a value above 1 at which a draft step pays for its extra\n"
                                        "cost; that depends on the model and the load, so measure it.\n"
                                        "While stopped, one block is proposed after 128 generated\n"
                                        "tokens (doubling after each failed try, up to 1024) to\n"
                                        "measure again; the context pass keeps running. Counted in\n"
                                        "radiance:draft_acc_gated_steps_total. 0 (default) never gates" },
    { "--draft-coupling",     "MODE",   "off (default) | on -- a linear MTP drafter or DFlash2's walk\n"
    "                                    samples each proposal from its own shortlist and the sampler\n"
    "                                    couples the target's draw to it: more accepted drafts on sampled\n"
    "                                    requests, the same output law, other tokens than off for a fixed\n"
    "                                    seed" },
    { "--draft-verify",       "MODE",   "token (default, alias rowwise) | block | traversal -- how a coupled draft chain is\n"
    "                                    verified: token decides each row on its own (maximal coupling);\n"
    "                                    block decides the whole chain at once (Block Verification, arXiv\n"
    "                                    2403.10444; switches --draft-coupling on); traversal decides a\n"
    "                                    root-to-leaf path bottom-up (Traversal Verification, arXiv\n"
    "                                    2505.12398; needs --draft-coupling on). The same output law in\n"
    "                                    every mode, more drafts accepted per step in block and traversal" },
#ifdef RAD_OMNI_ONLY
    { "--draft-depth",        "MODE",   "fixed (default) | adaptive | N (0..64, fixed lock) -- a coupled\n"
    "                                    serial chain stops within the step once the product of the head's\n"
    "                                    probabilities falls below --draft-depth-stop; causal DFlash2\n"
    "                                    drafters run online EWMA adaptive depth (d in {3,5,7}); a numeric\n"
    "                                    N locks fixed speculative depth N" },
#else
    { "--draft-depth",        "MODE",   "fixed (default) | adaptive -- a coupled serial chain stops within\n"
    "                                    the step once the product of the head's probabilities along it falls\n"
    "                                    below --draft-depth-stop, and the next verify carries only the drafts\n"
    "                                    made (1 .. --draft-depth-max). Same output law (the rule reads the\n"
    "                                    draft's own laws only); switches --draft-coupling on (an explicit\n"
    "                                    off is refused) and needs --draft-window fixed (both choose the\n"
    "                                    depth, so they are not served together)" },
#endif
    { "--draft-depth-max",    "N",      "--draft-depth adaptive: the deepest chain (default 0 =\n"
                                        "num-speculative-tokens)" },
    { "--draft-depth-min",    "N",      "--draft-depth adaptive: rounds that always run (default 1)" },
    { "--draft-depth-stop",   "P",      "--draft-depth adaptive: the chain goes on while its confidence\n"
                                        "is at least P (default 0.85)" },
    { "--draft-depth-lag",    "K",      "--draft-depth adaptive: rounds the decision trails the chain,\n"
                                        "0 or 1 (default 1: the host decides while the next round runs)" },
    { "--draft-depth-stat",   "S",      "--draft-depth adaptive: top (default, each round's largest\n"
                                        "probability) | path (the probability of the token it drew)" },
    { "--draft-depth-load",   "MODE",   "off (default) | on -- --draft-depth adaptive with several sequences\n"
    "                                    in a step: draft round j only for the rows whose expected accepted\n"
    "                                    drafts pay their verify\n"
    "                                    rows, the kernel tile they open and the round, at the measured\n"
    "                                    throughput; fewer sequences than --draft-depth-load-from keep the\n"
    "                                    stop rule. Same output law" },
    { "--draft-depth-load-from", "N",   "--draft-depth-load: the fewest drafting sequences of a step the\n"
                                        "load-aware rule decides (default 5)" },
    { "--draft-depth-load-min", "N",    "--draft-depth-load: rounds a load-aware step always runs (default 2)" },
    { "--draft-depth-load-late", "MODE", "on (default) | off -- --draft-depth-load: choose each row's verified\n"
                                        "drafts again when the next verify is issued, from the laws read by then" },
    { "--draft-depth-load-calib", "MODE", "--draft-depth-load: online (default; acceptance by confidence,\n"
    "                                    throughput and row/round/tile prices follow the running server) |\n"
    "                                    static (the built-in or given tables only)" },
    { "--draft-depth-load-tok-ms", "LIST", "--draft-depth-load: tokens a millisecond by drafting sequences\n"
                                        "1..8, comma-separated (a short list repeats its last; default built in)" },
    { "--draft-depth-load-row-ms", "LIST", "--draft-depth-load: a verify row's milliseconds, by drafting\n"
                                        "sequences 1..8" },
    { "--draft-depth-load-round-ms", "LIST", "--draft-depth-load: a draft round's milliseconds, by drafting\n"
                                        "sequences 1..8" },
    { "--draft-depth-load-jump-ms", "LIST", "--draft-depth-load: what a verify of more than 16, 32, 48, 64\n"
                                        "rows costs on top, in milliseconds (four numbers)" },
    { "--draft-suffix",       "MODE",   "off (default) | on -- SuffixDecoding as a step selector on a serial head's chain: when the\n"
                                        "sequence's last --draft-suffix-min-match tokens occurred earlier in\n"
                                        "its own prompt ++ output, a host-built step verifies the earlier\n"
                                        "continuation (a chain, up to --draft-suffix-max rows) instead of the\n"
                                        "head's draft. Lossless; works beside the fixed chain, --draft-verify\n"
                                        "traversal and --draft-depth adaptive, not --draft-verify block" },
    { "--draft-suffix-min-match", "L",  "shortest suffix match that selects a suffix step (default 6)" },
    { "--draft-suffix-max",   "N",      "most rows of a suffix step (default 7; the verify window becomes\n"
                                        "max(--num-speculative-tokens, N), the head still drafts its own)" },
    { "--draft-suffix-min-score", "D",  "cut the suffix chain where its path score (the product of the\n"
                                        "follower frequencies along it, SuffixDecoding's D) falls under D\n"
                                        "(default 0.3)" },
    { "--spec-verify-budget", "N",      "per-card total decode verify-row budget sum(1 + k_i) <= N\n"
                                        "(0 = off, default; env RADIANCE_SPEC_VERIFY_BUDGET). Steps\n"
                                        "draft depth down to 0 (pure decode) at high concurrency" },
    { "--spec-online-estimator", "MODE", "off (default) | on -- lossless online penalized-MLE q_max\n"
                                        "acceptance estimator with conservative LCB for per-sequence\n"
                                        "draft depth selection (env RADIANCE_SPEC_ONLINE_EST)" },
    { "--grammar-jump-forward", "MODE", "off (default) | on -- lossless token-level GBNF forced-token\n"
                                        "jump-forward via speculative verification (100% BPE-exact;\n"
                                        "env RADIANCE_GRAMMAR_JUMP_FORWARD)" },
    { "--grammar-jump-max",   "N",      "maximum consecutive forced grammar tokens proposed per verify\n"
                                        "step under --grammar-jump-forward (1..31, default 7)" },
    { "--draft-model",        "PATH",   "NOT IMPLEMENTED -- merge the drafter at convert time" },

    { "--host",               "ADDR",   "listen address" },
    { "--port",               "N",      "listen port" },
    { "--api-key",            "KEY",    "require `Authorization: Bearer KEY` or `X-Api-Key: KEY` on every request but /health,\n"
    "                                    /v1/health, /ping and the dashboard page" },
    { "--api-key-env",        "NAME",   "read the API key from the named environment variable; keeps it off the\n"
    "                                    command line, where every process on the machine can read it" },
    { "--allow-host",         "NAME",   "a Host name the keyless loopback-only routes (/diagnostics,\n"
    "                                    /admin/control-vector, the LoRA and session admin) accept besides\n"
    "                                    localhost; repeatable" },
    { "--trusted-proxy",      "CIDR",   "a network whose sockets may name the client behind them via\n"
    "                                    X-Forwarded-For, for the log; vouching changes attribution,\n"
    "                                    never access; repeatable" },
    { "--dashboard-readonly-remote", nullptr, "allow read-only keyless access to dashboard and metrics routes\n"
    "                                    from private/local LAN peers (GET/HEAD only, same-origin); all\n"
    "                                    mutating /admin/* endpoints remain locked to loopback or --api-key" },
    { "--served-model-name",  "NAME",   "the model id /v1/models lists and responses carry; default the container's name" },
    { "--mm-max-patches",     "N",      "patches one encoder pass carries, and so the largest image (a patch is 16x16\n"
                                        "pixels). Default `auto`: 16384 when the container carries a vision tower (0 in a build\n"
                                        "without a media decoder, which would refuse every media part). 0 serves text\n"
                                        "only and keeps the tower off the card" },
    { "--mm-encoder-cache-mib", "MIB",  "host-RAM LRU cache budget in MiB for encoded multimodal embeddings reused across\n"
                                        "requests and turns (default 256; 0 disables)" },
    { "--mm-max-encoder-items-per-step", "N", "maximum media items encoded in one between-step gap so multi-image prompts\n"
                                        "interleave with concurrent decodes (default 4; 0 = unbounded)" },
    { "--mm-max-encoder-tokens-per-step", "N", "maximum encoder output tokens encoded in one between-step gap (default 4096;\n"
                                        "0 = unbounded; an oversized single item still runs alone)" },
    { "--image-gen-max-pixels", "N",    "an image generator's largest image, in pixels (1048576: 1024 x 1024).\n"
      "                              Default: the model's. Its per-image buffers, and the activation\n"
      "                              arena with them, are sized for it; larger requests are refused" },
    { "--image-gen-max-refs", "N",      "the reference pictures an image generator takes a request. Default: the\n"
      "                              model's; its conditioning buffers are sized for them" },
    { "--generation-config",  "PATH",   "a generation_config.json whose sampler settings become the default\n"
    "                                    for requests that send none. Without it a <model>.generation.json\n"
    "                                    beside the container is used, then the container's own\n"
    "                                    `generation.*` metadata, then the built-in defaults" },
    { "--override-chat-template", "PATH", "a Jinja chat template file, used in place of the one the container carries" },
    { "--voice-dir", "PATH", "a speech model's voice library: <name>.wav clips and a prompt_text file of <name>|<transcript> lines" },
    { "--temp",               "F",      "default temperature for requests that do not set one" },
    { "--top-k",              "N",      "default top_k for requests that do not set one; 0 is the 1024 most\n"
    "                                    likely tokens, the sampler's candidate width" },
    { "--top-p",              "F",      "default top_p for requests that do not set one" },
    { "--min-p",              "F",      "default min_p (0 = off) for requests that do not set one.\n"
    "                                    These four override whatever the container or its generation\n"
    "                                    config asked for; unset, they are resolved from it" },
    { "--reasoning-effort",   "S",      "default `reasoning_effort` for chat requests that do not set one.\n"
    "                                    The value goes to the model's chat template verbatim, so the legal\n"
    "                                    set is the template's: Qwen3.8 takes xhigh|medium|low and defaults\n"
    "                                    to xhigh, which on a short task can spend the whole token budget\n"
    "                                    inside <think> and answer nothing. \"none\" turns thinking off, or is\n"
    "                                    passed as the level where the template has one by that name" },
    { "--reasoning-effort-map", "MAP",  "FROM=TO[,FROM=TO...]: a `reasoning_effort` a request sends, replaced before\n"
    "                                    the chat template sees it -- high=xhigh lets a client that always sends\n"
    "                                    OpenAI's top level reach Qwen3.8's. TO is checked against the template at\n"
    "                                    startup; none and minimal turn thinking off, or are passed where the\n"
    "                                    template has levels by those names. Repeatable" },
    { "--reasoning-effort-budgets", "JSON", "per-effective-effort reasoning body bounds as a JSON object; each effort takes\n"
    "                                    min-tokens (omitted: 0) and max-tokens (omitted: -1, unlimited). The effort\n"
    "                                    map is applied first; request reasoning.min_tokens/max_tokens override" },
    { "--thinking-token-budget", "N",   "default `thinking_token_budget` for chat requests that do not set one: at\n"
    "                                    N reasoning tokens the reasoning block is closed and the answer follows,\n"
    "                                    so a client's max_tokens is not spent on reasoning alone. Unset is no\n"
    "                                    limit. Needs a reasoning block that ends in one token, as </think> is" },
    { "--typical-p",          "F",      "default typical_p, (0, 1]. This flag and the eleven below set the default\n"
    "                                    for requests that do not name the field; a request that names it wins" },
    { "--presence-penalty",   "F",      "default presence_penalty, [-2, 2]" },
    { "--frequency-penalty",  "F",      "default frequency_penalty, [-2, 2]" },
    { "--repetition-penalty", "F",      "default repetition_penalty, > 0" },
    { "--repeat-last-n",      "N",      "default repeat_last_n, the tokens those penalties look back over; -1 is all" },
    { "--dry-multiplier",     "F",      "default dry_multiplier; 0 is DRY off" },
    { "--dry-base",           "F",      "default dry_base, >= 1" },
    { "--dry-allowed-length", "N",      "default dry_allowed_length, >= 1" },
    { "--dry-penalty-last-n", "N",      "default dry_penalty_last_n; -1 is the whole context" },
    { "--dry-sequence-breakers", "JSON", "default dry_sequence_breakers, a JSON array of at most 16 strings" },
    { "--xtc-probability",    "F",      "default xtc_probability, [0, 1]" },
    { "--xtc-threshold",      "F",      "default xtc_threshold, [0, 1]" },
    { "--default-max-tokens", "N",      "max_tokens for requests that do not set one: N, or `auto` (default),\n"
    "                                    whatever the context leaves after the prompt" },
    { "--max-tokens-cap",     "N",      "the most any request may generate. A larger max_tokens is cut to it rather\n"
    "                                    than refused, and the reply ends with finish_reason \"length\". 0 is none\n"
    "                                    (default)" },
    { "--max-n",              "N",      "the largest `n` a request may ask for (default: the larger of 8 and\n"
    "                                    --max-num-seqs)" },
    { "--max-queued-requests", "N",     "requests admitted and unfinished at once, past which the answer is 429\n"
    "                                    (default 8 x --max-num-seqs)" },
    { "--max-stop-strings",   "N",      "stop strings one request may send (default 64)" },
    { "--max-stop-bytes",     "N",      "bytes in one stop string (default 4096)" },
    { "--chat-template-kwargs", "JSON", "variables handed to the chat template on every chat request: a JSON object,\n"
    "                                    or @FILE to read one. Repeatable, a later key replacing an earlier one.\n"
    "                                    A key the request's own chat_template_kwargs names is the request's, and a\n"
    "                                    request that says anything about thinking replaces enable_thinking and\n"
    "                                    reasoning_effort here" },
    { "--reasoning-format",   "MODE",   "auto (default): a reasoning block comes back as reasoning_content.\n"
    "                                    none: it stays inline in content" },

    { "--http-threads",       "N",      "HTTP workers kept while idle (default: one per core, at least 4)" },
    { "--read-timeout",       "S",      "seconds a client may go silent while sending a request (default 30)" },
    { "--write-timeout",      "S",      "seconds one write to a client may block (default 600)" },
    { "--keep-alive-timeout", "S",      "seconds an idle connection is held open between requests (default 5)" },
    { "--max-body-mib",       "N",      "the largest request body; images and video arrive base64 inside it\n"
    "                                    (default 512)" },
    { "--retry-after",        "S",      "the Retry-After a 429 carries, in seconds (default 1)" },
    { "--no-cors",            nullptr,  "send no CORS headers, so a page on another origin cannot read the API" },
    { "--strict-api",         nullptr,  "reject unrecognized request JSON fields with HTTP 400 instead of\n"
                                        "                                    ignoring them and reporting them in X-Radiance-Ignored-Fields" },

    { "--image-min-pixels",   "N",      "an image is resized to at least N pixels (default: the container's)" },
    { "--image-max-pixels",   "N",      "and to at most N; one encoder pass (--mm-max-patches) still bounds it" },
    { "--video-min-pixels",   "N",      "a video's sampled frames together resize to at least N pixels" },
    { "--video-max-pixels",   "N",      "and to at most N" },
    { "--video-fps",          "F",      "frames sampled per second of video" },
    { "--video-min-frames",   "N",      "the fewest frames sampled from a video" },
    { "--video-max-frames",   "N",      "the most frames sampled from a video" },
    { "--video-max-frame-tokens", "N",  "the most prompt tokens one video frame may become; 0 is no cap (a token\n"
    "                                    budget processor -- Gemma 4's -- takes 70, 140, 280, 560 or 1120)" },
    { "--image-tokens",       "N",      "a token-budget processor's image budget (Gemma 4: 70, 140, 280, 560, 1120,\n"
    "                                    which a request's `image_tokens` overrides; GLM-5.3: the most tokens an\n"
    "                                    image becomes, at most --mm-max-patches / 4; default the container's)" },
    { "--max-source-pixels",  "N",      "the largest image or video frame the decoder accepts, before any resize\n"
    "                                    (default 67108864). The media flags above default to what the container\n"
    "                                    states, and do nothing for a model that takes no media" },

    { "--documents",          nullptr,  "read PDF and text files sent as file parts (OpenAI's \"file\" and\n"
    "                                    \"input_file\", Anthropic's \"document\"): each page becomes its text\n"
    "                                    and, for a model that takes images, a picture of it. Needs rad-pdf" },
    { "--document-layers",    "MODE",   "both (default): each page's picture and text. image: the picture alone.\n"
    "                                    text: the text alone (a model without vision always gets this)" },
    { "--document-text-order","ORDER",  "layout (default): a page's text line by line down the page, columns of\n"
    "                                    prose one at a time; a table keeps its rows. stream: draw order" },
    { "--document-max-pages", "N",      "the most pages a request's files may have together (default 100)" },
    { "--document-max-mib",   "N",      "the largest file, decoded (default 50)" },
    { "--document-page-tokens","N",     "the image tokens a page's picture may cost at `detail: auto`\n"
    "                                    (default 1568; low is 512, high twice N)" },
    { "--document-timeout",   "S",      "seconds to read one PDF before giving up on it (default 60)" },
    { "--document-cache-mib", "N",      "read files kept for the next turn, which sends them again\n"
    "                                    (default 512; 0 off)" },

    { "--kld-record",         "DIR",    "instead of serving, run --kld-corpus through prefill and write this\n"
    "                                    model's log-probabilities at every scored position to DIR: the\n"
    "                                    reference a quantised model is measured against" },
    { "--kld-ref",            "DIR",    "instead of serving, score this model against the reference in DIR:\n"
    "                                    mean, median, 99/99.9/99.99th percentile KL divergence and top-1\n"
    "                                    agreement, over the positions and tokens DIR was recorded at" },
    { "--kld-corpus",         "FILE",   "JSONL, one {\"prompt\", \"score_from\"?, \"source\"?} a line; --kld-record only" },
    { "--calib-corpus",       "FILE",   "instead of serving, run a JSONL corpus ({\"prompt\"} a line) through\n"
    "                                    prefill once, every token, and record the calibration statistics\n"
    "                                    the model keeps (each linear's input Gram, GPTQ's Hessian)" },
    { "--calib-dir",          "DIR",    "where --calib-corpus writes the statistics; beside --kld-record, the\n"
    "                                    reference's run records them over the KL corpus too" },
    { "--calib-layers",       "RANGE",  "LO:HI, record layers LO..HI-1 only (default every layer), for a model\n"
    "                                    whose statistics do not fit in memory in one run" },
    { "--kld-top",            "N",      "--kld-record keeps each position's N most likely tokens exactly and the\n"
    "                                    mass of the rest, not the whole vocabulary (a corpus too large for\n"
    "                                    full rows); 0 (default) keeps the whole vocabulary" },
    { "--kld-out",            "FILE",   "the --kld-ref report as JSON, and every position's numbers in FILE.rows" },
    { "--kld-progress",       "FILE",   "--kld-ref starts FILE anew and writes a JSON line to it as each document's\n"
    "                                    last position is scored (its KL sum, rows, top-1), and the document's\n"
    "                                    per-position KL to FILE.kl: a watcher can stop a run early. The report\n"
    "                                    is unchanged" },
    { "--kld-lora",           "NAME",   "run --kld-record / --kld-ref through the --lora adapter NAME" },
    { "--kld-lora-sources",   "PREFIX", "--kld-lora only for documents whose source starts with PREFIX; the\n"
    "                                    rest run as the base, in the same steps (a mixed batch)" },

    { "--diagnose",           "DIR",    "instead of serving, run a fixed workload on this engine and write\n"
    "                                    diagnose.json and diagnose.md to DIR: decode by prompt category,\n"
    "                                    a concurrency sweep, a prefill sweep with decode at each depth and\n"
    "                                    a prompt arriving into running streams -- step times, tokens a\n"
    "                                    step, draft acceptance, TTFT, emission intervals, jitter. Prompts\n"
    "                                    are salted so the prefix cache serves none of them" },
    { "--diagnose-tokens",    "N",      "tokens a --diagnose decode stream generates (default 256)" },
    { "--diagnose-runs",      "N",      "measured runs of every --diagnose point, after one unmeasured (default 3)" },
    { "--diagnose-concurrency", "LIST", "stream counts of the concurrency sweep, comma-separated (default\n"
    "                                    1,2,4,8; counts above --max-num-seqs are skipped and reported)" },
    { "--diagnose-prefill",   "LIST",   "prompt lengths of the prefill sweep in tokens, comma-separated\n"
    "                                    (default 1024,4096,16384,65536; lengths the context cannot hold\n"
    "                                    are skipped and reported)" },
    { "--diagnose-corpus",    "FILE",   "JSONL of category prompts, one {\"category\", \"messages\" or \"prompt\",\n"
    "                                    \"max_tokens\"?} a line; default: a built-in set of code, reasoning,\n"
    "                                    prose, json, file_edit and summarization prompts" },
    { "--diagnose-baseline",  "FILE",   "an earlier diagnose.json of the same workload: compare every request's\n"
    "                                    tokens with it and fail the run on any difference (parity)" },
    { "--autodiagnose",       nullptr,  "run automated correctness checks (greedy determinism, op-repeat, op-oracle\n"
    "                                    against libref, prefix-cache consistency) and exit" },

    { "--debug-graph",        nullptr,  "print the entire declared graph and exit-quality detail" },
    { "--debug-selection",    nullptr,  "print the selection table" },
    { "--debug-placement",    nullptr,  "print the placement plan" },
    { "--debug-draft-oracle", "FILE",   "a verify-path test, not a drafter: with --spec-ngram, prompt\n"
    "                                    lookup proposes from the token ids in FILE (a plain greedy\n"
    "                                    run's continuation of the one prompt the test sends), 30% of\n"
    "                                    the drafts corrupted; the text must stay the plain run's" },
    { "--debug-accept-reference-kernels", nullptr,
      "serve even when ops resolve only to a reference library. NOT a production configuration: the reference\n"
      "                              implementation is an oracle and a last resort, and falling back\n"
      "                              to it is orders of magnitude of speed with nothing to say so." },
    { "--proceed-with-incompatible-configuration", nullptr,
      "start on a machine configuration radiance refuses (amdgpu CWSR off where cards serve).\n"
      "                              UNSUPPORTED: all guarantees are off, and the log and the startup\n"
      "                              report say so." },
    { "--profile-ops",        nullptr,  "per-op device timing (see the caveat it prints)" },
    { "--expert-stats",       "FILE",   "count the routed experts every layer selects, apart for prefill, decode,\n"
    "                                    mixed steps and draft-head passes, and write the counts to FILE as\n"
    "                                    JSON every 30 s and at shutdown. From the routing histograms the core\n"
    "                                    already copies back: no device work, no synchronisation" },
    { "--expert-split",       "LIST",   "the routed experts a layer each rank holds, comma-separated in\n"
                                        "rank order, even counts summing to the model's (deepseek41,\n"
                                        "glm5next). A rank given few enough to hold them all in VRAM\n"
                                        "streams none over its link. Empty (default): the even split" },
    { "--per-card-budget",    "MODE",   "under an uneven --expert-split on cards of different capacity,\n"
                                        "`on` sizes each card by its own memory: a larger card's surplus moves\n"
                                        "to its weights pool, so it keeps more experts resident. `off` (the\n"
                                        "default) keeps the smallest card's budget for every rank. Equal cards are\n"
                                        "unaffected either way" },
    { "--weight-sidecar",     "FILE",   "a second container whose entries replace the model container's\n"
                                        "of the same name and logical shape, in another encoding\n"
                                        "(rad-sidecar writes one). Empty (default): none" },
    { "--expert-profile",     "FILE",   "rank the expert plane by this radiance-expert-stats JSON's `decode`\n"
    "                                    counts instead of the container's activation profile, which is\n"
    "                                    prefill-heavy: decode-hot experts differ. The planner keeps the\n"
    "                                    hottest resident; --expert-pin-top makes a chosen slice unmovable" },
    { "--expert-pin-top",     "F",      "pin the hottest fraction F of the routed experts (0 < F <= 1) by\n"
    "                                    --expert-profile's share: heat never demotes them, so the decode-hot\n"
    "                                    set stays resident while the rest streams. 0 is off" },
    { "--expert-residency-save", "FILE", "write-on-close persistence for hot-expert VRAM residency under\n"
    "                                    expert_tiered (<100% resident): on graceful stop, atomically\n"
    "                                    save the ordered hot (layer, expert) set to FILE (auto-skipped\n"
    "                                    when 100% of experts fit in VRAM); at start, pre-populate those\n"
    "                                    exact hot experts into VRAM. Zero serving-time disk writes" },
    { "--draft-expert-placement", "PLACEMENT", "where a draft head's (MTP/DSpark) routed experts live.\n"
    "                                    `host` pins them in the host pool before any strategy runs, read in\n"
    "                                    place like a pooled expert: the drafter's experts fit beside a trunk\n"
    "                                    that already fills the card, instead of the strategy having to make\n"
    "                                    room on the card. `auto` (the default) leaves them to the strategy" },
    { "--live",               nullptr,  "the live view: cards, throughput, draft acceptance, the expert plane.\n"
    "                                    Redirected it prints one greppable key=value line instead" },
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni Smart Auto-Defaults & Opt-Out Switches */
    { "--omni-defaults",      "BOOL",   "true (default) | false -- enable Radiance Omni Smart Auto-Defaults &\n"
    "                                    per-model verified profiles (OMNI-ONLY; --no-omni-defaults / RADIANCE_OMNI_DEFAULTS=0)" },
    { "--no-omni-defaults",   nullptr,  "disable all Radiance Omni Smart Auto-Defaults and restore stock upstream\n"
    "                                    defaults (equivalent to --omni-defaults false / RADIANCE_OMNI_DEFAULTS=0)" },
    { "--defer-think-grammar", "BOOL",  "true (default) | false -- defer GBNF grammar mask walks until after </think>\n"
    "                                    on reasoning models (OMNI-ONLY; bare --defer-think-grammar accepted as\n"
    "                                    legacy opt-in; --no-defer-think-grammar disables)" },
    { "--no-defer-think-grammar", nullptr, "disable <think>-deferred reasoner grammar and run eager whole-reply GBNF\n"
    "                                    masking from token 0 (equivalent to --defer-think-grammar false)" },
    { "--hats-think-exit-diag-max", "N", "opt-in HATS Phase 2 turn-adaptive force_close max_think_tokens when\n"
    "                                    tool_had_error == 1 (e.g. 3584; 0 disables; unset inherits .hats manifest)" },
    { "--hats-think-exit-routine-max", "N", "opt-in HATS Phase 2 turn-adaptive force_close max_think_tokens on\n"
    "                                    routine tool-result turns (e.g. 1536; 0 disables; unset inherits .hats)" },
    { "--hats-think-exit-diag-reserve", "N", "opt-in HATS Phase 2 turn-adaptive force_close reserve_output_tokens\n"
    "                                    when tool_had_error == 1 (0 disables; unset inherits .hats manifest)" },
    { "--hats-think-exit-routine-reserve", "N", "opt-in HATS Phase 2 turn-adaptive force_close reserve_output_tokens\n"
    "                                    on routine tool-result turns (0 disables; unset inherits .hats manifest)" },
    { "--hats-effort-think-cap", "BOOL", "on (default) | off -- map reasoning_effort (or omitted max_tokens) to a\n"
    "                                    smooth think_exit ceiling clamped to max_model_len / 2 (OMNI-ONLY)" },
    { "--hats-think-loop-exit", "BOOL", "off (default) | on -- thinking-only soft loop breaker escape hatch\n"
    "                                    (OMNI-ONLY; default off globally unless enabled in .hats cast.think_exit)" },
    { "--think-loop-breaker",  "BOOL", "on (default) | off -- v3.3.0 Arm B2-Net thinking-only pure loop breaker\n"
    "                                    (OMNI-ONLY; default on with --omni-defaults outside deterministic/KLD/calib/capture;\n"
    "                                    env RADIANCE_THINK_LOOP_BREAKER)" },
    { "--think-safety-net",    "BOOL", "on (default) | off -- v3.3.0 universal remaining-budget thinking close reserve\n"
    "                                    (OMNI-ONLY; default on with --omni-defaults outside deterministic/KLD/calib/capture;\n"
    "                                    env RADIANCE_THINK_SAFETY_NET)" },
    { "--think-soft-ceiling",  "N",    "0 (default=off) | N -- opt-in exact thinking token cap before forced close\n"
    "                                    (OMNI-ONLY; e.g. 10240; env RADIANCE_THINK_SOFT_CEILING)" },
    { "--hats-route-sampling", "MODE", "auto (default) | on | off -- HATS per-route sampling (OMNI-ONLY;\n"
    "                                    default on when --omni-defaults is active and HATS CAST is loaded;\n"
    "                                    user API & CLI/--generation-config always win)" },
    { "--hats-tools-neutral",  "MODE", "off (default) | on | auto -- strictly opt-in: neutralize HATS task steering\n"
    "                                    on requests with non-empty client tools unless a named control_vector\n"
    "                                    is given (OMNI-ONLY; default/auto is off; preserves auto_refusal)" },
    { "--omni-tools",          "MODE", "auto (default with --omni-defaults) | off | omni_5 | omni_4_nolua -- native C++ in-runtime\n"
    "                                    offline omni_* tool loop (OMNI-ONLY; aliases: on, omni_5_scoped_v3)" },
    { "--omni-kb-path",        "DIR",  "override offline coproc_kb/ directory for --omni-tools (OMNI-ONLY)" },
    { "--omni-skillpacks-dir", "DIR",  "override offline skillpacks/ directory for --omni-tools (OMNI-ONLY)" },
    { "--omni-no-kb",          nullptr, "disable offline KB tools and skip KB snapshot load (OMNI-ONLY)" },
    { "--omni-enable-packs",   "LIST", "allowlist of KB bundles/packs/regions for --omni-tools (OMNI-ONLY)" },
    { "--omni-disable-packs",  "LIST", "denylist of KB bundles/packs/regions for --omni-tools (OMNI-ONLY)" },
    { "--omni-disable-tools",  "LIST", "suppress specific omni_* tools or domains (e.g. omni_lua or lua,sym)" },
    { "--omni-drop-prior-think","MODE","auto (default) | always | never -- prior-round <think> context hygiene" },
    { "--omni-max-tool-rounds","N",    "cap on internal omni_* tool rounds per request (default 8, range 1..32)" },
    { "--omni-lua-timeout-ms", "MS",   "hard per-call OS timeout for omni_lua sandbox workers (default 10000, 100..30000)" },
    { "--omni-lua-workers",    "WORKERS", "isolated cos_exec_cli --sandbox-worker pool size (auto or 1..16)" },
    { "--omni-cos-cli",        "PATH", "override cos_exec_cli executable path for omni_lua worker pool (OMNI-ONLY)" },
    { "--state-edit",          "PATH", "opt-in LPTune-style one-shot post-prefill recurrent-state edit adapter\n"
    "                                    directory or .safetensors file (OMNI-ONLY; default off)" },
    { "--state-edit-scale",    "FLOAT","strength multiplier for --state-edit (OMNI-ONLY; default 1.0, 0 = bit-exact bypass)" },
    { "--state-edit-route-gate","MODE","off (default: LPTune As-Is) | on (CAST route-gated) -- gate --state-edit\n"
    "                                    by latched CAST prefill route (OMNI-ONLY)" },
    { "--state-edit-routes",   "LIST", "comma-separated CAST route names for --state-edit-route-gate on\n"
    "                                    (OMNI-ONLY; default reason,agentic,coding_math_reason)" },
    { "--state-edit-skip-nothink","BOOL","off (default) | on -- skip --state-edit when reasoning_effort=off /\n"
    "                                    enable_thinking=false (OMNI-ONLY)" },
#endif
    { "-v",                   nullptr,  "verbose" },
    { "-vv",                  nullptr,  "very verbose" },
    { "--help",               nullptr,  "this" },
};

const ConfigFlag* config_flags(size_t* n) {
    *n = sizeof g_flags / sizeof g_flags[0];
    return g_flags;
}

void config_usage(const char* argv0) {
    fprintf(stderr, "usage: %s --model FILE [options]\n\n", argv0);
    /* Align help continuation lines under the first, whatever indentation the string carries. */
    for (const Flag& f : g_flags) {
        char left[64];
        snprintf(left, sizeof left, "%s%s%s", f.name, f.arg ? " " : "", f.arg ? f.arg : "");
        std::string help;
        for (const char* p = f.help; *p; ++p) {
            help += *p;
            if (*p != '\n') continue;
            help.append(35, ' ');
            while (p[1] == ' ') ++p;
        }
        fprintf(stderr, "  %-32s %s\n", left, help.c_str());
    }
    fprintf(stderr,
        "\nEvery pool is budgeted explicitly: the split between KV blocks and resident weights\n"
        "is the operator's to set.\n");
}

/* The four names exactly, lower case; anything else is refused rather than mapped to a tier. */
static bool parse_table_placement(const char* v, TablePlacement* out) {
    if      (!std::strcmp(v, "auto")) *out = TablePlacement::Auto;
    else if (!std::strcmp(v, "vram")) *out = TablePlacement::Vram;
    else if (!std::strcmp(v, "ram"))  *out = TablePlacement::Ram;
    else if (!std::strcmp(v, "disk")) *out = TablePlacement::Disk;
    else return false;
    return true;
}

/* The whole argument must be a number: atof reads "high" as 0, which for --temp silently means
 * greedy decoding. */
static bool parse_num(const char* flag, const char* v, double* out) {
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(v, &end);
    if (!*v || !end || *end || errno == ERANGE || !std::isfinite(d)) {
        RAD_ERR("%s takes a number, not '%s'", flag, v);
        return false;
    }
    *out = d;
    return true;
}

static bool parse_int(const char* flag, const char* v, int64_t lo, int64_t hi, int64_t* out) {
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v, &end, 10);
    if (!*v || !end || *end || errno == ERANGE) {
        RAD_ERR("%s takes a whole number, not '%s'", flag, v);
        return false;
    }
    if (n < lo || n > hi) {
        if (lo > INT32_MIN && (hi == INT32_MAX || hi == INT64_MAX))
            RAD_ERR("%s must be >= %lld, not %lld", flag, (long long)lo, n);
        else
            RAD_ERR("%s must be in [%lld, %lld], not %lld", flag, (long long)lo, (long long)hi, n);
        return false;
    }
    *out = n;
    return true;
}

/* A comma-separated list of whole numbers (--diagnose-concurrency, --diagnose-prefill). An empty
 * element, a trailing comma or a value out of range refuses the list rather than dropping it. */
static bool parse_int_list(const char* flag, const char* v, int64_t lo, int64_t hi,
                           std::vector<int>* out) {
    std::vector<int> got;
    const char* p = v;
    for (;;) {
        const char* comma = std::strchr(p, ',');
        const std::string one(p, comma ? (size_t)(comma - p) : std::strlen(p));
        int64_t n = 0;
        if (!parse_int(flag, one.c_str(), lo, hi, &n)) return false;
        got.push_back((int)n);
        if (!comma) break;
        p = comma + 1;
    }
    *out = std::move(got);
    return true;
}

/* Sampler defaults are checked against the request range (server::sampler_value_ok) at startup;
 * an out-of-range default would 400 every request that omits the field. */
static bool sampler_num(const char* flag, const char* field, const char* v, double* out) {
    if (!parse_num(flag, v, out)) return false;
    std::string why;
    if (!server::sampler_value_ok(field, *out, &why)) {
        RAD_ERR("%s %s: %s %s", flag, v, field, why.c_str());
        return false;
    }
    return true;
}
static bool sampler_int(const char* flag, const char* field, const char* v, int* out) {
    int64_t n = 0;
    double d = 0;
    if (!parse_int(flag, v, INT32_MIN, INT32_MAX, &n) || !sampler_num(flag, field, v, &d))
        return false;
    *out = (int)n;
    return true;
}

/* Names the renderer sets itself. Kwargs are written over the template context
 * (common_chat_template_direct_apply_impl), so a kwarg with one of these names would replace every
 * request's messages, tools or special tokens. */
static const char* const kTemplateOwnNames[] = {
    "messages", "tools", "bos_token", "eos_token", "add_generation_prompt",
};

/* --chat-template-kwargs: a JSON object, or @FILE holding one, merged key by key into `out`. */
/* --reasoning-effort-budgets: {"<effort>": {"min-tokens": N, "max-tokens": N}, ...}. */
static bool parse_reasoning_effort_budgets(const char* v, Config* c) {
    bool over = false, deep = false;
    const Json j = Json::parse_container(v, &over, &deep);
    if (over || deep || j.is_discarded() || !j.is_object()) {
        RAD_ERR("--reasoning-effort-budgets takes a JSON object");
        return false;
    }
    std::map<std::string, ThinkingTokenRange> parsed;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key().empty() || !it.value().is_object()) {
            RAD_ERR("--reasoning-effort-budgets: '%s' must name an object", it.key().c_str());
            return false;
        }
        ThinkingTokenRange r;
        for (auto b = it.value().begin(); b != it.value().end(); ++b) {
            if (b.key() != "min-tokens" && b.key() != "max-tokens") {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is not min-tokens or max-tokens",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (!b.value().is_number_integer()) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' takes a whole number",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (b.value().is_number_unsigned() && b.value().get<uint64_t>() > INT32_MAX) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is out of range",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            const int64_t n = b.value().get<int64_t>();
            if ((b.key() == "min-tokens" && (n < 0 || n > INT32_MAX)) ||
                (b.key() == "max-tokens" && (n < -1 || n > INT32_MAX))) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is out of range",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (b.key() == "min-tokens") r.min_tokens = (int32_t)n;
            else                          r.max_tokens = (int32_t)n;
        }
        if (r.max_tokens >= 0 && r.min_tokens > r.max_tokens) {
            RAD_ERR("--reasoning-effort-budgets: '%s' has min-tokens %d above max-tokens %d",
                    it.key().c_str(), r.min_tokens, r.max_tokens);
            return false;
        }
        parsed[it.key()] = r;
    }
    c->reasoning_effort_budgets = std::move(parsed);
    return true;
}

static std::string reasoning_effort_budgets_json(const Config& c) {
    Json j = Json::object();
    for (const auto& [effort, r] : c.reasoning_effort_budgets)
        j[effort] = { { "min-tokens", r.min_tokens }, { "max-tokens", r.max_tokens } };
    return j.empty() ? std::string("none") : j.dump();
}

static bool parse_template_kwargs(const char* v, std::map<std::string, std::string>* out,
                                  bool dry_run = false) {
    std::string text = v;
    std::string src = "--chat-template-kwargs";
    if (!text.empty() && text[0] == '@') {
        if (dry_run) {
            RAD_ERR("--chat-template-kwargs @FILE cannot be read during dry-run validation");
            return false;
        }
        const std::string path = text.substr(1);
        if (!read_file_bytes(path, &text)) {
            RAD_ERR("--chat-template-kwargs %s: cannot read %s", v, path.c_str());
            return false;
        }
        src += " " + path;
    }
    bool over = false, deep = false;
    const Json j = Json::parse_container(text, &over, &deep);
    if (over || deep || j.is_discarded() || !j.is_object()) {
        RAD_ERR("%s takes a JSON object, such as '{\"enable_thinking\": false}'", src.c_str());
        return false;
    }
    for (auto it = j.begin(); it != j.end(); ++it) {
        for (const char* own : kTemplateOwnNames)
            if (it.key() == own) {
                RAD_ERR("%s: '%s' is set by the server for every request and cannot be a template "
                        "variable", src.c_str(), own);
                return false;
            }
        if (it.key() == "enable_thinking" && !it.value().is_boolean()) {
            RAD_ERR("%s: enable_thinking takes true or false", src.c_str());
            return false;
        }
        /* The template context takes JSON text, so strings stay quoted. */
        (*out)[it.key()] = it.value().dump();
    }
    return true;
}

/* Returns 0 on success, 1 for --help (caller exits 0), negative on a bad argument. An unknown flag
 * is an error, not a warning, since a mistyped budget flag changes the plan. */
int config_parse(int argc, char** argv, Config* c, bool dry_run) {
    bool pool_all = false;   /* --host-pool-mib was given: a total, split among the ranks at the end */
#ifdef RAD_OMNI_ONLY
    bool draft_depth_numeric_set = false;
    int  draft_depth_saved_n_spec = -1;
#endif
    /* --help wins from anywhere on the line, even after an otherwise fatal argument. */
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) return 1;

    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) { RAD_ERR("%s needs an argument", argv[i]); return nullptr; }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        const char* v = nullptr;
        auto S = [&](const char* n) { return a == n; };
        /* The flag's argument as a whole number in [lo, hi], stored into *out. */
        auto num = [&](int64_t lo, int64_t hi, auto* out) {
            int64_t n = 0;
            if (!(v = need(i)) || !parse_int(a.c_str(), v, lo, hi, &n)) return false;
            *out = static_cast<std::remove_reference_t<decltype(*out)>>(n);
            return true;
        };

        if (S("-v"))                           log_set_level(Log::Debug);
        else if (S("-vv"))                     log_set_level(Log::Trace);
        else if (S("--model"))                 { if (!(v = need(i))) return RAD_E_INVAL; c->model = v; }
        else if (S("--download-dir"))          { if (!(v = need(i))) return RAD_E_INVAL; c->download_dir = v; }
        else if (S("--model-revision"))        { if (!(v = need(i))) return RAD_E_INVAL; c->model_revision = v; }
        else if (S("--radiance-home"))         { if (!(v = need(i))) return RAD_E_INVAL; c->radiance_home = v; }
        else if (S("--kernels"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kernel_hierarchy = rad_split_kernel_list(v); }
        else if (S("--tp"))                    { if (!num(1, INT32_MAX, &c->tp)) return RAD_E_INVAL; }
        else if (S("--tp-wire")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "exact")) c->tp_wire_exact = 1;
            else if (!std::strcmp(v, "wht6"))  c->tp_wire_exact = 0;
            else { RAD_ERR("--tp-wire takes exact or wht6, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--tp-attn-split")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "heads")) c->tp_attn_rows = 0;
            else if (!std::strcmp(v, "rows"))  c->tp_attn_rows = 1;
            else { RAD_ERR("--tp-attn-split takes heads or rows, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--weight-prefetch")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->weight_prefetch = true;
            else if (!std::strcmp(v, "off")) c->weight_prefetch = false;
            else { RAD_ERR("--weight-prefetch takes on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--p2p")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->p2p = RAD_P2P_AUTO;
            else if (!std::strcmp(v, "on"))   c->p2p = RAD_P2P_ON;
            else if (!std::strcmp(v, "off"))  c->p2p = RAD_P2P_OFF;
            else { RAD_ERR("--p2p takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--tp-wire-min-kb"))        { if (!num(0, INT64_MAX / 1024, &c->tp_wire_min_kb)) return RAD_E_INVAL; }
        else if (S("--shard-trunk")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->shard_trunk = 0;
            else if (!std::strcmp(v, "on"))   c->shard_trunk = 1;
            else if (!std::strcmp(v, "off"))  c->shard_trunk = -1;
            else { RAD_ERR("--shard-trunk takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--shard-attn")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->shard_attn = 0;
            else if (!std::strcmp(v, "on"))   c->shard_attn = 1;
            else if (!std::strcmp(v, "off"))  c->shard_attn = -1;
            else { RAD_ERR("--shard-attn takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--max-num-batched-tokens")){ if (!num(1, INT64_MAX, &c->max_tok)) return RAD_E_INVAL; }
        else if (S("--busy-prefill-chunk")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->busy_prefill_chunk = -1;
            else if (!std::strcmp(v, "off"))  c->busy_prefill_chunk = 0;
            else if (!parse_int(a.c_str(), v, 1, INT64_MAX, &c->busy_prefill_chunk)) return RAD_E_INVAL;
        }
        else if (S("--long-prefill-token-threshold")) { if (!num(0, INT64_MAX, &c->long_prefill_token_threshold)) return RAD_E_INVAL; }
        else if (S("--prefill-interleave"))    {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->prefill_interleave_set = true;
            if (!std::strcmp(v, "auto")) { c->prefill_interleave = -1; c->prefill_interleave_share = 0.25; }
            else if (!std::strncmp(v, "auto:", 5)) {
                /* auto:SHARE -- decode-only steps for up to SHARE x a chunk step's time, 0 < SHARE <= 4 */
                char* e = nullptr;
                const double sh = std::strtod(v + 5, &e);
                if (e == v + 5 || *e || !(sh > 0.0 && sh <= 4.0)) {
                    RAD_ERR("--prefill-interleave %s: auto:SHARE takes a share in (0, 4]", v);
                    return RAD_E_INVAL;
                }
                c->prefill_interleave = -1; c->prefill_interleave_share = sh;
            }
            else if (!parse_int(a.c_str(), v, 0, 64, &c->prefill_interleave)) return RAD_E_INVAL;
        }
        else if (S("--mixed-step-target-ms"))  { if (!num(0, 60000, &c->mixed_step_target_ms)) return RAD_E_INVAL; }
        else if (S("--prefill-room-gate")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))   c->prefill_room_gate = true;
            else if (!std::strcmp(v, "off"))  c->prefill_room_gate = false;
            else { RAD_ERR("--prefill-room-gate takes on or off -- got '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--preempt-wait-ms"))       { if (!num(0, INT64_MAX, &c->preempt_wait_ms)) return RAD_E_INVAL; }
        else if (S("--sched-policy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "latency"))    c->sched_policy = Config::SchedPolicy::Latency;
            else if (!std::strcmp(v, "throughput")) c->sched_policy = Config::SchedPolicy::Throughput;
            else { RAD_ERR("--sched-policy takes latency or throughput -- got '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--sched-max-wait-ms"))     { if (!num(1, INT64_MAX, &c->sched_max_wait_ms)) return RAD_E_INVAL; }
        else if (S("--cache-aware-window"))    { if (!num(0, 256, &c->cache_aware_window)) return RAD_E_INVAL; }
        else if (S("--cache-aware-threshold")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0.0;
            if (!parse_num(a.c_str(), v, &d) || !(d >= 0.0 && d <= 1.0)) {
                RAD_ERR("--cache-aware-threshold must be in [0, 1], not '%s'", v);
                return RAD_E_INVAL;
            }
            c->cache_aware_threshold = d;
        }
        else if (S("--cache-aware-max-skips")) { if (!num(1, 1024, &c->cache_aware_max_skips)) return RAD_E_INVAL; }
        else if (S("--lpm-sibling-window"))    {
            int64_t w = 0;
            if (!num(0, 256, &w)) return RAD_E_INVAL;
            if (w == 1) {
                RAD_ERR("--lpm-sibling-window must be 0 (off) or in [2, 256], not 1");
                return RAD_E_INVAL;
            }
            c->lpm_sibling_window = w;
        }
        else if (S("--max-num-seqs"))          { if (!num(1, INT64_MAX, &c->max_seqs)) return RAD_E_INVAL; }
        else if (S("--max-ttc-seqs"))          { if (!num(0, 256, &c->max_ttc_seqs)) return RAD_E_INVAL; }
        else if (S("--ttc-default-mode"))      {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "off" || lo == "none" || lo == "false" || lo == "0") c->ttc.mode = TtcMode::Off;
            else if (lo == "auto")                                              c->ttc.mode = TtcMode::Auto;
            else if (lo == "math")                                              c->ttc.mode = TtcMode::Math;
            else if (lo == "general" || lo == "code")                           c->ttc.mode = TtcMode::General;
            else if (lo == "patch" || lo == "pick_patch" || lo == "pick-patch") c->ttc.mode = TtcMode::Patch;
            else if (lo == "refine" || lo == "synthesize" || lo == "synth")     c->ttc.mode = TtcMode::Refine;
            else { RAD_ERR("--ttc-default-mode takes off, auto, math, general, patch or refine -- got '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--ttc-max-n"))             {
            int64_t n = 1;
            if (!num(1, 16, &n)) return RAD_E_INVAL;
            c->ttc.max_n = (int)n;
        }
        else if (S("--ttc-elastic") || S("--ttc-early-cancel")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            bool on = false;
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  on = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") on = false;
            else { RAD_ERR("%s takes true/false or on/off -- got '%s'", a.c_str(), v); return RAD_E_INVAL; }
            if (S("--ttc-elastic")) c->ttc.elastic = on;
            else                    c->ttc.early_cancel = on;
        }
        else if (S("--ttc-route-n"))           {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->ttc.route_n.clear();
            const std::string all = v;
            size_t at = 0;
            while (at <= all.size()) {
                const size_t end = std::min(all.find(',', at), all.size());
                const std::string item = all.substr(at, end - at);
                if (!item.empty()) {
                    int64_t nv = 1;
                    if (!parse_int("--ttc-route-n", item.c_str(), 1, 16, &nv))
                        return RAD_E_INVAL;
                    if (c->ttc.route_n.size() >= 16) {
                        RAD_ERR("--ttc-route-n accepts at most 16 route entries");
                        return RAD_E_INVAL;
                    }
                    c->ttc.route_n.push_back((int)nv);
                }
                at = end + 1;
            }
            if (c->ttc.route_n.empty()) {
                RAD_ERR("--ttc-route-n requires at least one integer in [1, 16]");
                return RAD_E_INVAL;
            }
        }
        else if (S("--ttc-route-mode"))        {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->ttc.route_mode.clear();
            const std::string all = v;
            size_t at = 0;
            while (at <= all.size()) {
                const size_t end = std::min(all.find(',', at), all.size());
                std::string lo = all.substr(at, end - at);
                if (!lo.empty()) {
                    for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
                    if (c->ttc.route_mode.size() >= 16) {
                        RAD_ERR("--ttc-route-mode accepts at most 16 route entries");
                        return RAD_E_INVAL;
                    }
                    if      (lo == "off" || lo == "none" || lo == "false" || lo == "0") c->ttc.route_mode.push_back(TtcMode::Off);
                    else if (lo == "auto")                                              c->ttc.route_mode.push_back(TtcMode::Auto);
                    else if (lo == "math")                                              c->ttc.route_mode.push_back(TtcMode::Math);
                    else if (lo == "general" || lo == "code")                           c->ttc.route_mode.push_back(TtcMode::General);
                    else if (lo == "patch" || lo == "pick_patch" || lo == "pick-patch") c->ttc.route_mode.push_back(TtcMode::Patch);
                    else if (lo == "refine" || lo == "synthesize" || lo == "synth")     c->ttc.route_mode.push_back(TtcMode::Refine);
                    else { RAD_ERR("--ttc-route-mode invalid entry '%s'", lo.c_str()); return RAD_E_INVAL; }
                }
                at = end + 1;
            }
            if (c->ttc.route_mode.empty()) {
                RAD_ERR("--ttc-route-mode requires at least one mode entry");
                return RAD_E_INVAL;
            }
        }
        else if (S("--max-model-len"))         { if (!num(0, INT64_MAX, &c->max_ctx)) return RAD_E_INVAL; }
        else if (S("--rope-scaling")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* Checked here so a typo is refused rather than served with the trained rotary. */
            RopeSpec rs;
            if (!rope_spec_parse(v, &rs) || rs.kind == RopeSpec::Keep) {
                RAD_ERR("--rope-scaling takes yarn:FACTOR (above 1) with an optional :ORIG trained "
                        "length, or none -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->rope_scaling = v;
        }
        /* The two pools are always sized by the budget resolver (core/mem/vram_budget.h); point
         * old launch lines at the flags that move the split. */
        else if (S("--vram-weights-mib") || S("--vram-kv-mib")) {
            RAD_ERR("%s was removed: the card is split between the weights and the cache from what "
                    "the model needs. --gpu-headroom-mib or --gpu-memory-mib take card space away, "
                    "--max-model-len and --max-num-seqs bound the cache, and --host-pool-mib "
                    "decides which experts stay on the card", a.c_str());
            return RAD_E_INVAL;
        }
        /* --gpu-headroom is accepted as an alias of --gpu-headroom-mib. */
        else if (S("--gpu-headroom-mib") || S("--gpu-headroom"))
                                               { if (!num(0, INT64_MAX / ((int64_t)1 << 20), &c->gpu_headroom_mib)) return RAD_E_INVAL; }
        else if (S("--gpu-memory-mib"))         { if (!num(1, INT64_MAX / ((int64_t)1 << 20), &c->gpu_memory_mib)) return RAD_E_INVAL; }
        else if (S("--host-headroom-mib"))      { if (!num(0, INT64_MAX / ((int64_t)1 << 20), &c->host_headroom_mib)) return RAD_E_INVAL; }
        else if (S("--kv-cache-dtype")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "fp8_v4") || !std::strcmp(v, "k6_v4")) {
                RAD_ERR("--kv-cache-dtype %s: the packed caches are no longer served; i8 is the "
                        "8-bit cache (int8 K and V, a scale each per token and head)", v);
                return RAD_E_INVAL;
            }
#ifdef RAD_OMNI_ONLY
            /* OMNI-ONLY — DO NOT UPSTREAM: accept canonical "i6-4r" and "i64r" alias. */
            if (!std::strcmp(v, "i64r")) v = "i6-4r";
            if (std::strcmp(v, "bf16") && std::strcmp(v, "i8") && std::strcmp(v, "i6r") &&
                std::strcmp(v, "i6-4r") && std::strcmp(v, "i4r") && std::strcmp(v, "fp8")) {
                RAD_ERR("--kv-cache-dtype takes bf16, i8, i6r, i6-4r, i4r or fp8, not '%s'", v);
                return RAD_E_INVAL;
            }
#else
            if (std::strcmp(v, "bf16") && std::strcmp(v, "i8") && std::strcmp(v, "i6r") &&
                std::strcmp(v, "i4r") && std::strcmp(v, "fp8")) {
                RAD_ERR("--kv-cache-dtype takes bf16, i8, i6r, i4r or fp8, not '%s'", v);
                return RAD_E_INVAL;
            }
#endif
            c->kv_cache_dtype = v;
        }
#ifdef RAD_OMNI_ONLY
        else if (S("--kv-sliding-bf16")) {
            if (i + 1 < argc && (!std::strcmp(argv[i + 1], "on") || !std::strcmp(argv[i + 1], "off") ||
                                 !std::strcmp(argv[i + 1], "true") || !std::strcmp(argv[i + 1], "false"))) {
                v = argv[++i];
                c->kv_sliding_bf16 = (!std::strcmp(v, "on") || !std::strcmp(v, "true"));
            } else {
                c->kv_sliding_bf16 = true;
            }
        }
        else if (S("--kv-sink-tokens")) {
            int64_t n = 0;
            if (!num(0, RAD_PROKV_MAX_SINK, &n)) return RAD_E_INVAL;
            c->kv_sink_tokens = (int)n;
        }
        else if (S("--kv-prokv")) {
            if (i + 1 < argc && (!std::strcmp(argv[i + 1], "on") || !std::strcmp(argv[i + 1], "off") ||
                                 !std::strcmp(argv[i + 1], "true") || !std::strcmp(argv[i + 1], "false"))) {
                v = argv[++i];
                c->kv_prokv = (!std::strcmp(v, "on") || !std::strcmp(v, "true"));
            } else {
                c->kv_prokv = true;
            }
        }
        else if (S("--head-screen")) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                v = argv[++i];
                if (!std::strcmp(v, "off") || !std::strcmp(v, "false"))
                    c->head_screen = HeadScreenMode::Off;
                else if (!std::strcmp(v, "on") || !std::strcmp(v, "true"))
                    c->head_screen = HeadScreenMode::On;
                else if (!std::strcmp(v, "auto"))
                    c->head_screen = HeadScreenMode::Auto;
                else {
                    RAD_ERR("--head-screen takes off, on or auto, not '%s'", v);
                    return RAD_E_INVAL;
                }
            } else {
                c->head_screen = HeadScreenMode::On;
            }
        }
        else if (S("--head-screen-k")) {
            int64_t n = 0;
            if (!num(16, 256, &n)) return RAD_E_INVAL;
            c->head_screen_k = (int)n;
        }
        else if (S("--head-screen-max-m")) {
            int64_t n = 0;
            if (!num(1, 128, &n)) return RAD_E_INVAL;
            c->head_screen_max_m = (int)n;
        }
        else if (S("--head-screen-eval")) {
            c->head_screen_eval = true;
        }
#endif
        else if (S("--state-cache-dtype")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "f32") && std::strcmp(v, "f16") && std::strcmp(v, "f16sr")) {
                RAD_ERR("--state-cache-dtype takes f32, f16 or f16sr, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->state_cache_dtype = v;
        }
        else if (S("--kv-resident"))           { if (!num(0, INT64_MAX, &c->kv_resident)) return RAD_E_INVAL; }
        else if (S("--kv-host-tokens"))        { if (!num(0, INT64_MAX, &c->kv_host_tokens)) return RAD_E_INVAL; }
        else if (S("--host-pool-mib"))         { if (!num(0, INT64_MAX / ((int64_t)1 << 20), &c->host_pool_mib)) return RAD_E_INVAL; pool_all = true; }
        else if (S("--embedding-placement") || S("--ngram-placement")) {
            const bool emb = S("--embedding-placement");
            if (!(v = need(i))) return RAD_E_INVAL;
            TablePlacement p;
            /* The embedding has two tiers: its lookup writes device activations, so there is no
             * disk tier, and with ram the default there is nothing for auto to choose. */
            if (emb && (!parse_table_placement(v, &p) ||
                        (p != TablePlacement::Ram && p != TablePlacement::Vram))) {
                if (parse_table_placement(v, &p) && p == TablePlacement::Auto)
                    RAD_ERR("--embedding-placement auto was removed: ram, the default, holds the "
                            "table in pinned host memory, and vram keeps it on the card");
                else
                    RAD_ERR("--embedding-placement takes ram or vram, not '%s'", v);
                return RAD_E_INVAL;
            }
            std::string share_dir, disk_dir;
            if (!emb && !std::strncmp(v, "ram=", 4)) {
                share_dir = v + 4;
                if (share_dir.empty()) {
                    RAD_ERR("--ngram-placement ram= needs a directory: ram=DIR, the tmpfs that "
                            "holds the shared table");
                    return RAD_E_INVAL;
                }
                p = TablePlacement::Ram;
            } else if (!emb && !std::strncmp(v, "disk=", 5)) {
                disk_dir = v + 5;
                if (disk_dir.empty()) {
                    RAD_ERR("--ngram-placement disk= needs a directory: disk=DIR, where the table "
                            "is read from its own file");
                    return RAD_E_INVAL;
                }
                p = TablePlacement::Disk;
            } else if (!emb && !parse_table_placement(v, &p)) {
                RAD_ERR("%s takes auto, vram, ram, ram=DIR, disk or disk=DIR, not '%s'", a.c_str(),
                        v);
                return RAD_E_INVAL;
            }
            if (!emb) {
                c->ngram_share_dir = share_dir;
                c->ngram_disk_dir = disk_dir;
            }
            (emb ? c->embedding_placement : c->ngram_placement) = p;
            if (emb) c->embedding_placement_given = true;
        }
        else if (S("--vision-tower-placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            TablePlacement p;
            /* auto (VRAM-headroom-gated in Omni, vram in stock), vram, or ram. */
            if (!parse_table_placement(v, &p) ||
                (p != TablePlacement::Auto && p != TablePlacement::Ram && p != TablePlacement::Vram)) {
                RAD_ERR("--vision-tower-placement takes auto, vram or ram, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->tower_placement = p;
        }
        else if (S("--weights-disk-tier"))     { c->weights_disk_tier = true; }
        else if (S("--prefix-cache-mib"))      { if (!num(0, INT32_MAX, &c->prefix_cache_mib)) return RAD_E_INVAL; }
        else if (S("--prefix-cache-ttl"))      { if (!num(0, INT32_MAX, &c->prefix_cache_ttl)) return RAD_E_INVAL; }
        else if (S("--prefix-cache-ttl-stop")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (std::strcmp(v, "true") == 0)  c->prefix_cache_ttl_stop = true;
            else if (std::strcmp(v, "false") == 0) c->prefix_cache_ttl_stop = false;
            else { RAD_ERR("--prefix-cache-ttl-stop takes true or false -- got '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--prefix-cache-save"))     { if (!(v = need(i))) return RAD_E_INVAL; c->prefix_cache_save = v; }
        else if (S("--prefix-cache-save-keep")) c->prefix_cache_save_keep = true;
        else if (S("--prefix-cache-media-skip")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->prefix_cache_media_skip = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->prefix_cache_media_skip = false;
            else {
                RAD_ERR("--prefix-cache-media-skip takes true/false or on/off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--prefill-model"))         { if (!(v = need(i))) return RAD_E_INVAL; c->prefill_model = v; }
        else if (S("--handoff-pool-mib"))      { if (!num(0, INT32_MAX, &c->handoff_pool_mib)) return RAD_E_INVAL; }
        else if (S("--handoff-p2p-mib"))       { if (!num(0, INT32_MAX, &c->handoff_p2p_mib)) return RAD_E_INVAL; }
        else if (S("--handoff-min-tokens"))    { if (!num(1, INT32_MAX, &c->handoff_min_tokens)) return RAD_E_INVAL; }
        else if (S("--handoff-mixed-quant"))   c->handoff_mixed_quant = true;
        else if (S("--lora")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* eq = std::strchr(v, '=');
            if (!eq || eq == v || !eq[1]) {
                RAD_ERR("--lora wants NAME=PATH, got '%s'", v);
                return RAD_E_INVAL;
            }
            c->lora.adapters.emplace_back(std::string(v, eq), std::string(eq + 1));
        }
        else if (S("--lora-dir"))              { if (!(v = need(i))) return RAD_E_INVAL; c->lora.dir = v; }
        else if (S("--max-loras"))             { if (!num(0, 64, &c->lora.max_loras)) return RAD_E_INVAL; }
        else if (S("--max-lora-rank"))         { if (!num(1, 512, &c->lora.max_rank)) return RAD_E_INVAL; }
        else if (S("--lora-merge")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const std::string m = v;
            if (m == "off") c->lora.merge = LoraConfig::kMergeOff;
            else if (m == "on") c->lora.merge = LoraConfig::kMergeOn;
            else if (m == "auto") c->lora.merge = LoraConfig::kMergeAuto;
            else { RAD_ERR("--lora-merge wants off, on or auto, got '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--edit-lora")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!server::split_lora(v, &c->lora.edit, &c->lora.edit_scale)) {
                RAD_ERR("--edit-lora wants NAME or NAME:SCALE, got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--lora-target-modules")) {
            /* Module leaf names, as PEFT's target_modules lists them: a dotted path or a pattern
             * would match no leaf and target nothing without a word. */
            if (!(v = need(i))) return RAD_E_INVAL;
            std::set<std::string> leaves;
            std::string cur;
            for (const char* q = v;; ++q) {
                if (*q == ',' || !*q) {
                    if (!cur.empty()) leaves.insert(cur);
                    cur.clear();
                    if (!*q) break;
                } else if (std::isalnum((unsigned char)*q) || *q == '_') {
                    cur += *q;
                } else if (*q != ' ') {
                    RAD_ERR("--lora-target-modules takes module leaf names (q_proj,k_proj,...); "
                            "'%s' holds '%c'", v, *q);
                    return RAD_E_INVAL;
                }
            }
            if (leaves.empty()) {
                RAD_ERR("--lora-target-modules names no module");
                return RAD_E_INVAL;
            }
            c->lora.targets.assign(leaves.begin(), leaves.end());
        }
        /* The prefix cache has no disk tier; the removed flags name their replacements. */
        else if (S("--prefix-cache-host-mib")) {
            RAD_ERR("--prefix-cache-host-mib was renamed: use --prefix-cache-mib");
            return RAD_E_INVAL;
        }
        else if (S("--prefix-cache-dir") || S("--prefix-cache-disk-mib")) {
            RAD_ERR("%s was removed: the prefix cache is kept in VRAM and host memory only "
                    "(--prefix-cache-mib), and --prefix-cache-ttl says how long", a.c_str());
            return RAD_E_INVAL;
        }
        else if (S("--placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The planner's names, checked here so a typo stops the parse rather than startup
             * after the container is opened. */
            Strategy st;
            if (strategy_parse(v, &st) < 0) {
                RAD_ERR("--placement takes all_vram, layer_offload, expert_tiered or auto, not "
                        "'%s'", v);
                return RAD_E_INVAL;
            }
            c->placement = v;
        }
        else if (S("--control-vector")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "off") && std::strcmp(v, "on") && std::strcmp(v, "disabled")) {
                RAD_ERR("--control-vector takes off, on or disabled -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->control_vector = v;
            c->control_vector_given = true;
        }
        else if (S("--control-vector-slots")) { if (!num(0, kCvecMaxSlots, &c->control_vector_slots)) return RAD_E_INVAL; }
        else if (S("--control-vector-variant")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!fleet::valid_name(v)) {
                RAD_ERR("--control-vector-variant takes a name with no ':' or whitespace -- "
                        "got '%s'", v);
                return RAD_E_INVAL;
            }
            c->control_vector_variant = v;
        }
        else if (S("--multilingual-guard")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--multilingual-guard takes a non-empty file path");
                return RAD_E_INVAL;
            }
            c->multilingual_guard = v;
        }
        else if (S("--cognitive-softshield")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--cognitive-softshield takes a non-empty file path");
                return RAD_E_INVAL;
            }
            c->cognitive_softshield = v;
        }
        else if (S("--npack-socket")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--npack-socket takes a non-empty file path");
                return RAD_E_INVAL;
            }
            c->npack_socket = v;
        }
        else if (S("--npack-ring")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--npack-ring takes a non-empty [NAME=]PATH");
                return RAD_E_INVAL;
            }
            c->npack_rings.emplace_back(v);
        }
        else if (S("--npack-rings")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string list(v);
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t comma = list.find(',', pos);
                std::string item = (comma == std::string::npos)
                                       ? list.substr(pos)
                                       : list.substr(pos, comma - pos);
                if (!item.empty()) c->npack_rings.push_back(std::move(item));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (S("--npack-default")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--npack-default takes off, auto, all, or ring names");
                return RAD_E_INVAL;
            }
            c->npack_default = v;
            c->npack_default_given = true;
        }
        else if (S("--coproc")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->coproc_enable = false;
            else if (!std::strcmp(v, "on"))  c->coproc_enable = true;
            else {
                RAD_ERR("--coproc takes off or on -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--coproc-tags")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--coproc-tags takes a comma-separated list (math,cas,text,sym)");
                return RAD_E_INVAL;
            }
            c->coproc_tags = v;
        }
        else if (S("--coproc-sym-root")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) {
                RAD_ERR("--coproc-sym-root takes a directory path");
                return RAD_E_INVAL;
            }
            c->coproc_sym_root = v;
        }
        else if (S("--coproc-workers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int("--coproc-workers", v, 1, 16, &n)) return RAD_E_INVAL;
            c->coproc_workers = (int)n;
        }
        else if (S("--loop-breaker")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "off") && std::strcmp(v, "on") && std::strcmp(v, "c1")) {
                RAD_ERR("--loop-breaker takes off, on or c1 -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->loop_breaker = v;
        }
        else if (S("--loop-breaker-c2-exit"))  c->loop_breaker_c2_exit = true;
        else if (S("--deterministic"))         c->deterministic = true;
        else if (S("--copyless-residents"))    c->copyless_residents = true;
        else if (S("--checkpoint-interval"))   { if (!num(0, INT64_MAX, &c->checkpoint_interval)) return RAD_E_INVAL; }
        else if (S("--prefill-span"))          { if (!num(1, INT32_MAX, &c->prefill_span)) return RAD_E_INVAL; }
        else if (S("--prefill-span-pass")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "piece")) c->prefill_span_step = false;
            else if (!std::strcmp(v, "step"))  c->prefill_span_step = true;
            else {
                RAD_ERR("--prefill-span-pass takes piece or step, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--prefill-tail-snapshot")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->prefill_tail_snapshot = true;
            else if (!std::strcmp(v, "off")) c->prefill_tail_snapshot = false;
            else {
                RAD_ERR("--prefill-tail-snapshot takes on or off, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--msg-boundary-ckpt")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->msg_boundary_ckpt = true;
            else if (!std::strcmp(v, "off")) c->msg_boundary_ckpt = false;
            else {
                RAD_ERR("--msg-boundary-ckpt takes on or off, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--prefill-span-first")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->prefill_span_first = true;
            else if (!std::strcmp(v, "off")) c->prefill_span_first = false;
            else {
                RAD_ERR("--prefill-span-first takes on or off, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--prefill-span-min")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->prefill_span_min = -1;
            else if (!parse_int(a.c_str(), v, 0, INT64_MAX, &c->prefill_span_min)) return RAD_E_INVAL;
        }
        else if (S("--checkpoint-slots")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) {
                c->checkpoint_slots = -1;
            } else if (!*v || std::strspn(v, "0123456789") != std::strlen(v)) {
                RAD_ERR("--checkpoint-slots takes auto or a whole number, not '%s'", v);
                return RAD_E_INVAL;
            } else if (!parse_int(a.c_str(), v, 0, INT64_MAX, &c->checkpoint_slots)) {
                return RAD_E_INVAL;
            }
        }
        else if (S("--checkpoint-dtype")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "f32") && std::strcmp(v, "bf16") && std::strcmp(v, "f16")) {
                RAD_ERR("--checkpoint-dtype takes f32, bf16 or f16, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->checkpoint_dtype = v;
        }
        else if (S("--checkpoint-dir"))        { if (!(v = need(i))) return RAD_E_INVAL; c->checkpoint_dir = v; }
        else if (S("--checkpoint-io")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "direct") && std::strcmp(v, "buffered")) {
                RAD_ERR("--checkpoint-io takes direct or buffered, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->checkpoint_io = v;
        }
        else if (S("--checkpoint-staging-slots")) { if (!num(2, 32, &c->checkpoint_staging_slots)) return RAD_E_INVAL; }
        else if (S("--no-prefix-cache"))       c->prefix_cache = false;
#ifdef RAD_OMNI_ONLY
        else if (S("--checkpoint-draft-window")) {
            bool on = true;
            if (i + 1 < argc && argv[i + 1] && argv[i + 1][0] != '-') {
                v = argv[++i];
                std::string lo = v;
                for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
                if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  on = true;
                else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") on = false;
                else {
                    RAD_ERR("--checkpoint-draft-window takes true/false or on/off -- got '%s'", v);
                    return RAD_E_INVAL;
                }
            }
            c->checkpoint_draft_window = on;
        }
        else if (S("--no-checkpoint-draft-window")) {
            c->checkpoint_draft_window = false;
        }
#else
        else if (S("--checkpoint-draft-window")) c->checkpoint_draft_window = true;
#endif
        else if (S("--prefix-resume")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "exact"))        c->prefix_exact = true;
            else if (!std::strcmp(v, "nearest")) c->prefix_exact = false;
            else {
                RAD_ERR("--prefix-resume '%s' is not one of exact, nearest", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--checkpoint-policy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* Validated, so an unknown name does not silently fall back to the default. */
            if (std::strcmp(v, "geometric-backoff") && std::strcmp(v, "tip-only") &&
                std::strcmp(v, "keep-all")) {
                RAD_ERR("--checkpoint-policy '%s' is not one of geometric-backoff, tip-only, "
                        "keep-all", v);
                return RAD_E_INVAL;
            }
            c->checkpoint_policy = v;
        }
        else if (S("--num-speculative-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
#ifdef RAD_OMNI_ONLY
            if (draft_depth_numeric_set) {
                RAD_ERR("--num-speculative-tokens conflicts with numeric --draft-depth %d; give one",
                        c->n_spec);
                return RAD_E_INVAL;
            }
#endif
            /* "auto" is -1, resolved once the container is open from the architecture plugin
             * (rad_arch_probe): a serial head's measured operating point, or a block drafter's
             * trained block length. Any negative depth means auto downstream, so only the word
             * is accepted. */
            int64_t n = -1;
            if (std::strcmp(v, "auto") && !parse_int(a.c_str(), v, 0, INT32_MAX, &n))
                return RAD_E_INVAL;
            c->n_spec = (int)n;
        }
        else if (S("--spec-ngram"))            { if (!num(0, 64, &c->spec_ngram)) return RAD_E_INVAL; }
        else if (S("--spec-ngram-min"))        { if (!num(1, 15, &c->spec_ngram_min)) return RAD_E_INVAL; }
        else if (S("--spec-ngram-max"))        { if (!num(1, 15, &c->spec_ngram_max)) return RAD_E_INVAL; }
        else if (S("--draft-window")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "fixed"))    c->draft_window = DraftWindow::Fixed;
            else if (!std::strcmp(v, "adaptive")) c->draft_window = DraftWindow::Adaptive;
            else {
                RAD_ERR("--draft-window takes fixed or adaptive, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-short-from")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->draft_short_from = -1;
            else if (!parse_int(a.c_str(), v, 0, INT32_MAX, &c->draft_short_from)) return RAD_E_INVAL;
        }
        else if (S("--draft-min-accept")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0;
            if (!parse_num(a.c_str(), v, &d)) return RAD_E_INVAL;
            if (!(d >= 0.0 && d <= 16.0)) {
                RAD_ERR("--draft-min-accept must be in [0, 16] tokens per verify step, not '%s'", v);
                return RAD_E_INVAL;
            }
            /* A verify yields at least the one token a plain step does, so a threshold at or below
             * 1 never stops a sequence: refused rather than accepted as a gate that never acts. */
            if (d > 0.0 && d <= 1.0) {
                RAD_ERR("--draft-min-accept %s never gates: a verify yields at least 1 token; give "
                        "0 (off) or a value above 1", v);
                return RAD_E_INVAL;
            }
            c->draft_min_accept = d;
        }
        else if (S("--draft-max-lanes")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!parse_int(a.c_str(), v, 0, INT32_MAX, &c->draft_max_lanes)) return RAD_E_INVAL;
        }
        else if (S("--draft-depth0") || S("--draft-hybrid") || S("--dspark-walk")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            bool* to = S("--draft-depth0") ? &c->draft_depth0 : S("--draft-hybrid") ? &c->draft_hybrid
                                                                                  : &c->dspark_walk;
            if      (!std::strcmp(v, "off")) *to = false;
            else if (!std::strcmp(v, "on"))  *to = true;
            else {
                RAD_ERR("%s takes off or on, not '%s'", a.c_str(), v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-probe"))           { if (!num(2, 4096, &c->draft_probe)) return RAD_E_INVAL; }
        else if (S("--draft-probe-backoff"))   { if (!num(0, 8, &c->draft_probe_backoff)) return RAD_E_INVAL; }
        else if (S("--draft-hybrid-match"))    { if (!num(1, 256, &c->draft_hybrid_match)) return RAD_E_INVAL; }
        else if (S("--draft-coupling")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->draft_coupling = false;
            else if (!std::strcmp(v, "on"))  c->draft_coupling = true;
            else {
                RAD_ERR("--draft-coupling takes off or on, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-verify")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "token") || !std::strcmp(v, "rowwise")) {
                c->draft_verify_block = false;
                c->draft_verify_traversal = false;
            }
            else if (!std::strcmp(v, "block"))     { c->draft_verify_block = true;  c->draft_verify_traversal = false; }
            else if (!std::strcmp(v, "traversal")) { c->draft_verify_block = false; c->draft_verify_traversal = true; }
            else {
                RAD_ERR("--draft-verify takes token (rowwise), block or traversal, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-depth")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "fixed") || !std::strcmp(v, "adaptive")) {
                c->draft_depth_adaptive = (!std::strcmp(v, "adaptive"));
#ifdef RAD_OMNI_ONLY
                if (draft_depth_numeric_set) {
                    c->n_spec = draft_depth_saved_n_spec;
                    c->given.erase("--num-speculative-tokens");
                    draft_depth_numeric_set = false;
                }
#endif
            } else {
#ifdef RAD_OMNI_ONLY
                /* OMNI-ONLY — DO NOT UPSTREAM: accept explicit numeric --draft-depth N (0..64)
                 * as a fixed-depth lock (disables adaptive depth and sets num-speculative-tokens). */
                char* end = nullptr;
                const long long dn = (*v >= '0' && *v <= '9') ? std::strtoll(v, &end, 10) : -1;
                if (end && end != v && *end == '\0' && dn >= 0 && dn <= 64) {
                    if (c->given.count("--num-speculative-tokens") && !draft_depth_numeric_set) {
                        RAD_ERR("--draft-depth %lld conflicts with explicit --num-speculative-tokens; "
                                "give one", dn);
                        return RAD_E_INVAL;
                    }
                    if (!draft_depth_numeric_set) draft_depth_saved_n_spec = c->n_spec;
                    draft_depth_numeric_set = true;
                    c->draft_depth_adaptive = false;
                    c->n_spec = (int)dn;
                    c->given["--num-speculative-tokens"] = "command line (via --draft-depth)";
                } else {
                    RAD_ERR("--draft-depth takes fixed, adaptive, or an integer in 0..64, not '%s'", v);
                    return RAD_E_INVAL;
                }
#else
                RAD_ERR("--draft-depth takes fixed or adaptive, not '%s'", v);
                return RAD_E_INVAL;
#endif
            }
        }
        else if (S("--draft-depth-max"))       { if (!num(0, 16, &c->draft_depth_max)) return RAD_E_INVAL; }
        else if (S("--draft-depth-min"))       { if (!num(1, 16, &c->draft_depth_min)) return RAD_E_INVAL; }
        else if (S("--draft-depth-lag"))       { if (!num(0, 1, &c->draft_depth_lag)) return RAD_E_INVAL; }
        else if (S("--draft-depth-stop")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0;
            if (!parse_num(a.c_str(), v, &d)) return RAD_E_INVAL;
            if (!(d >= 0.0 && d <= 1.0)) {
                RAD_ERR("--draft-depth-stop must be a probability in [0, 1], not '%s'", v);
                return RAD_E_INVAL;
            }
            c->draft_depth_stop = d;
        }
        else if (S("--draft-depth-stat")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "top"))  c->draft_depth_stat = 0;
            else if (!std::strcmp(v, "path")) c->draft_depth_stat = 1;
            else {
                RAD_ERR("--draft-depth-stat takes top or path, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-depth-load") || S("--draft-depth-load-late")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            bool b = false;
            if      (!std::strcmp(v, "off")) b = false;
            else if (!std::strcmp(v, "on"))  b = true;
            else { RAD_ERR("%s takes off or on, not '%s'", a.c_str(), v); return RAD_E_INVAL; }
            (S("--draft-depth-load") ? c->draft_depth_load : c->draft_depth_load_late) = b;
        }
        else if (S("--draft-depth-load-from")) { if (!num(1, 64, &c->draft_depth_load_from)) return RAD_E_INVAL; }
        else if (S("--draft-depth-load-min"))  { if (!num(1, 16, &c->draft_depth_load_min)) return RAD_E_INVAL; }
        else if (S("--draft-depth-load-calib")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "online")) c->draft_depth_load_online = true;
            else if (!std::strcmp(v, "static")) c->draft_depth_load_online = false;
            else {
                RAD_ERR("--draft-depth-load-calib takes online or static, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-depth-load-tok-ms") || S("--draft-depth-load-row-ms") ||
                 S("--draft-depth-load-round-ms") || S("--draft-depth-load-jump-ms")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const bool jump = S("--draft-depth-load-jump-ms");
            double probe[DraftDepthCfg::kLoadSeqs];
            const int cap = jump ? (int)DraftDepthCfg::kJumps : (int)DraftDepthCfg::kLoadSeqs;
            /* a price may be zero (a tile that costs nothing); a rate may not */
            if (*v && draft_depth_parse_list(v, probe, cap, jump ? 0.0 : 1e-6, 1000.0) < 1) {
                RAD_ERR("%s takes 1..%d comma-separated %s numbers, not '%s'", a.c_str(), cap,
                        jump ? "non-negative" : "positive", v);
                return RAD_E_INVAL;
            }
            (S("--draft-depth-load-tok-ms") ? c->draft_depth_load_tok_ms
             : S("--draft-depth-load-row-ms") ? c->draft_depth_load_row_ms
             : S("--draft-depth-load-round-ms") ? c->draft_depth_load_round_ms
             : c->draft_depth_load_jump_ms) = v;
        }
        else if (S("--draft-suffix")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->draft_suffix = false;
            else if (!std::strcmp(v, "on"))  c->draft_suffix = true;
            else {
                RAD_ERR("--draft-suffix takes off or on, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-suffix-min-match")) { if (!num(1, 12, &c->draft_suffix_min_match)) return RAD_E_INVAL; }
        else if (S("--draft-suffix-max"))       { if (!num(1, 32, &c->draft_suffix_max)) return RAD_E_INVAL; }
        else if (S("--draft-suffix-min-score")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            char* end = nullptr;
            const double d = std::strtod(v, &end);
            if (end == v || *end || !(d >= 0.0 && d <= 1.0)) {
                RAD_ERR("--draft-suffix-min-score takes a number in [0, 1], not '%s'", v);
                return RAD_E_INVAL;
            }
            c->draft_suffix_min_score = (float)d;
        }
        else if (S("--spec-verify-budget")) { if (!num(0, 4096, &c->spec_verify_budget)) return RAD_E_INVAL; }
        else if (S("--spec-online-estimator")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->spec_online_estimator = false;
            else if (!std::strcmp(v, "on"))  c->spec_online_estimator = true;
            else {
                RAD_ERR("--spec-online-estimator takes off or on, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--grammar-jump-forward")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->grammar_jump_forward = false;
            else if (!std::strcmp(v, "on"))  c->grammar_jump_forward = true;
            else {
                RAD_ERR("--grammar-jump-forward takes off or on, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--grammar-jump-max")) { if (!num(1, 31, &c->grammar_jump_max)) return RAD_E_INVAL; }
        else if (S("--draft-model")) {
            /* Refused, not ignored: separate draft models are not supported (spec §10), and the
             * drafter comes from the container (rad-convert --draft-model merges one in; an MTP
             * head inside the checkpoint needs no flag). Kept so vLLM users get a message saying
             * so. */
            if (!(v = need(i))) return RAD_E_INVAL;
            RAD_ERR("--draft-model is not implemented. This engine loads its drafter from the "
                    "model container, not from a second one: merge it at conversion time with "
                    "`rad-convert --draft-model DIR` and pass the container to --model. "
                    "An MTP head that ships inside the target checkpoint needs neither flag.");
            return RAD_E_INVAL;
        }
        else if (S("--host"))                  { if (!(v = need(i))) return RAD_E_INVAL; c->host = v; }
        else if (S("--port"))                  { if (!num(0, 65535, &c->port)) return RAD_E_INVAL; }
        else if (S("--api-key")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* An empty key is no key: --api-key "" or --api-key "$UNSET_VAR" must not start a
             * server that looks guarded and answers everything keyless. */
            if (!*v) { RAD_ERR("--api-key takes a non-empty key; an empty value guards nothing");
                       return RAD_E_INVAL; }
            c->api_key = v;
        }
        else if (S("--api-key-env")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--api-key-env takes the name of an environment variable");
                       return RAD_E_INVAL; }
            if (dry_run) {
                c->api_key_env = v;
            } else {
                const char* k = std::getenv(v);
                /* The empty --api-key refusal's sibling: a unit or compose file whose variable was
                 * never set must not start a server that looks guarded and answers everything
                 * keyless. The name is recorded so the config report can say where the key came
                 * from without showing it. */
                if (!k || !*k) {
                    RAD_ERR("--api-key-env: %s is unset or empty; refusing to serve keyless under a "
                            "guarded-looking command line", v);
                    return RAD_E_INVAL;
                }
                c->api_key = k;
                c->api_key_env = v;
            }
        }
        else if (S("--allow-host")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--allow-host takes a non-empty name"); return RAD_E_INVAL; }
            c->allow_hosts.emplace_back(v);
        }
        else if (S("--trusted-proxy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!server::cidr_valid(v)) {
                RAD_ERR("--trusted-proxy takes a numeric network with a prefix length, like "
                        "127.0.0.0/8 or ::1/128 (no brackets, no bare address), got '%s'", v);
                return RAD_E_INVAL;
            }
            c->trusted_proxies.emplace_back(v);
        }
        else if (S("--dashboard-readonly-remote")) c->dashboard_readonly_remote = true;
        else if (S("--served-model-name")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--served-model-name takes a non-empty name"); return RAD_E_INVAL; }
            c->served_model_name = v;
        }
        else if (S("--image-gen-max-pixels")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 256, INT64_MAX, &c->image_gen_max_pixels))
                return RAD_E_INVAL;
        }
        else if (S("--image-gen-max-refs")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 1, INT64_MAX, &c->image_gen_max_refs))
                return RAD_E_INVAL;
        }
        else if (S("--mm-max-patches")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->mm_max_patches = -1;
            else if (!parse_int(a.c_str(), v, 0, INT64_MAX, &c->mm_max_patches)) return RAD_E_INVAL;
        }
        else if (S("--mm-encoder-cache-mib")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 0, 1LL << 20, &c->mm_encoder_cache_mib))
                return RAD_E_INVAL;
        }
        else if (S("--mm-max-encoder-items-per-step")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 0, INT64_MAX, &c->mm_max_encoder_items_per_step))
                return RAD_E_INVAL;
        }
        else if (S("--mm-max-encoder-tokens-per-step")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 0, INT64_MAX, &c->mm_max_encoder_tokens_per_step))
                return RAD_E_INVAL;
        }
        else if (S("--reasoning-effort"))      { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->reasoning_effort = v; }
        else if (S("--reasoning-effort-map"))  {
            if (!(v = need(i))) return RAD_E_INVAL;
            const std::string all = v;
            size_t at = 0;
            while (at <= all.size()) {
                const size_t end = std::min(all.find(',', at), all.size());
                const std::string pair = all.substr(at, end - at);
                const size_t eq = pair.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 == pair.size() ||
                    pair.find('=', eq + 1) != std::string::npos) {
                    RAD_ERR("--reasoning-effort-map takes FROM=TO pairs separated by commas, "
                            "not '%s'", pair.c_str());
                    return RAD_E_INVAL;
                }
                c->reasoning_effort_map[pair.substr(0, eq)] = pair.substr(eq + 1);
                at = end + 1;
            }
        }
        else if (S("--reasoning-effort-budgets")) {
            if (!(v = need(i)) || !parse_reasoning_effort_budgets(v, c)) return RAD_E_INVAL;
        }
        else if (S("--thinking-token-budget")) { if (!num(0, INT32_MAX, &c->thinking_token_budget)) return RAD_E_INVAL; }
        else if (S("--generation-config"))     { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->generation_config = v; }
        else if (S("--override-chat-template")) { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->override_chat_template = v; }
        else if (S("--voice-dir"))              { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->voice_dir = v; }
        /* The range check refuses negatives, which these fields use for "not set". */
        else if (S("--temp") || S("--top-p") || S("--min-p")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* field = S("--temp") ? "temperature" : S("--top-p") ? "top_p" : "min_p";
            double d = 0;
            if (!sampler_num(a.c_str(), field, v, &d)) return RAD_E_INVAL;
            (S("--temp") ? c->sample_temp : S("--top-p") ? c->sample_top_p : c->sample_min_p) = (float)d;
        }
        else if (S("--top-k"))                 { if (!(v = need(i))) return RAD_E_INVAL;
                                                 if (!sampler_int("--top-k", "top_k", v, &c->sample_top_k))
                                                     return RAD_E_INVAL; }
        else if (S("--typical-p") || S("--presence-penalty") || S("--frequency-penalty") ||
                 S("--repetition-penalty") || S("--dry-multiplier") || S("--dry-base") ||
                 S("--xtc-probability") || S("--xtc-threshold")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            struct F { const char* flag; const char* field; std::optional<float> Config::* m; };
            static const F kF[] = {
                { "--typical-p",          "typical_p",          &Config::sample_typical_p },
                { "--presence-penalty",   "presence_penalty",   &Config::sample_pres_penalty },
                { "--frequency-penalty",  "frequency_penalty",  &Config::sample_freq_penalty },
                { "--repetition-penalty", "repetition_penalty", &Config::sample_rep_penalty },
                { "--dry-multiplier",     "dry_multiplier",     &Config::sample_dry_multiplier },
                { "--dry-base",           "dry_base",           &Config::sample_dry_base },
                { "--xtc-probability",    "xtc_probability",    &Config::sample_xtc_probability },
                { "--xtc-threshold",      "xtc_threshold",      &Config::sample_xtc_threshold },
            };
            for (const F& f : kF) {
                if (!S(f.flag)) continue;
                double d = 0;
                if (!sampler_num(f.flag, f.field, v, &d)) return RAD_E_INVAL;
                c->*f.m = (float)d;
            }
        }
        else if (S("--repeat-last-n") || S("--dry-allowed-length") || S("--dry-penalty-last-n")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* field = S("--repeat-last-n") ? "repeat_last_n"
                              : S("--dry-allowed-length") ? "dry_allowed_length"
                                                          : "dry_penalty_last_n";
            int n = 0;
            if (!sampler_int(a.c_str(), field, v, &n)) return RAD_E_INVAL;
            /* A DRY request with an allowed length below 1 is refused at admission, so such a
             * default would refuse every request that turns DRY on without stating one. */
            if (S("--dry-allowed-length") && n < 1) {
                RAD_ERR("--dry-allowed-length must be >= 1, not %d", n);
                return RAD_E_INVAL;
            }
            (S("--repeat-last-n") ? c->sample_penalty_last_n
             : S("--dry-allowed-length") ? c->sample_dry_allowed_length
                                         : c->sample_dry_penalty_last_n) = n;
        }
        else if (S("--dry-sequence-breakers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            bool over = false, deep = false;
            const Json j = Json::parse_container(v, &over, &deep);
            bool strings = !over && !deep && j.is_array();
            if (strings) for (const auto& e : j) strings = strings && e.is_string();
            if (!strings) {
                RAD_ERR("--dry-sequence-breakers takes a JSON array of strings, such as "
                        "'[\"\\n\", \":\"]', not '%s'", v);
                return RAD_E_INVAL;
            }
            /* The sampler refuses more (sample/host_ref.h), so the default must not exceed it. */
            if (j.size() > kDryMaxBreakers) {
                RAD_ERR("--dry-sequence-breakers holds %zu strings; the sampler takes at most %zu",
                        j.size(), kDryMaxBreakers);
                return RAD_E_INVAL;
            }
            c->sample_dry_seq_breakers = j.get<std::vector<std::string>>();
        }
        else if (S("--default-max-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->default_max_tokens = 0;
            else if (!parse_int(a.c_str(), v, 1, INT32_MAX, &c->default_max_tokens)) {
                RAD_ERR("--default-max-tokens takes a token count >= 1, or auto");
                return RAD_E_INVAL;
            }
        }
        else if (S("--max-tokens-cap"))        { if (!num(0, INT32_MAX, &c->max_tokens_cap)) return RAD_E_INVAL; }
        else if (S("--max-n"))                 { if (!num(1, INT32_MAX, &c->max_n)) return RAD_E_INVAL; }
        else if (S("--max-queued-requests"))   { if (!num(1, INT32_MAX, &c->max_queued_requests)) return RAD_E_INVAL; }
        else if (S("--max-stop-strings"))      { if (!num(1, INT32_MAX, &c->max_stop_strings)) return RAD_E_INVAL; }
        else if (S("--max-stop-bytes"))        { if (!num(1, INT32_MAX, &c->max_stop_bytes)) return RAD_E_INVAL; }
        else if (S("--chat-template-kwargs"))  { if (!(v = need(i)) ||
                                                     !parse_template_kwargs(v, &c->chat_template_kwargs, dry_run))
                                                     return RAD_E_INVAL; }
        else if (S("--reasoning-format")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The reply reader only distinguishes lifting reasoning out of content or not. */
            if (std::strcmp(v, "auto") && std::strcmp(v, "none")) {
                RAD_ERR("--reasoning-format takes auto or none, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->reasoning_format = v;
        }
        else if (S("--http-threads") || S("--read-timeout") || S("--write-timeout") ||
                 S("--keep-alive-timeout") || S("--retry-after")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The transport keeps at least four workers (server/http.cpp), so fewer is refused. */
            const int64_t lo = S("--http-threads") ? 4 : S("--retry-after") ? 0 : 1;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, lo, INT32_MAX, &n)) return RAD_E_INVAL;
            (S("--http-threads")    ? c->http_threads
             : S("--read-timeout")  ? c->http_read_timeout_s
             : S("--write-timeout") ? c->http_write_timeout_s
             : S("--retry-after")   ? c->retry_after_s
                                    : c->http_keep_alive_timeout_s) = (int)n;
        }
        else if (S("--max-body-mib"))          { if (!num(1, (int64_t)1 << 20, &c->http_max_body_mib)) return RAD_E_INVAL; }
        else if (S("--no-cors"))               c->cors = false;
        else if (S("--strict-api"))            c->strict_api = true;
        else if (S("--image-min-pixels") || S("--image-max-pixels") || S("--video-min-pixels") ||
                 S("--video-max-pixels") || S("--max-source-pixels")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 1, INT64_MAX, &n)) return RAD_E_INVAL;
            (S("--image-min-pixels")   ? c->image_min_pixels
             : S("--image-max-pixels") ? c->image_max_pixels
             : S("--video-min-pixels") ? c->video_min_pixels
             : S("--video-max-pixels") ? c->video_max_pixels
                                       : c->max_source_pixels) = n;
        }
        else if (S("--video-fps")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0;
            if (!parse_num(a.c_str(), v, &d)) return RAD_E_INVAL;
            if (!(d > 0.0)) { RAD_ERR("--video-fps must be > 0, not '%s'", v); return RAD_E_INVAL; }
            c->video_fps = d;
        }
        else if (S("--image-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 1, INT32_MAX, &n)) return RAD_E_INVAL;
            c->image_tokens = (int32_t)n;
        }
        else if (S("--documents"))             c->documents = true;
        else if (S("--document-layers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "both") && std::strcmp(v, "image") && std::strcmp(v, "text")) {
                RAD_ERR("--document-layers takes both, image or text, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->document_layers = v;
        }
        else if (S("--document-text-order")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "layout") && std::strcmp(v, "stream")) {
                RAD_ERR("--document-text-order takes layout or stream, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->document_text_order = v;
        }
        else if (S("--document-max-pages"))    { if (!num(1, 100000, &c->document_max_pages)) return RAD_E_INVAL; }
        else if (S("--document-max-mib"))      { if (!num(1, (int64_t)1 << 20, &c->document_max_mib)) return RAD_E_INVAL; }
        else if (S("--document-page-tokens")) {
            int64_t n = 0;
            if (!num(64, 65536, &n)) return RAD_E_INVAL;
            c->document_page_tokens = (int32_t)n;
        }
        else if (S("--document-timeout")) {
            int64_t n = 0;
            if (!num(1, 3600, &n)) return RAD_E_INVAL;
            c->document_timeout_s = (int32_t)n;
        }
        else if (S("--document-cache-mib"))    { if (!num(0, (int64_t)1 << 20, &c->document_cache_mib)) return RAD_E_INVAL; }
        else if (S("--video-min-frames") || S("--video-max-frames") || S("--video-max-frame-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, S("--video-max-frame-tokens") ? 0 : 1, INT32_MAX, &n))
                return RAD_E_INVAL;
            (S("--video-min-frames")   ? c->video_min_frames
             : S("--video-max-frames") ? c->video_max_frames
                                       : c->video_max_frame_tokens) = (int32_t)n;
        }
        else if (S("--kld-record"))            { if (!(v = need(i))) return RAD_E_INVAL; c->kld_record = v; }
        else if (S("--kld-ref"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kld_ref = v; }
        else if (S("--kld-corpus"))            { if (!(v = need(i))) return RAD_E_INVAL; c->kld_corpus = v; }
        else if (S("--kld-top"))               { if (!num(0, kKldTopMax, &c->kld_top)) return RAD_E_INVAL; }
        else if (S("--calib-corpus"))          { if (!(v = need(i))) return RAD_E_INVAL; c->calib_corpus = v; }
        else if (S("--calib-dir"))             { if (!(v = need(i))) return RAD_E_INVAL; c->calib_dir = v; }
        else if (S("--calib-layers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int lo = -1, hi = -1, used = 0;
            if (std::sscanf(v, "%d:%d%n", &lo, &hi, &used) != 2 || v[used] != '\0' || lo < 0 || hi <= lo) {
                RAD_ERR("--calib-layers takes LO:HI with 0 <= LO < HI, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->calib_layer_lo = lo;
            c->calib_layer_hi = hi;
        }
        else if (S("--kld-out"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kld_out = v; }
        else if (S("--kld-progress"))          { if (!(v = need(i))) return RAD_E_INVAL; c->kld_progress = v; }
        else if (S("--diagnose"))              { if (!(v = need(i))) return RAD_E_INVAL; c->diagnose = v; }
        else if (S("--diagnose-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 2, 1 << 20, &n)) return RAD_E_INVAL;
            c->diagnose_tokens = (int)n;
        }
        else if (S("--diagnose-runs")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 1, 100, &n)) return RAD_E_INVAL;
            c->diagnose_runs = (int)n;
        }
        else if (S("--diagnose-concurrency")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!parse_int_list(a.c_str(), v, 1, 4096, &c->diagnose_concurrency)) return RAD_E_INVAL;
        }
        else if (S("--diagnose-prefill")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!parse_int_list(a.c_str(), v, 16, 1 << 24, &c->diagnose_prefill)) return RAD_E_INVAL;
        }
        else if (S("--diagnose-corpus"))       { if (!(v = need(i))) return RAD_E_INVAL; c->diagnose_corpus = v; }
        else if (S("--diagnose-baseline"))     { if (!(v = need(i))) return RAD_E_INVAL; c->diagnose_baseline = v; }
        else if (S("--autodiagnose"))          c->autodiagnose = true;
        else if (S("--kld-lora"))              { if (!(v = need(i))) return RAD_E_INVAL; c->kld_lora = v; }
        else if (S("--kld-lora-sources"))      { if (!(v = need(i))) return RAD_E_INVAL; c->kld_lora_sources = v; }
        else if (S("--debug-graph"))           { c->debug_graph = true; c->debug_selection = true; }
        else if (S("--debug-selection"))       c->debug_selection = true;
        else if (S("--debug-placement"))       c->debug_placement = true;
        else if (S("--debug-draft-oracle"))    { if (!(v = need(i))) return RAD_E_INVAL; c->debug_draft_oracle = v; }
        else if (S("--debug-accept-reference-kernels")) c->accept_reference_kernels = true;
        else if (S("--proceed-with-incompatible-configuration")) c->proceed_incompatible = true;
        else if (S("--profile-ops"))           c->profile_ops = true;
        else if (S("--expert-stats"))          { if (!(v = need(i))) return RAD_E_INVAL; c->expert_stats = v; }
        else if (S("--expert-split"))          { if (!(v = need(i))) return RAD_E_INVAL; c->expert_split = v; }
        else if (S("--per-card-budget"))       {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") != 0 && std::strcmp(v, "off") != 0) {
                RAD_ERR("--per-card-budget: '%s' is not on or off", v);
                return RAD_E_INVAL;
            }
            c->per_card_budget = v;
        }
        else if (S("--weight-sidecar"))        { if (!(v = need(i))) return RAD_E_INVAL; c->weight_sidecar = v; }
        else if (S("--expert-profile"))        { if (!(v = need(i))) return RAD_E_INVAL; c->expert_profile = v; }
        else if (S("--expert-pin-top"))        {
            if (!(v = need(i))) return RAD_E_INVAL;
            char* e = nullptr;
            const double d = strtod(v, &e);
            if (e == v || *e != '\0' || d < 0.0 || d > 1.0) {
                RAD_ERR("--expert-pin-top: '%s' is not a fraction in [0, 1]", v);
                return RAD_E_INVAL;
            }
            c->expert_pin_top = (float)d;
        }
        else if (S("--expert-residency-save")) { if (!(v = need(i))) return RAD_E_INVAL; c->expert_residency_save = v; }
        else if (S("--draft-expert-placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "auto") != 0 && std::strcmp(v, "host") != 0) {
                RAD_ERR("--draft-expert-placement: '%s' is not auto or host", v);
                return RAD_E_INVAL;
            }
            c->draft_expert_placement = v;
            c->draft_expert_placement_given = true;
        }
        else if (S("--live"))                  c->live_view = true;
#ifdef RAD_OMNI_ONLY
        else if (S("--omni-defaults")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->omni_defaults = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->omni_defaults = false;
            else {
                RAD_ERR("--omni-defaults takes true/false or on/off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--no-omni-defaults")) {
            c->omni_defaults = false;
        }
        else if (S("--defer-think-grammar")) {
            bool on = true;
            if (i + 1 < argc && argv[i + 1] && argv[i + 1][0] != '-') {
                v = argv[++i];
                std::string lo = v;
                for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
                if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  on = true;
                else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") on = false;
                else {
                    RAD_ERR("--defer-think-grammar takes true/false or on/off -- got '%s'", v);
                    return RAD_E_INVAL;
                }
            }
            c->defer_think_grammar = on;
        }
        else if (S("--no-defer-think-grammar")) {
            c->defer_think_grammar = false;
        }
        else if (S("--hats-think-exit-diag-max")) {
            if (!num(0, 1048576, &c->hats_think_exit_diag_max)) return RAD_E_INVAL;
        }
        else if (S("--hats-think-exit-routine-max")) {
            if (!num(0, 1048576, &c->hats_think_exit_routine_max)) return RAD_E_INVAL;
        }
        else if (S("--hats-think-exit-diag-reserve")) {
            if (!num(0, 1048576, &c->hats_think_exit_diag_reserve)) return RAD_E_INVAL;
        }
        else if (S("--hats-think-exit-routine-reserve")) {
            if (!num(0, 1048576, &c->hats_think_exit_routine_reserve)) return RAD_E_INVAL;
        }
        else if (S("--hats-effort-think-cap")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->hats_effort_think_cap = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->hats_effort_think_cap = false;
            else {
                RAD_ERR("--hats-effort-think-cap takes on/off, true/false, or 1/0 -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--hats-think-loop-exit")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->hats_think_loop_exit = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->hats_think_loop_exit = false;
            else {
                RAD_ERR("--hats-think-loop-exit takes on/off, true/false, or 1/0 -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--think-loop-breaker")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->think_loop_breaker = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->think_loop_breaker = false;
            else {
                RAD_ERR("--think-loop-breaker takes on/off, true/false, or 1/0 -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--think-safety-net")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  c->think_safety_net = true;
            else if (lo == "false" || lo == "off" || lo == "0" || lo == "no") c->think_safety_net = false;
            else {
                RAD_ERR("--think-safety-net takes on/off, true/false, or 1/0 -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--think-soft-ceiling")) {
            if (!num(0, 1048576, &c->think_soft_ceiling)) return RAD_E_INVAL;
        }
        else if (S("--hats-route-sampling")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "auto")                                           c->hats_route_sampling = "auto";
            else if (lo == "on" || lo == "true" || lo == "1" || lo == "yes") c->hats_route_sampling = "on";
            else if (lo == "off" || lo == "false" || lo == "0" || lo == "no") c->hats_route_sampling = "off";
            else {
                RAD_ERR("--hats-route-sampling takes auto, on, or off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--hats-tools-neutral")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "auto")                                           c->hats_tools_neutral = "auto";
            else if (lo == "on" || lo == "true" || lo == "1" || lo == "yes") c->hats_tools_neutral = "on";
            else if (lo == "off" || lo == "false" || lo == "0" || lo == "no") c->hats_tools_neutral = "off";
            else {
                RAD_ERR("--hats-tools-neutral takes auto, on, or off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--state-edit")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->state_edit_path = v;
        }
        else if (S("--state-edit-scale")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0.0;
            if (!parse_num("--state-edit-scale", v, &d) || !std::isfinite(d) || d < 0.0 ||
                !std::isfinite(static_cast<float>(d))) {
                RAD_ERR("--state-edit-scale requires a finite non-negative float -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->state_edit_scale = static_cast<float>(d);
        }
        else if (S("--state-edit-route-gate")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "on" || lo == "true" || lo == "1" || lo == "yes") c->state_edit_route_gate = true;
            else if (lo == "off" || lo == "false" || lo == "0" || lo == "no") c->state_edit_route_gate = false;
            else {
                RAD_ERR("--state-edit-route-gate takes on or off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--state-edit-routes")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            bool has_route_tok = false;
            for (const char* p = v; *p; ++p) {
                const unsigned char ch = static_cast<unsigned char>(*p);
                if (ch != ',' && !std::isspace(ch)) { has_route_tok = true; break; }
            }
            if (!has_route_tok) {
                RAD_ERR("--state-edit-routes requires at least one non-empty route name -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->state_edit_routes = v;
        }
        else if (S("--state-edit-skip-nothink")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "on" || lo == "true" || lo == "1" || lo == "yes") c->state_edit_skip_nothink = true;
            else if (lo == "off" || lo == "false" || lo == "0" || lo == "no") c->state_edit_skip_nothink = false;
            else {
                RAD_ERR("--state-edit-skip-nothink takes on or off -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--omni-tools")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "off" || lo == "false" || lo == "0" || lo == "none") c->omni_tools_mode = "off";
            else if (lo == "auto")                                               c->omni_tools_mode = "auto";
            else if (lo == "omni_5" || lo == "omni5" || lo == "on" || lo == "true" ||
                     lo == "1" || lo == "omni_5_scoped_v3" || lo == "core5_scoped_v3")
                                                                                 c->omni_tools_mode = "omni_5";
            else if (lo == "omni_4_nolua" || lo == "omni4_nolua" || lo == "omni4")
                                                                                 c->omni_tools_mode = "omni_4_nolua";
            else {
                RAD_ERR("--omni-tools takes off, auto, omni_5, or omni_4_nolua -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--omni-kb-path")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_kb_path = v;
        }
        else if (S("--omni-skillpacks-dir")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_skillpacks_dir = v;
        }
        else if (S("--omni-no-kb")) {
            c->omni_no_kb = true;
        }
        else if (S("--omni-enable-packs")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_enable_packs = v;
        }
        else if (S("--omni-disable-packs")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_disable_packs = v;
        }
        else if (S("--omni-disable-tools")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_disable_tools = v;
        }
        else if (S("--omni-drop-prior-think")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "auto")                                             c->omni_drop_prior_think = "auto";
            else if (lo == "always" || lo == "on" || lo == "true" || lo == "1") c->omni_drop_prior_think = "always";
            else if (lo == "never" || lo == "off" || lo == "false" || lo == "0") c->omni_drop_prior_think = "never";
            else {
                RAD_ERR("--omni-drop-prior-think takes auto, always, or never -- got '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--omni-max-tool-rounds")) {
            if (!num(1, 32, &c->omni_max_tool_rounds)) return RAD_E_INVAL;
        }
        else if (S("--omni-lua-timeout-ms")) {
            if (!num(100, 30000, &c->omni_lua_timeout_ms)) return RAD_E_INVAL;
        }
        else if (S("--omni-lua-workers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::string lo = v;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if (lo == "auto" || lo == "0") {
                c->omni_lua_workers = 0;
            } else {
                char* endp = nullptr;
                const long n = std::strtol(v, &endp, 10);
                if (!endp || *endp != '\0' || n < 1 || n > 16) {
                    RAD_ERR("--omni-lua-workers takes auto or an integer in 1..16 -- got '%s'", v);
                    return RAD_E_INVAL;
                }
                c->omni_lua_workers = (int)n;
            }
        }
        else if (S("--omni-cos-cli")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->omni_cos_cli = v;
        }
#endif
        else {
            RAD_ERR("unknown option '%s'", a.c_str());
            return RAD_E_INVAL;
        }
        /* Record the option's source for the startup report (core/diag/diag.h), under the
         * table's spelling so aliases report as their option. */
        c->given[S("--gpu-headroom") ? "--gpu-headroom-mib" : a] = "command line";
    }

    /* Both variables are read as the tools read them (rad_home() and rad_hierarchy_from_env() in
     * tools/iface.cpp), so a plugin validated with rad-kbench or rad-tune serves the same way. Set
     * but empty is unset, as for RADIANCE_KERNELS: an empty home would load no plugin at all. */
    if (c->radiance_home.empty()) {
        const char* h = getenv("RADIANCE_HOME");
        const bool set = h && *h;
        c->radiance_home = set ? std::string(h) : default_radiance_home();
        if (set) c->given["--radiance-home"] = "environment (RADIANCE_HOME)";
    }
    if (c->kernel_hierarchy.empty()) {
        const char* e = getenv("RADIANCE_KERNELS");
        if (e && *e) {
            c->kernel_hierarchy = rad_split_kernel_list(e);
            c->given["--kernels"] = "environment (RADIANCE_KERNELS)";
        }
    }
    if (!c->given.count("--spec-verify-budget")) {
        const char* e = getenv("RADIANCE_SPEC_VERIFY_BUDGET");
        if (e && *e) {
            int64_t bv = 0;
            if (!parse_int("RADIANCE_SPEC_VERIFY_BUDGET", e, 0, 4096, &bv)) return RAD_E_INVAL;
            c->spec_verify_budget = (int)bv;
            c->given["--spec-verify-budget"] = "environment (RADIANCE_SPEC_VERIFY_BUDGET)";
        }
    }
    if (!c->given.count("--spec-online-estimator")) {
        const char* e = getenv("RADIANCE_SPEC_ONLINE_EST");
        if (e && *e) {
            if (!std::strcmp(e, "1") || !std::strcmp(e, "on") || !std::strcmp(e, "true")) {
                c->spec_online_estimator = true;
            } else if (!std::strcmp(e, "0") || !std::strcmp(e, "off") || !std::strcmp(e, "false")) {
                c->spec_online_estimator = false;
            } else {
                RAD_ERR("RADIANCE_SPEC_ONLINE_EST takes 0|1|off|on|false|true, not '%s'", e);
                return RAD_E_INVAL;
            }
            c->given["--spec-online-estimator"] = "environment (RADIANCE_SPEC_ONLINE_EST)";
        }
    }
    if (!c->given.count("--grammar-jump-forward")) {
        const char* e = getenv("RADIANCE_GRAMMAR_JUMP_FORWARD");
        if (e && *e) {
            if (!std::strcmp(e, "1") || !std::strcmp(e, "on") || !std::strcmp(e, "true")) {
                c->grammar_jump_forward = true;
            } else if (!std::strcmp(e, "0") || !std::strcmp(e, "off") || !std::strcmp(e, "false")) {
                c->grammar_jump_forward = false;
            } else {
                RAD_ERR("RADIANCE_GRAMMAR_JUMP_FORWARD takes 0|1|off|on|false|true, not '%s'", e);
                return RAD_E_INVAL;
            }
            c->given["--grammar-jump-forward"] = "environment (RADIANCE_GRAMMAR_JUMP_FORWARD)";
        }
    }
#ifdef RAD_OMNI_ONLY
    if (c->given.count("--omni-defaults") && c->given.count("--no-omni-defaults")) {
        RAD_ERR("give one of --omni-defaults and --no-omni-defaults, not both");
        return RAD_E_INVAL;
    }
    if (c->given.count("--defer-think-grammar") && c->given.count("--no-defer-think-grammar")) {
        RAD_ERR("give one of --defer-think-grammar and --no-defer-think-grammar, not both");
        return RAD_E_INVAL;
    }
    if (c->given.count("--checkpoint-draft-window") && c->given.count("--no-checkpoint-draft-window")) {
        RAD_ERR("give one of --checkpoint-draft-window and --no-checkpoint-draft-window, not both");
        return RAD_E_INVAL;
    }
    if (!c->given.count("--omni-defaults") && !c->given.count("--no-omni-defaults")) {
        const char* e = getenv("RADIANCE_OMNI_DEFAULTS");
        if (e && *e) {
            std::string lo = e;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "1" || lo == "on" || lo == "true" || lo == "yes")  c->omni_defaults = true;
            else if (lo == "0" || lo == "off" || lo == "false" || lo == "no") c->omni_defaults = false;
            else {
                RAD_ERR("RADIANCE_OMNI_DEFAULTS takes 0|1|off|on|false|true|no|yes, not '%s'", e);
                return RAD_E_INVAL;
            }
            c->given["--omni-defaults"] = "environment (RADIANCE_OMNI_DEFAULTS)";
        }
    }
    if (!c->given.count("--think-loop-breaker")) {
        const char* e = getenv("RADIANCE_THINK_LOOP_BREAKER");
        if (e && *e) {
            std::string lo = e;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "1" || lo == "on" || lo == "true" || lo == "yes")  c->think_loop_breaker = true;
            else if (lo == "0" || lo == "off" || lo == "false" || lo == "no") c->think_loop_breaker = false;
            else {
                RAD_ERR("RADIANCE_THINK_LOOP_BREAKER takes 0|1|off|on|false|true|no|yes, not '%s'", e);
                return RAD_E_INVAL;
            }
            c->given["--think-loop-breaker"] = "environment (RADIANCE_THINK_LOOP_BREAKER)";
        }
    }
    if (!c->given.count("--think-safety-net")) {
        const char* e = getenv("RADIANCE_THINK_SAFETY_NET");
        if (e && *e) {
            std::string lo = e;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if      (lo == "1" || lo == "on" || lo == "true" || lo == "yes")  c->think_safety_net = true;
            else if (lo == "0" || lo == "off" || lo == "false" || lo == "no") c->think_safety_net = false;
            else {
                RAD_ERR("RADIANCE_THINK_SAFETY_NET takes 0|1|off|on|false|true|no|yes, not '%s'", e);
                return RAD_E_INVAL;
            }
            c->given["--think-safety-net"] = "environment (RADIANCE_THINK_SAFETY_NET)";
        }
    }
    if (!c->given.count("--think-soft-ceiling")) {
        const char* e = getenv("RADIANCE_THINK_SOFT_CEILING");
        if (e && *e) {
            int64_t cv = 0;
            if (!parse_int("RADIANCE_THINK_SOFT_CEILING", e, 0, 1048576, &cv)) return RAD_E_INVAL;
            c->think_soft_ceiling = (int32_t)cv;
            c->given["--think-soft-ceiling"] = "environment (RADIANCE_THINK_SOFT_CEILING)";
        }
    }
#endif
    /* No built-in default, deliberately: a named library would be wrong on other cards and would
     * rank the installed one behind the reference implementation. An empty hierarchy loads every
     * library found, ordered with the reference last (core/plugin/loader.cpp). A list loads only
     * the named libraries, in its order. */
    if (c->model.empty()) {
        RAD_ERR("--model is required");
        return RAD_E_INVAL;
    }

    /* --gpu-memory-mib claims the card; --gpu-headroom-mib leaves it unclaimed. The alias
     * --gpu-headroom is recorded as --gpu-headroom-mib, so it is covered. */
    if (c->given.count("--gpu-memory-mib") && c->given.count("--gpu-headroom-mib")) {
        RAD_ERR("--gpu-memory-mib claims the card and --gpu-headroom-mib leaves it unclaimed; "
                "give one");
        return RAD_E_INVAL;
    }

    /* Prompt lookup alone: the window is its K, stated once. */
    if (c->spec_ngram_min > c->spec_ngram_max) {
        RAD_ERR("--spec-ngram-min %d is longer than --spec-ngram-max %d", c->spec_ngram_min,
                c->spec_ngram_max);
        return RAD_E_INVAL;
    }
    if (c->spec_ngram > 0) {
        if (c->given.count("--num-speculative-tokens") && c->n_spec != c->spec_ngram) {
            RAD_ERR("--spec-ngram %d sets the speculative window to %d, and "
                    "--num-speculative-tokens asks for %s; give one", c->spec_ngram,
                    c->spec_ngram, c->n_spec < 0 ? "auto" : std::to_string(c->n_spec).c_str());
            return RAD_E_INVAL;
        }
        c->n_spec = c->spec_ngram;
    }

    /* KL mode: exactly one direction, each with the inputs it reads. */
    if (!c->kld_record.empty() && !c->kld_ref.empty()) {
        RAD_ERR("--kld-record writes a reference and --kld-ref scores against one; give one");
        return RAD_E_INVAL;
    }
    if (!c->kld_record.empty() && c->kld_corpus.empty()) {
        RAD_ERR("--kld-record needs --kld-corpus: the reference is recorded over a corpus");
        return RAD_E_INVAL;
    }
    if (!c->kld_ref.empty() && !c->kld_corpus.empty()) {
        RAD_ERR("--kld-ref reads its tokens from the reference, which recorded them; drop "
                "--kld-corpus");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->calib_dir.empty()) {
        RAD_ERR("--calib-corpus records into --calib-dir; give one");
        return RAD_E_INVAL;
    }
    /* Write-on-close persistence path hygiene: reject directory paths and colliding save targets
     * (canonicalized so `./x` vs `x` and collisions with model/sidecar/profile are caught). */
    if (!c->prefix_cache_save.empty() && persist::is_directory_like_path(c->prefix_cache_save)) {
        RAD_ERR("--prefix-cache-save '%s' must be a file path, not a directory",
                c->prefix_cache_save.c_str());
        return RAD_E_INVAL;
    }
    if (!c->expert_residency_save.empty() &&
        persist::is_directory_like_path(c->expert_residency_save)) {
        RAD_ERR("--expert-residency-save '%s' must be a file path, not a directory",
                c->expert_residency_save.c_str());
        return RAD_E_INVAL;
    }
    const std::string pcs_canon = persist::canonical_target_path(c->prefix_cache_save);
    const std::string exr_canon = persist::canonical_target_path(c->expert_residency_save);
    if (!pcs_canon.empty() && pcs_canon == exr_canon) {
        RAD_ERR("--prefix-cache-save and --expert-residency-save must name distinct files (both "
                "resolve to '%s')", pcs_canon.c_str());
        return RAD_E_INVAL;
    }
    auto check_save_collision = [&](const char* flag, const std::string& canon,
                                    const char* other_flag, const std::string& other_path) {
        if (canon.empty() || other_path.empty()) return true;
        if (canon == persist::canonical_target_path(other_path)) {
            RAD_ERR("%s must not overwrite %s ('%s')", flag, other_flag, canon.c_str());
            return false;
        }
        return true;
    };
    if (!check_save_collision("--prefix-cache-save", pcs_canon, "--model", c->model) ||
        !check_save_collision("--prefix-cache-save", pcs_canon, "--weight-sidecar", c->weight_sidecar) ||
        !check_save_collision("--prefix-cache-save", pcs_canon, "--expert-profile", c->expert_profile) ||
        !check_save_collision("--expert-residency-save", exr_canon, "--model", c->model) ||
        !check_save_collision("--expert-residency-save", exr_canon, "--weight-sidecar", c->weight_sidecar) ||
        !check_save_collision("--expert-residency-save", exr_canon, "--expert-profile", c->expert_profile)) {
        return RAD_E_INVAL;
    }
    if (c->prefix_cache_save_keep && c->prefix_cache_save.empty()) {
        RAD_WARN("--prefix-cache-save-keep has no effect without --prefix-cache-save");
    }
    if (c->prefix_cache_ttl_stop && c->prefix_cache_ttl <= 0) {
        RAD_ERR("--prefix-cache-ttl-stop needs a --prefix-cache-ttl above 0: with 0 the cache "
                "never expires, so there is no last conversation to unload at");
        return RAD_E_INVAL;
    }
    if (c->prefix_cache_ttl_stop && c->prefix_cache_save.empty()) {
        RAD_ERR("--prefix-cache-ttl-stop needs --prefix-cache-save: without a file to save the "
                "cache to, unloading would lose it as an expiry does");
        return RAD_E_INVAL;
    }
    if (c->control_vector_slots > 0 && c->control_vector == "disabled") {
        if (c->control_vector_given) {
            RAD_ERR("--control-vector-slots %d with --control-vector disabled: disabled loads "
                    "nothing, so there would be no slots; say off or on, or leave the flag out",
                    c->control_vector_slots);
            return RAD_E_INVAL;
        }
        c->control_vector = "off";
    }
    if (!c->control_vector_variant.empty()) {
        if (c->control_vector == "disabled") {
            RAD_ERR("--control-vector-variant needs --control-vector off or on: with no vector "
                    "loaded, '%s' would have nothing to switch on",
                    c->control_vector_variant.c_str());
            return RAD_E_INVAL;
        }
        /* An adapter is named the same way, `base:name`, so the two must differ. */
        for (const auto& [name, dir] : c->lora.adapters)
            if (name == c->control_vector_variant) {
                RAD_ERR("--control-vector-variant '%s' is also a --lora adapter's name, so a "
                        "request naming it could mean either; rename one", name.c_str());
                return RAD_E_INVAL;
            }
    }
    if ((!c->calib_dir.empty() || c->calib_layer_hi) && !c->calib() && c->kld_record.empty()) {
        RAD_ERR("--calib-dir and --calib-layers belong to a --calib-corpus or --kld-record run");
        return RAD_E_INVAL;
    }
    if (c->calib_layer_hi && c->calib_dir.empty()) {
        RAD_ERR("--calib-layers chooses what --calib-dir records; give one");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->kld()) {
        RAD_ERR("--calib-corpus and the KL mode each replace the server; give one");
        return RAD_E_INVAL;
    }
    if (c->kld_top && c->kld_record.empty()) {
        RAD_ERR("--kld-top is how --kld-record stores a reference; --kld-ref reads the form from it");
        return RAD_E_INVAL;
    }
    if (!c->kld_out.empty() && c->kld_ref.empty()) {
        RAD_ERR("--kld-out is the --kld-ref report");
        return RAD_E_INVAL;
    }
    if (!c->kld_progress.empty() && c->kld_ref.empty()) {
        RAD_ERR("--kld-progress follows a --kld-ref run");
        return RAD_E_INVAL;
    }

    /* ONE MODE A RUN. Each replaces serving with its own driver, so two given together would have
     * to pick one silently; --debug-graph returns before either runs. */
    if (!c->diagnose_mode() && (!c->diagnose_corpus.empty() || !c->diagnose_baseline.empty())) {
        RAD_ERR("--diagnose-corpus and --diagnose-baseline belong to the --diagnose workload; give "
                "--diagnose DIR as well");
        return RAD_E_INVAL;
    }
    if (c->diagnose_mode() && (c->kld() || c->calib() || c->debug_graph || c->autodiagnose_mode())) {
        RAD_ERR("--diagnose runs its own workload; it cannot be combined with --autodiagnose, "
                "--kld-record, --kld-ref, --calib-corpus or --debug-graph");
        return RAD_E_INVAL;
    }
    if (c->autodiagnose_mode() && (c->kld() || c->calib() || c->debug_graph)) {
        RAD_ERR("--autodiagnose runs its own checks; it cannot be combined with --kld-record, "
                "--kld-ref, --calib-corpus or --debug-graph");
        return RAD_E_INVAL;
    }

    /* Runtime LoRA: the slot flags need slots, the named adapters must fit them, and KL mode's
     * adapter is one of them. */
    {
        const LoraConfig& L = c->lora;
        std::set<std::string> names;
        for (const auto& [name, path] : L.adapters)
            if (!names.insert(name).second) {
                RAD_ERR("--lora names the adapter '%s' twice", name.c_str());
                return RAD_E_INVAL;
            }
        const bool rank_given = c->given.count("--max-lora-rank") != 0;
        if (!L.enabled() && (rank_given || !L.targets.empty())) {
            RAD_ERR("%s sizes runtime LoRA slots, and there are none: give --lora or --max-loras",
                    rank_given ? "--max-lora-rank" : "--lora-target-modules");
            return RAD_E_INVAL;
        }
        if (!L.dir.empty() && !dry_run) {
            struct stat sb{};
            if (stat(L.dir.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode)) {
                RAD_ERR("--lora-dir '%s' is not a directory", L.dir.c_str());
                return RAD_E_INVAL;
            }
        }
        if (!L.edit.empty() && L.adapters.empty() && L.dir.empty()) {
            RAD_ERR("--edit-lora names an adapter, and none is served: give --lora or --lora-dir");
            return RAD_E_INVAL;
        }
        if (!L.edit.empty() && !L.adapters.empty() && L.dir.empty() && !names.count(L.edit)) {
            RAD_ERR("--edit-lora '%s' is not one of the adapters --lora names", L.edit.c_str());
            return RAD_E_INVAL;
        }
        if (!c->kld_lora.empty() && !c->kld()) {
            RAD_ERR("--kld-lora scores through an adapter in KL mode; give --kld-record or "
                    "--kld-ref");
            return RAD_E_INVAL;
        }
        if (!c->kld_lora.empty() && !names.count(c->kld_lora)) {
            RAD_ERR("--kld-lora '%s' is not one of the adapters --lora names", c->kld_lora.c_str());
            return RAD_E_INVAL;
        }
        if (!c->kld_lora_sources.empty() && c->kld_lora.empty()) {
            RAD_ERR("--kld-lora-sources picks the documents that run through --kld-lora's adapter; "
                    "give --kld-lora");
            return RAD_E_INVAL;
        }
    }

    /* --reasoning-effort is a template variable ("none" sets enable_thinking false instead,
     * unless the template takes the word), so either key in --chat-template-kwargs as well
     * would give two defaults for one setting. */
    if (!c->reasoning_effort.empty() &&
        (c->chat_template_kwargs.count("reasoning_effort") ||
         c->chat_template_kwargs.count("enable_thinking"))) {
        RAD_ERR("--reasoning-effort and a reasoning_effort or enable_thinking key in "
                "--chat-template-kwargs both set the default for thinking; give one");
        return RAD_E_INVAL;
    }
    if (c->default_max_tokens > 0 && c->max_tokens_cap > 0 &&
        c->default_max_tokens > c->max_tokens_cap) {
        RAD_ERR("--default-max-tokens %lld is above --max-tokens-cap %lld, so no request could be "
                "served at the default", (long long)c->default_max_tokens,
                (long long)c->max_tokens_cap);
        return RAD_E_INVAL;
    }
    /* A request's choices must all fit the queue, else it is always 429. The defaults always fit,
     * so this is checked only when one was given. */
    if (c->max_n > 0 || c->max_queued_requests > 0) {
        const int64_t n = c->max_n > 0 ? c->max_n : std::max<int64_t>(8, c->max_seqs);
        const int64_t q = c->max_queued_requests > 0 ? c->max_queued_requests : c->max_seqs * 8;
        if (n > q) {
            RAD_ERR("--max-n %lld is above the %lld requests the queue admits "
                    "(--max-queued-requests), so a request asking for it could never be admitted",
                    (long long)n, (long long)q);
            return RAD_E_INVAL;
        }
    }
    if (c->image_min_pixels && c->image_max_pixels && *c->image_min_pixels > *c->image_max_pixels) {
        RAD_ERR("--image-min-pixels is above --image-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_pixels && c->video_max_pixels && *c->video_min_pixels > *c->video_max_pixels) {
        RAD_ERR("--video-min-pixels is above --video-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_frames && c->video_max_frames && *c->video_min_frames > *c->video_max_frames) {
        RAD_ERR("--video-min-frames is above --video-max-frames"); return RAD_E_INVAL; }
    /* --prefill-span-pass step and --prefill-span-min shape a span, so they need one. */
    if (c->prefill_span_step && c->prefill_span <= 1) {
        RAD_ERR("--prefill-span-pass step is the routed pass of a spanned step and needs "
                "--prefill-span above 1");
        return RAD_E_INVAL;
    }
    if (c->prefill_span_min >= 0 && c->prefill_span <= 1) {
        RAD_ERR("--prefill-span-min is the shortest prompt a span is taken for and needs "
                "--prefill-span above 1");
        return RAD_E_INVAL;
    }
    /* --draft-depth adaptive reads the coupled chain's laws and chooses the chain's depth itself. */
    if (c->draft_depth_adaptive) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--draft-depth adaptive needs the coupled drafting (--draft-coupling on): the "
                    "stop rule reads the law each draft was drawn from");
            return RAD_E_INVAL;
        }
        if (c->draft_window == DraftWindow::Adaptive) {
            RAD_ERR("--draft-depth adaptive and --draft-window adaptive both choose the chain's "
                    "depth; serve one of them");
            return RAD_E_INVAL;
        }
        if (c->draft_verify_block) {
#ifdef RAD_OMNI_ONLY
            /* OMNI-ONLY — DO NOT UPSTREAM: between-step CausalDflashEwma chooses a uniform
             * d in {3, 5, 7} strictly from F_{t-1}, so exact joint Block Verification
             * (--draft-verify block) is mathematically lossless. Engine::step_state_init()
             * enforces that --draft-depth adaptive + --draft-verify block is active ONLY on
             * causal DFlash2 EWMA (and refuses it on serial/non-causal/deterministic/tree). */
            if (c->draft_depth_load) {
                RAD_ERR("--draft-depth adaptive --draft-depth-load on cannot be combined with "
                        "--draft-verify block; use --draft-verify token | traversal");
                return RAD_E_INVAL;
            }
#else
            RAD_ERR("--draft-depth adaptive is verified token by token or by traversal "
                    "(--draft-verify token | traversal), not as a fixed block");
            return RAD_E_INVAL;
#endif
        }
        if (c->draft_depth_min > 1 && c->draft_depth_max > 0 && c->draft_depth_min > c->draft_depth_max) {
            RAD_ERR("--draft-depth-min is above --draft-depth-max");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
    }
    /* --draft-depth-load weighs the adaptive chain's rounds; its late choice reads each round's
     * largest probability, the one statistic that is not the drawn token's own. */
    if (c->draft_depth_load) {
        if (!c->draft_depth_adaptive) {
            RAD_ERR("--draft-depth-load on needs --draft-depth adaptive: it decides the adaptive "
                    "chain's rounds for a step of several sequences");
            return RAD_E_INVAL;
        }
        if (c->draft_depth_stat != 0) {
            RAD_ERR("--draft-depth-load on needs --draft-depth-stat top: its tables and the late "
                    "choice of the verify's rows read each round's largest probability");
            return RAD_E_INVAL;
        }
    }
    /* --draft-verify block verifies a linear chain with the coupled drafting's states, so it
     * switches the coupling on; traversal needs it and says so rather than switching it on. */
    if (c->draft_verify_block) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--draft-verify block needs the coupled drafting (--draft-coupling on); "
                    "--draft-coupling off contradicts it");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
    }
    if (c->draft_verify_traversal && !c->draft_coupling) {
        RAD_ERR("--draft-verify traversal requires --draft-coupling on: the walk needs the draft's "
                "law Q, which only a coupled draft carries");
        return RAD_E_INVAL;
    }
    if (c->spec_online_estimator) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--spec-online-estimator on requires --draft-coupling on (q_max comes from "
                    "coupled draft states); --draft-coupling off contradicts it");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
    }
    /* --host-pool-mib is what the model pins for its weights in all; Config::host_pool_mib is a
     * rank's share of it, whichever of the two options came first. */
    if (pool_all) c->host_pool_mib /= std::max(c->tp, 1);

    return RAD_OK;
}

/* ------------------------------------------------------------------ the startup report's rows */
namespace {

std::string onoff(bool b) { return b ? "on" : "off"; }
std::string num(int64_t v) { return std::to_string(v); }
std::string or_none(const std::string& s, const char* none) { return s.empty() ? std::string(none) : s; }
std::string fnum(double v) {
    char b[48];
    snprintf(b, sizeof b, "%g", v);
    return b;
}
template <class T>
std::string opt(const std::optional<T>& v, const char* unset) {
    if (!v) return unset;
    if constexpr (std::is_floating_point_v<T>) return fnum((double)*v);
    else return std::to_string(*v);
}
std::string joined(const std::map<std::string, std::string>& m, const char* sep) {
    std::string s;
    for (const auto& [k, v] : m) s += (s.empty() ? "" : ",") + k + sep + v;
    return s.empty() ? "none" : s;
}

using Show = std::string (*)(const Config&);
struct ShowRow { const char* flag; Show show; };

/* How each option's value is shown, one entry per option of the table above. config_rows walks
 * the table, so a missing entry shows "(not shown)" and fails diag_test. Sentinels for "resolved
 * at startup" (-1, 0, empty) are shown by meaning; the engine's decisions replace them. */
const ShowRow kShow[] = {
    { "--model",              [](const Config& c) { return c.model; } },
    { "--download-dir",       [](const Config& c) { return or_none(c.download_dir, "the XDG cache (~/.cache/radiance/hf)"); } },
    { "--model-revision",     [](const Config& c) { return or_none(c.model_revision, "the repo's main branch"); } },
    { "--radiance-home",      [](const Config& c) { return c.radiance_home; } },
    { "--kernels",            [](const Config& c) {
          std::string s;
          for (const std::string& k : c.kernel_hierarchy) s += (s.empty() ? "" : ",") + k;
          return or_none(s, "every library found"); } },
    { "--tp",                 [](const Config& c) { return num(c.tp); } },
    { "--tp-wire",            [](const Config& c) { return std::string(c.tp_wire_exact ? "exact" : "wht6"); } },
    { "--tp-attn-split",      [](const Config& c) { return std::string(c.tp_attn_rows ? "rows" : "heads"); } },
    { "--weight-prefetch",    [](const Config& c) { return onoff(c.weight_prefetch); } },
    { "--tp-wire-min-kb",     [](const Config& c) { return num(c.tp_wire_min_kb); } },
    { "--shard-trunk",        [](const Config& c) { return std::string(c.shard_trunk > 0 ? "on" : c.shard_trunk < 0 ? "off" : "auto"); } },
    { "--shard-attn",         [](const Config& c) { return std::string(c.shard_attn > 0 ? "on" : c.shard_attn < 0 ? "off" : "auto"); } },
    { "--p2p",                [](const Config& c) {
          return std::string(c.p2p == RAD_P2P_ON ? "on" : c.p2p == RAD_P2P_OFF ? "off" : "auto"); } },
    { "--max-num-batched-tokens", [](const Config& c) { return num(c.max_tok); } },
    { "--busy-prefill-chunk", [](const Config& c) {
          return c.busy_prefill_chunk < 0 ? std::string("auto")
               : c.busy_prefill_chunk == 0 ? std::string("off") : num(c.busy_prefill_chunk); } },
    { "--prefill-interleave", [](const Config& c) {
          return c.prefill_interleave > 0 ? num(c.prefill_interleave)
               : c.prefill_interleave < 0 ? "auto:" + std::to_string(c.prefill_interleave_share)
                                          : std::string("off"); } },
    { "--mixed-step-target-ms", [](const Config& c) {
          return c.mixed_step_target_ms > 0 ? num(c.mixed_step_target_ms) : std::string("off"); } },
    { "--prefill-room-gate", [](const Config& c) {
          return c.prefill_room_gate ? std::string("on") : std::string("off"); } },
    { "--preempt-wait-ms",    [](const Config& c) { return num(c.preempt_wait_ms); } },
    { "--sched-policy",       [](const Config& c) {
          return c.sched_policy == Config::SchedPolicy::Throughput ? std::string("throughput")
                                                                   : std::string("latency"); } },
    { "--sched-max-wait-ms",  [](const Config& c) { return num(c.sched_max_wait_ms); } },
    { "--cache-aware-window", [](const Config& c) {
          return c.cache_aware_window > 0 ? num(c.cache_aware_window) : std::string("0 (off)"); } },
    { "--cache-aware-threshold", [](const Config& c) { return fnum(c.cache_aware_threshold); } },
    { "--cache-aware-max-skips", [](const Config& c) { return num(c.cache_aware_max_skips); } },
    { "--lpm-sibling-window", [](const Config& c) {
          return c.lpm_sibling_window > 1 ? num(c.lpm_sibling_window) : std::string("0 (off)"); } },
    { "--long-prefill-token-threshold", [](const Config& c) {
          return c.long_prefill_token_threshold > 0 ? num(c.long_prefill_token_threshold)
                                                    : std::string("0 (off)"); } },
    { "--max-num-seqs",       [](const Config& c) { return num(c.max_seqs); } },
    { "--max-ttc-seqs",       [](const Config& c) {
          return c.max_ttc_seqs > 0 ? num(c.max_ttc_seqs)
                                    : std::string("0 (auto: ") + num(c.effective_max_ttc_seqs()) + ")"; } },
    { "--ttc-default-mode",   [](const Config& c) {
          switch (c.ttc.mode) {
              case TtcMode::Auto:    return std::string("auto");
              case TtcMode::Math:    return std::string("math");
              case TtcMode::General: return std::string("general");
              case TtcMode::Patch:   return std::string("patch");
              case TtcMode::Refine:  return std::string("refine");
              default:               return std::string("off");
          } } },
    { "--ttc-max-n",          [](const Config& c) { return num(c.ttc.max_n); } },
    { "--ttc-elastic",        [](const Config& c) { return onoff(c.ttc.elastic); } },
    { "--ttc-early-cancel",   [](const Config& c) { return onoff(c.ttc.early_cancel); } },
    { "--ttc-route-n",        [](const Config& c) {
          if (c.ttc.route_n.empty()) return std::string("(from control vector / none)");
          std::string s;
          for (int n : c.ttc.route_n) {
              if (!s.empty()) s += ",";
              s += std::to_string(n);
          }
          return s; } },
    { "--ttc-route-mode",     [](const Config& c) {
          if (c.ttc.route_mode.empty()) return std::string("(from control vector / auto)");
          std::string s;
          for (TtcMode m : c.ttc.route_mode) {
              if (!s.empty()) s += ",";
              switch (m) {
                  case TtcMode::Auto:    s += "auto"; break;
                  case TtcMode::Math:    s += "math"; break;
                  case TtcMode::General: s += "general"; break;
                  case TtcMode::Patch:   s += "patch"; break;
                  case TtcMode::Refine:  s += "refine"; break;
                  default:               s += "off"; break;
              }
          }
          return s; } },
    { "--max-model-len",      [](const Config& c) {
          return c.max_ctx ? num(c.max_ctx) : std::string("0 (the model's training context)"); } },
    { "--rope-scaling",       [](const Config& c) { return or_none(c.rope_scaling, "the checkpoint's own"); } },
    { "--gpu-memory-mib",     [](const Config& c) {
          return c.gpu_memory_mib ? num(c.gpu_memory_mib) : std::string("0 (use --gpu-headroom-mib)"); } },
    { "--gpu-headroom-mib",   [](const Config& c) { return num(c.gpu_headroom_mib); } },
    { "--kv-cache-dtype",     [](const Config& c) { return c.kv_cache_dtype; } },
#ifdef RAD_OMNI_ONLY
    { "--kv-sliding-bf16",    [](const Config& c) { return c.kv_sliding_bf16 ? std::string("on") : std::string("off"); } },
    { "--kv-sink-tokens",     [](const Config& c) { return num(c.kv_sink_tokens); } },
    { "--kv-prokv",           [](const Config& c) { return c.kv_prokv ? std::string("on") : std::string("off"); } },
    { "--head-screen",        [](const Config& c) {
          return c.head_screen == HeadScreenMode::On   ? std::string("on")
               : c.head_screen == HeadScreenMode::Auto ? std::string("auto")
                                                       : std::string("off"); } },
    { "--head-screen-k",      [](const Config& c) { return num(c.head_screen_k); } },
    { "--head-screen-max-m",  [](const Config& c) { return num(c.head_screen_max_m); } },
    { "--head-screen-eval",   [](const Config& c) { return c.head_screen_eval ? std::string("on") : std::string("off"); } },
#endif
    { "--state-cache-dtype",  [](const Config& c) { return c.state_cache_dtype; } },
    { "--kv-resident",        [](const Config& c) {
          return c.kv_resident > 0 ? num(c.kv_resident) : std::string("0 (off)"); } },
    { "--kv-host-tokens",     [](const Config& c) {
          return c.kv_host_tokens > 0 ? num(c.kv_host_tokens)
                                      : std::string("0 (--max-num-seqs x --max-model-len)"); } },
    { "--host-pool-mib",      [](const Config& c) { return num(c.host_pool_mib * std::max(c.tp, 1)); } },
    { "--host-headroom-mib",  [](const Config& c) { return num(c.host_headroom_mib); } },
    { "--embedding-placement", [](const Config& c) { return std::string(table_placement_name(c.embedding_placement)); } },
    { "--ngram-placement",    [](const Config& c) {
          std::string v = table_placement_name(c.ngram_placement);
          const std::string& dir = c.ngram_share_dir.empty() ? c.ngram_disk_dir : c.ngram_share_dir;
          return dir.empty() ? v : v + "=" + dir; } },
    { "--vision-tower-placement", [](const Config& c) { return std::string(table_placement_name(c.tower_placement)); } },
    { "--weights-disk-tier",  [](const Config& c) { return onoff(c.weights_disk_tier); } },
    { "--prefix-cache-mib",   [](const Config& c) {
          return c.prefix_cache_mib ? num(c.prefix_cache_mib) : std::string("0 (off)"); } },
    { "--prefix-cache-ttl",   [](const Config& c) {
          return c.prefix_cache_ttl ? num(c.prefix_cache_ttl) + " s" : std::string("0 (never)"); } },
    { "--prefix-cache-ttl-stop", [](const Config& c) {
          return std::string(c.prefix_cache_ttl_stop ? "true" : "false"); } },
    { "--prefix-cache-save",  [](const Config& c) { return or_none(c.prefix_cache_save, "off"); } },
    { "--prefix-cache-save-keep", [](const Config& c) { return onoff(c.prefix_cache_save_keep); } },
    { "--prefix-cache-media-skip", [](const Config& c) { return std::string(c.prefix_cache_media_skip ? "true" : "false"); } },
    { "--prefill-model",      [](const Config& c) { return or_none(c.prefill_model, "(none)"); } },
    { "--handoff-pool-mib",   [](const Config& c) {
          return c.handoff_pool_mib ? num(c.handoff_pool_mib) : std::string("0 (off)"); } },
    { "--handoff-p2p-mib",    [](const Config& c) {
          return c.handoff_p2p_mib ? num(c.handoff_p2p_mib) : std::string("0 (off)"); } },
    { "--handoff-min-tokens", [](const Config& c) { return num(c.handoff_min_tokens); } },
    { "--handoff-mixed-quant", [](const Config& c) { return onoff(c.handoff_mixed_quant); } },
    { "--lora",               [](const Config& c) {
          std::string o;
          for (const auto& [n, p] : c.lora.adapters) o += (o.empty() ? "" : ", ") + n + "=" + p;
          return o.empty() ? std::string("none") : o; } },
    { "--lora-dir",           [](const Config& c) {
          return c.lora.dir.empty() ? std::string("none") : c.lora.dir; } },
    { "--max-loras",          [](const Config& c) {
          return c.lora.enabled() ? num(c.lora.slots()) : std::string("0 (off)"); } },
    { "--max-lora-rank",      [](const Config& c) {
          return c.lora.max_rank > 0 ? num(c.lora.max_rank) : std::string("auto (16 text, 64 generator)"); } },
    { "--lora-merge",         [](const Config& c) {
          return std::string(c.lora.merge == LoraConfig::kMergeOn ? "on" :
                             c.lora.merge == LoraConfig::kMergeAuto ? "auto" : "off"); } },
    { "--edit-lora",          [](const Config& c) {
          return c.lora.edit.empty() ? std::string("none")
                                     : c.lora.edit + ":" + fnum(c.lora.edit_scale); } },
    { "--lora-target-modules", [](const Config& c) {
          std::string o;
          for (const std::string& t : c.lora.targets) o += (o.empty() ? "" : ",") + t;
          return o.empty() ? std::string(c.lora.enabled() ? "the adapters' own" : "-") : o; } },
    { "--placement",          [](const Config& c) { return c.placement; } },
    { "--control-vector",     [](const Config& c) { return c.control_vector; } },
    { "--control-vector-variant", [](const Config& c) {
          return or_none(c.control_vector_variant, "none: no variant listed"); } },
    { "--control-vector-slots", [](const Config& c) {
          return c.control_vector_slots > 0 ? num(c.control_vector_slots)
                                            : std::string("0 (one vector, found at startup)"); } },
    { "--multilingual-guard", [](const Config& c) {
          return or_none(c.multilingual_guard, "off"); } },
    { "--cognitive-softshield", [](const Config& c) {
          return or_none(c.cognitive_softshield, "off"); } },
    { "--npack-socket",       [](const Config& c) {
          return or_none(c.npack_socket, "off"); } },
    { "--npack-ring",         [](const Config& c) {
          if (c.npack_rings.empty()) return std::string("none");
          std::string o;
          for (const std::string& r : c.npack_rings) o += (o.empty() ? "" : ",") + r;
          return o; } },
    { "--npack-rings",        [](const Config& c) {
          if (c.npack_rings.empty()) return std::string("none");
          std::string o;
          for (const std::string& r : c.npack_rings) o += (o.empty() ? "" : ",") + r;
          return o; } },
    { "--npack-default",      [](const Config& c) { return c.npack_default; } },
    { "--coproc",             [](const Config& c) { return onoff(c.coproc_enable); } },
    { "--coproc-tags",        [](const Config& c) { return c.coproc_tags.empty() ? std::string("default") : c.coproc_tags; } },
    { "--coproc-sym-root",    [](const Config& c) { return c.coproc_sym_root.empty() ? std::string("none") : c.coproc_sym_root; } },
    { "--coproc-workers",     [](const Config& c) { return num(c.coproc_workers); } },
    { "--loop-breaker",       [](const Config& c) { return c.loop_breaker; } },
    { "--loop-breaker-c2-exit", [](const Config& c) { return onoff(c.loop_breaker_c2_exit); } },
    { "--deterministic",      [](const Config& c) { return onoff(c.deterministic); } },
    { "--copyless-residents", [](const Config& c) { return onoff(c.copyless_residents); } },
    { "--checkpoint-interval", [](const Config& c) { return num(c.checkpoint_interval); } },
    { "--prefill-span",       [](const Config& c) { return num(c.prefill_span); } },
    { "--prefill-span-pass",  [](const Config& c) { return std::string(c.prefill_span_step ? "step" : "piece"); } },
    { "--prefill-tail-snapshot", [](const Config& c) { return onoff(c.prefill_tail_snapshot); } },
    { "--msg-boundary-ckpt",  [](const Config& c) { return onoff(c.msg_boundary_ckpt); } },
    { "--prefill-span-first", [](const Config& c) { return onoff(c.prefill_span_first); } },
    { "--prefill-span-min",   [](const Config& c) {
          return c.prefill_span_min < 0 ? std::string("auto") : num(c.prefill_span_min); } },
    { "--checkpoint-slots",   [](const Config& c) {
          return c.checkpoint_slots < 0 ? std::string("auto") : num(c.checkpoint_slots); } },
    { "--checkpoint-dtype",   [](const Config& c) { return c.checkpoint_dtype; } },
    { "--checkpoint-dir",     [](const Config& c) { return or_none(c.checkpoint_dir, "none: pinned host RAM"); } },
    { "--checkpoint-io",      [](const Config& c) { return c.checkpoint_io; } },
    { "--checkpoint-staging-slots", [](const Config& c) { return num(c.checkpoint_staging_slots); } },
    { "--no-prefix-cache",    [](const Config& c) {
          return std::string(c.prefix_cache ? "not given: prefix caching on" : "prefix caching off"); } },
    { "--checkpoint-draft-window", [](const Config& c) { return onoff(c.checkpoint_draft_window); } },
#ifdef RAD_OMNI_ONLY
    { "--no-checkpoint-draft-window", [](const Config& c) { return onoff(!c.checkpoint_draft_window); } },
#endif
    { "--prefix-resume",      [](const Config& c) {
          return std::string(c.prefix_exact ? "exact" : "nearest"); } },
    { "--checkpoint-policy",  [](const Config& c) { return c.checkpoint_policy; } },
    { "--num-speculative-tokens", [](const Config& c) { return c.n_spec < 0 ? std::string("auto") : num(c.n_spec); } },
    { "--spec-ngram",         [](const Config& c) {
          return c.spec_ngram > 0 ? num(c.spec_ngram) : std::string("0 (off)"); } },
    { "--spec-ngram-min",     [](const Config& c) { return num(c.spec_ngram_min); } },
    { "--spec-ngram-max",     [](const Config& c) { return num(c.spec_ngram_max); } },
    { "--draft-window",       [](const Config& c) { return std::string(draft_window_name(c.draft_window)); } },
    { "--draft-short-from",   [](const Config& c) {
          return c.draft_short_from < 0 ? std::string("auto")
               : c.draft_short_from > 0 ? num(c.draft_short_from) : std::string("0 (never)"); } },
    { "--draft-min-accept",   [](const Config& c) {
          return c.draft_min_accept > 0 ? fnum(c.draft_min_accept) : std::string("0 (no gating)"); } },
    { "--draft-max-lanes",    [](const Config& c) {
          return c.draft_max_lanes > 0 ? num(c.draft_max_lanes) : std::string("0 (no gating)"); } },
    { "--draft-depth0",       [](const Config& c) { return onoff(c.draft_depth0); } },
    { "--draft-probe",        [](const Config& c) { return num(c.draft_probe); } },
    { "--draft-probe-backoff", [](const Config& c) { return num(c.draft_probe_backoff); } },
    { "--draft-hybrid",       [](const Config& c) { return onoff(c.draft_hybrid); } },
    { "--draft-hybrid-match", [](const Config& c) { return num(c.draft_hybrid_match); } },
    { "--dspark-walk",        [](const Config& c) { return onoff(c.dspark_walk); } },
    { "--draft-coupling",     [](const Config& c) { return onoff(c.draft_coupling); } },
    { "--draft-verify",       [](const Config& c) {
          return std::string(c.draft_verify_block ? "block" : c.draft_verify_traversal ? "traversal" : "token"); } },
    { "--draft-depth",        [](const Config& c) {
#ifdef RAD_OMNI_ONLY
          auto it = c.given.find("--num-speculative-tokens");
          if (!c.draft_depth_adaptive && it != c.given.end() &&
              it->second == "command line (via --draft-depth)")
              return num(c.n_spec);
#endif
          return std::string(c.draft_depth_adaptive ? "adaptive" : "fixed"); } },
    { "--draft-depth-max",    [](const Config& c) {
          return c.draft_depth_max > 0 ? num(c.draft_depth_max) : std::string("auto"); } },
    { "--draft-depth-min",    [](const Config& c) { return num(c.draft_depth_min); } },
    { "--draft-depth-stop",   [](const Config& c) { return fnum(c.draft_depth_stop); } },
    { "--draft-depth-lag",    [](const Config& c) { return num(c.draft_depth_lag); } },
    { "--draft-depth-stat",   [](const Config& c) { return std::string(c.draft_depth_stat == 1 ? "path" : "top"); } },
    { "--draft-depth-load",   [](const Config& c) { return onoff(c.draft_depth_load); } },
    { "--draft-depth-load-from", [](const Config& c) { return num(c.draft_depth_load_from); } },
    { "--draft-depth-load-min", [](const Config& c) { return num(c.draft_depth_load_min); } },
    { "--draft-depth-load-late", [](const Config& c) { return onoff(c.draft_depth_load_late); } },
    { "--draft-depth-load-calib", [](const Config& c) {
          return std::string(c.draft_depth_load_online ? "online" : "static"); } },
    { "--draft-depth-load-tok-ms", [](const Config& c) { return or_none(c.draft_depth_load_tok_ms, "builtin"); } },
    { "--draft-depth-load-row-ms", [](const Config& c) { return or_none(c.draft_depth_load_row_ms, "builtin"); } },
    { "--draft-depth-load-round-ms", [](const Config& c) { return or_none(c.draft_depth_load_round_ms, "builtin"); } },
    { "--draft-depth-load-jump-ms", [](const Config& c) { return or_none(c.draft_depth_load_jump_ms, "builtin"); } },
    { "--draft-suffix",       [](const Config& c) { return onoff(c.draft_suffix); } },
    { "--draft-suffix-min-match", [](const Config& c) { return num(c.draft_suffix_min_match); } },
    { "--draft-suffix-max",   [](const Config& c) { return num(c.draft_suffix_max); } },
    { "--draft-suffix-min-score", [](const Config& c) { return fnum(c.draft_suffix_min_score); } },
    { "--spec-verify-budget", [](const Config& c) {
          return c.spec_verify_budget > 0 ? num(c.spec_verify_budget) : std::string("off"); } },
    { "--spec-online-estimator", [](const Config& c) { return onoff(c.spec_online_estimator); } },
    { "--grammar-jump-forward",  [](const Config& c) { return onoff(c.grammar_jump_forward); } },
    { "--grammar-jump-max",      [](const Config& c) { return num(c.grammar_jump_max); } },
    { "--draft-model",        [](const Config&) { return std::string("not implemented (the container's own drafter)"); } },
    { "--host",               [](const Config& c) { return c.host; } },
    { "--port",               [](const Config& c) { return num(c.port); } },
    /* Never print the secret, only whether it is set. */
    { "--api-key",            [](const Config& c) { return std::string(c.api_key.empty() ? "not set" : "set"); } },
    { "--api-key-env",        [](const Config& c) { return or_none(c.api_key_env, "not used"); } },
    { "--allow-host",         [](const Config& c) {
          std::string o;
          for (const std::string& h : c.allow_hosts) o += (o.empty() ? "" : ",") + h;
          return o.empty() ? std::string("the loopback names only") : o; } },
    { "--trusted-proxy",      [](const Config& c) {
          std::string o;
          for (const std::string& p : c.trusted_proxies) o += (o.empty() ? "" : ",") + p;
          return o.empty() ? std::string("no socket vouches for a caller") : o; } },
    { "--dashboard-readonly-remote", [](const Config& c) { return onoff(c.dashboard_readonly_remote); } },
    { "--served-model-name",  [](const Config& c) { return or_none(c.served_model_name, "the container's name"); } },
    { "--mm-max-patches",     [](const Config& c) { return c.mm_max_patches < 0 ? std::string("auto") : num(c.mm_max_patches); } },
    { "--mm-encoder-cache-mib", [](const Config& c) { return c.mm_encoder_cache_mib == 0 ? std::string("off") : num(c.mm_encoder_cache_mib) + " MiB"; } },
    { "--mm-max-encoder-items-per-step", [](const Config& c) { return c.mm_max_encoder_items_per_step == 0 ? std::string("unbounded") : num(c.mm_max_encoder_items_per_step); } },
    { "--mm-max-encoder-tokens-per-step", [](const Config& c) { return c.mm_max_encoder_tokens_per_step == 0 ? std::string("unbounded") : num(c.mm_max_encoder_tokens_per_step); } },
    { "--image-gen-max-pixels", [](const Config& c) { return c.image_gen_max_pixels > 0 ? num(c.image_gen_max_pixels) : std::string("the model's"); } },
    { "--image-gen-max-refs", [](const Config& c) { return c.image_gen_max_refs > 0 ? num(c.image_gen_max_refs) : std::string("the model's"); } },
    { "--generation-config",  [](const Config& c) { return or_none(c.generation_config, "none"); } },
    { "--override-chat-template", [](const Config& c) { return or_none(c.override_chat_template, "none (the container's)"); } },
    { "--voice-dir", [](const Config& c) { return or_none(c.voice_dir, "none"); } },
    { "--temp",               [](const Config& c) { return c.sample_temp < 0 ? std::string("unset") : fnum(c.sample_temp); } },
    { "--top-k",              [](const Config& c) { return c.sample_top_k < 0 ? std::string("unset") : num(c.sample_top_k); } },
    { "--top-p",              [](const Config& c) { return c.sample_top_p < 0 ? std::string("unset") : fnum(c.sample_top_p); } },
    { "--min-p",              [](const Config& c) { return c.sample_min_p < 0 ? std::string("unset") : fnum(c.sample_min_p); } },
    { "--reasoning-effort",   [](const Config& c) { return or_none(c.reasoning_effort, "the template's default"); } },
    { "--reasoning-effort-map", [](const Config& c) { return joined(c.reasoning_effort_map, "="); } },
    { "--reasoning-effort-budgets", [](const Config& c) { return reasoning_effort_budgets_json(c); } },
    { "--thinking-token-budget", [](const Config& c) {
          return c.thinking_token_budget < 0 ? std::string("none") : num(c.thinking_token_budget); } },
    { "--typical-p",          [](const Config& c) { return opt(c.sample_typical_p, "the request default"); } },
    { "--presence-penalty",   [](const Config& c) { return opt(c.sample_pres_penalty, "the request default"); } },
    { "--frequency-penalty",  [](const Config& c) { return opt(c.sample_freq_penalty, "the request default"); } },
    { "--repetition-penalty", [](const Config& c) { return opt(c.sample_rep_penalty, "the request default"); } },
    { "--repeat-last-n",      [](const Config& c) { return opt(c.sample_penalty_last_n, "the request default"); } },
    { "--dry-multiplier",     [](const Config& c) { return opt(c.sample_dry_multiplier, "the request default"); } },
    { "--dry-base",           [](const Config& c) { return opt(c.sample_dry_base, "the request default"); } },
    { "--dry-allowed-length", [](const Config& c) { return opt(c.sample_dry_allowed_length, "the request default"); } },
    { "--dry-penalty-last-n", [](const Config& c) { return opt(c.sample_dry_penalty_last_n, "the request default"); } },
    { "--dry-sequence-breakers", [](const Config& c) {
          /* Invalid UTF-8 is replaced, not thrown on: these strings come from outside. */
          return c.sample_dry_seq_breakers
                     ? Json(*c.sample_dry_seq_breakers)
                           .dump(-1, ' ', false, Json::error_handler_t::replace)
                     : std::string("the request default"); } },
    { "--xtc-probability",    [](const Config& c) { return opt(c.sample_xtc_probability, "the request default"); } },
    { "--xtc-threshold",      [](const Config& c) { return opt(c.sample_xtc_threshold, "the request default"); } },
    { "--default-max-tokens", [](const Config& c) {
          return c.default_max_tokens > 0 ? num(c.default_max_tokens)
                                          : std::string("auto (what the context leaves after the prompt)"); } },
    { "--max-tokens-cap",     [](const Config& c) { return c.max_tokens_cap > 0 ? num(c.max_tokens_cap) : std::string("none"); } },
    { "--max-n",              [](const Config& c) {
          return c.max_n > 0 ? num(c.max_n)
                             : std::string("auto (the larger of 8 and --max-num-seqs)"); } },
    { "--max-queued-requests", [](const Config& c) {
          return c.max_queued_requests > 0 ? num(c.max_queued_requests)
                                           : std::string("auto (8 x --max-num-seqs)"); } },
    { "--max-stop-strings",   [](const Config& c) { return num(c.max_stop_strings); } },
    { "--max-stop-bytes",     [](const Config& c) { return num(c.max_stop_bytes); } },
    { "--chat-template-kwargs", [](const Config& c) { return joined(c.chat_template_kwargs, "="); } },
    { "--reasoning-format",   [](const Config& c) { return c.reasoning_format; } },
    { "--http-threads",       [](const Config& c) {
          return c.http_threads > 0 ? num(c.http_threads)
                                    : std::string("auto (one a hardware thread, at least 4)"); } },
    { "--read-timeout",       [](const Config& c) { return num(c.http_read_timeout_s) + " s"; } },
    { "--write-timeout",      [](const Config& c) { return num(c.http_write_timeout_s) + " s"; } },
    { "--keep-alive-timeout", [](const Config& c) { return num(c.http_keep_alive_timeout_s) + " s"; } },
    { "--max-body-mib",       [](const Config& c) { return num(c.http_max_body_mib); } },
    { "--retry-after",        [](const Config& c) { return num(c.retry_after_s) + " s"; } },
    { "--no-cors",            [](const Config& c) {
          return std::string(c.cors ? "not given: CORS headers sent" : "no CORS headers"); } },
    { "--strict-api",         [](const Config& c) {
          return std::string(c.strict_api ? "on: unrecognized request fields return 400"
                                          : "off: unrecognized fields ignored and reported in X-Radiance-Ignored-Fields"); } },
    { "--image-min-pixels",   [](const Config& c) { return opt(c.image_min_pixels, "the container's"); } },
    { "--image-max-pixels",   [](const Config& c) { return opt(c.image_max_pixels, "the container's"); } },
    { "--video-min-pixels",   [](const Config& c) { return opt(c.video_min_pixels, "the container's"); } },
    { "--video-max-pixels",   [](const Config& c) { return opt(c.video_max_pixels, "the container's"); } },
    { "--video-fps",          [](const Config& c) { return opt(c.video_fps, "the container's"); } },
    { "--video-min-frames",   [](const Config& c) { return opt(c.video_min_frames, "the container's"); } },
    { "--video-max-frames",   [](const Config& c) { return opt(c.video_max_frames, "the container's"); } },
    { "--video-max-frame-tokens", [](const Config& c) { return opt(c.video_max_frame_tokens, "the container's"); } },
    { "--image-tokens",       [](const Config& c) { return opt(c.image_tokens, "the container's"); } },
    { "--max-source-pixels",  [](const Config& c) { return opt(c.max_source_pixels, "67108864"); } },
    { "--documents",          [](const Config& c) { return c.documents ? std::string("on") : std::string("off"); } },
    { "--document-layers",    [](const Config& c) { return c.document_layers; } },
    { "--document-text-order",[](const Config& c) { return c.document_text_order; } },
    { "--document-max-pages", [](const Config& c) { return num(c.document_max_pages); } },
    { "--document-max-mib",   [](const Config& c) { return num(c.document_max_mib); } },
    { "--document-page-tokens",[](const Config& c) { return num(c.document_page_tokens); } },
    { "--document-timeout",   [](const Config& c) { return num(c.document_timeout_s) + " s"; } },
    { "--document-cache-mib", [](const Config& c) { return num(c.document_cache_mib); } },
    { "--kld-record",         [](const Config& c) { return or_none(c.kld_record, "none"); } },
    { "--kld-ref",            [](const Config& c) { return or_none(c.kld_ref, "none"); } },
    { "--kld-corpus",         [](const Config& c) { return or_none(c.kld_corpus, "none"); } },
    { "--kld-top",            [](const Config& c) { return c.kld_top ? num(c.kld_top) : std::string("0 (the whole vocabulary)"); } },
    { "--calib-corpus",       [](const Config& c) { return or_none(c.calib_corpus, "none"); } },
    { "--calib-dir",          [](const Config& c) { return or_none(c.calib_dir, "none"); } },
    { "--calib-layers",       [](const Config& c) { return c.calib_layer_hi ? num(c.calib_layer_lo) + ":" + num(c.calib_layer_hi) : std::string("every layer"); } },
    { "--kld-out",            [](const Config& c) { return or_none(c.kld_out, "none"); } },
    { "--kld-progress",       [](const Config& c) { return or_none(c.kld_progress, "none"); } },
    { "--kld-lora",           [](const Config& c) { return or_none(c.kld_lora, "none (the base)"); } },
    { "--kld-lora-sources",   [](const Config& c) { return or_none(c.kld_lora_sources, "every document"); } },
    { "--diagnose",           [](const Config& c) { return or_none(c.diagnose, "off (serve)"); } },
    { "--diagnose-tokens",    [](const Config& c) { return num(c.diagnose_tokens); } },
    { "--diagnose-runs",      [](const Config& c) { return num(c.diagnose_runs); } },
    { "--diagnose-concurrency", [](const Config& c) {
          std::string s;
          for (int n : c.diagnose_concurrency) s += (s.empty() ? "" : ",") + num(n);
          return s; } },
    { "--diagnose-prefill",   [](const Config& c) {
          std::string s;
          for (int n : c.diagnose_prefill) s += (s.empty() ? "" : ",") + num(n);
          return s; } },
    { "--diagnose-corpus",    [](const Config& c) { return or_none(c.diagnose_corpus, "the built-in set"); } },
    { "--diagnose-baseline",  [](const Config& c) { return or_none(c.diagnose_baseline, "none"); } },
    { "--autodiagnose",       [](const Config& c) { return onoff(c.autodiagnose); } },
    { "--debug-graph",        [](const Config& c) { return onoff(c.debug_graph); } },
    { "--debug-selection",    [](const Config& c) { return onoff(c.debug_selection); } },
    { "--debug-placement",    [](const Config& c) { return onoff(c.debug_placement); } },
    { "--debug-draft-oracle", [](const Config& c) { return or_none(c.debug_draft_oracle, "none"); } },
    { "--debug-accept-reference-kernels", [](const Config& c) { return onoff(c.accept_reference_kernels); } },
    { "--proceed-with-incompatible-configuration", [](const Config& c) { return onoff(c.proceed_incompatible); } },
    { "--profile-ops",        [](const Config& c) { return onoff(c.profile_ops); } },
    { "--expert-stats",       [](const Config& c) { return or_none(c.expert_stats, "off"); } },
    { "--expert-split",       [](const Config& c) { return or_none(c.expert_split, "even"); } },
    { "--per-card-budget",    [](const Config& c) { return c.per_card_budget; } },
    { "--weight-sidecar",     [](const Config& c) { return or_none(c.weight_sidecar, "none"); } },
    { "--expert-profile",     [](const Config& c) { return or_none(c.expert_profile, "off"); } },
    { "--expert-pin-top",     [](const Config& c) { return fmt("%.4g", c.expert_pin_top); } },
    { "--expert-residency-save", [](const Config& c) { return or_none(c.expert_residency_save, "off"); } },
    { "--draft-expert-placement", [](const Config& c) { return c.draft_expert_placement; } },
    { "--live",               [](const Config& c) { return onoff(c.live_view); } },
#ifdef RAD_OMNI_ONLY
    { "--omni-defaults",      [](const Config& c) { return onoff(c.omni_defaults); } },
    { "--no-omni-defaults",   [](const Config& c) { return onoff(!c.omni_defaults); } },
    { "--defer-think-grammar", [](const Config& c) { return onoff(c.defer_think_grammar); } },
    { "--no-defer-think-grammar", [](const Config& c) { return onoff(!c.defer_think_grammar); } },
    { "--hats-think-exit-diag-max", [](const Config& c) {
        return c.hats_think_exit_diag_max >= 0 ? std::to_string(c.hats_think_exit_diag_max) : "inherit";
    } },
    { "--hats-think-exit-routine-max", [](const Config& c) {
        return c.hats_think_exit_routine_max >= 0 ? std::to_string(c.hats_think_exit_routine_max) : "inherit";
    } },
    { "--hats-think-exit-diag-reserve", [](const Config& c) {
        return c.hats_think_exit_diag_reserve >= 0 ? std::to_string(c.hats_think_exit_diag_reserve) : "inherit";
    } },
    { "--hats-think-exit-routine-reserve", [](const Config& c) {
        return c.hats_think_exit_routine_reserve >= 0 ? std::to_string(c.hats_think_exit_routine_reserve) : "inherit";
    } },
    { "--hats-effort-think-cap", [](const Config& c) { return onoff(c.hats_effort_think_cap); } },
    { "--hats-think-loop-exit", [](const Config& c) { return onoff(c.hats_think_loop_exit); } },
    { "--think-loop-breaker",  [](const Config& c) { return onoff(c.think_loop_breaker); } },
    { "--think-safety-net",    [](const Config& c) { return onoff(c.think_safety_net); } },
    { "--think-soft-ceiling",  [](const Config& c) {
        return c.think_soft_ceiling > 0 ? std::to_string(c.think_soft_ceiling) : std::string("0 (off)");
    } },
    { "--hats-route-sampling", [](const Config& c) { return c.hats_route_sampling; } },
    { "--hats-tools-neutral",  [](const Config& c) { return c.hats_tools_neutral; } },
    { "--omni-tools",          [](const Config& c) { return c.omni_tools_mode; } },
    { "--omni-kb-path",        [](const Config& c) { return or_none(c.omni_kb_path, "auto"); } },
    { "--omni-skillpacks-dir", [](const Config& c) { return or_none(c.omni_skillpacks_dir, "auto"); } },
    { "--omni-no-kb",          [](const Config& c) { return onoff(c.omni_no_kb); } },
    { "--omni-enable-packs",   [](const Config& c) { return or_none(c.omni_enable_packs, "all"); } },
    { "--omni-disable-packs",  [](const Config& c) { return or_none(c.omni_disable_packs, "none"); } },
    { "--omni-disable-tools",  [](const Config& c) { return or_none(c.omni_disable_tools, "none"); } },
    { "--omni-drop-prior-think",[](const Config& c) { return c.omni_drop_prior_think; } },
    { "--omni-max-tool-rounds",[](const Config& c) { return std::to_string(c.omni_max_tool_rounds); } },
    { "--omni-lua-timeout-ms", [](const Config& c) { return std::to_string(c.omni_lua_timeout_ms); } },
    { "--omni-lua-workers",    [](const Config& c) { return c.omni_lua_workers > 0 ? std::to_string(c.omni_lua_workers) : "auto"; } },
    { "--omni-cos-cli",        [](const Config& c) { return or_none(c.omni_cos_cli, "auto"); } },
    { "--state-edit",          [](const Config& c) { return or_none(c.state_edit_path, "off"); } },
    { "--state-edit-scale",    [](const Config& c) { return fmt("%.4g", (double)c.state_edit_scale); } },
    { "--state-edit-route-gate",[](const Config& c) { return onoff(c.state_edit_route_gate); } },
    { "--state-edit-routes",   [](const Config& c) { return c.state_edit_routes; } },
    { "--state-edit-skip-nothink",[](const Config& c) { return onoff(c.state_edit_skip_nothink); } },
#endif
    { "-v",                   [](const Config& c) { return onoff(c.given.count("-v") > 0); } },
    { "-vv",                  [](const Config& c) { return onoff(c.given.count("-vv") > 0); } },
};

}  /* namespace */

namespace diag {

std::vector<ConfigRow> config_rows(const Config& c) {
    std::vector<ConfigRow> out;
    for (const Flag& f : g_flags) {
        /* --help is not a setting. */
        if (!std::strcmp(f.name, "--help")) continue;
        ConfigRow r;
        r.flag = f.name;
        r.value = "(not shown)";
        for (const ShowRow& s : kShow)
            if (!std::strcmp(s.flag, f.name)) { r.value = s.show(c); break; }
        auto g = c.given.find(f.name);
        r.source = g != c.given.end() ? g->second : "default";
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<std::string> config_option_names() {
    std::vector<std::string> out;
    for (const Flag& f : g_flags)
        if (std::strcmp(f.name, "--help")) out.push_back(f.name);
    return out;
}

}  /* namespace diag */

}  /* namespace rad */

extern "C" int rad_ngram_layer_resolved(int /*layer*/) {
    return RAD_TABLE_PLACE_DISK;
}
