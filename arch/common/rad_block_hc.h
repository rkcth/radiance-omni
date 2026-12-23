/* rad_block_hc.h -- the gated residual (hyper-connection) Qwen4-Exp uses instead of a pre-norm
 * and a residual add.
 *
 * ============================== THE RESIDUAL STREAM IS `hc` TIMES AS WIDE ==============================
 *
 * hidden_size 2560 at hc_count 4 gives a 10240-wide stream, entered as four identical copies of
 * the embedding, carried through all 48 layers, and collapsed at the end by a connection with no
 * write half. Each of the 96 blocks (attention or delta net, then feed-forward) reads a 2560 mix
 * of the four streams and writes its output back into all four; both halves are data-dependent:
 *
 *     read    N      = grouped_rmsnorm(h)    one rsqrt per 2560 stream, one 10240 gain, `1 + w`
 *             g      = sigmoid(mix_up @ silu(mix_down @ N / hc))
 *             x      = mean over the four streams of g * N            -> the block's input
 *             inj[s] = 2 * sigmoid(inject_w[s] . N / hc)              -> four scalars in (0, 2)
 *     write   h[s]  += inj[s] * y                                     for each stream s
 *
 * docs/OPS.md's `hc_read` / `hc_write` rows state the same and name what a second implementation
 * must match: the mix is a mean, each gate argument has its own `/ hc`, and the write adds into
 * the unnormed stream.
 *
 * One struct declares both halves because they share weights and buffers and must pair: each
 * write consumes the `inj` of its own read.
 *
 * Cost: the arithmetic is small (2 x 10240 x 320 + 4 x 10240 = 6.6M MACs per token, about one
 * expert pair); the cost is launches, 96 connections per step. So the read emits the fp8 form of
 * `x` itself instead of a following `quant_act_fp8`, and the write could later be folded into the
 * producing block's epilogue.
 *
 * Nothing is sharded: the residual stream is replicated (spec §9), and so are these weights
 * (6.7 MB per connection at bf16, 1.3 GB over the model). Sharding the low-rank gate would add an
 * all-reduce between `mix_down` and `mix_up`, 96 more small collectives per step.
 */
#ifndef RAD_BLOCK_HC_H
#define RAD_BLOCK_HC_H

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#ifdef __linux__
#include <sys/file.h>
#endif
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rad_linear.h"

namespace rad {
namespace arch {

/* Initialises the wide stream with hc identical copies of the embedding, one launch per step.
 * Separate from the embedding lookup, whose output width is n_embd. The copies diverge at the
 * first write, which uses a different gain per stream. */
struct HcEnter {
    Geom    g{};
    int64_t hc = 0;
    rad_buf x = 0, h = 0;
    rad_op  op = 0;

    int declare(RadBuilder* b, const Geom& geom, int64_t hc_, rad_buf x_, rad_buf h_) {
        g = geom; hc = hc_; x = x_; h = h_;
        if (hc <= 1 || !x || !h) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "hc_enter",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                              RAD_INT("hc", hc), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {x}, {h});
        return op ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* c_, int64_t T) const {
        RAD_ISSUE_N(c_, op, T, brows(x, T), brows(h, T));
    }
};

struct HyperConn {
    struct Config {
        int64_t hc      = 0;    /* streams; the reference refuses hc <= 1 and so does this */
        int64_t lowrank = 0;    /* the read gate's waist */
        /* Whether the connection has a write half. The final mixer does not: it collapses the
         * stream into the hidden state the lm_head reads. */
        int     inject  = 1;
        /* Whether the read also emits the block input's fp8 codes. Not for the final mixer, whose
         * consumer (the lm_head) reads bf16. */
        int     quant   = 1;
        /* Whether the write also performs the all-reduce of the block's output; the block then
         * skips its own on every step takes_ar() accepts. The block's partial sum is the write's
         * input buffer, so this saves a launch. */
        int     reduce  = 0;
        /* Whether the read also emits Hadamard-rotated codes of the block input, for a consumer
         * whose weight carries the rotation (MoeQ's rotated expert plane). Produced in the
         * plain codes' finisher, so requires `quant`; the consumer declares no quantiser. */
        int     rotate  = 0;
        /* Whether the plain codes are int8 (q8/s8) rather than E4M3 (q/s), for int8 trunk linears
         * (LinearQ::i8). The rotated codes take the same dtype (had_quant_act_i8g's beside int8,
         * had_quant_act_fp8's beside E4M3), so `Wire::rq` is declared to match. */
        int     codes_i8 = 0;
        /* The most rows one read is declared for, 0 for max_tok; a wider step reads in pieces
         * (read_pieces). The read's scratch is sized for its band (some 22 KiB a row at
         * Flash-Next's shape, on every lane with a scratch region), so a model that reads a wider
         * step in pieces anyway declares the band no wider than a piece. */
        int64_t read_rows = 0;
    };

    struct Wire {
        rad_buf h   = 0;    /* [max_tok, hc * n_embd]  the wide stream, updated in place */
        ActQ  x{};        /* [max_tok, n_embd]       the block input; q/s unused if !quant */
        rad_buf inj = 0;    /* [max_tok, hc]           the per-branch write gains */
        rad_buf rq  = 0;    /* [max_tok, n_embd]       the rotated codes, when `rotate` */
        rad_buf rs  = 0;    /* [max_tok, n_embd/128]   and their scales */
    };

    struct Src {
        const char* norm      = nullptr;   /* hc_norm.weight,                [hc*n_embd] */
        const char* mix_down  = nullptr;   /* input_mix_weight_down.weight,  [lowrank, hc*n_embd] */
        const char* mix_up    = nullptr;   /* input_mix_weight_up.weight,    [hc*n_embd, lowrank] */
        const char* inject_w  = nullptr;   /* block_inject_weight.weight,    [hc, hc*n_embd] */
    };

    Geom   g{};
    Config c{};
    Wire   w{};

    rad_weight w_norm = 0, w_down = 0, w_up = 0, w_inj = 0;
    /* Whether the mixing matrices are E4M3 rows with a per-group scale rather than bf16 (OPS.md's
     * `mix`), read from their encoding at declare. */
    bool       mix_e4m3 = false;
    rad_op     op_read = 0, op_write = 0;
    /* hc_write_read: the previous connection's write folded into this read (declare_wread), over
     * rows [1, wread_rows]; 0 when not declared or not served. `inj_prev` is the previous
     * connection's gains, which must not be this connection's own `inj`. */
    rad_op     op_wread = 0;
    rad_buf    inj_prev = 0;
    int64_t    wread_rows = 0;
    rad_buf    wr_[6] = { 0, 0, 0, 0, 0, 0 };
    int        n_wr_ = 0;
    /* The block input's own int8 pair is the rotated one (ActQ::q8_rot, a trunk stored rotated):
     * the read writes its rotated codes there and its plain ones into `pq` / `ps`, a pair of this
     * connection's that nothing reads. */
    bool       xrot = false;
    rad_buf    pq = 0, ps = 0;
    /* The write with the all-reduce folded in; 0 when not requested or not served.
     * `op_ar_write6` is the same on the rotated 6-bit wire, declared only when a lossy payload is
     * accepted and issued on the steps ar_wire_is_exact rejects (every trunk all-reduce at a
     * prefill chunk); its payload is 2.6x smaller. */
    rad_op     op_ar_write = 0;
    rad_op     op_ar_write6 = 0;
    /* The same with the MoE gather folded in front: the block leaves its routed experts' rows
     * unsummed, and the reduction's message is their sum. Declared by declare_gather() after the
     * block, whose buffers it reads; `gather_rows` is its bound, 0 when not declared or not
     * served (see gather_taken). */
    struct GatherSrc {
        rad_buf ye = 0, ew = 0, sorted = 0, sh = 0, sg = 0;   /* sh and sg: the shared arm, or 0 */
        int64_t top_k = 0;
        int64_t rows = 0;                                      /* one pass of the block, at most */
    };
    GatherSrc  gsrc{};
    rad_op     op_ar_gather_write = 0, op_ar_gather_write6 = 0;
    int64_t    gather_rows = 0, gather_rows6 = 0;

    int64_t hn() const { return c.hc * g.n_embd; }
    /* The reducing write for this step's wire, or 0 when that wire has no fused form (then the
     * block's own collective runs before the plain write). At four ranks there is no rotated
     * form, so steps ar_exact_write_takes declines get 0. */
    rad_op ar_write(int64_t T) const {
        return ar_exact_write_takes(g, T) ? op_ar_write : op_ar_write6;
    }
    /* Whether this step's write reduces the block's output. The block asks the same of the same T
     * (ar_taken with ar_take()) before skipping its own collective. */
    bool takes_ar(int64_t T) const { return ar_write(T) != 0; }
    /* Which wires this write takes, for the block. The rotated form exists only beside the exact
     * one, so together they take every message. */
    int ar_take() const { return op_ar_write6 ? kArOutBoth : kArOutExact; }
    bool takes_gather(int64_t T) const {
        return takes_ar(T) && gather_taken(g, T, gather_rows, gather_rows6);
    }

    /* `name` is the declared prefix -- "blk.7.attn_hc" -- and `src` the checkpoint side. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, const char* name,
                const Config& cfg, const Wire& wire, const Src& src);

    int  declare_gather(RadBuilder* b, const GatherSrc& src);
    int  declare_wread(RadBuilder* b, rad_buf inj_prev_, int64_t rows);
    /* Whether `prev`'s write can ride this connection's read of the whole step [0, T): one piece,
     * no checkpoint cut, and `prev` the connection whose gains and output this read consumes. */
    bool wread_takes(const HyperConn& prev, int64_t T, int64_t cut) const {
        return op_wread && T >= 1 && T <= wread_rows && prev.op_write && !prev.takes_ar(T)
               && prev.w.inj == inj_prev && prev.w.x.x == w.x.x && prev.w.h == w.h
               && (c.read_rows <= 0 || T <= c.read_rows) && (cut <= 0 || cut >= T);
    }
    void wread(RadCtx* c_, int64_t T) const;

    void read (RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const;
    void write(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const;
    /* The read over rows [0, T), in pieces of Config::read_rows where it is set; one read
     * otherwise. The read's down product splits K by how many row tiles it is handed
     * (hc_down_kchunk in libr4d), so one read over twice the rows sums in a different order than
     * two reads over half of them; reading a wide step in pieces computes what the narrower steps
     * did. */
    void read_pieces(RadCtx* c_, int64_t T) const { read_span(c_, T, 0, T); }
    /* The same with a boundary at `cut` (a checkpoint inside the step, RadBatch::ckpt_cut): rows
     * [0, cut) are read as a chunk of `cut` rows reads them, then [cut, T) on their own; 0 is
     * none. */
    void read_pieces(RadCtx* c_, int64_t T, int64_t cut) const {
        if (cut <= 0 || cut >= T) { read_span(c_, T, 0, T); return; }
        read_span(c_, T, 0, cut);
        read_span(c_, T, cut, T);
    }
    /* Rows [a, b) in pieces of Config::read_rows from `a`; one read where they fit in one. */
    void read_span(RadCtx* c_, int64_t T, int64_t a, int64_t b) const {
        const int64_t piece = c.read_rows;
        auto one = [&](int64_t r0, int64_t n) { read(c_, T, r0, n); };
        if (piece <= 0 || b - a <= piece) { one(a, b - a); return; }
        for (int64_t r0 = a; r0 < b; r0 += piece) one(r0, b - r0 < piece ? b - r0 : piece);
    }
};

inline int HyperConn::declare(RadBuilder* b, Names& nm, const Geom& geom, const char* name,
                              const Config& cfg, const Wire& wire, const Src& src) {
    g = geom; c = cfg; w = wire;
    if (c.hc <= 1 || c.lowrank <= 0 || g.n_embd <= 0) {
        fprintf(stderr, "radiance: %s: hc = %lld, lowrank = %lld -- a gated residual needs hc > 1 "
                        "and a positive waist\n",
                name, (long long)c.hc, (long long)c.lowrank);
        return RAD_E_INVAL;
    }
    if (!src.norm || !src.mix_down || !src.mix_up) return RAD_E_INVAL;
    /* The inject weight and the `inj` buffer must both be present or both absent. */
    if (c.inject && (!src.inject_w || !w.inj)) {
        fprintf(stderr, "radiance: %s: inject is on but %s is missing\n", name,
                src.inject_w ? "the inj buffer" : "block_inject_weight");
        return RAD_E_INVAL;
    }
    if (!c.inject && (src.inject_w || w.inj)) {
        fprintf(stderr, "radiance: %s: inject is off, so neither block_inject_weight nor an inj "
                        "buffer may be passed\n", name);
        return RAD_E_INVAL;
    }
    if (c.quant && (c.codes_i8 ? (!w.x.q8 || !w.x.s8) : (!w.x.q || !w.x.s))) return RAD_E_INVAL;
    /* A trunk whose int8 linears are stored rotated reads the rotated codes alone: `x`'s int8 pair
     * is then that pair (ActQ::q8_rot), and every reader of the block input -- the trunk's
     * projections and the rotated experts -- takes it. The read derives the rotated codes in its
     * plain codes' finisher, so the plain ones still have somewhere to go: a pair of this
     * connection's own that nothing reads. */
    xrot = c.quant && c.codes_i8 && w.x.q8_rot;
    if (xrot && c.rotate) {
        fprintf(stderr, "radiance: %s: the block input's own codes are the rotated ones "
                        "(ActQ::q8_rot), so there is no second rotated pair to ask for\n", name);
        return RAD_E_INVAL;
    }
    if (c.rotate && (!c.quant || !w.rq || !w.rs)) {
        fprintf(stderr, "radiance: %s: the rotated codes need the plain ones (quant) and the "
                        "rq/rs pair on the wire\n", name);
        return RAD_E_INVAL;
    }
    if (!w.h || !w.x.x) return RAD_E_INVAL;

    const int64_t HN = hn();

    /* Maps first: weight encodings are looked up through them. */
    const char* nn = nm.f("%s_norm.weight", name);
    const char* dn = nm.f("%s_down.weight", name);
    const char* un = nm.f("%s_up.weight", name);
    const char* in = nm.f("%s_inject.weight", name);
    RAD_ARCH_TRY(map_copy(b, nn, src.norm));
    RAD_ARCH_TRY(map_copy(b, dn, src.mix_down));
    RAD_ARCH_TRY(map_copy(b, un, src.mix_up));
    if (c.inject) RAD_ARCH_TRY(map_copy(b, in, src.inject_w));

    /* The mixing matrices are bf16 or E4M3 rows with a per-group scale (lowrank 320 is 2.5 scale
     * blocks, so 128x128 tiles do not fit). Each is declared over all its planes at the codes'
     * dtype; both must share one format for the read kernel. */
    uint32_t mdt = weight_codes_dtype(b, dn, RAD_BF16);
    if (weight_codes_dtype(b, un, RAD_BF16) != mdt || (mdt != RAD_BF16 && mdt != RAD_F8E4M3)) {
        fprintf(stderr, "radiance: %s: the mixing matrices are %s and %s; a connection reads both "
                        "as bf16 or both as E4M3 rows\n", name,
                rad_dtype_name(mdt), rad_dtype_name(weight_codes_dtype(b, un, RAD_BF16)));
        return RAD_E_DTYPE;
    }
    /* Strictly opt-in (default OFF) load-time BF16 -> E4M3 quantisation of HC mixing matrices.
     * Dynamic getenv (not cached static) so tests and per-engine runs stay isolated. */
    const char* hc_qe = std::getenv("RADIANCE_HC_QUANT_E4M3");
    const bool hc_quant_e4m3 = hc_qe && hc_qe[0] == '1' && !hc_qe[1];
    if (hc_quant_e4m3 && mdt == RAD_BF16 && c.hc >= 2 && c.hc <= 4
        && (g.n_embd % 512) == 0 && (c.lowrank % 64) == 0 && c.lowrank <= 512) {
        mdt = RAD_F8E4M3;
    }
    mix_e4m3 = mdt == RAD_F8E4M3;

    /* F32 like every norm gain in this tree. */
    w_norm = decl_w(b, nn, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_down = decl_w(b, dn, mdt, {c.lowrank, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_model());
    w_up   = decl_w(b, un, mdt, {HN, c.lowrank}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_model());
    if (c.inject)
        w_inj = decl_w(b, in, RAD_BF16, {c.hc, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
    if (!w_norm || !w_down || !w_up || (c.inject && !w_inj)) return RAD_E_INVAL;

    /* `inject` and `group` are declared as 0 when off, not omitted: kernel rows constrain them, and
     * an absent key fails every constraint.
     *
     * RAD_WEIGHTS expands to two arguments, so the weight list is built as an array. A missing
     * inject weight shortens the list; a zero weight handle would be a declaration failure. */
    const rad_weight wts[4] = { w_norm, w_down, w_up, w_inj };
    const int n_wts = c.inject ? 4 : 3;

    /* Outputs are x, inj?, codes?, scales?, rotated pair?. The write set is positional with
     * optional outputs at the tail, so an absent one shortens the list. */
    rad_buf wr[6] = { w.x.x, 0, 0, 0, 0, 0 };
    int n_wr = 1;
    if (c.inject) wr[n_wr++] = w.inj;
    if (xrot) {
        pq = decl_b(b, nm.f("%s.plain.q8", name), RAD_I8, { g.max_tok, g.n_embd });
        ps = decl_b(b, nm.f("%s.plain.s8", name), RAD_F32, { g.max_tok, scale_groups(g.n_embd) });
        if (!pq || !ps || w.x.g8 != RAD_SCALE_GROUP) return RAD_E_INVAL;
        wr[n_wr++] = pq;     wr[n_wr++] = ps;
        wr[n_wr++] = w.x.q8; wr[n_wr++] = w.x.s8;
    } else {
        if (c.quant)  { wr[n_wr++] = c.codes_i8 ? w.x.q8 : w.x.q; wr[n_wr++] = c.codes_i8 ? w.x.s8 : w.x.s; }
        if (c.rotate) { wr[n_wr++] = w.rq;  wr[n_wr++] = w.rs; }
    }

    op_read = RAD_OP(b, "hc_read",
                  RAD_PARAMS(RAD_RANGE("M", 1, c.read_rows > 0 && c.read_rows < g.max_tok
                                                   ? c.read_rows : g.max_tok),
                             RAD_INT("n", g.n_embd),
                             RAD_INT("hc", c.hc), RAD_INT("lowrank", c.lowrank),
                             RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                             RAD_F64("wadd", g.wadd), RAD_INT("inject", c.inject ? 1 : 0),
                             RAD_INT("group", c.quant ? RAD_SCALE_GROUP : 0),
                             RAD_INT("rotate", (c.rotate || xrot) ? 1 : 0),
                             RAD_STR("mix", mix_e4m3 ? "e4m3" : "bf16")),
                  wts, n_wts);
    if (!op_read) return RAD_E_INVAL;
    {
        const rad_buf rd[1] = { w.h };
        rad_op_reads (b, op_read, rd, 1);
        rad_op_writes(b, op_read, wr, n_wr);
    }
    for (int i = 0; i < 6; ++i) wr_[i] = wr[i];
    n_wr_ = n_wr;

    if (c.inject) {
        op_write = rw(b, RAD_OP(b, "hc_write",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_INT("hc", c.hc), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {w.x.x, w.inj, w.h}, {w.h});
        if (!op_write) return RAD_E_INVAL;
        /* An unresolved handle is 0, not an error: without the fused kernel the pair runs and
         * takes_ar() always answers no. At four ranks only the exact form exists, declared over the
         * decode and verify rows. `wire` 0 is stated, not omitted, because rows constrain it. */
        const int64_t ar_rows = ar_exact_write_rows(g);
        if (c.reduce && ar_rows >= 1)
            op_ar_write = rw(b, RAD_OP(b, "ar_hc_write",
                                RAD_PARAMS(RAD_RANGE("M", 1, ar_rows), RAD_INT("n", g.n_embd),
                                           RAD_INT("hc", c.hc), RAD_INT("world_size", g.world),
                                           RAD_STR("dtype", g.dtype), RAD_INT("wire", 0)),
                                RAD_NOWEIGHTS),
                             {w.x.x, w.inj, w.h}, {w.x.x, w.h});
        /* The rotated form at two ranks only: there is no four-rank form on that wire
         * (docs/OPS.md), and an unresolvable op would be reported at startup as an unservable
         * band. */
        if (op_ar_write && !g.wire_exact && g.world == 2)
            op_ar_write6 = rw(b, RAD_OP(b, "ar_hc_write",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                            RAD_INT("hc", c.hc), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", g.dtype), RAD_INT("wire", 6)),
                                 RAD_NOWEIGHTS),
                              {w.x.x, w.inj, w.h}, {w.x.x, w.h});
    }
    return RAD_OK;
}

inline int HyperConn::declare_gather(RadBuilder* b, const GatherSrc& src) {
    if (!op_ar_write || src.top_k <= 0 || !src.ye || !src.ew || !src.sorted) return RAD_OK;
    /* Two or four ranks. At four only the exact form exists (op_ar_write6 is 0). Other widths keep
     * the block's own gather and both bounds stay 0. */
    if (g.world != 2 && g.world != 4) return RAD_OK;
    const bool shared = src.sh && src.sg;
    gsrc = src;
    /* Up to one pass's rows, capped at the write's own bound (ar_exact_write_rows): prefill chunks
     * at two ranks, decode and verify steps at four. The kernel reads its slots from an LDS table
     * at decode and from an inverse table at a chunk. */
    int64_t rows = src.rows;
    const int64_t ar_rows = ar_exact_write_rows(g);
    if (rows > ar_rows) rows = ar_rows;
    if (rows < 1) return RAD_OK;
    const rad_buf rd[8] = { src.ye, src.ew, src.sorted, w.x.x, w.inj, w.h, src.sh, src.sg };
    const rad_buf wr[2] = { w.x.x, w.h };
    /* One op per wire, the rotated form only beside the rotated write. An unresolved handle is 0:
     * the block keeps its gather and that wire's bound stays 0. */
    op_ar_gather_write = RAD_OP(b, "ar_gather_hc_write",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                           RAD_INT("hc", c.hc), RAD_INT("top_k", src.top_k),
                                           RAD_INT("world_size", g.world),
                                           RAD_STR("dtype", g.dtype),
                                           RAD_STR("act", shared ? "sigmoid" : "none"),
                                           RAD_INT("wire", 0)),
                                RAD_NOWEIGHTS);
    if (op_ar_gather_write) {
        RAD_ARCH_TRY(rad_op_reads (b, op_ar_gather_write, rd, shared ? 8 : 6));
        RAD_ARCH_TRY(rad_op_writes(b, op_ar_gather_write, wr, 2));
        gather_rows = rows;
    }
    if (op_ar_write6) {
        op_ar_gather_write6 = RAD_OP(b, "ar_gather_hc_write",
                                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                                RAD_INT("hc", c.hc), RAD_INT("top_k", src.top_k),
                                                RAD_INT("world_size", g.world),
                                                RAD_STR("dtype", g.dtype),
                                                RAD_STR("act", shared ? "sigmoid" : "none"),
                                                RAD_INT("wire", 6)),
                                     RAD_NOWEIGHTS);
        if (op_ar_gather_write6) {
            RAD_ARCH_TRY(rad_op_reads (b, op_ar_gather_write6, rd, shared ? 8 : 6));
            RAD_ARCH_TRY(rad_op_writes(b, op_ar_gather_write6, wr, 2));
            gather_rows6 = rows;
        }
    }
    return RAD_OK;
}

/* Declared right after this connection's read, so the previous connection's gains stay live up to
 * it in declaration order. Uses RAD_OP_OPT + rad_op_resolved so backends without hc_write_read
 * (libbw, libhalo, libr3d, etc.) fall back cleanly to separate hc_write + hc_read with zero
 * device_holes() misses. Controlled by RADIANCE_HC_WREAD=0 (or RADIANCE_HC_WRITE_READ=0) for A/B. */
inline int HyperConn::declare_wread(RadBuilder* b, rad_buf inj_prev_, int64_t rows) {
    if (!c.inject || !inj_prev_ || inj_prev_ == w.inj || rows < 1) return RAD_OK;
    const char* ew = std::getenv("RADIANCE_HC_WREAD");
    if (ew && ew[0] == '0' && !ew[1]) return RAD_OK;
    const char* ew2 = std::getenv("RADIANCE_HC_WRITE_READ");
    if (ew2 && ew2[0] == '0' && !ew2[1]) return RAD_OK;
    if (!mix_e4m3) {
        const char* ebf = std::getenv("RADIANCE_BF16_HC_WREAD");
        if (ebf && ebf[0] == '0' && !ebf[1]) return RAD_OK;
        const char* em = std::getenv("RADIANCE_BF16_HC_MODE");
        if (em && (!std::strcmp(em, "0") || !std::strcmp(em, "off"))) return RAD_OK;
    }
    if (!rad_op_declared(b, "hc_write_read")) return RAD_OK;
    if (rows > g.max_tok) rows = g.max_tok;
    if (c.read_rows > 0 && rows > c.read_rows) rows = c.read_rows;
    const rad_weight wts[4] = { w_norm, w_down, w_up, w_inj };
    const rad_op cand = RAD_OP_OPT(b, "hc_write_read",
                                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                              RAD_INT("hc", c.hc), RAD_INT("lowrank", c.lowrank),
                                              RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                                              RAD_F64("wadd", g.wadd), RAD_INT("inject", 1),
                                              RAD_INT("group", c.quant ? RAD_SCALE_GROUP : 0),
                                              RAD_INT("rotate", (c.rotate || xrot) ? 1 : 0),
                                              RAD_STR("mix", mix_e4m3 ? "e4m3" : "bf16")),
                                   wts, 4);
    if (!cand || !rad_op_resolved(b, cand)) return RAD_OK;
    op_wread = cand;
    const rad_buf rd[3] = { w.h, w.x.x, inj_prev_ };
    rad_buf wr[7];
    for (int i = 0; i < n_wr_; ++i) wr[i] = wr_[i];
    wr[n_wr_] = w.h;
    RAD_ARCH_TRY(rad_op_reads (b, op_wread, rd, 3));
    RAD_ARCH_TRY(rad_op_writes(b, op_wread, wr, n_wr_ + 1));
    inj_prev   = inj_prev_;
    wread_rows = rows;
    return RAD_OK;
}

/* The previous connection's write and this read over rows [0, T) in one op; `x` holds the previous
 * block's output on entry (the buffer both connections share). */
inline void HyperConn::wread(RadCtx* c_, int64_t T) const {
    const int64_t HN = hn();
    RAD_ISSUE_N(c_, op_wread, T,
                brow_slice(w.h, 0, T, HN), RAD_W(w_norm), RAD_W(w_down), RAD_W(w_up),
                RAD_W(w_inj),
                brow_slice(w.x.x, 0, T, g.n_embd),
                brow_slice(w.inj, 0, T, c.hc),
                c.quant  ? brow_slice(xrot ? pq : c.codes_i8 ? w.x.q8 : w.x.q, 0, T,
                                      g.n_embd) : RAD_NONE,
                c.quant  ? brow_slice(xrot ? ps : c.codes_i8 ? w.x.s8 : w.x.s, 0, T,
                                      scale_groups(g.n_embd)) : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.q8 : w.rq, 0, T, g.n_embd)
                                   : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.s8 : w.rs, 0, T,
                                                scale_groups(g.n_embd)) : RAD_NONE,
                brow_slice(inj_prev, 0, T, c.hc));
}

inline void HyperConn::read(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const {
    (void)T;
    const int64_t HN = hn();
    RAD_ISSUE_N(c_, op_read, rows,
                brow_slice(w.h, r0, rows, HN), RAD_W(w_norm), RAD_W(w_down), RAD_W(w_up),
                c.inject ? RAD_W(w_inj) : RAD_NONE,
                brow_slice(w.x.x, r0, rows, g.n_embd),
                c.inject ? brow_slice(w.inj, r0, rows, c.hc) : RAD_NONE,
                c.quant  ? brow_slice(xrot ? pq : c.codes_i8 ? w.x.q8 : w.x.q, r0, rows,
                                      g.n_embd) : RAD_NONE,
                c.quant  ? brow_slice(xrot ? ps : c.codes_i8 ? w.x.s8 : w.x.s, r0, rows,
                                      scale_groups(g.n_embd)) : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.q8 : w.rq, r0, rows, g.n_embd)
                                   : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.s8 : w.rs, r0, rows,
                                                scale_groups(g.n_embd)) : RAD_NONE);
}

/* ================================================================== the control-vector projection
 *
 * A control vector is one unit direction per layer (a `controlvector` GGUF, core/cvec.h). For a
 * request that takes it, a steered layer's wide stream loses its component along that layer's
 * direction right after the feed-forward's write:
 *
 *     h[s] -= scale * (h[s] . v) * v        for each of the hc streams s
 *
 * This is llama.cpp's `--cvec-mode project`. The dot is per stream, not on the stream mean, as
 * llama.cpp's `mul_mat(v, cur)` over the [n_embd, hc, tokens] view reduces dim 0 alone.
 *
 * The switch is per request: `on` is a derived buffer of one int32 per row
 * (core/sched/derive.cpp, `projection_on_rows`), so a step that mixes a projected conversation
 * with a stock one projects only the rows that asked. The kernel neither reads nor writes a zero
 * row, and a pass with no row on issues nothing (RadBatch::control_vector). `scale` is the norm
 * the file stored for the layer times the package's own scale.
 *
 * One instance per layer; `declare` emits an op only where the vector steers, so a deployment
 * without a vector declares no op and no buffer. */
/* Conditional projection tail arena helpers matching core/cvec.h (zero ABI change). */
enum {
    HC_COND_MAX_SEQ_SLOTS = 256,
    HC_COND_HDR_ELEMS     = 16,
};
static inline int64_t hc_cond_align16(int64_t x) { return (x + 15ll) & ~15ll; }
static inline int64_t hc_cond_slot_stride(int64_t n) { return hc_cond_align16(HC_COND_HDR_ELEMS + 2 * n); }
static inline int64_t hc_cond_dir_elems(int64_t n_slots, int64_t n_layers, int64_t dir_w) {
    return hc_cond_align16(n_slots * n_layers * dir_w);
}
static inline int64_t hc_cond_tbl_elems(int64_t n_slots, int64_t n) {
    return n_slots * hc_cond_slot_stride(n);
}
static inline int64_t hc_cond_state_elems(int64_t n_slots) {
    return 2ll * HC_COND_MAX_SEQ_SLOTS * n_slots;
}

struct HcProject {
    rad_op       op = 0;          /* 0: this layer is not steered (or there is no vector) */
    const float* dir = nullptr;    /* this layer's row of the device direction table */
    const float* cond_tbl = nullptr;
    float*       cond_state = nullptr;
    rad_buf      on = 0;           /* [3, max_tok] or [6, max_tok] int32 */
    rad_buf      h = 0;            /* the model's wide stream */
    int64_t      n = 0, hc = 0, max_tok = 0, dir_w = 0;
    int64_t      layer_idx = 0, cond_slots = 0, cond_tbl_elems = 0, cond_state_elems = 0;

    bool steered() const { return op != 0; }

    /* The per-token switch, declared once per model as a derived buffer. 0 when the deployment has
     * no vector (or one of another width), which leaves every layer unsteered.
     * Rows 0..2 carry up to 3 stacked passes' switches; when conditional projection is enabled
     * (`(((uint64_t)cv->cast_max_slots >> 32) & 0xFFFFull) > 0`), rows 3..5 carry per-pass conditional flags. */
    static rad_buf declare_mask(RadBuilder* b, const char* name, const Geom& g,
                                const RadControlVector* cv) {
        if (!b || g.n_embd <= 0 || g.max_tok <= 0) return 0;
        if (!cv || !cv->dir || cv->n_layers <= 0) return 0;
        if (cv->n_embd != g.n_embd) {
            fprintf(stderr, "radiance: %s: the control vector is %lld wide and this model's "
                            "residual streams are %lld; not steering it\n",
                    name, (long long) cv->n_embd, (long long) g.n_embd);
            return 0;
        }
        const int64_t cond_n = (int64_t)(((uint64_t) cv->cast_max_slots >> 32) & 0xFFFFull);
        RadBufDecl d{};
        d.dtype    = RAD_I32;
        d.rank     = 2;
        d.shape[0] = cond_n > 0 ? 6 : 3;
        d.shape[1] = g.max_tok;
        d.kind     = RAD_BUF_DERIVED;
        d.domain   = RAD_DOMAIN_DEVICE;
        d.derive   = cond_n > 0 ? "projection_on_rows_cond" : "projection_on_rows";
        return rad_decl_buffer(b, name, &d);
    }

    /* `layer`'s projection, when the vector steers it. Called for every layer; the unsteered ones
     * (outside the file, outside the range, or no vector at all) declare nothing. `hc_streams` 1
     * is legal: the stream may be a plain bf16 residual (inkling2's) rather than a gated one,
     * and the kernel's per-stream loop is the identity at one stream. */
    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams) {
        if (!b || !mask || !stream || !cv || !cv->dir || hc_streams < 1) return RAD_OK;
        if (layer <= 0 || layer >= cv->n_layers || layer >= g.n_layer) return RAD_OK;
        const float scale = cv->scales ? cv->scales[(size_t) layer] : 0.0f;
        if (scale == 0.0f) return RAD_OK;

        n          = g.n_embd;
        hc         = hc_streams;
        max_tok    = g.max_tok;
        on         = mask;
        h          = stream;
        layer_idx  = layer;
        const bool per_stream = (hc_streams > 1) && ((cv->cast_flags & (1u << 14)) != 0);
        dir_w      = per_stream ? (hc * n) : n;
        dir        = cv->dir + (size_t) layer * (size_t) dir_w;
        cond_slots = (int64_t)(((uint64_t) cv->cast_max_slots >> 32) & 0xFFFFull);
        if (cond_slots > 0) {
            const int64_t dir_off = hc_cond_dir_elems(cond_slots, cv->n_layers, dir_w);
            cond_tbl_elems   = hc_cond_tbl_elems(cond_slots, n);
            cond_state_elems = hc_cond_state_elems(cond_slots);
            cond_tbl         = cv->dir + dir_off;
            cond_state       = const_cast<float*>(cv->dir) + dir_off + cond_tbl_elems;
        }

        op = rw(b, RAD_OP(b, "hc_project",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                              RAD_F64("scale", (double) scale),
                              RAD_INT("layer_idx", layer_idx), RAD_INT("cond_slots", cond_slots),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_project resolves to no kernel at n %lld, hc %lld -- "
                            "this rank cannot serve the control vector\n",
                    name, (long long) n, (long long) hc);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* Rows [r0, r0 + rows) of the stream. `RadBatch::control_vector` bits 0..2 select passes 1..3;
     * bit 4 (16) indicates at least one pass uses conditional projection gating. */
    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 7)) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        const bool use_cond = (cond_slots > 0 && cond_tbl && cond_state &&
                               (batch->control_vector & 16));
        for (int p = 0; p < 3; ++p) {
            if (!(batch->control_vector & (1 << p))) continue;
            if (use_cond) {
                RAD_ISSUE_N(c_, op, rows,
                            brow_slice(h, r0, rows, hc * n),
                            praw(dir, RAD_F32, dir_w),
                            praw(mask + (int64_t)p * max_tok + r0, RAD_I32, rows),
                            praw(mask + (int64_t)(3 + p) * max_tok + r0, RAD_I32, rows),
                            praw(cond_tbl, RAD_F32, cond_tbl_elems),
                            praw(cond_state, RAD_F32, cond_state_elems));
            } else {
                RAD_ISSUE_N(c_, op, rows,
                            brow_slice(h, r0, rows, hc * n),
                            praw(dir, RAD_F32, dir_w),
                            praw(mask + (int64_t)p * max_tok + r0, RAD_I32, rows));
            }
        }
    }
};

/* CAST v3+ shared zero-ABI-break constants matching core/cvec.h. */
static inline int hc_cast_ood_code_to_rank(uint32_t code) {
    static const int kTbl[8] = { 0, 4, 8, 16, 32, 48, 64, 128 };
    return kTbl[code & 7u];
}
enum {
    HC_CAST_MAX_SLOTS        = 256,
    HC_CAST_PER_TOK_CAP      = 4096,
    HC_CAST_MAX_GATES        = 4,
    HC_CAST_GATE_HDR_ELEMS   = 80,
    HC_CAST_SEQ_BYTES        = (HC_CAST_MAX_SLOTS + HC_CAST_PER_TOK_CAP) * 4, /* 17408 */
    HC_CAST_OOD_OFF_BYTES    = HC_CAST_SEQ_BYTES,
    HC_CAST_OOD_BYTES        = HC_CAST_MAX_SLOTS * 4,                         /* 1024 */
    HC_CAST_GSTATE_OFF_BYTES = HC_CAST_OOD_OFF_BYTES + HC_CAST_OOD_BYTES,
    HC_CAST_GSTATE_BYTES     = HC_CAST_MAX_SLOTS * HC_CAST_MAX_GATES * 2 * 4, /* 8192 */
    HC_CAST_GSCORE_OFF_BYTES = HC_CAST_GSTATE_OFF_BYTES + HC_CAST_GSTATE_BYTES,
    HC_CAST_GSCORE_BYTES     = HC_CAST_PER_TOK_CAP * HC_CAST_MAX_GATES * 4,   /* 65536 */
    HC_CAST_GU_OFF_BYTES     = HC_CAST_GSCORE_OFF_BYTES + HC_CAST_GSCORE_BYTES,
    HC_CAST_GU_BYTES         = HC_CAST_PER_TOK_CAP * HC_CAST_MAX_GATES * 4,   /* 65536 */
    HC_CAST_GTBL_OFF_BYTES   = HC_CAST_GU_OFF_BYTES + HC_CAST_GU_BYTES,
};

/* Zero-ABI-change host tap descriptor for opt-in --cognitive-softshield (mirrors
 * SoftShieldTapDesc / kSoftShieldTapRt* in core/cvec_softshield.h). Active ONLY when bit 63
 * of `cv->cast_max_slots` is set and magic matches `HC_SOFTSHIELD_TAP_MAGIC`.
 * Runtime handshake uses a plain `int64_t[HC_SOFTSHIELD_TAP_RT_ELEMS]` array accessed uniformly
 * as `int64_t` across core and arch plugins (zero strict-aliasing UB even under LTO). */
inline constexpr uint32_t HC_SOFTSHIELD_TAP_MAGIC = 0x53534854u; /* "THSS" */

enum {
    HC_SOFTSHIELD_TAP_RT_BOUND     = 0,
    HC_SOFTSHIELD_TAP_RT_DTYPE     = 1,
    HC_SOFTSHIELD_TAP_RT_HC        = 2,
    HC_SOFTSHIELD_TAP_RT_N_EMBD    = 3,
    HC_SOFTSHIELD_TAP_RT_ROW_BYTES = 4,
    HC_SOFTSHIELD_TAP_RT_COPY_ERR  = 5,
    HC_SOFTSHIELD_TAP_RT_ELEMS     = 6,
};

struct HcSoftShieldTapDesc {
    uint32_t magic;
    int32_t  layer_idx;
    int32_t  max_rows;
    int32_t  d_model;
    int64_t  n_embd;
    int64_t  max_row_bytes;
    void*    tap_dev;
    int64_t* rt;
};
static_assert(std::is_trivial<HcSoftShieldTapDesc>::value &&
              std::is_standard_layout<HcSoftShieldTapDesc>::value,
              "HcSoftShieldTapDesc must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(HcSoftShieldTapDesc) == 48,
              "HcSoftShieldTapDesc layout mismatch on 64-bit");
static_assert(offsetof(HcSoftShieldTapDesc, magic)         == 0);
static_assert(offsetof(HcSoftShieldTapDesc, layer_idx)     == 4);
static_assert(offsetof(HcSoftShieldTapDesc, max_rows)      == 8);
static_assert(offsetof(HcSoftShieldTapDesc, d_model)       == 12);
static_assert(offsetof(HcSoftShieldTapDesc, n_embd)        == 16);
static_assert(offsetof(HcSoftShieldTapDesc, max_row_bytes) == 24);
static_assert(offsetof(HcSoftShieldTapDesc, tap_dev)       == 32);
static_assert(sizeof(void*) != 8 || offsetof(HcSoftShieldTapDesc, rt) == 40);

inline bool hc_cast_read_softshield_tap(const RadControlVector* cv, HcSoftShieldTapDesc* out) {
    if (!cv || !out || !cv->scales || cv->n_layers <= 0) return false;
    if ((((uint64_t) cv->cast_max_slots) & (1ull << 63)) == 0ull) return false;
    uint32_t magic = 0u;
    std::memcpy(&magic, cv->scales + (size_t) cv->n_layers, sizeof(magic));
    if (magic == HC_SOFTSHIELD_TAP_MAGIC) {
        HcSoftShieldTapDesc desc{};
        std::memcpy(&desc, cv->scales + (size_t) cv->n_layers, sizeof(desc));
        if (desc.layer_idx < 1 || desc.layer_idx >= cv->n_layers) return false;
        *out = desc;
        return true;
    }
#ifdef RAD_OMNI_ONLY
    if (magic == 0x54584543u /* "CEXT" LE */) {
        uint32_t hdr[4] = {};
        std::memcpy(hdr, cv->scales + (size_t) cv->n_layers, sizeof(hdr));
        if (hdr[1] != 1u || (hdr[2] & 1u) == 0u) return false;
        HcSoftShieldTapDesc desc{};
        std::memcpy(&desc,
                    reinterpret_cast<const char*>(cv->scales + (size_t) cv->n_layers) + 16,
                    sizeof(desc));
        if (desc.magic != HC_SOFTSHIELD_TAP_MAGIC || desc.layer_idx < 1 ||
            desc.layer_idx >= cv->n_layers)
            return false;
        *out = desc;
        return true;
    }
#endif
    return false;
}

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY -- DO NOT UPSTREAM: Activity-Routed DFlash2 Control Vectors (`draft_cvec`)
 * Zero-ABI-break extension trailer ("CEXT" + "DFCV") mirroring `DraftCvecDesc` / `CvecExtTrailer`
 * in `core/cvec.h`. Always read via `std::memcpy` (zero alignment UB regardless of `n_layers`). */
inline constexpr uint32_t HC_CVEC_EXT_MAGIC   = 0x54584543u; /* "CEXT" LE */
inline constexpr uint32_t HC_DRAFT_CVEC_MAGIC = 0x56434644u; /* "DFCV" LE */
inline constexpr int      HC_DRAFT_MAX_STEPS  = 32;

struct alignas(8) HcDraftCvecDesc {
    uint32_t       magic;                            /* HC_DRAFT_CVEC_MAGIC ("DFCV") */
    uint32_t       flags;                            /* bit 0=has_cast, bit 1=has_manual */
    int32_t        n_draft_layers;                   /* L_D in [1, 8]; sel_h site == L_D */
    int32_t        site_first;                       /* Phase 2A: L_D */
    int32_t        site_last;                        /* Phase 2A: L_D */
    int32_t        n_sites;                          /* site_last - site_first + 1 (Phase 2A: 1) */
    int32_t        n_routes;                         /* CAST trunk routes R (0 if manual-only) */
    int32_t        n_experts;                        /* CAST draft experts E_d (0 if manual-only) */
    int32_t        n_slots;                          /* fixed slot table capacity S_d */
    int32_t        pad0;
    int64_t        n_embd;                           /* must equal drafter g.n_embd */
    const float*   cast_dir;                         /* device [n_sites, E_d, n_embd] f32 */
    const int32_t* cast_rmap;                        /* device [R * 3] i32 */
    const float*   slot_dir;                         /* device [n_sites, n_slots, n_embd] f32 (site-major) */
    float          pos_scale[HC_DRAFT_MAX_STEPS];    /* inline host copy, never dangling */
};
static_assert(std::is_trivial<HcDraftCvecDesc>::value &&
              std::is_standard_layout<HcDraftCvecDesc>::value,
              "HcDraftCvecDesc must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(HcDraftCvecDesc) == 200,
              "HcDraftCvecDesc layout must be 200 bytes on 64-bit");
static_assert(offsetof(HcDraftCvecDesc, magic)          == 0);
static_assert(offsetof(HcDraftCvecDesc, flags)          == 4);
static_assert(offsetof(HcDraftCvecDesc, n_draft_layers) == 8);
static_assert(offsetof(HcDraftCvecDesc, site_first)     == 12);
static_assert(offsetof(HcDraftCvecDesc, site_last)      == 16);
static_assert(offsetof(HcDraftCvecDesc, n_sites)        == 20);
static_assert(offsetof(HcDraftCvecDesc, n_routes)       == 24);
static_assert(offsetof(HcDraftCvecDesc, n_experts)      == 28);
static_assert(offsetof(HcDraftCvecDesc, n_slots)        == 32);
static_assert(offsetof(HcDraftCvecDesc, pad0)           == 36);
static_assert(offsetof(HcDraftCvecDesc, n_embd)         == 40);
static_assert(offsetof(HcDraftCvecDesc, cast_dir)       == 48);
static_assert(sizeof(void*) != 8 || offsetof(HcDraftCvecDesc, cast_rmap) == 56);
static_assert(sizeof(void*) != 8 || offsetof(HcDraftCvecDesc, slot_dir)  == 64);
static_assert(sizeof(void*) != 8 || offsetof(HcDraftCvecDesc, pos_scale) == 72);

struct alignas(8) HcCvecExtTrailer {
    uint32_t            magic;      /* HC_CVEC_EXT_MAGIC ("CEXT") */
    uint32_t            version;    /* 1 */
    uint32_t            flags;      /* bit 0=has_softshield, bit 1=has_draft_cvec */
    uint32_t            pad0;
    HcSoftShieldTapDesc softshield; /* 48 B */
    HcDraftCvecDesc     draft_cvec; /* 200 B */
};
static_assert(std::is_trivial<HcCvecExtTrailer>::value &&
              std::is_standard_layout<HcCvecExtTrailer>::value,
              "HcCvecExtTrailer must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(HcCvecExtTrailer) == 264,
              "HcCvecExtTrailer layout must be 264 bytes on 64-bit");
static_assert(offsetof(HcCvecExtTrailer, magic)      == 0);
static_assert(offsetof(HcCvecExtTrailer, version)    == 4);
static_assert(offsetof(HcCvecExtTrailer, flags)      == 8);
static_assert(offsetof(HcCvecExtTrailer, pad0)       == 12);
static_assert(offsetof(HcCvecExtTrailer, softshield) == 16);
static_assert(sizeof(void*) != 8 || offsetof(HcCvecExtTrailer, draft_cvec) == 64);

inline bool hc_read_draft_cvec(const RadControlVector* cv, HcDraftCvecDesc* out) {
    if (!cv || !out || !cv->scales || cv->n_layers <= 0) return false;
    if ((((uint64_t) cv->cast_max_slots) & (1ull << 63)) == 0ull) return false;
    uint32_t magic = 0u;
    std::memcpy(&magic, cv->scales + (size_t) cv->n_layers, sizeof(magic));
    if (magic != HC_CVEC_EXT_MAGIC) return false;
    HcCvecExtTrailer ext{};
    std::memcpy(&ext, cv->scales + (size_t) cv->n_layers, sizeof(ext));
    if (ext.version != 1u || (ext.flags & 2u) == 0u) return false;
    const HcDraftCvecDesc& d = ext.draft_cvec;
    if (d.magic != HC_DRAFT_CVEC_MAGIC) return false;
    if ((d.flags & ~3u) != 0u || (d.flags & 3u) == 0u) return false;
    if (d.n_draft_layers < 1 || d.n_draft_layers > 8) return false;
    if (d.site_first != d.n_draft_layers || d.site_last != d.n_draft_layers || d.n_sites != 1)
        return false;
    if (d.n_embd <= 0) return false;
    if (d.n_routes < 0 || d.n_routes > 16 || d.n_experts < 0 || d.n_experts > 16) return false;
    if (d.n_slots < 0 || d.n_slots > 64) return false;
    if ((d.flags & 1u) != 0u) {
        const int64_t max_slots = cv->cast_max_slots & 0xFFFFFFFFll;
        if (d.n_routes <= 0 || d.n_experts <= 0 || !d.cast_dir || !d.cast_rmap ||
            !cv->cast_seq_route || max_slots <= 0 ||
            (cv->cast_n_routes > 0 && d.n_routes != cv->cast_n_routes))
            return false;
    }
    if ((d.flags & 2u) != 0u) {
        if (d.n_slots <= 0 || !d.slot_dir) return false;
    }
    *out = d;
    return true;
}

/* DFlash2 post-final-norm `sel_h` CAST route-steered injection reusing existing `hc_cast_add`
 * (`hc = 1`, `inject_mode = 0`, `n_gates = 0`, `post_router = 1`, zero new GPU kernels). */
struct HcDraftCastAdd {
    rad_op         op         = 0;
    const float*   dir        = nullptr;
    const int32_t* rmap       = nullptr;
    const int32_t* seq_route  = nullptr;
    rad_buf        on         = 0;
    rad_buf        h          = 0;
    int64_t        n          = 0;
    int64_t        n_routes   = 0;
    int64_t        n_experts  = 0;
    int64_t        max_slots  = 0;
    int64_t        rmap_elems = 0;

    bool steered() const { return op != 0; }

    static rad_buf declare_mask(RadBuilder* b, const char* name, int64_t srows, int64_t n_embd,
                                const RadControlVector* cv) {
        if (!b || srows <= 0 || n_embd <= 0) return 0;
        HcDraftCvecDesc dcv{};
        if (!hc_read_draft_cvec(cv, &dcv)) return 0;
        if ((dcv.flags & 1u) == 0u || dcv.n_embd != n_embd ||
            !dcv.cast_dir || !dcv.cast_rmap || !cv->cast_seq_route ||
            dcv.n_routes <= 0 || dcv.n_experts <= 0)
            return 0;
        RadBufDecl d{};
        d.dtype    = RAD_I32;
        d.rank     = 1;
        d.shape[0] = srows;
        d.kind     = RAD_BUF_DERIVED;
        d.domain   = RAD_DOMAIN_DEVICE;
        d.derive   = "draft_cast_on_srows";
        return rad_decl_buffer(b, name, &d);
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t srows, int64_t site,
                const RadControlVector* cv, rad_buf mask, rad_buf sel_h) {
        if (!b || !mask || !sel_h || !cv || srows <= 0) return RAD_OK;
        HcDraftCvecDesc dcv{};
        if (!hc_read_draft_cvec(cv, &dcv) || (dcv.flags & 1u) == 0u) return RAD_OK;
        if (dcv.n_embd != g.n_embd || dcv.n_draft_layers != g.n_layer) return RAD_OK;
        if (site < dcv.site_first || site > dcv.site_last) return RAD_OK;
        if (!dcv.cast_dir || !dcv.cast_rmap || !cv->cast_seq_route ||
            dcv.n_routes <= 0 || dcv.n_experts <= 0)
            return RAD_OK;

        const int64_t site_off = site - dcv.site_first;
        n          = g.n_embd;
        n_routes   = dcv.n_routes;
        n_experts  = dcv.n_experts;
        max_slots  = cv->cast_max_slots & 0xFFFFFFFFll;
        dir        = dcv.cast_dir + (size_t) site_off * (size_t)(n_experts * n);
        rmap       = dcv.cast_rmap;
        rmap_elems = n_routes * 3;
        seq_route  = cv->cast_seq_route;
        on         = mask;
        h          = sel_h;

        op = rw(b, RAD_OP(b, "hc_cast_add",
                   RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", n), RAD_INT("hc", 1),
                              RAD_INT("n_routes", n_routes), RAD_INT("n_experts", n_experts),
                              RAD_INT("max_slots", max_slots), RAD_INT("post_router", 1),
                              RAD_INT("inject_mode", 0), RAD_F64("target_proj", 0.0),
                              RAD_INT("layer_idx", 0), RAD_INT("n_gates", 0),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_cast_add resolves to no kernel for draft_cvec\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t S) const {
        if (!op || !batch || !(batch->control_vector & 8) || S <= 0) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        RAD_ISSUE_N(c_, op, S,
                    brows(h, S),
                    praw(dir, RAD_F32, n_experts * n),
                    praw(rmap, RAD_I32, rmap_elems),
                    praw(seq_route, RAD_I32, max_slots),
                    praw(mask, RAD_I32, S),
                    praw(seq_route, RAD_I32, 0),
                    RAD_NONE,
                    RAD_NONE);
    }
};

/* DFlash2 post-final-norm `sel_h` manual-profile injection reusing existing `hc_project`
 * (`hc = 1`, additive mode `on = -(1 + slot * n_embd)`, `cond_slots = 0`, `scale = 1.0`). */
struct HcDraftProjAdd {
    rad_op       op      = 0;
    const float* dir     = nullptr; /* site-major `slot_dir + (site - site_first) * n_slots * n` */
    rad_buf      on      = 0;       /* [3, srows] int32 */
    rad_buf      h       = 0;       /* sel_h */
    int64_t      n       = 0;
    int64_t      max_tok = 0;       /* == srows (pass stride in `on`) */

    bool steered() const { return op != 0; }

    static rad_buf declare_mask(RadBuilder* b, const char* name, int64_t srows, int64_t n_embd,
                                const RadControlVector* cv) {
        if (!b || srows <= 0 || n_embd <= 0) return 0;
        HcDraftCvecDesc dcv{};
        if (!hc_read_draft_cvec(cv, &dcv)) return 0;
        if ((dcv.flags & 2u) == 0u || dcv.n_embd != n_embd ||
            !dcv.slot_dir || dcv.n_slots <= 0)
            return 0;
        RadBufDecl d{};
        d.dtype    = RAD_I32;
        d.rank     = 2;
        d.shape[0] = 3;
        d.shape[1] = srows;
        d.kind     = RAD_BUF_DERIVED;
        d.domain   = RAD_DOMAIN_DEVICE;
        d.derive   = "draft_proj_on_srows";
        return rad_decl_buffer(b, name, &d);
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t srows, int64_t site,
                const RadControlVector* cv, rad_buf mask, rad_buf sel_h) {
        if (!b || !mask || !sel_h || !cv || srows <= 0) return RAD_OK;
        HcDraftCvecDesc dcv{};
        if (!hc_read_draft_cvec(cv, &dcv) || (dcv.flags & 2u) == 0u) return RAD_OK;
        if (dcv.n_embd != g.n_embd || dcv.n_draft_layers != g.n_layer) return RAD_OK;
        if (site < dcv.site_first || site > dcv.site_last) return RAD_OK;
        if (!dcv.slot_dir || dcv.n_slots <= 0) return RAD_OK;

        const int64_t site_off = site - dcv.site_first;
        n       = g.n_embd;
        max_tok = srows;
        dir     = dcv.slot_dir + (size_t) site_off * (size_t) dcv.n_slots * (size_t) n;
        on      = mask;
        h       = sel_h;

        op = rw(b, RAD_OP(b, "hc_project",
                   RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", n), RAD_INT("hc", 1),
                              RAD_F64("scale", 1.0), RAD_INT("layer_idx", 0),
                              RAD_INT("cond_slots", 0), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_project resolves to no kernel for draft_cvec\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t S) const {
        if (!op || !batch || !(batch->control_vector & 7) || S <= 0) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        for (int p = 0; p < 3; ++p) {
            if (!(batch->control_vector & (1 << p))) continue;
            /* Matches trunk HcProject::step() & hc_project operand-1 shape contract ({n}):
             * kernels with RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD index
             * `dir + (-on[r] - 1)` across the contiguous `[1, n_slots, n]` site-major table. */
            RAD_ISSUE_N(c_, op, S,
                        brows(h, S),
                        praw(dir, RAD_F32, n),
                        praw(mask + (int64_t) p * max_tok, RAD_I32, S));
        }
    }
};

/* Env-gated drafter-side capture for `RADIANCE_DFLASH_CAPTURE_FILE` (0% overhead when unset).
 * Captures pre-steering `sel_h`, optional global pre-rerank top-R candidates/logits, post-rerank
 * `cand`/`unary`, `hp`, and final proposed `tokens` (post-`op_couple` when coupling is on) on
 * rank 0 (`n_seq == 1`). */
inline bool hc_dflash_capture_on() {
    static const bool on = []() -> bool {
        const char* s = std::getenv("RADIANCE_DFLASH_CAPTURE_FILE");
        return s != nullptr && *s != '\0';
    }();
    return on;
}

inline constexpr uint32_t HC_DFLASH_CAP_DRAFT_MAGIC = 0x52444644u; /* "DFDR" LE */
inline constexpr uint32_t HC_DFLASH_CAP_FLAG_HAS_PRE_RERANK = 1u << 0;

struct alignas(8) HcDflashCapDraftHeader {
    uint32_t magic;             /* HC_DFLASH_CAP_DRAFT_MAGIC ("DFDR") */
    uint32_t version;           /* 1 */
    int32_t  step;
    int32_t  S;
    int32_t  n_embd;
    int32_t  top_w;             /* global pre-rerank width (0 when !(flags & HAS_PRE_RERANK)) */
    int32_t  sel_topk;          /* post-rerank candidate width (up to 32) */
    int32_t  sel_rank;          /* selector hidden projection width (e.g. 256) */
    int32_t  n_tokens_proposed; /* proposed token count */
    int32_t  dtype;             /* RAD_BF16 / RAD_F16 / RAD_F32 */
    int32_t  anchor_token;      /* batch->token_ids[0] */
    int32_t  base_pos;          /* batch->positions[0] for deterministic DFDR<->DFVR pairing */
    uint32_t flags;             /* bit 0 = HC_DFLASH_CAP_FLAG_HAS_PRE_RERANK */
    int32_t  reserved[3];
};
static_assert(sizeof(HcDflashCapDraftHeader) == 64, "HcDflashCapDraftHeader size");

struct HcDflashCapSnap {
    bool                 active         = false;
    bool                 has_pre_rerank = false;
    int32_t              step           = 0;
    int32_t              base_pos       = 0;
    int32_t              S              = 0;
    int32_t              n_embd         = 0;
    int32_t              dtype          = RAD_BF16;
    size_t               elem_bytes     = 2;
    int32_t              anchor_token   = -1;
    int32_t              pre_top_w      = 0;
    std::vector<uint8_t> sel_h_raw;
    std::vector<int32_t> pre_cand;
    std::vector<float>   pre_unary;
};

inline bool hc_dflash_capture_write_atomic(const char* path, const void* data, size_t bytes) {
    static std::mutex mu;
    static bool failed = false;
    std::lock_guard<std::mutex> lk(mu);
    if (failed || !path || !*path || !data || bytes == 0) return false;
    FILE* fp = std::fopen(path, "ab");
    if (!fp) {
        fprintf(stderr, "radiance: RADIANCE_DFLASH_CAPTURE_FILE: fopen('%s') failed: %s\n",
                path, std::strerror(errno));
        failed = true;
        return false;
    }
#ifdef __linux__
    (void) flock(fileno(fp), LOCK_EX);
#endif
    const size_t nw = std::fwrite(data, 1, bytes, fp);
    const int fl = std::fflush(fp);
#ifdef __linux__
    (void) flock(fileno(fp), LOCK_UN);
#endif
    const int cl = std::fclose(fp);
    if (nw != bytes || fl != 0 || cl != 0) {
        fprintf(stderr, "radiance: RADIANCE_DFLASH_CAPTURE_FILE: write('%s', %zu B) failed "
                "(wrote=%zu, fflush=%d, fclose=%d, errno=%s); disabling further capture writes\n",
                path, bytes, nw, fl, cl, std::strerror(errno));
        failed = true;
        return false;
    }
    return true;
}

inline void hc_dflash_capture_begin(RadCtx* c_, const RadBatch* batch, int64_t S, int64_t n_embd,
                                    const char* dtype_s, rad_buf sel_h, HcDflashCapSnap* snap) {
    if (!snap) return;
    snap->active = false;
    snap->has_pre_rerank = false;
    snap->pre_top_w = 0;
    if (!hc_dflash_capture_on() || !c_ || !batch || S <= 0 || n_embd <= 0) return;
    if (rad_rank(c_) != 0 || batch->n_seq != 1) return;
    const void* p = rad_buf_ptr(c_, sel_h);
    if (!p) return;
    int32_t dt = RAD_BF16;
    size_t eb = 2u;
    if (dtype_s && std::strcmp(dtype_s, "f32") == 0)      { dt = RAD_F32; eb = 4u; }
    else if (dtype_s && std::strcmp(dtype_s, "f16") == 0) { dt = RAD_F16; eb = 2u; }
    const size_t nbytes = (size_t) S * (size_t) n_embd * eb;
    snap->sel_h_raw.resize(nbytes);
    if (rad_memcpy_async(snap->sel_h_raw.data(), p, (int64_t) nbytes, rad_stream(c_)) < 0)
        return;
    int32_t anchor = -1;
    int32_t bpos = 0;
    if (batch->token_ids)
        (void) rad_memcpy_async(&anchor, batch->token_ids, sizeof(int32_t), rad_stream(c_));
    if (batch->positions)
        (void) rad_memcpy_async(&bpos, batch->positions, sizeof(int32_t), rad_stream(c_));
    if (rad_stream_sync(rad_stream(c_)) < 0) return;
    snap->active       = true;
    snap->step         = batch->step;
    snap->base_pos     = bpos;
    snap->S            = (int32_t) S;
    snap->n_embd       = (int32_t) n_embd;
    snap->dtype        = dt;
    snap->elem_bytes   = eb;
    snap->anchor_token = anchor;
}

inline void hc_dflash_capture_pre_rerank(RadCtx* c_, int64_t S, int64_t top_w,
                                         rad_buf cand, rad_buf unary, HcDflashCapSnap* snap) {
    if (!snap || !snap->active || !c_ || S <= 0 || top_w <= 0) return;
    snap->has_pre_rerank = false;
    snap->pre_top_w = 0;
    const void* pc = rad_buf_ptr(c_, cand);
    const void* pu = rad_buf_ptr(c_, unary);
    if (!pc || !pu) return;
    const size_t cnt = (size_t) S * (size_t) top_w;
    snap->pre_cand.resize(cnt);
    snap->pre_unary.resize(cnt);
    const int r1 = rad_memcpy_async(snap->pre_cand.data(), pc, (int64_t)(cnt * sizeof(int32_t)),
                                    rad_stream(c_));
    const int r2 = (r1 >= 0)
                       ? rad_memcpy_async(snap->pre_unary.data(), pu, (int64_t)(cnt * sizeof(float)),
                                          rad_stream(c_))
                       : -1;
    const int sy = (r1 >= 0) ? rad_stream_sync(rad_stream(c_)) : 0;
    if (r1 < 0 || r2 < 0 || sy < 0) {
        snap->pre_cand.clear();
        snap->pre_unary.clear();
        snap->pre_top_w = 0;
        snap->has_pre_rerank = false;
        return;
    }
    snap->pre_top_w = (int32_t) top_w;
    snap->has_pre_rerank = true;
}

inline void hc_dflash_capture_finish(RadCtx* c_, int64_t S, int64_t cand_pitch, int64_t sel_topk,
                                     int64_t sel_rank, int64_t n_tokens,
                                     rad_buf cand, rad_buf unary, rad_buf hp, rad_buf tokens,
                                     HcDflashCapSnap* snap) {
    if (!snap || !snap->active || !c_ || S <= 0 || sel_topk <= 0 || sel_rank <= 0 || n_tokens <= 0)
        return;
    snap->active = false;
    static const char* const cap_path = std::getenv("RADIANCE_DFLASH_CAPTURE_FILE");
    if (!cap_path || !*cap_path) return;
    const void* pc = rad_buf_ptr(c_, cand);
    const void* pu = rad_buf_ptr(c_, unary);
    const void* ph = rad_buf_ptr(c_, hp);
    const void* pt = rad_buf_ptr(c_, tokens);
    if (!pc || !pu || !ph || !pt) return;

    const int64_t cp = cand_pitch >= sel_topk ? cand_pitch : sel_topk;
    std::vector<int32_t> cand_all((size_t) S * (size_t) cp);
    std::vector<float>   unary_all((size_t) S * (size_t) cp);
    std::vector<uint8_t> hp_raw((size_t) S * (size_t) sel_rank * snap->elem_bytes);
    std::vector<int32_t> toks((size_t) n_tokens);
    const int r1 = rad_memcpy_async(cand_all.data(), pc,
                                    (int64_t)(cand_all.size() * sizeof(int32_t)), rad_stream(c_));
    const int r2 = (r1 >= 0)
                       ? rad_memcpy_async(unary_all.data(), pu,
                                          (int64_t)(unary_all.size() * sizeof(float)), rad_stream(c_))
                       : -1;
    const int r3 = (r2 >= 0)
                       ? rad_memcpy_async(hp_raw.data(), ph, (int64_t) hp_raw.size(), rad_stream(c_))
                       : -1;
    const int r4 = (r3 >= 0)
                       ? rad_memcpy_async(toks.data(), pt, (int64_t)(toks.size() * sizeof(int32_t)),
                                          rad_stream(c_))
                       : -1;
    const int sy = (r1 >= 0) ? rad_stream_sync(rad_stream(c_)) : 0;
    if (r1 < 0 || r2 < 0 || r3 < 0 || r4 < 0 || sy < 0)
        return;

    std::vector<int32_t> cand_k((size_t) S * (size_t) sel_topk);
    std::vector<float>   unary_k((size_t) S * (size_t) sel_topk);
    for (int64_t r = 0; r < S; ++r) {
        std::memcpy(cand_k.data() + (size_t) r * (size_t) sel_topk,
                    cand_all.data() + (size_t) r * (size_t) cp,
                    (size_t) sel_topk * sizeof(int32_t));
        std::memcpy(unary_k.data() + (size_t) r * (size_t) sel_topk,
                    unary_all.data() + (size_t) r * (size_t) cp,
                    (size_t) sel_topk * sizeof(float));
    }
    const bool have_pre = snap->has_pre_rerank && snap->pre_top_w > 0 &&
                          snap->pre_cand.size() == (size_t) S * (size_t) snap->pre_top_w &&
                          snap->pre_unary.size() == (size_t) S * (size_t) snap->pre_top_w;
    const int32_t top_w = have_pre ? snap->pre_top_w : 0;

    HcDflashCapDraftHeader hdr{};
    hdr.magic             = HC_DFLASH_CAP_DRAFT_MAGIC;
    hdr.version           = 1u;
    hdr.step              = snap->step;
    hdr.S                 = snap->S;
    hdr.n_embd            = snap->n_embd;
    hdr.top_w             = top_w;
    hdr.sel_topk          = (int32_t) sel_topk;
    hdr.sel_rank          = (int32_t) sel_rank;
    hdr.n_tokens_proposed = (int32_t) n_tokens;
    hdr.dtype             = snap->dtype;
    hdr.anchor_token      = snap->anchor_token;
    hdr.base_pos          = snap->base_pos;
    hdr.flags             = have_pre ? HC_DFLASH_CAP_FLAG_HAS_PRE_RERANK : 0u;

    const size_t pre_c_bytes = have_pre ? (snap->pre_cand.size() * sizeof(int32_t)) : 0u;
    const size_t pre_u_bytes = have_pre ? (snap->pre_unary.size() * sizeof(float)) : 0u;
    const size_t ck_bytes    = cand_k.size() * sizeof(int32_t);
    const size_t uk_bytes    = unary_k.size() * sizeof(float);
    const size_t tok_bytes   = toks.size() * sizeof(int32_t);
    std::vector<uint8_t> pkt;
    pkt.reserve(sizeof(hdr) + snap->sel_h_raw.size() + pre_c_bytes + pre_u_bytes +
                ck_bytes + uk_bytes + hp_raw.size() + tok_bytes);
    auto append_bytes = [&pkt](const void* src, size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(src);
        pkt.insert(pkt.end(), p, p + n);
    };
    append_bytes(&hdr, sizeof(hdr));
    append_bytes(snap->sel_h_raw.data(), snap->sel_h_raw.size());
    if (have_pre) {
        append_bytes(snap->pre_cand.data(), pre_c_bytes);
        append_bytes(snap->pre_unary.data(), pre_u_bytes);
    }
    append_bytes(cand_k.data(), ck_bytes);
    append_bytes(unary_k.data(), uk_bytes);
    append_bytes(hp_raw.data(), hp_raw.size());
    append_bytes(toks.data(), tok_bytes);
    (void) hc_dflash_capture_write_atomic(cap_path, pkt.data(), pkt.size());
}
#endif /* RAD_OMNI_ONLY */

inline int64_t hc_cast_softshield_layer(const RadControlVector* cv) {
    HcSoftShieldTapDesc desc{};
    return hc_cast_read_softshield_tap(cv, &desc) ? (int64_t) desc.layer_idx : -1;
}

/* Sequence-latched CAST router: runs ONCE per step at `cv->cast_router_layer` (e.g. L24) on rows
 * with `(on[r] & 0xF) == 1` (last prefill token) and latches `seq_route[slot]` on GPU. When
 * CAST v3+ PID gates are enabled (bit 28), also issues `hc_token_gate_eval` (strictly read-only
 * on committed `gate_state`). */
struct HcCastRoute {
    rad_op       op = 0;
    rad_op       op_gate = 0;
    const float* rtbl = nullptr;
    int32_t*     seq_route = nullptr;
    float*       ood_dist = nullptr;
    const float* gate_tbl = nullptr;
    const float* gate_state = nullptr;
    float*       gate_scores = nullptr;
    float*       gate_u = nullptr;
    rad_buf      on = 0;
    rad_buf      h = 0;
    int64_t      n = 0, hc = 0, n_routes = 0, max_slots = 0, rtbl_elems = 0;
    int64_t      ood_rank = 0, gate_tbl_elems = 0;
    /* Opt-in --cognitive-softshield target-layer residual tap (has_tap is set symmetrically on
     * every TP rank so wflush()/pipelined() stay rank-identical; tap_dev is non-null on rank 0). */
    bool     has_tap       = false;
    void*    tap_dev       = nullptr;
    int64_t* tap_rt        = nullptr;
    int64_t  tap_max_rows  = 0;
    int64_t  tap_row_bytes = 0;

    bool steered() const { return op != 0 || op_gate != 0 || has_tap || tap_dev != nullptr; }

    static rad_buf declare_mask(RadBuilder* b, const char* name, const Geom& g,
                                const RadControlVector* cv) {
        if (!b || g.n_embd <= 0 || g.max_tok <= 0) return 0;
        if (!cv || !(cv->cast_flags & 1u) || !cv->cast_router || !cv->cast_seq_route) return 0;
        if (cv->n_embd != g.n_embd) return 0;
        RadBufDecl d{};
        d.dtype    = RAD_I32;
        d.rank     = 1;
        d.shape[0] = g.max_tok;
        d.kind     = RAD_BUF_DERIVED;
        d.domain   = RAD_DOMAIN_DEVICE;
        d.derive   = "cast_on_rows";
        return rad_decl_buffer(b, name, &d);
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams) {
        if (!b || !mask || !stream || !cv || !(cv->cast_flags & 1u) || hc_streams < 1) return RAD_OK;
        if (!cv->cast_router || !cv->cast_seq_route) return RAD_OK;
        const bool has_gates = (cv->cast_flags & (1u << 28)) != 0;
        const int64_t gate_layer_enc = (int64_t)(((uint64_t) cv->cast_max_slots >> 53) & 0x3FFull);
        const int64_t gate_layer     = gate_layer_enc > 0 ? gate_layer_enc : cv->cast_router_layer;
        const bool do_route = (layer == cv->cast_router_layer);
        const bool do_gate  = has_gates && (layer == gate_layer);
        HcSoftShieldTapDesc tap_desc{};
        const bool do_tap = hc_cast_read_softshield_tap(cv, &tap_desc) &&
                            (layer == (int64_t) tap_desc.layer_idx);
        if (!do_route && !do_gate && !do_tap) return RAD_OK;
        n          = g.n_embd;
        hc         = hc_streams;
        n_routes   = cv->cast_n_routes;
        max_slots  = cv->cast_max_slots & 0xFFFFFFFFll;
        ood_rank   = hc_cast_ood_code_to_rank(cv->cast_flags >> 29);
        const int64_t router_full_stream =
            (hc_streams > 1 && (((uint64_t) cv->cast_max_slots & (1ull << 48)) != 0)) ? 1 : 0;
        const int64_t ood_whiten_mode =
            (int64_t)(((uint64_t) cv->cast_max_slots >> 49) & 3ull);
        const bool gate_full_stream =
            (hc_streams > 1 && (((uint64_t) cv->cast_max_slots & (1ull << 51)) != 0));
        const bool gate_per_gate_mu =
            (((uint64_t) cv->cast_max_slots & (1ull << 52)) != 0);
        const bool ood_active = (ood_rank > 0) || (ood_whiten_mode > 0);
        const int64_t rw_dim = router_full_stream ? (hc * n) : n;
        rtbl_elems = (1 + n_routes) * rw_dim + 2 * n_routes +
                     (ood_active ? (1 + ood_rank * rw_dim + (ood_whiten_mode > 0 ? rw_dim : 0)) : 0);
        rtbl       = cv->cast_router;
        seq_route  = cv->cast_seq_route;
        on         = mask;
        h          = stream;
        uint8_t* seq_bytes = (uint8_t*) seq_route;
        ood_dist   = ood_active ? (float*)(seq_bytes + HC_CAST_OOD_OFF_BYTES) : nullptr;

        if (do_tap && tap_desc.max_rows > 0 && tap_desc.n_embd == n &&
            ((int64_t) tap_desc.d_model == n || (hc > 1 && (int64_t) tap_desc.d_model == hc * n))) {
            int32_t dt = -1;
            int64_t eb = 0;
            if (g.dtype && std::strcmp(g.dtype, "bf16") == 0)      { dt = RAD_BF16; eb = 2; }
            else if (g.dtype && std::strcmp(g.dtype, "f16") == 0)  { dt = RAD_F16;  eb = 2; }
            else if (g.dtype && std::strcmp(g.dtype, "f32") == 0)  { dt = RAD_F32;  eb = 4; }
            const int64_t rbytes = hc * n * eb;
            if (dt >= 0 && rbytes > 0 && rbytes <= tap_desc.max_row_bytes) {
                has_tap = true;
                if (tap_desc.tap_dev && tap_desc.rt) {
                    tap_dev       = tap_desc.tap_dev;
                    tap_rt        = tap_desc.rt;
                    tap_max_rows  = tap_desc.max_rows;
                    tap_row_bytes = rbytes;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_BOUND]     = 1;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_DTYPE]     = (int64_t) dt;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_HC]        = hc;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_N_EMBD]    = n;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_ROW_BYTES] = rbytes;
                    tap_rt[HC_SOFTSHIELD_TAP_RT_COPY_ERR]  = 0;
                }
            }
        }

        if (do_route) {
            const double soft_margin    = (double) ((cv->cast_flags >> 16) & 0xFFFu) * 0.001;
            const double top2_min_score = (double) ((cv->cast_flags >> 1) & 0xFFFu) * 0.001;
            op = rw(b, RAD_OP(b, "hc_cast_route",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                                  RAD_INT("n_routes", n_routes), RAD_INT("max_slots", max_slots),
                                  RAD_F64("min_margin", (double) cv->cast_min_margin),
                                  RAD_F64("soft_margin", soft_margin),
                                  RAD_F64("top2_min_score", top2_min_score),
                                  RAD_INT("ood_rank", ood_rank),
                                  RAD_INT("ood_whiten_mode", ood_whiten_mode),
                                  RAD_INT("router_full_stream", router_full_stream),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                   {h, mask}, {});
            if (!op) {
                fprintf(stderr, "radiance: %s: hc_cast_route resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }
        }
        if (do_gate) {
            const int64_t gw_dim = gate_full_stream ? (hc * n) : n;
            gate_state     = (const float*)(seq_bytes + HC_CAST_GSTATE_OFF_BYTES);
            gate_scores    = (float*)(seq_bytes + HC_CAST_GSCORE_OFF_BYTES);
            gate_u         = (float*)(seq_bytes + HC_CAST_GU_OFF_BYTES);
            gate_tbl       = (const float*)(seq_bytes + HC_CAST_GTBL_OFF_BYTES);
            gate_tbl_elems = HC_CAST_GATE_HDR_ELEMS +
                             (gate_per_gate_mu ? (2 * HC_CAST_MAX_GATES) : (1 + HC_CAST_MAX_GATES)) * gw_dim;
            op_gate = rw(b, RAD_OP(b, "hc_token_gate_eval",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                       RAD_INT("hc", hc), RAD_INT("n_gates", HC_CAST_MAX_GATES),
                                       RAD_INT("max_slots", HC_CAST_MAX_SLOTS),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                        {h, mask}, {});
            if (!op_gate) {
                fprintf(stderr, "radiance: %s: hc_token_gate_eval resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if ((!op && !op_gate && !tap_dev) || !batch || !(batch->control_vector & 8)) return;
        /* Opt-in --cognitive-softshield async D2D residual tap on rank 0 BEFORE cast_add (zero
         * mid-step sync, 100% graph-recordable, never calls rad_step_fail on one rank alone). */
        if (tap_dev && batch->draft_pass == 0 && batch->enc == 0 &&
            batch->phase != RAD_PHASE_PREFILL && r0 >= 0 && r0 < tap_max_rows) {
            const int64_t cap_rows =
                (batch->phase == RAD_PHASE_MIXED && batch->n_tok_decode >= 0)
                    ? (batch->n_tok_decode < tap_max_rows ? batch->n_tok_decode : tap_max_rows)
                    : tap_max_rows;
            if (r0 < cap_rows) {
                const int64_t avail = cap_rows - r0;
                const int64_t copy_rows = rows < avail ? rows : avail;
                if (copy_rows > 0) {
                    const void* h_ptr = rad_buf_ptr(c_, h);
                    if (!h_ptr) {
                        if (tap_rt) tap_rt[HC_SOFTSHIELD_TAP_RT_COPY_ERR] = 1;
                    } else {
                        const char* src = (const char*) h_ptr + r0 * tap_row_bytes;
                        char*       dst = (char*) tap_dev + r0 * tap_row_bytes;
                        if (rad_memcpy_async(dst, src, copy_rows * tap_row_bytes,
                                             rad_stream(c_)) < 0) {
                            if (tap_rt) tap_rt[HC_SOFTSHIELD_TAP_RT_COPY_ERR] = 1;
                        }
                    }
                }
            }
        }
        if (!op && !op_gate) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        if (op) {
            const int64_t tok_cap_eff = (max_slots > HC_CAST_MAX_SLOTS)
                ? std::min<int64_t>(HC_CAST_PER_TOK_CAP, max_slots - HC_CAST_MAX_SLOTS)
                : 0;
            const int64_t tok_avail = tok_cap_eff - r0;
            /* Pass piece-offset per-token route slice so multi-piece pipelined steps (r0 > 0) write
             * seq_route[256 + r0 + r] instead of clobbering piece 0. When 256 + r0 >= tok_cap_eff,
             * pass a 0-length non-null view so per_tok rows skip instead of falling back to seq_route+256. */
            const RadOperand tok_op = (tok_avail > 0)
                ? praw(seq_route + 256 + r0, RAD_I32, tok_avail)
                : praw(seq_route, RAD_I32, 0);
            const RadOperand ood_op = ood_dist
                ? praw(ood_dist, RAD_F32, HC_CAST_MAX_SLOTS)
                : RAD_NONE;
            RAD_ISSUE_N(c_, op, rows,
                        brow_slice(h, r0, rows, hc * n),
                        praw(rtbl, RAD_F32, rtbl_elems),
                        praw(mask + r0, RAD_I32, rows),
                        praw(seq_route, RAD_I32, max_slots),
                        tok_op,
                        ood_op);
        }
        if (op_gate && gate_tbl && gate_state && gate_scores && gate_u &&
            r0 < HC_CAST_PER_TOK_CAP) {
            const int64_t g_rows = (r0 + rows <= HC_CAST_PER_TOK_CAP)
                ? rows : (HC_CAST_PER_TOK_CAP - r0);
            if (g_rows > 0) {
                RAD_ISSUE_N(c_, op_gate, g_rows,
                            brow_slice(h, r0, g_rows, hc * n),
                            praw(gate_tbl, RAD_F32, gate_tbl_elems),
                            praw(mask + r0, RAD_I32, g_rows),
                            praw(gate_state, RAD_F32, HC_CAST_MAX_SLOTS * HC_CAST_MAX_GATES * 2),
                            praw(gate_scores + r0 * HC_CAST_MAX_GATES, RAD_F32, g_rows * HC_CAST_MAX_GATES),
                            praw(gate_u + r0 * HC_CAST_MAX_GATES, RAD_F32, g_rows * HC_CAST_MAX_GATES));
            }
        }
    }
};

/* Sequence-latched CAST phase-gated steering on layers [cast_first, cast_last] (additive,
 * per-stream norm_preserving, per-stream clamped_norm_preserving, plus optional PID token gates). */
struct HcCastAdd {
    rad_op         op = 0;
    const float*   dir = nullptr;
    const int32_t* rmap = nullptr;
    const int32_t* seq_route = nullptr;
    const float*   gate_u = nullptr;
    const float*   gate_tbl = nullptr;
    rad_buf        on = 0;
    rad_buf        h = 0;
    int64_t        n = 0, hc = 0, n_routes = 0, n_experts = 0, max_slots = 0, dir_w = 0;
    int64_t        rmap_elems = 0;
    int64_t        n_gates = 0;

    bool steered() const { return op != 0; }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams) {
        if (!b || !mask || !stream || !cv || !(cv->cast_flags & 1u) || hc_streams < 1) return RAD_OK;
        if (!cv->cast_dir || !cv->cast_rmap || !cv->cast_seq_route) return RAD_OK;
        if (layer < cv->cast_first || layer > cv->cast_last || layer >= g.n_layer) return RAD_OK;
        n         = g.n_embd;
        hc        = hc_streams;
        n_routes  = cv->cast_n_routes;
        n_experts = cv->cast_n_experts;
        max_slots = cv->cast_max_slots & 0xFFFFFFFFll;
        const bool per_stream = (hc_streams > 1) && ((cv->cast_flags & (1u << 15)) != 0);
        const bool steer_geom = (cv->cast_flags & (1u << 13)) != 0;
        const bool has_gates  = (cv->cast_flags & (1u << 28)) != 0;
        const int64_t s_cnt   = per_stream ? hc : 1;
        dir_w      = per_stream ? (hc * n) : n;
        dir        = cv->cast_dir + (size_t) layer * (size_t) (n_experts * dir_w);
        rmap       = cv->cast_rmap;
        rmap_elems = n_routes * 3 + (steer_geom ? (n_experts + cv->n_layers * n_experts * s_cnt) : 0);
        seq_route  = cv->cast_seq_route;
        on         = mask;
        h          = stream;

        const int64_t post_router    = (layer >= cv->cast_router_layer) ? 1 : 0;
        const int64_t gate_layer_enc = (int64_t)(((uint64_t) cv->cast_max_slots >> 53) & 0x3FFull);
        const int64_t gate_layer     = gate_layer_enc > 0 ? gate_layer_enc : cv->cast_router_layer;
        const bool post_gate         = (layer >= gate_layer);
        const int64_t inject_mode    = steer_geom ? 3 : 0;
        n_gates = (has_gates && post_gate) ? HC_CAST_MAX_GATES : 0;
        if (n_gates > 0) {
            const uint8_t* seq_bytes = (const uint8_t*) seq_route;
            gate_u   = (const float*)(seq_bytes + HC_CAST_GU_OFF_BYTES);
            gate_tbl = (const float*)(seq_bytes + HC_CAST_GTBL_OFF_BYTES);
        }
        op = rw(b, RAD_OP(b, "hc_cast_add",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                              RAD_INT("n_routes", n_routes), RAD_INT("n_experts", n_experts),
                              RAD_INT("max_slots", max_slots), RAD_INT("post_router", post_router),
                              RAD_INT("inject_mode", inject_mode), RAD_F64("target_proj", 0.0),
                              RAD_INT("layer_idx", layer), RAD_INT("n_gates", n_gates),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_cast_add resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 8)) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        const int64_t tok_cap_eff = (max_slots > HC_CAST_MAX_SLOTS)
            ? std::min<int64_t>(HC_CAST_PER_TOK_CAP, max_slots - HC_CAST_MAX_SLOTS)
            : 0;
        const int64_t tok_avail = tok_cap_eff - r0;
        const RadOperand tok_op = (tok_avail > 0)
            ? praw(seq_route + 256 + r0, RAD_I32, tok_avail)
            : praw(seq_route, RAD_I32, 0);
        const int64_t g_rows = (n_gates > 0 && gate_u && gate_tbl && r0 < HC_CAST_PER_TOK_CAP)
            ? std::min(rows, (int64_t)HC_CAST_PER_TOK_CAP - r0) : 0;
        const RadOperand gu_op = (g_rows > 0)
            ? praw(gate_u + r0 * HC_CAST_MAX_GATES, RAD_F32, g_rows * HC_CAST_MAX_GATES)
            : RAD_NONE;
        const RadOperand gt_op = (g_rows > 0)
            ? praw(gate_tbl, RAD_F32, HC_CAST_GATE_HDR_ELEMS)
            : RAD_NONE;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(dir, RAD_F32, n_experts * dir_w),
                    praw(rmap, RAD_I32, rmap_elems),
                    praw(seq_route, RAD_I32, max_slots),
                    praw(mask + r0, RAD_I32, rows),
                    tok_op,
                    gu_op,
                    gt_op);
    }
};

/* The block's output `y` is read from `w.x.x`, the buffer the read wrote the block's input to:
 * every block leaves its delta in the activation its norm produced, and the input is dead by
 * then. */
inline void HyperConn::write(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const {
    if (!op_write) return;
    if (takes_gather(T)) {
        const int64_t k = gsrc.top_k;
        const bool shared = gsrc.sh && gsrc.sg;
        const rad_op op = ar_exact_write_takes(g, T) ? op_ar_gather_write : op_ar_gather_write6;
        RAD_ISSUE_N(c_, op, rows,
                    brows(gsrc.ye, rows * k), brow_slice(gsrc.ew, r0, rows, k),
                    brows(gsrc.sorted, rows * k),
                    shared ? brow_slice(gsrc.sh, r0, rows, g.n_embd) : RAD_NONE,
                    shared ? brow_slice(gsrc.sg, r0, rows, 1) : RAD_NONE,
                    brow_slice(w.x.x, r0, rows, g.n_embd),
                    brow_slice(w.inj, r0, rows, c.hc),
                    brow_slice(w.h, r0, rows, hn()));
        return;
    }
    RAD_ISSUE_N(c_, takes_ar(T) ? ar_write(T) : op_write, rows,
                brow_slice(w.x.x, r0, rows, g.n_embd),
                brow_slice(w.inj, r0, rows, c.hc),
                brow_slice(w.h, r0, rows, hn()));
}

/* ================================================================== env-gated residual capture
 *
 * Offline activation capture for HATS/CAST v3 vector extraction directly on served `.rad` models.
 * Strictly zero overhead when `RADIANCE_CVEC_CAPTURE_FILE` is unset (one cached static bool).
 * When enabled:
 *   - Runs post-FFN right BEFORE `cast_route` / `cast_add`, so it works both on Stock (no vector
 *     loaded) and with active CAST Job A(+B) during Job B/C capture.
 *   - Supports stream-averaged `[n_embd]` (default, compatible with `build_cvec`) or full
 *     per-stream `[hc * n_embd]` (`RADIANCE_CVEC_CAPTURE_PER_STREAM=1`).
 *   - Supports tail pooling (`RADIANCE_CVEC_CAPTURE_TAIL`, default 32) or per-request half-open
 *     token span `[start_tok, end_tok)` via `RADIANCE_CVEC_CAPTURE_SPAN_FILE` (re-read per pass).
 *   - Optional `RADIANCE_CVEC_CAPTURE_LAYERS` ("lo-hi,...") restricts captured layers (default >= 1).
 *   - Optional `RADIANCE_CVEC_CAPTURE_STATS_FILE` appends per-layer per-stream RMS JSONL stats. */
inline bool cvec_capture_on() {
    static const bool on = []() -> bool {
        const char* s = std::getenv("RADIANCE_CVEC_CAPTURE_FILE");
        return s != nullptr && *s != '\0';
    }();
    return on;
}

inline bool hc_capture_layers_valid(const char* spec) {
    if (!spec || !*spec) return true;
    const char* s = spec;
    while (*s) {
        if (!std::isdigit((unsigned char) *s)) return false;
        char* e = nullptr;
        const long lo = std::strtol(s, &e, 10);
        if (e == s || lo < 0 || lo > 1000000L) return false;
        long hi = lo;
        if (*e == '-') {
            const char* h = e + 1;
            if (!std::isdigit((unsigned char) *h)) return false;
            hi = std::strtol(h, &e, 10);
            if (e == h || hi < lo || hi > 1000000L) return false;
        }
        if (*e == ',') {
            s = e + 1;
            if (*s == '\0') return false;
            continue;
        }
        return *e == '\0';
    }
    return false;
}

inline bool hc_capture_layer_matches(int layer, const char* spec) {
    if (!spec || !*spec) return layer >= 1;
    if (!hc_capture_layers_valid(spec)) return false;
    const char* s = spec;
    while (*s) {
        char* e = nullptr;
        const long lo = std::strtol(s, &e, 10);
        long hi = lo;
        if (*e == '-') hi = std::strtol(e + 1, &e, 10);
        if (layer >= (int) lo && layer <= (int) hi) return true;
        if (*e == ',') { s = e + 1; continue; }
        break;
    }
    return false;
}

inline bool hc_capture_layer_on(int layer) {
    static const char* const spec = std::getenv("RADIANCE_CVEC_CAPTURE_LAYERS");
    return hc_capture_layer_matches(layer, spec);
}

inline bool hc_capture_parse_span_bytes(const char* data, size_t len,
                                        int64_t* lo_out, int64_t* hi_out) {
    if (lo_out) *lo_out = -1;
    if (hi_out) *hi_out = -1;
    if (!data || len == 0 || len >= 128u) return false;
    if (std::memchr(data, '\0', len) != nullptr) return false;
    char tmp[128];
    std::memcpy(tmp, data, len);
    tmp[len] = '\0';
    const char* p = tmp;
    while (*p && std::isspace((unsigned char) *p)) ++p;
    if (!std::isdigit((unsigned char) *p)) return false;
    errno = 0;
    char* e1 = nullptr;
    const long long lo = std::strtoll(p, &e1, 10);
    if (errno == ERANGE || e1 == p || lo < 0 || !std::isspace((unsigned char) *e1)) return false;
    p = e1;
    while (*p && std::isspace((unsigned char) *p)) ++p;
    if (!std::isdigit((unsigned char) *p)) return false;
    errno = 0;
    char* e2 = nullptr;
    const long long hi = std::strtoll(p, &e2, 10);
    if (errno == ERANGE || e2 == p || hi <= lo) return false;
    p = e2;
    while (*p && std::isspace((unsigned char) *p)) ++p;
    if (*p != '\0') return false;
    if (lo_out) *lo_out = (int64_t) lo;
    if (hi_out) *hi_out = (int64_t) hi;
    return true;
}

inline bool hc_capture_parse_span_str(const char* text, int64_t* lo_out, int64_t* hi_out) {
    if (!text) return false;
    return hc_capture_parse_span_bytes(text, std::strlen(text), lo_out, hi_out);
}

/* Pure window computation for residual capture (unit-tested directly in arch_test):
 * Computes half-open local row slice [local_lo, local_hi) within a prefill chunk covering
 * sequence positions [pos0, pos0 + rows). Sets *partial_chunk = true if a chunked prefill
 * or prefix-cache slice splits the requested tail or span so the caller can fail closed
 * instead of silently emitting partial/mis-weighted records. */
inline bool hc_capture_compute_window(int64_t pos0, int64_t rows, int64_t tail_max,
                                      bool has_span, int64_t span_lo, int64_t span_hi,
                                      int64_t* local_lo, int64_t* local_hi,
                                      bool* partial_chunk) {
    if (local_lo) *local_lo = 0;
    if (local_hi) *local_hi = 0;
    if (partial_chunk) *partial_chunk = false;
    if (rows <= 0 || pos0 < 0) return false;
    if (has_span) {
        if (span_lo < 0 || span_hi <= span_lo) return false;
        const int64_t lo = std::max<int64_t>(0, span_lo - pos0);
        const int64_t hi = std::min<int64_t>(rows, span_hi - pos0);
        if (lo >= hi) return false;
        if ((hi - lo) < (span_hi - span_lo)) {
            if (partial_chunk) *partial_chunk = true;
            return false;
        }
        if (local_lo) *local_lo = lo;
        if (local_hi) *local_hi = hi;
        return true;
    }
    const int64_t eff_tail = tail_max > 0 ? tail_max : 32;
    if (pos0 > 0 && rows < eff_tail) {
        if (partial_chunk) *partial_chunk = true;
        return false;
    }
    const int64_t k_tail = rows < eff_tail ? rows : eff_tail;
    if (local_lo) *local_lo = rows - k_tail;
    if (local_hi) *local_hi = rows;
    return true;
}

inline void hc_capture_pool_bf16(const uint16_t* raw, int64_t k, int64_t n, int64_t hc,
                                 bool per_stream,
                                 std::vector<float>* last_out,
                                 std::vector<float>* mean_out,
                                 std::vector<double>* stream_rms_out = nullptr) {
    if (!raw || k <= 0 || n <= 0 || hc < 1 || !last_out || !mean_out) return;
    const int64_t out_dim   = per_stream ? (hc * n) : n;
    const int64_t row_elems = hc * n;
    std::vector<double> last_acc((size_t) out_dim, 0.0);
    std::vector<double> mean_acc((size_t) out_dim, 0.0);
    if (stream_rms_out) stream_rms_out->assign((size_t) hc, 0.0);

    const double inv_hc   = 1.0 / (double) hc;
    const double inv_k    = 1.0 / (double) k;
    const double inv_tail = 1.0 / (double) (k * hc);
    const double inv_n    = 1.0 / (double) n;

    for (int64_t t = 0; t < k; ++t) {
        const uint16_t* rp = raw + (size_t) t * (size_t) row_elems;
        const bool is_last = (t == k - 1);
        for (int64_t s = 0; s < hc; ++s) {
            const uint16_t* sp = rp + (size_t) s * (size_t) n;
            const int64_t dst_off = per_stream ? (s * n) : 0;
            double ss = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t u = (uint32_t) sp[(size_t) i] << 16;
                float f;
                std::memcpy(&f, &u, sizeof(float));
                const double fd = (double) f;
                ss += fd * fd;
                mean_acc[(size_t) (dst_off + i)] += fd * (per_stream ? inv_k : inv_tail);
                if (is_last) last_acc[(size_t) (dst_off + i)] += fd * (per_stream ? 1.0 : inv_hc);
            }
            if (stream_rms_out) (*stream_rms_out)[(size_t) s] += std::sqrt(ss * inv_n) * inv_k;
        }
    }

    last_out->resize((size_t) out_dim);
    mean_out->resize((size_t) out_dim);
    for (int64_t i = 0; i < out_dim; ++i) {
        (*last_out)[(size_t) i] = (float) last_acc[(size_t) i];
        (*mean_out)[(size_t) i] = (float) mean_acc[(size_t) i];
    }
}

struct HcCaptureState {
    bool has_failed_step = false;
    int  failed_step     = 0;
    bool has_meta_step   = false;
    int  meta_step       = 0;
    int32_t dma_pos0     = 0;
    int32_t dma_out0     = 0;
    int32_t pos0         = 0;
    int32_t out0         = 0;
    std::vector<uint16_t> dma_raw;
};

inline void hc_capture_residual(RadCtx* c_, const RadBatch* batch, int layer,
                                rad_buf h, int64_t n, int64_t hc, const char* dtype,
                                int64_t r0, int64_t rows, HcCaptureState* st) {
    if (!cvec_capture_on()) return;
    if (!c_ || !batch || !h || !st || n <= 0 || hc < 1 || rows <= 0 || r0 != 0) return;
    if (batch->draft_pass != 0 || batch->enc != 0) return;

    static const char* const cap_path    = std::getenv("RADIANCE_CVEC_CAPTURE_FILE");
    static const char* const stats_path  = std::getenv("RADIANCE_CVEC_CAPTURE_STATS_FILE");
    static const char* const span_path   = std::getenv("RADIANCE_CVEC_CAPTURE_SPAN_FILE");
    static const char* const layers_spec = std::getenv("RADIANCE_CVEC_CAPTURE_LAYERS");
    static const bool layers_spec_ok     = hc_capture_layers_valid(layers_spec);
    static const int64_t tail_max = []() -> int64_t {
        const char* s = std::getenv("RADIANCE_CVEC_CAPTURE_TAIL");
        const int64_t v = s ? std::atoll(s) : 32;
        return v > 0 ? v : 32;
    }();
    static const bool per_stream = []() -> bool {
        const char* s = std::getenv("RADIANCE_CVEC_CAPTURE_PER_STREAM");
        return s != nullptr && *s != '\0' && std::strcmp(s, "0") != 0;
    }();

    const int rank = rad_rank(c_);
    const int world_size = rad_world_size(c_);
    if (rank == 0) {
        static std::once_flag banner_once;
        std::call_once(banner_once, []() {
            std::fprintf(stderr,
                         "radiance: cvec capture ACTIVE -> %s (per_stream=%d, tail=%lld, layers=%s, span_file=%s)\n",
                         cap_path ? cap_path : "", per_stream ? 1 : 0, (long long) tail_max,
                         (layers_spec && *layers_spec) ? layers_spec : ">=1",
                         (span_path && *span_path) ? span_path : "none");
        });
    }

    static std::mutex cap_mu;

    /* Check if an earlier layer in this step already latched a capture failure on this rank. */
    if (st->has_failed_step && st->failed_step == batch->step) return;

    /* Deterministic failure: every rank reaches the identical conclusion and calls rad_step_fail
     * together, preventing TP collective deadlocks and halting writes for remaining layers. */
    auto fail_all_ranks = [&](const char* msg) {
        st->has_failed_step = true;
        st->failed_step = batch->step;
        rad_step_fail(c_, msg);
    };

    /* Rank-local buffer, device-sync, or rank-0 file-I/O failure: at TP>1, calling rad_step_fail
     * on one rank alone would leave peer ranks blocked in the next all-reduce, so abort loudly.
     * Caller MUST NOT hold cap_mu when calling this helper. */
    auto fail_local_io = [&](const char* msg) {
        if (world_size > 1) {
            std::fprintf(stderr, "radiance: FATAL multi-rank cvec capture error (rank %d/%d): %s\n",
                         rank, world_size, msg);
            std::fflush(stderr);
            std::abort();
        }
        fail_all_ranks(msg);
    };

    /* ALL deterministic batch-safety checks run identically on EVERY rank BEFORE layer filtering
     * and BEFORE rank != 0, so a nonmatching layer filter can never bypass prefill validation. */
    if (batch->phase == RAD_PHASE_MIXED ||
        (batch->phase == RAD_PHASE_PREFILL && batch->n_seq != 1) ||
        (batch->phase == RAD_PHASE_DECODE && batch->n_seq != 1)) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE requires single-request execution (set max-num-seqs: 1)");
        return;
    }
    if (batch->phase != RAD_PHASE_PREFILL) return;
    if (!dtype || std::strcmp(dtype, "bf16") != 0) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE supports bf16 residual streams only");
        return;
    }
    if (!layers_spec_ok) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_LAYERS has invalid syntax (expected comma-separated N or LO-HI)");
        return;
    }

    /* Enforce strict single-pass unchunked prompt prefill: n_out == 1, pos0 == 0,
     * out_ids[0] == rows - 1. */
    if (batch->n_out != 1) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE requires single-pass unchunked prompt prefill (n_out == 1)");
        return;
    }

    /* Copy batch->positions[0] and batch->out_ids[0] ONCE per (rank, step) into per-model
     * HcCaptureState storage (static slot storage in the arch plugin, reset only on a future
     * declare() after Engine::~Engine() drains streams, so DMA targets never die on the stack). */
    if (!st->has_meta_step || st->meta_step != batch->step) {
        st->dma_pos0 = 0;
        st->dma_out0 = (int32_t) (rows - 1);
        bool queued_d2h = false;
        const char* copy_err = nullptr;
        if (batch->positions) {
            if (rad_memcpy_async(&st->dma_pos0, batch->positions, sizeof(int32_t), rad_stream(c_)) < 0)
                copy_err = "RADIANCE_CVEC_CAPTURE_FILE: failed to copy batch->positions[0]";
            else
                queued_d2h = true;
        }
        if (!copy_err && batch->out_ids) {
            if (rad_memcpy_async(&st->dma_out0, batch->out_ids, sizeof(int32_t), rad_stream(c_)) < 0)
                copy_err = "RADIANCE_CVEC_CAPTURE_FILE: failed to copy batch->out_ids[0]";
            else
                queued_d2h = true;
        }
        if (queued_d2h) {
            if (rad_stream_sync(rad_stream(c_)) < 0 && !copy_err)
                copy_err = "RADIANCE_CVEC_CAPTURE_FILE: rad_stream_sync failed reading batch metadata";
        }
        if (copy_err) {
            fail_local_io(copy_err);
            return;
        }
        st->pos0 = st->dma_pos0;
        st->out0 = st->dma_out0;
        st->has_meta_step = true;
        st->meta_step = batch->step;
    }
    const int32_t pos0 = st->pos0;
    const int32_t out0 = st->out0;

    if (pos0 != 0) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE requires unchunked prefill starting at pos0 == 0 "
                       "(disable prefix caching and raise max-num-batched-tokens)");
        return;
    }
    if (batch->out_ids && out0 != (int32_t) (rows - 1)) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE requires out_ids[0] == rows - 1 (prompt-end completion)");
        return;
    }

    if (!hc_capture_layer_on(layer)) return;

    void* p = rad_buf_ptr(c_, h);
    if (!p) {
        fail_local_io("RADIANCE_CVEC_CAPTURE_FILE: null residual stream pointer");
        return;
    }

    /* Snapshot optional span file ONCE per (engine step scope, step) SHARED across all ranks of
     * the single active capture engine under cap_mu. */
    bool has_span = false;
    bool span_err = false;
    int64_t span_lo = -1, span_hi = -1;
    if (span_path && *span_path) {
        struct SpanKey {
            const void* scope;
            int step;
            bool operator==(const SpanKey& o) const { return scope == o.scope && step == o.step; }
        };
        struct SpanKeyHash {
            size_t operator()(const SpanKey& k) const {
                const size_t h1 = std::hash<const void*>{}(k.scope);
                const size_t h2 = std::hash<int>{}(k.step);
                return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
            }
        };
        struct SpanVal {
            bool err = true;
            int64_t lo = -1;
            int64_t hi = -1;
            uint64_t seq = 0;
        };
        const void* const step_scope =
            (batch->n_kv_groups > 0 && batch->kv && batch->kv[0].seqused_h)
                ? (const void*) batch->kv[0].seqused_h
                : (const void*) c_;
        const SpanKey sk{ step_scope, batch->step };
        std::lock_guard<std::mutex> lk(cap_mu);
        static std::unordered_map<SpanKey, SpanVal, SpanKeyHash> span_cache;
        static uint64_t span_tick = 0;
        auto it = span_cache.find(sk);
        if (it == span_cache.end()) {
            if (span_cache.size() >= 256u) {
                const uint64_t cutoff = span_tick > 64u ? (span_tick - 64u) : 0u;
                for (auto cit = span_cache.begin(); cit != span_cache.end(); ) {
                    if (cit->second.seq < cutoff) cit = span_cache.erase(cit);
                    else ++cit;
                }
            }
            SpanVal sv{};
            sv.seq = ++span_tick;
            FILE* sfp = std::fopen(span_path, "rb");
            if (sfp) {
                char buf[128];
                const size_t nread = std::fread(buf, 1, sizeof(buf), sfp);
                const bool at_eof = (std::feof(sfp) != 0);
                const bool f_err = (std::ferror(sfp) != 0);
                const bool c_ok = (std::fclose(sfp) == 0);
                const bool f_ok = !f_err && c_ok;
                int64_t slo = -1, shi = -1;
                if (f_ok && at_eof && nread < sizeof(buf) &&
                    hc_capture_parse_span_bytes(buf, nread, &slo, &shi)) {
                    sv.err = false;
                    sv.lo = slo;
                    sv.hi = shi;
                }
            }
            it = span_cache.emplace(sk, sv).first;
        }
        has_span = true;
        span_err = it->second.err;
        span_lo = it->second.lo;
        span_hi = it->second.hi;
    }
    if (span_err) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_SPAN_FILE missing, unreadable, or malformed (expected '<lo> <hi>')");
        return;
    }

    int64_t local_lo = 0, local_hi = 0;
    bool partial_chunk = false;
    if (!hc_capture_compute_window((int64_t) pos0, rows, tail_max, has_span, span_lo, span_hi,
                                   &local_lo, &local_hi, &partial_chunk)) {
        fail_all_ranks(has_span
                           ? "RADIANCE_CVEC_CAPTURE_SPAN_FILE: configured span [lo, hi) is outside prompt [0, rows)"
                           : "RADIANCE_CVEC_CAPTURE_FILE: invalid capture window");
        return;
    }

    const uint64_t uk = (uint64_t) (local_hi - local_lo);
    const uint64_t uhc = (uint64_t) hc;
    const uint64_t un = (uint64_t) n;
    const uint64_t ulo = (uint64_t) local_lo;
    constexpr uint64_t kMaxSz = std::numeric_limits<size_t>::max();
    if (un > kMaxSz / uhc) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE: row_elems overflow");
        return;
    }
    const uint64_t urow = uhc * un;
    if (urow > kMaxSz / 2u || uk > kMaxSz / (2u * urow) || ulo > kMaxSz / (2u * urow)) {
        fail_all_ranks("RADIANCE_CVEC_CAPTURE_FILE: capture slice byte-size overflow");
        return;
    }

    /* Non-zero ranks have completed every deterministic validation identically to rank 0. */
    if (rank != 0) return;

    const size_t n_elems = (size_t) (uk * urow);
    const size_t byte_off = (size_t) (ulo * urow * 2u);
    if (st->dma_raw.size() < n_elems) st->dma_raw.resize(n_elems);
    uint16_t* const raw_ptr = st->dma_raw.data();
    const char* src = (const char*) p + byte_off;
    const int cp_rc = rad_memcpy_async(raw_ptr, src, n_elems * 2u, rad_stream(c_));
    if (rad_stream_sync(rad_stream(c_)) < 0) {
        /* Failed stream sync leaves DMA completion uncertain; per Engine::~Engine()'s device-fault
         * policy, exit immediately rather than unwinding or retaining an unconfirmed buffer. */
        std::fprintf(stderr,
                     "radiance: FATAL cvec capture stream sync failure (rank %d/%d): exiting for restart\n",
                     rank, world_size);
        std::fflush(stderr);
        std::abort();
    }
    if (cp_rc < 0) {
        /* Stream fence succeeded above, so no device write to raw_ptr remains pending: release now. */
        std::vector<uint16_t>{}.swap(st->dma_raw);
        fail_local_io("RADIANCE_CVEC_CAPTURE_FILE: device-to-host residual copy failed");
        return;
    }

    std::vector<float> last_v, mean_v;
    std::vector<double> stream_rms;
    hc_capture_pool_bf16(raw_ptr, (int64_t) uk, n, hc, per_stream, &last_v, &mean_v,
                         (stats_path && *stats_path) ? &stream_rms : nullptr);
    /* rad_stream_sync succeeded above, so DMA is complete: release buffer immediately so large
     * capture spans never retain memory in the static plugin slot after a step or teardown. */
    std::vector<uint16_t>{}.swap(st->dma_raw);

    const int64_t out_dim = (int64_t) last_v.size();
    const char* io_err = nullptr;
    {
        std::lock_guard<std::mutex> lk(cap_mu);
        if (cap_path && *cap_path) {
            FILE* fp = std::fopen(cap_path, "ab");
            if (!fp) {
                io_err = "RADIANCE_CVEC_CAPTURE_FILE: fopen failed";
            } else {
                const int32_t hdr[4] = { (int32_t) layer, (int32_t) out_dim, (int32_t) rows, (int32_t) uk };
                const bool write_ok =
                    (std::fwrite(hdr, sizeof(int32_t), 4, fp) == 4u) &&
                    (std::fwrite(last_v.data(), sizeof(float), (size_t) out_dim, fp) == (size_t) out_dim) &&
                    (std::fwrite(mean_v.data(), sizeof(float), (size_t) out_dim, fp) == (size_t) out_dim) &&
                    (std::fflush(fp) == 0);
                const bool close_ok = (std::fclose(fp) == 0);
                if (!write_ok || !close_ok)
                    io_err = "RADIANCE_CVEC_CAPTURE_FILE: short write, flush, or close failure";
            }
        }
        if (!io_err && stats_path && *stats_path && !stream_rms.empty()) {
            FILE* sfp = std::fopen(stats_path, "ab");
            if (!sfp) {
                io_err = "RADIANCE_CVEC_CAPTURE_STATS_FILE: fopen failed";
            } else {
                bool ok = (std::fprintf(sfp, "{\"layer\":%d,\"rows\":%lld,\"k\":%lld,\"stream_rms\":[",
                                        layer, (long long) rows, (long long) uk) >= 0);
                for (size_t s = 0; ok && s < stream_rms.size(); ++s)
                    ok = (std::fprintf(sfp, "%s%.6f", s ? "," : "", stream_rms[s]) >= 0);
                if (ok) ok = (std::fprintf(sfp, "]}\n") >= 0);
                if (ok) ok = (std::fflush(sfp) == 0);
                const bool close_ok = (std::fclose(sfp) == 0);
                if (!ok || !close_ok)
                    io_err = "RADIANCE_CVEC_CAPTURE_STATS_FILE: write, flush, or close failure";
            }
        }
    }
    if (io_err) {
        fail_local_io(io_err);
        return;
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_HC_H */
