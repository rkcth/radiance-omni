// R4D attention at eight queries per KV head, head_dim 256, paged block 4: Qwen4-35B-A3B's QSA
// layers (16 query heads over 2 KV heads at TP1, 8 over 1 at TP2). Geometry only;
// r4d_attn_paged_gqa8.hip is the body.
//
//   decode verify width   64 / 8 = 8.
//   prefill block width   384 / 8 = 48 query positions.
//
// No head_dim 128 leg: QSA runs at head_dim 256. R4D_ATTN_TAG keeps the entry-point names distinct
// from the 16-token-page gqa8 unit (r4d_attn_paged_gqa8.hip).
#define R4D_ATTN_GQA  8
#define R4D_ATTN_TAG  8_bs4
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4

#include "r4d_attn_paged_gqa8.hip"
