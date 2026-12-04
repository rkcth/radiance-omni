// R4D attention at four queries per KV head, head_dim 256, paged block 4: Qwen4-35B-A3B's QSA
// layers at four ranks (2 KV heads replicated across rank pairs -> 4 query heads over 1 KV head).
// Geometry only; r4d_attn_paged_gqa8.hip is the body.
//
//   decode verify width   64 / 4 = 16.
//   prefill block width   384 / 4 = 96 query positions.
//
// No head_dim 128 leg: QSA runs at head_dim 256. R4D_ATTN_TAG keeps the entry-point names distinct
// from the 16-token-page gqa4 unit (r4d_attn_paged_h256_gqa4.hip).
#define R4D_ATTN_GQA  4
#define R4D_ATTN_TAG  4_bs4
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4

#include "r4d_attn_paged_gqa8.hip"
