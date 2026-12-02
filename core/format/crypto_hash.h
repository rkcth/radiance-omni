/* crypto_hash.h -- Self-contained FIPS 180-4 SHA-256 and IEEE 802.3 CRC32.
 *
 * Used by .hats v1.0 and .omni v1.0 container verification and packing without adding any
 * external crypto or compression library dependency.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rad {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    void finish(uint8_t out[32]);
    std::array<uint8_t, 32> finish();

private:
    void transform(const uint8_t block[64]);

    uint32_t h_[8];
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
};

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len);
std::string sha256_to_hex(const uint8_t digest[32]);

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32 & Ethernet/PNG). */
uint32_t crc32_ieee(const void* data, size_t len, uint32_t init = 0u);

}  /* namespace rad */
