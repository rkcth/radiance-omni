/* lora_priv.h -- internal helpers shared between core/lora/lora.cpp and core/lora/adapter.cpp. */
#pragma once

#include "../format/safetensors.h"
#include "../rad_internal.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rad {
namespace lora {

inline int fail(std::string* err, int code, const std::string& m) {
    if (err) *err = m;
    return code;
}

inline std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
}

inline float elem_f32(const StTensor& t, int64_t i) {
    switch (t.dtype) {
        case RAD_BF16: { uint16_t v; std::memcpy(&v, t.data + 2 * i, 2); return rad_bf16_to_f32(v); }
        case RAD_F16:  { uint16_t v; std::memcpy(&v, t.data + 2 * i, 2); return rad_f16_to_f32(v); }
        default:       { float v; std::memcpy(&v, t.data + 4 * i, 4); return v; }
    }
}

}  /* namespace lora */
}  /* namespace rad */
