#pragma once
// engine/src/glimmer/glimmer_q4k_quant.hpp - clean-room host F32 -> Q4_K (144B/256) block quantizer.
// Used at load time to convert small numbers of draft Q6_K matrices into standard Q4_K blocks so they
// can take the bit-exact Volta v70::pack_q4k / q4k_block fast path instead of per-round tiled dequant.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::glimmer {

inline uint16_t q4k_f32_to_fp16_rne(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++hm;
    uint32_t out = sign | (static_cast<uint32_t>(e) << 10) | hm;
    if (hm == 0x400u) out = sign | (static_cast<uint32_t>(e + 1) << 10);
    return static_cast<uint16_t>(out);
}

inline float q4k_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Quantize row-major f32 [n_out][n_in] (n_in % 256 == 0) into standard GGUF Q4_K 144-byte blocks.
// Per 256-block: [d fp16][dmin fp16][12B 6-bit scales/mins][128B nibbles], value = d*sc*n - dmin*mn.
inline bool quantize_rows_q4k(const float* src, uint8_t* dst, int n_out, int n_in) {
    if (!src || !dst || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) return false;
    const int nsb = n_in / 256;
    auto quant_block = [](const float* x, uint8_t* b) {
        float sc_f[8], mn_f[8];
        float max_step = 0.0f, max_off = 0.0f;
        for (int is = 0; is < 8; ++is) {
            const float* xs = x + is * 32;
            float lo = xs[0], hi = xs[0];
            for (int l = 1; l < 32; ++l) {
                lo = std::min(lo, xs[l]);
                hi = std::max(hi, xs[l]);
            }
            const float step = std::max(0.0f, (hi - lo) * (1.0f / 15.0f));
            const float off = std::max(0.0f, -lo); // -min value; Q4_K offset term is non-negative
            sc_f[is] = step;
            mn_f[is] = off;
            max_step = std::max(max_step, step);
            max_off = std::max(max_off, off);
        }
        const uint16_t d_bits = q4k_f32_to_fp16_rne(max_step / 63.0f);
        const uint16_t dm_bits = q4k_f32_to_fp16_rne(max_off / 63.0f);
        const float d = q4k_fp16_to_f32(d_bits);
        const float dmin = q4k_fp16_to_f32(dm_bits);

        uint8_t sc[8], mn[8];
        for (int is = 0; is < 8; ++is) {
            sc[is] = (d > 0.0f) ? static_cast<uint8_t>(std::clamp(std::lround(sc_f[is] / d), 0l, 63l))
                                : static_cast<uint8_t>(0);
            mn[is] = (dmin > 0.0f) ? static_cast<uint8_t>(std::clamp(std::lround(mn_f[is] / dmin), 0l, 63l))
                                   : static_cast<uint8_t>(0);
        }
        uint8_t sc12[12];
        for (int j = 0; j < 4; ++j) {
            sc12[j]     = static_cast<uint8_t>((sc[j] & 63u) | (((sc[j + 4] >> 4) & 3u) << 6));
            sc12[j + 4] = static_cast<uint8_t>((mn[j] & 63u) | (((mn[j + 4] >> 4) & 3u) << 6));
        }
        for (int j = 4; j < 8; ++j) {
            sc12[j + 4] = static_cast<uint8_t>((sc[j] & 0x0Fu) | ((mn[j] & 0x0Fu) << 4));
        }

        uint8_t qs[128] = {};
        for (int is = 0; is < 8; ++is) {
            const float step = d * static_cast<float>(sc[is]);
            const float base = -dmin * static_cast<float>(mn[is]);
            uint8_t* qb = qs + (is / 2) * 32;
            for (int l = 0; l < 32; ++l) {
                int q = 0;
                if (step > 0.0f) q = static_cast<int>(std::lround((x[is * 32 + l] - base) / step));
                q = std::clamp(q, 0, 15);
                uint8_t& dstb = qb[l];
                if ((is & 1) == 0) dstb = static_cast<uint8_t>((dstb & 0xF0u) | static_cast<uint8_t>(q));
                else               dstb = static_cast<uint8_t>((dstb & 0x0Fu) | static_cast<uint8_t>(q << 4));
            }
        }

        std::memcpy(b, &d_bits, 2);
        std::memcpy(b + 2, &dm_bits, 2);
        std::memcpy(b + 4, sc12, 12);
        std::memcpy(b + 16, qs, 128);
    };

    const int nt = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    int next_row = 0;
    std::mutex mu;
    auto worker = [&]() {
        for (;;) {
            int r;
            { std::lock_guard<std::mutex> lk(mu); r = next_row++; }
            if (r >= n_out) break;
            const float* xr = src + static_cast<size_t>(r) * static_cast<size_t>(n_in);
            uint8_t* yr = dst + static_cast<size_t>(r) * static_cast<size_t>(nsb) * 144u;
            for (int sb = 0; sb < nsb; ++sb) quant_block(xr + sb * 256, yr + sb * 144);
        }
    };
    for (int i = 1; i < nt; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    return true;
}

}  // namespace strata::glimmer
