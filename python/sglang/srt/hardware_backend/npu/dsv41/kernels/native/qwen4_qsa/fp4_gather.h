#pragma once
// Included by the G8 D256 sparse kernel after defining its tile geometry.
// G8 D256, two 64-row reads and two 32-row output slots. Source head:
// [capacity*128 packed bytes][capacity*16 FP16 half-scales].
namespace fp4 {
using native_device::ub_ptr;
constexpr uint32_t kIn = 16384, kBytes = kChunk * Fp4KV::kBytes;
constexpr uint32_t kTmp = 37120, kThreshold = 55296;
constexpr uint32_t kFactors = 65536 + 10240;
constexpr uint32_t kOut = 131072 + 30720;
static_assert(kChunk == 64 && kG == 8 && kD == 256);
static_assert(Plan::ub_gather_0 <= kIn && kIn + 2 * kBytes <= kTmp && kTmp + 16384 <= kThreshold);
static_assert(Plan::ub_gather_1 <= kFactors && kFactors + 16384 <= 131072);
static_assert(kFactors + 16384 <= kIndexScratch &&
              kIndexScratch + Plan::kSlotBytes <= 2 * kUbBankBytes);
static_assert(Plan::ub_slots + Plan::kSlotBytes <= kOut && kOut + 32768 <= kUbBytes);
__aicore__ inline void load_rows(__ubuf__ uint8_t *p, __gm__ uint8_t *src, uint32_t cap,
                                 uint32_t dst, uint32_t first, uint32_t n) {
    asc_copy_gm2ub(p + dst * 128, src + uint64_t(first) * 128, n * 128);
    asc_copy_gm2ub(p + 8192 + dst * 32, src + uint64_t(cap) * 128 + uint64_t(first) * 32, n * 32);
}
} // namespace fp4

__aicore__ inline void begin_unpack() {
    asc_duplicate(native_device::ub_ptr<int16_t>(fp4::kThreshold), int16_t(0x4400), 4096u);
    pipe_barrier(PIPE_V);
    reset_mask_full();
    for (uint32_t b = 0; b < 2; b++) {
        set_flag(PIPE_V, PIPE_MTE2, ::event_t(b));
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(b));
    }
}
__aicore__ inline void end_unpack() {
    for (uint32_t b = 0; b < 2; b++) {
        wait_flag(PIPE_V, PIPE_MTE2, ::event_t(b));
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(b));
    }
}

__aicore__ inline void gather_load(__gm__ Panel *cache, int64_t hk, __ubuf__ int32_t *sl,
                                   __ubuf__ uint64_t *valid, uint32_t row, uint32_t buf,
                                   uint32_t capacity) {
    using namespace fp4;
    auto p = ub_ptr<uint8_t>(kIn + buf * kBytes);
    auto src = reinterpret_cast<__gm__ uint8_t *>(cache);
    uint64_t mask = valid[row / 64];
    wait_flag(PIPE_V, PIPE_MTE2, ::event_t(buf));
    if (mask != ~uint64_t(0)) {
        native_device::pipe_fence<PIPE_MTE2, PIPE_V, 7>();
        asc_duplicate(reinterpret_cast<__ubuf__ uint16_t *>(p), uint16_t(0), kBytes / 2);
        reset_mask_full();
        native_device::pipe_fence<PIPE_V, PIPE_MTE2, 7>();
    }
    if constexpr (kBlockRows) {
        auto ids = sl + row / 4;
        if (mask == ~uint64_t(0)) {
#pragma unroll 4
            for (uint32_t j = 0; j < 16; j++) {
                uint32_t a = uint32_t(ids[j]);
                if (a + 4ull <= capacity)
                    load_rows(p, src, capacity, j * 4, a, 4);
                else {
                    native_device::pipe_fence<PIPE_MTE2, PIPE_V, 7>();
                    asc_duplicate((__ubuf__ uint16_t *)(p + j * 512), uint16_t(0), 256u);
                    asc_duplicate((__ubuf__ uint16_t *)(p + 8192 + j * 128), uint16_t(0), 64u);
                    reset_mask_full();
                    native_device::pipe_fence<PIPE_V, PIPE_MTE2, 7>();
                }
            }
        } else {
            for (uint32_t r = 0; r < 64 && (mask >> r); r += 4) {
                uint32_t m = (mask >> r) & 15, n = m == 15 ? 4 : m == 7 ? 3 : m == 3 ? 2 : 1;
                uint32_t a = uint32_t(ids[r / 4]);
                if (uint64_t(a) + n <= capacity)
                    load_rows(p, src, capacity, r, a, n);
            }
        }
    } else {
        for (uint32_t r = 0; r < 64; r += 4) {
            uint32_t m = (mask >> r) & 15;
            if (!m)
                continue;
            auto ids = sl + row + r;
            const uint32_t a = uint32_t(ids[0]);
            if (m == 15 && a + 4ull <= capacity && uint32_t(ids[1]) == a + 1 &&
                uint32_t(ids[2]) == a + 2 && uint32_t(ids[3]) == a + 3) {
                load_rows(p, src, capacity, r, ids[0], 4);
            } else {
                for (uint32_t l = 0; l < 4; l++)
                    if ((m >> l) & 1) {
                        if (uint32_t(ids[l]) < capacity)
                            load_rows(p, src, capacity, r + l, ids[l], 1);
                        else {
                            native_device::pipe_fence<PIPE_MTE2, PIPE_V, 7>();
                            asc_duplicate((__ubuf__ uint16_t *)(p + (r + l) * 128), uint16_t(0),
                                          64u);
                            asc_duplicate((__ubuf__ uint16_t *)(p + 8192 + (r + l) * 32),
                                          uint16_t(0), 16u);
                            reset_mask_full();
                            native_device::pipe_fence<PIPE_V, PIPE_MTE2, 7>();
                        }
                    }
            }
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ::event_t(3 * buf));
}

__aicore__ inline void gather_store(__gm__ Panel *ws, uint32_t buf) {
    using namespace fp4;
    auto p = ub_ptr<uint8_t>(kIn + buf * kBytes);
    auto val = ub_ptr<half>(kTmp);
    auto mag = ub_ptr<int16_t>(kTmp);
    auto factor = ub_ptr<half>(kFactors);
    // Correct |rank| > 4 by adding the excess half bits above 4 (0x4400).
    // Magnitudes become [0,1,2,3,4,6,8,12], then multiply by S/2.
    auto threshold = ub_ptr<int16_t>(kThreshold);
    wait_flag(PIPE_MTE2, PIPE_V, ::event_t(3 * buf));
    // FP32 softmax enables only the low 64 lanes. Unpack needs all 128.
    asc_set_mask_norm();
    asc_set_vector_mask(UINT64_MAX, UINT64_MAX);
#pragma unroll
    for (uint32_t b = 0; b < 2; ++b) {
        auto a = ub_ptr<half>(kOut + b * 16384);
        auto bits = ub_ptr<int16_t>(kOut + b * 16384);
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(b));
        // Split each operation into independent 4096-lane halves.
        // Source phases: mag=1, threshold/bits/factor=0. Reuse threshold across halves.
        asc_int42half(a, (__ubuf__ int4b_t *)(p + 4096 * b), 32, 1, 1, 8, 2);
        asc_int42half(a + 4096, (__ubuf__ int4b_t *)(p + 4096 * b + 2048), 32, 1, 1, 8, 2);
        asc_abs(val, a, 32, 1, 1, 8, 8);
        asc_abs(val + 4096, a + 4096, 32, 1, 1, 8, 8);
        asc_brcb((__ubuf__ uint16_t *)factor, (__ubuf__ uint16_t *)(p + 8192 + 1024 * b), 1, 8, 64);
        if (b == 1)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(buf));
        asc_sub_relu(mag, mag, threshold, 32, 1, 1, 1, 8, 8, 8);
        asc_sub_relu(mag + 4096, mag + 4096, threshold, 32, 1, 1, 1, 8, 8, 8);
        asc_add(mag, bits, mag, 32, 1, 1, 1, 8, 8, 8);
        asc_add(mag + 4096, bits + 4096, mag + 4096, 32, 1, 1, 1, 8, 8, 8);
        asc_mul(a, val, factor, 32, 1, 1, 1, 8, 8, 8);
        asc_mul(a + 4096, val + 4096, factor + 4096, 32, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ::event_t(b));
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(b));
        asc_copy_ub2gm(ws + b * 8192, a, 16384u);
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(b));
    }
    reset_mask_full();
}
