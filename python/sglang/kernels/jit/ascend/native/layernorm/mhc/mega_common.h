#pragma once
#include <common/arch2201.h>
#include <mhc/params.h>
#include <cstdint>
#if defined(__NPU_ARCH__)
#include <common/device.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#endif

namespace mhc {
#if defined(__NPU_ARCH__)
#define MHC_MEGA_API __aicore__
#else
#define MHC_MEGA_API
#endif

// V4.1 fused mega-mHC geometry (B=4, H=5120, C=24 -> stride 32).
inline constexpr uint32_t kMegaBranches = 4;
inline constexpr uint32_t kMegaWidth = 5120;
inline constexpr uint32_t kMegaInputWidth = kMegaBranches * kMegaWidth; // 20480
inline constexpr uint32_t kMegaProjCols = kMegaBranches * (kMegaBranches + 2); // 24
inline constexpr uint32_t kMegaProjStride = 32;
inline constexpr uint32_t kMegaTileH = 1024;
inline constexpr uint32_t kMegaPanels = kMegaWidth / kMegaTileH; // 5
inline constexpr uint32_t kMegaL2SkewBytes = 16384; // 16 KiB per-AIC L2 set skew
inline constexpr uint32_t kMegaL2SkewFloats = kMegaL2SkewBytes / kFp32Bytes;
inline constexpr uint32_t kMegaWsAlign = 512;
inline constexpr float kMegaInvWidth = 1.0f / float(kMegaWidth);
inline constexpr float kMegaInvInputWidth = 1.0f / float(kMegaInputWidth);
inline constexpr float kMegaNormEps = 1e-20f;
inline constexpr float kMegaHcEps = 1e-6f;

static_assert(kMegaTileH * kMegaPanels == kMegaWidth);

struct MegaParams {
    uint64_t rows;
    uint64_t padded_rows;
    uint32_t tile_rows;
    uint32_t l1_tile_k;
    uint32_t splits;
    uint32_t row_groups;
    uint32_t cube_cores;
    uint32_t vector_cores;
    float epsilon;
};

MHC_MEGA_API inline constexpr uint64_t mega_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

MHC_MEGA_API inline constexpr uint32_t mega_tile_h(uint32_t splits) {
    return splits > 1 ? (kMegaWidth / splits) : kMegaTileH;
}

// Single-allocation GM workspace offsets for mega_mixed (splits = 20, 10, 5, or 1).
struct MegaMixedWorkspaceLayout {
    uint64_t tile_h;               // 256 (s=20), 512 (s=10), or 1024 (s=5 or s=1)
    uint64_t bridge_slot_floats;   // 4 * BM * tile_h
    uint64_t bridge_group_floats;  // 2 * bridge_slot_floats + 4096 (16 KiB L2 skew)
    uint64_t bridge_offset;
    uint64_t collapsed_offset;     // Mode B1: [padded_rows, 5120] BF16; Mode B2: [2*cube, BM/2, 5120] BF16
    uint64_t prod_group_floats;    // Mode B2 only
    uint64_t prod_offset;          // Mode B2 only
    uint64_t hc_sq_offset;         // Mode B1 only: [splits, padded_rows] FP32
    uint64_t proj_offset;          // Mode B1 only: [splits, padded_rows, 32] FP32
    uint64_t total_bytes;

    MHC_MEGA_API constexpr MegaMixedWorkspaceLayout(uint64_t padded_rows, uint32_t tile_rows,
                                                    uint32_t splits, uint32_t cube_groups)
        : tile_h(mega_tile_h(splits)),
          bridge_slot_floats(uint64_t(kMegaBranches) * tile_rows * tile_h),
          bridge_group_floats(uint64_t(kSlots) * bridge_slot_floats + kMegaL2SkewFloats),
          bridge_offset(0),
          collapsed_offset(
              mega_align_up(uint64_t(cube_groups) * bridge_group_floats * kFp32Bytes, kMegaWsAlign)),
          prod_group_floats(
              mega_align_up(uint64_t(kSlots) * tile_rows * kMegaProjStride, kMegaL2SkewFloats)),
          prod_offset(
              mega_align_up(collapsed_offset +
                                (splits > 1
                                     ? padded_rows * kMegaWidth * kBf16Bytes
                                     : uint64_t(cube_groups) * tile_rows * kMegaWidth * kBf16Bytes),
                            kMegaWsAlign)),
          hc_sq_offset(
              splits > 1
                  ? prod_offset
                  : mega_align_up(prod_offset + uint64_t(cube_groups) * prod_group_floats * kFp32Bytes,
                                  kMegaWsAlign)),
          proj_offset(
              splits > 1
                  ? mega_align_up(hc_sq_offset + uint64_t(splits) * padded_rows * kFp32Bytes,
                                  kMegaWsAlign)
                  : hc_sq_offset),
          total_bytes(
              splits > 1
                  ? mega_align_up(proj_offset +
                                      uint64_t(splits) * padded_rows * kMegaProjStride * kFp32Bytes,
                                  kMegaWsAlign)
                  : hc_sq_offset) {}
};

#if !defined(__NPU_ARCH__)
inline MegaParams mega_plan(uint64_t rows, uint32_t cube_cores, uint32_t vector_cores,
                            float epsilon) {
    MegaParams p{};
    p.rows = rows;
    p.cube_cores = cube_cores;
    p.vector_cores = vector_cores;
    p.epsilon = epsilon;
    // Full-chip split-K dispatch across all 20 AICs + 40 AIVs on 910B3:
    //   M <= 16:   splits=20, rg=1, BM=16, H_tile=256 (all 4 fn branches L1-preloaded)
    //   17..32:    splits=10, rg=2, BM=16, H_tile=512 (all 4 fn branches L1-preloaded)
    //   33..192:   splits=5,  rg=4, BM=16, H_tile=1024
    //   193..384:  splits=5,  rg=4, BM=32, H_tile=1024
    //   M > 384:   splits=1,  rg=20, BM=32, H_tile=1024 (zero SyncAll, even row distribution)
    if (rows <= 16 && cube_cores >= 20 && cube_cores % 20 == 0) {
        p.splits = 20;
        p.row_groups = cube_cores / 20;
        p.tile_rows = 16;
        p.l1_tile_k = 256;
        p.padded_rows = 64;
    } else if (rows <= 32 && cube_cores >= 10 && cube_cores % 10 == 0) {
        p.splits = 10;
        p.row_groups = cube_cores / 10;
        p.tile_rows = 16;
        p.l1_tile_k = 512;
        p.padded_rows = 64;
    } else if (rows <= 384 && cube_cores >= kMegaPanels && cube_cores % kMegaPanels == 0) {
        p.splits = kMegaPanels;
        p.row_groups = cube_cores / kMegaPanels;
        p.tile_rows = rows <= 64 ? 16 : 32;
        p.l1_tile_k = 512;
        p.padded_rows = mega_align_up(rows ? rows : 1, 64);
    } else {
        p.splits = 1;
        p.row_groups = cube_cores;
        // 385..640: 1 wave of BM=32 (40 MiB bridge).
        // 641..1280: 1 wave of BM=64 (halves fn L2->L1 loads!).
        // >1280: multi-wave BM=32 (40 MiB bridge, half pipeline bubble, L1TileK=512).
        p.tile_rows = (rows > 640 && rows <= 1280) ? 64 : 32;
        p.l1_tile_k = p.tile_rows == 64 ? 256 : 512;
        p.padded_rows = mega_align_up(rows ? rows : 1, p.tile_rows);
    }
    return p;
}

inline uint64_t mega_workspace_bytes(const MegaParams &p) {
    return MegaMixedWorkspaceLayout(p.padded_rows, p.tile_rows, p.splits, p.splits * p.row_groups)
        .total_bytes;
}
#endif

#if defined(__NPU_ARCH__)
// ============================================================================
// Device-side UB helpers & optimized B=4 Sinkhorn routines
// ============================================================================

MHC_MEGA_API inline float mega_rsqrt_f32(float x) {
    if (x == __builtin_inff())
        return 0.0f;
    if (!(x > 0.0f))
        return x == 0.0f ? __builtin_inff() : __builtin_nanf("");
    union {
        float f;
        uint32_t u;
    } bits{x};
    bits.u = 0x5f375a86U - (bits.u >> 1);
    float y = bits.f;
    const float half_x = 0.5f * x;
    y = y * (1.5f - (half_x * y) * y);
    y = y * (1.5f - (half_x * y) * y);
    y = y * (1.5f - (half_x * y) * y);
    return y;
}

MHC_MEGA_API inline constexpr bool in_ub_bank(uint32_t off, uint32_t size, uint32_t bank) {
    const uint32_t lo = bank * uint32_t(arch2201::kUbBankBytes);
    const uint32_t hi = bank == 2 ? uint32_t(arch2201::kUbBytes)
                                  : (bank + 1) * uint32_t(arch2201::kUbBankBytes);
    return off >= lo && off + size <= hi;
}
MHC_MEGA_API inline constexpr bool is_bg0(uint32_t off) { return (off & 511U) == 0U; }
MHC_MEGA_API inline constexpr bool is_bg1(uint32_t off) { return (off & 511U) == 256U; }

struct MegaSinkhornConstants {
    float pre_scale;
    float post_scale;
    float matrix_scale;
    bool initialized = false;
};

struct MegaSinkhornConstUb {
    uint32_t base;          // +0x0000: 256 B
    uint32_t ones;          // +0x0100: 512 B
    uint32_t gate_bias;     // +0x0300: 512 B
    uint32_t mat_bias;      // +0x0500: 1024 B
    uint32_t gate_index;    // +0x0900: 512 B
    uint32_t mat_index;     // +0x0B00: 1024 B
    uint32_t lane_tmp;      // +0x0F00: 256 B
    uint32_t broad_a;       // +0x1100: 1024 B (BG1)
    uint32_t col01_a;       // +0x1500: 256 B (BG1)
    uint32_t col23_a;       // +0x1600: 256 B (BG0)
    uint32_t red_a;         // +0x1700: 256 B (BG1)
    uint32_t broad_b;       // +0x1900: 1024 B (BG1)
    uint32_t col01_b;       // +0x1D00: 256 B (BG1)
    uint32_t col23_b;       // +0x1E00: 256 B (BG0)
    uint32_t red_b;         // +0x1F00: 256 B (BG1)
    uint32_t end;           // +0x2000 (8 KiB)

    MHC_MEGA_API constexpr explicit MegaSinkhornConstUb(uint32_t origin)
        : base(origin + 0x0000),
          ones(origin + 0x0100),
          gate_bias(origin + 0x0300),
          mat_bias(origin + 0x0500),
          gate_index(origin + 0x0900),
          mat_index(origin + 0x0B00),
          lane_tmp(origin + 0x0F00),
          broad_a(origin + 0x1100),
          col01_a(origin + 0x1500),
          col23_a(origin + 0x1600),
          red_a(origin + 0x1700),
          broad_b(origin + 0x1900),
          col01_b(origin + 0x1D00),
          col23_b(origin + 0x1E00),
          red_b(origin + 0x1F00),
          end(origin + 0x2000) {}
};

struct MegaSinkhornBatchUb {
    uint32_t proj;   // +0x0000: 1024 B (8 * 32 floats)
    uint32_t stat;   // +0x0400: 256 B
    uint32_t gate;   // +0x0500: 512 B
    uint32_t mat;    // +0x0800: 1024 B (s0=BG0, s1=BG1, s2=BG0, s3=BG1!)
    uint32_t end;    // +0x0C00 (3 KiB)

    MHC_MEGA_API constexpr explicit MegaSinkhornBatchUb(uint32_t origin)
        : proj(origin + 0x0000),
          stat(origin + 0x0400),
          gate(origin + 0x0500),
          mat(origin + 0x0800),
          end(origin + 0x0C00) {}
};

// Fast vectorized init of B=4, 8-row Sinkhorn gather indices & biases (12 vector ops).
__aicore__ inline void init_sinkhorn_batch8_consts(
    const MegaSinkhornConstUb &c, __gm__ float *scale_gm, __gm__ float *base_gm,
    MegaSinkhornConstants &sc) {
    if (sc.initialized)
        return;
    using native_device::ub_ptr;
    auto base_ub = ub_ptr<float>(c.base);
    auto ones_ub = ub_ptr<float>(c.ones);
    auto gate_bias = ub_ptr<float>(c.gate_bias);
    auto mat_bias = ub_ptr<float>(c.mat_bias);
    auto gate_idx = ub_ptr<int32_t>(c.gate_index);
    auto mat_idx = ub_ptr<int32_t>(c.mat_index);
    auto lane_bytes = ub_ptr<int32_t>(c.lane_tmp);
    auto row_bytes = ub_ptr<int32_t>(c.lane_tmp + 32);
    auto row_brcb = ub_ptr<int32_t>(c.broad_a);
    auto bias_idx = ub_ptr<int32_t>(c.broad_b);

    native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
    asc_copy_gm2ub_align(base_ub, base_gm, 1, kMegaProjCols * kFp32Bytes, 0, 0, 0, 0);
    sc.pre_scale = scale_gm[0];
    sc.post_scale = scale_gm[1];
    sc.matrix_scale = scale_gm[2];

#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        lane_bytes[i] = int32_t(i * kFp32Bytes);
        row_bytes[i] = int32_t(i * kMegaProjStride * kFp32Bytes);
    }
    native_device::pipe_fence<PIPE_S, PIPE_V, 0>();

    asc_set_mask_norm();
    asc_set_vector_mask(0, UINT64_MAX);
    asc_duplicate(ones_ub, 1.0f, 2, 1, kRepeatBlocks);
    asc_duplicate(gate_bias, 0.0f, 2, 1, kRepeatBlocks);
    asc_duplicate(mat_bias, -__builtin_inff(), 4, 1, kRepeatBlocks);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(row_brcb),
             reinterpret_cast<__ubuf__ uint32_t *>(row_bytes), 1, kRepeatBlocks, 1);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, UINT64_MAX);
    asc_add(gate_idx, row_brcb, lane_bytes, 1, 1, 1, 0, kRepeatBlocks, kRepeatBlocks, 0);
    asc_add_scalar(bias_idx + 0 * 64, lane_bytes, int32_t(0), 1, 1, 0, kRepeatBlocks, 0);
    asc_add_scalar(bias_idx + 1 * 64, lane_bytes, int32_t(4 * 4), 1, 1, 0, kRepeatBlocks, 0);
    asc_add_scalar(bias_idx + 2 * 64, lane_bytes, int32_t(8 * 4), 1, 1, 0, kRepeatBlocks, 0);
    asc_add_scalar(bias_idx + 3 * 64, lane_bytes, int32_t(12 * 4), 1, 1, 0, kRepeatBlocks, 0);
    pipe_barrier(PIPE_V);

    asc_add_scalar(gate_idx + 64, gate_idx, int32_t(4 * 4), 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_add_scalar(mat_idx + 0 * 64, gate_idx, int32_t(8 * 4), 1, 1, 1, kRepeatBlocks,
                   kRepeatBlocks);
    asc_add_scalar(mat_idx + 1 * 64, gate_idx, int32_t(12 * 4), 1, 1, 1, kRepeatBlocks,
                   kRepeatBlocks);
    asc_add_scalar(mat_idx + 2 * 64, gate_idx, int32_t(16 * 4), 1, 1, 1, kRepeatBlocks,
                   kRepeatBlocks);
    asc_add_scalar(mat_idx + 3 * 64, gate_idx, int32_t(20 * 4), 1, 1, 1, kRepeatBlocks,
                   kRepeatBlocks);

    native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();
    constexpr uint64_t kLiveMask = UINT64_C(0x0F0F0F0F0F0F0F0F);
    asc_set_vector_mask(0, kLiveMask);
    asc_gather(gate_bias, base_ub, reinterpret_cast<__ubuf__ uint32_t *>(bias_idx), kRepeatBlocks,
               2);
    asc_gather(mat_bias, base_ub, reinterpret_cast<__ubuf__ uint32_t *>(bias_idx + 2 * 64),
               kRepeatBlocks, 2);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, UINT64_MAX);
    asc_add_scalar(bias_idx + 0 * 64, lane_bytes, int32_t(16 * 4), 1, 1, 0, kRepeatBlocks, 0);
    asc_add_scalar(bias_idx + 1 * 64, lane_bytes, int32_t(20 * 4), 1, 1, 0, kRepeatBlocks, 0);
    pipe_barrier(PIPE_V);
    asc_set_vector_mask(0, kLiveMask);
    asc_gather(mat_bias + 2 * 64, base_ub, reinterpret_cast<__ubuf__ uint32_t *>(bias_idx),
               kRepeatBlocks, 2);
    pipe_barrier(PIPE_V);
    asc_set_vector_mask(0, UINT64_MAX);
    sc.initialized = true;
}

__aicore__ inline void run_sinkhorn_interleaved_2x8(
    const MegaSinkhornConstUb &c, const MegaSinkhornBatchUb &a, const MegaSinkhornBatchUb &b,
    const MegaSinkhornConstants &sc, float epsilon, uint64_t row_a, uint32_t valid_a,
    uint64_t row_b, uint32_t valid_b, __gm__ float *next_pre, __gm__ float *next_post,
    __gm__ float *next_comb) {
    using native_device::ub_ptr;
    const bool has_b = valid_b > 0;
    constexpr uint64_t kLiveMask = UINT64_C(0x0F0F0F0F0F0F0F0F);

    auto ones = ub_ptr<float>(c.ones);
    auto gate_bias = ub_ptr<float>(c.gate_bias);
    auto mat_bias = ub_ptr<float>(c.mat_bias);
    auto gate_idx = ub_ptr<uint32_t>(c.gate_index);
    auto mat_idx = ub_ptr<uint32_t>(c.mat_index);

    auto proj_a = ub_ptr<float>(a.proj), stat_a = ub_ptr<float>(a.stat);
    auto gate_a = ub_ptr<float>(a.gate), mat_a = ub_ptr<float>(a.mat);
    auto broad_a = ub_ptr<float>(c.broad_a), red_a = ub_ptr<float>(c.red_a);
    auto col01_a = ub_ptr<float>(c.col01_a), col23_a = ub_ptr<float>(c.col23_a);

    auto proj_b = ub_ptr<float>(b.proj), stat_b = ub_ptr<float>(b.stat);
    auto gate_b = ub_ptr<float>(b.gate), mat_b = ub_ptr<float>(b.mat);
    auto broad_b = ub_ptr<float>(c.broad_b), red_b = ub_ptr<float>(c.red_b);
    auto col01_b = ub_ptr<float>(c.col01_b), col23_b = ub_ptr<float>(c.col23_b);

    asc_set_mask_norm();
    asc_set_vector_mask(0, 0xFFULL);
    asc_mul_scalar(stat_a, stat_a, kMegaInvInputWidth, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b)
        asc_mul_scalar(stat_b, stat_b, kMegaInvInputWidth, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_add_scalar(stat_a, stat_a, epsilon, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b)
        asc_add_scalar(stat_b, stat_b, epsilon, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_sqrt(stat_a, stat_a, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b)
        asc_sqrt(stat_b, stat_b, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_div(stat_a, ones, stat_a, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    if (has_b)
        asc_div(stat_b, ones, stat_b, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);

    asc_set_vector_mask(0, UINT64_MAX);
    asc_duplicate(gate_a, 0.0f, 2, 1, kRepeatBlocks);
    asc_duplicate(mat_a, 0.0f, 4, 1, kRepeatBlocks);
    if (has_b) {
        asc_duplicate(gate_b, 0.0f, 2, 1, kRepeatBlocks);
        asc_duplicate(mat_b, 0.0f, 4, 1, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, kLiveMask);
    asc_gather(gate_a, proj_a, gate_idx, kRepeatBlocks, 2);
    asc_gather(mat_a, proj_a, mat_idx, kRepeatBlocks, 4);
    if (has_b) {
        asc_gather(gate_b, proj_b, gate_idx, kRepeatBlocks, 2);
        asc_gather(mat_b, proj_b, mat_idx, kRepeatBlocks, 4);
    }
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_a),
             reinterpret_cast<__ubuf__ uint32_t *>(stat_a), 1, kRepeatBlocks, 1);
    if (has_b)
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_b),
                 reinterpret_cast<__ubuf__ uint32_t *>(stat_b), 1, kRepeatBlocks, 1);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, UINT64_MAX);
    asc_mul(gate_a, gate_a, broad_a, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    asc_mul(gate_a + 64, gate_a + 64, broad_a, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
            kRepeatBlocks);
    asc_mul(mat_a, mat_a, broad_a, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, 0);
    if (has_b) {
        asc_mul(gate_b, gate_b, broad_b, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        asc_mul(gate_b + 64, gate_b + 64, broad_b, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        asc_mul(mat_b, mat_b, broad_b, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, 0);
    }
    pipe_barrier(PIPE_V);

    asc_mul_scalar(gate_a, gate_a, sc.pre_scale, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_mul_scalar(gate_a + 64, gate_a + 64, sc.post_scale, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_mul_scalar(mat_a, mat_a, sc.matrix_scale, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b) {
        asc_mul_scalar(gate_b, gate_b, sc.pre_scale, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_mul_scalar(gate_b + 64, gate_b + 64, sc.post_scale, 1, 1, 1, kRepeatBlocks,
                       kRepeatBlocks);
        asc_mul_scalar(mat_b, mat_b, sc.matrix_scale, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_add(gate_a, gate_a, gate_bias, 2, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    asc_add(mat_a, mat_a, mat_bias, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    if (has_b) {
        asc_add(gate_b, gate_b, gate_bias, 2, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        asc_add(mat_b, mat_b, mat_bias, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_mul_scalar(gate_a, gate_a, -1.0f, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_datablock_reduce_max(red_a, mat_a, 4, 1, 1, kRepeatBlocks);
    if (has_b) {
        asc_mul_scalar(gate_b, gate_b, -1.0f, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_datablock_reduce_max(red_b, mat_b, 4, 1, 1, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_exp(gate_a, gate_a, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_a),
             reinterpret_cast<__ubuf__ uint32_t *>(red_a), 1, kRepeatBlocks, 4);
    if (has_b) {
        asc_exp(gate_b, gate_b, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_b),
                 reinterpret_cast<__ubuf__ uint32_t *>(red_b), 1, kRepeatBlocks, 4);
    }
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, UINT64_MAX);
    asc_add_scalar(gate_a, gate_a, 1.0f, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_sub(mat_a, mat_a, broad_a, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    if (has_b) {
        asc_add_scalar(gate_b, gate_b, 1.0f, 2, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_sub(mat_b, mat_b, broad_b, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_div(gate_a, ones, gate_a, 2, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    asc_exp(mat_a, mat_a, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b) {
        asc_div(gate_b, ones, gate_b, 2, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        asc_exp(mat_b, mat_b, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);

    asc_add_scalar(gate_a, gate_a, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_mul_scalar(gate_a + 64, gate_a + 64, 2.0f, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    if (has_b) {
        asc_add_scalar(gate_b, gate_b, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
        asc_mul_scalar(gate_b + 64, gate_b + 64, 2.0f, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    }
    pipe_barrier(PIPE_V);
    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 4>();
    asc_copy_ub2gm_align(next_pre + row_a * kMegaBranches, gate_a, uint16_t(valid_a),
                         kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
    asc_copy_ub2gm_align(next_post + row_a * kMegaBranches, gate_a + 64, uint16_t(valid_a),
                         kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
    if (has_b) {
        asc_copy_ub2gm_align(next_pre + row_b * kMegaBranches, gate_b, uint16_t(valid_b),
                             kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
        asc_copy_ub2gm_align(next_post + row_b * kMegaBranches, gate_b + 64, uint16_t(valid_b),
                             kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
    }

    constexpr uint64_t kRedMask = (UINT64_C(1) << 32) - 1;
    for (uint32_t iter = 0; iter < kSinkhornIterations; ++iter) {
        asc_set_vector_mask(0, UINT64_MAX);
        asc_datablock_reduce_sum(red_a, mat_a, 4, 1, 1, kRepeatBlocks);
        if (has_b)
            asc_datablock_reduce_sum(red_b, mat_b, 4, 1, 1, kRepeatBlocks);
        pipe_barrier(PIPE_V);

        if (iter) {
            asc_set_vector_mask(0, kRedMask);
            asc_add_scalar(red_a, red_a, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
            if (has_b)
                asc_add_scalar(red_b, red_b, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
            pipe_barrier(PIPE_V);
        }

        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_a),
                 reinterpret_cast<__ubuf__ uint32_t *>(red_a), 1, kRepeatBlocks, 4);
        if (has_b)
            asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad_b),
                     reinterpret_cast<__ubuf__ uint32_t *>(red_b), 1, kRepeatBlocks, 4);
        pipe_barrier(PIPE_V);

        asc_set_vector_mask(0, UINT64_MAX);
        asc_div(mat_a, mat_a, broad_a, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        if (has_b)
            asc_div(mat_b, mat_b, broad_b, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);

        if (!iter) {
            asc_set_vector_mask(0, kLiveMask);
            asc_add_scalar(mat_a, mat_a, kMegaHcEps, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
            if (has_b)
                asc_add_scalar(mat_b, mat_b, kMegaHcEps, 4, 1, 1, kRepeatBlocks, kRepeatBlocks);
            pipe_barrier(PIPE_V);
        }

        asc_set_vector_mask(0, UINT64_MAX);
        asc_add(col01_a, mat_a, mat_a + 64, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        asc_add(col23_a, mat_a + 128, mat_a + 192, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                kRepeatBlocks);
        if (has_b) {
            asc_add(col01_b, mat_b, mat_b + 64, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                    kRepeatBlocks);
            asc_add(col23_b, mat_b + 128, mat_b + 192, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                    kRepeatBlocks);
        }
        pipe_barrier(PIPE_V);

        asc_add(col01_a, col01_a, col23_a, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        if (has_b)
            asc_add(col01_b, col01_b, col23_b, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks,
                    kRepeatBlocks);
        pipe_barrier(PIPE_V);

        asc_add_scalar(col01_a, col01_a, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
        if (has_b)
            asc_add_scalar(col01_b, col01_b, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);

        asc_div(mat_a, mat_a, col01_a, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, 0);
        if (has_b)
            asc_div(mat_b, mat_b, col01_b, 4, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, 0);
        pipe_barrier(PIPE_V);
    }

    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 4>();
    constexpr uint32_t kCombRowGap = (kMegaBranches * kMegaBranches - kMegaBranches) * kFp32Bytes;
#pragma unroll
    for (uint32_t s = 0; s < kMegaBranches; ++s) {
        asc_copy_ub2gm_align(next_comb + (row_a * kMegaBranches + s) * kMegaBranches,
                             mat_a + s * 64, uint16_t(valid_a), kMegaBranches * kFp32Bytes, 0, 0,
                             0, kCombRowGap);
        if (has_b) {
            asc_copy_ub2gm_align(next_comb + (row_b * kMegaBranches + s) * kMegaBranches,
                                 mat_b + s * 64, uint16_t(valid_b), kMegaBranches * kFp32Bytes, 0,
                                 0, 0, kCombRowGap);
        }
    }
    native_device::pipe_fence<PIPE_MTE3, PIPE_V, 4>();
}

// Preload row1 Sinkhorn constants into Bank 1 (hidden behind AIC MMAD before SyncAll).
// Arena uses 0x600 B (1536 B): gate_bias(+0x100 BG1), mat_bias(+0x200 BG0),
// gate_idx(+0x300 BG1), mat_idx(+0x400 BG0), ones(+0x500 BG1).
__aicore__ inline void init_sinkhorn_row1_consts(
    uint32_t const_origin, __gm__ float *scale_gm, __gm__ float *base_gm,
    MegaSinkhornConstants &sc) {
    using native_device::ub_ptr;
    auto gate_bias = ub_ptr<float>(const_origin + 0x100);
    auto mat_bias = ub_ptr<float>(const_origin + 0x200);
    auto gate_idx = ub_ptr<uint32_t>(const_origin + 0x300);
    auto mat_idx = ub_ptr<uint32_t>(const_origin + 0x400);
    auto ones = ub_ptr<float>(const_origin + 0x500);

    sc.pre_scale = scale_gm[0];
    sc.post_scale = scale_gm[1];
    sc.matrix_scale = scale_gm[2];

    asc_set_mask_norm();
    asc_set_vector_mask(0, UINT64_MAX);
    asc_duplicate(ones, 1.0f, 1, 1, kRepeatBlocks);
    asc_duplicate(gate_bias, 0.0f, 1, 1, kRepeatBlocks);
    asc_duplicate(mat_bias, -__builtin_inff(), 1, 1, kRepeatBlocks);

    native_device::pipe_fence<PIPE_V, PIPE_MTE2, 2>();
    asc_copy_gm2ub_align(gate_bias, base_gm, 2, kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
    asc_copy_gm2ub_align(mat_bias, base_gm + 2 * kMegaBranches, kMegaBranches,
                         kMegaBranches * kFp32Bytes, 0, 0, 0, 0);

    native_device::pipe_fence<PIPE_V, PIPE_S, 0>();
#pragma unroll
    for (uint32_t lane = 0; lane < 8; ++lane) {
        gate_idx[lane] = lane * kFp32Bytes;
        gate_idx[8 + lane] = (kMegaBranches + lane) * kFp32Bytes;
        mat_idx[lane] = (2 * kMegaBranches + lane) * kFp32Bytes;
        mat_idx[8 + lane] = (3 * kMegaBranches + lane) * kFp32Bytes;
        mat_idx[16 + lane] = (4 * kMegaBranches + lane) * kFp32Bytes;
        mat_idx[24 + lane] = (5 * kMegaBranches + lane) * kFp32Bytes;
    }
    native_device::pipe_fence<PIPE_S, PIPE_V, 0>();
    native_device::pipe_fence<PIPE_MTE2, PIPE_V, 2>();

    constexpr uint64_t kMatLive = UINT64_C(0x000000000F0F0F0F);
    asc_set_vector_mask(0, ~kMatLive);
    asc_duplicate(mat_bias, -__builtin_inff(), 1, 1, kRepeatBlocks);
    pipe_barrier(PIPE_V);
    asc_set_vector_mask(0, UINT64_MAX);
    sc.initialized = true;
}

// Fast single-row Sinkhorn with preloaded constants (const_origin in Bank 1, work_origin in Bank 2)
// and scalar FP32 inv_rms (zero SFU sqrt/div barriers).
__aicore__ inline void run_sinkhorn_row1_preloaded(
    uint32_t const_origin, uint32_t work_origin, __ubuf__ float *proj_ub, float hc_sq_val,
    const MegaSinkhornConstants &sc, float epsilon, uint64_t row, __gm__ float *next_pre,
    __gm__ float *next_post, __gm__ float *next_comb) {
    using native_device::ub_ptr;
    auto gate_bias = ub_ptr<float>(const_origin + 0x100); // Bank 1 BG1
    auto mat_bias = ub_ptr<float>(const_origin + 0x200);  // Bank 1 BG0
    auto gate_idx = ub_ptr<uint32_t>(const_origin + 0x300);
    auto mat_idx = ub_ptr<uint32_t>(const_origin + 0x400);
    auto ones = ub_ptr<float>(const_origin + 0x500);      // Bank 1 BG1

    auto gate = ub_ptr<float>(work_origin + 0x000);       // Bank 2 BG0
    auto mat = ub_ptr<float>(work_origin + 0x100);        // Bank 2 BG1
    auto broad = ub_ptr<float>(work_origin + 0x200);      // Bank 2 BG0
    auto red = ub_ptr<float>(work_origin + 0x300);        // Bank 2 BG1
    auto col = ub_ptr<float>(work_origin + 0x400);        // Bank 2 BG0

    const float inv_rms = mega_rsqrt_f32(hc_sq_val * kMegaInvInputWidth + epsilon);

    constexpr uint64_t kGateLive = UINT64_C(0x0000000000000F0F);
    constexpr uint64_t kMatLive = UINT64_C(0x000000000F0F0F0F);
    constexpr uint64_t kMatAll = UINT64_C(0x00000000FFFFFFFF);

    asc_set_mask_norm();
    asc_set_vector_mask(0, UINT64_MAX);
    asc_duplicate(gate, 0.0f, 1, 1, kRepeatBlocks);
    asc_duplicate(mat, 0.0f, 1, 1, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, kGateLive);
    asc_gather(gate, proj_ub, gate_idx, kRepeatBlocks, 1);
    asc_set_vector_mask(0, kMatLive);
    asc_gather(mat, proj_ub, mat_idx, kRepeatBlocks, 1);
    pipe_barrier(PIPE_V);

    // Fuse inv_rms * scale into a single scalar multiply per group!
    asc_set_vector_mask(0, 0xFFULL);
    asc_mul_scalar(gate, gate, inv_rms * sc.pre_scale, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_mul_scalar(gate + 8, gate + 8, inv_rms * sc.post_scale, 1, 1, 1, kRepeatBlocks,
                   kRepeatBlocks);
    asc_set_vector_mask(0, kMatAll);
    asc_mul_scalar(mat, mat, inv_rms * sc.matrix_scale, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFFFULL);
    asc_add(gate, gate, gate_bias, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    asc_set_vector_mask(0, kMatAll);
    asc_add(mat, mat, mat_bias, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFFFULL);
    asc_mul_scalar(gate, gate, -1.0f, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_set_vector_mask(0, kMatAll);
    asc_datablock_reduce_max(red, mat, 1, 1, 1, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFFFULL);
    asc_exp(gate, gate, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad),
             reinterpret_cast<__ubuf__ uint32_t *>(red), 1, kRepeatBlocks, 1);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFFFULL);
    asc_add_scalar(gate, gate, 1.0f, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_set_vector_mask(0, kMatAll);
    asc_sub(mat, mat, broad, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFFFULL);
    asc_div(gate, ones, gate, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
    asc_set_vector_mask(0, kMatAll);
    asc_exp(mat, mat, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    asc_set_vector_mask(0, 0xFFULL);
    asc_add_scalar(gate, gate, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    asc_mul_scalar(gate + 8, gate + 8, 2.0f, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
    pipe_barrier(PIPE_V);

    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 4>();
    asc_copy_ub2gm_align(next_pre + row * kMegaBranches, gate, 1, kMegaBranches * kFp32Bytes, 0, 0,
                         0, 0);
    asc_copy_ub2gm_align(next_post + row * kMegaBranches, gate + 8, 1, kMegaBranches * kFp32Bytes,
                         0, 0, 0, 0);

    for (uint32_t iter = 0; iter < kSinkhornIterations; ++iter) {
        asc_set_vector_mask(0, kMatAll);
        asc_datablock_reduce_sum(red, mat, 1, 1, 1, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        if (iter) {
            asc_set_vector_mask(0, 0xFULL);
            asc_add_scalar(red, red, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
            pipe_barrier(PIPE_V);
        }
        asc_brcb(reinterpret_cast<__ubuf__ uint32_t *>(broad),
                 reinterpret_cast<__ubuf__ uint32_t *>(red), 1, kRepeatBlocks, 1);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, kMatAll);
        asc_div(mat, mat, broad, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        if (!iter) {
            asc_set_vector_mask(0, kMatLive);
            asc_add_scalar(mat, mat, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
            pipe_barrier(PIPE_V);
        }
        asc_set_vector_mask(0, 0xFFULL);
        asc_add(col, mat, mat + 8, 2, 1, 1, 1, 1, 2, 2);
        pipe_barrier(PIPE_V);
        asc_add(col, col, col + 8, 1, 1, 1, 1, kRepeatBlocks, kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        asc_add_scalar(col, col, kMegaHcEps, 1, 1, 1, kRepeatBlocks, kRepeatBlocks);
        pipe_barrier(PIPE_V);
        asc_set_vector_mask(0, kMatAll);
        asc_div(mat, mat, col, 1, 1, 1, 0, kRepeatBlocks, kRepeatBlocks, 0);
        pipe_barrier(PIPE_V);
    }

    native_device::pipe_fence<PIPE_V, PIPE_MTE3, 4>();
    asc_copy_ub2gm_align(next_comb + row * kMegaBranches * kMegaBranches, mat, kMegaBranches,
                         kMegaBranches * kFp32Bytes, 0, 0, 0, 0);
    native_device::pipe_fence<PIPE_MTE3, PIPE_V, 4>();
}

#endif // __NPU_ARCH__

#undef MHC_MEGA_API
} // namespace mhc
