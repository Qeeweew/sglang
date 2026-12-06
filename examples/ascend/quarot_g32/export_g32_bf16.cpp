#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
constexpr uint32_t kSigns = 0x9e3779b9u;
inline float nearest_int4(float value) { return std::clamp(std::nearbyint(value), -8.f, 7.f); }
} // namespace

// Calibration-free BF16 -> QuaRot H32 + signed INT4 G32 weight fitter.
//
// src_bf16 : [experts, rows, depth] bfloat16 (uint16_t raw bits)
// packed   : [experts, rows, depth / 2] uint8 (low signed nibble first)
// metadata : [experts, rows, depth / 64 + 4] uint8 (paired (t-9) nibbles + LE FP32 row unit)
//
// Mathematical contract:
// - Runtime h32_quant / swiglu_h32_quant applies unnormalized Sylvester H32 (H^2 = 32*I).
// - When input_sign_fold != 0, input basis is R = D * H / sqrt(32); else R = H / sqrt(32).
// - When is_gate_up != 0 and mid_sign_fold != 0, rows [rows/2, rows) (up_proj) multiply by
//   D[local_r % 32] before rounding so SwiGLU outputs D * mid with zero runtime sign ops.
// - When is_gate_up != 0 and interleaved != 0 (requires (rows/2) % 256 == 0), gate and up
//   halves are each permuted by the 8x32 panel interleave for swiglu_h32(interleaved=True).
// - Final row unit includes fold = 1 / sqrt(32), so (x H) @ (W R / sqrt(32))^T = x W^T.
extern "C" int export_g32_bf16(const uint16_t *src_bf16, uint8_t *packed, uint8_t *metadata,
                               int experts, int rows, int depth, int threads, int is_gate_up,
                               int interleaved, int input_sign_fold, int mid_sign_fold) {
    if (experts <= 0 || rows <= 0 || depth <= 0 || (depth % 64) != 0)
        return 1;
    const int half_rows = rows / 2;
    if (is_gate_up && ((rows % 2) != 0 || (interleaved && (half_rows % 256) != 0)))
        return 1;

    int invalid = 0;
    const int groups = depth / 32;
    const int meta_stride = groups / 2 + 4;
    const int pack_stride = depth / 2;
    const float inv_sqrt32 = 1.f / std::sqrt(32.f);
    const int64_t total_rows = int64_t(experts) * int64_t(rows);

#pragma omp parallel num_threads(threads) reduction(| : invalid)
    {
        std::vector<float> rotated(depth), step(groups), importance(groups);
        std::vector<int> factors(groups);
#pragma omp for schedule(static)
        for (int64_t idx = 0; idx < total_rows; ++idx) {
            const int expert = int(idx / rows);
            const int row = int(idx % rows);
            int dest_row = row;
            float row_sign = 1.f;
            if (is_gate_up) {
                const bool is_up = row >= half_rows;
                const int local_r = is_up ? (row - half_rows) : row;
                const int base = is_up ? half_rows : 0;
                const int dest_local =
                    interleaved ? ((local_r / 256) * 256 + (local_r % 32) * 8 + (local_r % 256) / 32)
                                : local_r;
                dest_row = base + dest_local;
                if (is_up && mid_sign_fold && !((kSigns >> (local_r % 32)) & 1u))
                    row_sign = -1.f;
            }
            const int64_t dest_idx = int64_t(expert) * int64_t(rows) + int64_t(dest_row);
            const uint16_t *src_row = src_bf16 + idx * int64_t(depth);
            const float block_scale = row_sign * inv_sqrt32;

            float maximum = 0.f;
            for (int block = 0; block < groups; ++block) {
                float transformed[32];
                const uint16_t *blk_src = src_row + block * 32;
                for (int lane = 0; lane < 32; ++lane) {
                    const uint16_t raw = blk_src[lane];
                    invalid |= ((raw & 0x7f80u) == 0x7f80u) ? 1 : 0;
                    const uint32_t bits = uint32_t(raw) << 16;
                    float v;
                    std::memcpy(&v, &bits, 4);
                    if (input_sign_fold && !((kSigns >> lane) & 1u))
                        v = -v;
                    transformed[lane] = v;
                }
                for (int w = 1; w < 32; w *= 2) {
                    for (int s = 0; s < 32; s += w * 2) {
                        for (int lane = s; lane < s + w; ++lane) {
                            const float left = transformed[lane];
                            const float right = transformed[lane + w];
                            transformed[lane] = left + right;
                            transformed[lane + w] = left - right;
                        }
                    }
                }
                float *values = rotated.data() + block * 32;
                for (int lane = 0; lane < 32; ++lane)
                    values[lane] = block_scale * transformed[lane];

                auto bounds = std::minmax_element(values, values + 32);
                float delta = std::max(-*bounds.first / 8.f, *bounds.second / 7.f);
                float norm = 0.f;
                for (int iter = 0; iter < 2 && delta > 0.f; ++iter) {
                    float cross = 0.f;
                    norm = 0.f;
                    const float inv = 1.f / delta;
#pragma omp simd reduction(+ : cross, norm)
                    for (int lane = 0; lane < 32; ++lane) {
                        const float code = nearest_int4(values[lane] * inv);
                        cross += code * values[lane];
                        norm += code * code;
                    }
                    if (norm > 0.f)
                        delta = cross / norm;
                }
                step[block] = delta;
                importance[block] = norm;
                maximum = std::max(maximum, delta);
            }

            float best = std::numeric_limits<float>::infinity();
            float unit = 1.f;
            for (float seed : {0.5f, 0.75f, 1.f, 1.25f}) {
                if (!(maximum > 0.f))
                    break;
                float trial = maximum * seed / 16.f;
                for (int iter = 0; iter < 4; ++iter) {
                    float cross = 0.f, norm = 0.f, loss = 0.f;
                    const float inv = 1.f / trial;
#pragma omp simd reduction(+ : cross, norm, loss)
                    for (int block = 0; block < groups; ++block) {
                        const float factor =
                            std::clamp(std::nearbyint(step[block] * inv), 1.f, 16.f);
                        const float diff = step[block] - trial * factor;
                        loss += importance[block] * diff * diff;
                        cross += importance[block] * factor * step[block];
                        norm += importance[block] * factor * factor;
                    }
                    if (loss < best) {
                        best = loss;
                        unit = trial;
                    }
                    if (norm == 0.f || trial == cross / norm)
                        break;
                    trial = cross / norm;
                }
            }

            float cross = 0.f, norm = 0.f;
            uint8_t *dst_pack = packed + dest_idx * int64_t(pack_stride);
            uint8_t *dst_meta = metadata + dest_idx * int64_t(meta_stride);
            for (int block = 0; block < groups; ++block) {
                float *values = rotated.data() + block * 32;
                float min_loss = std::numeric_limits<float>::infinity();
                int winner = 1;
                if (maximum > 0.f) {
                    for (int factor = 1; factor <= 16; ++factor) {
                        const float delta = unit * factor;
                        const float inv = 1.f / delta;
                        float loss = 0.f;
#pragma omp simd reduction(+ : loss)
                        for (int lane = 0; lane < 32; ++lane) {
                            const float diff = values[lane] - delta * nearest_int4(values[lane] * inv);
                            loss += diff * diff;
                        }
                        if (loss < min_loss) {
                            min_loss = loss;
                            winner = factor;
                        }
                    }
                }
                factors[block] = winner;
                const float inv = (maximum > 0.f) ? (1.f / (unit * winner)) : 0.f;
                uint8_t codes[32];
#pragma omp simd reduction(+ : cross, norm)
                for (int lane = 0; lane < 32; ++lane) {
                    const float code = nearest_int4(values[lane] * inv);
                    codes[lane] = uint8_t(int(code) & 15);
                    const float product = code * winner;
                    norm += product * product;
                    cross += product * values[lane];
                }
                for (int lane = 0; lane < 16; ++lane)
                    dst_pack[block * 16 + lane] = codes[2 * lane] | (codes[2 * lane + 1] << 4);
                if (block & 1)
                    dst_meta[block / 2] =
                        uint8_t(((factors[block - 1] - 9) & 15) | (((winner - 9) & 15) << 4));
            }
            unit = (norm > 0.f ? cross / norm : 1.f) * inv_sqrt32;
            invalid |= (!std::isfinite(unit) || !(unit > 0.f)) ? 1 : 0;
            std::memcpy(dst_meta + groups / 2, &unit, 4);
        }
    }
    return invalid;
}
