#pragma once
#include <kernel_operator.h>
#include <attention/launch.h>

namespace attention {
using namespace AscendC;
inline constexpr uint32_t kImmediateEvent = 0;

using BF16 = bfloat16_t;
inline constexpr int kMode = ATTENTION_MODE;
inline constexpr int32_t kHeads = ATTENTION_HEADS, kWidth = ATTENTION_WIDTH;
inline constexpr int32_t kPageColumns = ATTENTION_PAGE_COLUMNS;
inline constexpr int32_t kCompressedColumns = ATTENTION_COMPRESSED_COLUMNS;
inline constexpr int32_t kPageRows = ATTENTION_PAGE_ROWS, kWindowRows = ATTENTION_WINDOW_ROWS;
inline constexpr int32_t kSelectedRows = ATTENTION_SELECTED_ROWS, kRatio = ATTENTION_RATIO;
inline constexpr int32_t kWorkerBudget = ATTENTION_WORKER_BUDGET;
inline constexpr int32_t kVerifyRingCapacity = ATTENTION_VERIFY_RING_CAPACITY;
inline constexpr bool kWindowRing = ATTENTION_WINDOW_RING;
inline constexpr bool kCoordinate32 = ATTENTION_COORDINATE32,
                      kCoordinateElements32 = ATTENTION_COORDINATE_ELEMENTS32;
inline constexpr bool kQRoPE = ATTENTION_Q_ROPE != 0;
inline constexpr bool kORoPE = ATTENTION_O_ROPE != 0;
inline constexpr bool kAnyRoPE = kQRoPE || kORoPE;
inline constexpr bool kQNorm = ATTENTION_Q_NORM != 0;
inline constexpr float kQNormEps = ATTENTION_Q_NORM_EPS;
inline constexpr int32_t kSplitKv = ATTENTION_SPLIT_KV;
inline constexpr bool kSplit2 = (kMode == int(Mode::Sparse)) && (kSplitKv == 2);
inline constexpr int32_t kUnrotatedWidth = kWidth - kRoPEDim;
inline constexpr int32_t kCompressedPageRows = kPageRows / kRatio;

__aicore__ constexpr int32_t page_log2(int32_t rows) {
    int32_t shift = 0;
    while ((int64_t(1) << shift) < rows)
        ++shift;
    return (int64_t(1) << shift) == rows ? shift : -1;
}
inline constexpr int32_t kCoordinateShift = page_log2(kCompressedPageRows);
inline constexpr int32_t kPageShift = kCoordinateShift < 0 ? -1 : kCoordinateShift + kRatio - 1;
inline constexpr int32_t kCapacity = kMode == 0
                                         ? ((kWindowRows + kDotRows - 1) / kDotRows) * kDotRows
                                     : kMode == 1 ? kSparseWindowCapacity + kSelectedRows
                                                  : ATTENTION_DRAFT_CAPACITY;
inline constexpr int32_t kSplitMaxCapacity = kSparseWindowCapacity + kSelectedRows / 2;
inline constexpr int32_t kTileRows = ATTENTION_TILE_ROWS;
inline constexpr float kScale = ATTENTION_SCALE;
inline constexpr bool kSparse = kMode == int(Mode::Sparse);
inline constexpr bool kDraft = kMode == int(Mode::Draft);
inline constexpr bool kExplicitPositions = ATTENTION_EXPLICIT_POSITIONS;
inline constexpr uint32_t kDmaBytes = 32;
inline constexpr int32_t kVectorActorsPerCube = 2;
inline constexpr uint32_t kVectorElements = 256 / sizeof(float);
inline constexpr uint32_t kBlockElements = kDmaBytes / sizeof(float);
inline constexpr uint32_t kGatherRows = 32;
inline constexpr uint32_t kSparseHeadTile = 16;
inline constexpr uint32_t kPageTableCapacity = 1024;
inline constexpr uint32_t kLocalHeadCapacity = kHeadCapacity / 2;
inline constexpr uint32_t kHeadStatisticsBytes = kLocalHeadCapacity * sizeof(float);
inline constexpr uint32_t kFullHeadStatisticsBytes = kHeadCapacity * sizeof(float);
inline constexpr uint32_t kBroadcastBytes = kLocalHeadCapacity * kBlockElements * sizeof(float);
inline constexpr uint32_t kFullBroadcastBytes = kHeadCapacity * kBlockElements * sizeof(float);

__aicore__ constexpr uint32_t align_ub(uint32_t offset, uint32_t align = 256) {
    return (offset + align - 1) / align * align;
}

struct UbLayout {
    // --- Persistent region ---
    static constexpr uint32_t sinks = 0;
    static constexpr uint32_t ones = sinks + kHeadStatisticsBytes;
    static constexpr uint32_t q_scale = ones + kFullHeadStatisticsBytes;
    static constexpr uint32_t swap_ids = align_ub(q_scale + kHeadStatisticsBytes);
    static constexpr uint32_t trig_ids =
        swap_ids + (kAnyRoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(uint32_t) : 0);
    static constexpr uint32_t page_table =
        align_ub(trig_ids + (kAnyRoPE ? kRoPEDim * sizeof(uint32_t) : 0));
    static constexpr uint32_t persistent_end =
        align_ub(page_table + (kSparse ? kPageTableCapacity * sizeof(int32_t) : 0));

    // --- Disjoint RoPE arena ---
    static constexpr uint32_t rope_base = persistent_end;
    static constexpr uint32_t rope_raw = rope_base;
    static constexpr uint32_t rope_q_out =
        align_ub(rope_raw + (kAnyRoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(BF16) : 0));
    static constexpr uint32_t rope_o_out =
        align_ub(rope_q_out + (kQRoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(BF16) : 0));
    static constexpr uint32_t rope_floats =
        align_ub(rope_o_out + (kORoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(BF16) : 0));
    static constexpr uint32_t rope_swapped =
        rope_floats + (kAnyRoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(float) + 256 : 0);
    static constexpr uint32_t rope_cos_raw =
        align_ub(rope_swapped + (kAnyRoPE ? kLocalHeadCapacity * kRoPEDim * sizeof(float) : 0));
    static constexpr uint32_t rope_sin_raw =
        rope_cos_raw + (kAnyRoPE ? (kRoPEDim / 2) * sizeof(float) : 0);
    static constexpr uint32_t rope_cos_exp =
        align_ub(rope_sin_raw + (kAnyRoPE ? (kRoPEDim / 2) * sizeof(float) : 0));
    static constexpr uint32_t rope_sin_exp =
        align_ub(rope_cos_exp + (kAnyRoPE ? kRoPEDim * sizeof(float) : 0));
    static constexpr uint32_t rope_end =
        align_ub(rope_sin_exp + (kAnyRoPE ? kRoPEDim * sizeof(float) : 0));

    // --- Shared phase overlay base ---
    static constexpr uint32_t phase_base = rope_end;

    // Overlay A: Gather (Sparse only, kGatherRows = 32 double-buffered)
    static constexpr uint32_t gather = phase_base;
    static constexpr uint32_t gather_slot_bytes = kGatherRows * kWidth * sizeof(BF16);
    static constexpr uint32_t indices = align_ub(gather + 2 * gather_slot_bytes);
    static constexpr uint32_t row_indices =
        align_ub(indices + (kSelectedCapacity / 2) * sizeof(int32_t));
    static constexpr uint32_t offsets =
        align_ub(row_indices + (kSelectedCapacity / 2) * sizeof(int32_t));
    static constexpr uint32_t gather_bias =
        align_ub(offsets + kPageTableCapacity * sizeof(int32_t));
    static constexpr uint32_t gather_end =
        align_ub(gather_bias + (kSelectedCapacity / 2) * sizeof(float));

    // Overlay B: Softmax
    static constexpr int32_t kSoftmaxHeadTile =
        kSplit2 ? (kHeads / 2)
                : (kSparse ? int32_t(kSparseHeadTile)
                           : (kCapacity <= 256  ? 32
                              : kCapacity <= 512 ? 16
                              : kCapacity <= 1024 ? 8
                                                  : 4));
    static constexpr uint32_t active_softmax_cap =
        uint32_t(kSplit2 ? kSplitMaxCapacity : kCapacity);
    static constexpr uint32_t score_tile_bytes =
        uint32_t(kSoftmaxHeadTile) * active_softmax_cap * sizeof(float);
    static constexpr uint32_t prob_tile_bytes =
        uint32_t(kSoftmaxHeadTile) * active_softmax_cap * sizeof(BF16);
    static constexpr bool kDoubleBufferSoftmax = !kSplit2 && (kSparse || (kCapacity <= 2048));
    static constexpr uint32_t score_slots = kDoubleBufferSoftmax ? 2 : 1;
    static constexpr uint32_t prob_slots = kDoubleBufferSoftmax ? 2 : 1;

    static constexpr uint32_t scores = phase_base;
    static constexpr uint32_t probabilities = align_ub(scores + score_slots * score_tile_bytes);
    static constexpr uint32_t bias =
        align_ub(probabilities + prob_slots * prob_tile_bytes) + 256;
    static constexpr uint32_t partial = align_ub(bias + active_softmax_cap * sizeof(float));
    static constexpr uint32_t statistics =
        align_ub(partial + uint32_t(kSoftmaxHeadTile) * active_softmax_cap / kBlockElements *
                               sizeof(float));
    static constexpr uint32_t sink = statistics;
    static constexpr uint32_t maximum = sink + kHeadStatisticsBytes;
    static constexpr uint32_t safe_maximum = maximum + kHeadStatisticsBytes;
    static constexpr uint32_t sum = safe_maximum + kHeadStatisticsBytes;
    static constexpr uint32_t reduction_merge = sum + kHeadStatisticsBytes;
    static constexpr uint32_t reciprocal_refinement = reduction_merge + kHeadStatisticsBytes;
    static constexpr uint32_t broadcast = reciprocal_refinement + kHeadStatisticsBytes;
    static constexpr uint32_t softmax_end = align_ub(broadcast + kBroadcastBytes);

    // Overlay C: Q-Norm (when kQNorm)
    static constexpr int32_t kQNormHeadTile = 8;
    static constexpr uint32_t qnorm_bf16 = phase_base;
    static constexpr uint32_t qnorm_fp32 =
        align_ub(qnorm_bf16 + uint32_t(kQNormHeadTile) * uint32_t(kWidth) * sizeof(BF16));
    static constexpr uint32_t qnorm_partial =
        align_ub(qnorm_fp32 + uint32_t(kQNormHeadTile) * uint32_t(kWidth) * sizeof(float));
    static constexpr uint32_t qnorm_end =
        align_ub(qnorm_partial + uint32_t(kQNormHeadTile) * uint32_t(kWidth) / kBlockElements *
                                     sizeof(float));

    // Overlay D: Split-KV=2 Merge (when kSplit2, quad_heads = kHeads / 4 <= 16)
    static constexpr uint32_t kQuadHeads = uint32_t(kHeads / 4);
    static constexpr uint32_t merge_o0 = phase_base;
    static constexpr uint32_t merge_o1 =
        align_ub(merge_o0 + kQuadHeads * uint32_t(kWidth) * sizeof(float)) + 256;
    static constexpr uint32_t merge_out =
        align_ub(merge_o1 + kQuadHeads * uint32_t(kWidth) * sizeof(float));
    static constexpr uint32_t merge_m0 =
        align_ub(merge_out + kQuadHeads * uint32_t(kWidth) * sizeof(BF16));
    static constexpr uint32_t merge_s0 = merge_m0 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_m1 = merge_s0 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_s1 = merge_m1 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_m = merge_s1 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_a0 = merge_m + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_a1 = merge_a0 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_denom = merge_a1 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_inv = merge_denom + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_refine = merge_inv + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_w0 = merge_refine + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_w1 = merge_w0 + kFullHeadStatisticsBytes;
    static constexpr uint32_t merge_brcb0 = align_ub(merge_w1 + kFullHeadStatisticsBytes);
    static constexpr uint32_t merge_brcb1 = align_ub(merge_brcb0 + kFullBroadcastBytes);
    static constexpr uint32_t merge_end = align_ub(merge_brcb1 + kFullBroadcastBytes);

    static constexpr uint32_t max_ab =
        (kSparse && gather_end > softmax_end) ? gather_end : softmax_end;
    static constexpr uint32_t max_abc = (kQNorm && qnorm_end > max_ab) ? qnorm_end : max_ab;
    static constexpr uint32_t bytes = (kSplit2 && merge_end > max_abc) ? merge_end : max_abc;
};
static_assert(UbLayout::bytes <= arch2201::kUbBytes);

inline constexpr uint32_t kL1CapacityBytes = kHeadCapacity * kWidthCapacity * sizeof(BF16) +
                                             2 * kDotRows * kFeaturePanelColumns * sizeof(BF16) +
                                             2 * kDotRows * kWidthCapacity * sizeof(BF16) +
                                             2 * kHeadCapacity * kDotRows * sizeof(BF16);
static_assert(kL1CapacityBytes <= arch2201::kL1Bytes);
inline constexpr uint32_t kL0ABytes = kHeadCapacity * kWidthCapacity * sizeof(BF16);
inline constexpr uint32_t kL0BBytes = 2 * kDotRows * kDotRows * sizeof(BF16);
inline constexpr uint32_t kL0CBytes = 2 * kHeadCapacity * kDotRows * sizeof(float);
static_assert(kL0ABytes <= arch2201::kL0ABytes && kL0BBytes <= arch2201::kL0BBytes &&
              kL0CBytes <= arch2201::kL0CBytes);

__aicore__ __attribute__((always_inline)) inline int32_t cube_actor_index() {
    if ASCEND_IS_AIV {
        return GetBlockIdx() / kVectorActorsPerCube;
    }
    return GetBlockIdx();
}
template <class T> __aicore__ inline __gm__ T *gm_pointer(uintptr_t address) {
    return reinterpret_cast<__gm__ T *>(address);
}

__aicore__ __attribute__((always_inline)) inline uint64_t valid_interval(int32_t first,
                                                                         int32_t end) {
    first = max(0, first);
    end = min(64, end);
    if (first >= end)
        return 0;
    const uint64_t upper = end == 64 ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
    const uint64_t lower = first ? (uint64_t(1) << first) - 1 : 0;
    return upper & ~lower;
}

struct RequestMetadata {
    int32_t batch, count, offset, right, visible, first;
    int64_t position_end;
};

class RequestCursor {
    int32_t batch_ = 0, begin_ = 0, end_ = -1, length_ = 0;

  public:
    template <bool ReadWindow = true>
    __aicore__ __attribute__((always_inline)) inline RequestMetadata locate(const Sources &args,
                                                                            int32_t token) {
        const auto &s = args;
        auto boundaries = gm_pointer<int32_t>(s.cu);
        if (token < begin_ || token >= end_) {
            int32_t low = 0, high = s.batch;
            while (high - low > 1) {
                const int32_t mid = (low + high) / 2;
                if (boundaries[mid] <= token)
                    low = mid;
                else
                    high = mid;
            }
            batch_ = low;
            begin_ = boundaries[low];
            end_ = boundaries[low + 1];
            length_ = gm_pointer<int32_t>(s.lengths)[low];
        }
        const int32_t count = end_ - begin_, offset = token - begin_;
        int64_t position_end = 0;
        int32_t right;
        if constexpr (kExplicitPositions) {
            const int64_t position = gm_pointer<int32_t>(s.positions)[token];
            position_end = length_ > 0 ? max(int64_t(0), position + 1) : 0;
            right = min(int64_t(max(0, length_)), position_end);
        } else {
            right = max(0, length_ - count + offset + 1);
        }
        int32_t visible = min(int32_t(kWindowRows), right), first = right - visible;
        if constexpr (kDraft) {
            first = max(0, length_ - count - kWindowRows);
            right = length_;
            visible = max(0, right - first);
            if (token < begin_ || token >= end_ || length_ < count || visible > kCapacity ||
                length_ > int64_t(kPageColumns) * kPageRows)
                visible = 0;
        } else if constexpr (ReadWindow) {
            const int32_t requested = gm_pointer<int32_t>(s.window)[token];
            if (requested > 0)
                visible = min(visible, requested);
            first = right - visible;
        }
        if constexpr (kVerifyRingCapacity)
            if (gm_pointer<int64_t>(s.verify_requests)[batch_] == 0)
                visible = 0;
        return {batch_, count, offset, right, visible, first, position_end};
    }
};

enum CrossCoreCredit : uint16_t {
    QRoPEReady = 0,
    GatherReady = 1,
    ScoreReady = 2,
    ProbabilityReady = 3,
    PVDone = 4
};

class Workspace {
    uintptr_t base_;
    uintptr_t actor_base_;
    static constexpr WorkspaceOffsets layout_ = compute_workspace_offsets(
        kHeads, kWidth, kCapacity, kSelectedRows, kSparse, kQRoPE, kORoPE, kSplitKv);
    static constexpr int64_t score_elements_ =
        int64_t(kHeads) * (kSplit2 ? kSplitMaxCapacity : kCapacity);
    static constexpr int64_t rope_elements_ = int64_t(kHeads) * kRoPEDim;
    static constexpr int64_t gather_elements_ =
        int64_t(kSplit2 ? kSelectedRows / 2 : kSelectedRows) * kWidth;
    static constexpr int64_t bias_elements_ = kSplit2 ? kSelectedRows / 2 : kSelectedRows;

  public:
    __aicore__
        __attribute__((always_inline)) explicit Workspace(const Sources &args, int32_t actor)
        : base_(args.workspace), actor_base_(args.workspace + int64_t(actor) * layout_.actor_stride) {}

    __aicore__ __attribute__((always_inline)) __gm__ float *scores(int32_t task) const {
        return gm_pointer<float>(actor_base_ + layout_.scores) +
               ((kSplit2 ? 0 : (task % 2)) * score_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ BF16 *probabilities(int32_t task) const {
        return gm_pointer<BF16>(actor_base_ + layout_.probabilities) +
               ((kSplit2 ? 0 : (task % 2)) * score_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ BF16 *q_rope(int32_t task) const {
        return gm_pointer<BF16>(actor_base_ + layout_.q_rope) +
               ((kSplit2 ? 0 : (task % 2)) * rope_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ float *o_rope(int32_t task) const {
        return gm_pointer<float>(actor_base_ + layout_.o_rope) + ((task % 2) * rope_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ BF16 *gathered(int32_t task) const {
        return gm_pointer<BF16>(actor_base_ + layout_.gathered) +
               ((kSplit2 ? 0 : (task % 3)) * gather_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ float *bias(int32_t task) const {
        return gm_pointer<float>(actor_base_ + layout_.bias) +
               ((kSplit2 ? 0 : (task % 3)) * bias_elements_);
    }
    __aicore__ __attribute__((always_inline)) __gm__ float *split_out(int32_t token,
                                                                      int32_t split) const {
        return gm_pointer<float>(base_ + int64_t(token * 2 + split) * layout_.actor_stride +
                                 layout_.split_out);
    }
    __aicore__ __attribute__((always_inline)) __gm__ float *split_max(int32_t token,
                                                                      int32_t split) const {
        return gm_pointer<float>(base_ + int64_t(token * 2 + split) * layout_.actor_stride +
                                 layout_.split_max);
    }
    __aicore__ __attribute__((always_inline)) __gm__ float *split_sum(int32_t token,
                                                                      int32_t split) const {
        return gm_pointer<float>(base_ + int64_t(token * 2 + split) * layout_.actor_stride +
                                 layout_.split_sum);
    }
};
} // namespace attention
