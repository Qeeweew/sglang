#pragma once
#include <qli/state.h>

namespace qli {
inline constexpr bool kExplicitPositions = QLI_EXPLICIT_POSITIONS;

__aicore__ inline int64_t visible_at(int32_t position, int64_t length) {
    return max(int64_t(0), min(length, (int64_t(position) + 1) / kRatio));
}

struct Task {
    uint32_t batch, row, queries, split, key_begin, key_end, request_rows, query_offset;
    int64_t original_keys;
    uint32_t group_id;
    bool use_sparse;
    __aicore__ int valid_keys(uint32_t local, uintptr_t positions) const {
        if constexpr (kExplicitPositions)
            return visible_at(gm_pointer<int32_t>(positions)[row + local], original_keys / kRatio);
        const int64_t visible = (original_keys - request_rows + query_offset + local + 1) / kRatio;
        return max(int64_t(0), min(original_keys / kRatio, visible));
    }
};

class TaskCursor {
    const Sources &args_;
    uint32_t batch_ = 0, begin_ = 0, end_ = 0;
    uint64_t group_offset_ = 0;

  public:
    __aicore__ explicit TaskCursor(const Sources &args) : args_(args) {}

    // Union and score workers must use the same query boundaries and visibility.
    __aicore__ bool locate_group(uint64_t group_ordinal, Task &task) {
        auto cu = gm_pointer<int32_t>(args_.cu);
        if constexpr (kBalanceTiles) {
            // With one query per group, Cu itself is the group prefix.
            // Seek directly when a request starts at the desired row.
            if (group_ordinal < args_.batch && cu[group_ordinal] == group_ordinal) {
                batch_ = uint32_t(group_ordinal);
                group_offset_ = group_ordinal;
            }
        }
        auto lengths = gm_pointer<int32_t>(args_.lengths);
        for (; batch_ < args_.batch; ++batch_) {
            begin_ = cu[batch_];
            end_ = cu[batch_ + 1];
            const uint64_t groups = (end_ - begin_ + kQueries - 1) / kQueries;
            if (group_ordinal >= group_offset_ + groups) {
                group_offset_ += groups;
                continue;
            }
            const uint32_t group = uint32_t(group_ordinal - group_offset_);
            const uint32_t first = group * kQueries;
            const uint32_t queries = min(uint32_t(kQueries), end_ - begin_ - first);
            const int64_t length = lengths[batch_];
            const int64_t original = length * kRatio + gm_pointer<int32_t>(args_.residual)[batch_];
            int64_t visible = 0;
            if constexpr (kExplicitPositions) {
                const auto positions = gm_pointer<int32_t>(args_.positions) + begin_ + first;
                for (uint32_t i = queries; i > 0; --i) {
                    const int32_t position = positions[i - 1];
                    if (position >= 0) {
                        visible = visible_at(position, length);
                        break;
                    }
                }
            } else {
                visible = max(
                    int64_t(0),
                    min(length, (original - (end_ - begin_) + first + queries) / kRatio));
            }
            task = {batch_,
                    begin_ + first,
                    queries,
                    0,
                    0,
                    uint32_t(visible),
                    end_ - begin_,
                    first,
                    original,
                    uint32_t(group_ordinal),
                    false};
            return true;
        }
        return false;
    }

    __aicore__ bool locate(uint64_t ordinal, Task &task) {
        if (!locate_group(ordinal / kKeySplits, task))
            return false;
        uint64_t span = task.key_end;
        if constexpr (kMode == kConsumerCandidates) {
            if (args_.union_buffer) {
                const auto counts = gm_pointer<int32_t>(args_.union_buffer);
                const int32_t count = counts[uint64_t(task.group_id) * kUnionCountStride];
                if (count >= 0) {
                    task.use_sparse = true;
                    span = uint64_t(count) * kCandidateBlockTokens;
                }
            }
        }
        const uint64_t chunks = (span + kKeyTileCapacity - 1) / kKeyTileCapacity;
        task.split = uint32_t(ordinal % kKeySplits);
        task.key_begin = uint32_t(chunks * task.split / kKeySplits * kKeyTileCapacity);
        task.key_end = uint32_t(min(span, chunks * (task.split + 1) / kKeySplits * kKeyTileCapacity));
        return true;
    }
};

// Contiguous tile ranges preserve the logical order of equal scores. Use the
// same live Cu, residual and position handling as the regular task cursor,
// including replays with several queries in one request and none in another.
inline constexpr uint32_t kDirectOutput = UINT32_MAX;

class ScoreCursor {
    TaskCursor cursor_;
    uint64_t begin_ = 0, end_ = 0, base_ = 0;
    uint32_t row_ = 0, worker_, rows_;
    bool partitioned_ = false;
    uint32_t merge_begin_ = 0, merge_end_ = 0;

    __aicore__ static uint32_t tiles(const Task &task) {
        return (task.key_end + kKeyTileCapacity - 1) / kKeyTileCapacity;
    }

  public:
    __aicore__ ScoreCursor(const Sources &args, uint32_t worker)
        : cursor_(args), worker_(worker), rows_(args.rows) {
        if constexpr (kBalanceTiles) {
            // No visible row can exceed its request length. Avoid a full
            // visibility scan on a short replay of a long-capacity graph.
            auto lengths = gm_pointer<int32_t>(args.lengths);
            uint32_t batch = 0;
            while (batch < args.batch && uint32_t(lengths[batch]) <= 2 * kKeyTileCapacity)
                ++batch;
            if (batch == args.batch)
                return;
            TaskCursor scan(args);
            Task task{};
            const uint32_t merge_row = GetBlockIdx();
            uint64_t total = 0, first = 0, stop = 0;
            uint32_t longest = 0;
            for (uint32_t row = 0; row < args.rows; ++row) {
                scan.locate_group(row, task);
                const uint32_t count = tiles(task);
                if (row == merge_row) {
                    first = total;
                    stop = total + count;
                }
                total += count;
                longest = max(longest, count);
            }
            // If splitting cannot save more than one tile, keep the direct
            // row assignment. In particular, no barrier for tiny live lengths.
            if (longest <= (total + kScoreWorkers - 1) / kScoreWorkers + 1)
                return;
            partitioned_ = true;
            const uint64_t groups = min(total, uint64_t(kScoreWorkers));
            begin_ = (worker * total + groups - 1) / groups;
            end_ = ((worker + 1) * total + groups - 1) / groups;
            if (first != stop) {
                merge_begin_ = uint32_t(first * groups / total);
                merge_end_ = uint32_t((stop - 1) * groups / total) + 1;
            }
        }
    }
    __aicore__ bool partitioned() const { return partitioned_; }
    __aicore__ uint32_t merge_begin() const { return merge_begin_; }
    __aicore__ uint32_t merge_end() const { return merge_end_; }

    __aicore__ bool locate(uint64_t ordinal, Task &task) {
        if constexpr (!kBalanceTiles)
            return cursor_.locate(ordinal, task);
        if (!partitioned_) {
            if (ordinal >= rows_)
                return false;
            const bool found = cursor_.locate_group(ordinal, task);
            task.split = kDirectOutput;
            return found;
        }
        while (base_ < end_ && cursor_.locate_group(row_++, task)) {
            const uint64_t first = base_;
            base_ += tiles(task);
            if (base_ <= begin_ || first == base_)
                continue;
            task.split = worker_;
            task.key_begin = begin_ > first ? uint32_t(begin_ - first) * kKeyTileCapacity : 0;
            if (base_ > end_)
                task.key_end = uint32_t(end_ - first) * kKeyTileCapacity;
            return true;
        }
        return false;
    }
};
} // namespace qli
