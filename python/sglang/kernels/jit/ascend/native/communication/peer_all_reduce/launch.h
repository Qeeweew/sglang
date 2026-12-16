#pragma once
#include <cstdint>
void prepare_peer_group_gather();
void launch_peer_group_gather(void *stream, void *in_a, void *in_b, void *out_a, void *out_b,
                              void *local, void *peer, uint32_t rank, uint32_t outer,
                              uint32_t local_rows, uint32_t valid_rows, uint32_t row_bytes_a,
                              uint32_t row_bytes_b, bool skip_own_output);
void prepare_peer_moe();
void launch_peer_moe(void *stream, void *input, void *inverse, void *ids, void *weights,
                     void *shared, void *output, void *local, void *table, uint32_t rank,
                     uint32_t rows, uint32_t topk, bool finalize, bool routed_bf16 = false);
