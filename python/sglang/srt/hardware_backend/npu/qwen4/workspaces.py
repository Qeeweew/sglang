"""Bind reusable NPU workspaces for the Qwen4 model runtime."""

from functools import partial

from sglang.kernels.ops.attention.qsa_ascend import indexer, sparse
from sglang.kernels.ops.layernorm import ascend_hc
from sglang.srt.hardware_backend.npu.workspace import reserve_workspace

qsa_workspace = partial(reserve_workspace, minimum_mib=4)
hc_workspace = partial(reserve_workspace, minimum_mib=9)
qsa_mqa_packed = partial(indexer.qsa_mqa_packed, workspace=qsa_workspace)
qsa_mqa_packed_topk = partial(indexer.qsa_mqa_packed_topk, workspace=qsa_workspace)
qsa_mqa_packed_topk_physical = partial(
    indexer.qsa_mqa_packed_topk_physical, workspace=qsa_workspace
)
qsa_mqa_packed_topk_physical_blocks = partial(
    indexer.qsa_mqa_packed_topk_physical_blocks, workspace=qsa_workspace
)
qsa_mqa_paged = partial(indexer.qsa_mqa_paged, workspace=qsa_workspace)
qsa_mqa_paged_topk = partial(indexer.qsa_mqa_paged_topk, workspace=qsa_workspace)
qsa_sparse_attention = partial(sparse.qsa_sparse_attention, workspace=qsa_workspace)
qsa_sparse_attention_blocks = partial(
    sparse.qsa_sparse_attention_blocks, workspace=qsa_workspace
)
hc_combine = partial(ascend_hc.hc_combine, workspace=hc_workspace)
hc_combine_and_norm = partial(ascend_hc.hc_combine_and_norm, workspace=hc_workspace)
hc_mix = partial(ascend_hc.hc_mix, workspace=hc_workspace)
