"""910B collectives with an explicitly prepared IPC communicator."""


def npu_peer_group_gather(
    input, output, handle, *, other=None, other_output=None, skip_own_output=False
):
    """Gather two same-host 910B ranks into contiguous scheduler row order.

    Tensors are ND [local_rows, D] or [outer, local_rows, D], with 32-byte
    aligned addresses and row widths. Outputs replace local_rows with valid_rows.
    Rank 0 provides local_rows and rank 1 provides valid_rows - local_rows.
    The optional second input/output pair can have a different width and dtype.
    With skip_own_output, only the peer's rows of each output are written.
    Warm one launch eagerly before capture and serialize uses of the handle.
    """
    handle.group_gather(
        input, other, output, other_output, output.shape[-2], skip_own_output
    )
    return output, other_output


def npu_peer_moe_return(
    input, output, handle, *, shared=None, inverse=None, ids=None, weights=None
):
    """EP8 TP1 owner SUM and optional shared add directly into output.

    Input is BF16 ``[8*rows,5120]``, or deferred BF16/FP16 routed values plus
    int32 inverse/IDs and FP32 route weights. Output is BF16 ``[rows,5120]``.
    Shared input covers the local ``rows`` owned by this rank.
    Rank-ordered FP32 SUM is BF16-rounded before the optional shared addition.
    Calls sharing a handle must be serialized, including Graph replay.
    """
    if inverse is None:
        handle.return_sum(input, shared, output)
    else:
        handle.finalize_return(input, inverse, ids, weights, shared, output)
    return output
