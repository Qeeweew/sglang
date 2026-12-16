"""DP buffer adaptation for local Ascend MoE routing."""

from sglang.kernels.ops.moe.ascend_routes import MoERoutes as LocalRoutes

from .parallel import adapt_combine


class MoERoutes(LocalRoutes):
    combine = adapt_combine(LocalRoutes.combine)
