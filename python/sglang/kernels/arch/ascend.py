"""Device-independent opt-in for Ascend 910B model specializations."""

import os


def dsv41_enabled() -> bool:
    """Read the explicit 910B opt-in before model dispatch."""
    return os.environ.get("SGLANG_DSV41_910B") == "1"
