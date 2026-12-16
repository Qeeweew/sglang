"""Lazy entry point for the process-wide Ascend dispatcher extension."""


def native_ops():
    """Load the selected publication only when a native op is requested."""
    from .native import load_library

    return load_library()
