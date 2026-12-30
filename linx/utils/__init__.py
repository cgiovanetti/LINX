"""LINX utilities, in submodules (e.g. linx.utils.memory_and_compile)."""

import warnings


def __getattr__(name):
    # linx.utils was a module before it became a package: keep its old names working
    if name == "release_unused_memory":
        warnings.warn(
            "linx.utils.release_unused_memory is deprecated and will be removed in a future "
            "version. Use linx.release_unused_memory instead.",
            FutureWarning,
            stacklevel=2,
        )
        from linx.utils.memory_and_compile import release_unused_memory
        return release_unused_memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
