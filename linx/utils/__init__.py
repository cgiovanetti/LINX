from linx.utils.deprecation import _REGISTRY, warn_deprecated

_REGISTRY.append(("linx.utils.release_unused_memory", "1.2.0"))

def __getattr__(name):
    if name == "release_unused_memory":
        warn_deprecated("linx.utils.release_unused_memory", "1.0.0", "1.2.0", 
                        "linx.release_unused_memory")
        from linx.utils.memory_and_compile import release_unused_memory
        return release_unused_memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
