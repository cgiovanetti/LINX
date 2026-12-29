import os as _os
from importlib.metadata import version as _version

import ctypes
import gc
import sys


def disable_fusion_autotuner():
    """
    BackgroundModel compile typically runs for many minutes. Fixes with 
    --xla_gpu_experimental_enable_fusion_autotuner=false.  Takes effect only 
    if no JAX computation has run in this process before linx is imported. Skipped 
    on jaxlib < 0.8.1.
    """
    try:
        jaxlib = tuple(int(p) for p in _version("jaxlib").split(".")[:3])
    except Exception:
        return
    flags = _os.environ.get("XLA_FLAGS", "")
    if jaxlib >= (0, 8, 1) and "xla_gpu_experimental_enable_fusion_autotuner" not in flags:
        _os.environ["XLA_FLAGS"] = (
            flags + " --xla_gpu_experimental_enable_fusion_autotuner=false"
        ).strip()


def release_unused_memory():
    """Return freed heap pages to the OS.

    JAX/XLA compile leaves several hundred MiB of freed-but-untrimmed memory
    on systems with glibc. Calling this once -- typically right after
    the first BackgroundModel / AbundanceModel call -- can free up to ~half
    of the memory needed per solve.

    Safe to call any time, cannot drop live memory. 
    """
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass