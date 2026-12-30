import os as _os
from importlib.metadata import version as _version

import ctypes
import gc
import inspect
import sys
import functools

import jax
import jax.numpy as jnp


def disable_fusion_autotuner():
    """
    BackgroundModel compile stalls on GPU. Fix with 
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


def cast_floats(fn):
    """
    Cast float arguments of a jitted method to arrays, so that new values do not
    trigger recompilation. Must be applied outside of `eqx.filter_jit`, hence 
    this wrapper.

    Parameters
    ----------
    fn : callable
        Method whose arguments are to be cast

    Returns
    -------
    callable
        The same method, with float arguments wrapped in jnp.array

    """
    def cast(x):
        return jnp.asarray(x, dtype=float) if isinstance(x, (float, jax.Array)) else x

    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.arguments = {k: cast(v) for k, v in bound.arguments.items()}
        # Stop f() and f(x) from compiling separately
        bound.apply_defaults()
        return fn(*bound.args, **bound.kwargs)
    return wrapper
