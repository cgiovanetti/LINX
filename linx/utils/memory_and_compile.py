import ctypes
import gc
import sys
import functools

import jax
import jax.numpy as jnp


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

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        return fn(self, *map(cast, args), **{k: cast(v) for k, v in kwargs.items()})
    return wrapper