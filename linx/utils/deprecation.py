import functools
import warnings

_REGISTRY = []  # (qualified name, removed_in)

def _parse(v):
    return tuple(int(x) for x in v.split(".")[:3])

def warn_deprecated(name, since, removed_in, alternative=None):
    """Emit the standard deprecation warning, attributed to the caller's caller."""
    msg = f"{name} is deprecated since LINX {since} and will be removed in {removed_in}."
    if alternative:
        msg += f" Use {alternative} instead."
    warnings.warn(msg, FutureWarning, stacklevel=3)

def deprecated(since, removed_in, alternative=None):
    """Mark a function or method as deprecated."""
    def decorate(fn):
        _REGISTRY.append((f"{fn.__module__}.{fn.__qualname__}", removed_in))

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            warn_deprecated(fn.__qualname__, since, removed_in, alternative)
            return fn(*args, **kwargs)
        return wrapper
    return decorate
