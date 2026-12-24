from linx.utils.special_funcs import *
from linx.utils.deprecation import _REGISTRY, warn_deprecated

warn_deprecated("linx.special_funcs", "1.0.0", "1.2.0", "linx.utils.special_funcs")
_REGISTRY.append(("linx.special_funcs", "1.2.0"))
