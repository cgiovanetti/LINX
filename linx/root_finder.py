from linx.utils.root_finder import *
from linx.utils.deprecation import _REGISTRY, warn_deprecated

warn_deprecated("linx.root_finder", "1.0.0", "1.2.0", "linx.utils.root_finder")
_REGISTRY.append(("linx.root_finder", "1.2.0"))
