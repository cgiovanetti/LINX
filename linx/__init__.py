"""LINX: Light Isotope Nucleosynthesis with JAX."""

from linx.version import __version__
from linx.utils.memory_and_compile import release_unused_memory
from linx.background import BackgroundModel
from linx.abundances import AbundanceModel
