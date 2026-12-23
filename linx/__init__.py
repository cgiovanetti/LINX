"""LINX: Light Isotope Nucleosynthesis with JAX."""

from linx.version import __version__
from linx.utils.memory import release_unused_memory
from linx.background import BackgroundModel
from linx.abundances import AbundanceModel
