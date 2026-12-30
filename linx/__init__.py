"""LINX: Light Isotope Nucleosynthesis with JAX."""

from linx.utils.memory_and_compile import disable_fusion_autotuner
disable_fusion_autotuner()

from linx.version import __version__
from linx.utils.memory_and_compile import release_unused_memory
from linx.background import BackgroundModel
from linx.abundances import AbundanceModel

