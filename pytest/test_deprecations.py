import os
import sys

file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(file_dir+'/..')

import linx  # importing the modules registers their deprecated items
import linx.special_funcs  # deprecated modules register when imported
import linx.root_finder
from linx.utils.deprecation import _REGISTRY, _parse
from linx.version import __version__


def test_no_overdue_deprecations():
    overdue = [name for name, rm in _REGISTRY if _parse(__version__) >= _parse(rm)]
    assert not overdue, f"Remove before releasing {__version__}: {overdue}"
