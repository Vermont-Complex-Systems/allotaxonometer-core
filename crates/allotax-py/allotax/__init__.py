from .allotax import *

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("allotax")
except PackageNotFoundError:
    __version__ = "unknown"

__doc__ = allotax.__doc__
if hasattr(allotax, "__all__"):
    __all__ = allotax.__all__
