"""White-box minimum-norm methods A05 C&W-L2 and A06 SparseFool for the CIFAR classifiers."""

from . import cw, sparsefool
from .common import NAMES, SPECS

REGISTRY = {'A05': cw.run, 'A06': sparsefool.run}
MODULES = {'A05': cw, 'A06': sparsefool}

__all__ = ['cw', 'sparsefool', 'REGISTRY', 'MODULES', 'NAMES', 'SPECS']
