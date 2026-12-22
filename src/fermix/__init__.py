"""fermix: fast batched determinants and Pfaffians (float32 / float64 / complex64 /
complex128) on GPU (JAX with Triton kernels), with singular-safe gradients.

Public functions: :func:`slogdet`, :func:`slogpf`, :func:`det`, :func:`pf`.
"""

from .api import FermixFallbackWarning, det, pf, slogdet, slogpf

__version__ = "0.3.0"
__all__ = ["slogdet", "slogpf", "det", "pf", "FermixFallbackWarning", "__version__"]
