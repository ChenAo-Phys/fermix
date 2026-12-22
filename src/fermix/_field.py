"""The scalar field of one call on the JAX side: the user dtype, its real component
dtype and the number of components. Triton has no complex type, so a complex buffer
crosses into the kernels as two real arrays, its *parts* (``tuple[Array, ...]``,
length 1 for float32 / float64 and 2 for complex64 / complex128); inside a kernel a
complex value is a pair of real tensors (fermix._kernels.field)."""

import dataclasses
import jax.numpy as jnp
from jax import lax

# the block-GEMM algorithms of the kernels' fp32 dots: three tensor-core products
# with fp32-level accuracy, or exact IEEE fp32 (float64 dots always run in IEEE fp64)
PRECS = ("tf32x3", "ieee")
KINDS = {
    jnp.dtype(jnp.float32): "f32",
    jnp.dtype(jnp.float64): "f64",
    jnp.dtype(jnp.complex64): "c64",
    jnp.dtype(jnp.complex128): "c128",
}


@dataclasses.dataclass(frozen=True)
class Field:
    """Static description of the scalar field of one call (user dtype, real component
    dtype, number of components)."""

    dtype: jnp.dtype

    @staticmethod
    def of(dtype):
        return Field(jnp.dtype(dtype))

    @property
    def kind(self):
        return KINDS[self.dtype]

    @property
    def cplx(self):
        return jnp.issubdtype(self.dtype, jnp.complexfloating)

    @property
    def k(self):
        return 2 if self.cplx else 1

    @property
    def real(self):
        """The real component dtype (float32 / float64)."""
        return jnp.dtype(jnp.finfo(self.dtype).dtype)

    def split(self, A):
        """A jnp array of the field -> its parts (real arrays)."""
        if self.cplx:
            return (jnp.real(A), jnp.imag(A))
        return (A,)

    def join(self, p):
        """Parts -> a jnp array of the user dtype."""
        if self.cplx:
            return lax.complex(p[0], p[1])
        return p[0]

    def default_prec(self):
        return "tf32x3" if self.real == jnp.float32 else "ieee"

    def check_prec(self, prec):
        if prec is None:
            return self.default_prec()
        if prec not in PRECS:
            raise ValueError(f"prec must be 'tf32x3' or 'ieee', got {prec!r}")
        if prec == "tf32x3" and self.real != jnp.float32:
            raise ValueError(
                "prec='tf32x3' applies to float32 / complex64 only; float64 and "
                "complex128 run their block updates in IEEE fp64 (prec='ieee')"
            )
        return prec


__all__ = ["Field", "PRECS", "KINDS"]
