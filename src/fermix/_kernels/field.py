"""The scalar field inside a kernel: float32 / float64 values are plain tensors,
complex64 / complex128 values are ``CVal`` pairs (re, im) of real tensors (Triton has
no complex type), so one kernel body serves the four dtypes. A matrix buffer of the
field is its *parts*: a tuple of one (real) or two (complex) pointers.

Everything here is resolved when a kernel is compiled: the helpers branch on
``isinstance(x, CVal)`` / ``len(parts)``, which are constants there. On a value never
use ``tl.where`` / ``tl.sum`` / ``tl.abs`` / ``1 / x`` / ``x[:, None]`` / ``x.T``
directly: use ``where`` / ``vsum`` / ``abs1`` (pivoting) / ``mag`` (log) / ``recip``
/ ``ex`` / ``tr``. Float constants in an expression take the dtype of the tensor
they meet, so a kernel body has no dtype of its own."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

INF = tl.constexpr(float("inf"))


@triton.aggregate
class CVal:
    """A complex value as two real tensors, with the arithmetic the kernels use
    (+, -, unary -, * by a CVal / a real tensor / a constant)."""

    re: tl.tensor
    im: tl.tensor

    @triton.jit
    def __add__(self, o):
        if isinstance(o, CVal):
            return CVal(self.re + o.re, self.im + o.im)
        else:
            return CVal(self.re + o, self.im)

    @triton.jit
    def __radd__(self, o):
        return CVal(self.re + o, self.im)

    @triton.jit
    def __sub__(self, o):
        if isinstance(o, CVal):
            return CVal(self.re - o.re, self.im - o.im)
        else:
            return CVal(self.re - o, self.im)

    @triton.jit
    def __rsub__(self, o):
        return CVal(o - self.re, -self.im)

    @triton.jit
    def __neg__(self):
        return CVal(-self.re, -self.im)

    @triton.jit
    def __mul__(self, o):
        if isinstance(o, CVal):
            re = self.re * o.re - self.im * o.im
            im = self.re * o.im + self.im * o.re
            return CVal(re, im)
        else:
            return CVal(self.re * o, self.im * o)

    @triton.jit
    def __rmul__(self, o):
        return CVal(self.re * o, self.im * o)


# ------------------------------------------------------------- shape helpers
@triton.jit
def ex(x, axis: tl.constexpr):
    """x with a new axis (x[:, None] is ex(x, 1), x[None, :] is ex(x, 0))."""
    if isinstance(x, CVal):
        return CVal(tl.expand_dims(x.re, axis), tl.expand_dims(x.im, axis))
    else:
        return tl.expand_dims(x, axis)


@triton.jit
def tr(x):
    """The transpose of a 2-D value."""
    if isinstance(x, CVal):
        return CVal(x.re.T, x.im.T)
    else:
        return x.T


@triton.jit
def bcast(x, shape: tl.constexpr):
    if isinstance(x, CVal):
        return CVal(tl.broadcast_to(x.re, shape), tl.broadcast_to(x.im, shape))
    else:
        return tl.broadcast_to(x, shape)


# ------------------------------------------------------------- value helpers
@triton.jit
def where(c, x, y):
    """tl.where for values (a real branch paired with a complex one is promoted)."""
    if isinstance(x, CVal):
        if isinstance(y, CVal):
            return CVal(tl.where(c, x.re, y.re), tl.where(c, x.im, y.im))
        else:
            return CVal(tl.where(c, x.re, y), tl.where(c, x.im, 0.0))
    elif isinstance(y, CVal):
        return CVal(tl.where(c, x, y.re), tl.where(c, 0.0, y.im))
    else:
        return tl.where(c, x, y)


@triton.jit
def vsum(x, axis: tl.constexpr):
    """Sum of a value along one axis."""
    if isinstance(x, CVal):
        return CVal(tl.sum(x.re, axis=axis), tl.sum(x.im, axis=axis))
    else:
        return tl.sum(x, axis=axis)


@triton.jit
def vadd(vals):
    """Sum of a tuple of values."""
    acc = vals[0]
    for i in tl.static_range(1, len(vals)):
        acc = acc + vals[i]
    return acc


@triton.jit
def isum(x, axis: tl.constexpr):
    """Count of the true entries of a mask along one axis (int32)."""
    return tl.sum(x.to(tl.int32), axis=axis)


@triton.jit
def abs1(x):
    """Pivot magnitude: |x| for real, |re| + |im| for complex (LAPACK's cabs1: cheaper
    than the modulus and equally valid for choosing a pivot)."""
    if isinstance(x, CVal):
        return tl.abs(x.re) + tl.abs(x.im)
    else:
        return tl.abs(x)


@triton.jit
def mag(x):
    """The modulus |x| (used for log|pivot|)."""
    if isinstance(x, CVal):
        return tl.sqrt(x.re * x.re + x.im * x.im)
    else:
        return tl.abs(x)


@triton.jit
def iszero(x):
    if isinstance(x, CVal):
        return (x.re == 0.0) & (x.im == 0.0)
    else:
        return x == 0.0


@triton.jit
def _safe_inv(x):
    """1 / x with 1 / 0 -> 0."""
    return tl.where(x == 0.0, 0.0, 1.0 / x)


@triton.jit
def recip(x):
    """Guarded reciprocal: 1 / x, 0 -> 0; complex as conj(x) / |x|^2."""
    if isinstance(x, CVal):
        inv = _safe_inv(x.re * x.re + x.im * x.im)
        return CVal(x.re * inv, -(x.im * inv))
    else:
        return _safe_inv(x)


@triton.jit
def unit(x):
    """x / |x| (the sign of a pivot), 0 -> 0."""
    if isinstance(x, CVal):
        inv = _safe_inv(mag(x))
        return CVal(x.re * inv, x.im * inv)
    else:
        s = (x > 0.0).to(x.dtype) - (x < 0.0).to(x.dtype)
        return tl.where(x != x, x, s)  # NaN stays NaN


@triton.jit
def nonfinite(x):
    """The number of entries of the value x that are not finite."""
    if isinstance(x, CVal):
        return nonfinite(x.re) + nonfinite(x.im)
    else:
        return tl.sum(((x != x) | (tl.abs(x) == INF)).to(tl.int32))


@triton.jit
def fexp(x):
    """exp of a real tensor by the device library's routine (tl.exp is a fast
    approximation for float32: 2^(x log2 e) by the approximate ex2)."""
    return libdevice.exp(x)


@triton.jit
def _argmax_combine(v1, i1, v2, i2):
    gt = v1 > v2
    lt = v1 < v2
    idx = tl.where(gt, i1, tl.where(lt, i2, tl.minimum(i1, i2)))
    return tl.maximum(v1, v2), idx


@triton.jit
def argmax(x):
    """First index of the largest entry of a vector (int32). A NaN entry compares
    as a tie with everything and never becomes the value compared against, so a
    pivot search passes over it (tl.argmax lets a NaN win)."""
    val, idx = tl.reduce((x, tl.arange(0, x.shape[0])), 0, _argmax_combine)
    return idx


@triton.jit
def rdot(a, b, PREC: tl.constexpr):
    """a @ b on real register tiles; PREC names the fp32 algorithm: "tf32x3" (three
    tensor-core products, fp32-level accuracy) or "ieee" (float64 always runs in
    IEEE fp64)."""
    return tl.dot(a, b, input_precision=PREC)


@triton.jit
def dot(a, b, PREC: tl.constexpr):
    """a @ b on register tiles: one Triton dot for real values, four real dots for
    complex ones (Gauss' three-multiplication form measured slower: the extra
    full-tile adds cost more than the saved tensor-core pass)."""
    if isinstance(a, CVal):
        if isinstance(b, CVal):
            rr = rdot(a.re, b.re, PREC)
            ii = rdot(a.im, b.im, PREC)
            return CVal(rr - ii, rdot(a.re, b.im, PREC) + rdot(a.im, b.re, PREC))
        else:
            return CVal(rdot(a.re, b, PREC), rdot(a.im, b, PREC))
    elif isinstance(b, CVal):
        return CVal(rdot(a, b.re, PREC), rdot(a, b.im, PREC))
    else:
        return rdot(a, b, PREC)


# ------------------------------------------------- the field of a parts tuple
@triton.jit
def fzeros(p, shape: tl.constexpr):
    """Zeros of the field of the parts ``p``."""
    dt: tl.constexpr = p[0].dtype.element_ty
    if len(p) == 2:
        return CVal(tl.zeros(shape, dt), tl.zeros(shape, dt))
    else:
        return tl.zeros(shape, dt)


@triton.jit
def fone(p):
    """The scalar 1 of the field of the parts ``p``."""
    dt: tl.constexpr = p[0].dtype.element_ty
    if len(p) == 2:
        return CVal(tl.full((), 1.0, dt), tl.full((), 0.0, dt))
    else:
        return tl.full((), 1.0, dt)


@triton.jit
def feye(p, m: tl.constexpr):
    """The m x m identity of the field of the parts ``p``."""
    dt: tl.constexpr = p[0].dtype.element_ty
    ci = tl.arange(0, m)
    e = tl.where(ci[:, None] == ci[None, :], 1.0, 0.0).to(dt)
    if len(p) == 2:
        return CVal(e, tl.zeros((m, m), dt))
    else:
        return e


# ------------------------------------------------------------ memory access
@triton.jit
def at(p, off):
    """The parts ``p`` advanced by ``off`` elements (a batch member's buffers)."""
    return [x + off for x in p]


@triton.jit
def ld(p, off):
    """The value at the element offsets ``off`` of the parts ``p``."""
    if len(p) == 2:
        return CVal(tl.load(p[0] + off), tl.load(p[1] + off))
    else:
        return tl.load(p[0] + off)


@triton.jit
def mld(p, off, mask):
    """Masked load (zero where the mask is false)."""
    if len(p) == 2:
        re = tl.load(p[0] + off, mask=mask, other=0.0)
        return CVal(re, tl.load(p[1] + off, mask=mask, other=0.0))
    else:
        return tl.load(p[0] + off, mask=mask, other=0.0)


@triton.jit
def st(p, off, val):
    if len(p) == 2:
        tl.store(p[0] + off, val.re)
        tl.store(p[1] + off, val.im)
    else:
        tl.store(p[0] + off, val)


@triton.jit
def mst(p, off, val, mask):
    if len(p) == 2:
        tl.store(p[0] + off, val.re, mask=mask)
        tl.store(p[1] + off, val.im, mask=mask)
    else:
        tl.store(p[0] + off, val, mask=mask)


@triton.jit
def read_sl(sl, K: tl.constexpr):
    """(sign, logabs) from the pointer to a (K + 1)-vector: K sign components, then
    logabs."""
    if K == 2:
        return CVal(tl.load(sl), tl.load(sl + 1)), tl.load(sl + 2)
    else:
        return tl.load(sl), tl.load(sl + 1)


@triton.jit
def write_sl(sl, sign, logabs):
    if isinstance(sign, CVal):
        tl.store(sl, sign.re)
        tl.store(sl + 1, sign.im)
        tl.store(sl + 2, logabs)
    else:
        tl.store(sl, sign)
        tl.store(sl + 1, logabs)
