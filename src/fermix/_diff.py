"""Differentiable cores: custom JVPs for slogdet / slogpf (log-derivatives) and det / pf
(adjugate-type derivatives that stay finite for singular inputs). ``fast`` selects the
Triton kernels (CUDA); otherwise the generic XLA implementations in _fallback are used
with the same derivative rules. Complex inputs follow jnp.linalg's conventions: the
sign is a unit complex number whose tangent is i Im(tr(A^-1 dA)) sign, logabs is real
with tangent Re(tr(A^-1 dA)).

return_inv=True (the *_inv_diff builders) also returns the inverse, with tangent
-A^-1 dA A^-1. Value and inverse come from one factorisation; which one is the
call's own choice (api: the fastest for the pair), so its value equals the plain
call's bit-for-bit only where both take the same path.

``fast`` is the path api chose for the call: "tile" (the single-tile kernels of
_tile), True (the blocked kernels), False (generic) and, for det, "small" / "xla".

No jvp rule calls a kernel: a kernel call cannot be differentiated (jax-triton's
primitive has no JVP), so a rule that ran one could not be differentiated again. Every
rule takes what it needs from a custom_jvp function -- the inverse (*_inv_diff) or,
for det / pf past their polynomials, the adjugate (*_adj_diff) -- whose own rule is
written in its outputs. Derivatives of any order therefore reduce to one kernel run
and matrix products. The adjugate's own derivative is formed with the inverse, which
is zero for an exactly singular matrix: det / pf keep their exact first derivative
there, the higher ones lose the terms that have no inverse."""

import functools
import jax
import jax.numpy as jnp
from jax import lax
from ._fallback import (
    _lu_masked,
    _lu_parts_generic,
    _pairwise,
    _pf_parts_generic,
    _slogdet_generic,
    _slogpf_generic,
)
from ._field import Field
from ._common import _lu_block, _tune, batch_any, isum
from ._inverse import _lu_parts
from ._lu import _lu_core
from ._pf import _pf_core
from ._pfinv import _pf_parts
from ._poly import (
    DET_POLY_MAX,
    PF_POLY_MAX,
    _det_poly,
    _pf_poly,
    _safe_recip,
    _sign_log,
)
from ._tile import _lu_tile, _pf_tile
from ._triton import compiling


def _on_cuda(x, kernels, generic):
    """Run ``kernels`` when lowering for CUDA and ``generic`` elsewhere (a committed CPU
    array reaching a traced call would otherwise hit the kernels' lowering); both must
    return identical shapes/dtypes. The kernel branch is traced inside a compile
    scope (_triton.compiling): its Triton kernels compile in parallel."""

    def scoped(x):
        with compiling():
            return kernels(x)

    return lax.platform_dependent(x, cuda=scoped, default=generic)


def _slogdet_core(A, fld, prec, unroll_steps, block, fast):
    n = A.shape[-1]
    if n <= DET_POLY_MAX:
        return _sign_log(_det_poly(A))
    if fast == "tile":
        kernels = lambda A: _lu_tile(fld.split(A), n, fld)
        return _on_cuda(A, kernels, _slogdet_generic)
    if fast:
        kernels = lambda A: _lu_core(fld.split(A), n, fld, prec, unroll_steps, block)
        return _on_cuda(A, kernels, _slogdet_generic)
    return _slogdet_generic(A)


def _slogpf_core(S, fld, prec, upd_warps, fast):
    n = S.shape[-1]
    if n <= PF_POLY_MAX:
        return _sign_log(_pf_poly(S))
    if fast == "tile":
        kernels = lambda S: _pf_tile(fld.split(S), n, fld)
        return _on_cuda(S, kernels, _slogpf_generic)
    if fast:
        kernels = lambda S: _pf_core(fld.split(S), n, fld, prec, upd_warps=upd_warps)
        return _on_cuda(S, kernels, _slogpf_generic)
    return _slogpf_generic(S)


def _parts(A, n, fld, prec, unroll_steps, block, fast, zero_singular=True, **kw):
    """(sign, logabs, invT, LU, g0, zero) with LU as parts (see _field), from the
    blocked kernels or the generic path. transpose=False (kw): A^-1 in place of
    A^-T."""

    def generic(A, N):
        parts = _lu_parts_generic(A, N, zero_singular, **kw)
        sign, logabs, invT, LU, g0, zero = parts
        return sign, logabs, invT, fld.split(LU), g0, zero

    if fast:
        b = _lu_block(n, _tune(fld.kind)) if block is None else block
        N = -(-n // b) * b  # the kernels pad to the block size
        kernels = lambda A: _lu_parts(
            fld.split(A), n, fld, prec, unroll_steps, block, zero_singular, **kw
        )
        return _on_cuda(A, kernels, lambda A: generic(A, N))
    return generic(A, n)


def _pf_grad_parts(S, n, fld, prec, upd_warps, fast, adjugate, inverse=False):
    """(sign, logabs, G, pf) from the blocked pf kernels' own factors
    (_pfinv._pf_parts) or the generic path, G = pf S^-1 (adjugate) or S^-1; (sign,
    logabs) are the forward's, bit-identical to a plain call, so the jvp rules return
    them as the primal (one Parlett-Reid run serves value and gradient). inverse=True
    (with the adjugate) appends S^-1."""
    generic = lambda S: _pf_parts_generic(S, adjugate, inverse)
    if fast:
        kernels = lambda S: _pf_parts(
            fld.split(S), n, fld, prec, upd_warps, adjugate, inverse
        )
        return _on_cuda(S, kernels, generic)
    return generic(S)


_mm = functools.partial(jnp.matmul, precision=lax.Precision.HIGHEST)


def _inv_tangent(inv, dA):
    """d(A^-1) = -A^-1 dA A^-1 (full fp32 / fp64 products: XLA's default precision
    takes TF32 for float32 on a GPU)."""
    return -_mm(_mm(inv, dA), inv)


def _T(x):
    return jnp.swapaxes(x, -1, -2)


def _dot(G, dA):
    """sum(G dA) per matrix."""
    return jnp.sum(G * dA, axis=(-1, -2))


def _skew_part(dS):
    """The skew-symmetric part of a tangent: slogpf / pf are functions on the
    skew-symmetric matrices, so their derivatives are taken there (unchanged when
    skew_symmetrize already made dS skew)."""
    return 0.5 * (dS - _T(dS))


def _zero_bad(inv):
    """inv zeroed for the members where it is not finite (overflow)."""
    bad = ~jnp.all(jnp.isfinite(inv), axis=(-1, -2))
    return jnp.where(bad[:, None, None], 0, inv)


def _det_poly_parts(A):
    """(det, adj(A)^T, A^-1) of the polynomial path (n <= 2): adj(A)^T = d det / dA,
    A^-1 = adj(A) / det, zero for det = 0 (as the kernels') or an overflow."""
    d, vjp = jax.vjp(_det_poly, A)
    (G,) = vjp(jnp.ones_like(d))
    inv = _T(G) * _safe_recip(d)[:, None, None]
    return d, G, _zero_bad(inv)


def _pf_poly_parts(S):
    """(pf, G, S^-1) of the polynomial path (n <= 4): G = d pf / dS with the skew
    extension (= pf S^-T / 2), S^-1 = -2 G / pf, zero for pf = 0 or an overflow."""
    p, vjp = jax.vjp(_pf_poly, S)
    (G,) = vjp(jnp.ones_like(p))  # d pf / d s_ij on the strict upper triangle
    G = 0.5 * (G - _T(G))
    inv = -2.0 * G * _safe_recip(p)[:, None, None]
    return p, G, _zero_bad(inv)


def _log_tangents(sign, dot, fld):
    """Tangents of (sign, logabs) from dot = tr(A^-1 dA) (jnp.linalg's convention:
    the phase moves with Im dot, the real sign never moves)."""
    if fld.cplx:
        return (dot - jnp.real(dot)) * sign, jnp.real(dot)
    return jnp.zeros_like(sign), dot


# ===================================== det / pf: singular-compatible gradients
def _perm_sign(g0, dt):
    """sgn(P) = (-1)^(N - number of cycles) of the row permutation g0 (B, N). The
    cycles are counted by pointer jumping: in ceil(log2 N) rounds of two (B, N)
    gathers every element's label becomes the smallest index of its cycle (lab covers
    2^r consecutive orbit elements after r rounds, p = g^(2^r)), and each cycle has
    exactly one element labelled by itself. The former inversion count -- a reduce
    over the (B, N, N) comparison table -- was the gradient's largest XLA fusion and
    made XLA's GPU compile blow up with B and N (n = 256, B = 4096: the det gradient
    never finished compiling, > 20 min in that one reduce fusion; n = 128: 27 s)."""
    B, N = g0.shape
    idx = jnp.broadcast_to(jnp.arange(N, dtype=g0.dtype), (B, N))
    lab, p = idx, g0
    for _ in range(max(N - 1, 0).bit_length()):  # ceil(log2 N) doubling rounds
        lab = jnp.minimum(lab, jnp.take_along_axis(lab, p, axis=1))
        p = jnp.take_along_axis(p, p, axis=1)
    ncyc = isum(lab == idx, axis=1)
    return (1.0 - 2.0 * ((N - ncyc) % 2)).astype(dt)


def _diag(LU, fld):
    """Diagonal of a packed LU given as parts: a (B, N) array of the field."""
    return fld.join(tuple(jnp.diagonal(c, axis1=1, axis2=2) for c in LU))


def _lu_det(d, g0, fld):
    """sgn(P) prod(d) for the pivots d (B, N) of a packed LU with P A = L U (P[c] =
    g0[c]): the determinant of the very factors the inverse was formed from, 0 if a
    pivot is exactly zero.

    The adjugate det(A) A^-1 is a polynomial in A and stays accurate for a numerically
    singular A only if the round-off-level pivot u_kk of such a matrix cancels exactly
    between det and the 1/u_kk inside A^-1. The forward's (sign, logabs) does not
    qualify: the packed LU recomputes its diagonal blocks (U_kk = L_kk^-1 A_raw), so
    its tiny pivot differs from the panel's by O(1) relative, and det_fwd * A^-T was
    off by that ratio (measured 2026-09-18: median 20 % / max 30x at n = 8..16 for
    rank n-1 float32 inputs; with this det 1e-6, like jnp.linalg.det's cofactor
    solve). The reductions are explicit pairwise trees (_fallback._pairwise), so the
    value does not depend on the program's reduction order (batched vs vmapped)."""
    dsafe = jnp.where(d == 0, 1, d)
    logsum = _pairwise(jnp.log(jnp.abs(dsafe)), jnp.add, 0)
    phase = _pairwise(jnp.sign(dsafe), jnp.multiply, 1)  # d / |d| for complex d
    det = _perm_sign(g0, fld.dtype) * phase * jnp.exp(logsum)
    return jnp.where(jnp.any(d == 0, axis=1), 0, det)


def _det_gradT(invT, LU, g0, zero, n, fld):
    """d det / dA = adj(A)^T from the LU parts. Regular: det * A^-T with det from the
    packed LU's own pivots (_lu_det). With zero pivots at K = {k_1 <= ... <= k_m}
    (U~ = U with those set to 1, d_K = product of the other pivots):

        adj(A) = sgn(P) d_K c_K (U~^-1 e_k1)(e_km^T U~^-1 L^-1 P)
        c_K = prod_i (U~^-1)[k_i, k_i+1]

    (Woodbury expansion of det(U(eps)) U(eps)^-1), exact for m <= 2; m >= 3 (rank n-1
    with three exact zero pivots) returns 0 like the rank <= n-2 case."""
    B, N = LU[0].shape[:2]
    dt = fld.dtype
    m = jnp.sum(zero, axis=1)
    d = _diag(LU, fld)
    det = _lu_det(d, g0, fld)
    regular = det[:, None, None] * invT

    def singular(_):
        LUj = fld.join(LU)
        idx = jnp.arange(N)
        k1 = jnp.minimum(jnp.min(jnp.where(zero, idx, N), axis=1), N - 1)
        k2 = jnp.maximum(jnp.max(jnp.where(zero, idx, -1), axis=1), 0)
        dsafe = jnp.where(zero, 1.0, d)
        logsum = jnp.sum(jnp.log(jnp.abs(dsafe)), axis=1)
        dK = jnp.prod(jnp.sign(dsafe), axis=1) * jnp.exp(logsum)
        Ut = jnp.triu(LUj) + zero.astype(dt)[:, :, None] * jnp.eye(N, dtype=dt)
        e1 = jax.nn.one_hot(k1, N, dtype=dt)
        e2 = jax.nn.one_hot(k2, N, dtype=dt)
        E = jnp.stack([e1, e2], axis=2)
        # U~^-1 e_k1, U~^-1 e_k2
        UE = lax.linalg.triangular_solve(Ut, E, left_side=True, lower=False)
        u1 = UE[:, :n, 0]
        # (U~^-1)[k1, k2]
        c = jnp.take_along_axis(UE[:, :, 1], k1[:, None], axis=1)[:, 0]
        s = _perm_sign(g0, dt) * dK * jnp.where(m >= 2, c, 1.0)
        s = jnp.where(m >= 3, 0.0, s)
        # (U~^-1 L^-1 P)^T e_k2
        col = jnp.take_along_axis(invT, k2[:, None, None], axis=2)[:, :, 0]
        G = s[:, None, None] * col[:, :, None] * u1[:, None, :]
        return jnp.where((m >= 1)[:, None, None], G, regular)

    return lax.cond(batch_any(m >= 1), singular, lambda _: regular, None)


def _det_small_gradT(A, n, fld, prec, unroll_steps, block, kernels):
    """det's gradient in the "small" and "xla" modes (api._det_mode): (det, G, invT,
    zero) with det from the generic LU (the forward's own value) and G = adj(A)^T
    from the same LU, except for a batch with an exact zero pivot, where cuSOLVER's
    batched getrf is not a valid factorisation and G comes from an exact LU instead
    (the primal is the same exact 0 either way): the kernels' LU ("small") or, where
    the kernels cannot run ("xla": a CUDA GPU without a usable jax-triton),
    _lu_masked. invT and zero are the generic LU's (return_inv: the inverse is
    zeroed where a pivot is zero, so it never needs the exact LU)."""
    b = _lu_block(n, _tune(fld.kind)) if block is None else block
    N = -(-n // b) * b if kernels else n
    sign, logabs, invT, LU, g0, zero = _lu_parts_generic(A, N, False)
    d = sign * jnp.exp(logabs)
    G_gen = _det_gradT(invT, fld.split(LU), g0, zero, n, fld)

    def kernel_lu(A):
        parts = _lu_parts(fld.split(A), n, fld, prec, unroll_steps, block, False)
        return _det_gradT(*parts[2:], n, fld)

    def masked_lu(A):
        parts = _lu_parts_generic(A, n, False, _lu_masked)
        return _det_gradT(parts[2], fld.split(parts[3]), *parts[4:], n, fld)

    if kernels:
        exact = lambda A: _on_cuda(A, kernel_lu, lambda A: G_gen)
    else:
        exact = masked_lu
    G = lax.cond(batch_any(zero), exact, lambda A: G_gen, A)
    return d, G, invT, zero


def _zero_singular(inv, zero):
    """inv zeroed for the members with an exact zero pivot (zero: the (B, N) mask)."""
    return jnp.where(jnp.any(zero, axis=1)[:, None, None], 0, inv)


# ================================ the factorisations behind the derivatives (n past
# the polynomials): value with inverse, value with adjugate
def _slogdet_inv(A, n, fld, prec, unroll_steps, block, fast, transpose):
    """(sign, logabs, A^-1), the inverse zero for a zero pivot or an overflow;
    transpose: A^-T, which the blocked kernels store directly (_inverse._permT)."""
    if fast == "tile":
        kernels = lambda A: _lu_tile(fld.split(A), n, fld, inv=True)
        generic = lambda A: _lu_parts_generic(A, n, transpose=False)[:3]
        sign, logabs, inv = _on_cuda(A, kernels, generic)
        return sign, logabs, (_T(inv) if transpose else inv)
    parts = _parts(A, n, fld, prec, unroll_steps, block, fast, transpose=transpose)
    return parts[:3]


def _det_adj(A, n, fld, prec, unroll_steps, block, fast, inverse) -> tuple:
    """(det, G[, A^-1]): G = adj(A)^T = d det / dA, finite for singular A, from the
    one factorisation that gives det (the forward's own value); inverse appends
    A^-1 from it, zero for a zero pivot or an overflow. fast as in _det_diff."""
    if fast in ("small", "xla"):
        kernels = fast == "small"
        d, G, invT, zero = _det_small_gradT(
            A, n, fld, prec, unroll_steps, block, kernels
        )
        return (d, G, _zero_singular(_T(invT), zero)) if inverse else (d, G)
    if fast == "tile":

        def generic(A):
            parts = _lu_parts_generic(A, n, False, transpose=False)
            sign, logabs, inv, LU, g0, zero = parts
            G = _det_gradT(_T(inv), fld.split(LU), g0, zero, n, fld)
            out = (sign, logabs, G)
            return out + (_zero_singular(inv, zero),) if inverse else out

        kernels = lambda A: _lu_tile(fld.split(A), n, fld, adj=True, inv=inverse)
        sign, logabs, G, *inv = _on_cuda(A, kernels, generic)
        return (sign * jnp.exp(logabs), G, *inv)
    args = (A, n, fld, prec, unroll_steps, block, fast)
    if not inverse:
        sign, logabs, invT, LU, g0, zero = _parts(*args, False)
        d = sign * jnp.exp(logabs)  # the primal: the forward's own value
        return d, _det_gradT(invT, LU, g0, zero, n, fld)
    # the inverse is not zeroed inside: the adjugate needs U~^-1
    parts = _parts(*args, zero_singular=False, transpose=False)
    sign, logabs, inv, LU, g0, zero = parts
    G = _det_gradT(_T(inv), LU, g0, zero, n, fld)
    return sign * jnp.exp(logabs), G, _zero_singular(inv, zero)


def _slogpf_inv(S, n, fld, prec, upd_warps, fast, own):
    """(sign, logabs, S^-1) from one run of Parlett-Reid factors, the inverse zero
    for a zero pivot or an overflow. own: for a return_inv=True call (the single
    tile then takes the table's settings for value with inverse); otherwise for the
    gradient of a plain call, whose forward it has to reproduce."""
    if fast == "tile":
        kernels = lambda S: _pf_tile(fld.split(S), n, fld, inv=True, own=own)
        return _on_cuda(S, kernels, lambda S: _pf_parts_generic(S, False)[:3])
    return _pf_grad_parts(S, n, fld, prec, upd_warps, fast, False)[:3]


def _pf_adj(S, n, fld, prec, upd_warps, fast, inverse, own) -> tuple:
    """(pf, G[, S^-1]): G = d pf / dS = pf S^-T / 2 = -pf S^-1 / 2 continued to
    singular S (the Pfaffian adjugate, see _pfinv), from the forward's own factors;
    inverse appends S^-1 from the same pieces. own as in _slogpf_inv."""
    drop_pf = lambda parts: parts[:3] + parts[4:]  # (sign, logabs, adj, pf[, inv])
    if fast == "tile":
        opts = dict(adj=True, inv=inverse, own=own)
        kernels = lambda S: _pf_tile(fld.split(S), n, fld, **opts)
        generic = lambda S: drop_pf(_pf_parts_generic(S, True, inverse))
        sign, logabs, adj, *inv = _on_cuda(S, kernels, generic)
    else:
        parts = _pf_grad_parts(S, n, fld, prec, upd_warps, fast, True, inverse)
        sign, logabs, adj, *inv = drop_pf(parts)
    # the primal: the forward's own value
    return (sign * jnp.exp(logabs), -0.5 * adj, *inv)


# ============================================== custom_jvp: (..., inverse) outputs
def _slogdet_inv_diff(n, dtype, prec, unroll_steps, block, fast):
    """slogdet(return_inv=True): (sign, logabs, A^-1) on the path ``fast`` that api
    chose for value with inverse."""
    return _slogdet_inverse(n, dtype, prec, unroll_steps, block, fast, False)


@functools.lru_cache(maxsize=None)
def _slogdet_inverse(n, dtype, prec, unroll_steps, block, fast, transpose):
    """custom_jvp (sign, logabs, A^-1) on (B, n, n): slogdet(return_inv=True), and --
    on the plain call's path -- what the derivatives of slogdet are made of. A^-1
    comes from one LU with the value and is zero for a zero pivot; tangents as in
    _slogdet_diff and -A^-1 dA A^-1. The jvp rule is written in f's own outputs, so
    it can be differentiated again (Hessians). transpose: A^-T in place of A^-1."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(A):
        if n <= DET_POLY_MAX:
            d, _, inv = _det_poly_parts(A)
            return (*_sign_log(d), _T(inv) if transpose else inv)
        return _slogdet_inv(A, n, fld, prec, unroll_steps, block, fast, transpose)

    @f.defjvp
    def f_jvp(primals, tangents):
        (A,), (dA,) = primals, tangents
        out = f(A)
        sign, _, X = out
        if transpose:  # X = A^-T, d X = -X dA^T X
            dot, dX = _dot(X, dA), _inv_tangent(X, _T(dA))
        else:
            dot, dX = _dot(_T(X), dA), _inv_tangent(X, dA)
        return out, (*_log_tangents(sign, dot, fld), dX)

    return f


def _slogpf_inv_diff(n, dtype, prec, upd_warps, fast):
    """slogpf(return_inv=True): (sign, logabs, S^-1) on the path ``fast`` that api
    chose for value with inverse."""
    return _slogpf_inverse(n, dtype, prec, upd_warps, fast, True)


@functools.lru_cache(maxsize=None)
def _slogpf_inverse(n, dtype, prec, upd_warps, fast, own):
    """custom_jvp (sign, logabs, S^-1) on skew-symmetric (B, n, n): S^-1 from one
    run of Parlett-Reid factors with the value, zero for a zero pivot; tangents as
    in _slogpf_diff and -S^-1 dS S^-1 on the skew part of dS; the jvp rule is
    written in f's own outputs (Hessians). own: slogpf(return_inv=True) itself;
    otherwise the gradient of the plain slogpf (see _slogpf_inv)."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(S):
        if n <= PF_POLY_MAX:
            p, _, inv = _pf_poly_parts(S)
            return (*_sign_log(p), inv)
        return _slogpf_inv(S, n, fld, prec, upd_warps, fast, own)

    @f.defjvp
    def f_jvp(primals, tangents):
        (S,), (dS,) = primals, tangents
        out = f(S)
        sign, _, inv = out
        dS = _skew_part(dS)
        dot = -0.5 * _dot(inv, dS)  # S^-T = -S^-1
        return out, (*_log_tangents(sign, dot, fld), _inv_tangent(inv, dS))

    return f


# ============================================ custom_jvp: (value, adjugate[, inverse])
@functools.lru_cache(maxsize=None)
def _det_adj_diff(n, dtype, prec, unroll_steps, block, fast, inverse):
    """custom_jvp (det, G[, A^-1]) on (B, n, n), n past the polynomial: det's
    gradient G = adj(A)^T as a differentiable function (_det_adj). Its rule takes
    (det, G, A^-1) from the inverse=True instance, whose rule is written in its own
    outputs: d det = sum(G dA), d adj = d det A^-1 - adj dA A^-1 (from
    adj = det A^-1), d A^-1 = -A^-1 dA A^-1."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(A):
        return _det_adj(A, n, fld, prec, unroll_steps, block, fast, inverse)

    @f.defjvp
    def f_jvp(primals, tangents):
        (A,), (dA,) = primals, tangents
        key = (n, dtype, prec, unroll_steps, block, fast)
        d, G, X = (f if inverse else _det_adj_diff(*key, True))(A)
        dd = _dot(G, dA)
        dG = dd[:, None, None] * _T(X) - _T(_mm(_mm(_T(G), dA), X))
        if inverse:
            return (d, G, X), (dd, dG, _inv_tangent(X, dA))
        return (d, G), (dd, dG)

    return f


@functools.lru_cache(maxsize=None)
def _pf_adj_diff(n, dtype, prec, upd_warps, fast, inverse, own):
    """custom_jvp (pf, G[, S^-1]) on skew-symmetric (B, n, n), n past the
    polynomial: pf's gradient G = -pf S^-1 / 2 as a differentiable function
    (_pf_adj), like _det_adj_diff: d pf = sum(G dS), d G = -d pf S^-1 / 2 -
    G dS S^-1, d S^-1 = -S^-1 dS S^-1, dS the skew part of the tangent. own: for
    pf(return_inv=True) (see _slogpf_inv)."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(S):
        return _pf_adj(S, n, fld, prec, upd_warps, fast, inverse, own)

    @f.defjvp
    def f_jvp(primals, tangents):
        (S,), (dS,) = primals, tangents
        key = (n, dtype, prec, upd_warps, fast)
        p, G, X = (f if inverse else _pf_adj_diff(*key, True, own))(S)
        dS = _skew_part(dS)
        dp = _dot(G, dS)
        dG = -0.5 * dp[:, None, None] * X - _mm(_mm(G, dS), X)
        if inverse:
            return (p, G, X), (dp, dG, _inv_tangent(X, dS))
        return (p, G), (dp, dG)

    return f


# ============================================================== slogdet / slogpf
@functools.lru_cache(maxsize=None)
def _slogdet_diff(n, dtype, prec, unroll_steps, block, fast):
    """custom_jvp slogdet on (B, n, n): d log|det A| = Re tr(A^-1 dA), d sign = 0
    (real) / i Im tr(A^-1 dA) sign (complex); zero gradient for a zero pivot."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(A):
        return _slogdet_core(A, fld, prec, unroll_steps, block, fast)

    @f.defjvp
    def f_jvp(primals, tangents):
        (A,), (dA,) = primals, tangents
        # the primal is the inverse's own (sign, logabs), on this call's path: the
        # forward's bit for bit (the polynomial sizes included: the rule then never
        # differentiates jnp.sign, whose derivative for a complex argument is zero
        # up to jax 0.7). The blocked kernels store A^-T directly; the single
        # tile's and the polynomial's A^-1 is transposed in the sum.
        tr = n > DET_POLY_MAX and fast != "tile"
        key = (n, dtype, prec, unroll_steps, block, fast)
        sign, logabs, X = _slogdet_inverse(*key, tr)(A)
        dot = _dot(X if tr else _T(X), dA)
        return (sign, logabs), _log_tangents(sign, dot, fld)

    return f


@functools.lru_cache(maxsize=None)
def _slogpf_diff(n, dtype, prec, upd_warps, fast):
    """custom_jvp slogpf on skew-symmetric (B, n, n): d log|pf S| = tr(S^-1 dS) / 2
    (real part; the phase of the complex sign moves with the imaginary part)."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(S):
        return _slogpf_core(S, fld, prec, upd_warps, fast)

    @f.defjvp
    def f_jvp(primals, tangents):
        (S,), (dS,) = primals, tangents
        # as in _slogdet_diff: (sign, logabs, S^-1) from the differentiable function
        inv_diff = _slogpf_inverse(n, dtype, prec, upd_warps, fast, False)
        sign, logabs, Sinv = inv_diff(S)
        dot = -0.5 * _dot(Sinv, dS)  # S^-T = -S^-1
        return (sign, logabs), _log_tangents(sign, dot, fld)

    return f


# ======================================================================= det / pf
@functools.lru_cache(maxsize=None)
def _det_diff(n, dtype, prec, unroll_steps, block, fast):
    """custom_jvp det on (B, n, n): d det = tr(adj(A) dA), finite for singular A.
    fast: "tile" / True (kernels), False (generic) or "small" / "xla" (generic LU
    with the kernels' / _lu_masked's LU for exact zero pivots, see
    _det_small_gradT)."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(A):
        if n <= DET_POLY_MAX:
            # the polynomial itself, not sign * exp(log|.|): one rounding pair less,
            # and bit-identical to the value the jvp rule returns
            return _det_poly(A)
        path = fast if fast in (True, "tile") else False  # "small" / "xla": generic
        sign, logabs = _slogdet_core(A, fld, prec, unroll_steps, block, path)
        return sign * jnp.exp(logabs)

    @f.defjvp
    def f_jvp(primals, tangents):
        (A,), (dA,) = primals, tangents
        if n <= DET_POLY_MAX:
            d, vjp = jax.vjp(_det_poly, A)
            (G,) = vjp(jnp.ones_like(d))
        else:
            key = (n, dtype, prec, unroll_steps, block, fast)
            d, G = _det_adj_diff(*key, False)(A)
        return d, _dot(G, dA)

    return f


@functools.lru_cache(maxsize=None)
def _pf_diff(n, dtype, prec, upd_warps, fast):
    """custom_jvp pf on skew-symmetric (B, n, n): d pf = sum(G dS) with G = pf S^-T / 2
    continued to singular S (the Pfaffian adjugate, see _pfinv)."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(S):
        if n <= PF_POLY_MAX:
            return _pf_poly(S)  # as in _det_diff: the jvp returns this same value
        sign, logabs = _slogpf_core(S, fld, prec, upd_warps, fast)
        return sign * jnp.exp(logabs)

    @f.defjvp
    def f_jvp(primals, tangents):
        (S,), (dS,) = primals, tangents
        if n <= PF_POLY_MAX:
            p, vjp = jax.vjp(_pf_poly, S)
            (G,) = vjp(jnp.ones_like(p))
            G = 0.5 * (G - _T(G))
        else:
            p, G = _pf_adj_diff(n, dtype, prec, upd_warps, fast, False, False)(S)
        return p, _dot(G, dS)

    return f


@functools.lru_cache(maxsize=None)
def _det_inv_diff(n, dtype, prec, unroll_steps, block, fast):
    """custom_jvp (det, A^-1) on (B, n, n): det and its adjugate tangent as in
    _det_diff (finite for singular A), A^-1 from the same LU, zero for a zero pivot,
    with tangent -A^-1 dA A^-1."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(A):
        if n <= DET_POLY_MAX:
            d, _, inv = _det_poly_parts(A)
            return d, inv
        if fast in ("small", "xla"):  # the generic LU of the forward
            parts = _lu_parts_generic(A, n, False, transpose=False)
        elif fast == "tile":
            args = (A, n, fld, prec, unroll_steps, block, fast)
            sign, logabs, inv = _slogdet_inv(*args, False)
            return sign * jnp.exp(logabs), inv
        else:  # as _det_adj: its inverse, zeroed outside
            opts = dict(zero_singular=False, transpose=False)
            parts = _parts(A, n, fld, prec, unroll_steps, block, fast, **opts)
        sign, logabs, inv, _, _, zero = parts
        return sign * jnp.exp(logabs), _zero_singular(inv, zero)

    @f.defjvp
    def f_jvp(primals, tangents):
        (A,), (dA,) = primals, tangents
        if n <= DET_POLY_MAX:
            d, G, inv = _det_poly_parts(A)
        else:
            key = (n, dtype, prec, unroll_steps, block, fast)
            d, G, inv = _det_adj_diff(*key, True)(A)
        return (d, inv), (_dot(G, dA), _inv_tangent(inv, dA))

    return f


@functools.lru_cache(maxsize=None)
def _pf_inv_diff(n, dtype, prec, upd_warps, fast):
    """custom_jvp (pf, S^-1) on skew-symmetric (B, n, n): pf and its adjugate
    tangent as in _pf_diff, S^-1 from the same Parlett-Reid factors, zero for a zero
    pivot, with tangent -S^-1 dS S^-1 on the skew part of dS."""
    fld = Field(dtype)

    @jax.custom_jvp
    def f(S):
        if n <= PF_POLY_MAX:
            p, _, inv = _pf_poly_parts(S)
            return p, inv
        sign, logabs, inv = _slogpf_inv(S, n, fld, prec, upd_warps, fast, True)
        return sign * jnp.exp(logabs), inv

    @f.defjvp
    def f_jvp(primals, tangents):
        (S,), (dS,) = primals, tangents
        if n <= PF_POLY_MAX:
            p, G, inv = _pf_poly_parts(S)
        else:
            p, G, inv = _pf_adj_diff(n, dtype, prec, upd_warps, fast, True, True)(S)
        return (p, inv), (_dot(G, dS), _inv_tangent(inv, _skew_part(dS)))

    return f
