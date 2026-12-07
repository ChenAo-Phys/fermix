"""Public API: slogdet, slogpf, det, pf. Batched, differentiable; Pallas kernels on CUDA
GPUs for float32 / float64 / complex64 / complex128, a generic XLA implementation
elsewhere (with a warning above n = 32)."""

import functools
import importlib.metadata
import re
import warnings
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxlib.version import __version__ as _jaxlib_version
from ._common import _tune
from ._diff import (
    _det_diff,
    _det_inv_diff,
    _pf_diff,
    _pf_inv_diff,
    _slogdet_diff,
    _slogdet_inv_diff,
    _slogpf_diff,
    _slogpf_inv_diff,
)
from ._field import KINDS, Field
from ._tile import TILE_MAX

_DET_STATIC = ("prec", "unroll_steps", "block", "fast", "return_inv")
_PF_STATIC = ("prec", "skew_symmetrize", "upd_warps", "fast", "return_inv")


def _version_tuple(v):
    """(major, minor, patch) of a version string ("0.9.2.dev2026..." -> (0, 9, 2)),
    None if it does not start with a number."""
    m = re.match(r"[0-9]+(?:\.[0-9]+)*", v)
    return tuple(int(x) for x in m.group(0).split(".")[:3]) if m else None


def _triton_dists():
    """{name: version} of jaxlib and of the installed CUDA PJRT plugins: the plugin
    carries the XLA (and Triton) that compiles the kernels, and only the jax[cuda12] /
    jax[cuda13] extras keep it in step with jaxlib."""
    out = {"jaxlib": _jaxlib_version}
    for name in ("jax-cuda12-pjrt", "jax-cuda13-pjrt"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


# Triton up to jax 0.9.1 cannot lower any float64 dot ("Unsupported MMA instruction for
# the given mma type"), which every float64 / complex128 kernel with a block update or
# GEMM needs; those dtypes take the generic path there. The oldest of jaxlib and the
# plugins decides.
_F64_DOT_JAXLIB = (0, 9, 2)
_TRITON_DISTS = _triton_dists()
_versions = filter(None, map(_version_tuple, _TRITON_DISTS.values()))
_JAXLIB = min(_versions, default=_F64_DOT_JAXLIB)


class FermixFallbackWarning(UserWarning):
    """The fast Pallas kernels do not apply (device, with n > 32, or a float64 /
    complex128 input with jaxlib < 0.9.2); the generic XLA implementation is used."""


def _prep(a):
    a = jnp.asarray(a)
    if a.dtype not in KINDS:
        supported = "float32, float64, complex64 and complex128"
        raise TypeError(f"fermix supports {supported}, got {a.dtype}")
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"expected (..., n, n), got {a.shape}")
    return a


def _platforms(a):
    """The platforms ``a`` lives on. For traced inputs (inside jit/grad) only the
    default device is visible (a Device, a platform name such as "cpu", or None)."""
    if isinstance(a, Tracer) or not isinstance(a, jax.Array):
        dev = jax.config.jax_default_device
        if dev is None:
            return {jax.default_backend()}
        return {dev if isinstance(dev, str) else dev.platform}
    return {d.platform for d in a.devices()}


def _use_kernels(a, stacklevel=3):
    """True when the Pallas kernels apply (a CUDA GPU, and jaxlib >= 0.9.2 for the
    float64 / complex128 kernels); otherwise warn and return False. Off a GPU the
    warning is for n > 32 only: up to there the generic path is the implementation
    to use on such a device (a small matrix is a single LAPACK-sized problem; the
    kernels of that range exist to save GPU launches), so nothing is lost and
    callers with small matrices are not warned on every trace. A committed CPU
    array reaching a traced call still runs the generic path (the kernel branch is
    selected at lowering time), just without the warning -- use
    ``jax.default_device`` to make the intent explicit. stacklevel: of the warning,
    pointing at the caller of the public function."""
    platforms = _platforms(a)
    if platforms != {"gpu"}:
        if a.shape[-1] <= TILE_MAX:
            return False
        plat = "/".join(sorted(platforms))
        msg = (
            f"fermix: device platform {plat} (the kernels need a CUDA GPU) -- falling "
            "back to the generic XLA implementation (LU / Parlett-Reid in jax.numpy; "
            "same results and singular-safe gradients, but much slower)."
        )
        warnings.warn(msg, FermixFallbackWarning, stacklevel=stacklevel)
        return False
    if Field(a.dtype).real == jnp.float64 and _JAXLIB < _F64_DOT_JAXLIB:
        dists = ", ".join(f"{k} {v}" for k, v in _TRITON_DISTS.items())
        msg = (
            f"fermix: the Triton of {dists} cannot compile the float64 dot products "
            f"of the {a.dtype} kernels (jax >= 0.9.2 can) -- falling back to the "
            "generic XLA implementation (LU / Parlett-Reid in jax.numpy, much "
            'slower). Upgrade with pip install -U "jax[cuda12]" (or cuda13).'
        )
        warnings.warn(msg, FermixFallbackWarning, stacklevel=stacklevel)
        return False
    return True


def _tile_max(a, return_inv, pf=False):
    """Largest n of the single-tile kernels for this call (_tile; at most 32). A
    return_inv=True call has its own limit: its forward is the value *and* the
    inverse, and the fastest way to that pair is not always the plain call's."""
    t = _tune(Field(a.dtype).kind)
    if pf:
        limit = t.pf_tile_inv_max_n if return_inv else t.pf_tile_max_n
    else:
        limit = t.lu_tile_inv_max_n if return_inv else t.lu_tile_max_n
    return min(limit, TILE_MAX)


def _lu_kernels(a, return_inv=False):
    """slogdet's path: "tile" (the single-tile kernels), True (the blocked kernels)
    or False: the generic path, without a CUDA GPU or where the architecture table
    sends a CUDA call to it deliberately (_generic_by_size; no fallback warning
    then). det has its own dispatch, _det_mode."""
    if not _use_kernels(a, 4):
        return False
    if a.shape[-1] <= _tile_max(a, return_inv):
        return "tile"
    return not _generic_by_size(a, return_inv)


def _generic_by_size(a, return_inv=False):
    """True where the table sends a CUDA call to the generic cuSOLVER-based path
    deliberately: past the single tile up to n = lu_generic_max_n (one block of the
    blocked kernels is launch-bound there) or n > lu_generic_above_n (large n, where
    the wide kinds' register panels spill)."""
    t = _tune(Field(a.dtype).kind)
    n = a.shape[-1]
    small = _tile_max(a, return_inv) < n <= t.lu_generic_max_n
    return small or n > t.lu_generic_above_n


def _det_mode(a, return_inv=False):
    """det's path: "tile" (the single-tile kernels), True (the blocked kernels),
    False (generic: no CUDA GPU) or "small" (CUDA, past the single tile up to the
    table's det_generic_max_n, or n > its lu_generic_above_n, despite the name: the
    forward and the regular gradient run cuSOLVER's batched LU as slogdet's generic
    range does, and the blocked kernels are only launched for a batch that contains
    an exact zero pivot, because cuSOLVER's batched getrf is not a valid
    factorisation there (P A != L U) while det's adjugate gradient needs one).
    "xla": as "small" on a CUDA GPU whose kernels cannot run (float64 / complex128
    on jaxlib < 0.9.2, with the warning), the zero-pivot batch refactorised by an LU
    in jax.numpy instead."""
    if not _use_kernels(a, 4):
        return "xla" if _platforms(a) == {"gpu"} else False
    t = _tune(Field(a.dtype).kind)
    n = a.shape[-1]
    if n <= _tile_max(a, return_inv):
        return "tile"
    if n <= t.det_generic_max_n or n > t.lu_generic_above_n:
        return "small"
    return True


def _pf_kernels(a, return_inv=False):
    """slogpf / pf's path: "tile" (the single-tile kernels), True (the blocked
    kernels) or False (generic: no CUDA GPU)."""
    if not _use_kernels(a, 4):
        return False
    return "tile" if a.shape[-1] <= _tile_max(a, return_inv, pf=True) else True


def _check_block(block):
    """The outer LU block of slogdet / det: None (the architecture table) or one of
    the three block sizes the kernels are written for (4 / 8 / 16 inner panels)."""
    if block is not None and block not in (32, 64, 128):
        raise ValueError(f"block must be None, 32, 64 or 128, got {block!r}")
    return block


def _flat(a):
    batch = a.shape[:-2]
    n = a.shape[-1]
    return a.reshape((int(np.prod(batch)), n, n)), batch, n


def _unflat(out, batch):
    """The outputs of a core on (B, n, n) with the batch dimensions restored: each a
    (B,) value or a (B, n, n) inverse."""
    if not isinstance(out, tuple):
        return out.reshape(batch)
    return tuple(x.reshape(batch + x.shape[1:]) for x in out)


def _real(a):
    return jnp.finfo(a.dtype).dtype


@functools.partial(jax.jit, static_argnames=_DET_STATIC)
def _slogdet(a, prec, unroll_steps, block, fast, return_inv):
    A, batch, n = _flat(a)
    prec = Field(a.dtype).check_prec(prec)
    diff = _slogdet_inv_diff if return_inv else _slogdet_diff
    return _unflat(diff(n, a.dtype, prec, unroll_steps, block, fast)(A), batch)


@functools.partial(jax.jit, static_argnames=_PF_STATIC)
def _slogpf(a, prec, skew_symmetrize, upd_warps, fast, return_inv):
    A, batch, n = _flat(a)
    prec = Field(a.dtype).check_prec(prec)
    if n % 2 == 1:
        out = jnp.zeros(batch, a.dtype), jnp.full(batch, -jnp.inf, _real(a))
        return out + (jnp.zeros(a.shape, a.dtype),) if return_inv else out
    if skew_symmetrize:
        A = (A - jnp.swapaxes(A, -1, -2)) * 0.5
    diff = _slogpf_inv_diff if return_inv else _slogpf_diff
    return _unflat(diff(n, a.dtype, prec, upd_warps, fast)(A), batch)


@functools.partial(jax.jit, static_argnames=_DET_STATIC)
def _det(a, prec, unroll_steps, block, fast, return_inv):
    A, batch, n = _flat(a)
    prec = Field(a.dtype).check_prec(prec)
    diff = _det_inv_diff if return_inv else _det_diff
    return _unflat(diff(n, a.dtype, prec, unroll_steps, block, fast)(A), batch)


@functools.partial(jax.jit, static_argnames=_PF_STATIC)
def _pf(a, prec, skew_symmetrize, upd_warps, fast, return_inv):
    A, batch, n = _flat(a)
    prec = Field(a.dtype).check_prec(prec)
    if n % 2 == 1:
        p = jnp.zeros(batch, a.dtype)
        return (p, jnp.zeros(a.shape, a.dtype)) if return_inv else p
    if skew_symmetrize:
        A = (A - jnp.swapaxes(A, -1, -2)) * 0.5
    diff = _pf_inv_diff if return_inv else _pf_diff
    return _unflat(diff(n, a.dtype, prec, upd_warps, fast)(A), batch)


def slogdet(a, *, prec=None, unroll_steps=None, block=None, return_inv=False):
    """Sign and log|det| of a batch of matrices ``a`` of shape (..., n, n). Returns
    (sign, logabsdet): sign has the dtype of ``a`` (exactly +-1 / 0 for real dtypes, a
    unit complex number for complex ones), logabsdet the corresponding real dtype --
    the conventions of ``jnp.linalg.slogdet``. return_inv=True returns
    (sign, logabsdet, inv) with inv = A^-1 of shape (..., n, n), zero for an exactly
    singular matrix. Value and inverse come from one factorisation (the pair costs
    about what a gradient does), the fastest one for the pair: up to n = 32 that is
    one kernel for every dtype, so there sign and logabsdet can differ from the
    plain call's in the last bits.

    float32, float64, complex64 and complex128 on a CUDA GPU run the Pallas kernels:
    for small n one kernel per call that holds each matrix in registers (value, and
    with return_inv or under differentiation the inverse, from one elimination) --
    up to n = 32 with return_inv, and for the value alone up to 32 for float32, 16
    for float64 / complex64, 8 for complex128 -- and blocked kernels for large n.
    In two ranges cuSOLVER's LU through jax.numpy is the faster forward and is used
    instead: for the 64-bit / complex dtypes from those limits up to n = 32-48
    (where one block of the blocked kernels is launch-bound), and at large n for
    the same dtypes: above 3072 for complex128, 4096-6144 for float64 / complex64
    depending on the GPU. That is the generic path
    other devices use, with the same singular-safe gradients; off a GPU it comes
    with a :class:`FermixFallbackWarning` for n > 32 (not below: for small matrices
    it is the implementation to use there). Other dtypes raise TypeError. float64 /
    complex128 need jax >= 0.9.2 (older Triton cannot compile float64 dots): with
    older jax they take the generic path too, with the warning. prec: the block-GEMM
    algorithm of the blocked kernels, "tf32x3" (tensor cores, fp32-level accuracy;
    the default for float32 / complex64) or "ieee" (exact fp32 FMA; the only choice,
    and the default, for float64 / complex128, whose updates run in IEEE fp64).
    block: outer LU block size 32 / 64 / 128 (default: the architecture table, 32
    for small n, 64 above a switch and 128 above n = 2048, each when it does not pad
    much more). unroll_steps: unroll the panel's column steps (default: the
    architecture table). n <= 2 uses the explicit formula; prec, block and
    unroll_steps only apply to the blocked kernels.

    Differentiable to any order: d logabsdet = Re tr(A^-1 dA); d sign = 0 for real
    dtypes and i Im(tr(A^-1 dA)) sign for complex ones. Exactly singular matrices (a
    zero pivot) get a zero gradient instead of inf/NaN; near-singular ones get the
    exact (large) gradient. With return_inv, d inv = -A^-1 dA A^-1. Higher
    derivatives are matrix products with the same inverse (no second factorisation).
    """
    a = _prep(a)
    block, return_inv = _check_block(block), bool(return_inv)
    fast = _lu_kernels(a, return_inv)
    return _slogdet(a, prec, unroll_steps, block, fast, return_inv)


def slogpf(a, *, prec=None, skew_symmetrize=True, upd_warps=None, return_inv=False):
    """Sign and log|pf| of a batch of skew-symmetric matrices (S^T = -S, also for complex
    dtypes; even n; odd n gives (0, -inf)). Dtypes, devices and ``prec`` as in
    :func:`slogdet`. return_inv=True returns (sign, logabspf, inv) with inv = S^-1
    (skew-symmetric, shape (..., n, n)) formed from the Parlett-Reid factors of the
    value and zero for an exactly singular S (always for odd n); as in
    :func:`slogdet` the pair is computed the fastest way for both, which up to
    n = 32 can change the last bits of the value against the plain call.

    The input is skew-symmetrised as (a - a^T)/2 unless ``skew_symmetrize=False`` (then
    it must be exactly skew-symmetric). n <= 4 uses the explicit formula; up to
    n = 32 one kernel per call holds each matrix in registers (the value, and with
    return_inv or under differentiation S^-1, from one Parlett-Reid run), blocked
    kernels above. upd_warps: warps of the blocked rank-2 update kernel (None: the
    architecture default).

    Differentiable to any order: d logabspf = Re tr(S^-1 dS) / 2 with S the
    skew-symmetrised input (gradient w.r.t. ``a`` is S^-T / 2, skew-symmetric);
    d sign = 0 (real) or i Im(tr(S^-1 dS) / 2) sign (complex). S^-1 is formed from the
    forward's own Parlett-Reid factors (no second factorisation). Exactly singular
    matrices get a zero gradient instead of inf/NaN. With return_inv,
    d inv = -S^-1 dS S^-1 (dS taken skew-symmetric).
    """
    a = _prep(a)
    return_inv = bool(return_inv)
    fast = _pf_kernels(a, return_inv)
    return _slogpf(a, prec, skew_symmetrize, upd_warps, fast, return_inv)


def det(a, *, prec=None, unroll_steps=None, block=None, return_inv=False):
    """Determinant of a batch of matrices (same dtypes, options and fallback as
    :func:`slogdet`). Overflows the 32-bit dtypes for large, badly scaled matrices --
    prefer slogdet then. return_inv=True returns (det, inv), inv = A^-1 as in
    :func:`slogdet` (zero for an exactly singular matrix).

    Differentiable with d det = tr(adj(A) dA): the adjugate is formed from one LU
    (det from the same pivots as A^-1, so a round-off-level pivot cancels exactly and
    numerically singular A get the adjugate to working precision, like
    jnp.linalg.det), finite and correct for exactly singular A of rank n-1 (rank-1
    gradient) and zero for rank <= n-2 (exact for up to two zero pivots). That needs
    an exact factorisation of singular inputs, which cuSOLVER's batched LU does not
    provide: where slogdet takes the generic cuSOLVER path (see there) det uses it
    for the forward and the regular gradient too, but reruns the gradient through
    the kernels for a batch containing an exact zero pivot (through a slow LU in
    jax.numpy for float64 / complex128 with jax < 0.9.2). With return_inv,
    d inv = -A^-1 dA A^-1 (det keeps its adjugate derivative). Higher derivatives
    exist too; they are formed with A^-1 (d adj = d det A^-1 - adj dA A^-1), so
    past n = 2 they are accurate for well-conditioned A and lose those terms for an
    exactly singular one (whose A^-1 is zero here).
    """
    a = _prep(a)
    block, return_inv = _check_block(block), bool(return_inv)
    fast = _det_mode(a, return_inv)
    return _det(a, prec, unroll_steps, block, fast, return_inv)


def pf(a, *, prec=None, skew_symmetrize=True, upd_warps=None, return_inv=False):
    """Pfaffian of a batch of skew-symmetric matrices (same options and fallback as
    :func:`slogpf`; odd n gives 0). return_inv=True returns (pf, inv), inv = S^-1 as
    in :func:`slogpf` (zero for an exactly singular S).

    Differentiable with d pf = sum(G dS), G = pf S^-T / 2 (the Pfaffian adjugate) formed
    from the forward's own Parlett-Reid factors with the smallest pivot isolated, so it
    is accurate to working precision for numerically singular S and finite for exactly
    singular S: rank n-2 gives the rank-2 adjugate, rank <= n-4 gives 0. Like pf itself
    the adjugate overflows the 32-bit dtypes for large, badly scaled matrices -- use
    :func:`slogpf` (whose gradient is S^-T / 2) there. With return_inv,
    d inv = -S^-1 dS S^-1 (pf keeps its adjugate derivative; one Parlett-Reid run
    serves both). Higher derivatives as for :func:`det`: formed with S^-1 past
    n = 4.
    """
    a = _prep(a)
    return_inv = bool(return_inv)
    fast = _pf_kernels(a, return_inv)
    return _pf(a, prec, skew_symmetrize, upd_warps, fast, return_inv)


__all__ = ["slogdet", "slogpf", "det", "pf", "FermixFallbackWarning"]
