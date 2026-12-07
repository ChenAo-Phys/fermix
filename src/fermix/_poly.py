"""Explicit polynomial det (n <= 2) and pf (even n <= 4), plus small guarded helpers.

Larger polynomials are not used: a cofactor expansion has no pivoting, so its
round-off is relative to the sum of its terms and not to the value. On matrices of
condition 1e5 (2026-12-06, every dtype alike in units of its precision) det at n = 3 /
4 and pf at n = 6 lost 1.5 / 2.5 / 1.5 digits in the median and 4 at the 99th
percentile against a pivoted factorisation (float32: errors above 1), while det at
n = 2 and pf at n = 4 -- one cancellation -- match it."""

import jax.numpy as jnp

# ======================================================= tiny n: explicit polynomials
DET_POLY_MAX = 2  # det by its explicit formula for n <= 2
PF_POLY_MAX = 4  # pf by the perfect-matching sum for n <= 4 (3 terms at n = 4)


def _det_poly(A):
    """det of (..., n, n) for n <= 2 as an explicit polynomial in the entries."""
    n = A.shape[-1]
    if n == 0:
        return jnp.ones(A.shape[:-2], A.dtype)
    if n == 1:
        return A[..., 0, 0]
    if n == 2:
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    raise ValueError(f"_det_poly: n={n} > {DET_POLY_MAX}")


def _pf_poly(S):
    """pf of skew-symmetric (..., n, n) for even n <= 4 from the strict upper triangle
    (perfect-matching sum)."""
    n = S.shape[-1]
    if n == 0:
        return jnp.ones(S.shape[:-2], S.dtype)
    s = lambda i, j: S[..., i, j]
    if n == 2:
        return s(0, 1)
    if n == 4:
        return s(0, 1) * s(2, 3) - s(0, 2) * s(1, 3) + s(0, 3) * s(1, 2)
    raise ValueError(f"_pf_poly: n={n} > {PF_POLY_MAX}")


def _sign_log(x):
    return jnp.sign(x), jnp.log(jnp.abs(x))


def _safe_recip(x):
    """1/x with 1/0 -> 0: the log-derivative of an exactly singular matrix is undefined,
    return a finite 0."""
    nz = x != 0
    return jnp.where(nz, 1.0 / jnp.where(nz, x, 1.0), 0.0)
