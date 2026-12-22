"""Compact correctness tests for fermix over its four dtypes (float32, float64,
complex64, complex128). On a CUDA GPU they exercise the Triton kernels; on any other
backend the very same tests cover the generic XLA fallback (which fermix selects
automatically, with a FermixFallbackWarning)."""

import functools
import math
import warnings
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from fermix import FermixFallbackWarning, det, pf, slogdet, slogpf

FUNCS = [slogdet, det, slogpf, pf]
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
IDS = ["f32", "f64", "c64", "c128"]
dtypes = pytest.mark.parametrize("dtype", DTYPES, ids=IDS)
complex_dtypes = pytest.mark.parametrize("dtype", DTYPES[2:], ids=IDS[2:])

rng = np.random.default_rng(0)
# a kernel launch (jax-triton's primitive) as it prints in a jaxpr
KERNEL_CALL = "triton_kernel_call["


def launches(program, name):
    """True if the traced program (its text) launches the Triton kernel ``name``."""
    return f"name={name}\n" in program


def kernels_available():
    """True where the Triton kernels can be launched (a usable jax-triton): the tests
    that fake the device as a GPU to check the dispatch of the kernels need it."""
    from fermix import _triton

    return _triton.triton_error() is None


# ------------------------------------------------------------ helpers
def is_complex(dtype):
    return np.issubdtype(dtype, np.complexfloating)


def ref64(x):
    """The same matrix in the 64-bit dtype of its class (float64 / complex128)."""
    x = np.asarray(x)
    return x.astype(np.complex128 if is_complex(x.dtype) else np.float64)


def randn(shape, dtype, gen=None):
    """Standard normal entries (real and imaginary parts for complex dtypes)."""
    gen = rng if gen is None else gen
    z = gen.standard_normal(shape)
    if is_complex(dtype):
        z = z + 1j * gen.standard_normal(shape)
    return z.astype(dtype)


def shifted(shape, dtype, shift, gen=None):
    """Well-conditioned batch: standard normal plus shift * I."""
    return (randn(shape, dtype, gen) + shift * np.eye(shape[-1])).astype(dtype)


def skew(A):
    return A - np.swapaxes(A, -1, -2)


def relerr(x, ref):
    return float(np.max(np.abs(x - ref)) / max(np.max(np.abs(ref)), 1e-30))


def tol(dtype, t32, t64):
    """A tolerance by precision class (np.finfo(complex64).bits == 32)."""
    return t32 if np.finfo(dtype).bits == 32 else t64


def log_tol(dtype, n=1):
    """|delta log| of a forward: fp32 LU round-off grows with n; the 64-bit dtypes run
    IEEE fp64 block updates."""
    return tol(dtype, 2e-3, 1e-10) * max(1.0, n / 64)


def rel_tol(dtype):
    """Relative error of gradients / values on well-conditioned inputs."""
    return tol(dtype, 1e-4, 1e-10)


def assert_sign(s, ref, dtype, atol):
    """Real dtypes: exactly the reference (+-1 / 0). Complex: zero where the reference
    is zero, otherwise a unit number (to round-off) within atol of the reference -- its
    phase carries the same LU round-off as logabs, so atol is the log tolerance."""
    s, ref = np.asarray(s), np.asarray(ref)
    if not is_complex(dtype):
        assert np.array_equal(s, ref)
        return
    assert np.max(np.abs(s - ref)) < atol
    nz = ref != 0
    assert np.all(s[~nz] == 0)
    assert np.all(np.abs(np.abs(s[nz]) - 1.0) < tol(dtype, 1e-5, 1e-12))


def grad_real_sum(f, x):
    """jax.grad of sum Re f(x). For the real-valued slogdet / slogpf logabs this is the
    plain gradient; for the complex-valued det / pf (holomorphic in the entries) JAX's
    convention makes it the holomorphic derivative, adj(A)^T for det -- the same array
    jax.grad(..., holomorphic=True) returns, without a dtype-dependent flag."""
    return np.asarray(jax.grad(lambda a: jnp.real(f(a)).sum())(x))


def pf_ref64(S):
    """Parlett-Reid with partial pivoting in float64 / complex128: pivot on the
    magnitude, the pivot d contributes d / |d| to the sign (exactly +-1 when real)."""
    A = np.array(ref64(S))
    n = A.shape[0]
    sign, log = 1.0, 0.0
    for k in range(0, n - 1, 2):
        kp = k + 1 + np.argmax(np.abs(A[k + 1 :, k]))
        if kp != k + 1:
            A[[k + 1, kp], :] = A[[kp, k + 1], :]
            A[:, [k + 1, kp]] = A[:, [kp, k + 1]]
            sign = -sign
        d = A[k, k + 1]
        if d == 0.0:
            return 0.0, -np.inf
        sign *= d / abs(d)
        log += math.log(abs(d))
        if k + 2 < n:
            tau = -A[k + 2 :, k] / d
            w = A[k + 2 :, k + 1]
            A[k + 2 :, k + 2 :] += np.outer(tau, w) - np.outer(w, tau)
    return sign, log


def pf64(S):
    s, l = pf_ref64(S)
    return s * math.exp(l) if np.isfinite(l) else 0.0


def adjT64(A):
    """d det / dA = adj(A)^T by cofactors (small n; no conjugation for complex A)."""
    n = A.shape[0]
    G = np.zeros((n, n), A.dtype)
    for i in range(n):
        for j in range(n):
            M = np.delete(np.delete(A, i, 0), j, 1)
            G[i, j] = (-1) ** (i + j) * np.linalg.det(M)
    return G


def pf_gradT64(S):
    """d pf / dS with the skew extension: G = (D - D^T)/2, D_ij = (-1)^(i+j+1) pf(S
    without rows/cols i, j)."""
    n = S.shape[0]
    D = np.zeros((n, n), S.dtype)
    for i in range(n):
        for j in range(i + 1, n):
            keep = [k for k in range(n) if k not in (i, j)]
            D[i, j] = (-1) ** (i + j + 1) * pf64(S[np.ix_(keep, keep)])
    return 0.5 * (D - D.T)


# ------------------------------------------------------------ forward
@pytest.mark.parametrize("n", [3, 8, 40, 96])
@dtypes
def test_slogdet_matches_numpy(n, dtype):
    A = randn((5, n, n), dtype)
    s, l = map(np.asarray, slogdet(jnp.asarray(A)))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - l64)) < log_tol(dtype, n)


@pytest.mark.parametrize("n", [4, 6, 34, 64])
@dtypes
def test_slogpf_matches_reference(n, dtype):
    S = skew(randn((5, n, n), dtype))
    s, l = map(np.asarray, slogpf(jnp.asarray(S)))
    ref = [pf_ref64(S[i]) for i in range(5)]
    assert_sign(s, [r[0] for r in ref], dtype, log_tol(dtype))
    assert np.max(np.abs(l - [r[1] for r in ref])) < log_tol(dtype)


@dtypes
def test_n192_forward_and_grad(dtype):
    """n = 192 reaches the paths the small cases skip: 64-blocks and the multi-tile
    trailing-GEMM loop on Hopper, 2-warp pf panels. The gradient goes through jax.vjp
    so that its primal -- the jvp rule's own LU -- is also checked bit-identical to the
    forward at this n, the one where a forward-only block switch would differ (64 vs
    32 on Hopper; see test_grad_primal_is_bit_identical_to_forward)."""
    n = 192
    A = randn((3, n, n), dtype)
    s, l = map(np.asarray, slogdet(jnp.asarray(A)))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - l64)) < log_tol(dtype, n)
    S = skew(randn((3, n, n), dtype))
    s, l = map(np.asarray, slogpf(jnp.asarray(S)))
    ref = [pf_ref64(S[i]) for i in range(3)]
    assert_sign(s, [r[0] for r in ref], dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - [r[1] for r in ref])) < log_tol(dtype, n)
    W = (randn((3, n, n), dtype) / np.sqrt(n) + 2 * np.eye(n)).astype(dtype)
    x = jnp.asarray(W)
    primal, vjp_fn = jax.vjp(slogdet, x)
    for direct, under_vjp in zip(slogdet(x), primal):
        assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
    (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
    ref_g = np.swapaxes(np.linalg.inv(ref64(W)), -1, -2)
    assert relerr(np.asarray(g), ref_g) < rel_tol(dtype)


@dtypes
def test_det_pf_values_batch_dims_and_odd_n(dtype):
    rt = rel_tol(dtype)
    A = randn((2, 3, 5, 5), dtype)
    d = np.asarray(det(jnp.asarray(A)))
    assert d.shape == (2, 3) and d.dtype == dtype
    assert np.allclose(d, np.linalg.det(ref64(A)), rtol=rt, atol=rt / 10)
    S = skew(randn((4, 12, 12), dtype))
    p = np.asarray(pf(jnp.asarray(S)))
    assert np.allclose(p, [pf64(S[i]) for i in range(4)], rtol=rt, atol=rt / 10)
    odd = jnp.zeros((3, 7, 7), dtype)
    assert np.all(np.asarray(pf(odd)) == 0)
    s, l = slogpf(odd)
    assert np.all(np.asarray(s) == 0) and np.all(np.isneginf(np.asarray(l)))


@dtypes
def test_output_dtypes(dtype):
    """sign / det / pf carry the input dtype and logabs the real dtype on every path:
    the explicit formulas (n = 2), the single-tile kernels or the generic path
    (n = 12), the blocked kernels (n = 36), odd n."""
    real = np.finfo(dtype).dtype
    for n in (2, 12, 36):
        A = jnp.asarray(randn((2, n, n), dtype))
        s, l = slogdet(A)
        assert s.dtype == dtype and l.dtype == real
        assert det(A).dtype == dtype
        s, l = slogpf(A)
        assert s.dtype == dtype and l.dtype == real
        assert pf(A).dtype == dtype
    odd = jnp.zeros((2, 7, 7), dtype)
    s, l = slogpf(odd)
    assert s.dtype == dtype and l.dtype == real
    assert pf(odd).dtype == dtype


@pytest.mark.parametrize("bad", [jnp.float16, jnp.bfloat16, jnp.int32])
def test_rejects_unsupported_dtype(bad):
    with pytest.raises(TypeError):
        slogdet(jnp.eye(4, dtype=bad))


def test_rejects_bad_shape_and_block():
    with pytest.raises(ValueError):
        slogdet(jnp.zeros((3, 4), jnp.float32))
    with pytest.raises(ValueError):
        slogdet(jnp.zeros((5,), jnp.float32))
    for block in (16, 48, 256):
        with pytest.raises(ValueError):
            slogdet(jnp.eye(40, dtype=jnp.float32), block=block)
        with pytest.raises(ValueError):
            det(jnp.eye(40, dtype=jnp.float32), block=block)


def test_public_kwargs_match_defaults():
    """The launch-parameter kwargs of the public API (block, unroll_steps, upd_warps)
    select other kernels for the same arithmetic class; each must return the same
    values as the default to round-off (float32 only: the kwargs pick kernels, not
    dtype-specific code)."""
    n = 72  # two 64-blocks / three 32-blocks, multi-chunk panels
    gen = np.random.default_rng(21)
    A = shifted((3, n, n), np.float32, 2, gen)
    x = jnp.asarray(A)
    xd = x / 3  # |det| within float32 range (log|det A| ~ 90 at this n)
    s0, l0 = map(np.asarray, slogdet(x))
    d0 = np.asarray(det(xd))
    assert np.all(np.isfinite(d0)) and np.all(d0 != 0)
    for block in (32, 64, 128):
        s, l = map(np.asarray, slogdet(x, block=block))
        assert np.array_equal(s, s0) and np.max(np.abs(l - l0)) < log_tol(np.float32, n)
        assert relerr(np.asarray(det(xd, block=block)), d0) < rel_tol(np.float32)
    for unroll in (True, False):
        s, l = map(np.asarray, slogdet(x, unroll_steps=unroll))
        assert np.array_equal(s, s0) and np.max(np.abs(l - l0)) < log_tol(np.float32, n)
    S = jnp.asarray(skew(randn((3, n, n), np.float32, gen)))
    Sd = S / 3
    s0, l0 = map(np.asarray, slogpf(S))
    p0 = np.asarray(pf(Sd))
    assert np.all(np.isfinite(p0)) and np.all(p0 != 0)
    for warps in (2, 8):
        s, l = map(np.asarray, slogpf(S, upd_warps=warps))
        assert np.array_equal(s, s0) and np.max(np.abs(l - l0)) < log_tol(np.float32, n)
        assert relerr(np.asarray(pf(Sd, upd_warps=warps)), p0) < rel_tol(np.float32)


@dtypes
def test_prec_option(dtype):
    """prec="ieee" is valid for every dtype; "tf32x3" (tensor-core fp32 block updates)
    only for the 32-bit ones -- the 64-bit dtypes run theirs in IEEE fp64."""
    n = 8
    A = randn((2, n, n), dtype)
    S = skew(A)
    s, l = map(np.asarray, slogdet(jnp.asarray(A), prec="ieee"))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype))
    assert np.max(np.abs(l - l64)) < log_tol(dtype)
    s, l = map(np.asarray, slogpf(jnp.asarray(S), prec="ieee"))
    ref = [pf_ref64(S[i]) for i in range(2)]
    assert_sign(s, [r[0] for r in ref], dtype, log_tol(dtype))
    assert np.max(np.abs(l - [r[1] for r in ref])) < log_tol(dtype)
    with pytest.raises(ValueError):
        det(jnp.asarray(A), prec="fast")
    if np.finfo(dtype).bits == 64:
        with pytest.raises(ValueError):
            slogdet(jnp.asarray(A), prec="tf32x3")
        with pytest.raises(ValueError):
            pf(jnp.asarray(S), prec="tf32x3")
    else:
        s, l = map(np.asarray, slogdet(jnp.asarray(A), prec="tf32x3"))
        assert_sign(s, s64, dtype, log_tol(dtype))
        assert np.max(np.abs(l - l64)) < log_tol(dtype)


# ------------------------------------------------------------ gradients, regular
@dtypes
def test_slogdet_grad_and_jvp(dtype):
    """Own generator (the shared rng's draw depends on which tests ran before), and
    the tangents compared on the scale of tr(A^-1 dA): its real part alone can be
    small next to the imaginary one (1.18 - 41.4i failed an absolute 1e-4 by 5e-4)."""
    n = 48
    rt = rel_tol(dtype)
    gen = np.random.default_rng(22)
    A = shifted((4, n, n), dtype, 3, gen)
    g = grad_real_sum(lambda a: slogdet(a)[1], jnp.asarray(A))
    inv = np.linalg.inv(ref64(A))
    assert relerr(g, np.swapaxes(inv, -1, -2)) < rt
    dA = randn(A.shape, dtype, gen)
    (s, _), (ds, dl) = jax.jvp(slogdet, (jnp.asarray(A),), (jnp.asarray(dA),))
    tr = np.einsum("bij,bji->b", inv, ref64(dA))
    scale = rt * np.abs(tr).max()
    assert np.allclose(np.asarray(dl), tr.real, rtol=rt, atol=scale)
    if is_complex(dtype):
        # the phase moves with Im tr(A^-1 dA): jnp.linalg.slogdet's convention
        ref_ds = 1j * tr.imag * np.asarray(s)
        assert np.allclose(np.asarray(ds), ref_ds, rtol=rt, atol=scale)
    else:
        assert np.all(np.asarray(ds) == 0)


@complex_dtypes
def test_complex_conventions_match_jnp_linalg(dtype):
    """Complex derivatives follow jnp.linalg: under jax.jvp the sign tangent is
    i Im(tr(A^-1 dA)) sign and the logabs tangent Re(tr(A^-1 dA)); jax.grad of a real
    loss w.r.t. the complex input is A^-T without conjugation; det's gradient is the
    holomorphic adj(A)^T. slogpf: the same with tr(S^-1 dS) / 2, S the skew-symmetrised
    input."""
    n = 16
    rt = rel_tol(dtype)
    A = shifted((3, n, n), dtype, 3)
    dA = randn(A.shape, dtype)
    x, dx = jnp.asarray(A), jnp.asarray(dA)
    (s, l), (ds, dl) = jax.jvp(slogdet, (x,), (dx,))
    (s_j, l_j), (ds_j, dl_j) = jax.jvp(jnp.linalg.slogdet, (x,), (dx,))
    assert ds.dtype == dtype and dl.dtype == np.finfo(dtype).dtype
    for ours, theirs in ((s, s_j), (l, l_j), (ds, ds_j), (dl, dl_j)):
        assert np.allclose(np.asarray(ours), np.asarray(theirs), rtol=rt, atol=rt)
    g = grad_real_sum(lambda a: slogdet(a)[1], x)
    assert relerr(g, grad_real_sum(lambda a: jnp.linalg.slogdet(a)[1], x)) < rt
    inv = np.linalg.inv(ref64(A))
    assert relerr(g, np.swapaxes(inv, -1, -2)) < rt
    assert relerr(grad_real_sum(det, x), grad_real_sum(jnp.linalg.det, x)) < rt
    S = 0.5 * skew(ref64(A))
    Sinv = np.linalg.inv(S)
    (s, _), (ds, dl) = jax.jvp(slogpf, (x,), (dx,))
    tr = 0.5 * np.einsum("bij,bji->b", Sinv, ref64(dA))
    assert np.allclose(np.asarray(dl), tr.real, rtol=rt, atol=rt)
    assert np.allclose(np.asarray(ds), 1j * tr.imag * np.asarray(s), rtol=rt, atol=rt)
    g = grad_real_sum(lambda a: slogpf(a)[1], x)
    assert relerr(g, 0.5 * np.swapaxes(Sinv, -1, -2)) < rt


@pytest.mark.parametrize("n", [32, 96])
@dtypes
def test_slogpf_grad(n, dtype):
    """n = 96 pads to N = 96, an odd multiple of 32: the skew R GEMM of the pf backward
    (64x64 tiles) then has edge tiles, which its mirrored stores must mask (a regression:
    they were asserted away, so every n with N % 64 == 32 above 64 failed to trace).
    Own generator (worst condition number 191): the shared rng's draw depends on which
    tests ran before (with -k f32 the float32 error here was 5e-4)."""
    Anon = randn((4, n, n), dtype, np.random.default_rng(25))
    g = grad_real_sum(lambda a: slogpf(a)[1], jnp.asarray(Anon))
    S = 0.5 * skew(ref64(Anon))
    assert relerr(g, 0.5 * np.swapaxes(np.linalg.inv(S), -1, -2)) < rel_tol(dtype)


@pytest.mark.parametrize("n", [16, 24, 40])
@dtypes
def test_grad_primal_is_bit_identical_to_forward(n, dtype):
    """slogdet's custom_jvp returns the (sign, logabs) of the gradient's own LU, so that
    LU has to use the same block size as the forward; the value seen under
    differentiation is then bit-identical to a plain call. n = 16 and 24 run the
    single-tile kernels on a GPU (the value-only kernel and the one with the inverse
    make the same pivots; 24 is the 32-row tile, where the two may run on different
    warps), n = 40 the blocked kernels or, for the wide dtypes, the generic (cuSOLVER)
    path; test_n192_forward_and_grad repeats the check at n = 192, where a forward-only
    block switch would differ (64 vs 32 on Hopper)."""
    gen = np.random.default_rng(11)  # not the shared rng: keeps the other tests' data
    A = shifted((3, n, n), dtype, 3, gen)
    dA = jnp.asarray(randn(A.shape, dtype, gen))
    for f, a in ((slogdet, A), (slogpf, skew(A))):
        x = jnp.asarray(a)
        primal, _ = jax.jvp(f, (x,), (dA,))
        for direct, under_jvp in zip(jax.tree.leaves(f(x)), jax.tree.leaves(primal)):
            assert np.array_equal(np.asarray(direct), np.asarray(under_jvp))


@pytest.mark.parametrize("n", [2, 4, 6])
@dtypes
def test_tiny_n_grad_primal_is_bit_identical_to_forward(n, dtype):
    """The same for the explicit formulas (det n <= 2, pf n <= 4): det / pf return the
    polynomial itself, exactly what their jvp rule returns (sign * exp(log|poly|) used
    to differ by 1-2 ulp), and just past them, on the smallest single tile (det and
    its adjugate kernel at n = 4, 6; pf at n = 6)."""
    gen = np.random.default_rng(12)
    A = randn((3, n, n), dtype, gen)
    dA = jnp.asarray(randn(A.shape, dtype, gen))
    for f, a in ((slogdet, A), (det, A), (slogpf, skew(A)), (pf, skew(A))):
        x = jnp.asarray(a)
        primal, _ = jax.jvp(f, (x,), (dA,))
        for direct, under_jvp in zip(jax.tree.leaves(f(x)), jax.tree.leaves(primal)):
            assert np.array_equal(np.asarray(direct), np.asarray(under_jvp))


@dtypes
def test_generic_branch_grad_primal_matches_forward(dtype):
    """A committed CPU array inside a traced call is lowered to the generic path while
    the call was traced as "fast": there the gradient's LU parts carry the blocked
    kernels' padded size N > n (n = 52: assembled at N = 64). The padding is an exact
    identity embedding of the unpadded factorisation, so it must not move the value
    the jvp returns. n = 12: the generic branch of the single-tile kernels (no
    padding, and no warning for a direct call at that size)."""
    cpu = jax.devices("cpu")[0]
    gen = np.random.default_rng(13)
    for n in (12, 52):
        A = shifted((3, n, n), dtype, 2, gen)
        dA = jax.device_put(jnp.asarray(randn(A.shape, dtype, gen)), cpu)
        for f, a in ((slogdet, A), (slogpf, skew(A))):
            x = jax.device_put(jnp.asarray(a), cpu)
            primal, _ = jax.jvp(f, (x,), (dA,))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                direct = f(x)
            warned = any(issubclass(w.category, FermixFallbackWarning) for w in caught)
            assert warned == (n > 32)
            for d, pr in zip(jax.tree.leaves(direct), jax.tree.leaves(primal)):
                assert np.array_equal(np.asarray(d), np.asarray(pr))


@dtypes
def test_det_pf_grad_regular(dtype):
    n = 12
    A = shifted((3, n, n), dtype, 2)
    g = grad_real_sum(det, jnp.asarray(A))
    ref = np.stack([np.linalg.det(a) * np.linalg.inv(a).T for a in ref64(A)])
    assert relerr(g, ref) < rel_tol(dtype)
    S = skew(randn((3, n, n), dtype))
    g = grad_real_sum(lambda a: pf(a, skew_symmetrize=False), jnp.asarray(S))
    ref = np.stack([0.5 * pf64(s) * np.linalg.inv(s).T for s in ref64(S)])
    assert relerr(g, ref) < rel_tol(dtype)


# ------------------------------------------------------------ gradients, singular
@dtypes
def test_slogdet_slogpf_singular_grad_is_zero_and_finite(dtype):
    n = 40
    A = randn((3, n, n), dtype)
    A[0, :, 5] = 0.0  # zero column -> exact zero pivot
    A[1] = 0.0
    g = grad_real_sum(lambda a: slogdet(a)[1], jnp.asarray(A))
    assert np.all(np.isfinite(g)) and np.all(g[:2] == 0)
    assert relerr(g[2], np.linalg.inv(ref64(A[2])).T) < rel_tol(dtype)
    S = skew(randn((3, n, n), dtype))
    S[0, 7, :] = 0.0
    S[0, :, 7] = 0.0
    loss = lambda a: slogpf(a, skew_symmetrize=False)[1]
    g = grad_real_sum(loss, jnp.asarray(S))
    assert np.all(np.isfinite(g)) and np.all(g[0] == 0)


@pytest.mark.parametrize("n", [3, 8, 40])
@dtypes
def test_det_grad_singular(n, dtype):
    """Zero column (zero pivot in the middle), zero row (zero pivot at the end), zero
    matrix, two zero columns (rank n-2), zero column 0 plus zero row 1 (rank n-1 with
    two zero pivots), and a regular member, vs 64-bit cofactors."""
    B = 6
    A = shifted((B, n, n), dtype, 2)
    A[0, :, 1] = 0.0
    A[1, 2 % n] = 0.0
    A[2] = 0.0
    A[3, :, 0] = 0.0
    A[3, :, 1] = 0.0
    A[4, :, 0] = 0.0
    A[4, 1] = 0.0
    g = grad_real_sum(det, jnp.asarray(A))
    assert np.all(np.isfinite(g))
    ref = np.stack([adjT64(a) for a in ref64(A)])
    scale = max(np.abs(ref).max(), 1e-30)
    assert np.max(np.abs(g - ref)) < rel_tol(dtype) * scale
    assert np.all(g[2] == 0) and np.all(g[3] == 0)
    for k in (0, 1, 4):  # rank n-1 members: nonzero, correct gradients
        assert np.abs(ref[k]).max() > 0 and relerr(g[k], ref[k]) < rel_tol(dtype)


def rank_deficient(shape, dtype, gen=None):
    """Numerically singular batch: the last row is a random combination of the others,
    formed in 64-bit and rounded to ``dtype`` (rank n-1 up to round-off, so the LU's
    last pivot is round-off noise but the adjugate is a well-conditioned polynomial)."""
    gen = rng if gen is None else gen
    A = randn(shape, np.complex128 if is_complex(dtype) else np.float64, gen)
    c = randn(shape[:-2] + (shape[-1] - 1,), A.dtype, gen)
    A[..., -1, :] = np.einsum("...i,...ij->...j", c, A[..., :-1, :])
    return A.astype(dtype)


@pytest.mark.parametrize("n", [8, 24, 40])
@dtypes
def test_det_grad_near_singular(n, dtype):
    """Numerically rank n-1 inputs (a round-off pivot, no singular branch): d det/dA
    must still be the adjugate to working precision -- det and A^-1 have to come from
    the same pivots, or their O(1)-relative round-off in the tiny pivot does not cancel
    (the forward's det times the packed LU's inverse was 20 %..30x off)."""
    A = rank_deficient((4, n, n), dtype)
    g = grad_real_sum(det, jnp.asarray(A))
    ref = np.stack([adjT64(a) for a in ref64(A)])
    for k in range(len(A)):
        assert relerr(g[k], ref[k]) < tol(dtype, 1e-4, 1e-9)


@pytest.mark.parametrize("n", [4, 8, 14, 36])
@dtypes
def test_pf_grad_singular(n, dtype):
    """Zero row/column (rank n-2), zero matrix, two zero rows/columns (still rank n-2:
    the gradient is the pfaffian of the complementary minor at their crossing, and the
    factorisation may show two exact zero pivots), plus a regular member, vs 64-bit
    minor pfaffians."""
    B = 4
    S = skew(randn((B, n, n), dtype))
    S[0, 3 % n, :] = 0.0
    S[0, :, 3 % n] = 0.0
    S[1] = 0.0
    S[2, 1, :] = 0.0
    S[2, :, 1] = 0.0
    S[2, 3 % n, :] = 0.0
    S[2, :, 3 % n] = 0.0
    g = grad_real_sum(lambda a: pf(a, skew_symmetrize=False), jnp.asarray(S))
    assert np.all(np.isfinite(g))
    ref = np.stack([pf_gradT64(s) for s in ref64(S)])
    scale = max(np.abs(ref).max(), 1e-30)
    assert np.max(np.abs(g - ref)) < rel_tol(dtype) * scale
    assert np.all(g[1] == 0) and np.abs(ref[0]).max() > 0
    if n > 4:  # n = 4 with rows 1 and 3 zeroed has pf' = 0 everywhere but (1, 3)
        assert np.abs(ref[2]).max() > 0


def skew_rank_deficient(shape, dtype, gen=None):
    """Numerically rank n-2 skew batch: X J X^T with X of n-2 columns, rounded to
    ``dtype`` (its two smallest Parlett-Reid pivots are round-off noise)."""
    gen = rng if gen is None else gen
    n = shape[-1]
    X = randn(
        shape[:-1] + (n - 2,), np.complex128 if is_complex(dtype) else np.float64, gen
    )
    J = np.kron(np.eye((n - 2) // 2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    S = (X @ J @ np.swapaxes(X, -1, -2)).astype(dtype)
    return S - np.swapaxes(S, -1, -2)


@pytest.mark.parametrize("n", [8, 24, 36])
@dtypes
def test_pf_grad_near_singular(n, dtype):
    """Numerically rank n-2 inputs: d pf/dS must be the Pfaffian adjugate to working
    precision. The LU-based pf * S^-T was O(1) wrong here (the LU's backward error is
    not skew); the gradient is now formed from the forward's own Parlett-Reid factors
    with the smallest pivot isolated (see _pfinv)."""
    S = skew_rank_deficient((4, n, n), dtype)
    g = grad_real_sum(lambda a: pf(a, skew_symmetrize=False), jnp.asarray(S))
    ref = np.stack([pf_gradT64(s) for s in ref64(S)])
    for k in range(len(S)):
        assert relerr(g[k], ref[k]) < tol(dtype, 1e-4, 1e-9)


# ------------------------------------------------------------ return_inv
def assert_same(u, v, dtype, exact):
    """Bit-for-bit, or (exact=False: the explicit polynomials, n <= 4) to an ulp: XLA's
    CPU backend rounds log|p| of a complex p differently per program (fusion), the plain
    calls' own gradient primal included."""
    u, v = np.asarray(u), np.asarray(v)
    if exact:
        assert np.array_equal(u, v)
    else:
        e = tol(dtype, 1e-6, 1e-14)
        assert np.allclose(u, v, rtol=e, atol=e)


def same_path(plain, n, dtype):
    """Whether f(return_inv=True) and the plain f factorise alike on this backend, so
    that their values agree bit-for-bit: always off a CUDA GPU and past n = 32. Up to
    there the single-tile kernels have a limit -- and for the Pfaffian a tile
    orientation -- of their own for value with inverse, which is that call's forward
    (slogdet / det of the wide dtypes run cuSOLVER's LU from 17 or 9 rows for the
    value alone, the tile up to 32 with the inverse)."""
    if jax.default_backend() != "gpu" or n > 32:
        return True
    from fermix import _common
    from fermix._tile import _tile

    t = _common._tune(IDS[DTYPES.index(dtype)])
    if plain in (slogdet, det):
        return (n <= t.lu_tile_max_n) == (n <= t.lu_tile_inv_max_n)
    if (n <= t.pf_tile_max_n) != (n <= t.pf_tile_inv_max_n):
        return False
    N = _tile(n)
    return n > t.pf_tile_max_n or (N >= t.pf_tile_tr_min) == (N >= t.pf_tile_inv_tr_min)


def unit_det(A):
    """Each matrix scaled to |det| = 1 (|pf| = 1 when skew): det / pf and their
    derivatives stay inside the float32 range at any n."""
    logabs = np.linalg.slogdet(ref64(A))[1]
    return (A * np.exp(-logabs / A.shape[-1])[..., None, None]).astype(A.dtype)


def inv_cases(A, S):
    """(f with return_inv=True, the plain f, input) for the four functions; slogpf / pf
    skew-symmetrise their (already skew) input, which leaves it unchanged."""
    with_inv = lambda f: lambda a: f(a, return_inv=True)
    return [
        (with_inv(f), f, x) for f, x in ((slogdet, A), (det, A), (slogpf, S), (pf, S))
    ]


@pytest.mark.parametrize("n", [2, 4, 6, 12, 24, 40, 96])
@dtypes
def test_return_inv_values(n, dtype):
    """return_inv=True appends the inverse (A^-1, or S^-1 of the skew-symmetrised input)
    to the plain call's outputs. Value and inverse come from one factorisation, the
    fastest for the pair: where that is the plain call's too (same_path) the values
    are the plain call's bit-for-bit past the polynomials and the inverse is the one
    the gradients are formed from (the transposed slogdet gradient, -2x the slogpf
    gradient), to round-off of the program's XLA ops; elsewhere both agree as two
    factorisations do. n = 2: polynomials; 4: the pf polynomial; 4, 6, 12, 24: the
    single-tile kernels on a GPU (the generic LU / Parlett-Reid elsewhere) -- with
    return_inv for every dtype, while the plain slogdet / det of the wide dtypes
    run cuSOLVER's LU at 12 or 24, and the plain float32 / complex64 Pfaffian
    holds its 16-row tile the other way round; 40: the blocked kernels (the generic
    LU for the wide dtypes); 96: the blocked kernels."""
    gen = np.random.default_rng(31)
    A = unit_det(shifted((3, n, n), dtype, 3, gen))
    S = unit_det(skew(randn((3, n, n), dtype, gen)))
    x, y = jnp.asarray(A), jnp.asarray(S)
    refs = [np.linalg.inv(ref64(A))] * 2 + [np.linalg.inv(ref64(S))] * 2
    for (f, plain, a), ref in zip(inv_cases(x, y), refs):
        out = f(a)
        assert out[-1].shape == a.shape and out[-1].dtype == dtype
        assert relerr(np.asarray(out[-1]), ref) < rel_tol(dtype)
        for u, v in zip(out[:-1], jax.tree.leaves(plain(a))):
            if same_path(plain, n, dtype):
                assert_same(u, v, dtype, n > 4)
            else:
                rt = rel_tol(dtype)
                assert np.allclose(np.asarray(u), np.asarray(v), rtol=rt, atol=rt)
    close = lambda f: (
        tol(dtype, 1e-6, 1e-14) if same_path(f, n, dtype) else rel_tol(dtype)
    )
    g = grad_real_sum(lambda a: slogdet(a)[1], x)
    inv = np.asarray(slogdet(x, return_inv=True)[2])
    assert relerr(inv, np.swapaxes(g, -1, -2)) < close(slogdet)
    g = grad_real_sum(lambda a: slogpf(a, skew_symmetrize=False)[1], y)
    inv = np.asarray(slogpf(y, skew_symmetrize=False, return_inv=True)[2])
    assert relerr(inv, -2 * g) < close(slogpf)


@pytest.mark.parametrize("n", [2, 4, 12, 96])
@dtypes
def test_return_inv_derivatives(n, dtype):
    """Under jax.jvp the primal is the forward bit-for-bit (past the polynomials), the
    inverse moves with -A^-1 dA A^-1 (slogpf / pf: dS skew) and the other outputs as in
    the plain call (det / pf keep the adjugate derivative); jax.grad through the
    inverse; second derivatives of logabs (the slog jvp rules are written in their own
    outputs): -Re tr((A^-1 dA)^2), half that for the Pfaffian."""
    gen = np.random.default_rng(32)
    rt = rel_tol(dtype)
    A = unit_det(shifted((3, n, n), dtype, 3, gen))
    S = unit_det(skew(randn((3, n, n), dtype, gen)))
    dA, dS = randn(A.shape, dtype, gen), skew(randn(A.shape, dtype, gen))
    x, y = jnp.asarray(A), jnp.asarray(S)
    inv64, sinv64 = np.linalg.inv(ref64(A)), np.linalg.inv(ref64(S))
    tangents = [(dA, inv64)] * 2 + [(dS, sinv64)] * 2
    W = randn((n, n), dtype, gen)  # a loss sum(W * inv): sum(S^-1) is 0 for skew S
    for (f, plain, a), (da, inv) in zip(inv_cases(x, y), tangents):
        dx = jnp.asarray(da)
        primal, tangent = jax.jvp(f, (a,), (dx,))
        for u, v in zip(f(a), primal):
            assert_same(u, v, dtype, n > 4)
        _, t_plain = jax.jvp(plain, (a,), (dx,))
        for u, v in zip(tangent[:-1], jax.tree.leaves(t_plain)):
            assert relerr(np.asarray(u), np.asarray(v)) < rt
        assert relerr(np.asarray(tangent[-1]), -inv @ ref64(da) @ inv) < rt
        g = grad_real_sum(lambda b: W * f(b)[-1], a)
        invT = np.swapaxes(inv, -1, -2)
        ref = -invT @ W @ invT
        if plain in (slogpf, pf):  # a function of the skew part of its input
            ref = 0.5 * (ref - np.swapaxes(ref, -1, -2))
        # two inverses deep: the round-off grows with the condition number (1600 at
        # n = 96; float32 on the generic path there: 0.8e-4 with jax 0.12.1, 1.2e-4
        # with jax 0.12.2 on aarch64)
        assert relerr(g, ref) < rt * max(1.0, n / 32)
    second = [
        (lambda b: slogdet(b, return_inv=True)[1], x, dA, inv64, 1.0),
        (lambda b: slogpf(b, return_inv=True)[1], y, dS, sinv64, 0.5),
    ]
    for logabs, a, da, inv, c in second:
        dx = jnp.asarray(da)
        d2 = jax.jvp(lambda b: jax.jvp(logabs, (b,), (dx,))[1], (a,), (dx,))[1]
        X = inv @ ref64(da)
        ref = -c * np.einsum("bij,bji->b", X, X).real
        assert np.allclose(np.asarray(d2), ref, rtol=rt, atol=rt * np.abs(ref).max())


@pytest.mark.parametrize("n", [4, 24, 40, 96])
@dtypes
def test_return_inv_singular_and_odd_n(n, dtype):
    """The inverse of an exactly singular member is zero on every path, with finite
    derivatives, and the other members' are unaffected; det / pf keep the plain call's
    adjugate gradient there, to round-off where the two factorise differently (pf:
    rank n-2 with one or two exact zero pivots, the latter its lifted branch). Odd n: (0, -inf, 0) / (0, 0); batch dimensions are kept.
    """
    gen = np.random.default_rng(33)
    A = unit_det(shifted((3, n, n), dtype, 3, gen))
    A[0, :, 1] = 0.0  # rank n-1
    A[1] = 0.0
    S = unit_det(skew(randn((4, n, n), dtype, gen)))
    S[0, 2, :] = 0.0  # rank n-2
    S[0, :, 2] = 0.0
    S[1] = 0.0
    S[2, 0, :] = 0.0  # two zero rows / columns: still rank n-2
    S[2, :, 0] = 0.0
    S[2, 3, :] = 0.0
    S[2, :, 3] = 0.0
    x, y = jnp.asarray(A), jnp.asarray(S)
    refs = [np.linalg.inv(ref64(A[2]))] * 2 + [np.linalg.inv(ref64(S[3]))] * 2
    for (f, plain, a), ref in zip(inv_cases(x, y), refs):
        inv = np.asarray(f(a)[-1])
        assert np.all(inv[:-1] == 0) and relerr(inv[-1], ref) < rel_tol(dtype)
        g = grad_real_sum(lambda b: f(b)[-1], a)
        assert np.all(np.isfinite(g)) and np.all(g[:-1] == 0)
        if plain in (det, pf):
            g = grad_real_sum(lambda b: f(b)[0], a)
            g0 = grad_real_sum(plain, a)
            same = same_path(plain, n, dtype)
            close = tol(dtype, 1e-6, 1e-14) if same else rel_tol(dtype)
            assert np.all(np.isfinite(g)) and relerr(g, g0) < close
    s, l, inv = slogpf(jnp.zeros((2, 3, 7, 7), dtype), return_inv=True)
    assert s.shape == l.shape == (2, 3) and inv.shape == (2, 3, 7, 7)
    assert np.all(np.isneginf(np.asarray(l))) and np.all(np.asarray(inv) == 0)
    p, inv = pf(jnp.ones((2, 7, 7), dtype), return_inv=True)
    assert np.all(np.asarray(p) == 0) and inv.shape == (2, 7, 7)
    s, l, inv = slogdet(jnp.asarray(randn((2, 3, n, n), dtype, gen)), return_inv=True)
    assert s.shape == l.shape == (2, 3) and inv.shape == (2, 3, n, n)


# ------------------------------------------------------------ higher derivatives
@pytest.mark.parametrize("n", [24, 96])
@dtypes
def test_nonfinite_member_leaves_the_others_alone(n, dtype):
    """Every matrix of a batch is a kernel program of its own: a member with a NaN or
    an inf must not change another member's value, gradient or inverse by one bit,
    and nothing may fault -- the pivot search of a panel ends in a permutation
    whatever the data (a NaN counts as the largest candidate), because the row maps
    it writes are addresses for the kernels after it: a NaN that hands back a row
    already used leaves a map with entries never written and stores past the
    member's rows (an illegal memory access in the gradient of a blocked slogpf,
    found 2026-12-21). n = 24: the single-tile kernels, n = 96: the blocked ones."""
    gen = np.random.default_rng(23)
    keep = [0, 2, 3, 5]
    for f, make in ((slogdet, lambda a: a), (slogpf, skew)):
        A = make(randn((6, n, n), dtype, gen))
        bad = A.copy()
        bad[1, 0, 1] = bad[1, 1, 0] = np.nan
        bad[4, 2, 0], bad[4, 0, 2] = np.inf, -np.inf
        loss = lambda a: jnp.real(f(a)[1]).sum()
        for call in (f, lambda a: f(a, return_inv=True), jax.grad(loss)):
            call = jax.jit(call)
            clean = jax.tree.leaves(call(jnp.asarray(A)))
            dirty = jax.tree.leaves(call(jnp.asarray(bad)))
            for u, v in zip(clean, dirty):
                assert np.array_equal(np.asarray(u)[keep], np.asarray(v)[keep])


@pytest.mark.parametrize("n", [2, 4, 8, 40])
@dtypes
def test_second_derivatives(n, dtype):
    """Every function can be differentiated twice on every path: no jvp rule runs a
    kernel (a kernel call has no JVP: jax-triton's primitive raises on it), each takes
    the inverse or the adjugate from a custom_jvp function whose own rule is written
    in its outputs. Second directional derivatives against the closed forms in 64-bit,
    with X = A^-1 dA, t1 = tr X, t2 = tr X^2 and c = 1 (det) or 1/2 (pf):
    logabs -c Re t2; the complex sign (-i c Im t2 - (c Im t1)^2) sign; det and pf
    value ((c t1)^2 - c t2); the inverse 2 X X A^-1. n = 2: polynomials (the slog
    rules there too go through their inverse: jax up to 0.7 has no derivative of a
    complex sign); 4: the pf polynomial; 4, 8: the single-tile kernels on a GPU; 40:
    the blocked kernels, and on a GPU cuSOLVER for slogdet / det of the wide dtypes."""
    gen = np.random.default_rng(51)
    rt = 10 * rel_tol(dtype)
    A = unit_det(shifted((3, n, n), dtype, 3, gen))
    S = unit_det(skew(randn((3, n, n), dtype, gen)))
    dA, dS = randn(A.shape, dtype, gen), skew(randn(A.shape, dtype, gen))

    def second(f, a, da):
        first = lambda b: jax.jvp(f, (b,), (da,))[1]
        return [np.asarray(t) for t in jax.tree.leaves(jax.jvp(first, (a,), (da,))[1])]

    def close(x, ref):
        ref = np.asarray(ref)
        return np.max(np.abs(x - ref)) < rt * max(np.abs(ref).max(), 1.0)

    cases = zip(inv_cases(A, S), (dA, dA, dS, dS), (1.0, 1.0, 0.5, 0.5))
    for (f, plain, a), da, c in cases:
        M = ref64(a)
        inv = np.linalg.inv(M)
        X = inv @ ref64(da)
        t1, t2 = np.einsum("bii->b", X), np.einsum("bij,bji->b", X, X)
        if plain in (slogdet, slogpf):
            sign = np.asarray(plain(jnp.asarray(a))[0])
            refs = [(-1j * c * t2.imag - (c * t1.imag) ** 2) * sign, -c * t2.real]
            if not is_complex(dtype):
                refs[0] = np.zeros(len(a))
        else:
            val = np.linalg.det(M) if plain is det else [pf64(m) for m in M]
            refs = [np.asarray(val) * ((c * t1) ** 2 - c * t2)]
        x, dx = jnp.asarray(a), jnp.asarray(da)
        for got, ref in zip(second(plain, x, dx), refs):
            assert close(got, ref)
        *values, d2inv = second(f, x, dx)
        for got, ref in zip(values, refs):
            assert close(got, ref)
        assert close(d2inv, 2 * X @ X @ inv)


# ------------------------------------------------------------ small n
@pytest.mark.parametrize("n", [5, 16, 18, 32])
@dtypes
def test_single_tile_sizes(n, dtype):
    """Up to n = 32 a CUDA GPU holds each matrix in one register tile of 8, 16 or 32
    rows (other devices: the generic path, which the same checks cover; slogdet / det
    of the wide dtypes leave the tile for cuSOLVER's LU above 16 or 8 rows): 5 (pf: 6)
    rows of an 8-row tile, a full 16-row one, 18 of 32 and a full 32-row tile. Value
    and inverse, the adjugate gradients of det / pf, and a singular member each (a
    zero column; a zero row and column), whose det / pf gradient is exact."""
    gen = np.random.default_rng(52)
    rt = rel_tol(dtype)
    m = n + n % 2
    A = unit_det(shifted((3, n, n), dtype, 3, gen))
    S = unit_det(skew(randn((3, m, m), dtype, gen)))
    x, y = jnp.asarray(A), jnp.asarray(S)
    s, l, inv = map(np.asarray, slogdet(x, return_inv=True))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype))
    assert np.max(np.abs(l - l64)) < log_tol(dtype)
    assert relerr(inv, np.linalg.inv(ref64(A))) < rt
    s, l, inv = map(np.asarray, slogpf(y, return_inv=True))
    ref = [pf_ref64(S[i]) for i in range(3)]
    assert_sign(s, [r[0] for r in ref], dtype, log_tol(dtype))
    assert np.max(np.abs(l - [r[1] for r in ref])) < log_tol(dtype)
    assert relerr(inv, np.linalg.inv(ref64(S))) < rt
    A[0, :, n // 2] = 0.0
    S[0, m // 2, :] = 0.0
    S[0, :, m // 2] = 0.0
    g = grad_real_sum(det, jnp.asarray(A))
    ref = np.stack([np.linalg.det(a) * np.linalg.inv(a).T for a in ref64(A[1:])])
    assert relerr(g[1:], ref) < rt
    if n <= 18:  # cofactors of the singular member
        ref0 = adjT64(ref64(A[0]))
        assert np.max(np.abs(g[0] - ref0)) < rt * np.abs(ref0).max()
    g = grad_real_sum(lambda a: pf(a, skew_symmetrize=False), jnp.asarray(S))
    ref = np.stack([0.5 * pf64(z) * np.linalg.inv(z).T for z in ref64(S[1:])])
    assert relerr(g[1:], ref) < rt
    if n <= 18:
        ref0 = pf_gradT64(ref64(S[0]))
        assert np.max(np.abs(g[0] - ref0)) < rt * np.abs(ref0).max()


def test_small_n_is_one_kernel(monkeypatch):
    """Up to n = 32 a call launches one kernel: the forward, return_inv=True and a
    gradient alike (the blocked kernels need 4 to 10 for one block, pad every pf input
    to 32 rows, and slogdet / det ran cuSOLVER's LU plus triangular solves there).
    return_inv=True has the tile's range to itself: value with inverse is one kernel
    up to 32 rows for every dtype, also where the plain slogdet / det of the wide
    dtypes leave the tile for cuSOLVER's LU (the faster way to the value alone).
    Counted in the traced program, with the device faked as a GPU."""
    from fermix import _common, api

    if not kernels_available():
        pytest.skip("needs jax-triton")
    monkeypatch.setattr(api, "_platforms", lambda a: {"gpu"})
    count = lambda f, x: str(jax.make_jaxpr(f)(x)).count(KERNEL_CALL)
    for dtype, kind in ((np.float32, "f32"), (np.complex64, "c64")):
        t = _common.TUNES[_common._arch()][kind]
        for n in (6, 16, 32):
            x = jnp.asarray(randn((2, n, n), dtype))
            lu = (t.lu_tile_max_n, t.lu_tile_inv_max_n)
            pfl = (t.pf_tile_max_n, t.pf_tile_inv_max_n)
            for f, (plain_max, inv_max) in zip(FUNCS, (lu, lu, pfl, pfl)):
                loss = lambda a: jnp.real(jax.tree.leaves(f(a))[-1]).sum()
                assert inv_max == 32
                assert count(lambda a: f(a, return_inv=True), x) == 1
                if n <= plain_max:
                    assert count(f, x) == 1
                    assert count(jax.grad(loss), x) == 1
                else:  # the plain forward is cuSOLVER's LU: no kernel
                    assert count(f, x) == 0


@dtypes
def test_small_n_is_accurate_when_ill_conditioned(dtype):
    """det at n = 3, 4 and pf at n = 6 on matrices of condition 1e5 (singular values
    log-uniform down to 1e-5): value and inverse come from a pivoted factorisation
    and keep its accuracy. They used to be explicit polynomials, whose round-off is
    relative to the sum of their terms: 15 to 100 times these errors in the median,
    for every dtype in units of its precision, and above 1 at the 99th percentile in
    float32."""
    gen = np.random.default_rng(61)
    B, cond = 200, 1e5
    wide = np.complex128 if is_complex(dtype) else np.float64
    limit = tol(dtype, 2e-3, 5e-12)

    def orth(n):
        return np.linalg.qr(randn((B, n, n), wide, gen))[0]

    def spectrum(k):
        sv = np.exp(-np.log(cond) * gen.random((B, k)))
        sv[:, 0], sv[:, -1] = 1.0, 1.0 / cond
        return sv

    def errors(val, inv, M):
        ref, ref_inv = np.linalg.det(M), np.linalg.inv(M)
        e_val = np.abs(val - ref) / np.abs(ref)
        scale = np.abs(ref_inv).max(axis=(1, 2))
        return np.median(e_val), np.median(
            np.abs(inv - ref_inv).max(axis=(1, 2)) / scale
        )

    for n in (3, 4):
        U, V = orth(n), orth(n)
        A = (U * spectrum(n)[:, None, :]) @ np.swapaxes(V.conj(), -1, -2)
        A = A.astype(dtype)
        d, inv = map(np.asarray, det(jnp.asarray(A), return_inv=True))
        assert max(errors(d, inv, ref64(A))) < limit
    n = 6
    Q = orth(n)
    D = np.zeros((B, n, n))
    sv = spectrum(n // 2)
    D[:, 0::2, 1::2] = sv[:, :, None] * np.eye(n // 2)
    D = D - np.swapaxes(D, -1, -2)
    S = (Q @ D @ np.swapaxes(Q, -1, -2)).astype(dtype)
    S = 0.5 * skew(S)
    p, inv = map(np.asarray, pf(jnp.asarray(S), skew_symmetrize=False, return_inv=True))
    M = ref64(S)
    # pf^2 = det: compare with the 64-bit Pfaffian itself
    ref = np.array([pf64(z) for z in M])
    e_val = np.median(np.abs(p - ref) / np.abs(ref))
    ref_inv = np.linalg.inv(M)
    scale = np.abs(ref_inv).max(axis=(1, 2))
    e_inv = np.median(np.abs(inv - ref_inv).max(axis=(1, 2)) / scale)
    assert max(e_val, e_inv) < limit


# ------------------------------------------------------------ generic fallback (CPU)
@dtypes
def test_cpu_fallback_warns_and_matches(dtype):
    """Off a GPU the generic path runs, with a FermixFallbackWarning above n = 32 (the
    size up to which the generic path is the implementation to use there, see
    test_small_n_does_not_warn)."""
    cpu = jax.devices("cpu")[0]
    n = 34
    rt = rel_tol(dtype)
    A = shifted((4, n, n), dtype, 2)
    A[0, :, 3] = 0.0  # exact zero pivot
    Ad = jax.device_put(jnp.asarray(A), cpu)
    with pytest.warns(FermixFallbackWarning):
        s, l = map(np.asarray, slogdet(Ad))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype))
    assert np.allclose(l[1:], l64[1:], atol=log_tol(dtype))
    assert np.isneginf(l[0])
    with pytest.warns(FermixFallbackWarning), jax.default_device(cpu):
        g = grad_real_sum(det, Ad)
    ref = np.stack([adjT64(a) for a in ref64(A)])
    assert np.all(np.isfinite(g)) and np.max(np.abs(g - ref)) < rt * np.abs(ref).max()
    S = skew(randn((3, n, n), dtype))
    S[0, 2, :] = 0.0
    S[0, :, 2] = 0.0
    Sd = jax.device_put(jnp.asarray(S), cpu)
    with pytest.warns(FermixFallbackWarning):
        s, l = map(np.asarray, slogpf(Sd, skew_symmetrize=False))
    ref_pf = [pf_ref64(S[i]) for i in range(3)]
    assert_sign(s, [r[0] for r in ref_pf], dtype, log_tol(dtype))
    assert np.allclose(l[1:], [r[1] for r in ref_pf[1:]], atol=log_tol(dtype))
    pf_loss = lambda a: pf(a, skew_symmetrize=False)
    with pytest.warns(FermixFallbackWarning), jax.default_device(cpu):
        g = grad_real_sum(pf_loss, Sd)
    ref = np.stack([pf_gradT64(x) for x in ref64(S)])
    assert np.all(np.isfinite(g)) and np.max(np.abs(g - ref)) < rt * np.abs(ref).max()
    log_loss = lambda a: slogpf(a, skew_symmetrize=False)[1]
    with pytest.warns(FermixFallbackWarning), jax.default_device(cpu):
        g = grad_real_sum(log_loss, Sd)
    assert np.all(g[0] == 0)
    assert relerr(g[1], 0.5 * np.linalg.inv(ref64(S[1])).T) < rt
    # a committed CPU array reaching a traced call without default_device: no warning,
    # but the generic path runs. It assembles the LU parts at the kernels' padded size
    # from the same unpadded factorisation, so the gradient is bit-identical.
    g2 = grad_real_sum(log_loss, Sd)
    assert np.array_equal(g2, g)


@dtypes
def test_gpu_without_jax_triton_falls_back(dtype, monkeypatch):
    """The kernels are launched through jax-triton. A CUDA GPU without a usable one
    (not installed, or a release the launcher was not written against) takes the
    generic path with a FermixFallbackWarning that names the reason -- no kernel call
    anywhere in the program, forward or gradient. det then runs its "xla" mode:
    cuSOLVER's batched LU (not a valid factorisation of exactly singular matrices),
    with the gradient of a batch with an exact zero pivot from _lu_masked. The device
    is faked as a GPU, so CPU runs check the same dispatch."""
    from fermix import api

    n = 64  # above every table's generic-by-size limit
    gen = np.random.default_rng(19)
    A = 0.5 * shifted((4, n, n), dtype, 2, gen)  # halved: det within float32 range
    A[0, :, 3] = 0.0  # zero column: rank n-1, exact zero pivot
    A[1, :, 0] = 0.0  # two zero columns: rank n-2
    A[1, :, 1] = 0.0
    S = skew(randn((3, n, n), dtype, gen))
    x, s = jnp.asarray(A), jnp.asarray(S)
    dx = jnp.asarray(randn(A.shape, dtype, gen))
    reason = "jax-triton cannot be imported (faked by the test)"
    monkeypatch.setattr(api, "_platforms", lambda a: {"gpu"})
    monkeypatch.setattr(api, "triton_error", lambda: reason)
    losses = [
        (lambda a: slogdet(a)[1], x),
        (det, x),
        (lambda a: slogpf(a)[1], s),
        (pf, s),
        (lambda a: det(a, return_inv=True)[1], x),
        (lambda a: pf(a, return_inv=True)[1], s),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for f, arg in losses:
            loss_grad = jax.grad(lambda a: jnp.real(f(a)).sum())
            assert KERNEL_CALL not in str(jax.make_jaxpr(loss_grad)(arg))
        sp, lp = map(np.asarray, slogpf(s))
        gp = grad_real_sum(lambda a: slogpf(a)[1], s)
        gd = grad_real_sum(det, x)
        primal, _ = jax.jvp(det, (x,), (dx,))
        direct = det(x)
    fell = [w for w in caught if issubclass(w.category, FermixFallbackWarning)]
    assert fell and all(reason in str(w.message) for w in fell)
    ref = [pf_ref64(m) for m in S]
    assert_sign(sp, [r[0] for r in ref], dtype, log_tol(dtype, n))
    assert np.max(np.abs(lp - [r[1] for r in ref])) < log_tol(dtype, n)
    assert relerr(gp, 0.5 * np.linalg.inv(ref64(S)).swapaxes(-1, -2)) < rel_tol(dtype)
    assert np.array_equal(np.asarray(direct), np.asarray(primal))
    ref = np.stack([adjT64(a) for a in ref64(A)])
    assert np.all(np.isfinite(gd)) and np.all(gd[1] == 0)
    assert np.max(np.abs(gd - ref)) < rel_tol(dtype) * np.abs(ref).max()
    assert relerr(gd[0], ref[0]) < rel_tol(dtype)


def test_assembler_rules(monkeypatch):
    """jaxlib assembles the kernels' PTX with a ptxas it finds itself, and two things
    follow from the one it will take (the first in its search order). The PTX
    version: never above what the oldest candidate accepts (the CUDA 12 plugin's
    stops at 8.8), and never above Triton's own choice. And Blackwell: from compute
    capability 10 the kernels are refused with an assembler older than CUDA 13.1
    (PTX 9.1) -- 12.8 / 12.9 miscompile a large kernel there and 12.9 / 13.0 fuse
    packed multiply-adds, which breaks the bit-identity of a gradient's value with
    the forward's (measured on an RTX PRO 6000) -- and the reason reaches the
    fallback warning."""
    from fermix import _triton, api

    if not kernels_available():
        pytest.skip("needs jax-triton")
    old, new = (88, "/cuda12/bin/ptxas"), (95, "/cuda13/bin/ptxas")
    monkeypatch.setattr(_triton, "_assemblers", lambda: [new, old])
    assert _triton._ptx_version(90) == 88  # the oldest candidate decides
    monkeypatch.setattr(_triton, "_assemblers", lambda: [new])
    assert _triton._ptx_version(90) is None  # never above Triton's own
    monkeypatch.setattr(_triton, "_assemblers", lambda: [])
    assert _triton._ptx_version(90) is None
    for capability, found, bad in (
        (90, [old], False),  # Hopper: any assembler
        (120, [old, new], True),  # the first one found is the one jaxlib takes
        (120, [(90, "/cuda130/bin/ptxas")], True),
        (120, [(91, "/cuda131/bin/ptxas")], False),
        (120, [new, old], False),
        (100, [old], True),
        (120, [], False),  # none found: jaxlib reports that itself
    ):
        monkeypatch.setattr(_triton, "_capability", lambda: capability)
        monkeypatch.setattr(_triton, "_assemblers", lambda: found)
        reason = _triton._assembler_error() or ""
        assert bool(reason) == bad, (capability, found)
        if bad:
            assert found[0][1] in reason and "CUDA 13.1" in reason
    monkeypatch.setattr(_triton, "_capability", lambda: 120)
    monkeypatch.setattr(_triton, "_assemblers", lambda: [old])
    monkeypatch.setattr(api, "_platforms", lambda a: {"gpu"})
    monkeypatch.setattr(api, "triton_error", _triton._assembler_error)
    with pytest.warns(api.FermixFallbackWarning, match="CUDA 13.1"):
        assert not api._use_kernels(jnp.zeros((1, 64, 64), jnp.float32))


@dtypes
def test_small_n_does_not_warn(dtype):
    """Up to n = 32 the generic path off a GPU is silent, forward and gradient, with
    the same results: callers with small matrices (the k x k matrix of a low-rank
    update) are not warned at every trace."""
    cpu = jax.devices("cpu")[0]
    gen = np.random.default_rng(41)
    for n in (2, 6, 32):
        A = jax.device_put(jnp.asarray(shifted((2, n, n), dtype, 2, gen)), cpu)
        with warnings.catch_warnings(), jax.default_device(cpu):
            warnings.simplefilter("error", FermixFallbackWarning)
            s, l, inv = slogdet(A, return_inv=True)
            p, sinv = pf(A, return_inv=True)
            grad_real_sum(det, A)
            grad_real_sum(lambda a: slogpf(a)[1], A)
        A64 = ref64(np.asarray(A))
        assert relerr(np.asarray(inv), np.linalg.inv(A64)) < rel_tol(dtype)
        S64 = 0.5 * skew(A64)
        assert relerr(np.asarray(sinv), np.linalg.inv(S64)) < rel_tol(dtype)
    big = jax.device_put(jnp.asarray(shifted((2, 33, 33), dtype, 2, gen)), cpu)
    with pytest.warns(FermixFallbackWarning):
        slogdet(big)


# ------------------------------------------------------------ vmap
@pytest.mark.parametrize("n", [12, 36])
@dtypes
def test_vmap_matches_batched(n, dtype):
    """Frameworks vmap a per-sample function, so inside the vmap every fermix call has
    B = 1 and JAX rebuilds the batch (a leading grid axis for the kernels). The vmapped
    forward must equal the batched one bit-for-bit and the gradient and the inverse of
    return_inv=True to round-off (the kernels do the same arithmetic per matrix and the
    batch-level reductions are explicit pairwise trees; XLA's CPU dots and triangular
    solves of the generic path re-block with the batch layout, 1e-16 -- on x86, not on
    aarch64), including a batch with exactly singular members, whose rare
    branches are lax.conds on a batch-level predicate. That predicate goes through
    _common.batch_any so it stays unbatched under vmap; otherwise the cond becomes a
    select that evaluates both branches on every call (det gradient 2.5x slower at
    n = 8 on an H200). The jaxpr check counts the conds that survive vmap. n = 12: on
    a GPU the single-tile kernels, which decide per matrix inside the kernel (no cond
    at all); n = 36: the blocked kernels and the generic LU. The gap is the round-off
    of the inverse, which scales with the condition number: the shift grows like the
    spectral radius of the noise (sqrt(n)), so cond(A) stays <= 250 at either n (a
    fixed shift of 2 gave 3172 at n = 36: 52 eps on GitHub's runners); with it the gap
    is <= 3 eps on x86 with jax 0.7.1 and 0.12.1."""
    gen = np.random.default_rng(5)
    close = tol(dtype, 1e-6, 1e-14) * max(1.0, n / 12)
    A = shifted((4, n, n), dtype, 2 * np.sqrt(n / 12), gen)
    A[0, :, 3] = 0.0  # exact zero pivot: det's singular branch
    S = skew(randn((4, n, n), dtype, gen))
    S[0, 2, :] = 0.0  # rank n-2: the pf adjugate with one zero pivot
    S[0, :, 2] = 0.0
    S[1, 5, :] = 0.0  # two zero rows / columns: pf's lifted second-zero branch
    S[1, :, 5] = 0.0
    S[1, 7, :] = 0.0
    S[1, :, 7] = 0.0
    tr = lambda m: jnp.real(jnp.sum(m, axis=(-1, -2)))
    cases = [
        (slogdet, lambda o: o[1], A),
        (det, lambda o: jnp.real(o), A),
        (lambda a: slogpf(a, skew_symmetrize=False), lambda o: o[1], S),
        (lambda a: pf(a, skew_symmetrize=False), lambda o: jnp.real(o), S),
        (lambda a: slogdet(a, return_inv=True), lambda o: o[1] + tr(o[2]), A),
        (lambda a: det(a, return_inv=True), lambda o: jnp.real(o[0]) + tr(o[1]), A),
        (
            lambda a: pf(a, skew_symmetrize=False, return_inv=True),
            lambda o: jnp.real(o[0]) + tr(o[1]),
            S,
        ),
    ]
    for f, s, x in cases:
        x = jnp.asarray(x)
        for b, v in zip(jax.tree.leaves(f(x)), jax.tree.leaves(jax.vmap(f)(x))):
            b, v = np.asarray(b), np.asarray(v)
            if b.ndim == 1:  # sign, logabs, det, pf
                assert np.array_equal(b, v)
            else:  # the inverse: GEMMs, like the gradient
                assert np.all(np.isfinite(b)) and relerr(v, b) < close
        g = jax.grad(lambda a: jnp.sum(s(f(a))))
        vg = jax.vmap(jax.grad(lambda a: s(f(a))))
        gb = np.asarray(g(x))
        assert np.all(np.isfinite(gb))
        assert relerr(np.asarray(vg(x)), gb) < close
        n_cond = lambda fn: str(jax.make_jaxpr(fn)(x)).count(" cond[")
        assert n_cond(vg) == n_cond(g)


# ------------------------------------------------------------ latency mode (large n)
@dtypes
def test_latency_mode_forward_and_grad(dtype):
    """n above Tune.latency_min_n runs the kernels in the latency mode: one power-of-2
    register tile per block (overhanging the matrix when N is not a power of 2, as
    here: 1040 -> 1088 / 1056 padded), rolled column steps, dynamic block offsets
    (one compiled kernel per tile class) and class-sized grids with empty programs.
    Checks the forward against the 64-bit references, the primal under vjp against the
    forward bit-for-bit, both gradients against the 64-bit inverse and a vmapped
    forward against the batched one. (Off the GPU this is the generic path at a large
    n.)"""
    n = 1040
    gen = np.random.default_rng(7)
    A = randn((2, n, n), dtype, gen)
    x = jnp.asarray(A)
    s, l = map(np.asarray, slogdet(x))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - l64)) < log_tol(dtype, n)
    for b, v in zip(slogdet(x), jax.vmap(slogdet)(x)):
        assert np.array_equal(np.asarray(b), np.asarray(v))
    primal, vjp_fn = jax.vjp(slogdet, x)
    for direct, under_vjp in zip(slogdet(x), primal):
        assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
    (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
    inv = np.linalg.inv(ref64(A))
    assert relerr(np.asarray(g), np.swapaxes(inv, -1, -2)) < tol(dtype, 3e-3, 1e-9)
    inv_k = np.asarray(slogdet(x, return_inv=True)[2])
    assert relerr(inv_k, np.swapaxes(np.asarray(g), -1, -2)) < tol(dtype, 1e-6, 1e-14)
    S = skew(randn((2, n, n), dtype, gen))
    y = jnp.asarray(S)
    f = lambda a: slogpf(a, skew_symmetrize=False)
    s, l = map(np.asarray, f(y))
    ref = [pf_ref64(S[i]) for i in range(2)]
    assert_sign(s, [r[0] for r in ref], dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - [r[1] for r in ref])) < log_tol(dtype, n)
    primal, vjp_fn = jax.vjp(f, y)
    for direct, under_vjp in zip(f(y), primal):
        assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
    (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
    invS = np.linalg.inv(ref64(S))
    assert relerr(np.asarray(g), 0.5 * np.swapaxes(invS, -1, -2)) < tol(
        dtype, 3e-3, 1e-9
    )


@dtypes
def test_latency_mode_programs_trace_on_any_backend(dtype, monkeypatch):
    """The programs of the latency mode trace on any backend: tracing a kernel launch
    needs no GPU (the Triton compiler only runs when a call is lowered for CUDA), so
    this guard of the launchers -- their operands, grids and constants, for the
    overhanging tiles too -- runs wherever jax-triton is installed. The device is
    faked and the latency mode forced at a small n by a table override (72 -> 96
    padded: a 128-row tile on the first block, fitted ones after it); the forward and
    the gradient program of every function must trace with their kernel calls."""
    import dataclasses
    from fermix import _common, api

    if not kernels_available():
        pytest.skip("needs jax-triton")
    n = 72  # above every table's generic-by-size limit
    base = _common.TUNES[_common._arch()][IDS[DTYPES.index(dtype)]]
    monkeypatch.setattr(api, "_platforms", lambda a: {"gpu"})
    _common.OVERRIDE = dataclasses.replace(base, latency_min_n=64)
    try:
        jax.clear_caches()
        x = jnp.zeros((1, n, n), dtype)
        with_inv = [functools.partial(f, return_inv=True) for f in FUNCS]
        for f in FUNCS + with_inv:
            # logabs of the slog pair, the value itself for det / pf, the inverse
            loss = lambda a: jnp.real(jax.tree.leaves(f(a))[-1]).sum()
            for program in (f, jax.grad(loss)):
                assert KERNEL_CALL in str(jax.make_jaxpr(program)(x))
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()


def test_latency_mode_blocks_share_their_launchers():
    """The kernels take their block offset as an operand, so the blocks of one tile
    class of the latency mode call a kernel with the same parameters and grid;
    _common._per_class sends those calls through one jitted function per
    configuration, which jax traces and lowers once (a large matrix has thousands of
    launches). Checked on a stand-in launcher: one trace for the blocks of a class,
    with every block's own offset in the result; a new one for another class,
    another static keyword or another table override; and outside the latency mode
    (the throughput regime, whose grids are each block's own) the launcher is
    called directly."""
    import dataclasses
    from fermix import _common

    traced = []

    @_common._per_class
    def launch(x, *, blk, scale):
        traced.append((blk.lat, blk.mp, scale))
        return x * scale + (blk.blk[0] if blk.lat else blk.r0)

    def chain(mp, scale, lat=True):
        def run(x):
            for r0 in (0, 8, 16):
                x = launch(x, blk=_common._Blk(r0, lat, mp), scale=scale)
            return x

        return jax.jit(run)

    x = jnp.arange(4, dtype=jnp.int32)

    def want(scale):
        y = np.arange(4)
        for r0 in (0, 8, 16):
            y = y * scale + r0
        return y

    try:
        jax.clear_caches()
        assert np.array_equal(chain(64, 2)(x), want(2))
        assert traced == [(True, 64, 2)]
        chain(64, 2)(x)  # a new outer program finds the launcher traced
        assert len(traced) == 1
        assert np.array_equal(chain(64, 3)(x), want(3))
        chain(128, 2)(x)
        assert traced[1:] == [(True, 64, 3), (True, 128, 2)]
        _common.OVERRIDE = dataclasses.replace(_common._tune(), latency_min_n=64)
        chain(64, 2)(x)
        assert len(traced) == 4
        _common.OVERRIDE = None
        assert np.array_equal(chain(64, 2, lat=False)(x), want(2))
        assert traced[4:] == [(False, 64, 2)] * 3
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()


# ------------------------------------------------------------ 128-column LU block
@dtypes
def test_block128_matches_default(dtype):
    """The 128-column block (16 inner panels: the K = 64 inter-panel update level, the
    trailing GEMM as two K = 64 slices, the diagonal kernel with 4x the warps) is the
    default only above n = 2048; force it through the public ``block`` argument at a
    small n so that the suite exercises it: forward against float64, the vjp primal
    bit-identical to the forward, the gradient against the inverse. (For complex128
    its kernels need 162 KB of shared memory: not on a GPU with 99 KB, where no
    table selects it either.)"""
    from fermix import _common

    if dtype == jnp.complex128 and 0 < _common._shared_kb() < 163:
        pytest.skip("the complex128 128-column block needs 162 KB of shared memory")
    n = 300  # N = 384 with 128-blocks (three blocks, the last one padded)
    gen = np.random.default_rng(11)
    A = randn((3, n, n), dtype, gen)
    x = jnp.asarray(A)
    f = lambda a: slogdet(a, block=128)
    s, l = map(np.asarray, f(x))
    s64, l64 = np.linalg.slogdet(ref64(A))
    assert_sign(s, s64, dtype, log_tol(dtype, n))
    assert np.max(np.abs(l - l64)) < log_tol(dtype, n)
    primal, vjp_fn = jax.vjp(f, x)
    for direct, under_vjp in zip(f(x), primal):
        assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
    (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
    inv = np.linalg.inv(ref64(A))
    assert relerr(np.asarray(g), np.swapaxes(inv, -1, -2)) < tol(dtype, 1e-3, 1e-9)


# ------------------------------------------------------------ large-n generic dispatch
@dtypes
def test_large_n_generic_dispatch(dtype):
    """Above the table's lu_generic_above_n slogdet and det run the generic
    cuSOLVER-based path (det in its "small" mode, which reruns the gradient through
    the kernels for a batch with an exact zero pivot). Forced here at a small n by a
    table override: the dispatch contains no kernel call, the forward matches the
    64-bit reference, the primal under vjp equals the forward bit-for-bit, and det's
    gradient is the exact adjugate on singular members."""
    import dataclasses
    from fermix import _common

    n = 40
    kind = {np.float32: "f32", np.float64: "f64"}.get(dtype)
    kind = kind or {np.complex64: "c64", np.complex128: "c128"}[dtype]
    base = _common.TUNES[_common._arch()][kind]
    _common.OVERRIDE = dataclasses.replace(base, lu_generic_above_n=n - 1)
    try:
        jax.clear_caches()
        A = shifted((4, n, n), dtype, 2, np.random.default_rng(9))
        A[0, :, 3] = 0.0  # zero column: rank n-1, exact zero pivot
        A[1, :, 0] = 0.0  # two zero columns: rank n-2
        A[1, :, 1] = 0.0
        x = jnp.asarray(A)
        assert KERNEL_CALL not in str(jax.make_jaxpr(slogdet)(x))
        s, l = map(np.asarray, slogdet(x))
        s64, l64 = np.linalg.slogdet(ref64(A))
        reg = [2, 3]
        assert_sign(s[reg], s64[reg], dtype, log_tol(dtype, n))
        assert np.max(np.abs(l[reg] - l64[reg])) < log_tol(dtype, n)
        assert np.all(np.isneginf(l[:2]))
        primal, _ = jax.vjp(slogdet, x)
        for direct, under_vjp in zip(slogdet(x), primal):
            assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
        g = grad_real_sum(det, x)
        assert np.all(np.isfinite(g))
        ref = np.stack([adjT64(a) for a in ref64(A)])
        scale = max(np.abs(ref).max(), 1e-30)
        assert np.max(np.abs(g - ref)) < rel_tol(dtype) * scale
        assert np.all(g[1] == 0)
        assert relerr(g[0], ref[0]) < rel_tol(dtype)
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()


# ---------------------------------------------------------- Mosaic GPU trailing update
@pytest.mark.parametrize("mode", ["blocks", "mixed", "latency", "block128"])
@pytest.mark.parametrize("dtype", DTYPES[::2], ids=IDS[::2])
def test_mgpu_trailing_update(dtype, mode):
    """The Mosaic GPU variant of the LU trailing update (fermix._mgpu: a Triton kernel
    moves the rows displaced by the pivots, then TMA tile copies and warpgroup TF32
    products on contiguous tiles) takes the blocks with at least Tune.lu_mgpu_min_m
    trailing rows, on Hopper GPUs only; forced here by a table override, in the
    throughput regime (64-blocks, padded), with the last blocks left to the Triton
    GEMM (both kernels in one factorisation), in the latency mode (one tile per
    panel, class grids), and with the 128-column block, whose program has room for
    one tile slot only. The forward must match the 64-bit reference, the primal
    under vjp and a vmapped forward the batched forward bit-for-bit, the gradient the
    inverse; a member with a zero column keeps its exact zero pivot through the
    tensor-core products (-inf, zero gradient). Skipped where the kernel does not
    apply."""
    import dataclasses
    from fermix import _common, _mgpu
    from fermix._field import Field

    kind = IDS[DTYPES.index(dtype)]
    base = _common.TUNES[_common._arch()][kind]
    cases = {
        "blocks": (200, {}, {}),
        "mixed": (200, {}, dict(lu_mgpu_min_m=128)),
        "latency": (150, {}, dict(latency_min_n=64)),
        "block128": (300, dict(block=128), {}),
    }
    n, kw, over = cases[mode]
    tune = dataclasses.replace(base, **{"lu_mgpu_min_m": 0, **over})
    b = kw.get("block") or _common._lu_block(n, tune)
    if _mgpu.mgpu_layout(n, b, Field(dtype), "tf32x3", tune) is None:
        pytest.skip("the Mosaic GPU kernel needs a Hopper GPU and its jax release")
    gen = np.random.default_rng(13)
    A = randn((3, n, n), dtype, gen)
    A[2, :, 5] = 0.0  # exact zero pivot
    x = jnp.asarray(A)
    f = lambda a: slogdet(a, **kw)
    _common.OVERRIDE = tune
    try:
        jax.clear_caches()
        program = str(jax.make_jaxpr(f)(x))
        assert "mpmd_map" in program and launches(program, "lu_patch")
        assert launches(program, "lu_gemm") == (mode == "mixed")
        s, l = map(np.asarray, f(x))
        s64, l64 = np.linalg.slogdet(ref64(A[:2]))
        assert_sign(s[:2], s64, dtype, log_tol(dtype, n))
        assert np.max(np.abs(l[:2] - l64)) < log_tol(dtype, n)
        assert s[2] == 0 and np.isneginf(l[2])
        for batched, vmapped in zip(f(x), jax.vmap(f)(x)):
            assert np.array_equal(np.asarray(batched), np.asarray(vmapped))
        primal, vjp_fn = jax.vjp(f, x)
        for direct, under_vjp in zip(f(x), primal):
            assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
        (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
        g = np.asarray(g)
        inv = np.linalg.inv(ref64(A[:2]))
        assert relerr(g[:2], np.swapaxes(inv, -1, -2)) < tol(dtype, 1e-3, 1e-9)
        assert np.all(g[2] == 0)
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()


@pytest.mark.parametrize("func", ["slogdet", "slogpf"])
def test_mgpu_batch_past_the_grid_limit(func):
    """B >= 65536 with the Mosaic trailing update: Mosaic GPU launches the first
    grid axis on CUDA's z (limit 65535), which is why the kernel takes one flat
    axis over (member, row strip, column strip) and unravels it. 65537 members (8
    matrices, tiled) must each give the result of its matrix in a small batch, so
    that a wrong unravelling, which would leave members unupdated or update them
    twice, cannot pass. float32 at n = 64, the smallest n with a trailing block
    (1 GB of input). Skipped where the kernel does not apply."""
    import dataclasses
    from fermix import _common, _mgpu
    from fermix._field import Field

    n, B = 64, 65537
    base = _common.TUNES[_common._arch()]["f32"]
    tune = dataclasses.replace(base, lu_mgpu_min_m=0, pf_mgpu_min_m=0)
    pf = func == "slogpf"
    b = _common.BLOCK if pf else _common._lu_block(n, tune)
    if _mgpu.mgpu_layout(n, b, Field.of(np.float32), "tf32x3", tune, pf=pf) is None:
        pytest.skip("the Mosaic GPU kernel needs a Hopper GPU and its jax release")
    A = randn((8, n, n), np.float32, np.random.default_rng(29))
    if pf:
        A = skew(A)
        f = lambda a: slogpf(a, skew_symmetrize=False)
    else:
        f = slogdet
    _common.OVERRIDE = tune
    try:
        jax.clear_caches()
        x = jnp.asarray(A)
        assert "mpmd_map" in str(jax.make_jaxpr(f)(x))
        small = [np.asarray(r) for r in f(x)]
        big = jnp.tile(x, (-(-B // 8), 1, 1))[:B]
        got = [np.asarray(r) for r in f(big)]
        del big
        member = np.arange(B) % 8
        for g, s in zip(got, small):
            assert np.array_equal(g, s[member])
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()


def test_mgpu_complex_parts_are_equally_accurate():
    """One tensor-core accumulator per real product in the Mosaic kernel: the tensor
    core adds every term at the accumulator's own magnitude, so the two products of
    the imaginary part of a complex64 update, summed in one accumulator, left it
    1.5x the rms error of the real part (3x with the second product's cross terms
    added after the first's leading one), which the gradients showed. Checked on
    one LU-form update C - L U against complex128."""
    import dataclasses
    from fermix import _common, _mgpu
    from fermix._field import Field

    fld = Field.of(np.complex64)
    b, m, B = 64, 128, 4
    n = b + m
    tune = _common.TUNES[_common._arch()]["c64"]
    tune = dataclasses.replace(tune, lu_mgpu_min_m=0)
    layout = _mgpu.mgpu_layout(m, b, fld, "tf32x3", tune)
    if layout is None:
        pytest.skip("the Mosaic GPU kernel needs a Hopper GPU and its jax release")
    gen = np.random.default_rng(23)
    P = randn((B, n, n), np.complex64, gen)
    UT = randn((B, n, b), np.complex64, gen)
    tm, tn, nbuf = layout
    lay = dict(fld=fld, blk=_common._Blk(0, False, n), b=b, tm=tm, tn=tn, nbuf=nbuf)
    parts = lambda x: fld.split(jnp.asarray(x))
    Q = _mgpu._trail_call((parts(P), parts(UT)), parts(P), nt=tune.lu_mgpu_nt, **lay)
    got = np.asarray(fld.join(Q))[:, b:, b:]
    P64, UT64 = ref64(P), ref64(UT)
    want = P64[:, b:, b:] - P64[:, b:, :b] @ np.swapaxes(UT64[:, b:, :], 1, 2)
    err = got - want
    rms = lambda x: np.sqrt(np.mean(np.square(x)))
    assert rms(err.real) < 3e-7 * rms(np.abs(want))
    assert rms(err.imag) < 1.2 * rms(err.real)


def test_mgpu_default_dispatch(monkeypatch):
    """The Hopper table turns both Mosaic trailing updates on for float32 / complex64,
    from the trailing sizes at which they were measured to pay; the Ampere table
    leaves them off and the 64-bit kinds never take them (warpgroup products are
    TF32). The device gate keeps them to compute capability 9 -- Blackwell reads the
    Hopper table but has no warpgroup product, so it keeps the Triton kernels -- and
    to the jax series the kernels were tested on (they enter through a private
    function). Dispatch only: runs without a GPU."""
    from fermix import _common, _mgpu
    from fermix._field import Field

    off = 1 << 30
    hopper, ampere = _common.TUNES["hopper"], _common.TUNES["ampere"]
    for kind in IDS:
        assert ampere[kind].lu_mgpu_min_m == ampere[kind].pf_mgpu_min_m == off
    api_ok = _mgpu._api_ok.__wrapped__  # the uncached check
    monkeypatch.setattr(_mgpu, "_api_ok", lambda: True)
    for cc in (9, 10, 8, 0):
        monkeypatch.setattr(_mgpu, "_cc_major", lambda cc=cc: cc)
        for dtype, kind in zip(DTYPES, IDS):
            t, fld = hopper[kind], Field.of(dtype)
            narrow = np.finfo(dtype).dtype == np.float32
            for pf in (False, True):
                b = _common.BLOCK if pf else 64
                min_m = t.pf_mgpu_min_m if pf else t.lu_mgpu_min_m
                at = lambda m, prec="tf32x3": _mgpu.mgpu_layout(
                    m, b, fld, prec, t, pf=pf
                )
                assert (at(1024) is not None) == (narrow and cc == 9)
                if narrow and cc == 9:
                    assert at(min_m) is not None and at(min_m - 1) is None
                    assert at(1024, "ieee") is None
    for version in ((0, 12, 0), _mgpu.MGPU_JAX_END, (1, 0, 0)):
        monkeypatch.setattr(jax, "__version_info__", version)
        assert not api_ok()


@pytest.mark.parametrize("mode", ["blocks", "mixed", "latency"])
@pytest.mark.parametrize("dtype", DTYPES[::2], ids=IDS[::2])
def test_mgpu_pf_update(dtype, mode):
    """The Parlett-Reid factorisation in swap order (fermix._pf / _mgpu: the pair
    steps as ever, the next block's rows kept in place so that the trailing update is
    the Mosaic GPU kernel on contiguous tiles) takes the blocks with at least
    Tune.pf_mgpu_min_m trailing rows, on Hopper GPUs only; forced here by a table
    override, in the throughput regime, with the last blocks left to the Triton
    update (both row orders in one factorisation) and in the latency mode (one
    tile per panel, class grids). The rows and columns the pair rows displace are
    written by the Mosaic kernel itself from the operand that the pf_patch kernel
    builds. The forward must match the 64-bit reference, the primal under vjp
    and a vmapped forward the batched forward bit-for-bit, the gradient the inverse
    (formed from these factors by _pfinv); a member with a zero row and column
    keeps its exact zero pivot (-inf, zero gradient), and the gradient of pf on
    numerically rank n-2 inputs is the Pfaffian adjugate. Skipped where the kernel
    does not apply."""
    import dataclasses
    from fermix import _common, _mgpu
    from fermix._field import Field

    kind = IDS[DTYPES.index(dtype)]
    base = _common.TUNES[_common._arch()][kind]
    cases = {
        "blocks": (200, {}),
        "mixed": (200, dict(pf_mgpu_min_m=96)),
        "latency": (150, dict(latency_min_n=64)),
    }
    n, over = cases[mode]
    tune = dataclasses.replace(base, **{"pf_mgpu_min_m": 0, **over})
    layout_args = (n, _common.BLOCK, Field(dtype), "tf32x3", tune)
    if _mgpu.mgpu_layout(*layout_args, pf=True) is None:
        pytest.skip("the Mosaic GPU kernel needs a Hopper GPU and its jax release")
    gen = np.random.default_rng(17)
    S = skew(randn((3, n, n), dtype, gen))
    S[2, 5, :] = 0.0  # exact zero pivot
    S[2, :, 5] = 0.0
    x = jnp.asarray(S)
    f = lambda a: slogpf(a, skew_symmetrize=False)
    _common.OVERRIDE = tune
    try:
        jax.clear_caches()
        program = str(jax.make_jaxpr(f)(x))
        assert "mpmd_map" in program
        assert launches(program, "pf_patch")
        assert launches(program, "pf_update") == (mode == "mixed")
        s, l = map(np.asarray, f(x))
        ref = [pf_ref64(S[i]) for i in range(2)]
        assert_sign(s[:2], [r[0] for r in ref], dtype, log_tol(dtype, n))
        assert np.max(np.abs(l[:2] - [r[1] for r in ref])) < log_tol(dtype, n)
        assert s[2] == 0 and np.isneginf(l[2])
        for batched, vmapped in zip(f(x), jax.vmap(f)(x)):
            assert np.array_equal(np.asarray(batched), np.asarray(vmapped))
        primal, vjp_fn = jax.vjp(f, x)
        for direct, under_vjp in zip(f(x), primal):
            assert np.array_equal(np.asarray(direct), np.asarray(under_vjp))
        (g,) = vjp_fn((jnp.zeros_like(primal[0]), jnp.ones_like(primal[1])))
        g = np.asarray(g)
        inv = np.linalg.inv(ref64(S[:2]))
        assert relerr(g[:2], 0.5 * np.swapaxes(inv, -1, -2)) < tol(dtype, 1e-3, 1e-9)
        assert np.all(g[2] == 0)
        if mode == "blocks":
            # two blocks, one Mosaic update: the adjugate from the swap-order factors
            R = skew_rank_deficient((2, 64, 64), dtype, gen)
            R = R / np.abs(R).max()
            pf_ns = lambda a: pf(a, skew_symmetrize=False)
            ga = grad_real_sum(pf_ns, jnp.asarray(R))
            adj = np.stack([pf_gradT64(r) for r in ref64(R)])
            for k in range(len(R)):
                assert relerr(ga[k], adj[k]) < tol(dtype, 1e-3, 1e-9)
    finally:
        _common.OVERRIDE = None
        jax.clear_caches()
