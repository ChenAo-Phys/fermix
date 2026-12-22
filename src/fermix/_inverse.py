"""A^-T for the derivatives: packed-LU assembly from the forward kernel buffers,
block-recursive triangular inverse on a sub-block GEMM kernel, transpose + row-permuted
store. Matrix buffers are parts (see _field). The kernels are the Triton functions
of fermix._kernels.inverse."""

from typing import Any
import jax
import jax.numpy as jnp
from ._common import _next_pow2, _tune
from ._common import _shared
from ._lu import _lu_core
from ._triton import Aux, InOut, _tcall, kernels, outs


# ========================================== inverse from our own LU factors
def _rows(M, idx):
    """M[b, idx[b, :], :] for a batch: (B, N, C), (B, R) -> (B, R, C) (row gather)."""
    return jax.vmap(lambda m, i: m[i])(M, idx)


# leaf size of the block-recursive inverse (32x32 leaf inverses come out of the
# packed-LU diagonal kernel)
LEAF = 32


def _packed_lu(fac, fld, lat=False):
    """Packed LU (unit L strictly below, U on/above the diagonal) in final pivoted row
    order from the forward kernels' buffers, g0 with (P A)[c] = A[g0[c]], and the 32x32
    leaf inverses (B, N/32, 32, 32) of L and U; the matrices as parts. lat: latency
    mode (the assembly kernel loops over the blocks instead of unrolling them).

    Block k's panel (columns [r0, r0+b)) stays in buffer k%2 with rows in that block's
    pre-pivot order; the pivot rows carry correct L entries left of their pivot column
    but stale values right of it, so U_kk is recomputed as L_kk^-1 (raw pivot rows) from
    the snapshot taken before the block. U_k's trailing row block was written by the
    urow kernel into buffer (k+1)%2. Row maps compose as g_k = S_k[g_{k+1}] with
    S_k = (identity | pivots | src_k). In the first nswap blocks (the Mosaic
    update's) the panel's rows are not all in the pre-pivot order: see rows_k."""
    bufs, pivs, srcs, snaps, nswap, b, N = fac
    B = bufs[0][0].shape[0]
    nb = N // b
    ar = jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N))
    g = ar
    gs = [None] * nb
    for k in reversed(range(nb)):
        r0 = k * b
        Sk = jnp.concatenate([ar[:, :r0], pivs[k], srcs[k][:, r0 + b :]], axis=1)
        g = jnp.take_along_axis(Sk, g, axis=1)
        gs[k] = g
    # (B, nb, b, b) per component
    araw = tuple(
        jnp.stack([_rows(snaps[k][c], pivs[k] - k * b) for k in range(nb)], axis=1)
        for c in range(fld.k)
    )
    nleaf = N // LEAF

    def rows_k(k):
        """The row of block k's panel that holds each final row: its block-k index,
        or, in the first nswap blocks (the Mosaic update's, whose patch kernel
        swaps L rows: _kernels.patch.lu_patch), its index in the next block past
        the head, and for a pivot row from past the head the head row that took
        its place (src of that position)."""
        r0, s0 = k * b, (k + 1) * b
        if k >= nswap:
            return jnp.concatenate([ar[:, :r0], gs[k][:, r0:]], axis=1)
        head = gs[k][:, r0:s0]
        moved = jnp.take_along_axis(srcs[k], head, axis=1)
        head = jnp.where(head >= s0, moved, head)
        return jnp.concatenate([ar[:, :r0], head, gs[k + 1][:, s0:]], axis=1)

    idx = jnp.stack([rows_k(k) for k in range(nb)], axis=1)  # (B, nb, N)
    tm = 64 if N % 64 == 0 else 32
    K = kernels("inverse")
    mat = outs(fld, (B, N, N))
    consts = dict(N=N, BW=b, NB=nb, TM=tm, ROLLED=lat)
    args = [bufs[0], bufs[1], idx, mat]
    (LU,) = _tcall(K.assemble, args, (B, N // tm), consts, num_warps=4)
    leaf = outs(fld, (B, nleaf, LEAF, LEAF))
    t = _tune(fld.kind)
    # the 128-block holds (b/16)^2 = 64 register tiles of 16x16 instead of 16:
    # spread them over 4x the warps
    warps = t.diag_warps * max(1, (b // 64) ** 2)
    args = [InOut(LU), araw, leaf, leaf]
    consts = dict(N=N, BW=b, NB=nb)
    LU, Lleaf, Uleaf = _tcall(K.diag, args, (B, nb), consts, num_warps=warps)
    return LU, gs[0], Lleaf, Uleaf


def _split(N):
    h = _next_pow2(N) // 2
    return h if h < N else N // 2


# ---------------------------------------------------- sub-block GEMM (4 warps)
def _bgemm(
    arrays,
    ia,
    ib,
    ic,
    *,
    fld,
    ra,
    ca,
    rb,
    cb,
    rc,
    cc,
    M,
    Nn,
    K,
    prec,
    alpha=1.0,
    beta=0.0,
    ta: Any = False,  # bool; Any because callers unpack mixed-type **dims dicts
    tb: Any = False,
    skew: Any = False,
    dyn: Any = False,
):
    """Batched sub-block GEMM on (B, ., .) parts: out[rc:rc+M, cc:cc+Nn] = beta*out +
    alpha * A_blk @ B_blk with A = arrays[ia][ra:ra+M, ca:ca+K],
    B = arrays[ib][rb:rb+K, cb:cb+Nn]. ic = index of the array updated in place (ib:
    the read and written blocks do not overlap across programs), or None for a
    fresh (B, M, Nn) output. No slice copies: the kernel addresses the sub-blocks
    directly, and takes the six offsets (multiples of the leaf) as an operand, so
    the GEMMs of one shape share a compiled kernel. ta / tb: use the transpose of
    the stored block arrays[ia][ra:ra+K, ca:ca+M] / arrays[ib][rb:rb+Nn, cb:cb+K]
    instead. skew: a skew-symmetric square product (fresh output), computed on and
    below the diagonal only and mirrored (half the tensor-core work). dyn (latency
    mode): the GEMMs of one shape are also traced and lowered once (_shared)."""
    assert (ia, ib) == (0, 1) and ic in (None, 1) and len(arrays) == 2
    offsets = (ra, ca, rb, cb, rc, cc)
    assert all(v % LEAF == 0 for v in offsets)
    off = jnp.array(offsets, jnp.int32)
    dims = dict(fld=fld, M=M, Nn=Nn, K=K, prec=prec, alpha=alpha, beta=beta)
    dims.update(ta=bool(ta), tb=bool(tb), skew=bool(skew), inplace=ic is not None)
    if not dyn:
        return _bgemm_launch(off, *arrays, **dims)
    return _shared(_bgemm_launch, **dims)(off, *arrays)


def _bgemm_launch(
    off, A, Bm, *, fld, M, Nn, K, prec, alpha, beta, ta, tb, skew, inplace
):
    """The call of _bgemm: off the (6,) int32 offsets, A / Bm the operands (parts);
    inplace: the product goes into Bm."""
    Bn = A[0].shape[0]
    t = _tune(fld.kind)
    if skew:
        assert M == Nn and not inplace and beta == 0.0
        tm = tn = min(t.inv_tile, _next_pow2(M))
    else:
        # tall tiles (128x64 on A100) measured best for the big nodes
        tm = t.inv_tm_big if M % t.inv_tm_big == 0 else min(t.inv_tile, _next_pow2(M))
        tn = min(t.inv_tile, _next_pow2(Nn))
    tk = min(t.inv_tk, K)
    sha, shb = A[0].shape[1:], Bm[0].shape[1:]
    sho = shb if inplace else (M, Nn)
    consts = dict(SHA=sha, SHB=shb, SHO=sho, M=M, NN=Nn, DIMS=(K, tm, tn, tk))
    consts.update(ALPHA=float(alpha), BETA=float(beta), PREC=prec)
    consts.update(TA=ta, TB=tb, SKEW=skew)
    out = None if inplace else outs(fld, (Bn, M, Nn))
    args = [A, InOut(Bm) if inplace else Bm, Aux(off), out]
    grid = (Bn, -(-M // tm), -(-Nn // tn))
    kernel = kernels("inverse").bgemm
    launch = dict(num_warps=t.inv_warps, num_stages=t.inv_stages)
    return _tcall(kernel, args, grid, consts, **launch)[0]


def _inv_unit_lower(LU, Lleaf, prec, fld, leaf=LEAF, dyn=False):
    """L^-1 (B, N, N) of the unit lower-triangular L packed in LU: block-diagonal leaf
    inverses Lleaf (B, k, s, s), then per node X21 = -X22 L21 X11 written in place (two
    sub-block GEMMs). Only strictly-lower blocks of LU are read. dyn: GEMM offsets as
    operands (latency mode; the nodes of one level then share their kernels)."""
    B, N, _ = LU[0].shape
    k = N // leaf
    eye = jnp.eye(k, dtype=fld.real)
    X = tuple(jnp.einsum("bkij,kl->bkilj", Lc, eye).reshape(B, N, N) for Lc in Lleaf)

    def rec(X, i0, m):
        if m == leaf:
            return X
        h = _split(m)
        X = rec(X, i0, h)
        X = rec(X, i0 + h, m - h)
        at_t = dict(ra=i0 + h, ca=i0 + h, rb=i0 + h, cb=i0, rc=0, cc=0)
        dims_t = dict(M=m - h, K=m - h, Nn=h, prec=prec, fld=fld, dyn=dyn)
        T = _bgemm((X, LU), 0, 1, None, **at_t, **dims_t)
        at_x = dict(ra=0, ca=0, rb=i0, cb=i0, rc=i0 + h, cc=i0)
        dims = dict(M=m - h, K=h, Nn=h, alpha=-1.0, prec=prec, fld=fld, dyn=dyn)
        return _bgemm((T, X), 0, 1, 1, **at_x, **dims)

    return rec(X, 0, N)


def _solve_upper(LU, Y, Uleaf, prec, fld, leaf=LEAF, dyn=False):
    """U X = Y in place on the row blocks of Y (B, N, R) for the upper-triangular U
    packed in LU; Uleaf[:, i] = U_ii^-1. dyn as in _inv_unit_lower."""
    N = LU[0].shape[-1]
    R = Y[0].shape[-1]

    def rec(Y, i0, m):
        if m == leaf:
            Uinv = tuple(Uc[:, i0 // leaf] for Uc in Uleaf)
            at = dict(ra=0, ca=0, rb=i0, cb=0, rc=i0, cc=0)
            dims = dict(M=leaf, K=leaf, Nn=R, prec=prec, fld=fld, dyn=dyn)
            return _bgemm((Uinv, Y), 0, 1, 1, **at, **dims)
        h = _split(m)
        Y = rec(Y, i0 + h, m - h)
        at = dict(ra=i0, ca=i0 + h, rb=i0 + h, cb=0, rc=i0, cc=0)
        dims = dict(M=h, K=m - h, Nn=R, alpha=-1.0, beta=1.0, prec=prec, fld=fld)
        Y = _bgemm((LU, Y), 0, 1, 1, **at, **dims, dyn=dyn)
        return rec(Y, i0, h)

    return rec(Y, 0, N)


# ----------------------------- P^T Z^T with the singular guard (4 warps)
def _permT(Z, g0, bad, n, fld):
    """P^T Z^T restricted to the leading n x n block: out[g0[c], i] = Z[i, c], all
    zeros for the matrices flagged bad (see kernels.inverse.perm_t)."""
    B, N, _ = Z[0].shape
    tm = 64 if N % 64 == 0 else 32
    args = [Z, g0, bad, outs(fld, (B, n, n))]
    grid = (B, N // tm, N // tm)
    kernel = kernels("inverse").perm_t
    return _tcall(kernel, args, grid, dict(n=n, N=N, TM=tm), num_warps=4)[0]


# ------------------------------- Z P (the inverse itself), a row-strip gather
def _gather_layout(g0, N, t):
    """(q, tm, tn) of a row-strip permutation gather (this one and
    _pfinv._adj_perm): q = g0^-1 (the final position of each original row) padded
    with zeros to a whole number of passes, tn columns per pass (the widest the
    table's pf_perm_* allow on this matrix) and tm rows per program (a power of 2 up
    to 32, which divides N)."""
    tn = min(t.pf_perm_tn, _next_pow2(N))
    tm = max(1, min(32, t.pf_perm_tile // tn))
    B = g0.shape[0]
    Nq = -(-N // tn) * tn
    ar = jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N))
    q = jnp.zeros((B, Nq), jnp.int32)
    q = q.at[jnp.arange(B)[:, None], g0].set(ar, unique_indices=True)
    return q, tm, tn


def _perm(Z, g0, bad, n, fld):
    """Z P restricted to the leading n x n block (the layout _permT transposes):
    out[i, j] = Z[i, q[j]], a row-strip gather (see kernels.inverse.perm)."""
    B, N, _ = Z[0].shape
    t = _tune(fld.kind)
    q, tm, tn = _gather_layout(g0, N, t)
    consts = dict(n=n, N=N, NQ=q.shape[1], TM=tm, TN=tn)
    args = [Z, q, bad, outs(fld, (B, n, n))]
    grid = (B, -(-n // tm))
    kernel = kernels("inverse").perm
    return _tcall(kernel, args, grid, consts, num_warps=t.pf_perm_warps)[0]


def _lu_parts(A, n, fld, prec, unroll_steps, block, zero_singular=True, transpose=True):
    """One run of the LU kernels on a (B, n, n) batch given as parts: (sign, logabs,
    invT, LU, g0, zero).

    invT (a jnp array of the field) is A^-T restricted to the leading n x n block
    (transpose=False: A^-1 itself, gathered by _perm instead of transposed by
    _permT), formed with zero pivots replaced by 1 in U ("U-tilde"), so it is finite
    for singular A; overflowing inverses are zeroed and, with zero_singular=True, so
    are those of matrices with a zero pivot. LU (parts) is the packed factorisation
    (B, N, N) in final pivoted row order (P A = L U, (P A)[c] = A[g0[c]]), zero (B, N)
    the zero-pivot mask. A^-1 = U^-1 L^-1 P is formed as Z = U^-1 (L^-1) by block
    recursion on sub-block GEMM kernels (3xTF32 / ieee per ``prec``; 32x32 leaf
    inverses from the assembly kernel), then transposed and row-permuted by _permT.
    block=None takes the architecture table's choice, the same as the forward
    (_lu_block), so that (sign, logabs) matches it bit-for-bit."""
    sign, logabs, fac = _lu_core(A, n, fld, prec, unroll_steps, block, factors=True)
    lat = n > _tune(fld.kind).latency_min_n  # as in _lu_core
    LU, g0, Lleaf, Uleaf = _packed_lu(fac, fld, lat)
    zero = jnp.ones(LU[0].shape[:2], bool)
    for Lc in LU:
        zero = zero & (jnp.diagonal(Lc, axis1=1, axis2=2) == 0)
    Linv = _inv_unit_lower(LU, Lleaf, prec, fld, dyn=lat)
    Z = _solve_upper(LU, Linv, Uleaf, prec, fld, dyn=lat)  # U~^-1 L^-1
    bad = jnp.zeros(LU[0].shape[0], bool)
    for Zc in Z:
        bad = bad | ~jnp.all(jnp.isfinite(Zc), axis=(1, 2))
    if zero_singular:
        bad = bad | jnp.any(zero, axis=1)
    bad_i32 = bad.astype(jnp.int32)[:, None]
    permute = _permT if transpose else _perm  # P^T Z^T or Z P, leading n x n
    invT = fld.join(permute(Z, g0, bad_i32, n, fld))
    return sign, logabs, invT, LU, g0, zero
