"""Single-tile kernels for small matrices (n <= 32): one program per matrix holds the
whole matrix as one N x N register tile (N = 8, 16 or 32; the rows and columns past n
are masked), reads it once and writes each output once. Below about two 32-blocks the
blocked kernels of _lu / _pf / _inverse / _pfinv are bound by their launches and by
their padding to a multiple of 32, not by arithmetic.

slogdet / det (_lu_tile_kernel): Gaussian elimination with virtual partial pivoting
(no row ever moves). The value-only kernel eliminates below the pivots, on column
strips it drops as they are done; with an inverse or an adjugate the same steps also
eliminate above them, in place (Gauss-Jordan: [A | I] -> [I | A^-1] on one tile), so
value and inverse come from the same pivots. A zero pivot is replaced by 1, which
gives U~^-1 L^-1 P, the matrix det's singular gradient is built from (see
_diff._det_gradT); here the adjugate is assembled in the kernel, for zero pivots at
steps k1 <= k2 from one column and one row of that matrix (L e_k = e_k at a zero
pivot, so U~^-1 e_k is its column perm[k]).

slogpf / pf (_pf_tile_kernel): Parlett-Reid pair steps with virtual pivoting (the pair
is the lowest unused index a and the largest entry p of its column; rows and columns
stay in place). The factors need no storage: after its step, column p of the tile
still holds w and column a holds -d tau on the later rows. The inverse comes from
them by the bordering recurrence of an LDL^T inverse, from the last pair to the first,

    X[U, pair] = -X[U, U] l,   X[pair, pair] = D~^-1 + l^T X[U, U] l,

with the smallest pivot isolated exactly as in _pfinv (d~_K = 1, a rank-2 correction
from column a_K of X and v = row a_K of L~^-1, which the same loop solves for), so
the adjugate pf(S) S^-1 is formed from well-conditioned pieces. A second exact zero
pivot takes the mean of the two lifted evaluations (_fallback._second_zero) as two
passes of a loop that otherwise runs once. Everything stays in the original index
order: no permutation of the output.

The steps of both kernels only keep their pivots; (sign, logabs) are formed from them
after the loop, by the same code whatever else the kernel returns, so the value under
differentiation is the plain call's bit-for-bit. The only floating-point reduction
that feeds them is the sum of the log|pivot| over one (N,) vector, N <= 32 (every
other reduction on that path selects one entry, which is exact): it lies on the
lanes of one warp, and its order has not depended on the kernel or its warps on any
GPU tried (benchmarks/tile_check.py compares all the kernels of a size; the suite
checks n = 16 and 24). No tensor-core dot is used: ``prec`` does not apply."""

import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from ._field import (
    parts,
    from_parts,
    where,
    vsum,
    abs1,
    mag,
    iszero,
    recip,
    unit,
    ld,
    st,
    mld,
    mst,
    write_sl,
    _pcall,
)
from ._common import _next_pow2, isum, _full, _vec, _tune
from ._lu import _sl_sign

# the largest matrix of one register tile
TILE_MAX = 32
# columns of a strip of the value-only elimination (_lu_value_steps)
STRIP = 8


def _tile(n):
    """Tile size of an n x n matrix: the next power of 2, at least 8."""
    return max(8, _next_pow2(n))


def _sel(c, x, y):
    """lax.select of two values of the field on a scalar predicate."""
    return from_parts(tuple(lax.select(c, a, b) for a, b in zip(parts(x), parts(y))))


def _finite(x):
    """True if every entry of the value x is finite (a count: the Triton lowering has
    no boolean reduction)."""
    bad = 0
    for p in parts(x):
        bad = bad + isum(~jnp.isfinite(p))
    return bad == 0


def _iotas(N):
    ib = lax.broadcasted_iota(jnp.int32, (N, N), 0)
    jb = lax.broadcasted_iota(jnp.int32, (N, N), 1)
    return ib, jb, lax.broadcasted_iota(jnp.int32, (N,), 0)


def _load(a_ref, n, N):
    """The (n, n) matrix as an N x N register tile, zero past n."""
    if N == n:
        return ld(a_ref, (pl.ds(0, N), pl.ds(0, N)))
    # the tile overhangs the matrix: index arrays, not a slice (see _common._tile_rows)
    ib, jb, _ = _iotas(N)
    return mld(a_ref, (ib, jb), mask=(ib < n) & (jb < n))


def _store(ref, n, N, val):
    """The leading (n, n) block of the tile ``val``."""
    if N == n:
        st(ref, (pl.ds(0, N), pl.ds(0, N)), val)
        return
    ib, jb, _ = _iotas(N)
    mst(ref, (ib, jb), val, mask=(ib < n) & (jb < n))


def _phase(dvt, odd, fld, steps):
    """The sign of a factorisation from its pivots: prod_j unit(dvt[j]) over the
    first ``steps`` entries of the (N,) vector dvt (the entries past them are 1),
    negated when ``odd``. Real fields count the negative pivots; complex ones
    multiply the unit phases one after the other (a product has no reduction)."""
    one, minus = fld.rscalar(1.0), fld.rscalar(-1.0)
    if not fld.cplx:
        neg = isum(dvt < 0.0) + lax.select(odd, jnp.int32(1), jnp.int32(0))
        return lax.select((neg % 2) == 1, minus, one)
    ci = lax.broadcasted_iota(jnp.int32, dvt.shape, 0)
    u = unit(dvt)

    def mul(j, acc):
        j = lax.convert_element_type(j, jnp.int32)
        return acc * vsum(where(ci == j, u, 0.0))

    return lax.fori_loop(0, steps, mul, fld.one()) * lax.select(odd, minus, one)


def _odd(order):
    """Parity of the permutation ``order`` (N,) as a bool: its inversion count."""
    N = order.shape[0]
    ib, jb, _ = _iotas(N)
    return (isum((order[:, None] > order[None, :]) & (ib < jb)) % 2) == 1


# ================================================================ slogdet / det
def _lu_value_steps(a_ref, fld, n, N):
    """The elimination of the value-only kernel: the steps of _lu_tile_kernel, entry
    for entry, on the tile cut into strips of STRIP columns ((N, 8) register tiles).
    A strip is dropped once its columns are eliminated, so the later steps update
    less (the inverse needs every column to the end). Returns the pivots' positions
    and values (pos, dv)."""
    W = STRIP
    ib = lax.broadcasted_iota(jnp.int32, (N, W), 0)
    jb = lax.broadcasted_iota(jnp.int32, (N, W), 1)
    ci = lax.broadcasted_iota(jnp.int32, (N,), 0)
    one, zero = fld.rscalar(1.0), fld.rscalar(0.0)

    def load(t):
        if N == n:
            return ld(a_ref, (pl.ds(0, N), pl.ds(t * W, W)))
        cols = t * W + jb
        return mld(a_ref, (ib, cols), mask=(ib < n) & (cols < n))

    strips = [load(t) for t in range(-(-n // W))]
    state = dict(unused=ci < n, pos=ci, dv=fld.zeros((N,)))
    for q in range(len(strips)):
        j0 = q * W

        def step(j, c, j0=j0):
            j = lax.convert_element_type(j, jnp.int32)
            Ms, unused = c["M"], c["unused"]
            col = vsum(where(jb == j - j0, Ms[0], 0.0), axis=1)
            cand = jnp.where(unused, abs1(col), -1.0)
            p = lax.argmax(cand, 0, jnp.int32)
            isp = ci == p
            piv = vsum(where(isp, col, 0.0))
            rinv = recip(piv + lax.select(iszero(piv), one, zero))
            unused = unused & (~isp)
            f = where(unused, col, 0.0)
            out = []
            for Mt in Ms:
                rown = vsum(where(ib == p, Mt, 0.0), axis=0) * rinv
                out.append(Mt - f[:, None] * rown[None, :])
            pos = jnp.where(isp, j, c["pos"])
            return dict(M=out, unused=unused, pos=pos, dv=where(ci == j, piv, c["dv"]))

        c = lax.fori_loop(j0, min(j0 + W, n), step, dict(state, M=strips[q:]))
        strips = strips[:q] + list(c["M"])
        state = dict(unused=c["unused"], pos=c["pos"], dv=c["dv"])
    return state


def _lu_write_sl(sl_ref, pos, dv, fld, n):
    """(sign, logabs) of the elimination from its pivots dv (N,) and the step pos (N,)
    at which each row was the pivot row, written to sl_ref ((0, -inf) for a zero
    pivot). Returns the sign and logabs of the product with the zero pivots counted
    as 1, and the mask of the zero-pivot steps."""
    ci = lax.broadcasted_iota(jnp.int32, pos.shape, 0)
    one, zero = fld.rscalar(1.0), fld.rscalar(0.0)
    real = ci < n
    zs = iszero(dv) & real
    sing = isum(zs) > 0
    dvt = dv + jnp.where(zs | (~real), one, zero)
    # sgn(P): the rows past n keep their own position, so only real rows are counted
    sign = _phase(dvt, _odd(pos), fld, n)
    logabs = jnp.sum(jnp.log(mag(dvt)))
    slog = lax.select(sing, fld.rscalar(-np.inf), logabs)
    write_sl(sl_ref, sign * lax.select(sing, zero, one), slog)
    return sign, logabs, zs


def _lu_tile_kernel(a_ref, sl_ref, *out_refs, fld, n, N, adj, inv):
    """(sign, logabs) of the (n, n) matrix and, in this order, adj: adj(A)^T (det's
    gradient, finite for a singular A: exact for up to two zero pivots, zero beyond);
    inv: A^-1 (zero for a zero pivot). Both are zero where the inverse overflows.

    The steps only keep the pivots (an (N,) vector); sign and logabs are formed from
    it after the loop, where the logarithms run side by side on the threads of the
    program and not one per step on each of them."""
    full = adj or inv
    ib, jb, ci = _iotas(N)
    one, zero = fld.rscalar(1.0), fld.rscalar(0.0)
    real = ci < n

    def step(j, c):
        j = lax.convert_element_type(j, jnp.int32)
        M, unused = c["M"], c["unused"]
        col = vsum(where(jb == j, M, 0.0), axis=1)
        cand = jnp.where(unused, abs1(col), -1.0)
        p = lax.argmax(cand, 0, jnp.int32)
        isp = ci == p
        piv = vsum(where(isp, col, 0.0))
        # a zero pivot counts as 1 (U~)
        rinv = recip(piv + lax.select(iszero(piv), one, zero))
        rowp = vsum(where(ib == p, M, 0.0), axis=0)
        # in place: column j of the pivot row becomes 1 / pivot, of the other rows
        # -factor / pivot
        rown = where(ci == j, rinv, rowp * rinv)
        f = where(isp, 0.0, col)
        upd = M - f[:, None] * rown[None, :]
        upd = where(jb == j, -(f * rinv)[:, None], upd)
        new = dict(M=where(isp[:, None], rown[None, :], upd), unused=unused & (~isp))
        new["pos"] = jnp.where(isp, j, c["pos"])
        new["perm"] = jnp.where(ci == j, p, c["perm"])
        new["dv"] = where(ci == j, piv, c["dv"])
        return new

    if not full:
        c = _lu_value_steps(a_ref, fld, n, N)
        _lu_write_sl(sl_ref, c["pos"], c["dv"], fld, n)
        return
    carry = dict(M=_load(a_ref, n, N), unused=real, pos=ci, perm=ci)
    c = lax.fori_loop(0, n, step, dict(carry, dv=fld.zeros((N,))))
    M, pos = c["M"], c["pos"]
    sign, logabs, zs = _lu_write_sl(sl_ref, pos, c["dv"], fld, n)
    nz = isum(zs)
    sing = nz > 0
    # A~^-1[pos[i], perm[j]] = M[i, j]. A tile that is not finite may have chosen its
    # pivots from NaNs: it is stored as zeros through the identity, so that every
    # entry of the outputs is written
    fin = _finite(M)
    posw = jnp.where(fin, pos, ci)
    permw = jnp.where(fin, c["perm"], ci)
    valid = real[:, None] & real[None, :]
    refs = list(out_refs)
    if adj:
        dK = sign * jnp.exp(logabs)  # sgn(P) x the nonzero pivots
        # one-hot masks of the first / last zero step (columns) and their pivot rows
        k1 = lax.argmax(jnp.where(zs, one, zero), 0, jnp.int32)
        k2 = jnp.max(jnp.where(zs, ci, -1))
        zc1, zc2 = (ci == k1) & sing, ci == k2
        zr1, zr2 = (pos == k1) & sing, pos == k2
        colk1 = vsum(where(zc1[None, :], M, 0.0), axis=1)  # U~^-1 e_k1
        rowk2 = vsum(where(zr2[:, None], M, 0.0), axis=0)  # e_k2^T U~^-1 L^-1 P
        rowp1 = vsum(where(zr1[:, None], M, 0.0), axis=0)
        ck = vsum(where(zc2, rowp1, 0.0))  # (U~^-1)[k1, k2]
        s = dK * _sel(nz >= 2, ck, fld.one()) * lax.select(nz >= 3, zero, one)
        Gs = (colk1 * s)[:, None] * rowk2[None, :]
        G = where(fin, where(sing, Gs, M * dK), 0.0)
        mst(refs.pop(0), (permw[None, :], posw[:, None]), G, mask=valid)
    if inv:
        Mi = where(fin & (~sing), M, 0.0)
        mst(refs.pop(0), (posw[:, None], permw[None, :]), Mi, mask=valid)


# ================================================================== slogpf / pf
def _pf_tile_kernel(a_ref, sl_ref, *out_refs, fld, n, N, adj, inv, tr):
    """(sign, logabs) of the skew-symmetric (n, n) matrix and, in this order, adj:
    pf(S) S^-1 (finite for a singular S); inv: S^-1 (zero for a zero pivot or an
    overflow). As in _lu_tile_kernel the pair steps only keep their pivots.

    Everything the kernel takes from a tile is a column (as a vector over the rows)
    or a matrix-vector product, i.e. a reduction over the column index. With ``tr``
    the tiles hold the transposes (S^T = -S), so that these reductions run along the
    tile's first axis. A thread of a program holds a tile column: there the first
    axis reduces inside each thread and the second across the threads, by warp
    shuffles (H200, per reduction of a 32-row float64 tile: 0.44 vs 1.66 us at
    B = 4096; float32: 0.39 vs 0.51). The value-only kernel and the ones that give
    its gradient must agree on ``tr``: the stored tile is skew-symmetric to
    round-off only, so rows and columns give the pivots a different last bit (a
    return_inv=True call is its own forward and has its own choice, see _pf_tile)."""
    full = adj or inv
    h = n // 2
    ib, jb, ci = _iotas(N)
    one, zero, minus = fld.rscalar(1.0), fld.rscalar(0.0), fld.rscalar(-1.0)
    pairs = ci < h
    # LJ: the column index of a tile entry; red: the sum over the columns (a value
    # per row); R / C: a per-row / per-column vector spread over the tile
    LJ, LI = (ib, jb) if tr else (jb, ib)
    red = lambda x: vsum(x, axis=0 if tr else 1)
    R = (lambda v: v[None, :]) if tr else (lambda v: v[:, None])
    C = (lambda v: v[:, None]) if tr else (lambda v: v[None, :])
    flip = (lambda x: -x) if tr else (lambda x: x)  # a skew tile <-> its transpose

    def step(s, c):
        s = lax.convert_element_type(s, jnp.int32)
        S, un = c["S"], c["un"]
        a = jnp.min(jnp.where(un, ci, N))
        col_a = red(where(LJ == a, S, 0.0))
        cand = jnp.where(un & (ci != a), abs1(col_a), -1.0)
        p = lax.argmax(cand, 0, jnp.int32)
        d = -vsum(where(ci == p, col_a, 0.0))  # S[a, p]
        col_p = red(where(LJ == p, S, 0.0))
        un = un & (ci != a) & (ci != p)
        tau = where(un, -(col_a * recip(d)), 0.0)  # zero pivot: tau = 0
        w = where(un, col_p, 0.0)
        new = dict(un=un, S=S + R(tau) * C(w) - R(w) * C(tau))
        rank = jnp.where(ci == p, 2 * s + 1, c["rank"])
        new["rank"] = jnp.where(ci == a, 2 * s, rank)
        new["dv"] = where(ci == s, d, c["dv"])
        if full:  # the indices of pair s
            new["av"] = jnp.where(ci == s, a, c["av"])
            new["pv"] = jnp.where(ci == s, p, c["pv"])
        return new

    # the rows past n are never chosen and keep their own rank
    carry = dict(S=flip(_load(a_ref, n, N)), un=ci < n, rank=ci, dv=fld.zeros((N,)))
    if full:
        carry.update(av=ci, pv=ci)
    c = lax.fori_loop(0, h, step, carry)
    S, rank, dv = c["S"], c["rank"], c["dv"]
    # K: the first pivot of smallest magnitude; the others' product D_K without the
    # exact zeros among them
    amag = jnp.where(pairs, abs1(dv), fld.rscalar(np.inf))
    K = lax.argmax(-amag, 0, jnp.int32)
    isK = ci == K
    dK = vsum(where(isK, dv, 0.0))
    zo = iszero(dv) & pairs & (~isK)
    nz2 = isum(zo)
    dE = where(pairs & (~isK) & (~zo), dv, 1.0)
    logE = jnp.sum(jnp.log(mag(dE)))
    signE = _phase(dE, _odd(rank), fld, h)  # sgn(P) x the phases of D_K
    zK = iszero(dK)
    dKt = dK + lax.select(zK, one, zero)
    sing = zK | (nz2 > 0)
    slog = lax.select(sing, fld.rscalar(-np.inf), logE + jnp.log(mag(dKt)))
    write_sl(sl_ref, signE * unit(dKt) * lax.select(sing, zero, one), slog)
    if not full:
        return
    # the factors, still in the tile: for pair s (indices a, p of rank 2s, 2s + 1)
    # and the later rows U, column p holds w and column a holds -d tau. Scaled
    # column-wise once: column a becomes tau = L~[U, p], column p becomes
    # w / d~ = L~[U, a] (the 1 / d of each index's pair gathered through its rank).
    av, pv = c["av"], c["pv"]
    pair = rank // 2
    gather = ci[None, :] == pair[:, None]
    rd = vsum(where(gather, recip(dv)[None, :], 0.0), axis=1)
    even = (rank % 2) == 0
    below = R(rank) > C(2 * pair + 1)
    aK = isum(jnp.where(isK, av, 0))

    def evaluate(ddv):
        """X~ = the inverse for the pivots d~ (pivot K and exact zeros of ddv
        replaced by 1) and x v^T - v x^T, x its column a_K, v the row a_K of L~^-1
        (see _pfinv; X~ = -R, x = -w there)."""
        dtv = where(isK | iszero(ddv) | (~pairs), 1.0, ddv)
        it = vsum(where(gather, recip(dtv)[None, :], 0.0), axis=1)
        L = where(below, S * C(where(even, -rd, it)), 0.0)

        def back(t, xv):
            X, v = xv
            s = h - 1 - lax.convert_element_type(t, jnp.int32)
            a = isum(jnp.where(ci == s, av, 0))
            p = isum(jnp.where(ci == s, pv, 0))
            l_p = red(where(LJ == a, L, 0.0))
            l_a = red(where(LJ == p, L, 0.0))
            q_a = red(X * C(l_a))
            q_p = red(X * C(l_p))
            xap = vsum(l_a * q_p) - it  # the pair's own entry, at the indices a, p
            va = lax.select(s == K, one, zero) - vsum(v * l_a)
            vp = -vsum(v * l_p)
            ra = where(ci == p, xap, q_a)
            rp = where(ci == a, -xap, q_p)
            X = where(LJ == a, -R(ra), where(LJ == p, -R(rp), X))
            X = where(LI == a, C(ra), where(LI == p, C(rp), X))
            return X, where(ci == a, va, where(ci == p, vp, v))

        init = (fld.zeros((N, N)), fld.zeros((N,)))
        X, v = lax.fori_loop(0, h, back, init)
        x = red(where(LJ == aK, X, 0.0))
        return X, R(x) * C(v) - R(v) * C(x)

    cinv = (one - dK) * recip(dK)
    refs = list(out_refs)
    if adj:
        Dnz = signE * jnp.exp(logE)  # sgn(P) x the nonzero pivots other than K
        has2 = nz2 > 0
        # the first zero pivot other than K
        is2 = (ci == lax.argmax(jnp.where(zo, one, zero), 0, jnp.int32)) & has2

        def trip(t, acc):
            lift = lax.select(t == 0, one, minus)
            X, r2 = evaluate(where(is2, lift, dv))
            # D_K with the second zero lifted; zero with a third one
            scale = lax.select(has2, lax.select(nz2 == 1, lift, zero), one)
            DK = Dnz * scale
            G = acc[0] + (X * (DK * dK) + r2 * (DK * (one - dK)))
            return (G, X + r2 * cinv) if inv else (G,)

        init = (fld.zeros((N, N)),) * (2 if inv else 1)
        ntrip = lax.select(has2, jnp.int32(2), jnp.int32(1))
        G, *Xi = lax.fori_loop(0, ntrip, trip, init)
        G = G * lax.select(has2, fld.rscalar(0.5), one)
        _store(refs.pop(0), n, N, flip(G))
    else:
        X, r2 = evaluate(dv)
        Xi = [X + r2 * cinv]
    if inv:
        ok = _finite(Xi[0]) & (~zK)
        _store(refs.pop(0), n, N, where(ok, flip(Xi[0]), 0.0))


# ---------------------------------------------------------------------- calls
def _tile_call(kernel, A, n, fld, warps, adj, inv, **static):
    """One program per matrix of the (B, n, n) batch given as parts: (sign, logabs)
    followed by the requested (B, n, n) outputs as arrays of the field. warps: of
    the 32-row tile (the smaller tiles run on one warp)."""
    B = A[0].shape[0]
    N = _tile(n)
    kern = functools.partial(kernel, fld=fld, n=n, N=N, adj=adj, inv=inv, **static)
    sl_shape = jax.ShapeDtypeStruct((B, fld.k + 1), fld.real)
    outs = [(sl_shape, _vec(fld.k + 1))]
    outs += [(fld.structs((B, n, n)), _full(n))] * (int(adj) + int(inv))
    num_warps = warps if N > 16 else 1
    res = _pcall(kern, [(A, _full(n))], outs, (B,), num_warps=num_warps)
    sl = res[0]
    return (_sl_sign(sl, fld), sl[:, fld.k], *(fld.join(m) for m in res[1:]))


def _lu_tile(A, n, fld, adj=False, inv=False):
    """(sign, logabs[, adj(A)^T][, A^-1]) of the (B, n, n) batch given as parts."""
    warps = _tune(fld.kind).lu_tile_warps
    return _tile_call(_lu_tile_kernel, A, n, fld, warps, adj, inv)


def _pf_tile(S, n, fld, adj=False, inv=False, own=False):
    """(sign, logabs[, pf(S) S^-1][, S^-1]) of the skew-symmetric (B, n, n) batch
    given as parts (n even). own: for a return_inv=True call, whose value need not
    be the plain call's bit-for-bit: the orientation is then the table's choice for
    value with inverse (pf_tile_inv_tr_min) and not the value-only kernel's."""
    t = _tune(fld.kind)
    warps = t.pf_tile_inv_warps if adj or inv else t.pf_tile_warps
    tr = _tile(n) >= (t.pf_tile_inv_tr_min if own else t.pf_tile_tr_min)
    return _tile_call(_pf_tile_kernel, S, n, fld, warps, adj, inv, tr=tr)
