"""The single-tile kernels of fermix._tile (see its docstring for the algorithms):
one program per matrix holds the whole (n, n) matrix as one N x N register tile,
N = 8, 16 or 32, the rows and columns past n masked."""

import triton
import triton.language as tl
from .field import (
    INF,
    CVal,
    abs1,
    argmax,
    at,
    ex,
    fexp,
    fone,
    fzeros,
    iszero,
    isum,
    ld,
    mag,
    mld,
    mst,
    nonfinite,
    recip,
    st,
    unit,
    vsum,
    where,
    write_sl,
)

# columns of a strip of the value-only elimination (lu_tile_value)
STRIP = tl.constexpr(8)


@triton.jit
def _load(A, n: tl.constexpr, N: tl.constexpr):
    """The (n, n) matrix at the parts ``A`` as an N x N register tile, zero past n."""
    ci = tl.arange(0, N)
    off = ci[:, None] * n + ci[None, :]
    if N == n:
        return ld(A, off)
    else:
        return mld(A, off, (ci[:, None] < n) & (ci[None, :] < n))


@triton.jit
def _store(A, n: tl.constexpr, N: tl.constexpr, val):
    """The leading (n, n) block of the tile ``val``."""
    ci = tl.arange(0, N)
    off = ci[:, None] * n + ci[None, :]
    if N == n:
        st(A, off, val)
    else:
        mst(A, off, val, (ci[:, None] < n) & (ci[None, :] < n))


@triton.jit
def _odd(order):
    """Parity of the permutation ``order`` (N,) as a bool: its inversion count."""
    ci = tl.arange(0, order.shape[0])
    inv = (order[:, None] > order[None, :]) & (ci[:, None] < ci[None, :])
    return (isum(isum(inv, 1), 0) % 2) == 1


@triton.jit
def _phase(dvt, odd, steps: tl.constexpr):
    """The sign of a factorisation from its pivots: prod_j unit(dvt[j]) over the
    first ``steps`` entries of the (N,) vector dvt (the entries past them are 1),
    negated when ``odd``. Real fields count the negative pivots; complex ones
    multiply the unit phases one after the other (a product has no reduction)."""
    if isinstance(dvt, CVal):
        dt: tl.constexpr = dvt.re.dtype
        ci = tl.arange(0, dvt.re.shape[0])
        u = unit(dvt)
        acc = CVal(tl.full((), 1.0, dt), tl.full((), 0.0, dt))
        for j in range(0, steps):
            acc = acc * vsum(where(ci == j, u, 0.0), 0)
        return acc * tl.where(odd, -1.0, 1.0)
    else:
        neg = isum(dvt < 0.0, 0) + tl.where(odd, 1, 0)
        return tl.where((neg % 2) == 1, -1.0, 1.0).to(dvt.dtype)


# ================================================================ slogdet / det
@triton.jit
def _lu_write_sl(sl, pos, dv, n: tl.constexpr):
    """(sign, logabs) of the elimination from its pivots dv (N,) and the step pos (N,)
    at which each row was the pivot row, written to sl ((0, -inf) for a zero
    pivot). Returns the sign and logabs of the product with the zero pivots counted
    as 1, and the mask of the zero-pivot steps."""
    ci = tl.arange(0, pos.shape[0])
    real = ci < n
    zs = iszero(dv) & real
    sing = isum(zs, 0) > 0
    dvt = dv + tl.where(zs | (~real), 1.0, 0.0)
    # sgn(P): the rows past n keep their own position, so only real rows are counted
    sign = _phase(dvt, _odd(pos), n)
    logabs = tl.sum(tl.log(mag(dvt)), axis=0)
    slog = tl.where(sing, -INF, logabs)
    write_sl(sl, sign * tl.where(sing, 0.0, 1.0), slog)
    return sign, logabs, zs


@triton.jit
def lu_tile_value(a, sl, n: tl.constexpr, N: tl.constexpr):
    """(sign, logabs) of the (n, n) matrix: the elimination steps of lu_tile_full,
    entry for entry, on the tile cut into strips of STRIP columns ((N, 8) register
    tiles). A strip is dropped once its columns are eliminated, so the later steps
    update less (the inverse needs every column to the end)."""
    W: tl.constexpr = STRIP
    NS: tl.constexpr = (n + W - 1) // W
    bi = tl.program_id(0).to(tl.int64)
    A = at(a, bi * (n * n))
    ci = tl.arange(0, N)
    ib = ci[:, None]
    jw = tl.arange(0, W)[None, :]
    Ms = ()
    for t in tl.static_range(NS):
        cols = t * W + jw
        if N == n:
            Ms = Ms + (ld(A, ib * n + cols),)
        else:
            Ms = Ms + (mld(A, ib * n + cols, (ib < n) & (cols < n)),)
    unused = ci < n
    pos = ci
    dv = fzeros(a, (N,))
    for q in tl.static_range(NS):
        for j in range(q * W, min(q * W + W, n)):
            col = vsum(where(jw == j - q * W, Ms[0], 0.0), 1)
            cand = tl.where(unused, abs1(col), -1.0)
            p = argmax(cand)
            isp = ci == p
            piv = vsum(where(isp, col, 0.0), 0)
            rinv = recip(piv + tl.where(iszero(piv), 1.0, 0.0))
            unused = unused & (~isp)
            f = where(unused, col, 0.0)
            fc = ex(f, 1)
            Ms = [Mt - fc * ex(vsum(where(ib == p, Mt, 0.0), 0) * rinv, 0) for Mt in Ms]
            pos = tl.where(isp, j, pos)
            dv = where(ci == j, piv, dv)
        Ms = Ms[1:]
    _lu_write_sl(sl + bi * (len(a) + 1), pos, dv, n)


@triton.jit
def lu_tile_full(a, sl, adj, inv, n: tl.constexpr, N: tl.constexpr):
    """(sign, logabs) of the (n, n) matrix and, where the output is given (not
    None), adj: adj(A)^T (det's gradient, finite for a singular A: exact for up to
    two zero pivots, zero beyond); inv: A^-1 (zero for a zero pivot). Both are zero
    where the inverse overflows.

    Gauss-Jordan in place ([A | I] -> [I | A^-1] on one tile) with virtual partial
    pivoting. The steps only keep the pivots (an (N,) vector); sign and logabs are
    formed from it after the loop, where the logarithms run side by side on the
    threads of the program and not one per step on each of them."""
    bi = tl.program_id(0).to(tl.int64)
    boff = bi * (n * n)
    ci = tl.arange(0, N)
    ib = ci[:, None]
    jb = ci[None, :]
    real = ci < n
    M = _load(at(a, boff), n, N)
    unused = real
    pos = ci
    perm = ci
    dv = fzeros(a, (N,))
    for j in range(0, n):
        col = vsum(where(jb == j, M, 0.0), 1)
        cand = tl.where(unused, abs1(col), -1.0)
        p = argmax(cand)
        isp = ci == p
        piv = vsum(where(isp, col, 0.0), 0)
        # a zero pivot counts as 1 (U~)
        rinv = recip(piv + tl.where(iszero(piv), 1.0, 0.0))
        rowp = vsum(where(ib == p, M, 0.0), 0)
        # in place: column j of the pivot row becomes 1 / pivot, of the other rows
        # -factor / pivot
        rown = where(ci == j, rinv, rowp * rinv)
        f = where(isp, 0.0, col)
        upd = M - ex(f, 1) * ex(rown, 0)
        upd = where(jb == j, ex(-(f * rinv), 1), upd)
        M = where(isp[:, None], ex(rown, 0), upd)
        unused = unused & (~isp)
        pos = tl.where(isp, j, pos)
        perm = tl.where(ci == j, p, perm)
        dv = where(ci == j, piv, dv)
    sign, logabs, zs = _lu_write_sl(sl + bi * (len(a) + 1), pos, dv, n)
    nz = isum(zs, 0)
    sing = nz > 0
    # A~^-1[pos[i], perm[j]] = M[i, j]. A tile that is not finite may have chosen its
    # pivots from NaNs: it is stored as zeros through the identity, so that every
    # entry of the outputs is written
    fin = nonfinite(M) == 0
    posw = tl.where(fin, pos, ci)
    permw = tl.where(fin, perm, ci)
    valid = real[:, None] & real[None, :]
    if adj is not None:
        dK = sign * fexp(logabs)  # sgn(P) x the nonzero pivots
        # one-hot masks of the first / last zero step (columns) and their pivot rows
        k1 = argmax(tl.where(zs, 1.0, 0.0))
        k2 = tl.max(tl.where(zs, ci, -1), axis=0)
        zc1 = (ci == k1) & sing
        zc2 = ci == k2
        zr1 = (pos == k1) & sing
        zr2 = pos == k2
        colk1 = vsum(where(zc1[None, :], M, 0.0), 1)  # U~^-1 e_k1
        rowk2 = vsum(where(zr2[:, None], M, 0.0), 0)  # e_k2^T U~^-1 L^-1 P
        rowp1 = vsum(where(zr1[:, None], M, 0.0), 0)
        ck = vsum(where(zc2, rowp1, 0.0), 0)  # (U~^-1)[k1, k2]
        s = dK * where(nz >= 2, ck, fone(a)) * tl.where(nz >= 3, 0.0, 1.0)
        Gs = ex(colk1 * s, 1) * ex(rowk2, 0)
        G = where(fin, where(sing, Gs, M * dK), 0.0)
        mst(at(adj, boff), permw[None, :] * n + posw[:, None], G, valid)
    if inv is not None:
        Mi = where(fin & (~sing), M, 0.0)
        mst(at(inv, boff), posw[:, None] * n + permw[None, :], Mi, valid)


# ================================================================== slogpf / pf
@triton.jit
def _red(x, TR: tl.constexpr):
    """The sum over the column index of a tile (a value per row)."""
    if TR:
        return vsum(x, 0)
    else:
        return vsum(x, 1)


@triton.jit
def _R(v, TR: tl.constexpr):
    """A per-row vector spread over the tile."""
    if TR:
        return ex(v, 0)
    else:
        return ex(v, 1)


@triton.jit
def _C(v, TR: tl.constexpr):
    """A per-column vector spread over the tile."""
    if TR:
        return ex(v, 1)
    else:
        return ex(v, 0)


@triton.jit
def _flip(x, TR: tl.constexpr):
    """A skew tile <-> its transpose."""
    if TR:
        return -x
    else:
        return x


@triton.jit
def _pf_eval(a, S, ddv, av, pv, isK, K, aK, masks, h: tl.constexpr, TR: tl.constexpr):
    """X~ = the inverse for the pivots d~ (pivot K and exact zeros of ddv replaced
    by 1) and x v^T - v x^T, x its column a_K, v the row a_K of L~^-1 (see
    fermix._pfinv; X~ = -R, x = -w there). S: the tile after the pair steps, which
    still holds the factors; masks = (pairs, gather, even, below, rd); a: the parts
    of the input (the field)."""
    pairs, gather, even, below, rd = masks
    N: tl.constexpr = av.shape[0]
    ci = tl.arange(0, N)
    LJ = ci[:, None] if TR else ci[None, :]
    LI = ci[None, :] if TR else ci[:, None]
    dtv = where(isK | iszero(ddv) | (~pairs), 1.0, ddv)
    it = vsum(where(gather, ex(recip(dtv), 0), 0.0), 1)
    L = where(below, S * _C(where(even, -rd, it), TR), 0.0)
    X = fzeros(a, (N, N))
    v = fzeros(a, (N,))
    for t in range(0, h):
        s = h - 1 - t
        ia = tl.sum(tl.where(ci == s, av, 0), axis=0)
        ip = tl.sum(tl.where(ci == s, pv, 0), axis=0)
        l_p = _red(where(LJ == ia, L, 0.0), TR)
        l_a = _red(where(LJ == ip, L, 0.0), TR)
        q_a = _red(X * _C(l_a, TR), TR)
        q_p = _red(X * _C(l_p, TR), TR)
        xap = vsum(l_a * q_p, 0) - it  # the pair's own entry, at the indices a, p
        va = tl.where(s == K, 1.0, 0.0) - vsum(v * l_a, 0)
        vp = -vsum(v * l_p, 0)
        ra = where(ci == ip, xap, q_a)
        rp = where(ci == ia, -xap, q_p)
        X = where(LJ == ia, -_R(ra, TR), where(LJ == ip, -_R(rp, TR), X))
        X = where(LI == ia, _C(ra, TR), where(LI == ip, _C(rp, TR), X))
        v = where(ci == ia, va, where(ci == ip, vp, v))
    x = _red(where(LJ == aK, X, 0.0), TR)
    return X, _R(x, TR) * _C(v, TR) - _R(v, TR) * _C(x, TR)


@triton.jit
def pf_tile(a, sl, adj, inv, n: tl.constexpr, N: tl.constexpr, TR: tl.constexpr):
    """(sign, logabs) of the skew-symmetric (n, n) matrix and, where the output is
    given (not None), adj: pf(S) S^-1 (finite for a singular S); inv: S^-1 (zero for
    a zero pivot or an overflow). As in lu_tile_full the pair steps only keep their
    pivots.

    Everything the kernel takes from a tile is a column (as a vector over the rows)
    or a matrix-vector product, i.e. a reduction over the column index. With TR the
    tiles hold the transposes (S^T = -S), so that these reductions run along the
    tile's first axis. A thread of a program holds a tile column: there the first
    axis reduces inside each thread and the second across the threads, by warp
    shuffles (H200, per reduction of a 32-row float64 tile: 0.44 vs 1.66 us at
    B = 4096; float32: 0.39 vs 0.51). The value-only kernel and the ones that give
    its gradient must agree on TR: the stored tile is skew-symmetric to round-off
    only, so rows and columns give the pivots a different last bit (a
    return_inv=True call is its own forward and has its own choice, see
    fermix._tile._pf_tile)."""
    h: tl.constexpr = n // 2
    bi = tl.program_id(0).to(tl.int64)
    boff = bi * (n * n)
    ci = tl.arange(0, N)
    pairs = ci < h
    # LJ: the column index of a tile entry
    LJ = ci[:, None] if TR else ci[None, :]
    S = _flip(_load(at(a, boff), n, N), TR)
    # the rows past n are never chosen and keep their own rank
    un = ci < n
    rank = ci
    dv = fzeros(a, (N,))
    av = ci
    pv = ci
    for s in range(0, h):
        ia = tl.min(tl.where(un, ci, N), axis=0)
        col_a = _red(where(LJ == ia, S, 0.0), TR)
        cand = tl.where(un & (ci != ia), abs1(col_a), -1.0)
        ip = argmax(cand)
        d = -vsum(where(ci == ip, col_a, 0.0), 0)  # S[a, p]
        col_p = _red(where(LJ == ip, S, 0.0), TR)
        un = un & (ci != ia) & (ci != ip)
        tau = where(un, -(col_a * recip(d)), 0.0)  # zero pivot: tau = 0
        w = where(un, col_p, 0.0)
        S = S + _R(tau, TR) * _C(w, TR) - _R(w, TR) * _C(tau, TR)
        rank = tl.where(ci == ia, 2 * s, tl.where(ci == ip, 2 * s + 1, rank))
        dv = where(ci == s, d, dv)
        if adj is not None or inv is not None:  # the indices of pair s
            av = tl.where(ci == s, ia, av)
            pv = tl.where(ci == s, ip, pv)
    # K: the first pivot of smallest magnitude; the others' product D_K without the
    # exact zeros among them
    amag = tl.where(pairs, abs1(dv), INF)
    K = argmax(-amag)
    isK = ci == K
    dK = vsum(where(isK, dv, 0.0), 0)
    zo = iszero(dv) & pairs & (~isK)
    nz2 = isum(zo, 0)
    dE = where(pairs & (~isK) & (~zo), dv, 1.0)
    logE = tl.sum(tl.log(mag(dE)), axis=0)
    signE = _phase(dE, _odd(rank), h)  # sgn(P) x the phases of D_K
    zK = iszero(dK)
    dKt = dK + tl.where(zK, 1.0, 0.0)
    sing = zK | (nz2 > 0)
    slog = tl.where(sing, -INF, logE + tl.log(mag(dKt)))
    sign = signE * unit(dKt) * tl.where(sing, 0.0, 1.0)
    write_sl(sl + bi * (len(a) + 1), sign, slog)
    if adj is not None or inv is not None:
        # the factors, still in the tile: for pair s (indices a, p of rank 2s,
        # 2s + 1) and the later rows U, column p holds w and column a holds -d tau.
        # Scaled column-wise once: column a becomes tau = L~[U, p], column p becomes
        # w / d~ = L~[U, a] (the 1 / d of each index's pair gathered through its
        # rank).
        pair = rank // 2
        gather = ci[None, :] == pair[:, None]
        rd = vsum(where(gather, ex(recip(dv), 0), 0.0), 1)
        even = (rank % 2) == 0
        below = _R(rank, TR) > _C(2 * pair + 1, TR)
        aK = tl.sum(tl.where(isK, av, 0), axis=0)
        masks = (pairs, gather, even, below, rd)
        cinv = (1.0 - dK) * recip(dK)
        if adj is not None:
            Dnz = signE * fexp(logE)  # sgn(P) x the nonzero pivots other than K
            has2 = nz2 > 0
            # the first zero pivot other than K
            is2 = (ci == argmax(tl.where(zo, 1.0, 0.0))) & has2
            G = fzeros(a, (N, N))
            Xi = fzeros(a, (N, N))
            # a second zero pivot: the mean of the two lifted evaluations
            for t in range(0, tl.where(has2, 2, 1)):
                lift = tl.where(t == 0, 1.0, -1.0)
                dd = where(is2, lift, dv)
                X, r2 = _pf_eval(a, S, dd, av, pv, isK, K, aK, masks, h, TR)
                # D_K with the second zero lifted; zero with a third one
                scale = tl.where(has2, tl.where(nz2 == 1, lift, 0.0), 1.0)
                DK = Dnz * scale
                G = G + (X * (DK * dK) + r2 * (DK * (1.0 - dK)))
                if inv is not None:
                    Xi = X + r2 * cinv
            G = G * tl.where(has2, 0.5, 1.0)
            _store(at(adj, boff), n, N, _flip(G, TR))
        else:
            X, r2 = _pf_eval(a, S, dv, av, pv, isK, K, aK, masks, h, TR)
            Xi = X + r2 * cinv
        if inv is not None:
            ok = (nonfinite(Xi) == 0) & (~zK)
            _store(at(inv, boff), n, N, where(ok, _flip(Xi, TR), 0.0))
