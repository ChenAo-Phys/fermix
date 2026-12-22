"""The kernels of fermix._inverse (the inverse behind the derivatives of slogdet /
det and behind return_inv): packed-LU assembly, the diagonal blocks with their leaf
inverses, the sub-block GEMM of the block-recursive inverse, and the two stores of
the result (transposed scatter, row-strip gather)."""

import triton
import triton.language as tl
from .field import at, dot, fzeros, ld, mld, mst, st, tr, where
from .lu import o2, unit_lower_inv, upper_inv

# leaf size of the block-recursive inverse (fermix._inverse.LEAF) and the tile of
# the register substitutions
LEAF = tl.constexpr(32)
SUB = tl.constexpr(16)


# ------------------------------------------------------- packed-LU assembly
@triton.jit
def _assemble_block(P0, P1, idxb, OUT, k, i0, N, BW, TM, PARITY, STATIC):
    """Column block k of one row tile: gathered from the buffer of its parity by
    the block's row map; the rows above the block (U rows of earlier blocks) come
    from the buffer that holds their U row block. STATIC: k is a constant."""
    rows = i0 + tl.arange(0, TM)
    if STATIC:
        cols = k * BW + tl.arange(0, BW)
    else:
        cols = tl.multiple_of(k * BW, BW) + tl.arange(0, BW)
    ridx = tl.load(idxb + k * N + rows)
    if PARITY == 0:
        val = ld(P0, o2(ridx, cols, N))
    else:
        val = ld(P1, o2(ridx, cols, N))
    if (not STATIC) or k > 0:
        use_other = (rows < k * BW) & ((((rows // BW) + 1) & 1) != PARITY)
        if PARITY == 0:
            oth = mld(P1, o2(rows, cols, N), use_other[:, None])
        else:
            oth = mld(P0, o2(rows, cols, N), use_other[:, None])
        val = where(use_other[:, None], oth, val)
    st(OUT, o2(rows, cols, N), val)


@triton.jit
def assemble(
    p0,
    p1,
    idx,
    out,
    N: tl.constexpr,
    BW: tl.constexpr,
    NB: tl.constexpr,
    TM: tl.constexpr,
    ROLLED: tl.constexpr,
):
    """One row tile [i0, i0 + TM) of the packed LU in final pivoted row order. For
    column block k, rows >= r0 are gathered from buffer k % 2 by the block's
    composed row map idx[k] (the rows [r0, r0 + BW) then hold the pivot rows' panel
    content, fixed up by ``diag``), rows < r0 come from the buffer holding their U
    row block. ROLLED runs the blocks as a loop over pairs (even block from buffer
    0, odd from buffer 1) instead of NB unrolled copies: the same copies, a kernel
    body independent of NB (latency mode, NB up to 128)."""
    bidx = tl.program_id(0).to(tl.int64)
    i0 = tl.program_id(1) * TM
    P0 = at(p0, bidx * (N * N))
    P1 = at(p1, bidx * (N * N))
    OUT = at(out, bidx * (N * N))
    idxb = idx + bidx * (NB * N)
    if ROLLED:
        for t in range(0, NB // 2):
            _assemble_block(P0, P1, idxb, OUT, 2 * t, i0, N, BW, TM, 0, False)
            _assemble_block(P0, P1, idxb, OUT, 2 * t + 1, i0, N, BW, TM, 1, False)
        if NB % 2 == 1:
            _assemble_block(P0, P1, idxb, OUT, NB - 1, i0, N, BW, TM, 0, True)
    else:
        for k in tl.static_range(NB):
            _assemble_block(P0, P1, idxb, OUT, k, i0, N, BW, TM, k % 2, True)


# ------------------------------------------------ diagonal blocks and leaves
@triton.jit
def diag(lu, araw, linv, uinv, N: tl.constexpr, BW: tl.constexpr, NB: tl.constexpr):
    """Diagonal block k of the packed LU (one program per matrix and block, r0 =
    k BW): the block currently holds the pivot rows' panel content (correct L_kk
    strictly below the diagonal, stale above). Rebuild it in 16x16 pieces as
    L_kk + U_kk with U_kk = L_kk^-1 A_raw (block substitution + tensor-core dots;
    araw: the (B, NB, BW, BW) raw pivot rows) and write the 32x32 leaf inverses of
    L_kk / U_kk for the block-recursive inverse (zero pivots treated as 1 there
    only), into the (B, N / 32, 32, 32) buffers linv / uinv.

    The 16x16 triangular substitutions run as loops and the U blocks of one block
    row in a loop over the column block (the leaf inverses then re-read the U
    blocks the loop stored): the same arithmetic as unrolled code in a much smaller
    kernel body."""
    S: tl.constexpr = SUB
    NQ: tl.constexpr = BW // S
    LL: tl.constexpr = LEAF * LEAF
    bidx = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    r0 = tl.multiple_of(k * BW, BW)
    LU = at(lu, bidx * (N * N))
    AR = at(araw, (bidx * NB + k) * (BW * BW))
    # the leaves of this block: (BW / 32) of them from leaf k BW / 32 on
    LI = at(linv, (bidx * (N // LEAF) + k * (BW // LEAF)) * LL)
    UI = at(uinv, (bidx * (N // LEAF) + k * (BW // LEAF)) * LL)
    cs = tl.arange(0, S)
    ib = cs[:, None]
    jb = cs[None, :]
    # L[a][c], c <= a
    L = ()
    for a in tl.static_range(NQ):
        lrow = ()
        for c in tl.static_range(a + 1):
            lrow = lrow + (ld(LU, o2(r0 + a * S + cs, r0 + c * S + cs, N)),)
        L = L + (lrow,)
    # X = L_kk^-1 by 16x16 block forward substitution
    X = ()
    for a in tl.static_range(NQ):
        Xaa = unit_lower_inv(L[a][a], lu, S, True)
        xrow = ()
        for c in tl.static_range(a):
            acc = dot(L[a][c], X[c][c], "ieee")
            for j in tl.static_range(c + 1, a):
                acc = acc + dot(L[a][j], X[j][c], "ieee")
            xrow = xrow + (-dot(Xaa, acc, "ieee"),)
        X = X + (xrow + (Xaa,),)
    for a in tl.static_range(NQ):
        for d in range(a, NQ):
            col = tl.multiple_of(d * S, S) + cs
            # U[a, d] = sum_{c <= a} X[a, c] A_raw[c, d]
            u = dot(X[a][0], ld(AR, o2(cs, col, BW)), "ieee")
            for c in tl.static_range(1, a + 1):
                u = u + dot(X[a][c], ld(AR, o2(c * S + cs, col, BW)), "ieee")
            # L strictly below the diagonal, U on and above it, for the block d == a
            u = where((d == a) & (ib > jb), L[a][a], u)
            st(LU, o2(r0 + a * S + cs, r0 + col, N), u)
    zero16 = fzeros(lu, (S, S))
    # 32x32 leaves = 16-block pairs (2t, 2t+1); upper_inv reads only the upper
    # triangle of its argument, so a re-read diagonal block (L below) is fine
    for t in tl.static_range(NQ // 2):
        st(LI, t * LL + o2(cs, cs, LEAF), X[2 * t][2 * t])
        st(LI, t * LL + o2(S + cs, S + cs, LEAF), X[2 * t + 1][2 * t + 1])
        st(LI, t * LL + o2(S + cs, cs, LEAF), X[2 * t + 1][2 * t])
        st(LI, t * LL + o2(cs, S + cs, LEAF), zero16)
    # the leaf inverses read back the U blocks the loops stored (a store phase
    # re-read in the same kernel needs the barrier), one loop over the pairs
    tl.debug_barrier()
    for t in range(0, NQ // 2):
        row0 = tl.multiple_of(r0 + t * (2 * S), 2 * S)
        U00 = ld(LU, o2(row0 + cs, row0 + cs, N))
        U01 = ld(LU, o2(row0 + cs, row0 + S + cs, N))
        U11 = ld(LU, o2(row0 + S + cs, row0 + S + cs, N))
        Y00 = upper_inv(U00, lu, S)
        Y11 = upper_inv(U11, lu, S)
        Y01 = -dot(dot(Y00, U01, "ieee"), Y11, "ieee")
        st(UI, t * LL + o2(cs, cs, LEAF), Y00)
        st(UI, t * LL + o2(S + cs, S + cs, LEAF), Y11)
        st(UI, t * LL + o2(cs, S + cs, LEAF), Y01)
        st(UI, t * LL + o2(S + cs, cs, LEAF), zero16)


# ---------------------------------------------------------- sub-block GEMM
@triton.jit
def _bgemm_tile(
    A,
    Bp,
    i0,
    j0,
    rvalid,
    cvalid,
    offs,
    SA: tl.constexpr,
    SB: tl.constexpr,
    DIMS: tl.constexpr,
    PREC: tl.constexpr,
    TA: tl.constexpr,
    TB: tl.constexpr,
    FULL: tl.constexpr,
):
    """The K loop of one output tile: acc = A_blk[i0:i0+TM, :] @ B_blk[:, j0:j0+TN]
    over TK-column slices; DIMS = (K, TM, TN, TK), offs = (ra, ca, rb, cb)."""
    KK: tl.constexpr = DIMS[0]
    TM: tl.constexpr = DIMS[1]
    TN: tl.constexpr = DIMS[2]
    TK: tl.constexpr = DIMS[3]
    ra, ca, rb, cb = offs
    ri = tl.arange(0, TM)
    cj = tl.arange(0, TN)
    ck = tl.arange(0, TK)
    acc = fzeros(A, (TM, TN))
    for t in range(0, KK // TK):
        kk = tl.multiple_of(t * TK, TK)
        if TA:
            a_off = o2(ra + kk + ck, ca + i0 + ri, SA)
            if FULL:
                Ab = tr(ld(A, a_off))
            else:
                Ab = tr(mld(A, a_off, rvalid[None, :]))
        else:
            a_off = o2(ra + i0 + ri, ca + kk + ck, SA)
            if FULL:
                Ab = ld(A, a_off)
            else:
                Ab = mld(A, a_off, rvalid[:, None])
        if TB:
            b_off = o2(rb + j0 + cj, cb + kk + ck, SB)
            if FULL:
                Bb = tr(ld(Bp, b_off))
            else:
                Bb = tr(mld(Bp, b_off, cvalid[:, None]))
        else:
            b_off = o2(rb + kk + ck, cb + j0 + cj, SB)
            if FULL:
                Bb = ld(Bp, b_off)
            else:
                Bb = mld(Bp, b_off, cvalid[None, :])
        acc = acc + dot(Ab, Bb, PREC)
    return acc


@triton.jit
def bgemm(
    a,
    b,
    off,
    out,
    SHA: tl.constexpr,
    SHB: tl.constexpr,
    SHO: tl.constexpr,
    M: tl.constexpr,
    NN: tl.constexpr,
    DIMS: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    PREC: tl.constexpr,
    TA: tl.constexpr,
    TB: tl.constexpr,
    SKEW: tl.constexpr,
):
    """C[rc:rc+M, cc:cc+NN] = BETA C[...] + ALPHA A[ra:ra+M, ca:ca+K] @
    B[rb:rb+K, cb:cb+NN] on 2-D sub-blocks of batched operands; C is ``out`` (a
    fresh buffer) or, with out None, B itself (updated in place: the read and
    written blocks do not overlap across programs). The six offsets (ra, ca, rb,
    cb, rc, cc) come as a (6,) int32 operand (multiples of the leaf), so the GEMMs
    of one shape share a compiled kernel. SHA / SHB / SHO: the (rows, columns) of
    the arrays; DIMS = (K, TM, TN, TK). Edge tiles are masked. With TA / TB the
    operand is the transpose of the stored block A[ra:ra+K, ca:ca+M] /
    B[rb:rb+NN, cb:cb+K] (tiles are transposed in registers). SKEW: the product is
    known to be skew-symmetric (square, TM == TN, BETA = 0): only the tiles on and
    below the diagonal are computed, the ones above are their negated transposes
    (edge tiles, when M is not a multiple of TM, are masked in both stores)."""
    TM: tl.constexpr = DIMS[1]
    TN: tl.constexpr = DIMS[2]
    FULL: tl.constexpr = M % TM == 0 and NN % TN == 0
    bidx = tl.program_id(0).to(tl.int64)
    i0 = tl.program_id(1) * TM
    j0 = tl.program_id(2) * TN
    A = at(a, bidx * (SHA[0] * SHA[1]))
    Bp = at(b, bidx * (SHB[0] * SHB[1]))
    if out is None:
        C = Bp
    else:
        C = at(out, bidx * (SHO[0] * SHO[1]))
    ra = tl.multiple_of(tl.load(off), LEAF)
    ca = tl.multiple_of(tl.load(off + 1), LEAF)
    rb = tl.multiple_of(tl.load(off + 2), LEAF)
    cb = tl.multiple_of(tl.load(off + 3), LEAF)
    rc = tl.multiple_of(tl.load(off + 4), LEAF)
    cc = tl.multiple_of(tl.load(off + 5), LEAF)
    offs = (ra, ca, rb, cb)
    ri = tl.arange(0, TM)
    cj = tl.arange(0, TN)
    rvalid = (i0 + ri) < M
    cvalid = (j0 + cj) < NN
    SC: tl.constexpr = SHO[1]
    out_off = o2(rc + i0 + ri, cc + j0 + cj, SC)
    if SKEW:
        if j0 <= i0:
            acc = _bgemm_tile(
                A,
                Bp,
                i0,
                j0,
                rvalid,
                cvalid,
                offs,
                SHA[1],
                SHB[1],
                DIMS,
                PREC,
                TA,
                TB,
                FULL,
            )
            if ALPHA != 1.0:
                acc = ALPHA * acc
            mir_off = o2(rc + j0 + cj, cc + i0 + ri, SC)
            if FULL:
                st(C, out_off, acc)
                if j0 < i0:
                    st(C, mir_off, -tr(acc))
            else:
                # edge tiles (M not a multiple of TM): the mirror of a masked
                # (rows, cols) tile is masked on (cols, rows)
                m2 = rvalid[:, None] & cvalid[None, :]
                mst(C, out_off, acc, m2)
                if j0 < i0:
                    mst(C, mir_off, -tr(acc), m2.T)
    else:
        acc = _bgemm_tile(
            A,
            Bp,
            i0,
            j0,
            rvalid,
            cvalid,
            offs,
            SHA[1],
            SHB[1],
            DIMS,
            PREC,
            TA,
            TB,
            FULL,
        )
        if FULL:
            if BETA != 0.0:
                acc = BETA * ld(C, out_off) + ALPHA * acc
            elif ALPHA != 1.0:
                acc = ALPHA * acc
            st(C, out_off, acc)
        else:
            m2 = rvalid[:, None] & cvalid[None, :]
            if BETA != 0.0:
                acc = BETA * mld(C, out_off, m2) + ALPHA * acc
            elif ALPHA != 1.0:
                acc = ALPHA * acc
            mst(C, out_off, acc, m2)


# ----------------------------------------------------- the inverse's stores
@triton.jit
def perm_t(z, g0, bad, out, n: tl.constexpr, N: tl.constexpr, TM: tl.constexpr):
    """out[g0[c], i] = Z[i, c] for g0[c] < n and i < n, i.e. out = (Z P)^T = P^T Z^T
    with P[c, g0[c]] = 1, restricted to the leading n x n block; all zeros for
    matrices flagged bad."""
    bidx = tl.program_id(0).to(tl.int64)
    i0 = tl.program_id(1) * TM
    c0 = tl.program_id(2) * TM
    ct = tl.arange(0, TM)
    tile = ld(at(z, bidx * (N * N)), o2(i0 + ct, c0 + ct, N))  # rows i, cols c
    g = tl.load(g0 + bidx * N + c0 + ct)
    ivalid = (i0 + ct) < n
    val = where(tl.load(bad + bidx) != 0, 0.0, tr(tile))
    mask = (g < n)[:, None] & ivalid[None, :]
    mst(at(out, bidx * (n * n)), o2(g, i0 + ct, n), val, mask)


@triton.jit
def perm(
    z,
    q,
    bad,
    out,
    n: tl.constexpr,
    N: tl.constexpr,
    NQ: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    """out[i, j] = Z[i, q[j]] for i, j < n, i.e. out = Z P with P[c, g0[c]] = 1 and
    q = g0^-1 (a (B, NQ) map), restricted to the leading n x n block; all zeros for
    matrices flagged bad. A gather like pfinv.adj_perm: one program writes TM whole
    rows, TN columns per pass of its loop, so the stores are contiguous and the TM
    source rows, read whole over the loop, stay cached (a scatter of the columns,
    out[i, g0[c]] = Z[i, c], would write one element per memory sector)."""
    bidx = tl.program_id(0).to(tl.int64)
    i0 = tl.program_id(1) * TM
    Z = at(z, bidx * (N * N))
    OUT = at(out, bidx * (n * n))
    qb = q + bidx * NQ
    rows = i0 + tl.arange(0, TM)
    cj = tl.arange(0, TN)
    rvalid = rows < n
    isbad = tl.load(bad + bidx) != 0
    for t in range(0, (n + TN - 1) // TN):
        cols = t * TN + cj
        qc = tl.load(qb + cols)
        tile = ld(Z, o2(rows, qc, N))
        mask = rvalid[:, None] & (cols < n)[None, :]
        mst(OUT, o2(rows, cols, n), where(isbad, 0.0, tile), mask)
