"""The kernels of the blocked LU (fermix._lu; see there for the algorithm and the
buffers): the register-resident inner panel, the inter-panel update, the U-row block
and the trailing GEMM.

Every kernel reads its block offset r0 from an int32 operand (hinted as a multiple of
the inner width, so that the tiles stay provably aligned), and the inner panel its
index in the block from the same operand: the blocks of a matrix, and the panels of a
block, then differ in their operands only and share a compiled kernel wherever their
tiles agree."""

import triton
import triton.language as tl
from .field import (
    INF,
    abs1,
    argmax,
    at,
    dot,
    ex,
    feye,
    fone,
    fzeros,
    iszero,
    isum,
    ld,
    mag,
    mld,
    mst,
    read_sl,
    recip,
    st,
    tr,
    unit,
    vadd,
    vsum,
    where,
    write_sl,
)

# width of an inner panel (fermix._common.INNER) and of a block of the triangular
# substitutions
INNER = tl.constexpr(8)
SUB = tl.constexpr(16)


@triton.jit
def block_offset(blk):
    """The block offset r0 of a call from its (1,) int32 operand."""
    return tl.multiple_of(tl.load(blk), INNER)


@triton.jit
def o2(rows, cols, n: tl.constexpr):
    """Element offsets of the (rows x cols) entries of an (n-column) matrix."""
    return rows[:, None] * n + cols[None, :]


# ------------------------------------------------- register triangular inverses
@triton.jit
def _uli_step(i, X, Ls, ib):
    lrow = vsum(where(ib == i, Ls, 0.0), 0)
    acc = vsum(ex(lrow, 1) * X, 0)
    return where(ib == i, X - ex(acc, 0), X)


@triton.jit
def unit_lower_inv(L, p, BSZ: tl.constexpr, ROLLED: tl.constexpr):
    """Inverse of the unit lower-triangular BSZ x BSZ register tile L (strict lower
    part used) by forward substitution; ROLLED runs the BSZ - 1 steps as a loop
    (same arithmetic, a 15x smaller kernel body at BSZ = 16). p: parts of the field."""
    ci = tl.arange(0, BSZ)
    ib = ci[:, None]
    Ls = where(ib > ci[None, :], L, 0.0)
    X = feye(p, BSZ)
    if ROLLED:
        for i in range(1, BSZ):
            X = _uli_step(i, X, Ls, ib)
    else:
        for i in tl.static_range(1, BSZ):
            X = _uli_step(i, X, Ls, ib)
    return X


@triton.jit
def upper_inv(U, p, BSZ: tl.constexpr):
    """Inverse of an upper-triangular BSZ x BSZ register tile by back substitution
    (zero diagonal entries -> 1), the steps as a loop."""
    ci = tl.arange(0, BSZ)
    ib = ci[:, None]
    jb = ci[None, :]
    Us = where(ib <= jb, U, 0.0)
    d = vsum(where(ib == jb, U, 0.0), 1)
    d = where(iszero(d), 1.0, d)
    X = fzeros(p, (BSZ, BSZ))
    for t in range(0, BSZ):
        i = BSZ - 1 - t
        urow = vsum(where(ib == i, Us, 0.0), 0)
        acc = vsum(ex(urow, 1) * X, 0)
        di = vsum(where(ci == i, d, 0.0), 0)
        row = (tl.where(ci == i, 1.0, 0.0) - acc) * recip(di)
        X = where(ib == i, ex(row, 0), X)
    return X


# ------------------------------------------------------------ inner panel
@triton.jit
def argmax_chunks(cands, offs):
    """The pivot row of a panel step: the global (first-occurrence) argmax over a
    tuple of candidate vectors with row offsets, a NaN counting as the largest
    entry. The row must be one of the candidates whatever the data: a NaN that
    merely tied with the -1 of a row out of the search (field.argmax) could hand
    that row back, and the row maps a panel writes from its pivots would no longer
    be permutations -- stores past the member's rows, entries never written and
    later read as addresses."""
    v0 = tl.where(cands[0] != cands[0], INF, cands[0])
    best_v = tl.max(v0, axis=0)
    best_p = argmax(v0) + offs[0]
    for c in tl.static_range(1, len(cands)):
        vc = tl.where(cands[c] != cands[c], INF, cands[c])
        mv = tl.max(vc, axis=0)
        ip = argmax(vc) + offs[c]
        best_p = tl.where(mv > best_v, ip, best_p)
        best_v = tl.maximum(mv, best_v)
    return best_p


@triton.constexpr_function
def _over(start, height, n):
    """True for a tile that overhangs the matrix (a latency-mode tile, whose size
    class places it)."""
    return bool(start + height > n)


@triton.jit
def _chunk_ld(P, rows, cols, c: tl.constexpr, n: tl.constexpr, LAYOUT: tl.constexpr):
    """The (rows x cols) tile of chunk c of the parts P; the rows of a tile
    overhanging the matrix are masked."""
    if _over(LAYOUT[c][0], LAYOUT[c][1], n):
        return mld(P, o2(rows, cols, n), (rows < n)[:, None])
    else:
        return ld(P, o2(rows, cols, n))


@triton.jit
def chunk_rows(r0, LAYOUT: tl.constexpr):
    """The geometry of a panel's register chunks from LAYOUT, their (first row,
    height) in the matrix: (rws, trs, offs) per chunk -- the rows, the active-local
    row indices (the row minus r0: negative for a dead row above the block) and the
    chunk's offset from r0. The rows are static, so the blocks whose chunks
    coincide (every block that pads its rows to one tile ending at the last row
    does, with the others of that tile size) share a compiled kernel."""
    rws = ()
    trs = ()
    offs = ()
    for c in tl.static_range(len(LAYOUT)):
        io = tl.arange(0, LAYOUT[c][1])
        rws = rws + (LAYOUT[c][0] + io,)
        trs = trs + (io + (LAYOUT[c][0] - r0),)
        offs = offs + (LAYOUT[c][0] - r0,)
    return rws, trs, offs


@triton.jit
def _lu_step(j, jg, Ws, Ut, piv_i, poss, unas, sign, logabs, trs, offs):
    """Column j of an inner panel (jg: its index in the block): pivot search over
    the chunks, the pivot row's U part, the multipliers. Returns the carried state
    (Ws, Ut, piv_i, poss, unas, sign, logabs)."""
    BI: tl.constexpr = piv_i.shape[0]
    NC: tl.constexpr = len(Ws)
    ci = tl.arange(0, BI)
    ib = ci[:, None]
    jb = ci[None, :]
    u = vsum(where((jb == j) & (ib < j), Ut, 0.0), 1)
    v = where(ci == j, 1.0, where(ci < j, -u, 0.0))
    vr = ex(v, 0)
    cols = [vsum(W * vr, 1) for W in Ws]
    cands = ()
    for c in tl.static_range(NC):
        cands = cands + (tl.where(unas[c], abs1(cols[c]), -1.0),)
    p = argmax_chunks(cands, offs)
    parts = ()
    for c in tl.static_range(NC):
        parts = parts + (vsum(where(trs[c][:, None] == p, Ws[c], 0.0), 0),)
    rowp = vadd(parts)
    urow = rowp - vsum(Ut * ex(rowp, 1), 0)
    pivot = vsum(where(ci == j, urow, 0.0), 0)
    Ut = where(ib == j, where(jb >= j, ex(urow, 0), 0.0), Ut)
    piv_i = tl.where(ci == j, p, piv_i)
    q = 0
    for c in tl.static_range(NC):
        q = q + tl.sum(tl.where(trs[c] == p, poss[c], 0), axis=0)
    npos = ()
    nun = ()
    for c in tl.static_range(NC):
        swapped = tl.where(poss[c] == jg, q, poss[c])
        npos = npos + (tl.where(trs[c] == p, jg, swapped),)
        nun = nun + (unas[c] & (trs[c] != p),)
    sign = sign * tl.where(q != jg, -1.0, 1.0) * unit(pivot)
    logabs = logabs + tl.log(mag(pivot))
    # zero pivot: L column 0, log -> -inf, sign 0
    inv = recip(pivot)
    nW = ()
    for c in tl.static_range(NC):
        mult = ex(cols[c] * inv, 1)
        nW = nW + (where((jb == j) & nun[c][:, None], mult, Ws[c]),)
    return nW, Ut, piv_i, npos, nun, sign, logabs


@triton.jit
def _lu_inner(
    p,
    q,
    pos,
    sl,
    piv,
    blk,
    src,
    FIRST: tl.constexpr,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    DEAD: tl.constexpr,
    ODD: tl.constexpr,
    UNROLL: tl.constexpr,
    ROLLED: tl.constexpr,
):
    """Inner panel i (columns [c0, c0 + 8)) of the block starting at r0; the m =
    N - r0 active rows are held as a tuple of power-of-2 register chunks, LAYOUT
    (see chunk_rows). Pivoting is virtual (pos), rows are never moved. A chunk may
    start above r0: those rows are dead (finished rows, read and rewritten
    unchanged; DEAD names the chunks that may have some, whose stores are masked);
    rows past N (a latency-mode tile overhanging the matrix) are masked.

    r0 and i are runtime values (the two entries of the operand blk). ODD says what
    the panel's place in the block decides: an odd panel first applies the
    previous one to its columns and leaves the 16 x 16 inverse of the two, an even
    one the 8 x 8 inverse of its own; the block's first panel starts pos as the
    identity and its last one (odd) stores the compaction map src. FIRST: the
    first call of a factorisation, whose Q, pos, sl and piv are fresh buffers.
    UNROLL: the 8 column steps unrolled; ROLLED: the triangular inverses as loops
    (same arithmetic either way)."""
    K: tl.constexpr = len(p)
    NC: tl.constexpr = len(LAYOUT)
    BI: tl.constexpr = INNER
    r0 = block_offset(blk)
    i = tl.load(blk + 1)
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    Q = at(q, bidx * (N * N))
    posb = pos + bidx * N
    slb = sl + bidx * (K + 1)
    pivb = piv + bidx * BW
    if FIRST:
        write_sl(slb, fone(p), 0.0)  # sign = 1, logabs = 0
    c0 = r0 + i * BI
    ci = tl.arange(0, BI)
    ib = ci[:, None]
    jb = ci[None, :]
    cols0 = c0 + ci
    rws, trs, offs = chunk_rows(r0, LAYOUT)
    # pos: the identity in the block's first panel, afterwards what the panels
    # before this one left (a dead row above r0 keeps its negative value from
    # there, which keeps it unassigned); a row past N reads -1
    poss = ()
    for c in tl.static_range(NC):
        if FIRST:
            poss = poss + (trs[c],)
        else:
            if _over(LAYOUT[c][0], LAYOUT[c][1], N):
                held = tl.load(posb + rws[c], mask=rws[c] < N, other=-1)
            else:
                held = tl.load(posb + rws[c])
            if ODD:
                poss = poss + (held,)
            else:
                poss = poss + (tl.where(i == 0, trs[c], held),)
    # unassigned active rows
    unas = ()
    for c in tl.static_range(NC):
        if _over(LAYOUT[c][0], LAYOUT[c][1], N):
            unas = unas + ((poss[c] >= i * BI) & (rws[c] < N),)
        else:
            unas = unas + (poss[c] >= i * BI,)
    sign, logabs = read_sl(slb, K)
    Ws = ()
    for c in tl.static_range(NC):
        Ws = Ws + (_chunk_ld(P, rws[c], cols0, c, N, LAYOUT),)
    if ODD:
        # prologue: W -= L_{i-1} @ (Linv_{i-1} @ A'[piv_{i-1}, cols_i])
        cp = c0 - BI
        piv_prev = tl.load(pivb + (i - 1) * BI + ci)
        qp = r0 + (i - 1) * BI + ci
        Linv_prev = ld(Q, o2(qp, qp, N))
        Ap = ld(P, o2(piv_prev, cols0, N))
        U = vsum(ex(Linv_prev, 2) * ex(Ap, 0), 1)  # (8, 8)
        Wn = ()
        for c in tl.static_range(NC):
            Lp = _chunk_ld(P, rws[c], cp + ci, c, N, LAYOUT)
            W = Ws[c]
            for t in tl.static_range(BI):
                lt = vsum(where(jb == t, Lp, 0.0), 1)
                ut = vsum(where(ib == t, U, 0.0), 0)
                W = W - ex(lt, 1) * ex(ut, 0)
            Wn = Wn + (W,)
        Ws = Wn
    Ut = fzeros(p, (BI, BI))
    piv_i = tl.zeros((BI,), tl.int32)
    if UNROLL:
        for j in tl.static_range(BI):
            Ws, Ut, piv_i, poss, unas, sign, logabs = _lu_step(
                j, i * BI + j, Ws, Ut, piv_i, poss, unas, sign, logabs, trs, offs
            )
    else:
        for j in range(0, BI):
            Ws, Ut, piv_i, poss, unas, sign, logabs = _lu_step(
                j, i * BI + j, Ws, Ut, piv_i, poss, unas, sign, logabs, trs, offs
            )
    for c in tl.static_range(NC):
        if DEAD[c]:
            # keep the dead rows above r0 intact (they hold the previous block's U
            # rows) and stay inside the matrix
            if _over(LAYOUT[c][0], LAYOUT[c][1], N):
                alive = (trs[c] >= 0) & (rws[c] < N)
            else:
                alive = trs[c] >= 0
            mst(P, o2(rws[c], cols0, N), Ws[c], alive[:, None])
        else:
            st(P, o2(rws[c], cols0, N), Ws[c])
        # pos is written for the dead rows too (their negative step-0 value keeps
        # them unassigned in the later inner panels)
        if _over(LAYOUT[c][0], LAYOUT[c][1], N):
            tl.store(posb + rws[c], poss[c], mask=rws[c] < N)
        else:
            tl.store(posb + rws[c], poss[c])
    tl.debug_barrier()
    write_sl(slb, sign, logabs)
    tl.store(pivb + i * BI + ci, r0 + piv_i)  # global pivot rows
    if ODD:
        # 16x16 unit-lower inverse of the L block of panels (i-1, i) -> Q diag (update
        # kernel + urow kernel)
        tl.debug_barrier()
        c16 = tl.arange(0, 2 * BI)
        piv16 = tl.load(pivb + (i - 1) * BI + c16)
        L16 = ld(P, o2(piv16, c0 - BI + c16, N))
        qd = r0 + (i - 1) * BI + c16
        st(Q, o2(qd, qd, N), unit_lower_inv(L16, p, 2 * BI, ROLLED))
        if i == BW // BI - 1:
            # the block's last panel: the rows no pivot took, in their new order
            srcb = src + bidx * N
            for c in tl.static_range(NC):
                tl.store(srcb + r0 + poss[c], r0 + trs[c], mask=unas[c])
    else:
        # 8x8 unit-lower inverse of L_ii (pivot rows) -> Q diag block (used by the next
        # inner panel's prologue)
        Lii = ld(P, o2(r0 + piv_i, cols0, N))
        qc = r0 + i * BI + ci
        st(Q, o2(qc, qc, N), unit_lower_inv(Lii, p, BI, ROLLED))


@triton.jit
def lu_inner(
    p,
    q,
    pos,
    sl,
    piv,
    blk,
    src,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    DEAD: tl.constexpr,
    ODD: tl.constexpr,
    UNROLL: tl.constexpr,
    ROLLED: tl.constexpr,
):
    """An inner panel on the state of the factorisation: P, Q, pos, sl, piv are
    updated in place, src is a fresh output (written by the block's last panel)."""
    _lu_inner(
        p, q, pos, sl, piv, blk, src, False, N, BW, LAYOUT, DEAD, ODD, UNROLL, ROLLED
    )


@triton.jit
def lu_inner_first(
    p,
    blk,
    q,
    pos,
    sl,
    piv,
    src,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    DEAD: tl.constexpr,
    UNROLL: tl.constexpr,
    ROLLED: tl.constexpr,
):
    """The first inner panel of a factorisation: Q, pos, sl, piv (and src) are
    fresh outputs, (sign, logabs) start from (1, 0)."""
    _lu_inner(
        p, q, pos, sl, piv, blk, src, True, N, BW, LAYOUT, DEAD, False, UNROLL, ROLLED
    )


# ----------------------------------------------------- inter-panel update
@triton.jit
def lu_update(
    p,
    q,
    piv,
    blk,
    N: tl.constexpr,
    BW: tl.constexpr,
    CH: tl.constexpr,
    LO: tl.constexpr,
    MID: tl.constexpr,
    HI: tl.constexpr,
    PREC: tl.constexpr,
    GUARD: tl.constexpr,
):
    """Right-looking update of inner panels [MID, HI) by the finished panels
    [LO, MID) (units of 8 columns), in place on CH rows of P per program:
    P[rows, target] -= L[rows, source] @ (L_ss^{-1} @ P[piv_source, target]),
    by block forward substitution over the 16-column sub-blocks of the source
    (K = 8 (MID - LO) in {16, 32, 64}). GUARD: the grid is a class size (latency
    mode) and the programs past the last row do nothing."""
    r0 = block_offset(blk)
    rc = r0 + tl.program_id(1) * CH
    if GUARD:
        if rc < N:
            _lu_update(p, q, piv, r0, rc, N, BW, CH, LO, MID, HI, PREC)
    else:
        _lu_update(p, q, piv, r0, rc, N, BW, CH, LO, MID, HI, PREC)


@triton.jit
def _lu_update(
    p,
    q,
    piv,
    r0,
    rc,
    N: tl.constexpr,
    BW: tl.constexpr,
    CH: tl.constexpr,
    LO: tl.constexpr,
    MID: tl.constexpr,
    HI: tl.constexpr,
    PREC: tl.constexpr,
):
    BI: tl.constexpr = INNER
    S: tl.constexpr = SUB
    KK: tl.constexpr = (MID - LO) * BI
    WD: tl.constexpr = (HI - MID) * BI
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    Q = at(q, bidx * (N * N))
    pivb = piv + bidx * BW + LO * BI
    rows = rc + tl.arange(0, CH)
    rvalid = rows < N
    rmask = rvalid[:, None]
    cs = tl.arange(0, S)
    c_lo = r0 + LO * BI
    cmid = r0 + MID * BI + tl.arange(0, WD)
    Us = ()
    for s in tl.static_range(KK // S):
        piv_s = tl.load(pivb + s * S + cs)
        R = ld(P, o2(piv_s, cmid, N))
        for t in tl.static_range(s):
            L_st = ld(P, o2(piv_s, c_lo + t * S + cs, N))
            R = R - dot(L_st, Us[t], PREC)
        qs = c_lo + s * S + cs
        Us = Us + (dot(ld(Q, o2(qs, qs, N)), R, PREC),)
    upd = dot(mld(P, o2(rows, c_lo + cs, N), rmask), Us[0], PREC)
    for s in tl.static_range(1, KK // S):
        Ws = mld(P, o2(rows, c_lo + s * S + cs, N), rmask)
        upd = upd + dot(Ws, Us[s], PREC)
    T = mld(P, o2(rows, cmid, N), rmask)
    # never write the pivot rows: other programs gather A from them (cross-program RAW
    # hazard otherwise)
    piv_src = tl.load(pivb + tl.arange(0, KK))
    hits = isum(rows[:, None] == piv_src[None, :], 1)
    keep = (hits == 0) & rvalid
    mst(P, o2(rows, cmid, N), T - upd, keep[:, None])


# ------------------------------------------------------------------ U rows
@triton.jit
def lu_urow(
    p,
    piv,
    q,
    blk,
    ut,
    N: tl.constexpr,
    BW: tl.constexpr,
    TN: tl.constexpr,
    PREC: tl.constexpr,
    GUARD: tl.constexpr,
):
    """U_k = L_kk^-1 A[pivot rows, cols] on TN trailing columns per program, by
    16-row block forward substitution: the pivot rows are gathered through piv and
    U goes to the rows [r0, r0 + BW) of Q. With ``ut`` (not None) the tiles are
    stored a second time, transposed, into the (N, BW) buffer the Mosaic trailing
    kernel reads (its tensor-core products take K-minor operands)."""
    r0 = block_offset(blk)
    c0 = r0 + BW + tl.program_id(1) * TN
    if GUARD:
        if c0 < N:
            _lu_urow(p, piv, q, ut, r0, c0, N, BW, TN, PREC)
    else:
        _lu_urow(p, piv, q, ut, r0, c0, N, BW, TN, PREC)


@triton.jit
def _lu_urow(
    p,
    piv,
    q,
    ut,
    r0,
    c0,
    N: tl.constexpr,
    BW: tl.constexpr,
    TN: tl.constexpr,
    PREC: tl.constexpr,
):
    S: tl.constexpr = SUB
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    Q = at(q, bidx * (N * N))
    pivb = piv + bidx * BW
    cs = tl.arange(0, S)
    cols = c0 + tl.arange(0, TN)
    cvalid = cols < N
    cmask = cvalid[None, :]
    Us = ()
    for i in tl.static_range(BW // S):
        rows_i = tl.load(pivb + i * S + cs)
        qi = r0 + i * S + cs
        R = mld(P, o2(rows_i, cols, N), cmask)
        for s in tl.static_range(i):
            Lis = ld(P, o2(rows_i, r0 + s * S + cs, N))
            R = R - dot(Lis, Us[s], PREC)
        Ui = dot(ld(Q, o2(qi, qi, N)), R, PREC)
        Us = Us + (Ui,)
        mst(Q, o2(qi, cols, N), Ui, cmask)
        if ut is not None:
            UT = at(ut, bidx * (N * BW))
            mst(UT, o2(cols, i * S + cs, BW), tr(Ui), cvalid[:, None])


# ------------------------------------------------------------ trailing GEMM
@triton.jit
def lu_gemm(
    p,
    q,
    src,
    blk,
    N: tl.constexpr,
    BW: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    NT: tl.constexpr,
    PREC: tl.constexpr,
    GUARD: tl.constexpr,
):
    """Trailing update C -= L U of NT consecutive TM x TN tiles of one column strip
    per program: C rows gathered from P through src, updated by L U (U in Q) and
    written compacted into Q. NT > 1 runs the tiles in a loop with the U strip
    loaded once, which lifts the occupancy-limited single-tile programs (122
    registers of gather pointers, 4 CTAs/SM on H200) to +7-15 % at n >= 256.
    GUARD: class grid (latency mode), the empty programs return."""
    r0 = block_offset(blk)
    i_base = tl.program_id(1) * (TM * NT)
    c0 = tl.program_id(2) * TN
    mrem = N - (r0 + BW)
    if GUARD:
        if (i_base < mrem) & (c0 < mrem):
            _lu_gemm(p, q, src, r0, i_base, c0, N, BW, TM, TN, NT, PREC)
    else:
        _lu_gemm(p, q, src, r0, i_base, c0, N, BW, TM, TN, NT, PREC)


@triton.jit
def _lu_gemm_tile(P, Q, srcb, Us, r0, i0, cols, cvalid, N, BW, TM, KW, PREC):
    s0 = r0 + BW
    rows = i0 + tl.arange(0, TM)
    ck = tl.arange(0, KW)
    rvalid = rows < N - s0
    mask = rvalid[:, None] & cvalid[None, :]
    srow = tl.load(srcb + s0 + rows, mask=rvalid, other=N - 1)
    C = mld(P, o2(srow, cols, N), mask)
    acc = dot(ld(P, o2(srow, r0 + ck, N)), Us[0], PREC)
    for k in tl.static_range(1, len(Us)):
        acc = acc + dot(ld(P, o2(srow, r0 + k * KW + ck, N)), Us[k], PREC)
    mst(Q, o2(s0 + rows, cols, N), C - acc, mask)


@triton.jit
def _lu_gemm(
    p,
    q,
    src,
    r0,
    i_base,
    c0,
    N: tl.constexpr,
    BW: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    NT: tl.constexpr,
    PREC: tl.constexpr,
):
    # K slices of at most 64 columns (Triton's dot collapses above K = 64): one
    # slice for b <= 64, two for the 128-block; the U strip is loaded once per
    # program
    KW: tl.constexpr = min(BW, 64)
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    Q = at(q, bidx * (N * N))
    srcb = src + bidx * N
    s0 = r0 + BW
    mrem = N - s0
    cj = tl.arange(0, TN)
    ck = tl.arange(0, KW)
    cvalid = (c0 + cj) < mrem
    cols = s0 + c0 + cj
    Us = ()
    for k in tl.static_range(BW // KW):
        Us = Us + (mld(Q, o2(r0 + k * KW + ck, cols, N), cvalid[None, :]),)
    if NT == 1:
        _lu_gemm_tile(P, Q, srcb, Us, r0, i_base, cols, cvalid, N, BW, TM, KW, PREC)
    else:
        # dynamic trip count: skip the fully masked tiles past the last row
        ntile = min(NT, (mrem - i_base + TM - 1) // TM)
        for t in range(0, ntile):
            i0 = tl.multiple_of(i_base + t * TM, TM)
            _lu_gemm_tile(P, Q, srcb, Us, r0, i0, cols, cvalid, N, BW, TM, KW, PREC)
