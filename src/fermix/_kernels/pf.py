"""The kernels of the blocked Parlett-Reid (fermix._pf; see there for the layout
invariant of the buffers): the pair-step panel on register tiles, in compacting or
swap row order, and the rank-2 update as one K = 32 GEMM over the lower-triangle
tiles with mirrored stores. As in kernels.lu the block offset is an operand."""

import triton
import triton.language as tl
from .field import (
    abs1,
    at,
    dot,
    ex,
    fone,
    fzeros,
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
from .lu import INNER, _over, argmax_chunks, block_offset, chunk_rows, o2

# pairs of an inner block
HALF = tl.constexpr(4)


@triton.jit
def _pmat(p):
    """The 8 x 8 matrix Pm of an inner block (h = g Pm^T turns its [tau | w] columns
    into [w | -tau]), in the real dtype of the parts p."""
    dt: tl.constexpr = p[0].dtype.element_ty
    ci = tl.arange(0, INNER)
    ib = ci[:, None]
    jb = ci[None, :]
    upper = (ib < HALF) & (jb == ib + HALF)
    lower = (ib >= HALF) & (jb == ib - HALF)
    return tl.where(upper, -1.0, tl.where(lower, 1.0, 0.0)).to(dt)


@triton.jit
def _pf_col(a, Gs, P, physb, GB, GT, geo, r0, N, BW, I, LAYOUT, IDENT):
    """Updated column a of the trailing matrix (all active rows, chunked): -row_a +
    the corrections of this inner block's earlier pairs (the register tiles Gs) and
    of the block's earlier inner blocks (gbufT rows, or gbuf itself without the
    transposed copy). geo = (rws, trs): the chunks' absolute rows and active-local
    row indices."""
    rws, trs = geo
    BI: tl.constexpr = INNER
    ci = tl.arange(0, BI)
    Pm = _pmat(P)
    # physical row of the active index a: a scalar gather from the (read-only) phys
    # map instead of a masked reduction over the tile (two fewer cross-warp
    # reductions per pair step)
    if IDENT:
        pr = r0 + a
    else:
        pr = tl.load(physb + r0 + a)
    g_parts = ()
    for c in tl.static_range(len(Gs)):
        g_parts = g_parts + (vsum(where(trs[c][:, None] == a, Gs[c], 0.0), 0),)
    g_a = vadd(g_parts)
    h_a = vsum(Pm * ex(g_a, 0), 1)
    hps = ()
    for ip in tl.static_range(I):
        if GT is not None:
            g_p = ld(GT, (ip * BI + ci) * N + (r0 + a))
        else:
            g_p = ld(GB, (r0 + a) * BW + ip * BI + ci)
        hps = hps + (vsum(Pm * ex(g_p, 0), 1),)
    cols = ()
    for c in tl.static_range(len(Gs)):
        # (a constant assigned to a plain name would become a tensor: the overhang
        # test is spelled out where it decides)
        if _over(LAYOUT[c][0], LAYOUT[c][1], N):
            col = -mld(P, pr * N + rws[c], rws[c] < N)
        else:
            col = -ld(P, pr * N + rws[c])
        col = col + vsum(Gs[c] * ex(h_a, 0), 1)
        for ip in tl.static_range(I):
            if GT is not None:
                if _over(LAYOUT[c][0], LAYOUT[c][1], N):
                    Gt = mld(GT, o2(ip * BI + ci, rws[c], N), (rws[c] < N)[None, :])
                else:
                    Gt = ld(GT, o2(ip * BI + ci, rws[c], N))
                col = col + vsum(Gt * ex(hps[ip], 1), 0)
            else:
                if _over(LAYOUT[c][0], LAYOUT[c][1], N):
                    Gi = mld(GB, o2(rws[c], ip * BI + ci, BW), (rws[c] < N)[:, None])
                else:
                    Gi = ld(GB, o2(rws[c], ip * BI + ci, BW))
                col = col + vsum(Gi * ex(hps[ip], 0), 1)
        cols = cols + (col,)
    return cols


@triton.jit
def _pf_parity(
    srcb, physnb, posnb, phys, geo, state, r0, N, BW, LAYOUT, IDENT, FACTORS
):
    """Compacting order of the next block: stores src (compact-next index -> this
    block's index; with FACTORS also the pair rows' final positions), physn
    (compact-next -> physical row of X_k) and posn (the inverse map); returns the
    parity (a bool: odd) of the permutation [assigned rows in assignment order,
    unassigned rows in index order]. state = (actives, unas, ranks)."""
    rws, trs = geo
    actives, unas, ranks = state
    cb = tl.arange(0, BW)
    inv1 = 0
    ordb = tl.zeros((BW,), tl.int32)
    cnt_a = 0
    cnt_u = 0
    s0 = r0 + BW
    for c in tl.static_range(len(trs)):
        if IDENT:
            physv = r0 + trs[c]
        elif _over(LAYOUT[c][0], LAYOUT[c][1], N):
            physv = tl.load(phys + rws[c], mask=rws[c] < N)
        else:
            physv = tl.load(phys + rws[c])
        assigned = actives[c] & (~unas[c])
        rank_a = tl.cumsum(assigned.to(tl.int32), axis=0) - 1 + cnt_a
        rank_u = tl.cumsum(unas[c].to(tl.int32), axis=0) - 1 + cnt_u
        inv1 = inv1 + tl.sum(tl.where(assigned, trs[c] - rank_a, 0), axis=0)
        hit = (rank_a[None, :] == cb[:, None]) & assigned[None, :]
        ordb = ordb + tl.sum(tl.where(hit, ranks[c][None, :], 0), axis=1)
        cnt_a = cnt_a + isum(assigned, 0)
        cnt_u = cnt_u + isum(unas[c], 0)
        tl.store(srcb + s0 + rank_u, r0 + trs[c], mask=unas[c])
        tl.store(physnb + s0 + rank_u, physv, mask=unas[c])
        posn = tl.where(unas[c], s0 + rank_u, -1)
        if _over(LAYOUT[c][0], LAYOUT[c][1], N):
            tl.store(posnb + rws[c], posn, mask=rws[c] < N)
        else:
            tl.store(posnb + rws[c], posn)
        if FACTORS:
            # final position r0 + rank of the pair rows (a: 2 sg, p: 2 sg + 1)
            tl.store(srcb + r0 + ranks[c], r0 + trs[c], mask=assigned)
    pair = (cb[:, None] < cb[None, :]) & (ordb[:, None] > ordb[None, :])
    inv2 = isum(isum(pair, 1), 0)
    return ((inv1 + inv2) % 2) == 1


@triton.jit
def _pf_swap_order(srcb, physnb, geo, state, r0, BW, FACTORS):
    """The row order of the next block for the swap-order panel (see _pf_panel,
    SWAP) from the panel's row masks, and its parity (a bool: odd). Order: the pair
    rows in assignment order on the block's first BW positions, every other row in
    place, except that the positions the pair rows leave past the head are taken,
    in order, by the head rows that no pair used. Stores src (next position -> this
    block's row; with FACTORS also the pair rows' final positions) and, in
    physn[r0:r0 + BW], the slot table of the displaced rows for the kernels that
    move them: slot j < BW / 2 holds the j-th open position and slot BW / 2 + j the
    head row that takes it, both -1 past the last one."""
    rws, trs = geo
    actives, unas, ranks = state
    s0 = r0 + BW
    HB: tl.constexpr = BW // 2
    cb = tl.arange(0, BW)
    tl.store(physnb + r0 + cb, tl.full((BW,), -1, tl.int32))
    tl.debug_barrier()
    # the positions that open past the head, in order
    cnt_h = 0
    for c in tl.static_range(len(trs)):
        hole = actives[c] & (~unas[c]) & (trs[c] >= BW)
        rank_h = tl.cumsum(hole.to(tl.int32), axis=0) - 1 + cnt_h
        slot = r0 + tl.where(hole, rank_h, 0)
        tl.store(physnb + slot, r0 + trs[c], mask=hole)
        cnt_h = cnt_h + isum(hole, 0)
    tl.debug_barrier()
    inv = 0
    ordb = tl.zeros((BW,), tl.int32)
    cnt_a = 0
    cnt_l = 0
    for c in tl.static_range(len(trs)):
        asg = actives[c] & (~unas[c])
        rank_a = tl.cumsum(asg.to(tl.int32), axis=0) - 1 + cnt_a
        hit = (rank_a[None, :] == cb[:, None]) & asg[None, :]
        ordb = ordb + tl.sum(tl.where(hit, ranks[c][None, :], 0), axis=1)
        cnt_a = cnt_a + isum(asg, 0)
        # an unused head row lands past every pair row: one inversion per pair row
        # above it (its pairs with the rows that stay in place cancel mod 2 against
        # those of the pair row whose position it takes)
        left = unas[c] & (trs[c] < BW)
        rank_l = tl.cumsum(left.to(tl.int32), axis=0) - 1 + cnt_l
        slot = r0 + tl.where(left, rank_l, 0)
        dst = tl.load(physnb + slot, mask=left, other=0)
        dst = tl.where(left, dst, s0)
        inv = inv + tl.sum(tl.where(left, BW - (trs[c] - rank_l), 0), axis=0)
        cnt_l = cnt_l + isum(left, 0)
        tl.store(srcb + rws[c], r0 + trs[c], mask=unas[c] & (trs[c] >= BW))
        tl.store(srcb + dst, r0 + trs[c], mask=left)
        tl.store(physnb + slot + HB, r0 + trs[c], mask=left)
        if FACTORS:
            # final position r0 + rank of the pair rows (a: 2 sg, p: 2 sg + 1)
            tl.store(srcb + r0 + ranks[c], r0 + trs[c], mask=asg)
    # inversions among the pair rows: assignment order against index order
    pair = (cb[:, None] < cb[None, :]) & (ordb[:, None] > ordb[None, :])
    return ((inv + isum(isum(pair, 1), 0)) % 2) == 1


@triton.jit
def _pf_panel(
    p,
    phys,
    sl,
    blk,
    outs,
    FIRST: tl.constexpr,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    IDENT: tl.constexpr,
    SWAP: tl.constexpr,
):
    """Parlett-Reid block step on the m = N - r0 active indices, held as register
    chunks (LAYOUT as in kernels.lu.chunk_rows: rows above r0 are dead, rows past N
    -- a latency-mode tile overhanging the matrix -- are masked). Row a of the
    current matrix is X[phi(a), :] (phys; IDENT: the rows are in the block's own
    order); columns are compact. The tau / w vectors are kept in G (m x 8 per
    inner block) and stored as rows of gbuf / gbufT for the update kernel and the
    later inner blocks. outs = (src, physn, posn, gbuf, gbufT, d, par): gbufT is
    None in the latency mode (its store is a register-tile transpose through
    shared memory, 256 KB for an 8192-row tile; the corrections then read the
    (h, 8) gbuf tiles instead: the same 8-term sums).

    With d and par (not None: the gradient's run) the kernel also leaves what
    fermix._pfinv assembles P S P^T = L T L^T from: each pair's pivot in d
    (B, BW / 2), the block's permutation parity in par (B, 1) and, in src, the
    pair rows' final positions (src[r0 + rank] = block index of the row). A plain
    forward passes None and skips those stores -- its panels are 3-20 % faster for
    it (a masked scatter over the tile's rows per block, a store per pair step) --
    while every operation on the matrix is the same, so the two runs agree bit for
    bit.

    SWAP (for the Mosaic trailing update, which needs contiguous tiles; with
    IDENT) orders the next block by a swap instead of a compaction: a row past the
    block's first BW positions that no pair used keeps its position, and the
    positions the pair rows leave there are taken, in order, by the head rows that
    no pair used. The pair steps -- pivots, tau, w -- are the same; what changes is
    the row map src (the identity past s0 except at those positions), the parity,
    and the outputs: physn[r0:r0 + BW] holds the slot table of the displaced rows
    (see _pf_swap_order) and posn is unused. FIRST: the first block, whose
    (sign, logabs) start from (1, 0)."""
    src, physn, posn, gbuf, gbufT, dout, par = outs
    K: tl.constexpr = len(p)
    NC: tl.constexpr = len(LAYOUT)
    BI: tl.constexpr = INNER
    HI: tl.constexpr = HALF
    r0 = block_offset(blk)
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    GB = at(gbuf, bidx * (N * BW))
    FACTORS: tl.constexpr = dout is not None
    slb = sl + bidx * (K + 1)
    srcb = src + bidx * N
    physnb = physn + bidx * N
    if IDENT:
        physb = None
    else:
        physb = phys + bidx * N
    if gbufT is None:
        GT = None
    else:
        GT = at(gbufT, bidx * (BW * N))
    if FIRST:
        write_sl(slb, fone(p), 0.0)  # sign = 1, logabs = 0
    m = N - r0
    ci = tl.arange(0, BI)
    jb = ci[None, :]
    rws, trs, offs = chunk_rows(r0, LAYOUT)
    geo = (rws, trs)
    # rows above r0 (negative index) are dead padding, rows past N do not exist
    actives = ()
    ranks = ()
    for c in tl.static_range(NC):
        if _over(LAYOUT[c][0], LAYOUT[c][1], N):
            actives = actives + ((trs[c] >= 0) & (rws[c] < N),)
        else:
            actives = actives + (trs[c] >= 0,)
        ranks = ranks + (tl.full((LAYOUT[c][1],), -1, tl.int32),)
    unas = actives
    sign, logabs = read_sl(slb, K)
    for i in tl.static_range(BW // BI):
        Gs = ()
        for c in tl.static_range(NC):
            Gs = Gs + (fzeros(p, (LAYOUT[c][1], BI)),)
        for s in range(0, HI):
            sg = i * HI + s
            # a = the lowest unassigned row, p = the largest corrected entry of its
            # column among the other unassigned rows
            a = tl.min(tl.where(unas[0], trs[0], m), axis=0)
            for c in tl.static_range(1, NC):
                a = tl.minimum(a, tl.min(tl.where(unas[c], trs[c], m), axis=0))
            col_a = _pf_col(a, Gs, P, physb, GB, GT, geo, r0, N, BW, i, LAYOUT, IDENT)
            cands = ()
            for c in tl.static_range(NC):
                cand = tl.where(unas[c] & (trs[c] != a), abs1(col_a[c]), -1.0)
                cands = cands + (cand,)
            pp = argmax_chunks(cands, offs)
            # M[a, p]
            dparts = ()
            for c in tl.static_range(NC):
                dparts = dparts + (vsum(where(trs[c] == pp, col_a[c], 0.0), 0),)
            d = -vadd(dparts)
            col_p = _pf_col(pp, Gs, P, physb, GB, GT, geo, r0, N, BW, i, LAYOUT, IDENT)
            inv = recip(d)  # zero pivot guard
            nG = ()
            nun = ()
            nrk = ()
            for c in tl.static_range(NC):
                nm = unas[c] & (trs[c] != a) & (trs[c] != pp)
                # columns s and 4 + s of G: the tau and w vectors of this pair step
                tau = ex(where(nm, -(col_a[c] * inv), 0.0), 1)
                w = ex(-where(nm, col_p[c], 0.0), 1)
                nG = nG + (where(jb == s, tau, where(jb == HI + s, w, Gs[c])),)
                nun = nun + (nm,)
                rk = tl.where(trs[c] == pp, 2 * sg + 1, ranks[c])
                nrk = nrk + (tl.where(trs[c] == a, 2 * sg, rk),)
            Gs = nG
            unas = nun
            ranks = nrk
            sign = sign * unit(d)
            logabs = logabs + tl.log(mag(d))
            if FACTORS:
                st(at(dout, bidx * (BW // 2)), sg, d)
        for c in tl.static_range(NC):
            g_off = o2(rws[c], i * BI + ci, BW)
            if _over(LAYOUT[c][0], LAYOUT[c][1], N):
                inb = rws[c] < N
                mst(GB, g_off, Gs[c], inb[:, None])
                if GT is not None:
                    mst(GT, o2(i * BI + ci, rws[c], N), tr(Gs[c]), inb[None, :])
            else:
                st(GB, g_off, Gs[c])
                if GT is not None:
                    st(GT, o2(i * BI + ci, rws[c], N), tr(Gs[c]))
        tl.debug_barrier()
    state = (actives, unas, ranks)
    if SWAP:
        odd = _pf_swap_order(srcb, physnb, geo, state, r0, BW, FACTORS)
    else:
        posnb = posn + bidx * N
        odd = _pf_parity(
            srcb, physnb, posnb, physb, geo, state, r0, N, BW, LAYOUT, IDENT, FACTORS
        )
    sign = sign * tl.where(odd, -1.0, 1.0)
    write_sl(slb, sign, logabs)
    if FACTORS:
        tl.store(par + bidx, tl.where(odd, 1, 0))


@triton.jit
def pf_panel(
    p,
    phys,
    sl,
    blk,
    src,
    physn,
    posn,
    gbuf,
    gbufT,
    dout,
    par,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    IDENT: tl.constexpr,
    SWAP: tl.constexpr,
):
    """The panel of a block after the first: sl is updated in place, the rest are
    fresh outputs (see _pf_panel)."""
    outs = (src, physn, posn, gbuf, gbufT, dout, par)
    _pf_panel(p, phys, sl, blk, outs, False, N, BW, LAYOUT, IDENT, SWAP)


@triton.jit
def pf_panel_first(
    p,
    blk,
    sl,
    src,
    physn,
    posn,
    gbuf,
    gbufT,
    dout,
    par,
    N: tl.constexpr,
    BW: tl.constexpr,
    LAYOUT: tl.constexpr,
    SWAP: tl.constexpr,
):
    """The panel of the first block: the rows are in order (no phys map) and sl is
    a fresh output too."""
    outs = (src, physn, posn, gbuf, gbufT, dout, par)
    _pf_panel(p, None, sl, blk, outs, True, N, BW, LAYOUT, True, SWAP)


# ------------------------------------------------------- mirrored rank-2 update
@triton.jit
def _pf_update_tile(P, GB, Q, srcb, physnb, HcT, srcj, cvalid, r0, i0, j0, cfg):
    """One TM x TN tile (rows from i0, columns from j0 in the next block's compact
    numbering) of M'' = M_upd[src_i, src_j], stored twice."""
    N: tl.constexpr = cfg[0]
    BW: tl.constexpr = cfg[1]
    TM: tl.constexpr = cfg[2]
    TN: tl.constexpr = cfg[3]
    PREC: tl.constexpr = cfg[4]
    s0 = r0 + BW
    mrem = N - s0
    ri = tl.arange(0, TM)
    cj = tl.arange(0, TN)
    rvalid = (i0 + ri) < mrem
    srci = tl.load(srcb + s0 + i0 + ri, mask=rvalid, other=N - 1)
    Gs = ld(GB, o2(srci, tl.arange(0, BW), BW))  # (TM, BW)
    phys = tl.load(physnb + s0 + i0 + ri, mask=rvalid, other=N - 1)
    C = ld(P, o2(phys, srcj, N))  # (TM, TN) 2-D gather
    out = C + dot(Gs, HcT, PREC)  # M''[i, j]
    if TM == TN:
        # diagonal tiles: make the tile exactly skew-symmetric (lower part
        # authoritative) so the primary and mirror stores agree bit-for-bit and the
        # stored matrix stays exactly skew (the panel reads columns as rows)
        skew = where(ri[:, None] >= cj[None, :], out, -tr(out))
        out = where(i0 == j0, skew, out)
    mask = rvalid[:, None] & cvalid[None, :]
    maskT = cvalid[:, None] & rvalid[None, :]
    mst(Q, o2(srcj, s0 + i0 + ri, N), -tr(out), maskT)
    mst(Q, o2(srci, s0 + j0 + cj, N), out, mask)


@triton.jit
def _pf_update(p, gbuf, gbufT, src, physn, q, r0, i_start, j0, cfg, NT: tl.constexpr):
    N: tl.constexpr = cfg[0]
    BW: tl.constexpr = cfg[1]
    TM: tl.constexpr = cfg[2]
    TN: tl.constexpr = cfg[3]
    BI: tl.constexpr = INNER
    bidx = tl.program_id(0).to(tl.int64)
    P = at(p, bidx * (N * N))
    Q = at(q, bidx * (N * N))
    GB = at(gbuf, bidx * (N * BW))
    srcb = src + bidx * N
    physnb = physn + bidx * N
    s0 = r0 + BW
    mrem = N - s0
    cj = tl.arange(0, TN)
    cvalid = (j0 + cj) < mrem
    srcj = tl.load(srcb + s0 + j0 + cj, mask=cvalid, other=N - 1)
    cb = tl.arange(0, BW)
    within = cb % BI
    perm = tl.where(within < HALF, cb + HALF, cb - HALF)
    sgn = tl.where(within < HALF, -1.0, 1.0).to(p[0].dtype.element_ty)
    # (BW, TN) gather of H^T (from the transposed copy, or from gbuf itself)
    if gbufT is not None:
        HcT = sgn[:, None] * ld(at(gbufT, bidx * (BW * N)), o2(perm, srcj, N))
    else:
        HcT = sgn[:, None] * ld(GB, srcj[None, :] * BW + perm[:, None])
    if NT == 1:
        _pf_update_tile(P, GB, Q, srcb, physnb, HcT, srcj, cvalid, r0, i_start, j0, cfg)
    else:
        # dynamic trip count: skip the fully masked tiles past the last row
        ntile = min(NT, (mrem - i_start + TM - 1) // TM)
        for t in range(0, ntile):
            i0 = tl.multiple_of(i_start + t * TM, TM)
            _pf_update_tile(P, GB, Q, srcb, physnb, HcT, srcj, cvalid, r0, i0, j0, cfg)


@triton.jit
def pf_update(
    p,
    gbuf,
    gbufT,
    src,
    physn,
    q,
    blk,
    out,
    N: tl.constexpr,
    BW: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    NT: tl.constexpr,
    PREC: tl.constexpr,
    SKIP: tl.constexpr,
    GUARD: tl.constexpr,
):
    """Lower-triangle tiles (compact-next i >= j) of M'' = M_upd[src_i, src_j];
    stored twice into X_{k+1}: X_{k+1}[src_j, i] = -M''[i, j] (transposed) and
    X_{k+1}[src_i, j] = M''[i, j] (mirror). Each program handles NT consecutive row
    tiles of one column strip (a loop for NT > 1), so the gathered H^T strip is
    built once per program; with SKIP the row tiles start at the diagonal tile.
    X_{k+1} is q, updated in place, or -- q None: the first block, which has no
    second buffer yet -- the fresh output ``out``. gbufT None (latency mode): the
    H^T strip is gathered from gbuf. GUARD: class grid, the strips past the last
    column are empty."""
    r0 = block_offset(blk)
    mrem = N - (r0 + BW)
    j0 = tl.program_id(2) * TN
    i_prog = tl.program_id(1) * (TM * NT)
    cfg: tl.constexpr = (N, BW, TM, TN, PREC)
    if SKIP:
        i_start = tl.multiple_of((j0 // TM) * TM + i_prog, TM)
        if GUARD:
            live = (i_start < mrem) & (j0 < mrem)
        else:
            live = i_start < mrem
        if live:
            if q is None:
                _pf_update(p, gbuf, gbufT, src, physn, out, r0, i_start, j0, cfg, NT)
            else:
                _pf_update(p, gbuf, gbufT, src, physn, q, r0, i_start, j0, cfg, NT)
    else:
        i_start = tl.multiple_of(i_prog, TM)
        if q is None:
            _pf_update(p, gbuf, gbufT, src, physn, out, r0, i_start, j0, cfg, NT)
        else:
            _pf_update(p, gbuf, gbufT, src, physn, q, r0, i_start, j0, cfg, NT)
