"""Blocked Parlett-Reid tridiagonalisation with partial pivoting for slogpf: pair steps
in register tiles, rank-2 updates as one K=32 GEMM over the lower-triangle tiles with
mirrored stores. Matrix buffers are parts (see _field). The kernels are the Triton
functions of fermix._kernels.pf; this module holds their launchers and the driver."""

import jax.numpy as jnp
from ._common import (
    BLOCK,
    INNER,
    _panel_layout,
    _lat_warps,
    _Blk,
    _per_class,
    _embed,
    _panel_warps,
    _skew_pad,
    _tune,
)
from ._lu import _sl_sign
from ._mgpu import _pf_mgpu_call, mgpu_layout
from ._triton import Aux, InOut, Out, _tcall, kernels, outs

# ============================================================ pfaffian kernels
# Layout invariant per block k (u, v in the block's compact numbering [r0, n)):
#     X_k[phi_k(u), v] = M'_k[u, v]     rows physically permuted by phi_k
#                                       (= src_{k-1}), columns compact.
# The panel reads row a as X_k[phi_k(a), :]; the update computes the lower-triangle
# tiles of M''[i, j] = M_upd[src_k(i), src_k(j)] and stores X_{k+1}[src_j, i] = -M''[i,
# j] and X_{k+1}[src_i, j] = M''[i, j] (skew symmetry), so no separate column-compaction
# pass is needed.


@_per_class
def _pf_panel_call(
    P,
    phys,
    sl,
    *,
    fld,
    blk,
    b,
    layout,
    num_warps,
    fresh,
    factors=False,
    ident=False,
    swap=False,
):
    """The panel of a block (kernels.pf.pf_panel): [sl, src, physn, posn, gbuf] and,
    outside the latency mode, the transposed copy gbufT; factors=True appends the
    pivots (B, b/2) and the parity (B, 1) and completes src for the pair rows (the
    gradient's run; the forward's kernel skips those stores). layout: the row
    chunks (_common._panel_layout). fresh: the first block (sl is allocated, phys
    unused); ident: the rows of P are in the block's own order (always so for the
    first block; phys is then unused); swap: the swap-order outputs."""
    B, n, _ = P[0].shape
    idx_n = Out((B, n), jnp.int32)
    tail = [idx_n, idx_n, idx_n, outs(fld, (B, n, b))]
    # the transposed copy (see kernels.pf._pf_panel): not in the latency mode
    tail.append(None if blk.lat else outs(fld, (B, b, n)))
    if factors:
        tail += [outs(fld, (B, b // 2)), Out((B, 1), jnp.int32)]
    else:
        tail += [None, None]
    consts = dict(N=n, BW=b, LAYOUT=tuple(layout), SWAP=swap)
    K = kernels("pf")
    if fresh:
        args = [P, Aux(blk.blk), Out((B, fld.k + 1), fld.real), *tail]
        return _tcall(K.pf_panel_first, args, (B,), consts, num_warps=num_warps)
    args = [P, phys, InOut(sl), Aux(blk.blk), *tail]
    consts.update(IDENT=ident)
    return _tcall(K.pf_panel, args, (B,), consts, num_warps=num_warps)


@_per_class
def _pf_update_call(
    P,
    gbuf,
    gbufT,
    src,
    physn,
    Q,
    *,
    fld,
    blk,
    b,
    tm,
    tn,
    prec,
    num_warps,
    fresh,
    skip,
    nt=1,
):
    """The mirrored rank-2 update of a block (kernels.pf.pf_update) into Q, or,
    fresh (no Q yet), into a new buffer; gbufT None: the latency mode."""
    B, n, _ = P[0].shape
    mrem = blk.mp - b
    nrt = -(-mrem // tm)
    nct = -(-mrem // tn)
    if not blk.lat:
        nt = min(nt, nrt)  # latency mode: the dynamic trip count handles short strips
    nrt = -(-nrt // nt)
    consts = dict(N=n, BW=b, TM=tm, TN=tn, NT=nt, PREC=prec, SKIP=skip)
    consts.update(GUARD=blk.lat)
    grid = (B, blk.grid(nrt), blk.grid(nct))
    args = [P, gbuf, gbufT, src, physn]
    if fresh:
        args += [None, Aux(blk.blk), outs(fld, (B, n, n))]
    else:
        args += [InOut(Q), Aux(blk.blk), None]
    kernel = kernels("pf").pf_update
    return _tcall(kernel, args, grid, consts, num_warps=num_warps)[0]


def _pf_core(A, n, fld, prec, upd_warps=None):
    """Blocked Parlett-Reid of the skew-symmetric (B, n, n) batch given as parts;
    returns (sign, logabs) as jnp arrays (sign complex for complex fields).
    upd_warps=None selects the architecture table (_common.Tune)."""
    sign, logabs, _ = _pf_run(A, n, fld, prec, upd_warps, False)
    return sign, logabs


def _pf_core_factors(A, n, fld, prec, upd_warps=None):
    """_pf_core plus the raw material of the block LDL^T P S P^T = L D L^T for the
    gradient (see _pfinv._pf_parts): per block the tau / w buffer gbuf (B, N, b), the
    row map src (final-or-next index -> block index), the pivots (B, b/2) and the
    permutation parity (B, 1), plus b and N. The same arithmetic as the plain forward
    (its kernels only store more), so (sign, logabs) are bit-identical to it."""
    sign, logabs, fac = _pf_run(A, n, fld, prec, upd_warps, True)
    assert fac is not None
    return sign, logabs, fac


def _pf_run(A, n, fld, prec, upd_warps, factors):
    t = _tune(fld.kind)
    tm, tn = t.pf_tm, t.pf_tn
    upd_warps = t.pf_upd_warps if upd_warps is None else upd_warps
    nt = t.pf_upd_nt
    b, bi = BLOCK, INNER
    lat = n > t.latency_min_n  # see Tune.latency_min_n
    P, nb = _embed(A, n, _skew_pad, fld)
    N = P[0].shape[1]
    Q = sl = gbuf = gbufT = phys = None
    ident = True  # the rows of P are in the block's own order (phi = identity)
    gbufs, srcs, ds, pars = [], [], [], []
    for k in range(nb):
        r0 = k * b
        last = k == nb - 1
        m = N - r0
        # (tm, tn, slots) of the Mosaic trailing kernel (the swap-order block: the
        # trailing matrix stays in place order), None for the Triton update. The
        # Mosaic blocks come first, so they always find the rows in order.
        mgpu = None if last else mgpu_layout(m - b, b, fld, prec, t, pf=True)
        chunks = (t.pf_chunk_cost, t.pf_max_chunk, t.pf_split_above)
        layout, _ = _panel_layout(m, r0, N, lat, *chunks)
        if lat:
            pw = _lat_warps(layout[0][1], t, pf=True)
        else:
            pw = _panel_warps(sum(h for _, h in layout), t, pf=True)
        blk = _Blk(r0, lat, layout[0][1] if lat else m)
        panel_kw = dict(fld=fld, b=b, layout=layout, num_warps=pw)
        upd_kw = dict(fld=fld, b=b, tm=tm, tn=tn, prec=prec)
        upd_kw.update(num_warps=upd_warps, nt=nt)
        swap = mgpu is not None
        outs_ = _pf_panel_call(
            P,
            phys,
            sl,
            blk=blk,
            fresh=(k == 0),
            factors=factors,
            ident=ident,
            swap=swap,
            **panel_kw,
        )
        sl, src, physn, posn, gbuf = outs_[:5]
        del posn  # the inverse map: written for whoever needs it, unused here
        gbufT = None if lat else outs_[5]  # no transposed copy in the latency mode
        no = 5 if lat else 6
        if factors:
            gbufs.append(gbuf)
            srcs.append(src)
            ds.append(outs_[no])
            pars.append(outs_[no + 1])
        if mgpu is not None:
            # dynamic block offsets in both regimes: the update's two kernels then
            # differ in their operands only, and the blocks of one grid class share
            # one compiled kernel. physn is the swap panel's slot table.
            ublk = blk if lat else _Blk(r0, True, m)
            mgpu_kw = dict(fld=fld, blk=ublk, b=b, bi=bi, layout=mgpu)
            mgpu_kw.update(nt=t.lu_mgpu_nt, tn=tn, num_warps=upd_warps)
            Q, P = _pf_mgpu_call(P, Q, gbuf, src, physn, **mgpu_kw)
        elif not last:
            upd_args = (P, gbuf, gbufT, src, physn, Q)
            Q = _pf_update_call(
                *upd_args, blk=blk, fresh=Q is None, skip=True, **upd_kw
            )
            ident = False
        P, Q = Q, P
        phys = src  # phi_{k+1} = src_k (unused while the rows are in order)
    assert sl is not None  # nb >= 1: the panel kernel always ran
    sign, logabs = _sl_sign(sl, fld), sl[:, fld.k]
    if factors:
        return sign, logabs, (gbufs, srcs, ds, pars, b, N)
    return sign, logabs, None
