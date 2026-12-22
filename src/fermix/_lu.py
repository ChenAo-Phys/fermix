"""Blocked LU with partial pivoting for slogdet: 1-warp register-resident inner panels,
4-warp tensor-core inter-panel update / U-row / trailing GEMM kernels, ping-pong
buffers, virtual pivots. With factors=True, _lu_core also returns what _inverse needs
to rebuild the packed LU. All matrix buffers are *parts* (tuples of real component
arrays, see _field): one component for float32 / float64, (re, im) for complex64 /
complex128. The kernels are the Triton functions of fermix._kernels.lu; this module
holds their launchers and the driver."""

import jax.numpy as jnp
from jax import lax
from ._common import (
    INNER,
    _next_pow2,
    _panel_layout,
    _lat_warps,
    _Blk,
    _per_class,
    _embed,
    _eye_pad,
    _panel_warps,
    _lu_block,
    _tune,
)
from ._mgpu import _gemm_mgpu_call, mgpu_layout
from ._triton import Aux, InOut, Out, _tcall, kernels, outs

# ----------------------------------------------------------------------- calls
# _per_class: in the latency mode the blocks of one tile class share the traced and
# lowered call (the launchers take arrays, blk and hashable static keywords)


@_per_class
def _inner_call(
    P,
    Q,
    pos,
    sl,
    piv,
    *,
    fld,
    blk,
    odd,
    b,
    layout,
    dead,
    num_warps,
    unroll_steps,
    rolled,
    fresh=False,
):
    """An inner panel of the block: (P, Q, pos, sl, piv, src). blk: the block with
    the panel's index (_Blk.panel), odd: the parity of that index (the one thing
    about it a panel kernel is compiled for). layout, dead: the row chunks
    (_common._panel_layout). rolled: the kernel's triangular inverses as loops.
    fresh=True: Q, pos, sl, piv are allocated as uninitialized outputs (first call
    only); src always is (the block's last panel writes it)."""
    B, n, _ = P[0].shape
    consts = dict(N=n, BW=b, LAYOUT=tuple(layout), DEAD=tuple(dead))
    consts.update(UNROLL=unroll_steps, ROLLED=rolled)
    idx_n = Out((B, n), jnp.int32)
    K = kernels("lu")
    if fresh:
        assert not odd
        state = [outs(fld, (B, n, n)), idx_n, Out((B, fld.k + 1), fld.real)]
        state.append(Out((B, b), jnp.int32))
        args = [InOut(P), Aux(blk.blk), *state, idx_n]
        return _tcall(K.lu_inner_first, args, (B,), consts, num_warps=num_warps)
    state = [InOut(P), InOut(Q), InOut(pos), InOut(sl), InOut(piv)]
    args = [*state, Aux(blk.blk), idx_n]
    consts.update(ODD=odd)
    return _tcall(K.lu_inner, args, (B,), consts, num_warps=num_warps)


@_per_class
def _update_call(P, Q, piv, *, fld, blk, b, bi, ch, prec, num_warps, lo, mid, hi):
    del fld, bi
    B, n, _ = P[0].shape
    m = blk.mp
    ch = min(ch, _next_pow2(m))
    consts = dict(N=n, BW=b, CH=ch, LO=lo, MID=mid, HI=hi, PREC=prec, GUARD=blk.lat)
    grid = (B, blk.grid(-(-m // ch)))
    args = [InOut(P), Q, piv, Aux(blk.blk)]
    kernel = kernels("lu").lu_update
    return _tcall(kernel, args, grid, consts, num_warps=num_warps)[0]


@_per_class
def _urow_call(P, piv, Q, *, fld, blk, b, tn, prec, num_warps, ut):
    """The U_k rows of the block into Q; returns (Q, UT), UT being U_k^T as a fresh
    (B, n, b) buffer (rows [r0 + b, n) written) with ``ut`` and None without."""
    B, n, _ = P[0].shape
    nct = -(-(blk.mp - b) // tn)
    consts = dict(N=n, BW=b, TN=tn, PREC=prec, GUARD=blk.lat)
    args = [P, piv, InOut(Q), Aux(blk.blk), outs(fld, (B, n, b)) if ut else None]
    grid = (B, blk.grid(nct))
    res = _tcall(kernels("lu").lu_urow, args, grid, consts, num_warps=num_warps)
    return res[0], (res[1] if ut else None)


@_per_class
def _gemm_call(
    P, Q, src, *, fld, blk, b, tm, tn, prec, num_warps, nt=1, stages=1, regs=0
):
    del fld
    B, n, _ = P[0].shape
    mrem = blk.mp - b
    nrt = -(-mrem // tm)
    if not blk.lat:
        nt = min(nt, nrt)  # latency mode: the dynamic trip count handles short strips
    consts = dict(N=n, BW=b, TM=tm, TN=tn, NT=nt, PREC=prec, GUARD=blk.lat)
    grid = (B, blk.grid(-(-nrt // nt)), blk.grid(-(-mrem // tn)))
    args = [P, InOut(Q), src, Aux(blk.blk)]
    kernel = kernels("lu").lu_gemm
    launch = dict(num_warps=num_warps, num_stages=stages, regs=regs)
    return _tcall(kernel, args, grid, consts, **launch)[0]


def _update_schedule(nin):
    """Inter-panel updates of the recursive right-looking block: {i: [(lo, mid, hi),
    ...]} in units of inner panels, applied after inner panel i -- a group of g panels
    factors its first half, updates its second half by it (K = 4 g columns) and
    factors the second half; consecutive panels (g = 2) are handled by the odd
    panel's prologue. nin = 8 gives (0, 2, 4) after panel 1, (0, 4, 8) after 3,
    (4, 6, 8) after 5; nin = 16 adds the K = 64 level (0, 8, 16) after panel 7."""
    sched: dict = {}

    def rec(a, g):
        if g <= 2:
            return
        h = g // 2
        rec(a, h)
        sched.setdefault(a + h - 1, []).append((a, a + h, a + g))
        rec(a + h, h)

    rec(0, nin)
    return sched


def _lu_core(A, n, fld, prec, unroll_steps, block=None, factors=False) -> tuple:
    """Blocked LU of the (B, n, n) batch given as parts; returns (sign, logabs) as
    values (sign a CVal for complex fields) and, with factors=True, also the raw
    material for the packed LU (see _packed_lu): the two ping-pong buffers, per-block
    pivot rows / compaction maps, a snapshot of each block's panel columns taken
    before its factorisation (the pivot rows' U part is recomputed from it) and the
    number of leading blocks with the Mosaic update (which moves L rows).
    unroll_steps=None / block=None take the architecture table's choice."""
    t = _tune(fld.kind)
    b = _lu_block(n, t) if block is None else block
    lat = n > t.latency_min_n  # see Tune.latency_min_n
    if unroll_steps is None:
        unroll_steps = n <= t.lu_unroll_max_n and not lat
    bi = INNER
    nin = b // bi
    assert nin in (4, 8, 16)
    sched = _update_schedule(nin)
    P, nb = _embed(A, n, _eye_pad, fld, b)
    N = P[0].shape[1]
    # the panels' triangular inverses as loops in the latency mode (small kernels)
    base_kw = dict(fld=fld, b=b, unroll_steps=unroll_steps, rolled=lat)
    Q = pos = sl = piv = src = None
    nswap = 0  # the leading blocks with the Mosaic update, whose L rows it moved
    pivs, srcs, snaps = [], [], []
    for k in range(nb):
        r0 = k * b
        last = k == nb - 1
        m = N - r0
        layout, dead = _panel_layout(m, r0, N, lat, t.lu_chunk_cost)
        if lat:
            pw = _lat_warps(layout[0][1], t)
        else:
            pw = _panel_warps(sum(h for _, h in layout), t)
        blk = _Blk(r0, lat, layout[0][1] if lat else m)
        panel_kw = dict(layout=layout, dead=dead, num_warps=pw, **base_kw)
        upd_kw = dict(fld=fld, blk=blk, b=b, bi=bi, ch=t.lu_upd_ch, prec=prec)
        upd_kw.update(num_warps=t.lu_upd_warps)
        if factors:
            # the barrier forces the slice to be taken before the in-place panel kernels
            # (otherwise XLA fuses it into its downstream gather and has to copy the
            # whole buffer once per block)
            snap = tuple(Pc[:, r0:, r0 : r0 + b] for Pc in P)
            snap, P = lax.optimization_barrier((snap, P))
            snaps.append(snap)
        for i in range(nin):
            fresh = k == 0 and i == 0
            panel_kw.update(blk=blk.panel(i), odd=i % 2 == 1)
            P, Q, pos, sl, piv, src = _inner_call(
                P, Q, pos, sl, piv, fresh=fresh, **panel_kw
            )
            for lo, mid, hi in sched.get(i, ()):
                P = _update_call(P, Q, piv, lo=lo, mid=mid, hi=hi, **upd_kw)
        if factors:
            pivs.append(piv)
            srcs.append(src)
        if not last:
            # (tm, tn, slots) of the Mosaic trailing kernel, None for the Triton GEMM
            mgpu = mgpu_layout(m - b, b, fld, prec, t)
            urow_kw = dict(fld=fld, blk=blk, b=b, tn=t.lu_urow_tn, prec=prec)
            urow_kw.update(num_warps=t.lu_urow_warps, ut=mgpu is not None)
            gemm_kw = dict(fld=fld, blk=blk, b=b, tm=t.lu_gemm_tm, tn=t.lu_gemm_tn)
            gemm_kw.update(prec=prec, nt=t.lu_gemm_nt, stages=t.lu_gemm_stages)
            gemm_kw.update(regs=t.lu_gemm_regs)
            Q, UT = _urow_call(P, piv, Q, **urow_kw)
            if mgpu is None:
                Q = _gemm_call(P, Q, src, num_warps=t.lu_gemm_warps, **gemm_kw)
            else:
                # dynamic block offsets in both regimes: the update's two kernels
                # then differ in their operands only, and the blocks of one grid
                # class share one compiled kernel
                ublk = blk if lat else _Blk(r0, True, m)
                mgpu_kw = dict(fld=fld, blk=ublk, b=b, layout=mgpu, nt=t.lu_mgpu_nt)
                mgpu_kw.update(tn=t.lu_urow_tn, num_warps=t.lu_urow_warps)
                Q, P = _gemm_mgpu_call(P, Q, UT, pos, **mgpu_kw)
                nswap += 1
            P, Q = Q, P
    assert sl is not None  # nb >= 1: the panel kernels always ran
    sign = _sl_sign(sl, fld)
    logabs = sl[:, fld.k]
    if factors:
        # bufs[k % 2] holds the panel of block k
        bufs = (P, Q) if (nb - 1) % 2 == 0 else (Q, P)
        return sign, logabs, (bufs, pivs, srcs, snaps, nswap, b, N)
    return sign, logabs


def _sl_sign(sl, fld):
    """The sign column(s) of the (B, k + 1) accumulator as a jnp array of the field
    (complex: |sign| renormalised to 1, the product of the pivots' phases drifts by
    ~n ulp)."""
    if fld.cplx:
        s = lax.complex(sl[:, 0], sl[:, 1])
        return s / jnp.where(s == 0, 1.0, jnp.abs(s))
    return sl[:, 0]
