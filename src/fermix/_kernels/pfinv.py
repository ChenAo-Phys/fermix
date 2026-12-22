"""The kernels of fermix._pfinv (the Pfaffian adjugate and inverse from the
forward's Parlett-Reid factors): the assembly of L~ with its leaf inverses, and the
adjugate formula fused with the permutation gather."""

import triton
import triton.language as tl
from .field import at, dot, ex, fzeros, ld, mst, st, where
from .inverse import LEAF, SUB
from .lu import o2, unit_lower_inv


@triton.jit
def _pf_assemble_block(GBk, idxb, DINV, Lp, k, i0, N, BW, STATIC):
    """Block k of one row tile of L~ (see pf_assemble); GBk: the parts of the
    block's (N, BW) tau / w buffer. STATIC: k is a constant."""
    cb = tl.arange(0, BW)
    rows_f = (i0 + cb)[:, None]
    half = cb // 2  # the pair of final column c of the block
    tcol = (half // 4) * 8 + (half & 3)
    odd = (cb & 1) == 1
    lcol = tl.where(odd, tcol, tcol + 4)  # tau for the p column, w for the a column
    if STATIC:
        r0 = k * BW
    else:
        r0 = tl.multiple_of(k * BW, BW)
    idx_all = tl.load(idxb + k * N + i0 + cb)
    val = ld(GBk, o2(idx_all, lcol, BW))
    dinv = ld(DINV, k * (BW // 2) + half)  # 1/d~ of each column's pair
    fac = where(odd, 1.0, -dinv)
    colf = (r0 + cb)[None, :]
    below = rows_f > tl.where(odd[None, :], colf, colf + 1)  # strictly below the pair
    Lt = where(below, val * ex(fac, 0), 0.0)
    Lt = where(rows_f == colf, 1.0, Lt)
    st(Lp, o2(i0 + cb, r0 + cb, N), Lt)


@triton.jit
def pf_assemble(
    gbufs,
    idx,
    dinv,
    lout,
    leaf,
    N: tl.constexpr,
    BW: tl.constexpr,
    NB: tl.constexpr,
    STACKED: tl.constexpr,
):
    """Row tile i (final rows [i BW, (i + 1) BW)) of L~ and the 32x32 leaf inverse
    of its diagonal block, from the panel buffers. Block k's pair t (local index;
    final columns r0 + 2t for its row a, r0 + 2t + 1 for p) has tau_t in gbuf_k
    column (t // 4) 8 + t % 4 and w_t (= -column p) in column (t // 4) 8 + 4 + t % 4,
    both indexed by the block's compact row index idx[k N + f] of the final row f:

        L~[f, r0 + 2t]     = -w_t[f] / d~_t     (f > r0 + 2t + 1)
        L~[f, r0 + 2t + 1] = tau_t[f]           (f > r0 + 2t + 1)

    with 1/d~ (pivot K and exact zeros replaced by 1) given per pair in dinv. The
    blocks' buffers come as a tuple of NB parts (unrolled over the blocks) or, with
    STACKED (latency mode, NB up to 256), as the parts of one (NB, N, BW) buffer
    the kernel loops over."""
    S: tl.constexpr = SUB
    bidx = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1)
    i0 = tl.multiple_of(i * BW, BW)
    idxb = idx + bidx * (NB * N)
    DINV = at(dinv, bidx * (N // 2))
    Lp = at(lout, bidx * (N * N))
    if STACKED:
        for k in range(0, NB):
            GBk = at(gbufs, (bidx * NB + k) * (N * BW))
            _pf_assemble_block(GBk, idxb, DINV, Lp, k, i0, N, BW, False)
    else:
        for k in tl.static_range(NB):
            GBk = at(gbufs[k], bidx * (N * BW))
            _pf_assemble_block(GBk, idxb, DINV, Lp, k, i0, N, BW, True)
    # the leaf inverse re-reads the diagonal block this program stored
    tl.debug_barrier()
    # inverse of the unit lower-triangular 32x32 diagonal block as 16x16 pieces
    # (X10 = -X11 L10 X00; rolled substitutions, see kernels.lu.unit_lower_inv)
    cs = tl.arange(0, S)
    L00 = ld(Lp, o2(i0 + cs, i0 + cs, N))
    L10 = ld(Lp, o2(i0 + S + cs, i0 + cs, N))
    L11 = ld(Lp, o2(i0 + S + cs, i0 + S + cs, N))
    X00 = unit_lower_inv(L00, lout, S, True)
    X11 = unit_lower_inv(L11, lout, S, True)
    X10 = -dot(X11, dot(L10, X00, "ieee"), "ieee")
    LF = at(leaf, (bidx * NB + i) * (LEAF * LEAF))
    st(LF, o2(cs, cs, LEAF), X00)
    st(LF, o2(S + cs, cs, LEAF), X10)
    st(LF, o2(S + cs, S + cs, LEAF), X11)
    st(LF, o2(cs, S + cs, LEAF), fzeros(lout, (S, S)))


@triton.jit
def adj_perm(
    r,
    w,
    v,
    a12,
    q,
    out,
    n: tl.constexpr,
    N: tl.constexpr,
    NQ: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    """out[i, j] = -(a1 R + a2 (w v^T - v w^T))[q[i], q[j]] on the n x n output: the
    adjugate formula of fermix._fallback._pf_adj_blocks fused with the permutation
    (a single read of R). a12 holds (a1, a2) per matrix, q (B, NQ) the final
    position of each original row. A gather, so the stores are contiguous, and one
    program writes TM whole rows, TN columns per pass of its loop: the TM rows of R
    it gathers from are then read whole, a wide pass using most of each memory
    sector while it is cached (H100, 0.5 GB at n = 1024: 0.45 ms, a plain copy 0.4;
    a program per 64 x 64 tile, which uses one element of each sector it reads,
    1.4 ms; the scatter out[g0[f], g0[c]] of contiguous reads -- one element per
    sector *written* -- 2.9 ms)."""
    bidx = tl.program_id(0).to(tl.int64)
    i0 = tl.program_id(1) * TM
    R = at(r, bidx * (N * N))
    W = at(w, bidx * N)
    V = at(v, bidx * N)
    A12 = at(a12, bidx * 2)
    OUT = at(out, bidx * (n * n))
    qb = q + bidx * NQ
    rows = i0 + tl.arange(0, TM)
    cj = tl.arange(0, TN)
    rvalid = rows < n
    qi = tl.load(qb + rows)
    wi = ld(W, qi)
    vi = ld(V, qi)
    a1 = ld(A12, 0)
    a2 = ld(A12, 1)
    for t in range(0, (n + TN - 1) // TN):
        cols = t * TN + cj
        qc = tl.load(qb + cols)
        tile = ld(R, o2(qi, qc, N))
        wc = ld(W, qc)
        vc = ld(V, qc)
        rank2 = ex(wi, 1) * ex(vc, 0) - ex(vi, 1) * ex(wc, 0)
        val = -(a1 * tile + a2 * rank2)
        mask = rvalid[:, None] & (cols < n)[None, :]
        mst(OUT, o2(rows, cols, n), val, mask)
