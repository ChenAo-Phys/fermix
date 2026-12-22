"""The Triton kernels next to the Mosaic GPU trailing updates (fermix._mgpu, which
explains what they prepare): the rows a block's pivots displace are moved, and the
Parlett-Reid update's operand is gathered, before the Mosaic kernel runs on
contiguous tiles."""

import triton
import triton.language as tl
from .field import at, ld, mld, mst, tr, where
from .lu import INNER, block_offset, o2


@triton.jit
def lu_patch(p, pos, blk, N: tl.constexpr, BW: tl.constexpr, TN: tl.constexpr):
    """Moves the rows the Mosaic kernel cannot see in place, before it runs. A row
    among the block's first BW that was not chosen as a pivot goes to the position
    pos >= BW of the pivot row that took its column (see kernels.lu._lu_inner): its
    trailing part is copied over that row of P (dead: the U-row kernel has taken
    what it held) and, in the panel columns [r0, s0), its L row trades places with
    the pivot row's, so that the update finds every trailing row in place and the
    gradient's assembly finds the pivot row's L entries at the head row
    (fermix._inverse._packed_lu follows). One BW x TN tile of the trailing columns
    per program; the first program of a matrix also swaps the L rows. The grid is a
    class size: the programs past the last column do nothing. Recomputing the
    displaced rows after the update instead (a Triton GEMM of up to BW rows per
    block, the first version) cost the slogdet forward 4 % (float32) to 7 %
    (complex64) at n = 1024."""
    r0 = block_offset(blk)
    j = tl.program_id(1)
    c0 = r0 + BW + j * TN
    if c0 < N:
        bidx = tl.program_id(0).to(tl.int64)
        P = at(p, bidx * (N * N))
        posb = pos + bidx * N
        cb = tl.arange(0, BW)
        cols = c0 + tl.arange(0, TN)
        cmask = (cols < N)[None, :]
        head = r0 + cb
        ps = tl.load(posb + head)
        moved = ps >= BW  # not a pivot: displaced to the position r0 + pos
        dst = r0 + tl.where(moved, ps, BW)
        C = mld(P, o2(head, cols, N), cmask)
        mst(P, o2(dst, cols, N), C, moved[:, None] & cmask)
        if j == 0:
            # rows per pass (every element is loaded and stored by one thread)
            for h0 in tl.static_range(0, BW, 32):
                ri = tl.arange(0, 32)
                pos_c = tl.load(posb + r0 + h0 + ri)
                mv = tl.broadcast_to((pos_c >= BW)[:, None], (32, BW))
                there = r0 + tl.where(pos_c >= BW, pos_c, BW)
                here_off = o2(r0 + h0 + ri, head, N)
                there_off = o2(there, head, N)
                l_here = mld(P, here_off, mv)
                l_there = mld(P, there_off, mv)
                mst(P, there_off, l_here, mv)
                mst(P, here_off, l_there, mv)


@triton.jit
def pf_patch(
    p,
    src,
    slots,
    gbuf,
    blk,
    obuf,
    ebuf,
    keep,
    N: tl.constexpr,
    BW: tl.constexpr,
    TN: tl.constexpr,
    PAD: tl.constexpr,
):
    """Prepares the Mosaic update of a swap-order block, which then writes the
    displaced rows itself (a kernel that rewrote them after the update lost all of
    the Mosaic kernel's gain: the columns are strided stores, one element per
    memory sector). With t_j the head row that moves to the open position pos_j
    (the slot table of kernels.pf._pf_swap_order) and R[j, i] = M[t_j, src_i] its
    row in the next order's columns, the next matrix before the update is M[i, i']
    except in the rows pos_j, which are R[j], and the columns pos_j, which are
    -R[j]. So this kernel, on the TN next positions of one program,

      - gathers the update's operand: obuf[i] = [tau | w](src_i), the BW / 2 tau
        vectors and the BW / 2 w vectors of the panel's gbuf (which interleaves
        them per inner block) in the next order's rows. The rank-BW term of every
        row and column, displaced or not, is then tau_i . w_i' - w_i . tau_i';
      - copies R[j] into row pos_j of P (a dead row: it held a pair row);
      - gives the update the columns as a product: R^T goes into the last BW / 2
        columns of obuf and the one-hot selectors (i == pos_j) into ebuf, so that
        the kernel subtracts R[j, i] at column pos_j of every row i -- from a C
        whose columns pos_j it reads as zero: the mask ``keep`` (B, N + PAD), 0 at
        the open positions, 1 elsewhere. A one-hot operand passes the tensor core
        exactly and R as its TF32 halves, so the column is R to the last bit of
        its low half (replaced, never cancelled: zero rows stay zero).

    Inputs P (updated in place), src, the slot table, gbuf; outputs obuf (B, N,
    BW + BW / 2), ebuf (B, N, BW / 2) float32, keep. The grid is a class size."""
    HB: tl.constexpr = BW // 2
    HI: tl.constexpr = INNER // 2
    r0 = block_offset(blk)
    c0 = r0 + BW + tl.program_id(1) * TN
    if c0 < N:
        bidx = tl.program_id(0).to(tl.int64)
        P = at(p, bidx * (N * N))
        GB = at(gbuf, bidx * (N * BW))
        OB = at(obuf, bidx * (N * (BW + HB)))
        srcb = src + bidx * N
        slotb = slots + bidx * N
        cb = tl.arange(0, BW)
        ch = tl.arange(0, HB)
        cols = c0 + tl.arange(0, TN)
        cvalid = cols < N
        # the displaced rows of the block from the panel's slot table: (valid, head
        # row, position), with harmless stand-ins in the unused slots (the block's
        # first row and its first trailing position)
        holes = tl.load(slotb + r0 + ch)
        heads = tl.load(slotb + r0 + HB + ch)
        valid = holes >= 0
        hrow = tl.where(valid, heads, r0)
        row = tl.where(valid, holes, r0 + BW)
        srcj = tl.load(srcb + cols, mask=cvalid, other=N - 1)
        # [tau | w] of the next order's rows: pair s has tau in gbuf's column
        # (s // 4) 8 + s % 4 and w 4 columns further
        pair = cb % HB
        gcol = (pair // HI) * INNER + pair % HI + tl.where(cb < HB, 0, HI)
        G = ld(GB, o2(srcj, gcol, BW))
        mst(OB, o2(cols, cb, BW + HB), G, tl.broadcast_to(cvalid[:, None], (TN, BW)))
        # the displaced rows: into P, and as the columns' operand
        R = ld(P, o2(hrow, srcj, N))  # column gather of the rows
        R = where(valid[:, None], R, 0.0)
        mst(P, o2(row, cols, N), R, valid[:, None] & cvalid[None, :])
        wmask = tl.broadcast_to(cvalid[:, None], (TN, HB))
        mst(OB, o2(cols, BW + ch, BW + HB), tr(R), wmask)
        hit = (cols[:, None] == row[None, :]) & valid[None, :]
        sel = tl.where(hit, 1.0, 0.0).to(tl.float32)
        tl.store(ebuf + bidx * (N * HB) + o2(cols, ch, HB), sel, mask=wmask)
        # the buffer is padded past N: every tile of it is whole
        kept = tl.where(tl.sum(hit.to(tl.int32), axis=1) > 0, 0.0, 1.0)
        tl.store(keep + bidx * (N + PAD) + cols, kept.to(tl.float32))
