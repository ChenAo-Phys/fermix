"""Mosaic GPU trailing updates for Hopper GPUs: the rank-b update of a block on
contiguous tiles, copied by the TMA engine and multiplied by warpgroup tensor-core
products (TF32, three products per real product for fp32-level accuracy). One kernel
body (_trail_kernel) in two forms, for float32 / complex64 in the blocks the
architecture table gives it (Tune.lu_mgpu_min_m / pf_mgpu_min_m trailing rows or
more: on by default in the Hopper table); every other block keeps its Triton kernel,
and so does every other GPU. Blackwell has TMA but not the warpgroup product (wgmma
is an sm_90a instruction; its own tensor-core instruction, tcgen05.mma, keeps the
accumulator in tensor memory and jax 0.12.1 lowers it for f16 / fp8 / i8 operands
only, not TF32), so a Blackwell form would be a second kernel body.

LU (in place of the Triton kernel lu_gemm): C - L U. The Triton kernel gathers the
rows of L and C through ``src``; TMA cannot gather, but it does not have to: ``src``
is a swap permutation (the inner panels move a pivot row to its column's position and
the row that was there to the pivot's old place), so it is the identity on the
trailing rows except for the at most b of them that take the place of a pivot row. A
small Triton kernel (_kernels.patch.lu_patch) first moves those displaced rows -- the
non-pivot rows among the block's first b -- to the pivot positions inside P, and the
Mosaic kernel then updates every trailing row in place. The trailing matrix it leaves
is the Triton GEMM's, so the panels and the U-row kernel are shared; the gradient's
packed-LU assembly follows the moved L rows (_inverse._packed_lu).

Parlett-Reid (in place of the Triton kernel pf_update): the skew update C - tau w^T +
w tau^T on the tiles on and below the diagonal, each stored a second time as its
mirror image. The Triton update compacts the remaining rows, a two-dimensional
gather; here the panel orders the next block by a swap (its SWAP form), which leaves
the trailing square in place except for at most b / 2 rows and columns per block, and
those the Mosaic kernel writes itself: a small Triton kernel before it
(_kernels.patch.pf_patch) gathers the one operand buffer, puts the rows into dead
rows of C and hands over the columns as b / 2 more operand columns."""

import functools
import inspect
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.custom_batching import custom_vmap
from ._common import _cc_major, _shared
from ._triton import Aux, InOut, Out, _tcall, kernels, outs

# the jax releases the kernels of this file run on: from the one they were written
# against up to (not including) the first series the suite has not run on. Mosaic GPU
# is experimental and the kernels enter through a private function, so a new series
# keeps the Triton kernels until MGPU_JAX_END is raised (run the suite first: on a
# Hopper GPU the default tables take this path).
MGPU_JAX = (0, 12, 1)
MGPU_JAX_END = (0, 13)
# dynamic shared memory of one CTA on Hopper (227 KB), less a margin for the barriers
SMEM_BYTES = 232448 - 2048
# the bits of a float32 that a TF32 tensor-core operand keeps: sign, exponent and the
# 10 leading mantissa bits (the tensor core truncates the other 13, measured on an
# H100: single products match trunc(x) trunc(y) bit-for-bit), and half an ulp of
# what is kept
_TF32_KEPT = np.uint32(0xFFFFE000)
_TF32_HALF = np.uint32(0x00001000)


def _pl() -> Any:
    """jax.experimental.pallas, imported on first use (as _plm)."""
    from jax.experimental import pallas

    return pallas


def _plm() -> Any:
    """jax.experimental.pallas.mosaic_gpu, imported on first use: the module pulls in
    the Mosaic GPU dialect, which only the kernels of this file need."""
    from jax.experimental.pallas import mosaic_gpu

    return mosaic_gpu


def _mpmd_map() -> Any:
    """The kernel entry point below ``mosaic_gpu.kernel`` that takes
    input_output_aliases. The public one updates a buffer in place only through a
    mutable ref (jax.new_ref), and jax has no state-discharge rule for the custom_jvp
    call the cores sit in ("No state discharge rule implemented for primitive:
    custom_jvp_call", jax 0.12.1), so a ref cannot be used there. Private: _api_ok
    checks that it is still there before the Mosaic path is chosen."""
    from jax._src.pallas import mpmd

    return mpmd._mpmd_map


@functools.lru_cache(maxsize=None)
def _api_ok():
    """True when this jax has the Mosaic GPU entry points the kernels use: a release
    of the range they were tested on (the API is unstable between releases) and the
    private aliasing entry point with its keyword."""
    if not MGPU_JAX <= jax.__version_info__ < MGPU_JAX_END:
        return False
    try:
        plm = _plm()
        params = inspect.signature(_mpmd_map()).parameters
    except Exception:  # no Mosaic GPU in this jaxlib, or the entry point moved
        return False
    names = ("Mesh", "ACC", "SMEM", "Barrier", "wgmma", "copy_gmem_to_smem")
    return "input_output_aliases" in params and all(hasattr(plm, x) for x in names)


def _tf32_split(x):
    """(hi, lo) of a float32 register tile: hi is x rounded to the 11 significant bits
    a TF32 operand keeps (half an ulp added to the bit pattern, then masked: the
    mantissa's carry runs into the exponent as it should), lo = x - hi, exactly. hi
    passes the tensor core unchanged and lo, at most 12 bits long, loses its last
    one, so with lo tiles next to the hi ones

        a b = hi(a) hi(b) + hi(a) lo(b) + lo(a) hi(b) + O(2^-22 |a b|)

    is three TF32 products (the scheme of Triton's TF32_TF32_F32_X3 dot, whose
    results this reproduces to 4e-6 on O(1) data). Splitting by truncation instead
    (hi = what the tensor core makes of the raw tile, so no second store; < 1 %
    faster) leaves a 13-bit lo that loses two bits, always towards zero: the bias
    adds up over the K terms and the blocks (slogdet at n = 256, 99th percentile of
    the logabs error over 8192 matrices: 1.3e-3 against 9.4e-4 rounded and the
    Triton dot's 8.8e-4)."""
    bits = lax.bitcast_convert_type(x, jnp.uint32) + _TF32_HALF
    hi = lax.bitcast_convert_type(bits & _TF32_KEPT, jnp.float32)
    return hi, x - hi


def _trail_smem(k, b, tm, tn, nbuf, pf=False):
    """Shared memory of one program of _trail_kernel in bytes: the L tiles of the
    nbuf slots (split in place into their hi parts) and one lo tile, the hi and lo
    U^T strip, the C tiles of the slots and, for the Parlett-Reid (operand tiles
    b + b / 2 wide), the selector strip and the one transposed tile of the mirror
    stores."""
    kw = b + b // 2 if pf else b
    words = (nbuf + 1) * k * tm * kw + 2 * k * tn * b + nbuf * k * tm * tn
    if pf:
        words += tn * (b // 2) + k * tm * tn
    return 4 * words


def mgpu_layout(m, b, fld, prec, t, pf=False):
    """The Mosaic trailing kernel's (tm, tn, nbuf) for a block of width b with m
    trailing rows, or None where the Triton kernel applies: fewer rows than the
    table's lu_mgpu_min_m (pf: pf_mgpu_min_m), float64 / complex128 and prec="ieee"
    (warpgroup products are TF32 on float32 data), any architecture but Hopper (the
    warpgroup MMA is an sm_90a instruction: Blackwell, which reads the Hopper table,
    does not have it), a jax outside the tested range or without the entry points
    (_api_ok), or a block too wide for the shared memory. Decided from the block's
    place in the matrix, the dtype and the device alone, like every dispatch, so the
    forward and the gradient's factorisation agree."""
    min_m = t.pf_mgpu_min_m if pf else t.lu_mgpu_min_m
    if m < min_m or fld.real != jnp.float32 or prec != "tf32x3":
        return None
    if _cc_major() != 9 or not _api_ok():
        return None
    return trail_layout(fld.k, b, t, pf)


def trail_layout(k, b, t, pf=False):
    """(tm, tn, nbuf) of the Mosaic trailing kernel for k components and b-column
    blocks from the table's tiles, shrunk until one program fits the shared memory
    (the slots first, then the column tile); None when even the smallest layout
    does not fit, where the caller keeps the Triton kernel. Tiles are multiples of
    64 (the table's are rounded down, the column tile shrinks in steps of 64): the
    layout inference places no other width (tn = 32, 96 and 160 all fail to
    lower)."""
    tm = max(64, t.lu_mgpu_tm // 64 * 64)
    wide = max(64, t.lu_mgpu_tn // 64 * 64)
    if pf:  # square tiles: the transposed copy of a tile is a tile
        wide = tm
    for tn in range(wide, 0, -64):
        for nbuf in (t.lu_mgpu_bufs, 1):
            if _trail_smem(k, b, tm, tn, nbuf, pf) <= SMEM_BYTES:
                return tm, tn, nbuf
    return None


# ------------------------------------------------- trailing update (1 warpgroup)
def _trail_kernel(*refs, k, n, r0, b, tm, tn, nt, nbuf, tiles, pf=False, nin=3):
    """Q[s0 + i, s0 + j] = P[s0 + i, s0 + j] - L[s0 + i, :] @ U[:, s0 + j] on the
    trailing rows and columns (s0 = r0 + b) of the batch. One program takes nt
    consecutive tm x tn row tiles of one column strip: the U^T strip is copied and
    split once, the L and C tiles of a row tile arrive by TMA while the previous
    tile's products run (nbuf = 2 slots), the result leaves by TMA. Tiles
    overhanging the matrix read zeros and their stores are clipped (TMA bounds).
    refs = k component refs each of the nin inputs, the selectors and the column
    mask (pf), the block offset as a (1,) int32 ref when r0 is None (dynamic
    offsets: class grid, the empty programs return), then the k output refs.

    LU: L is the columns [r0, s0) of P and U^T an (n, b) buffer; inputs P, ut, Q
    (the outputs alias it).

    ``pf`` (Parlett-Reid): the skew-symmetric update L U = tau w^T - w tau^T, both
    sides read from one (n, b + b / 2) buffer G = [tau | w | x] that holds the
    block's b / 2 tau vectors, its w vectors and the columns of the displaced rows,
    rows in the next block's order (see kernels.patch.pf_patch): the row tiles take all
    of it, the column strip its first b columns, and the products run over
    16-column slices of the two, so no second operand buffer (H = G Pm, w in
    tau's columns and -tau in w's) exists. Inputs G, P and the Q the outputs alias
    (nin = 3), or no Q and fresh outputs (nin = 2: the first block). Square tiles,
    and only those on and below the diagonal are computed -- the row tiles of a
    program start at its column strip's diagonal tile -- each tile below the
    diagonal being stored a second time, negated and transposed, at its mirror
    place: half the C reads and products (computing every tile on its own measured
    1.13-1.2x slower), and a stored matrix that is exactly skew outside the
    diagonal tiles. The (n, b / 2) float32 selectors e are one-hot at the columns
    whose C entries are stale and the (n + pad,) float32 mask is 0 there: those
    columns of every C tile are read as zero and receive -x e^T instead, so the
    replacement is exact and never a cancellation."""
    pl, plm = _pl(), _plm()
    hb = b // 2
    if pf:
        l_refs, p_refs = refs[:k], refs[k : 2 * k]
        ut_refs = l_refs
    else:
        p_refs, ut_refs = refs[:k], refs[k : 2 * k]
        l_refs = p_refs
    q_refs = refs[-k:]
    extra = refs[nin * k : -k]
    e_ref, keep_ref = extra[:2] if pf else (None, None)
    dyn = r0 is None
    if dyn:
        # block offsets are multiples of the block width: the hint lets the layout
        # inference prove that the tiled TMA slices start on a tile boundary
        r0 = pl.multiple_of(extra[-1][0], b)
    kw = b + hb if pf else b
    # one flat grid axis over (b, i, j), row-major (see _trail_launch)
    ni, nj = tiles
    prog = lax.axis_index("p")
    bi = lax.div(prog, np.int32(ni * nj))
    i_base = lax.rem(lax.div(prog, np.int32(nj)), np.int32(ni)) * (tm * nt)
    j0 = lax.rem(prog, np.int32(nj)) * tn
    if pf:
        assert tm == tn
        i_base = j0 + i_base
    s0 = r0 + b
    mrem = n - s0
    cols = pl.ds(s0 + j0, tn)
    lcols = pl.ds(0, kw) if pf else pl.ds(r0, b)
    f32 = jnp.float32
    # K-minor operand tiles (TF32 products take no transposed operand, hence U^T);
    # pf: tiled in the 16 columns of its slices (a K slice of a tiled operand
    # lowers when it keeps whole tiles)
    sw = plm.find_swizzle((hb if pf else b) * 32)
    op_tr = (plm.TilingTransform((8, sw // 4)), plm.SwizzleTransform(sw))
    swc = plm.find_swizzle(tn * 32)
    c_tr = (plm.TilingTransform((8, swc // 4)), plm.SwizzleTransform(swc))
    acc_ty = plm.ACC((tm, tn), f32)

    def work(l_hi, l_lo, u_smem, c_smem, e_smem, ct_smem, u_bar, bar):
        ucols = pl.ds(0, b) if pf else slice(None)
        for c in range(k):
            u_src = ut_refs[c].at[bi, cols, ucols]
            plm.copy_gmem_to_smem(u_src, u_smem.at[c, 0], u_bar)
        live = None
        if e_ref is not None and keep_ref is not None:  # pf
            plm.copy_gmem_to_smem(e_ref.at[bi, cols, :], e_smem, u_bar)
            # one mask value per column of the strip, in the registers of the
            # threads that hold that column of a tile
            by_col = plm.Layout.WGMMA.reduce(0)
            mask = plm.layout_cast(keep_ref[bi, cols], by_col)
            live = lax.broadcast_in_dim(mask, (tm, tn), (1,)) > 0.5

        def ctile(slot, c):
            """The C tile of a slot, zero in the masked columns."""
            val = c_smem[slot, c]
            if live is None:
                return val
            return lax.select(live, val, jnp.zeros_like(val))

        def issue(t, slot):
            """TMA copies of row tile t (L and C of every component) into a slot."""
            rows = pl.ds(s0 + i_base + t * tm, tm)
            for c in range(k):
                l_src = l_refs[c].at[bi, rows, lcols]
                plm.copy_gmem_to_smem(l_src, l_hi.at[slot, c], bar.at[slot])
                c_src = p_refs[c].at[bi, rows, cols]
                plm.copy_gmem_to_smem(c_src, c_smem.at[slot, c], bar.at[slot])

        issue(0, 0)
        plm.barrier_wait(u_bar)
        for c in range(k):  # the copied strip becomes its hi part, slot 1 the lo part
            u_smem[c, 0], u_smem[c, 1] = _tf32_split(u_smem[c, 0])
        if dyn or pf:
            ntile = jnp.minimum(nt, (mrem - i_base + tm - 1) // tm)
        else:
            ntile = nt

        def put(slot, c, val):
            """The result tile into its slot, and its mirror image."""
            c_smem[slot, c] = val
            if pf:
                flipped = plm.layout_cast(-val, plm.Layout.WGMMA_TRANSPOSED)
                ct_smem.at[c].T[...] = flipped

        def x3(acc, slot, terms, xc=None):
            """acc += the sum over terms (lc, uc, sl, su) of L_lc[:, sl] @
            U_uc[:, su]^T (component lc of the row tile against component uc of
            the strip, over the K slices sl / su; None: every column), three TF32
            products each, plus, with xc, component xc of the displaced rows'
            columns against the selectors. The cross products go first, the
            leading ones last: the tensor core adds every term at the
            accumulator's own magnitude, so the small terms go in while it is
            still small. The selectors are exact in TF32 (no lo part)."""
            cut = lambda ref, s: ref if s is None else ref.at[(slice(None), s)]
            xs = pl.ds(b, hb)
            for lc, uc, sl, su in terms:
                plm.wgmma(acc, cut(l_hi.at[slot, lc], sl), cut(u_smem.at[uc, 1], su).T)
                plm.wgmma(acc, cut(l_lo.at[lc], sl), cut(u_smem.at[uc, 0], su).T)
            if xc is not None:
                plm.wgmma(acc, cut(l_lo.at[xc], xs), e_smem.T)
            for lc, uc, sl, su in terms:
                plm.wgmma(acc, cut(l_hi.at[slot, lc], sl), cut(u_smem.at[uc, 0], su).T)
            if xc is not None:
                plm.wgmma(acc, cut(l_hi.at[slot, xc], xs), e_smem.T)

        # the accumulators of one result component as (terms, xc) of x3: what is
        # subtracted from C, then what is added. LU: one accumulator per real
        # product, as the Triton dot has (both products of the imaginary part in
        # one measured 1.5x the rms error, and 3x with the second product's cross
        # terms after the first's leading one). pf: [lc uc] = tau_lc w_uc^T -
        # w_lc tau_uc^T splits into a subtracted and an added K = 16 product, so
        # two accumulators again hold two real products each.
        ts, ws = pl.ds(0, hb), pl.ds(hb, hb)
        tw = lambda lc, uc: (lc, uc, ts, ws)
        wt = lambda lc, uc: (lc, uc, ws, ts)
        full = lambda lc, uc: (lc, uc, None, None)
        if pf and k == 1:
            plan = [([(tw(0, 0),), 0], [(wt(0, 0),), None])]
        elif pf:
            re = ([(tw(0, 0), wt(1, 1)), 0], [(wt(0, 0), tw(1, 1)), None])
            im = ([(tw(0, 1), tw(1, 0)), 1], [(wt(0, 1), wt(1, 0)), None])
            plan = [re, im]
        elif k == 1:
            plan = [([(full(0, 0),), None],)]
        else:
            re = ([(full(0, 0),), None], [(full(1, 1),), None])
            im = ([(full(0, 1),), None], [(full(1, 0),), None])
            plan = [re, im]
        # the sign of each accumulator in its component: pf and the real part of
        # the LU subtract the first and add the second, the LU's imaginary part
        # subtracts both
        signs = [(-1, 1)] * k if pf else [(-1, 1), (-1, -1)][:k]

        def tile(t, carry):
            slot = t % nbuf
            if nbuf == 2:
                # the stores of the tile before this one have read their slot and
                # the mirror tile, which this tile will rewrite; the next tile's
                # copies then fly into that slot during this tile's products
                plm.wait_smem_to_gmem(0, wait_read_only=True)
                pl.when(t + 1 < ntile)(lambda: issue(t + 1, 1 - slot))
            plm.barrier_wait(bar.at[slot])
            for c in range(k):
                l_hi[slot, c], l_lo[c] = _tf32_split(l_hi[slot, c])
            plm.commit_smem()
            for c in range(k):

                def component(*accs, c=c):
                    val = ctile(slot, c)
                    for acc, (terms, xc) in zip(accs, plan[c]):
                        x3(acc, slot, terms, xc)
                    for acc, sign in zip(accs, signs[c]):
                        val = val + acc[...] if sign > 0 else val - acc[...]
                    put(slot, c, val)

                pl.run_scoped(component, *([acc_ty] * len(plan[c])))
            plm.commit_smem()
            rows = pl.ds(s0 + i_base + t * tm, tm)
            for c in range(k):
                dst = q_refs[c].at[bi, rows, cols]
                # the components leave as one commit group (one store to wait for)
                last = c == k - 1 and not pf
                plm.copy_smem_to_gmem(c_smem.at[slot, c], dst, commit_group=last)
            if pf:
                below = i_base + t * tm > j0  # the diagonal tile is its own mirror
                for c in range(k):
                    dst = q_refs[c].at[bi, cols, rows]
                    src = ct_smem.at[c]
                    plm.copy_smem_to_gmem(src, dst, below, commit_group=False)
                plm.commit_smem_to_gmem_group()
            if nbuf == 1:

                def refill():
                    plm.wait_smem_to_gmem(0, wait_read_only=True)
                    issue(t + 1, 0)

                pl.when(t + 1 < ntile)(refill)
            return carry

        lax.fori_loop(0, ntile, tile, 0)
        plm.wait_smem_to_gmem(0, wait_read_only=True)

    def scoped(*smem):
        # (L hi, L lo, U^T, C, [the selectors, the mirrored tile], barriers)
        args = smem if pf else (*smem[:4], None, None, *smem[4:])
        if dyn or pf:
            # class grid: the programs past the last row / column are empty; pf:
            # those of a strip whose row tiles would start past the last row
            pl.when((i_base < mrem) & (j0 < mrem))(lambda: work(*args))
        else:
            work(*args)

    c_ty = plm.SMEM((nbuf, k, tm, tn), f32, transforms=c_tr)
    e_ty = plm.SMEM((tn, hb), f32, transforms=op_tr)
    ct_ty = plm.SMEM((k, tm, tn), f32, transforms=c_tr)
    pl.run_scoped(
        scoped,
        plm.SMEM((nbuf, k, tm, kw), f32, transforms=op_tr),
        plm.SMEM((k, tm, kw), f32, transforms=op_tr),
        plm.SMEM((k, 2, tn, b), f32, transforms=op_tr),
        *((c_ty, e_ty, ct_ty) if pf else (c_ty,)),
        plm.Barrier(num_arrivals=k + 1 if pf else k),
        plm.Barrier(num_arrivals=2 * k, num_barriers=nbuf),
        collective_axes="wg",
    )


def _trail_launch(*flat, k, pf, nin, alias, tiles, shape):
    """The Mosaic call of one kernel configuration on the flat inputs: the
    components of the nin groups, the auxiliary arrays, the offset. shape: the
    remaining static parameters of _trail_kernel as sorted items. Called through
    _common._shared: with dynamic block offsets the blocks of one grid class are
    traced and lowered once, where every block used to lower a copy of its own
    (0.17 s per Mosaic kernel).

    The grid is one flat axis over (batch member, row strip, column strip),
    row-major, which the kernel unravels: Mosaic GPU launches the last grid axis on
    CUDA's x and the first on z, so a (B, i, j) grid puts B on z, whose limit is
    65535 (B >= 65536 failed to launch). The flat axis runs on x (limit 2^31 - 1)
    in the same launch order (column strips fastest, members slowest)."""
    body = functools.partial(
        _trail_kernel, k=k, pf=pf, nin=nin, tiles=tiles, **dict(shape)
    )
    aliases = {(nin - 1) * k + c: c for c in range(k)} if alias else {}
    like = flat[(nin - 1) * k : nin * k]  # P or Q: a matrix buffer
    nprog = like[0].shape[0] * tiles[0] * tiles[1]
    mesh = _plm().Mesh(
        grid=(nprog,),
        grid_names=("p",),
        num_threads=1,
        thread_name="wg",
        kernel_name="_pf_trail_mgpu" if pf else "_lu_trail_mgpu",
    )
    out_types = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in like)
    call = _mpmd_map()([(mesh, body)], out_types, input_output_aliases=aliases)
    return tuple(call(*flat))


def _trail_call(ops, Q, *, fld, blk, b, tm, tn, nt, nbuf, aux=()):
    """The Mosaic trailing update of one block. LU: ops = (P, UT), Q's trailing part
    is rewritten in place (the outputs alias Q). Parlett-Reid: ops = (G, P) and aux
    = (the selectors, the column mask), see _trail_kernel; Q as for the LU, or None
    and the outputs are fresh buffers (the first block, which has no second buffer
    yet)."""
    k = fld.k
    pf = len(aux) > 0
    n = ops[-1][0].shape[1]  # (B, n, b) or (B, n, n)
    mrem = blk.mp - b
    nrt = -(-mrem // tm)
    if not blk.lat:
        nt = min(nt, nrt)  # dynamic offsets: the trip count handles short strips
    groups = tuple(ops) if Q is None else (*ops, Q)
    shape = dict(n=n, r0=blk.r0, b=b, tm=tm, tn=tn, nt=nt, nbuf=nbuf)
    tiles = (blk.grid(-(-nrt // nt)), blk.grid(-(-mrem // tn)))
    key = dict(k=k, pf=pf, nin=len(groups), alias=Q is not None, tiles=tiles)
    static = tuple(sorted(shape.items()))
    # the dynamic block offset travels as an argument: custom_vmap does not take a
    # closed-over tracer
    offset = (blk.blk,) if blk.lat else ()

    def launch(groups, aux, offset):
        flat = [x for group in groups for x in group]
        shared = _shared(_trail_launch, shape=static, **key)
        return shared(*flat, *aux, *offset)

    @custom_vmap
    def run(groups, aux, offset):
        return launch(groups, aux, offset)

    @run.def_vmap
    def run_vmap(axis_size, in_batched, groups, aux, offset):
        """A mapped axis joins the batch axis of the grid (the kernel's own axis: a
        Mosaic kernel body has no batching rule to gain one from)."""

        def fold(x, batched):
            if not batched:
                x = jnp.broadcast_to(x, (axis_size, *x.shape))
            return x.reshape((axis_size * x.shape[1], *x.shape[2:]))

        args = jax.tree.map(fold, groups, in_batched[0])
        masks = jax.tree.map(fold, aux, in_batched[1])
        out = run(args, masks, offset)
        unfold = lambda x: x.reshape((axis_size, -1, *x.shape[1:]))
        return jax.tree.map(unfold, out), jax.tree.map(lambda _: True, out)

    return run(groups, tuple(aux), offset)


# --------------------------------------------- displaced rows (Triton, 4 warps)
def _lu_patch_launch(P, pos, off, *, b, tn, ncol, num_warps):
    """The call of kernels.patch.lu_patch for one configuration (through _shared:
    the grid class ncol, not the block, is what the blocks have in common)."""
    B, n, _ = P[0].shape
    args = [InOut(P), pos, Aux(off)]
    kernel = kernels("patch").lu_patch
    consts = dict(N=n, BW=b, TN=tn)
    return _tcall(kernel, args, (B, ncol), consts, num_warps=num_warps)[0]


def _lu_patch_call(P, pos, *, blk, b, tn, num_warps):
    """P with the rows the block's pivots displaced moved into place (see
    kernels.patch.lu_patch); blk: the block with a dynamic offset."""
    ncol = blk.grid(-(-(blk.mp - b) // tn))
    key = dict(b=b, tn=tn, ncol=ncol, num_warps=num_warps)
    return _shared(_lu_patch_launch, **key)(P, pos, blk.blk)


def _gemm_mgpu_call(P, Q, UT, pos, *, fld, blk, b, layout, nt, tn, num_warps):
    """In place of _lu._gemm_call: the trailing update of block ``blk`` from P into Q
    (U rows in Q[r0:s0], and transposed in the (B, n, b) buffer UT that the U-row
    kernel stored), rows in the order of the panel's swap permutation ``pos``; tn:
    the column tile of the Triton kernel that moves the displaced rows. Returns
    (Q, P): P is rewritten (see kernels.patch.lu_patch)."""
    tm, tk, nbuf = layout
    P = _lu_patch_call(P, pos, blk=blk, b=b, tn=tn, num_warps=num_warps)
    lay = dict(fld=fld, blk=blk, b=b, tm=tm, tn=tk, nt=nt, nbuf=nbuf)
    return _trail_call((P, UT), Q, **lay), P


# ------------ Parlett-Reid: the operands of the update's displaced rows (Triton)
def _pf_patch_launch(P, src, slots, gbuf, off, *, fld, b, tn, pad, ncol, num_warps):
    """The call of kernels.patch.pf_patch for one configuration (through _shared,
    as _lu_patch_launch): (P, obuf, ebuf, keep)."""
    B, n, _ = P[0].shape
    hb = b // 2
    fresh = [outs(fld, (B, n, b + hb)), Out((B, n, hb), jnp.float32)]
    fresh.append(Out((B, n + pad), jnp.float32))
    args = [InOut(P), src, slots, gbuf, Aux(off), *fresh]
    kernel = kernels("patch").pf_patch
    consts = dict(N=n, BW=b, TN=tn, PAD=pad)
    return tuple(_tcall(kernel, args, (B, ncol), consts, num_warps=num_warps))


def _pf_patch_call(P, src, slots, gbuf, *, fld, blk, b, tn, pad, num_warps):
    """(P, obuf, ebuf, keep) of kernels.patch.pf_patch; pad: the widest tile any
    kernel reads the mask with."""
    ncol = blk.grid(-(-(blk.mp - b) // tn))
    key = dict(fld=fld, b=b, tn=tn, pad=pad, ncol=ncol, num_warps=num_warps)
    return _shared(_pf_patch_launch, **key)(P, src, slots, gbuf, blk.blk)


def _pf_mgpu_call(
    P, Q, gbuf, src, slots, *, fld, blk, b, bi, layout, nt, tn, num_warps
):
    """The Parlett-Reid trailing update of block ``blk`` from P into Q (None: a
    fresh buffer) for the swap-order panel: the Triton kernel that builds the
    operand (tn: its column tile) and moves the displaced rows inside P, then the
    Mosaic kernel on the trailing square. Returns (Q, P)."""
    del bi  # the inner width is the kernels' own constant
    tm, tk, nbuf = layout
    kw = dict(fld=fld, blk=blk, b=b, tn=tn, num_warps=num_warps)
    P, obuf, ebuf, keep = _pf_patch_call(P, src, slots, gbuf, pad=max(tk, tn), **kw)
    lay = dict(fld=fld, blk=blk, b=b, tm=tm, tn=tk, nt=nt, nbuf=nbuf)
    return _trail_call((obuf, P), Q, aux=(ebuf, keep), **lay), P
