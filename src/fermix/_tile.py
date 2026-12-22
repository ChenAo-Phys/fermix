"""Single-tile kernels for small matrices (n <= 32): one program per matrix holds the
whole matrix as one N x N register tile (N = 8, 16 or 32; the rows and columns past n
are masked), reads it once and writes each output once. Below about two 32-blocks the
blocked kernels of _lu / _pf / _inverse / _pfinv are bound by their launches and by
their padding to a multiple of 32, not by arithmetic.

slogdet / det (lu_tile_value / lu_tile_full): Gaussian elimination with virtual
partial pivoting (no row ever moves). The value-only kernel eliminates below the
pivots, on column strips it drops as they are done; with an inverse or an adjugate
the same steps also eliminate above them, in place (Gauss-Jordan: [A | I] ->
[I | A^-1] on one tile), so value and inverse come from the same pivots. A zero
pivot is replaced by 1, which gives U~^-1 L^-1 P, the matrix det's singular gradient
is built from (see _diff._det_gradT); here the adjugate is assembled in the kernel,
for zero pivots at steps k1 <= k2 from one column and one row of that matrix
(L e_k = e_k at a zero pivot, so U~^-1 e_k is its column perm[k]).

slogpf / pf (pf_tile): Parlett-Reid pair steps with virtual pivoting (the pair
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
checks n = 16 and 24). No tensor-core dot is used: ``prec`` does not apply.

The kernels themselves are Triton functions in fermix._kernels.tile; this module
holds their launchers."""

from ._common import _next_pow2, _tune
from ._lu import _sl_sign
from ._triton import Out, _tcall, kernels, outs

# the largest matrix of one register tile
TILE_MAX = 32


def _tile(n):
    """Tile size of an n x n matrix: the next power of 2, at least 8."""
    return max(8, _next_pow2(n))


def _tile_call(kernel, A, n, fld, warps, extra, **consts):
    """One program per matrix of the (B, n, n) batch given as parts: (sign, logabs)
    followed by the requested (B, n, n) outputs as arrays of the field. extra: the
    kernel's output operands after (sign, logabs), each a bool (requested or not);
    warps: of the 32-row tile (the smaller tiles run on one warp)."""
    B = A[0].shape[0]
    N = _tile(n)
    args = [A, Out((B, fld.k + 1), fld.real)]
    args += [outs(fld, (B, n, n)) if wanted else None for wanted in extra]
    num_warps = warps if N > 16 else 1
    res = _tcall(kernel, args, (B,), dict(n=n, N=N, **consts), num_warps=num_warps)
    sl = res[0]
    return (_sl_sign(sl, fld), sl[:, fld.k], *(fld.join(m) for m in res[1:]))


def _lu_tile(A, n, fld, adj=False, inv=False):
    """(sign, logabs[, adj(A)^T][, A^-1]) of the (B, n, n) batch given as parts."""
    warps = _tune(fld.kind).lu_tile_warps
    K = kernels("tile")
    if not (adj or inv):
        return _tile_call(K.lu_tile_value, A, n, fld, warps, ())
    return _tile_call(K.lu_tile_full, A, n, fld, warps, (adj, inv))


def _pf_tile(S, n, fld, adj=False, inv=False, own=False):
    """(sign, logabs[, pf(S) S^-1][, S^-1]) of the skew-symmetric (B, n, n) batch
    given as parts (n even). own: for a return_inv=True call, whose value need not
    be the plain call's bit-for-bit: the orientation is then the table's choice for
    value with inverse (pf_tile_inv_tr_min) and not the value-only kernel's."""
    t = _tune(fld.kind)
    warps = t.pf_tile_inv_warps if adj or inv else t.pf_tile_warps
    tr = _tile(n) >= (t.pf_tile_inv_tr_min if own else t.pf_tile_tr_min)
    kernel = kernels("tile").pf_tile
    return _tile_call(kernel, S, n, fld, warps, (adj, inv), TR=bool(tr))
