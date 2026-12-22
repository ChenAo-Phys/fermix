# fermix — developer / agent guide

Batched `slogdet` / `slogpf` / `det` / `pf` for float32 / float64 / complex64 / complex128 on CUDA GPUs: Triton
kernels (written in Triton's Python DSL, launched through jax-triton; one register tile per matrix up to n = 32,
blocked above), a Pallas Mosaic GPU trailing update on Hopper, a generic XLA fallback elsewhere, singular-safe
gradients. (jax removed its Pallas Triton backend in 0.12.2; the kernels moved to jax-triton on 2026-12-21.) Read
this before touching the kernels. Local, untracked notes: `CLAUDE.local.md` (status, conclusions,
dead ends, gotchas), `benchmark_data.md` (timing tables), `notes_history.md` (the full dated record). `docs/` is
reserved for user-facing documentation.

## Layout

| file | contents |
|---|---|
| `src/fermix/api.py` | public functions (`return_inv=True` appends the inverse), dtype/device check, kernel availability (`_triton.triton_error`), `FermixFallbackWarning` (off a GPU only for n > 32), jitted dispatch |
| `src/fermix/_field.py` | `Field` (dtype, component dtype, k = 1 or 2 components; `split` / `join` between an array and its parts) |
| `src/fermix/_triton.py` | everything that touches jax-triton: `triton_error` (availability, supported releases, the assembler check `_assembler_error`), `kernels(name)` (lazy import of a kernel module), `_tcall` (one kernel launch: operands `InOut` / `Aux` / `Out`, in-place aliasing, vmap; compile options: no contraction, `_ptx_version`, the register cap), `compiling()` (the kernels of a scope compile in a thread pool) |
| `src/fermix/_kernels/` | **the kernels, in Triton's DSL** (importing them needs `triton`; pyright skips the directory): `field.py` (`CVal`, the dtype-agnostic value and memory helpers), `tile.py`, `lu.py` (also the register triangular inverses, `block_offset`, `o2`), `pf.py`, `inverse.py`, `pfinv.py`, `patch.py` (the Triton kernels next to the Mosaic update); conventions in `__init__.py` |
| `src/fermix/_diff.py` | `custom_jvp` cores of the four functions, of their `return_inv` forms (`*_inv_diff`) and of the det / pf adjugates (`*_adj_diff`), `_det_gradT`, `_pf_grad_parts`, path choice (`_tiled`) and kernel / generic switch (`lax.platform_dependent`, inside a `compiling()` scope) |
| `src/fermix/_tile.py` | launchers of the single-tile kernels for n ≤ 32: one program per matrix on one 8 / 16 / 32-row register tile; elimination / Gauss–Jordan (`lu_tile_full`, value-only on column strips: `lu_tile_value`), Parlett–Reid with its inverse and adjugate (`pf_tile`); design in the module docstring |
| `src/fermix/_lu.py` | blocked LU: launchers (inner panel, inter-panel update, U-row, trailing GEMM), `_lu_core` (`factors=True`) |
| `src/fermix/_pf.py` | blocked Parlett–Reid: launchers (pair-step panel in compacting or swap row order, mirrored lower-triangle update), `_pf_core` |
| `src/fermix/_mgpu.py` | Mosaic GPU trailing update (TMA + TF32 `wgmma`) for the LU and the Parlett–Reid, the launchers of its Triton patch kernels, per-block dispatch `mgpu_layout`, shared-memory budget `trail_layout`; design in the module docstring |
| `src/fermix/_inverse.py` | packed-LU assembly, diagonal blocks, sub-block GEMM `_bgemm`, block-recursive inverse, `_permT` (A⁻ᵀ, gradients) / `_perm` (A⁻¹, `return_inv`), `_lu_parts` |
| `src/fermix/_pfinv.py` | pf / slogpf backward from the forward's factors: L̃ assembly, `Y = L̃⁻¹`, `R = Yᵀ D̃⁻¹ Y`, stable Pfaffian adjugate, permutation gather `_adj_perm`; derivation in the module docstring |
| `src/fermix/_fallback.py` | generic XLA paths: `slogdet`, masked Parlett–Reid `slogpf`, `_lu_parts_generic`, `_lu_masked` (exact LU for singular batches), `_pf_parts_generic`, shared adjugate formula `_pf_adj_blocks` |
| `src/fermix/_poly.py` | explicit polynomials (det n ≤ 2, pf n ≤ 4: larger ones lose digits, see its docstring) |
| `src/fermix/_common.py` | launch tables (`Tune`, `TUNES[arch][kind]` with arch `hopper` / `ampere` / `rtx`, `_derive`, `OVERRIDE`; `_arch` picks the table by the device's shared memory, `_shared_kb`), layout cost model (`_panel_layout`), padding, `batch_any`, block offsets and shared launchers (`_Blk`, `_shared`, `_per_class`) |
| `tests/test_fermix.py` | suite over the four dtypes (CUDA: the kernels; elsewhere: the generic path, ~6 min); enables `jax_enable_x64` at import |
| `.github/workflows/` | CI: black + pyright (`lint.yml`), pytest on CPU, also at the floor jax 0.11.0, jax-triton 0.5's (`tests.yml`) |
| `plots/` | **tracked** README figures (`.pdf` + `.png`), written by `benchmarks/plot_benchmark.py` from `benchmark_data.md` §0 (the GH200 n-sweep) |
| `benchmarks/` | untracked tooling: `sweep_n.py` (timings, n-sweep tables), `tree_cmp.py` (this tree against a reference tree, bit for bit, in one process), `ab_bench.py` (their interleaved timing; case lists in `cases/`), `compile_time.py` (cold compile by stage and per-kernel Triton compile times), `hlo_cmp.py`, `gated_run.py` / `idle_stages.sh` / `archive_stages.py` (timing in idle-GPU windows), `pf_accuracy.py` / `lu_accuracy.py` / `pf_singular.py` (errors vs 64-bit), `small_bench.py` (n ≤ 32: this tree vs a reference tree vs lrux's fused kernels), `tile_check.py` / `small_check.py` (bit-identity sweep and B = 4096 check of the tile kernels), `removed_variants_2026-12-01.tar.gz`. Written against the Pallas launchers and not ported: `mgpu_bench.py`, `tile_tune.py` |

Origin: `Hubbard_Next_Neighbor_SC/project/fast_linalg/fastslog.py` (frozen); develop here.

## Rules

- Keep README.md simple.
- The code should be efficient under `jax.vmap`.
- Backward priority: stability > forward-backward match > efficiency.

## Workflow

- Test: `cd ~/fermix && CUDA_VISIBLE_DEVICES=<id> XLA_PYTHON_CLIENT_PREALLOCATE=false python -m pytest -q`
  (the four dtypes ~25 min on a GPU; complex kernels compile 2–4× slower). The environment needs `jax-triton`
  (which brings `triton`): without it a GPU run tests the generic path. Pick a GPU with free memory
  (`~/.claude/scripts/local_status.sh`). Ad-hoc scripts import the checkout (`pip install -e .` or `PYTHONPATH=src`).
- Any kernel change: the full suite at small batch **and** a B = 4096 case (cross-program hazards of in-place grid
  kernels only show at large batch). A change that should not alter the arithmetic is checked bit-for-bit against
  a reference tree in one process (`benchmarks/tree_cmp.py`), a change of speed with `benchmarks/ab_bench.py`.
- `python -m black .` and `python -m pyright` must be clean (CI). Both skip `benchmarks/`: `black benchmarks/*.py`.
  pyright also skips `src/fermix/_kernels` (the DSL is Python syntax with Triton's semantics; the Triton compiler
  checks it when a kernel is first lowered, so a new kernel path needs a GPU run).
  Black at 88 columns; split a long line with a named intermediate, not nested parentheses.
- Timing on the shared box is ±15–30 % noisy: compare only interleaved same-run A/B minima, on an idle GPU.
- Launch parameters come from `_common.TUNES[arch][kind]` (kind `f32` / `f64` / `c64` / `c128`); never hard-code
  them in a kernel call. Retune with `benchmarks/tune.py` and add a table entry (`_derive` only scales the float32
  entry by the register cost).
- Notes: keep `CLAUDE.local.md` current and **short** (it is loaded into every session): state, conclusions with
  headline numbers, dead ends, gotchas, each pointing at its source. Timing tables go to `benchmark_data.md` (GH200
  n-sweeps: §0, then `python benchmarks/plot_benchmark.py`), long dated records to `notes_history.md`. Never put
  anything the repo needs to ship there. Older history: `git show c640eeb:.agents/notes/development-history.md`.

## Invariants

- **Kernels are dtype-generic** (`_kernels/field.py`; the DSL's rules are in `_kernels/__init__.py`). A value is a
  tensor (real kinds) or a `CVal` (complex: a `triton.aggregate` of two tensors); matrix buffers are *parts* (tuples
  of real component arrays outside, tuples of pointers in a kernel). In a kernel never use `tl.where` / `tl.sum` /
  `tl.abs` / `1 / x` on a value: use `where` / `vsum` / `abs1` (pivoting) / `mag` (log) / `recip` / `unit`,
  `dot(a, b, PREC)`, `ld` / `st` / `mld` / `mst` (masked: the rows of an overhanging tile), and `fzeros` / `feye` /
  `fone`. Element offsets are int32, the batch offset int64 (`at(p, bidx * (N * N))`). `/` is not IEEE division in
  Triton (`div.full`), `tl.exp` is approximate (`fexp`), `tl.argmax` lets a NaN win (`argmax`): the helpers keep
  the arithmetic of the Pallas kernels, bit for bit (`benchmarks/tree_cmp.py` against a reference tree).
- **A kernel's operands: every input pointer, then the fresh outputs** (the order in which jaxlib hands over the
  buffers; a kernel wired the other way silently writes into its inputs). `_tcall` asserts it and returns the
  `InOut` / `Out` results in argument order. Each new set of `tl.constexpr` values is a new compiled kernel (a
  second or two): what varies from block to block is an operand — the block offset (`_Blk.blk`, read with
  `block_offset`, whose `tl.multiple_of` hint keeps the loads vectorised), the inner panel index — and the row
  chunks of a panel are absolute (`_common._panel_layout`), so the blocks that pad to the same tile share one
  kernel. Static block offsets measured no faster (2026-12-21: the U-row and inter-panel kernels, n = 1024).
- **Pivot rows are a permutation whatever the data.** The row maps a panel writes from its pivots (`src`, `pos`,
  `physn`, `posn`) are addresses for the kernels after it, so the search (`kernels.lu.argmax_chunks`) counts a
  NaN as the largest candidate: one that merely tied with the −1 of a row out of the search could hand that row
  back, leaving entries never written and stores past the member's rows (an illegal memory access in the gradient
  of a blocked slogpf with a NaN member — also in the Pallas trees). Test:
  `test_nonfinite_member_leaves_the_others_alone` (the other members' results do not change by a bit).
- **Forward and backward agree bit-for-bit; the forward's efficiency comes first** (the forward of a
  `return_inv=True` call being value and inverse together, see below). The `custom_jvp` rules return
  their own primal (slogdet / det from the gradient's LU, slogpf / pf from `_pf_core(factors=True)`), so every
  shared configuration (block, tiles, warps, precision, padding, Mosaic or Triton per block) is resolved the same
  way in both, from n and dtype only — never from B, which is 1 under `jax.vmap`. Never give the backward its own
  knob. A forward and its gradient run different compiled programs that make the same expressions — the tile
  kernels, and the Parlett–Reid panel, whose forward variant skips the factor stores (`d`, `par` None: 3–20 %
  faster panels; always writing them was tried on 2026-12-21 and cost the forward that) — which is why every
  kernel is compiled without floating-point contraction (`enable_fp_fusion=False` in `_triton._bind`) and why
  Blackwell needs a sound assembler (below). Tests: `test_grad_primal_is_bit_identical_to_forward`,
  `test_tiny_n_grad_primal_is_bit_identical_to_forward`, `test_generic_branch_grad_primal_matches_forward`.
- **Adjugate gradients (det, pf) come from one factorisation**: det from the packed LU's own diagonal, pf's
  adjugate from the Parlett–Reid factors (an LU of S has a non-skew backward error). Tests:
  `test_det_grad_near_singular`, `test_pf_grad_near_singular`.
- **`return_inv=True` is a forward of its own.** Its forward is the value *and* the inverse, from one
  factorisation, and its path is the fastest for that pair, chosen in `api` separately from the plain call's
  (`_tile_max`: `Tune.lu_tile_inv_max_n` / `pf_tile_inv_max_n`, and the pf tile orientation
  `pf_tile_inv_tr_min`); its jvp rules return its own outputs. Where both calls take the same path (always past
  n = 32 and off a GPU) the value is the plain call's bit-for-bit and the inverse is the gradient's own:
  slogdet / det `_lu_parts(transpose=False)`, the same Z as the gradient, gathered untransposed by `_perm` (a
  row-strip gather like `_adj_perm`) instead of transposed by `_permT`; slogpf / pf `_pf_parts`'s S⁻¹
  (adjugate=False). pf's jvp needs the adjugate and S⁻¹ together (`inverse=True`); S⁻¹ is formed outside the
  second-zero `lax.cond`, with the forward's op sequence. The inverse is zero for an exact zero pivot (det masks
  it after `_det_gradT`, which needs U~⁻¹ unmasked). The inverse's tangent −A⁻¹ dA A⁻¹ uses `Precision.HIGHEST`
  matmuls (XLA's default is TF32 for float32 on GPU). Tests: `test_return_inv_values` (path-aware: `same_path`),
  `test_return_inv_derivatives`, `test_return_inv_singular_and_odd_n`.
- **No jvp rule runs a kernel** (a kernel call has no JVP: jax-triton's primitive raises on it, also for the
  untaken branch of a `lax.cond`). Past the polynomials a rule takes the inverse from `*_inv_diff` or, for det /
  pf, value and adjugate from `*_adj_diff`: `custom_jvp` functions whose own rules are written in their outputs
  (the adjugate's through the `inverse=True` instance: d adj = d det A⁻¹ − adj dA A⁻¹), so any order of
  differentiation is one kernel run plus matrix products. det / pf keep the exact first derivative at a singular
  matrix; their higher ones lose the terms formed with its (zero) inverse. Test: `test_second_derivatives`.
- **Up to n = 32: one register tile per matrix, one kernel per call** (`_tile.py`). The limits are where the
  call's *forward* stops winning: for a plain call (the value; its gradient follows) `Tune.lu_tile_max_n` = 32 /
  16 / 16 / 8 for f32 / f64 / c64 / c128 and `pf_tile_max_n` = 32; for `return_inv=True` (value with inverse)
  `lu_tile_inv_max_n` = `pf_tile_inv_max_n` = 32. `api` resolves the path (`fast` = "tile") per call.
  The value-only kernel and the ones that also return the inverse or the adjugate make the same pivots and form
  (sign, logabs) from them with the same code (`_lu_write_sl`; the Parlett–Reid loop is shared outright) — the
  bit-identity of a plain forward and its gradient depends on it. What must stay shared between those: the pf
  orientation (`Tune.pf_tile_tr_min`: rows and columns of the stored tile differ in the last bit; a
  `return_inv=True` call has `pf_tile_inv_tr_min` for its two kernels) and every operation on the
  not-yet-eliminated entries; what may differ: the warps (`pf_tile_warps` / `pf_tile_inv_warps`: the only float
  reduction feeding the value sums one (N ≤ 32,) vector, whose order has not depended on them on any GPU tried)
  and the value-only LU's column strips. Singular cases are decided per matrix inside the kernel (no `lax.cond`): det's adjugate for one or two
  zero pivots from a column and a row of the Gauss–Jordan result, pf's from the isolated smallest pivot, a second
  zero pivot by the mean of two lifted passes. Explicit polynomials only for det n ≤ 2 and pf n ≤ 4. Tests:
  `test_single_tile_sizes`, `test_small_n_is_one_kernel`, `test_small_n_is_accurate_when_ill_conditioned`; check a
  kernel change with `benchmarks/tile_check.py` (bit-identity over the three tiles and four dtypes) on a GPU.
- **Cheap under `jax.vmap`.** Inside a vmap each call has B = 1, and a `lax.cond` on a batched predicate becomes a
  `select` that runs both branches: batch-level predicates go through `_common.batch_any` (a `custom_vmap` that also
  reduces over the mapped axis); the branches must agree wherever both are valid. Batch-level float reductions that
  feed a value (`_lu_det`, `_pf_adj_coeffs`, `_pf_value`) are pairwise trees (`_fallback._pairwise`). The generic
  path takes (sign, logabs) from the pivots after its loop (`_slog_from_pivots`), never from a product carried in
  the loop (XLA's CPU backend fuses multiply-adds differently per compiled loop body). No (B, N, N) XLA reductions
  (their GPU compile blows up with B and N). Test: `test_vmap_matches_batched` (a few ulp off on aarch64 CPUs with the
  floor jax 0.11.0, complex kinds: XLA fusion); benchmark `benchmarks/vmap_bench.py`.
- **Generic dispatch between the tile and the blocks, and at large n.** slogdet / det take the generic cuSOLVER
  path from the call's tile limit up to n = `Tune.lu_generic_max_n` (the wide kinds only: a plain call at 17–40 /
  17–48 / 9–48 for f64 / c64 / c128, `return_inv=True` at 33–40 / 33–48 / 33–48) and for
  n > `Tune.lu_generic_above_n` (the wide kinds at large n; never float32); det's "small" mode
  there reruns the blocked kernels only for a batch with an exact zero pivot. Dispatch depends on n and dtype,
  never B. slogpf / pf always use the kernels. Off a GPU the generic path is silent up to n = 32
  (`test_small_n_does_not_warn`).
- **The kernels need jax-triton and a sound assembler; otherwise the generic path, with a warning.**
  `_triton.triton_error()` gives the reason: jax-triton missing or not importable (it needs Linux, Python ≥ 3.12,
  jax ≥ 0.11), a release `_tcall` was not written against (it binds the primitive behind `triton_call` — no public
  interface: `JT_VERSION` ≤ release < `JT_VERSION_END`; run the suite on a GPU before raising the end), or a
  Blackwell GPU with an old assembler. Then `_use_kernels` warns and every kind takes the generic path with **no
  kernel call in the program** (an untaken cond branch is still compiled); det runs its "xla" mode, with the
  zero-pivot gradient from `_fallback._lu_masked` (cuSOLVER's batched getrf is not a valid LU of a singular
  matrix). Test: `test_gpu_without_jax_triton_falls_back`.
- **The assembler is jaxlib's, not ours.** Triton writes PTX; jaxlib assembles it when a kernel first runs, with
  the first ptxas in its search order: `bin/` of the working directory, the PATH, `$CUDA_HOME`, `/usr/local/cuda`,
  `/opt/cuda`, then the CUDA wheel next to its plugin (`_triton._assemblers` mirrors it; a system CUDA wins over
  the wheel). (1) The PTX version: Triton writes the version of the ptxas it ships (9.4 from compute capability 9),
  which the CUDA 12 plugin's ptxas refuses, so `_ptx_version` lowers it to what the oldest candidate accepts and
  never raises it. (2) **From compute capability 10 the kernels need ptxas ≥ 13.1** (`_assembler_error`). Measured
  on an RTX PRO 6000 Blackwell (cc 12.0), the same PTX per release: 12.8 / 12.9 miscompile the 2048-row, 16-warp
  Parlett–Reid panel (an illegal memory access, or silently a wrong value); 12.9 / 13.0 contract a packed
  `mul.rn.f32x2` feeding a packed `add.rn.f32x2` into an FMA despite the rounding modifiers (LLVM packs pairs of
  float32 operations from sm_100; which ones depends on the whole kernel, so the value-only and the full tile
  kernels differ in the last bit). Test: `test_assembler_rules`. To try another ptxas: put it first on the PATH.
- **Registers per thread are a launch parameter** (`.maxnreg`; `_tcall(regs=...)`, default `_triton._registers`).
  With `.reqntid`, ptxas picks a register count that trades spills against programs per SM, and picks badly for
  the code Triton 3.9 writes: (1) a 16- or 32-warp panel of a tall tile gets half of what one program alone could
  have (the first complex128 Parlett–Reid panel at n = 2048: 3.70 ms, 2.42 with the cap of one program per SM), so
  from 8 warps a program gets that cap; (2) below 8 warps the cap spelled out costs GPU-filling batches 4–10 % on
  Ampere and Hopper (left to ptxas there) but is needed on Blackwell, where complex128 slogdet is 2–3.6× slower
  without it; (3) the tables tuned on the Pallas lowering are off where a kernel spills: complex128 on Hopper
  runs 16 warps above 512 panel rows (`HOPPER_KIND_OVERRIDES`), and the A100's float32 trailing GEMM is the 4-tile
  loop with two stages (`A100_GEMM_OVERRIDES`: one tile per program was 1.23× the Pallas kernel's time; complex64
  must stay at one tile — any loop falls off the register cliff there, 17× — and two stages for complex128 put
  its forced 128-column block past the A100's shared memory). To time one kernel of two trees, time a core with that launcher stubbed out (the difference is the
  kernel).
- **The table follows the shared memory of a program** (`_common._shared_kb`, by compute capability; `_arch()`):
  `hopper` with 227 KB (H100 / H200; the data-centre Blackwell parts, untested), `ampere` with 163 KB (A100; also
  off a GPU, for the dispatch limits), `rtx` with 99 KB (every RTX-class part, cc 12 included: the Ampere values
  without the A100's GEMM retune, as timed on an RTX PRO 6000). The Hopper table's complex and 128-column
  trailing tiles need 112–208 KB; every default-path kernel of the `rtx` table fits 99 KB (largest 96 KB), the
  forced `block=128` with complex128 does not (162 KB), nor does any table select it there. Check a table change
  for the smaller parts by lowering for their capability (no launch needed) and reading Triton's `shared` per
  kernel.
- **Two regimes, one kernel body.** Up to `Tune.latency_min_n` (1024): throughput layouts (chunked register tiles
  from the `_layout` cost model, exact grids). Above: latency mode — one power-of-2 tile per block (`_lat_layout`;
  it may overhang, rows past n are masked: `mld` / `mst`), rolled column steps, the `lat_rows_*` /
  `pf_lat_rows_*` warp ladders, and grids rounded to `_grid_class` (`GUARD`: the empty programs return), so the
  blocks of a tile class share one compiled kernel and, through `_per_class` / `_shared` (one `jax.jit` object per
  configuration), one trace and lowering. The block offset is an operand in both regimes (`_common._Blk`). A launcher takes its arrays
  positionally and everything else as hashable keywords, and reads nothing else that can change (the key is the
  keywords, the tile class and `OVERRIDE`). Above n = 2048 the LU uses 128-column blocks (`Tune.lu_block_huge`,
  `_lu._update_schedule`). Pivoting is virtual: rows never move, the trailing kernels gather through `src` (a
  physical-swap variant was a wash or a loss on an H200 and was removed). Test:
  `test_latency_mode_blocks_share_their_launchers`; time large n with `benchmarks/large_n.py`.
- **The launchers trace without a GPU** (the Triton compiler only runs when a call is lowered for CUDA): their
  operands, grids and constants, for the overhanging tiles too, are checked wherever jax-triton is installed. Test:
  `test_latency_mode_programs_trace_on_any_backend`.
- **Compile time** = Triton's compile of each distinct kernel (front end in Python, MLIR / LLVM back end; a
  second or two each, in the `compiling()` thread pool: about the slowest kernel instead of their sum), XLA's
  compile of the program, and — at the first call — jaxlib's ptxas run per kernel. Nothing of the kernels is
  cached across processes (jax's persistent cache keeps the XLA program, not the Triton and ptxas work). Keep the
  distinct kernels few (operands instead of constants, shared tile classes) and their bodies small (rolled
  loops: `TritonGPUCoalesce` is quadratic in the kernel size); check with `benchmarks/compile_time.py`.
- **pf gradient permutation** (`_pfinv._adj_perm`): out[i, j] = PT[q[i], q[j]] with q = g0⁻¹, a row-strip gather
  (tm whole output rows per program, `pf_perm_tn`-column passes of `pf_perm_tile` elements) with contiguous stores.
  Keep the per-element expression `-(a1 * tile + a2 * rank2)` (bit-identity).

## Mosaic GPU trailing update (`_mgpu.py`)

Replaces the Triton trailing kernel per block for float32 / complex64 with `prec="tf32x3"`, compute capability 9
and `_mgpu.MGPU_JAX` ≤ jax < `MGPU_JAX_END`, from `Tune.lu_mgpu_min_m` / `pf_mgpu_min_m` trailing rows (Hopper
table: LU 256 f32 / 128 c64, pf 128; `Tune` default and Ampere: `1 << 30`, never). Forward and gradient take it
together; it leaves the Triton kernel's trailing matrix. Gains (GPU-filling batches, GH200 / H200): slogdet forward
up to 1.5x (f32) / 1.8x (c64), slogpf up to 1.3x / 1.2x, gradients 1.03–1.25x, for 1.1–2x the cold compile
(`CLAUDE.local.md`). Blackwell keeps Triton: `wgmma` is sm_90a, and jax 0.12 lowers `tcgen05.mma` for f16 / fp8 /
i8 only (the data-centre parts read the Hopper table, untested; the RTX-class ones the Ampere table). The jax range is closed above (private entry point): run the suite on a
Hopper GPU with a new jax series, then raise `MGPU_JAX_END`. What must hold:

- **LU.** `src` is a swap permutation, so `kernels.patch.lu_patch` (Triton, before the update) moves the ≤ b displaced
  rows to the pivot positions (their trailing part over the dead pivot rows of P; their L rows swapped with the
  pivot rows' in the panel columns) and TMA reads contiguous tiles. The gradient follows: `_lu_core(factors=True)`
  reports the number of leading Mosaic blocks and `_inverse._packed_lu` reads their panels through the swapped rows;
  any change to the `pos` / `src` bookkeeping must keep that. TF32 `wgmma` takes no transposed operand, so the U-row
  kernel stores its tiles a second time, transposed (`_urow_call(ut=True)`).
- **pf (swap order).** `kernels.pf.pf_panel` with `SWAP` makes the Triton path's pair steps; only the next block's row order
  differs: the positions that pair rows leave past the block's first b are taken by the unused head rows (≤ b / 2
  per block), so the trailing square stays contiguous; `_pf_swap_order` leaves the slot table in
  `physn[r0 : r0 + b]` (`_mgpu._slots`). `kernels.patch.pf_patch` gathers the one operand buffer [tau | w | x]
  (B, N, 48), copies the displaced rows into dead rows of P and passes their columns as x = Rᵀ with one-hot
  selectors and a column mask: displaced columns are *replaced, never cancelled* (a cancelling correction would
  turn exact zero rows into round-off and lose a zero pivot). Only the tiles on and below the diagonal are
  computed, each mirrored through `layout_cast(.., WGMMA_TRANSPOSED)`; the stored matrix is exactly skew except
  inside the diagonal tiles, which is sound because the panel only reads rows. Parity: inversions among the pair
  rows + one per pair row above each unused head row. Mosaic blocks come first; the first Triton block after them
  runs its panel with `ident=True`. b = 32 only (`_pfinv` builds 32×32 leaf inverses). The factors keep the
  Triton path's format, so `_pfinv` needs nothing new.
- **Accuracy.** The tensor core truncates its TF32 operands, so each tile is split in shared memory into
  hi = round-to-TF32 and lo = x − hi by bit arithmetic (`_tf32_split`: not Veltkamp, Mosaic contracts multiply-adds;
  not truncation, which is biased). One accumulator per real product, cross terms before the leading product (a
  shared complex64 accumulator had 3x the error). Test: `test_mgpu_complex_parts_are_equally_accurate`.
- **Lowering limits.** Tiles are multiples of 64 (`trail_layout` shrinks the column tile in steps of 64); one
  program fits 227 KB of shared memory (complex64 LU with 128-column blocks does not: Triton); a dynamic offset
  needs `pl.multiple_of(r0, b)`; the output aliases Q through the private `jax._src.pallas.mpmd._mpmd_map` (checked
  by `_api_ok`; `jax.new_ref` fails inside `custom_jvp`); the call is a `custom_vmap` that folds the mapped axis
  into the batch (a Mosaic body has no batching rule; the block offset is an argument, not a closure); the grid is
  one flat axis (`_trail_launch`: Mosaic launches the first grid axis on CUDA's z, limit 65535). Dynamic offsets
  in both regimes, launchers through `_common._shared`.
- **Tests.** `test_mgpu_trailing_update`, `test_mgpu_pf_update` (Hopper only), `test_mgpu_default_dispatch`,
  `test_mgpu_batch_past_the_grid_limit`. Every block Mosaic: `lu_mgpu_min_m = pf_mgpu_min_m = 0` in `_common.TUNES`
  before `pytest.main`; Triton only: `1 << 30`. Benchmark: `benchmarks/mgpu_bench.py` (`--func slogpf`, `--micro`).
