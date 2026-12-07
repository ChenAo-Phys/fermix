# fermix — developer / agent guide

Batched `slogdet` / `slogpf` / `det` / `pf` for float32 / float64 / complex64 / complex128 on CUDA GPUs: Pallas
(Triton) kernels (one register tile per matrix up to n = 32, blocked above), a Mosaic GPU trailing update on
Hopper, a generic XLA fallback elsewhere, singular-safe gradients. Read this before touching the kernels. Local,
untracked notes: `CLAUDE.local.md` (status, conclusions, dead ends, gotchas), `benchmark_data.md` (timing tables),
`notes_history.md` (the full dated record). `docs/` is reserved for user-facing documentation.

## Layout

| file | contents |
|---|---|
| `src/fermix/api.py` | public functions (`return_inv=True` appends the inverse), dtype/device check, jaxlib gate of the 64-bit kernels (`_F64_DOT_JAXLIB`), `FermixFallbackWarning` (off a GPU only for n > 32), jitted dispatch |
| `src/fermix/_field.py` | `Field` (dtype, component dtype, k = 1 or 2 components), `CVal` (complex value as (re, im)), dtype-agnostic value ops, ref access (`ld` / `st` / `mld` / `mst`), `_pcall` |
| `src/fermix/_diff.py` | `custom_jvp` cores of the four functions, of their `return_inv` forms (`*_inv_diff`) and of the det / pf adjugates (`*_adj_diff`), `_det_gradT`, `_pf_grad_parts`, path choice (`_tiled`) and kernel / generic switch (`lax.platform_dependent`) |
| `src/fermix/_tile.py` | single-tile kernels for n ≤ 32: one program per matrix on one 8 / 16 / 32-row register tile; elimination / Gauss–Jordan (`_lu_tile_kernel`, value-only on column strips: `_lu_value_steps`), Parlett–Reid with its inverse and adjugate (`_pf_tile_kernel`); design in the module docstring |
| `src/fermix/_lu.py` | blocked LU kernels (inner panel, inter-panel update, U-row, trailing GEMM), `_lu_core` (`factors=True`) |
| `src/fermix/_pf.py` | blocked Parlett–Reid kernels (pair-step panel in compacting or swap row order, mirrored lower-triangle update), `_pf_core` |
| `src/fermix/_mgpu.py` | Mosaic GPU trailing update (TMA + TF32 `wgmma`) for the LU and the Parlett–Reid, its Triton patch kernels, per-block dispatch `mgpu_layout`, shared-memory budget `trail_layout`; design in the module docstring |
| `src/fermix/_inverse.py` | packed-LU assembly, diagonal-block kernels, sub-block GEMM `_bgemm`, block-recursive inverse, `_permT` (A⁻ᵀ, gradients) / `_perm` (A⁻¹, `return_inv`), `_lu_parts` |
| `src/fermix/_pfinv.py` | pf / slogpf backward from the forward's factors: L̃ assembly, `Y = L̃⁻¹`, `R = Yᵀ D̃⁻¹ Y`, stable Pfaffian adjugate, permutation gather `_adj_perm`; derivation in the module docstring |
| `src/fermix/_fallback.py` | generic XLA paths: `slogdet`, masked Parlett–Reid `slogpf`, `_lu_parts_generic`, `_lu_masked` (exact LU for singular batches), `_pf_parts_generic`, shared adjugate formula `_pf_adj_blocks` |
| `src/fermix/_poly.py` | explicit polynomials (det n ≤ 2, pf n ≤ 4: larger ones lose digits, see its docstring) |
| `src/fermix/_common.py` | launch tables (`Tune`, `TUNES[arch][kind]`, `_derive`, `OVERRIDE`), layout cost model, register triangular inverses, padding, `batch_any`, dynamic-offset launchers (`_Blk`, `_shared`, `_per_class`) |
| `tests/test_fermix.py` | suite over the four dtypes (CUDA: the kernels; elsewhere: the generic path, ~2 min); enables `jax_enable_x64` at import |
| `.github/workflows/` | CI: black + pyright (`lint.yml`), pytest on CPU, also at the floor jax 0.7.1 (`tests.yml`) |
| `plots/` | **tracked** README figures (`.pdf` + `.png`), written by `benchmarks/plot_benchmark.py` from `benchmark_data.md` §1 |
| `benchmarks/` | untracked tooling: `bench.py` / `sweep_n.py` (timings, n-sweep tables), `large_n.py` (n ≥ 2048 vs cuSOLVER), `tune.py` (`Tune` sweeps), `vmap_bench.py`, `mgpu_bench.py` (Mosaic vs Triton; `--func`, `--micro`), `gated_run.py` / `idle_stages.sh` / `archive_stages.py` (timing in idle-GPU windows), `compile_time.py` / `compile_kernels.py` / `compile_probe.py` / `lower_profile.py` / `hlo_cmp.py` (compile time, compiled-program diff), `perm_bench.py`, `pf_accuracy.py` / `lu_accuracy.py` / `pf_singular.py` (errors vs 64-bit), `small_bench.py` (n ≤ 32: this tree vs a reference tree vs lrux's fused kernels), `tile_tune.py` / `tile_micro.py` (launch variants and register-tile primitive costs of `_tile`), `tile_check.py` / `small_check.py` (its bit-identity sweep and B = 4096 check), `removed_variants_2026-12-01.tar.gz` |

Origin: `Hubbard_Next_Neighbor_SC/project/fast_linalg/fastslog.py` (frozen); develop here.

## Rules

- Keep README.md simple.
- The code should be efficient under `jax.vmap`.
- Backward priority: stability > forward-backward match > efficiency.

## Workflow

- Test: `cd ~/fermix && CUDA_VISIBLE_DEVICES=<id> XLA_PYTHON_CLIENT_PREALLOCATE=false python -m pytest -q`
  (`-k f32` ~5 min; complex kernels compile 2–4× slower). Pick a GPU with free memory
  (`~/.claude/scripts/local_status.sh`). Ad-hoc scripts import the checkout (`pip install -e .` or `PYTHONPATH=src`).
- Any kernel change: the full suite at small batch **and** a B = 4096 case (cross-program hazards of in-place grid
  kernels only show at large batch).
- `python -m black .` and `python -m pyright` must be clean (CI). Both skip `benchmarks/`: `black benchmarks/*.py`.
  Black at 88 columns; split a long line with a named intermediate, not nested parentheses.
- Timing on the shared box is ±15–30 % noisy: compare only interleaved same-run A/B minima, on an idle GPU.
- Launch parameters come from `_common.TUNES[arch][kind]` (kind `f32` / `f64` / `c64` / `c128`); never hard-code
  them in a kernel call. Retune with `benchmarks/tune.py` and add a table entry (`_derive` only scales the float32
  entry by the register cost).
- Notes: keep `CLAUDE.local.md` current and **short** (it is loaded into every session): state, conclusions with
  headline numbers, dead ends, gotchas, each pointing at its source. Timing tables go to `benchmark_data.md` (H200
  n-sweeps: §1, then `python benchmarks/plot_benchmark.py`), long dated records to `notes_history.md`. Never put
  anything the repo needs to ship there. Older history: `git show c640eeb:.agents/notes/development-history.md`.

## Invariants

- **Kernels are dtype-generic.** A value is a plain array (real kinds) or a `CVal` (complex); matrix buffers are
  *parts* (tuples of real component arrays; tuples of refs in a kernel). In a kernel never use `jnp.where` /
  `jnp.sum` / `jnp.abs` / `1 / x` / `jnp.sign` on a value: use `_field.where` / `vsum` / `abs1` (pivoting) / `mag`
  (log) / `recip` / `unit`, `dot(a, b, prec, three)`, `ld` / `st` / `mld` / `mst`, and `fld.zeros` / `fld.eye` /
  `fld.rscalar` (NumPy scalars, so x64 never changes a constant). Index arithmetic is int32
  (`lax.argmax(..., jnp.int32)`; Triton rejects int64). float64 dots need M ≥ 16, N ≥ 8, K ≥ 16 and are always
  IEEE fp64.
- **Forward and backward agree bit-for-bit; the forward's efficiency comes first** (the forward of a
  `return_inv=True` call being value and inverse together, see below). The `custom_jvp` rules return
  their own primal (slogdet / det from the gradient's LU, slogpf / pf from `_pf_core(factors=True)`), so every
  shared configuration (block, tiles, warps, precision, padding, Mosaic or Triton per block) is resolved the same
  way in both, from n and dtype only — never from B, which is 1 under `jax.vmap`. Never give the backward its own
  knob. Tests: `test_grad_primal_is_bit_identical_to_forward`, `test_tiny_n_grad_primal_is_bit_identical_to_forward`,
  `test_generic_branch_grad_primal_matches_forward`.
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
- **No jvp rule runs a kernel** (a Pallas kernel has no JVP: "JVP with aliasing not supported", also for the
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
  (their GPU compile blows up with B and N). Test: `test_vmap_matches_batched` (a few ulp off on aarch64 with jax
  0.7.1 only: XLA fusion); benchmark `benchmarks/vmap_bench.py`.
- **Generic dispatch between the tile and the blocks, and at large n.** slogdet / det take the generic cuSOLVER
  path from the call's tile limit up to n = `Tune.lu_generic_max_n` (the wide kinds only: a plain call at 17–40 /
  17–48 / 9–48 for f64 / c64 / c128, `return_inv=True` at 33–40 / 33–48 / 33–48) and for
  n > `Tune.lu_generic_above_n` (the wide kinds at large n; never float32); det's "small" mode
  there reruns the blocked kernels only for a batch with an exact zero pivot. Dispatch depends on n and dtype,
  never B. slogpf / pf always use the kernels. Off a GPU the generic path is silent up to n = 32
  (`test_small_n_does_not_warn`).
- **float64 / complex128 kernels need jax ≥ 0.9.2** (older Triton cannot lower an f64 `tt.dot`). Below
  `api._F64_DOT_JAXLIB` `_use_kernels` warns and the 64-bit kinds take the generic path with **no `pallas_call` in
  the program** (an untaken cond branch is still compiled); det runs its "xla" mode, with the zero-pivot gradient
  from `_fallback._lu_masked` (cuSOLVER's batched getrf is not a valid LU of a singular matrix). Test:
  `test_old_jaxlib_64bit_kinds_fall_back`.
- **Two regimes, one kernel body.** Up to `Tune.latency_min_n` (1024): throughput layouts (chunked register tiles
  from the `_layout` cost model, static block offsets, a kernel per block). Above: latency mode — one power-of-2
  tile per block (`_lat_layout`; it may overhang, rows past n are masked), rolled column steps, the `lat_rows_*` /
  `pf_lat_rows_*` warp ladders, and dynamic block offsets (`_common._Blk`: r0 as a (1,) int32 operand, grids
  rounded to `_grid_class`), so the blocks of a tile class share one compiled kernel and, through `_per_class` /
  `_shared` (one `jax.jit` object per configuration), one trace and lowering. A launcher takes its arrays
  positionally and everything else as hashable keywords, and reads nothing else that can change (the key is the
  keywords, the tile class and `OVERRIDE`). Above n = 2048 the LU uses 128-column blocks (`Tune.lu_block_huge`,
  `_lu._update_schedule`). Pivoting is virtual: rows never move, the trailing kernels gather through `src` (a
  physical-swap variant was a wash or a loss on an H200 and was removed). Test:
  `test_latency_mode_blocks_share_their_launchers`; time large n with `benchmarks/large_n.py`.
- **A ref slice stays inside its buffer statically, masked or not** (jax ≥ 0.12 rejects an out-of-bounds `pl.ds`).
  An overhanging latency tile indexes its rows with an int32 array (`_common._tile_rows`); array-indexed axes lead
  the indexed shape, so a slice before the array needs both axes as arrays (`gt_rows` in `_pf_panel_kernel`). Test:
  `test_latency_mode_kernels_trace_on_any_backend`.
- **Compile time** ≈ the slowest kernel (XLA compiles a program's Pallas kernels in parallel) + the serial Python
  lowering (~35–50 ms per `pallas_call`). Keep kernel bodies small (rolled `fori_loop`s, `(B, nb)` grids with
  `program_id` offsets, no per-block unrolling); check with `benchmarks/compile_kernels.py`.
- **pf gradient permutation** (`_pfinv._adj_perm`): out[i, j] = PT[q[i], q[j]] with q = g0⁻¹, a row-strip gather
  (tm whole output rows per program, `pf_perm_tn`-column passes of `pf_perm_tile` elements) with contiguous stores.
  Keep the per-element expression `-(a1 * tile + a2 * rank2)` (bit-identity).

## Mosaic GPU trailing update (`_mgpu.py`)

Replaces the Triton trailing kernel per block for float32 / complex64 with `prec="tf32x3"`, compute capability 9
and `_mgpu.MGPU_JAX` ≤ jax < `MGPU_JAX_END`, from `Tune.lu_mgpu_min_m` / `pf_mgpu_min_m` trailing rows (Hopper
table: LU 256 f32 / 128 c64, pf 128; `Tune` default and Ampere: `1 << 30`, never). Forward and gradient take it
together; it leaves the Triton kernel's trailing matrix. Gains (GPU-filling batches, GH200 / H200): slogdet forward
up to 1.5x (f32) / 1.8x (c64), slogpf up to 1.3x / 1.2x, gradients 1.03–1.25x, for 1.1–2x the cold compile
(`CLAUDE.local.md`). Blackwell reads the Hopper table but keeps Triton: `wgmma` is sm_90a, and jax 0.12.1 lowers
`tcgen05.mma` for f16 / fp8 / i8 only. The jax range is closed above (private entry point): run the suite on a
Hopper GPU with a new jax series, then raise `MGPU_JAX_END`. What must hold:

- **LU.** `src` is a swap permutation, so `_lu_patch_kernel` (Triton, before the update) moves the ≤ b displaced
  rows to the pivot positions (their trailing part over the dead pivot rows of P; their L rows swapped with the
  pivot rows' in the panel columns) and TMA reads contiguous tiles. The gradient follows: `_lu_core(factors=True)`
  reports the number of leading Mosaic blocks and `_inverse._packed_lu` reads their panels through the swapped rows;
  any change to the `pos` / `src` bookkeeping must keep that. TF32 `wgmma` takes no transposed operand, so the U-row
  kernel stores its tiles a second time, transposed (`_urow_call(ut=True)`).
- **pf (swap order).** `_pf_panel_kernel(swap)` makes the Triton path's pair steps; only the next block's row order
  differs: the positions that pair rows leave past the block's first b are taken by the unused head rows (≤ b / 2
  per block), so the trailing square stays contiguous; `_pf_swap_order` leaves the slot table in
  `physn[r0 : r0 + b]` (`_mgpu._slots`). `_pf_patch_kernel` gathers the one operand buffer [tau | w | x]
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
