"""The bridge to Triton: the kernels are Triton functions (``triton.jit``, written in
Triton's Python DSL in fermix._kernels) and are launched from JAX through jax-triton.
This module holds everything that touches jax-triton: the availability check, the
import of the kernel modules, and ``_tcall``, the launcher of one kernel over a grid.

Why not ``jax_triton.triton_call``: a kernel that updates a buffer in place gets it
there as a mutable ref (``jax.new_ref``), and jax has no state-discharge rule for the
``custom_jvp`` call the cores of fermix sit in ("No state discharge rule implemented
for primitive: custom_jvp_call", jax 0.12.2). ``_tcall`` therefore binds the primitive
behind ``triton_call`` itself, with the ``input_output_aliases`` that the ref's
discharge rule would produce. The primitive's parameters are not a public interface,
so ``triton_error`` only accepts the jax-triton releases this was written against
(JT_VERSION <= version < JT_VERSION_END); on any other one the callers fall back to
the generic path with a warning.

Compile time. jax-triton compiles a kernel (Triton's front end in Python, then its
MLIR / LLVM back end, which releases the GIL) when the call is lowered, one kernel
after the other; a blocked factorisation has dozens of distinct ones, a second or two
each. So the launches traced inside a ``compiling()`` scope hand each new kernel to
a thread pool at once (the worker lowers a function that holds just that call, which
leaves the kernel in jax-triton's cache) and the scope waits for them on exit: the
cold compile costs about the slowest kernel, not their sum. FERMIX_COMPILE_THREADS
sets the pool size (default: the CPUs of the process, at most 32; 1: no pool).

The assembler. Triton writes PTX; jaxlib turns it into machine code with a ptxas it
finds itself, when the kernel first runs. Two things follow from that ptxas (see the
section below): the PTX version the kernels may be written in, and whether they can
be used at all on a Blackwell GPU, where the CUDA 12 / 13.0 assemblers miscompile
them (``_assembler_error``, part of ``triton_error``).

Every kernel is compiled without floating-point contraction (the kernels of a path
must make the same bits of the same expressions); the registers per thread are a
launch parameter with a default by program size (``_registers``)."""

import contextlib
import functools
import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jax
import jax.numpy as jnp
from jax import tree_util
from jax.custom_batching import custom_vmap

from ._common import _cc

# the jax-triton releases _tcall runs on: from the one it was written against up to
# (not including) the first series the suite has not run on
JT_VERSION = (0, 5, 0)
JT_VERSION_END = (0, 6)
# what _tcall uses of jax_triton.triton_lib
_JT_NAMES = ("triton_kernel_call_p", "TritonFunction", "FrozenDict")
_JT_NAMES += ("_StaticArg", "_OutputPlaceholder")


def _jt() -> Any:
    """jax_triton.triton_lib, imported on first use (it pulls in the Triton
    compiler)."""
    from jax_triton import triton_lib

    return triton_lib


@functools.lru_cache(maxsize=None)
def triton_error():
    """None when the Triton kernels can be launched from this installation, otherwise
    the reason as a string: jax-triton (or the Triton compiler behind it) is missing
    or does not import, it is a release ``_tcall`` was not written against, or the
    assembler behind jaxlib is one that miscompiles them for this GPU
    (``_assembler_error``)."""
    try:
        import jax_triton

        lib = _jt()
    except Exception as e:  # not installed, or its jax / triton requirements unmet
        return (
            f"jax-triton cannot be imported ({type(e).__name__}: {e}); install it "
            'with pip install "jax-triton>=0.5,<0.6" (Linux, Python >= 3.12, '
            "jax >= 0.11)"
        )
    version = tuple(getattr(jax_triton, "__version_info__", ()))
    if not JT_VERSION <= version < JT_VERSION_END:
        lo = ".".join(map(str, JT_VERSION))
        hi = ".".join(map(str, JT_VERSION_END))
        found = getattr(jax_triton, "__version__", "unknown")
        return f"jax-triton {found} is not a supported release (>= {lo}, < {hi})"
    missing = [x for x in _JT_NAMES if not hasattr(lib, x)]
    if missing:
        return f"jax-triton has no triton_lib.{missing[0]}"
    return _assembler_error()


@functools.lru_cache(maxsize=None)
def kernels(name) -> Any:
    """The kernel module fermix._kernels.<name> (Triton functions), imported on
    first use: importing it needs the Triton compiler, importing fermix does not."""
    return importlib.import_module(f"{__package__}._kernels.{name}")


def _capability():
    """Compute capability of the default device as Triton counts it (90: Hopper), 0
    without a CUDA GPU."""
    major, minor = _cc()
    return 10 * major + minor


# ------------------------------------------------------------- the assembler
# Triton only writes the PTX of a kernel; jaxlib assembles it, with a ptxas it finds
# by itself. Two things depend on which one that is: the PTX version the kernels may
# be written in, and whether the kernels can be trusted on a Blackwell GPU at all.
@functools.lru_cache(maxsize=None)
def _ptxas_limit(path):
    """The newest PTX version (88: 8.8) that the ptxas at ``path`` assembles, None
    if it cannot be run. Asked of the assembler itself (it names its version when it
    refuses a newer one); the CUDA release it prints is only the fallback."""
    from triton.backends.nvidia.compiler import ptx_get_version

    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "version.ptx")
            with open(src, "w") as f:
                f.write("//\n.version 99.9\n.target sm_80\n.address_size 64\n")
            run = subprocess.run(
                [path, "-o", os.devnull, src], capture_output=True, text=True
            )
        limit = re.search(r"current version is '(\d+)\.(\d+)'", run.stdout + run.stderr)
        if limit:
            return 10 * int(limit.group(1)) + int(limit.group(2))
        run = subprocess.run([path, "--version"], capture_output=True, text=True)
        release = re.search(r"release (\d+\.\d+)", run.stdout)
        return ptx_get_version(release.group(1)) if release else None
    except (OSError, RuntimeError):
        return None


def _assemblers():
    """[(PTX version limit, path)] of the ptxas binaries jaxlib may use, in the order
    in which it looks for one (jax 0.12, from its "Couldn't find a suitable version
    of ptxas" message): bin/ in the working directory, the PATH, $CUDA_HOME,
    /usr/local/cuda, /opt/cuda, then the CUDA wheel next to its plugin
    (nvidia/cuda_nvcc: CUDA 12, nvidia/cu13) and the bin/ of the Python
    environment. It takes the first: a system CUDA wins over the wheel."""
    env = os.environ
    return list(
        _find_assemblers(os.getcwd(), env.get("PATH", ""), env.get("CUDA_HOME"))
    )


@functools.lru_cache(maxsize=None)
def _find_assemblers(cwd, path, cuda_home):
    found = [os.path.join(cwd, "bin", "ptxas")]
    for folder in path.split(os.pathsep):
        if folder:
            found.append(os.path.join(folder, "ptxas"))
    roots = [cuda_home, "/usr/local/cuda", "/opt/cuda"]
    for name in ("jax_cuda13_plugin", "jax_cuda12_plugin"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        for plugin in (spec.submodule_search_locations or []) if spec else []:
            site = os.path.dirname(plugin)
            for up in (site, os.path.dirname(site)):
                roots += [os.path.join(up, "nvidia", w) for w in ("cu13", "cuda_nvcc")]
            roots.append(os.path.join(plugin, "cuda"))
            env = os.path.normpath(os.path.join(plugin, *[os.pardir] * 4))
            roots += [env, os.path.dirname(env)]
    found += [os.path.join(root, "bin", "ptxas") for root in roots if root]
    out, seen = [], set()
    for path in found:
        real = os.path.realpath(path)
        if real in seen or not os.path.isfile(real):
            continue
        seen.add(real)
        limit = _ptxas_limit(real)
        if limit:
            out.append((limit, path))
    return tuple(out)


def _ptx_version(capability):
    """The PTX version to compile the kernels for, None for Triton's own choice (the
    version of the ptxas it ships: 9.4 from compute capability 9, 8.8 below). An
    older assembler stops at "Unsupported .version 9.4; current version is '8.8'"
    (the CUDA 12 plugin), so the oldest one jaxlib may use decides -- only
    downwards: never a version above Triton's."""
    default = _triton_ptx_version(capability)
    if default is None:
        return None
    lowest = min((limit for limit, _ in _assemblers()), default=default)
    return lowest if lowest < default else None


@functools.lru_cache(maxsize=None)
def _triton_ptx_version(capability):
    """The PTX version Triton writes for this capability by itself, None if the
    Triton wheel has no usable ptxas to take it from."""
    from triton.backends.nvidia import compiler

    try:
        return compiler.ptx_get_version(compiler.get_ptxas(capability).version)
    except Exception:
        return None


# From compute capability 10 the kernels need the assembler of CUDA 13.1 or newer
# (PTX 9.1). Measured on an RTX PRO 6000 Blackwell (compute capability 12.0,
# 2026-12-21), the same PTX assembled by each release:
# - ptxas 12.8 / 12.9 (the CUDA 12 plugin's) miscompiles a large kernel (the
#   2048-row, 16-warp Parlett-Reid panel of the latency mode): an illegal memory
#   access, or silently a wrong value; 13.0 and newer are sound;
# - ptxas 12.9 / 13.0 contracts a packed multiply feeding a packed add or subtract
#   (mul.rn.f32x2 -> add.rn.f32x2: LLVM packs pairs of float32 operations into the
#   f32x2 instructions from sm_100, where its SLP vectoriser finds pairs) into a
#   fused multiply-add although both carry the rounding mode that forbids it. Which
#   operations are packed depends on the whole kernel, so two kernels that make the
#   same expression differ in its last bit: a gradient's value is no longer the
#   forward's. 13.1 and newer keep them apart.
_BLACKWELL_PTX = 91


def _assembler_error():
    """None, or why the kernels cannot be trusted with the assembler jaxlib will use
    for this GPU."""
    capability = _capability()
    found = _assemblers()
    if capability < 100 or not found or found[0][0] >= _BLACKWELL_PTX:
        return None
    limit, path = found[0]
    return (
        f"the assembler {path} (PTX {limit // 10}.{limit % 10}) miscompiles Triton "
        f"kernels for this GPU (compute capability {capability // 10}."
        f"{capability % 10}); CUDA 13.1 or newer is needed there: install "
        "jax[cuda13], or put a newer ptxas first on the PATH"
    )


# ------------------------------------------------------- compiling in parallel
_lock = threading.Lock()
_pool: Any = None
_jobs: dict = {}  # compile key -> the future of its (possibly finished) compile
_scope = threading.local()


def _threads():
    """Size of the compile pool (FERMIX_COMPILE_THREADS, else the CPUs this process
    may run on, at most 32)."""
    env = os.environ.get("FERMIX_COMPILE_THREADS")
    if env is not None:
        return max(int(env), 1)
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        cpus = os.cpu_count() or 1
    return min(cpus, 32)


@contextlib.contextmanager
def compiling():
    """A scope around the tracing of kernel launches: their kernels are compiled
    in the pool while the tracing goes on, and leaving the outermost scope waits
    for them (see the module docstring). A failed compile is not raised here: the
    kernel is then compiled again, and the error reported, where the call is
    lowered."""
    depth = getattr(_scope, "depth", 0)
    _scope.depth = depth + 1
    try:
        yield
    finally:
        _scope.depth = depth
        if depth == 0:
            pending, _scope.pending = getattr(_scope, "pending", []), []
            for key, future in pending:
                if future.exception() is not None:
                    with _lock:
                        _jobs.pop(key, None)


def _compile_key(static, arrays):
    """What decides the compiled kernel of a launch: the function, its constants and
    options, and the types of its operands (not their shapes, nor the values of
    the scalars -- except that a scalar equal to 1 is a constant to Triton)."""
    kernel, spec, _, cfg, consts = static
    it = iter(arrays)
    types = []
    for kind, *rest in spec:
        if kind == "static":
            types.append((type(rest[0]).__name__, rest[0] == 1))
        elif kind == "out":
            types.append(tuple(str(dtype) for _, dtype in rest[0]) + (rest[1],))
        else:
            dtypes = tuple(str(next(it).dtype) for _ in range(rest[0]))
            types.append(dtypes + (rest[1],))  # with the nesting of the pointers
    return kernel, tuple(types), cfg, consts


def _precompile(static, shapes):
    """Lower a function that is just this kernel call (in a pool thread): the
    lowering compiles the kernel and jax-triton caches it."""
    call = jax.jit(lambda *arrays: _bind(static, arrays))
    call.lower(*(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes))


def _submit(static, arrays):
    """Start the compile of the kernel of a launch unless it has been started."""
    global _pool
    if _threads() < 2 or jax.default_backend() != "gpu":
        return
    key = _compile_key(static, arrays)
    with _lock:
        future = _jobs.get(key)
        if future is None:
            if _pool is None:
                _pool = ThreadPoolExecutor(_threads(), "fermix-triton")
            shapes = tuple((x.shape, x.dtype) for x in arrays)
            future = _jobs[key] = _pool.submit(_precompile, static, shapes)
    if not future.done():
        if not hasattr(_scope, "pending"):
            _scope.pending = []
        _scope.pending.append((key, future))


class Out:
    """A fresh output buffer of a kernel call (uninitialised: the kernel writes all
    of it that is read later), of the given shape -- batch axis first -- and dtype."""

    __slots__ = ("shape", "dtype")

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = jnp.dtype(dtype)


class InOut:
    """An operand (an array or a parts tuple) that the kernel updates in place: the
    kernel receives its pointer(s) once and the call returns the updated buffer(s)."""

    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x


class Aux:
    """An array operand without the batch axis (a block offset), the same for every
    member of the batch."""

    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x


def outs(fld, shape):
    """Fresh outputs for the parts of a buffer of the field: k Outs."""
    return tuple(Out(shape, fld.real) for _ in range(fld.k))


@functools.lru_cache(maxsize=None)
def _signature(kernel):
    """(operand names, constexpr names without a default, constexpr defaults, name)
    of a Triton function."""
    fn = _jt().TritonFunction(kernel)
    cexpr = fn.constexpr_param_names
    defaults = {k: v for k, v in fn.param_defaults.items() if k in cexpr}
    required = frozenset(cexpr - defaults.keys())
    return tuple(fn.non_constexpr_param_names), required, defaults, fn.name


def _tcall(kernel, args, grid, consts, *, num_warps, num_stages=1, regs=0):
    """Launch the Triton function ``kernel`` over ``grid`` (its first axis is the
    batch). ``args`` are the kernel's operands (its parameters that are not
    ``tl.constexpr``) in order, each one of

      - an array, a parts tuple of arrays, or a tuple of those: read-only, passed
        as pointer(s) with the same nesting;
      - ``InOut(x)``: as above, updated in place;
      - ``Aux(x)``: an array without the batch axis;
      - a Python int / float: a scalar parameter (passed by value, not part of the
        compiled kernel), or None;
      - ``Out(shape, dtype)`` or a tuple of them: a fresh output.

    jax-triton hands the kernel its buffers in the order inputs, outputs, so every
    array comes before the first ``Out`` (asserted: a kernel wired the other way
    writes into its inputs). ``consts``: the dict of the ``tl.constexpr`` parameters
    (a new set of them is a new compiled kernel). ``regs``: the registers per thread
    the kernel is compiled for (.maxnreg; 0: the default of ``_bind``) -- fewer let
    more programs share an SM. Returns the list of the ``InOut`` and ``Out`` results
    in argument order (parts as tuples).

    Under jax.vmap the mapped axis joins the batch axis (a kernel call has no
    batching rule): the arrays are reshaped, the kernel runs on one larger batch."""
    names, required, defaults, _ = _signature(kernel)
    if len(args) != len(names):
        raise TypeError(f"{kernel}: {len(args)} operands for {len(names)}: {names}")
    unknown = consts.keys() - required - defaults.keys()
    if unknown or not required <= consts.keys():
        missing = sorted(required - consts.keys())
        raise TypeError(f"{kernel}: constexprs missing {missing}, unknown {unknown}")
    B = grid[0]
    spec, arrays, results = [], [], []
    fresh = False  # an Out has been seen
    for a in args:
        if a is None or isinstance(a, (bool, int, float)):
            spec.append(("static", a))
            continue
        grouped = isinstance(a, tuple)
        leaves = a if grouped else (a,)
        if all(isinstance(x, Out) for x in leaves):
            assert all(x.shape[0] == B for x in leaves), "Out without the batch axis"
            fresh = True
            tails = tuple((x.shape[1:], x.dtype) for x in leaves)
            spec.append(("out", tails, grouped))
            results.append(tree_util.tree_structure(a))
            continue
        assert not fresh, "kernel operands: every input before the first Out"
        kind = "in"
        if isinstance(a, (InOut, Aux)):
            kind = "inout" if isinstance(a, InOut) else "aux"
            a = a.x
        leaves, tree = tree_util.tree_flatten(a)
        if kind != "aux":
            assert all(x.shape[0] == B for x in leaves), "operand without the batch"
        spec.append((kind, len(leaves), tree))
        arrays.extend(leaves)
        if kind == "inout":
            results.append(tree)
    cfg = dict(num_warps=num_warps, num_stages=num_stages, regs=regs)
    static = (kernel, tuple(spec), tuple(grid[1:]), tuple(sorted(cfg.items())))
    static += (tuple(sorted({**defaults, **consts}.items())),)
    flat = _launch(static, tuple(arrays))
    out, i = [], 0
    for tree in results:
        out.append(tree_util.tree_unflatten(tree, flat[i : i + tree.num_leaves]))
        i += tree.num_leaves
    return out


def _launch(static, arrays):
    """The kernel call of ``_tcall`` as a custom_vmap function of its arrays."""
    if getattr(_scope, "depth", 0) > 0:
        _submit(static, arrays)

    @custom_vmap
    def run(arrays):
        return _bind(static, arrays)

    @run.def_vmap
    def run_vmap(axis_size, in_batched, arrays):
        aux = [kind == "aux" for kind, *rest in static[1] for _ in _leaves(kind, rest)]

        def fold(x, batched, is_aux):
            if is_aux:
                assert not batched, "a mapped block offset"
                return x
            if not batched:
                x = jnp.broadcast_to(x, (axis_size, *x.shape))
            return x.reshape((axis_size * x.shape[1], *x.shape[2:]))

        folded = tuple(map(fold, arrays, in_batched[0], aux))
        out = _launch(static, folded)
        unfold = lambda x: x.reshape((axis_size, -1, *x.shape[1:]))
        return tuple(map(unfold, out)), tuple(True for _ in out)

    return run(arrays)


# 32-bit registers of one SM (every compute capability so far)
_REGISTERS = 65536


def _registers(num_warps, capability):
    """The registers per thread a kernel is compiled for (.maxnreg) when its launch
    names none, 0 for ptxas' own choice. Left to itself ptxas gives a large program
    fewer than one program alone could have, so that two share an SM: 32 at 1024
    threads, 64 at 512 (complex64 panels), under 255 for some of 256. Those are the
    panels of tall tiles, which spill at any count, and one program with all the
    registers is the faster one (GH200, 2026-12-21: the first complex128
    Parlett-Reid panel at n = 2048 3.70 -> 2.42 ms with 64 registers instead of 32,
    the complex64 one 1.19 -> 0.96 ms with 128 instead of 64; A100: complex128
    slogpf at n = 1024 45.4 -> 40.4 ms). So from 8 warps a program gets the cap of
    one program per SM. Below that ptxas is left alone on Ampere and Hopper -- the
    cap of 255 spelled out makes the small programs of GPU-filling batches slower
    (GH200: float32 slogpf at n = 64, B = 65536 5.47 -> 6.12 ms; A100: slogdet at
    n = 256 15.1 -> 16.3 ms) -- but not on Blackwell, where its choice starves the
    complex128 kernels (RTX PRO 6000, ptxas 13.5: slogdet at n = 128 / 512 / 1024
    2.1 / 3.3 / 3.6 times slower than with the cap)."""
    threads = 32 * num_warps
    if threads >= 256 or capability >= 100:
        return min(255, _REGISTERS // threads)
    return 0


def _leaves(kind, rest):
    """The array leaves of one entry of the operand spec (none for a static or an
    output)."""
    return range(rest[0]) if kind in ("in", "inout", "aux") else ()


def _bind(static, arrays):
    """Bind jax-triton's kernel-call primitive: the flat results, in the order of
    the InOut / Out operands. The primitive returns the fresh outputs first and the
    aliased ones after them (the order in which the launcher consumes the buffers
    after the inputs)."""
    lib = _jt()
    kernel, spec, grid_tail, cfg, consts = static
    it = iter(arrays)
    ops = []  # the operand pytree: arrays, static scalars, output placeholders
    fresh = []  # (shape tail, dtype) of the fresh outputs
    aliased = []  # (index among the array operands, array) of the InOut leaves
    order = []  # the results in argument order: ("fresh" | "alias", index)
    B = None
    pos = 0  # arrays so far
    for kind, *rest in spec:
        if kind == "static":
            ops.append(None if rest[0] is None else lib._StaticArg(rest[0]))
            continue
        if kind == "out":
            tails, grouped = rest
            holders = []
            for tail in tails:
                holders.append(lib._OutputPlaceholder(len(fresh)))
                order.append(("fresh", len(fresh)))
                fresh.append(tail)
            ops.append(tuple(holders) if grouped else holders[0])
            continue
        count, tree = rest
        leaves = [next(it) for _ in range(count)]
        if kind != "aux" and B is None:
            B = leaves[0].shape[0]
        if kind == "inout":
            for j, x in enumerate(leaves):
                order.append(("alias", len(aliased)))
                aliased.append((pos + j, x))
        pos += count
        ops.append(tree_util.tree_unflatten(tree, leaves))
    assert B is not None, "a kernel call needs a batched array operand"
    out_shapes = [jax.ShapeDtypeStruct((B, *tail), dtype) for tail, dtype in fresh]
    out_shapes += [jax.ShapeDtypeStruct(x.shape, x.dtype) for _, x in aliased]
    nfresh = len(fresh)
    aliases = {i: nfresh + j for j, (i, _) in enumerate(aliased)}
    flat_args, in_tree = tree_util.tree_flatten(ops)
    # no FMA contraction: the kernels of a path must make the same bits of the same
    # expressions (and Triton's default for it changes between releases)
    launch = dict(cfg)
    regs = launch.pop("regs")
    options: dict[str, Any] = dict(launch, num_ctas=1, debug=False)
    options["enable_fp_fusion"] = False
    ptx = _ptx_version(_capability())
    if ptx is not None:
        options["ptx_version"] = ptx
    regs = regs or _registers(launch["num_warps"], _capability())
    if regs:
        options["maxnreg"] = regs
    res = lib.triton_kernel_call_p.bind(
        *flat_args,
        fn=kernel,
        name=_signature(kernel)[3],
        in_tree=in_tree,
        out_shapes=tuple(out_shapes),
        grid=(B, *grid_tail),
        compute_capability=None,
        backend_options=lib.FrozenDict(options),
        serialized_metadata=b"",
        cost_estimate=None,
        has_side_effect=False,
        metaparams=lib.FrozenDict(dict(consts)),
        input_output_aliases=lib.FrozenDict(aliases),
    )
    start = {"fresh": 0, "alias": nfresh}
    return tuple(res[start[kind] + j] for kind, j in order)


__all__ = [
    "JT_VERSION",
    "JT_VERSION_END",
    "triton_error",
    "kernels",
    "compiling",
    "Out",
    "InOut",
    "Aux",
    "outs",
    "_tcall",
]
