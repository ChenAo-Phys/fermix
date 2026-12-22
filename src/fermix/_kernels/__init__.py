"""The GPU kernels of fermix as Triton functions (``triton.jit``; Triton's Python
DSL, compiled by the Triton compiler and launched through jax-triton, see
fermix._triton). Importing these modules needs the ``triton`` package, so nothing
outside this package imports them at module level: the launchers fetch them with
``fermix._triton.kernels(name)`` when a kernel path runs.

The DSL in a few lines, for the reader of these files. A kernel is the body of one
*program* of a grid launch (``tl.program_id``); its tensors are register tiles of
static shape. Parameters annotated ``tl.constexpr`` are compile-time constants (an
``if`` on them is resolved when the kernel is compiled, ``tl.static_range`` unrolls),
every other parameter is a pointer or a runtime scalar. A helper is a ``triton.jit``
function, compiled into its caller; one that branches on a constant needs both
branches spelled out (``if ... else``: statements after a taken ``return`` would
still be compiled). A ``for ... in range(...)`` is a real loop whose carried
variables keep their types. Module-level constants must be ``tl.constexpr``.

Conventions shared by the kernels (see field.py): a *value* of the field is a tensor
(float32 / float64) or a ``CVal`` (complex: two real tensors); a matrix buffer is
its *parts*, a tuple of one or two pointers to arrays with the batch axis first. A
kernel takes its input pointers first and the pointers of its fresh outputs last
(the order in which jax-triton hands over the buffers)."""
