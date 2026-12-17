"""CPU PTX oracle: run a corpus Triton kernel without a GPU.

Each Triton kernel in the corpus is compiled to PTX by Triton itself (no GPU
or CUDA driver is needed for that step) and the PTX is executed on gpuemu's
functional PTX interpreter (``gpuemu-ptx``, via its ``ptx_run`` example
binary). The kernel's own ``run()`` host code is used unchanged: it is
executed against a tiny stand-in for the few ``torch`` calls it makes, and the
``kernel[grid](...)`` launch is routed to the interpreter.

Scope (what is honest to claim):

* The interpreter supports the scalar/elementwise PTX subset in fp32. It has
  no fp16 instructions, no shared memory scheduling and no warp shuffles or
  tensor-core ops, so kernels whose PTX uses those are reported as
  ``unsupported`` and are **not** given a verdict. In practice that leaves the
  ten elementwise Triton ops (seven controls, three buggy variants) in fp32.
* The PTX targets ``sm_86`` (the RTX 3060 / A10 class used in the papers).
  This is Triton's code generation for that target, interpreted on a CPU; it
  is not a measurement on a GPU.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

PTX_TARGET_ARCH = 86  # sm_86: RTX 3060 / A10 class

# PTX features the interpreter cannot execute faithfully. Kernels whose PTX
# contains any of these are refused instead of being given a verdict.
_UNSUPPORTED = [
    (re.compile(r"\.shared\b"), "shared memory"),
    (re.compile(r"\bbar\.sync\b|\bbarrier\b"), "barriers"),
    (re.compile(r"\bshfl\."), "warp shuffles"),
    (re.compile(r"\b(w)?mma\b|\bldmatrix\b"), "tensor-core ops"),
    (re.compile(r"\b(atom|red)\."), "atomics"),
    (re.compile(r"\.(f16|bf16|f16x2|b16)\b"), "16-bit floats"),
]


class UnsupportedKernel(RuntimeError):
    """The kernel's PTX uses features the interpreter does not support."""


def find_ptx_runner() -> Optional[str]:
    """Locate gpuemu-ptx's ``ptx_run`` example binary.

    ``GPUEMU_PTX_RUN`` wins; otherwise look in a sibling ``gpuemu`` checkout
    (``cargo build --release -p gpuemu-ptx --example ptx_run``).
    """
    env = os.environ.get("GPUEMU_PTX_RUN")
    if env and Path(env).exists():
        return env
    code_dir = Path(__file__).resolve().parents[2]
    for prof in ("release", "debug"):
        p = code_dir / "gpuemu" / "target" / prof / "examples" / "ptx_run"
        if p.exists():
            return str(p)
    return None


def ptx_unsupported_features(ptx: str) -> list:
    return [why for rx, why in _UNSUPPORTED if rx.search(ptx)]


# --------------------------------------------------------------------------
# A minimal stand-in for the torch calls the corpus kernels' run() makes.
# --------------------------------------------------------------------------
class _HostTensor:
    def __init__(self, arr: np.ndarray):
        self.arr = np.ascontiguousarray(arr)

    @property
    def dtype(self):
        return self.arr.dtype

    def to(self, device=None, dtype=None):
        return _HostTensor(self.arr.astype(dtype) if dtype is not None else self.arr.copy())

    def stride(self, dim=None):
        st = tuple(s // self.arr.itemsize for s in self.arr.strides)
        return st if dim is None else st[dim]

    @property
    def shape(self):
        return self.arr.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def _torch_stub() -> types.ModuleType:
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: True)
    t.float16, t.float32, t.float64 = np.float16, np.float32, np.float64
    t.from_numpy = lambda a: _HostTensor(a)
    t.empty_like = lambda x: _HostTensor(np.zeros_like(x.arr))
    t.empty = lambda shape, device=None, dtype=None: _HostTensor(np.zeros(shape, dtype=dtype))
    return t


_PTR = {np.dtype(np.float32): "*fp32", np.dtype(np.float16): "*fp16",
        np.dtype(np.float64): "*fp64"}


class _Launcher:
    """Stands in for a ``@triton.jit`` function inside a kernel module."""

    def __init__(self, jit_fn, runner: str, cache: dict):
        self.fn = jit_fn
        self.runner = runner
        self.cache = cache

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self._launch(tuple(grid), args, kwargs)

    def _compile(self, args, kwargs):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        params = self.fn.params
        signature, constexprs = {}, {}
        for p, a in zip([p for p in params if not p.is_constexpr], args):
            if isinstance(a, _HostTensor):
                signature[p.name] = _PTR[a.dtype]
            elif isinstance(a, (int, np.integer)):
                signature[p.name] = "i32"
            else:
                signature[p.name] = "fp32"
        for p in params:
            if p.is_constexpr:
                signature[p.name] = "constexpr"
                constexprs[p.name] = kwargs[p.name]
        key = (self.fn.__name__, tuple(sorted(signature.items())),
               tuple(sorted(constexprs.items())))
        if key not in self.cache:
            src = ASTSource(fn=self.fn, signature=signature, constexprs=constexprs)
            k = triton.compile(src, target=GPUTarget("cuda", PTX_TARGET_ARCH, 32))
            self.cache[key] = (k.asm["ptx"], k.metadata.num_warps, k.metadata.name)
        return self.cache[key]

    def _launch(self, grid, args, kwargs):
        ptx, num_warps, entry = self._compile(args, kwargs)
        bad = ptx_unsupported_features(ptx)
        if bad:
            raise UnsupportedKernel(f"{entry}: PTX uses {', '.join(bad)}")
        n_ptx_params = len(re.findall(r"\.param\s", ptx.split("{", 1)[0]))
        with tempfile.TemporaryDirectory(prefix="gpuemu-ptx-") as tmp:
            specs, tensors = [], []
            for i, a in enumerate(args):
                if isinstance(a, _HostTensor):
                    path = os.path.join(tmp, f"arg{i}.bin")
                    a.arr.tofile(path)
                    specs.append(f"inout:{path}")
                    tensors.append((a, path))
                elif isinstance(a, (int, np.integer)):
                    specs.append(f"s32:{int(a)}")
                else:
                    specs.append(f"f32:{float(a)}")
            # Triton appends scratch-pointer params (global/profile scratch);
            # these kernels never touch them.
            specs += ["zeros:16"] * (n_ptx_params - len(specs))
            ptx_path = os.path.join(tmp, "kernel.ptx")
            Path(ptx_path).write_text(ptx)
            g = list(grid) + [1] * (3 - len(grid))
            cmd = [self.runner, ptx_path, entry, ",".join(map(str, g)),
                   f"{32 * num_warps},1,1", *specs]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                raise RuntimeError(f"ptx_run failed: {p.stderr.strip()[:300]}")
            for t, path in tensors:
                t.arr[...] = np.fromfile(path, dtype=t.arr.dtype).reshape(t.arr.shape)


def ptx_run_fn(kernel_path: str, runner: str) -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """Load a corpus ``kernel.py`` and return its ``run`` routed through the PTX interpreter."""
    import triton  # noqa: F401  (fail early with a clear ImportError)
    from triton.runtime.jit import JITFunction

    saved = sys.modules.get("torch")
    sys.modules["torch"] = _torch_stub()
    try:
        spec = importlib.util.spec_from_file_location(f"ptx_{Path(kernel_path).parent.name}",
                                                      kernel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
    cache: dict = {}
    jitted = [name for name, v in vars(mod).items() if isinstance(v, JITFunction)]
    if not jitted:
        raise UnsupportedKernel(
            f"{Path(kernel_path).parent.name}: no @triton.jit kernel (not a Triton op)")
    for name in jitted:
        setattr(mod, name, _Launcher(getattr(mod, name), runner, cache))
    return mod.run
