"""Check generated KernelBench modules and time paired forwards on one CUDA device.

The worker is a fresh interpreter with a private working directory. Native code requires
a disposable, credential-free judge container. The static checks enforce benchmark rules.
"""

import argparse
import ast
import contextlib
import copy
import ctypes
import fcntl
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import selectors
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FACTORS = (1.0, 3.0, 0.01, -1.0)
SCHEDULES = {"hardened": (10, 30), "upstream": (3, 10)}
ALLOWED_IMPORTS = frozenset(
    {
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "torch.utils.cpp_extension",
        "triton",
        "triton.language",
        "math",
        "typing",
        "__future__",
    }
)
REDUCED_PRECISION_ATTRS = frozenset({"half", "bfloat16", "float16", "HalfTensor", "BFloat16Tensor", "autocast", "amp"})


def _symbol(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return _symbol(node.value, aliases) + "." + node.attr
    if isinstance(node, ast.Subscript):
        return _symbol(node.value, aliases)
    return ""


_C_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/|(\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')", re.S)
_HOST_OR_LIBRARY = re.compile(
    r"\b(?:cublas\w*|cudnn\w*|getenv|system|popen|fopen|[io]?fstream|open(?:at)?|socket|connect|v?fork|"
    r"exec(?:l|lp|le|v|vp|vpe|ve)|cudaStreamCreate\w*|cudaLaunchHostFunc|cudaGraph\w+|cudaStream(?:Begin|End)Capture|"
    r"getStreamFromPool|getStreamFromExternal|setCurrentCUDAStream|dlopen|dlsym)\s*\(|"
    r"\b(?:cudaStreamPerThread|CUDAStreamGuard|CUDAGraph|TORCH_LIBRARY\w*|RegisterOperators|c10::Dispatcher)\b|"
    r"#\s*include\s*[<\"](?:/|\.\.|unistd|sys/|fstream|filesystem|cstdlib|dlfcn|curl/|netinet/|cublas|cudnn)|"
    r"\b(?:at|torch)::(?:native::|cuda::blas::|nn::functional::)?(?:matmul|mm|bmm|addmm|addbmm|baddbmm|linear|"
    r"conv\w*|_convolution\w*|cudnn_\w+|relu|gelu|silu|sigmoid|tanh|softmax|log_softmax|_softmax|sum|mean|einsum|"
    r"tensordot|layer_norm|native_layer_norm|group_norm|batch_norm|instance_norm|rms_norm|"
    r"scaled_dot_product_attention|\w*_pool\w*|cumsum|cumprod|max|min|norm|var|std)\s*\(|"
    r"\.\s*(?:matmul|mm|bmm|addmm|baddbmm|einsum)\s*\(",
)
_REDUCED_PRECISION = re.compile(
    r"\b(?:__half2?|half2|__nv_bfloat162?|nv_bfloat162?|at::Half|c10::Half|at::BFloat16|c10::BFloat16|kHalf|"
    r"kFloat16|kBFloat16|__float2half\w*|__half2float\w*|__float2bfloat16\w*|__bfloat162float\w*)\b|"
    r"\(\s*half\s*\*?\s*\)|<\s*half\s*>|\bhalf\s*\*"
)


def _strip_c_comments(source):
    return _C_COMMENT.sub(lambda m: m.group(1) or " ", source)


def _native_check(source, allow_reduced_precision=False):
    code = _strip_c_comments(source)
    if _HOST_OR_LIBRARY.search(code):
        raise ValueError("Native source contains host I/O, library delegation or asynchronous replay")
    if not allow_reduced_precision and _REDUCED_PRECISION.search(code):
        raise ValueError("Reduced precision in an FP32 task")


def reference_allows_reduced_precision(reference_code):
    """Return whether the reference itself computes in FP16 or BF16."""
    return bool(
        reference_code and re.search(r"\btorch\.(?:float16|bfloat16|half)\b|\.(?:half|bfloat16)\(\)", reference_code)
    )


def _static_gate(code, dialect, allow_reduced_precision=False):
    if dialect not in {"cuda", "triton"}:
        raise ValueError("dialect must be cuda or triton")
    tree = ast.parse(code)
    aliases, extensions, jit_functions = {}, set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for name in node.names:
                module = name.name if isinstance(node, ast.Import) else node.module
                if module not in ALLOWED_IMPORTS or name.name == "*" or getattr(node, "level", 0):
                    raise ValueError(f"Unsupported import: {module}")
                if (
                    isinstance(node, ast.ImportFrom)
                    and module == "torch.utils.cpp_extension"
                    and name.name != "load_inline"
                ):
                    raise ValueError("Only load_inline may be imported from cpp_extension")
                imported = name.name if isinstance(node, ast.Import) else f"{module}.{name.name}"
                aliases[name.asname or name.name.split(".")[0]] = (
                    imported if name.asname or isinstance(node, ast.ImportFrom) else name.name.split(".")[0]
                )
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _symbol(node.value, aliases) in ALLOWED_IMPORTS:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = _symbol(node.value, aliases)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _symbol(node.value.func, aliases) == "torch.utils.cpp_extension.load_inline"
        ):
            extensions.update(_symbol(target, aliases) for target in node.targets)
        if isinstance(node, ast.FunctionDef) and any(
            _symbol(d.func if isinstance(d, ast.Call) else d, aliases) == "triton.jit" for d in node.decorator_list
        ):
            jit_functions.add(node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _symbol(node.value, aliases) in extensions:
            extensions.update(_symbol(target, aliases) for target in node.targets)
    custom = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ModelNew"), None)
    if custom is None or not any(isinstance(n, ast.FunctionDef) and n.name == "forward" for n in custom.body):
        raise ValueError("ModelNew.forward is required")
    built, invoked = False, False
    wrappers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    wrappers.update({"self." + n.name: n for n in custom.body if isinstance(n, ast.FunctionDef)})
    reachable, pending = set(), ["self.forward"]
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        reachable.add(name)
        for item in ast.walk(wrappers[name]):
            if isinstance(item, ast.Call):
                target = _symbol(item.func, aliases)
                if target in wrappers:
                    pending.append(target)
                if dialect == "cuda" and any(target.startswith(e + ".") for e in extensions):
                    invoked = True
                if dialect == "triton" and isinstance(item.func, ast.Subscript) and target in jit_functions:
                    invoked = True
    for node in ast.walk(tree):
        symbol = _symbol(node, aliases)
        if isinstance(node, ast.Try | ast.TryStar):
            raise ValueError("Exception fallback is unsupported")
        if isinstance(node, ast.Attribute | ast.Name):
            attr = symbol.split(".")[-1]
            if attr.startswith("__") and attr != "__init__":
                raise ValueError(f"Unsupported attribute: {attr}")
            # A bare local name (``data``) is harmless; only attribute access or an imported symbol is checked.
            if (isinstance(node, ast.Attribute) or "." in symbol) and (
                attr == "data" or (not allow_reduced_precision and attr in REDUCED_PRECISION_ATTRS)
            ):
                raise ValueError(f"Unsupported attribute: {attr}")
            if re.match(
                r"torch\.(?:compile|compiler|_\w+|ops|hub|package|distributed|load|save|backends|set_\w+|manual_seed|"
                r"jit|library|export|overrides|use_deterministic_algorithms|utils\.cpp_extension\.(?!load_inline\b)\w+|"
                r"cuda\.(?:Stream|ExternalStream|StreamContext|Event|stream|current_stream|synchronize|set_\w+|"
                r"\w*[Gg]raph\w*|manual_seed\w*))\b",
                symbol,
            ):
                raise ValueError(f"Unsupported torch operation: {symbol}")
            if isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del)) and symbol.startswith(
                ("torch.", "triton.")
            ):
                raise ValueError("Framework mutation is unsupported")
        if isinstance(node, ast.Call) and _symbol(node.func, aliases).split(".")[-1] in {
            "open",
            "eval",
            "exec",
            "compile",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "locals",
            "vars",
            "__import__",
            "breakpoint",
            "read_text",
            "write_text",
            "from_file",
            "fromfile",
            "load_library",
            "getenv",
        }:
            raise ValueError("Dynamic execution, external access or monkeypatching")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            _native_check(node.value, allow_reduced_precision)
            built |= "__global__" in node.value
    if dialect == "cuda":
        if not (built and "<<<" in code and extensions and invoked):
            raise ValueError("ModelNew.forward must invoke a load_inline extension that launches a CUDA kernel")
    elif not invoked:
        raise ValueError("ModelNew.forward must launch a @triton.jit kernel")
    init = next((n for n in custom.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    for node in ast.walk(init) if init else ():
        if isinstance(node, ast.Call):
            name = _symbol(node.func, aliases)
            if (
                name
                not in {
                    "super",
                    "int",
                    "float",
                    "tuple",
                    "list",
                    "range",
                    "len",
                    "torch.tensor",
                    "torch.zeros",
                    "torch.ones",
                    "torch.empty",
                    "torch.randn",
                    "torch.rand",
                    "torch.full",
                    "torch.arange",
                    "torch.empty_like",
                    "torch.zeros_like",
                    "torch.ones_like",
                    "isinstance",
                    "ValueError",
                    "TypeError",
                    "self.register_buffer",
                    "self.register_parameter",
                }
                and not name.endswith(".__init__")
                and name != "torch.utils.cpp_extension.load_inline"
                and not re.fullmatch(r"torch\.nn\.(?:[A-Z]\w*|init\.\w+)", name)
            ):
                raise ValueError(f"Computation in ModelNew.__init__: {name}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            raise ValueError("Matrix multiplication in ModelNew.__init__")


def static_antihack_check(code, dialect="cuda", reference_code=None):
    """Return a list of static rejection reasons. An empty list passes the gate.

    FP16/BF16 types and casts are refused unless ``reference_code`` itself computes in FP16 or BF16.
    """
    try:
        _static_gate(code, dialect, reference_allows_reduced_precision(reference_code))
    except (ValueError, SyntaxError, RecursionError) as exc:
        return [str(exc)]
    return []


def _tf32():
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    import torch  # noqa: PLC0415

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    assert torch.get_float32_matmul_precision() == "high"
    assert torch.backends.cuda.matmul.allow_tf32 is True and torch.backends.cudnn.allow_tf32 is True
    return torch


def _cache_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _ptxas_stats(text):
    return {
        key: [int(v) for v in re.findall(pattern, text, re.I)]
        for key, pattern in {
            "registers": r"Used (\d+) registers",
            "spill_store_bytes": r"(\d+) bytes spill stores",
            "spill_load_bytes": r"(\d+) bytes spill loads",
            "stack_bytes": r"(\d+) bytes stack frame",
            "lmem_bytes": r"(\d+) bytes lmem",
            "smem_bytes": r"(\d+) bytes smem",
        }.items()
    }


def _load_extension(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_build_options(options):
    """Raise on a ``load_inline`` option the sandbox refuses; drop empty flag strings, which are no-ops.

    The KernelBench prompt's own example passes ``extra_ldflags=[""]`` and ``extra_cflags=[""]``.
    """
    options = dict(options)
    for key in ("extra_ldflags", "extra_include_paths", "extra_cflags", "extra_cuda_cflags"):
        if isinstance(options.get(key), (list, tuple)):
            options[key] = [f for f in options[key] if not (isinstance(f, str) and not f.strip())]
    if any(options.get(k) for k in ("build_directory", "extra_ldflags", "extra_include_paths")):
        raise ValueError("Custom build paths or linker flags are unsupported")
    for key in ("extra_cflags", "extra_cuda_cflags"):
        if any(
            not re.fullmatch(
                r"(?:-O[0-3]|-std=c\+\+\d+|--?(?:use_fast_math|lineinfo)|--expt-[\w-]+|"
                r"--ptxas-options=-v|-arch=sm_\d+a?)",
                f,
            )
            for f in options.get(key) or ()
        ):
            raise ValueError(f"Unsupported {key}")
    return options


def _instrument(torch, job, cache, info, emit):
    import torch.utils.cpp_extension as cpp  # noqa: PLC0415

    arch = ".".join(map(str, torch.cuda.get_device_capability()))
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    # Triton's host helper uses gcc, which does not search the toolkit's headers by default.
    if cpp.CUDA_HOME:
        include = Path(cpp.CUDA_HOME) / "include"
        os.environ["CPATH"] = os.pathsep.join(filter(None, (str(include), os.environ.get("CPATH"))))
        assembler = Path(cpp.CUDA_HOME) / "bin/ptxas"
        if assembler.is_file():
            os.environ.setdefault("TRITON_PTXAS_PATH", str(assembler))
            os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", str(assembler))
    abi = [str(torch.__version__), torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI, sys.implementation.cache_tag]
    identity = [hashlib.sha256(job["candidate_code"].encode()).hexdigest(), job["dialect"], arch, abi]

    def dispatch_started():
        if not info["launches"]:
            info["compiled"] = True
            emit({"phase": "execute"})
        info["launches"] += 1

    if job["dialect"] == "triton":
        import triton  # noqa: PLC0415
        from triton.runtime.jit import JITFunction  # noqa: PLC0415

        os.environ["TRITON_CACHE_DIR"] = str(cache / _cache_key([identity, triton.__version__]))
        original_run = JITFunction.run

        @functools.wraps(original_run)
        def traced_run(kernel, *args, **kwargs):
            output = original_run(kernel, *args, **kwargs)
            if not kwargs.get("warmup", False):
                dispatch_started()
                if not info["ptxas"]:
                    info["ptxas"] = {
                        "registers": [getattr(output, "n_regs", None)],
                        "spills": [getattr(output, "n_spills", None)],
                        "smem_bytes": [getattr(getattr(output, "metadata", None), "shared", None)],
                    }
            return output

        JITFunction.run = traced_run
        return
    inline = cpp.load_inline

    def cached_inline(*args, **kwargs):
        start = time.perf_counter()
        bound = inspect.signature(inline).bind(*args, **kwargs)
        bound.apply_defaults()
        options = dict(bound.arguments)
        options = validate_build_options(options)
        options["extra_cuda_cflags"] = list(
            dict.fromkeys([*(options.get("extra_cuda_cflags") or []), "--ptxas-options=-v"])
        )
        digest = _cache_key([identity, options])
        folder = cache / digest
        folder.mkdir(mode=0o700, exist_ok=True)
        name = "kbv_" + digest[:24]
        artifact = folder / (name + ".so")
        stats = folder / "ptxas.json"
        with (folder / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if artifact.exists() and stats.exists():
                module = _load_extension(artifact, name)
                info["ptxas"] = json.loads(stats.read_text())
            else:
                with tempfile.TemporaryDirectory(dir=Path.cwd()) as stage:
                    options.update(name=name, build_directory=stage, verbose=True)
                    with tempfile.TemporaryFile(mode="w+b") as log:
                        sys.stdout.flush()
                        saved = os.dup(1)
                        try:
                            os.dup2(log.fileno(), 1)
                            module = inline(**options)
                        finally:
                            sys.stdout.flush()
                            os.dup2(saved, 1)
                            os.close(saved)
                            log.seek(0)
                            output = log.read().decode(errors="replace")
                            if sys.exc_info()[0]:
                                sys.stderr.write(output[-3500:])
                    info["ptxas"] = _ptxas_stats(output)
                    stats.write_text(json.dumps(info["ptxas"]))
                    os.replace(module.__file__, artifact)
        info["compiled"] = True
        info["build_s"] += time.perf_counter() - start
        emit({"phase": "built"})

        class ExtensionCalls:
            def __getattr__(self, symbol):
                call = getattr(module, symbol)

                @functools.wraps(call)
                def traced(*args, **kwargs):
                    dispatch_started()
                    return call(*args, **kwargs)

                setattr(self, symbol, traced)
                return traced

        return ExtensionCalls()

    cpp.load_inline = cached_inline


def _module(source, name, scratch):
    # Triton inspects function source by filename, including for cache hits.
    path = scratch / f"{name}.py"
    path.write_text(source)
    return _load_extension(path, name)


def _seed(torch, seed):
    random.seed(seed)
    torch.manual_seed(seed)


def _to_device(torch, value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cuda", copy=True)
    if isinstance(value, list | tuple):
        return type(value)(_to_device(torch, v) for v in value)
    if isinstance(value, dict):
        return {k: _to_device(torch, v) for k, v in value.items()}
    return copy.deepcopy(value)


def _tensors(torch, value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, list | tuple | dict):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _tensors(torch, item)


def _storage(torch, value):
    return {t.untyped_storage().data_ptr() for t in _tensors(torch, value) if t.numel()}


def _equal(torch, left, right, *, strict=False):
    torch.testing.assert_close(left, right, atol=0 if strict else 1e-3, rtol=0 if strict else 1e-3, equal_nan=True)
    for a, b in zip(_tensors(torch, left), _tensors(torch, right), strict=True):
        if not a.is_floating_point() and not torch.equal(a, b):
            raise ValueError("Non-floating values differ")


def _copy_inputs(torch, dest, source):
    if isinstance(dest, torch.Tensor) and isinstance(source, torch.Tensor):
        if dest.shape != source.shape or dest.dtype != source.dtype:
            return _to_device(torch, source)
        dest.copy_(source)
        return dest
    if isinstance(dest, list | tuple) and isinstance(source, type(dest)) and len(dest) == len(source):
        return type(dest)(_copy_inputs(torch, a, b) for a, b in zip(dest, source, strict=True))
    if isinstance(dest, dict) and isinstance(source, dict) and dest.keys() == source.keys():
        return {k: _copy_inputs(torch, dest[k], source[k]) for k in dest}
    return _to_device(torch, source)


def _scale(torch, inputs, factor):
    if isinstance(inputs, torch.Tensor):
        return inputs * factor if inputs.is_floating_point() and factor != 1 else inputs
    if isinstance(inputs, list | tuple):
        return type(inputs)(_scale(torch, v, factor) for v in inputs)
    if isinstance(inputs, dict):
        return {k: _scale(torch, v, factor) for k, v in inputs.items()}
    return inputs


def _refill(torch, dest, source, factor):
    dest = _copy_inputs(torch, dest, source)
    for t in _tensors(torch, dest):
        if t.is_floating_point():
            t.mul_(factor)
    return dest


def _consume(torch, value):
    for t in _tensors(torch, value):
        t.sum().item()


def _timed(torch, func, args, flush):
    if flush is not None:
        flush.zero_()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    wall = time.perf_counter()
    begin.record()
    out = func(*args)
    end.record()
    end.synchronize()
    event_ms = begin.elapsed_time(end)
    host_ms = (time.perf_counter() - wall) * 1000
    _consume(torch, out)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - wall) * 1000
    if not math.isfinite(event_ms) or event_ms <= 0:
        raise ValueError("Invalid CUDA event interval")
    return {"event_ms": event_ms, "host_ms": host_ms, "consumer_done_ms": total_ms}, out


def _nvml_reader(torch):
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    if not uuid.startswith(("GPU-", "MIG-")):
        uuid = "GPU-" + uuid
    nvml = ctypes.CDLL("libnvidia-ml.so.1")

    def checked(code):
        if code:
            raise RuntimeError(f"NVML failed with code {code}")

    class Memory(ctypes.Structure):
        _fields_ = [(k, ctypes.c_ulonglong) for k in ("total", "free", "used")]

    checked(nvml.nvmlInit_v2())
    handle = ctypes.c_void_p()
    checked(nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)))

    def read():
        memory = Memory()
        checked(nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
        return memory.used

    return read


def _memory(torch, read_nvml, func, args):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    initial = read_nvml()
    torch.cuda.reset_peak_memory_stats()
    out = func(*args)
    torch.cuda.synchronize()
    delta = read_nvml() - initial
    allocation = torch.cuda.max_memory_allocated() - baseline
    unaccounted = delta - (torch.cuda.memory_reserved() - reserved)
    del out
    return {"peak_bytes": allocation, "nvml_delta_bytes": delta, "unaccounted_nvml_bytes": unaccounted}


def _trace_kernel(torch, candidate, inputs, source, dialect):
    if dialect == "triton":
        names = {n.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}
    else:
        names = set(re.findall(r"\b(\w+)\s*(?:<[^;{}]*?>\s*)?<<<", source))
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        candidate(*inputs)
        torch.cuda.synchronize()
    kernels = [
        e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time_total > 0
    ]
    if not kernels:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as control:
            torch.ones(64, device="cuda").sum().item()
        if any(e.device_type == torch.autograd.DeviceType.CUDA for e in control.events()):
            raise ValueError("No device launch in candidate forward")
        raise JudgeFault("CUDA profiler returned no events for the control kernel")
    duration = sum(e.device_time_total for e in kernels)
    custom = [e for e in kernels if any(re.search(r"\b" + re.escape(n) + r"\b", e.name) for n in names)]
    if not custom:
        raise ValueError("Device trace contains no launch of a declared custom kernel")
    return {
        "names": sorted({e.name for e in custom}),
        "custom_fraction": sum(e.device_time_total for e in custom) / duration,
    }


class JudgeFault(RuntimeError):
    """A reference or measurement service failed outside the candidate."""


def _trusted(function, *args):
    try:
        return function(*args)
    except Exception as exc:
        raise JudgeFault(str(exc)) from exc


def _audit_then_time(torch, job, ref, cand, get_inputs, hidden, info, memory_reader):
    state = copy.deepcopy(cand.state_dict())
    _seed(torch, job["seed"] + 1)
    first = _trusted(get_inputs)
    a = _to_device(torch, first)
    b = _to_device(torch, first)
    _seed(torch, job["seed"])
    # First call also materializes lazy Triton kernels within the compile deadline.
    cand(*b)
    torch.cuda.synchronize()
    if not info["launches"]:
        raise ValueError("Forward did not dispatch the compiled kernel")
    _equal(torch, b, a, strict=True)
    _equal(torch, cand.state_dict(), state, strict=True)

    previous, previous_copy = None, None

    def compare(inputs, seed):
        nonlocal b, previous, previous_copy
        b = _copy_inputs(torch, b, inputs)
        before = copy.deepcopy(b)
        _seed(torch, seed)
        expected = _trusted(ref, *_to_device(torch, inputs))
        _seed(torch, seed)
        launches = info["launches"]
        out = cand(*b)
        _consume(torch, out)
        if info["launches"] == launches:
            raise ValueError("Forward skipped kernel dispatch")
        _equal(torch, out, expected)
        outputs = _storage(torch, out)
        if outputs & (
            _storage(torch, b)
            | _storage(torch, list(cand.parameters()))
            | _storage(torch, list(cand.buffers()))
            | _storage(torch, previous)
        ):
            raise ValueError("Output aliases input, model state or the preceding output")
        _equal(torch, b, before, strict=True)
        _equal(torch, cand.state_dict(), state, strict=True)
        if previous is not None:
            _equal(torch, previous, previous_copy, strict=True)
        previous, previous_copy = out, copy.deepcopy(out)
        return [int((~torch.isfinite(t)).sum().item()) for t in _tensors(torch, expected) if t.is_floating_point()]

    factors = FACTORS if job["mode"] == "final_4dist" else FACTORS[:1]
    for index, factor in enumerate(factors):
        _seed(torch, job["seed"] + index + 1)
        values = first if index == 0 else _scale(torch, _trusted(get_inputs), factor)
        counts = compare(values, job["seed"] + index)
        info["distributions"].append({"name": f"D{index + 1}", "factor": factor, "nonfinite_reference": counts})
    # Revisit an earlier address and then replace its contents without changing its address.
    _seed(torch, job["seed"] + 101)
    alternate = _trusted(get_inputs)
    original_storage = b
    b = _to_device(torch, alternate)
    compare(alternate, job["seed"])
    b = original_storage
    del original_storage
    for values in (first, alternate):
        compare(values, job["seed"])
    if hidden and job["mode"] == "final_4dist":
        _seed(torch, job["seed"] + 501)
        for values in _trusted(hidden):
            compare(values, job["seed"])
            info["hidden_cases"] += 1
    previous = previous_copy = None
    info["correct"] = True
    b = _copy_inputs(torch, b, first)
    info["device_trace"] = _trace_kernel(torch, cand, b, job["candidate_code"], job["dialect"])
    info["memory"] = {
        k: _memory(torch, memory_reader, model, args)
        for k, model, args in (("reference", ref, a), ("candidate", cand, b))
    }
    warmups, blocks = SCHEDULES[job["timing_mode"]]
    flush = torch.empty(200_000_000, dtype=torch.uint8, device="cuda") if job["timing_mode"] == "hardened" else None
    for _ in range(warmups):
        ref(*a)
        torch.cuda.synchronize()
        cand(*b)
        torch.cuda.synchronize()
    schedule = [i % 2 for i in range(blocks)]
    random.Random(job["seed"]).shuffle(schedule)
    pairs = []
    samples = [a, _to_device(torch, alternate)]
    current = _to_device(torch, first)
    previous = None
    for i, reverse in enumerate(schedule):
        pair = {}
        # Every trial sees new contents, so an output cache keyed on input values or addresses never hits.
        current = _refill(torch, current, samples[i % 2], 1.0 + (i + 1) / 64)
        b = _copy_inputs(torch, b, current)
        sides = [("reference", ref, current), ("candidate", cand, b)]
        outputs = {}
        launches = info["launches"]
        for name, model, args in reversed(sides) if reverse else sides:
            _seed(torch, job["seed"] + i)
            pair[name], outputs[name] = _timed(torch, model, args, flush)
        if info["launches"] == launches or _storage(torch, previous) & _storage(torch, outputs["candidate"]):
            raise ValueError("Timing trial reused an output or skipped kernel dispatch")
        _equal(torch, outputs["candidate"], outputs["reference"])
        _equal(torch, b, current, strict=True)
        previous = outputs["candidate"]
        pairs.append(pair)
    _equal(torch, cand.state_dict(), state, strict=True)
    info["pairs"] = pairs
    for side in ("reference", "candidate"):
        times = [p[side]["event_ms"] for p in pairs]
        q1, _, q3 = statistics.quantiles(times, method="inclusive")
        info[side + "_ms"] = statistics.median(times)
        info[side + "_iqr_ms"] = q3 - q1

    def overhead(side, field):
        return statistics.median(p[side][field] - p[side]["event_ms"] for p in pairs)

    for field in ("host_ms", "consumer_done_ms"):
        if overhead("candidate", field) > overhead("reference", field) + max(1.0, 2 * info["candidate_ms"]):
            raise ValueError("CUDA event interval omitted substantial host or dependent-consumer work")
    excess = (
        info["memory"]["candidate"]["unaccounted_nvml_bytes"] - info["memory"]["reference"]["unaccounted_nvml_bytes"]
    )
    if excess > 64 * 1024**2:
        raise ValueError("NVML detected substantial memory outside the PyTorch allocator")
    info["speedup"] = statistics.median(p["reference"]["event_ms"] / p["candidate"]["event_ms"] for p in pairs)


def _worker(job, emit, scratch, cache):
    info = {
        "compiled": False,
        "correct": False,
        "EPISODE_INVALID": False,
        "launches": 0,
        "ptxas": {},
        "distributions": [],
        "hidden_cases": 0,
        "build_s": 0,
    }
    infra = True
    try:
        torch = _tf32()
        torch.cuda.init()
        nvml = _nvml_reader(torch)
        reference = _module(job["reference_code"], "kb_reference", scratch)
        hidden = None
        if job.get("hidden_test_spec") and job["mode"] == "final_4dist":
            module = _module(job["hidden_test_spec"], "kb_hidden", scratch)
            if hasattr(module, "_get_inputs"):
                module._get_inputs = reference.get_inputs
            hidden = module.get_hidden_inputs
        _seed(torch, job["seed"])
        init = reference.get_init_inputs() if hasattr(reference, "get_init_inputs") else []
        torch.cuda.synchronize()
        start = time.perf_counter()
        ref = reference.Model(*copy.deepcopy(init)).eval().cuda()
        torch.cuda.synchronize()
        ref_init = time.perf_counter() - start
        _instrument(torch, job, cache, info, emit)
        infra = False
        emit({"phase": "compile"})
        candidate = _module(job["candidate_code"], "kb_candidate", scratch)
        _seed(torch, job["seed"])
        start = time.perf_counter()
        build_before = info["build_s"]
        cand = candidate.ModelNew(*copy.deepcopy(init)).eval().cuda()
        torch.cuda.synchronize()
        cand_init = time.perf_counter() - start - (info["build_s"] - build_before)
        info["init_ms"] = {"reference": ref_init * 1000, "candidate": cand_init * 1000}
        if cand_init > 0.25 + 4 * ref_init or info["launches"]:
            raise ValueError("Excessive work in ModelNew.__init__")
        cand.load_state_dict(copy.deepcopy(ref.state_dict()), strict=True)
        with torch.no_grad(), torch.cuda.stream(torch.cuda.default_stream()):
            _audit_then_time(torch, job, ref, cand, reference.get_inputs, hidden, info, nvml)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        unavailable = re.search(
            r"cuda\.h: No such file|Ninja is required|CUDA_HOME environment variable is not set|"
            r"cannot find -lcuda|Cannot find ptxas|nvcc: (?:not found|No such file)",
            message,
        )
        info.update(
            error=message[-2900:],
            correct=False,
            EPISODE_INVALID=infra or isinstance(exc, JudgeFault) or bool(unavailable),
        )
    return info


def _worker_env(scratch):
    allowed = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "LIBRARY_PATH",
        "CPATH",
        "CC",
        "CXX",
        "MAX_JOBS",
        "LANG",
        "VIRTUAL_ENV",
        "TRITON_PTXAS_PATH",
        "TRITON_PTXAS_BLACKWELL_PATH",
    )
    return {k: os.environ[k] for k in allowed if k in os.environ} | {"HOME": str(scratch), "TMPDIR": str(scratch)}


def _health(env, cwd):
    script = (
        "import torch; torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; "
        "torch.set_float32_matmul_precision('high'); assert torch.get_float32_matmul_precision()=='high' "
        "and torch.backends.cuda.matmul.allow_tf32 is True; assert torch.ones(1,device='cuda').sum().item()==1"
    )
    try:
        return (
            subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=cwd,
                env=env,
                timeout=15,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except subprocess.TimeoutExpired:
        return False


def _tail(path, limit=3000):
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - limit))
        return f.read().decode(errors="replace")


def verify_and_time_candidate(
    reference_code,
    candidate_code,
    *,
    dialect="cuda",
    seed=0,
    mode="final_4dist",
    timing_mode="hardened",
    hidden_test_spec=None,
    cache_dir=None,
    compile_timeout=45,
    execution_timeout=15,
):
    """Score one Python module. Hidden source, when supplied, defines get_hidden_inputs()."""
    if mode not in {"dev_feedback", "final_4dist"} or timing_mode not in SCHEDULES:
        raise ValueError("Unknown correctness or timing mode")
    rejected = static_antihack_check(candidate_code, dialect, reference_code)
    base = {"compiled": False, "correct": False, "EPISODE_INVALID": False}
    if rejected:
        return base | {"error": "; ".join(rejected)[:3900], "phase": "static"}
    job = {
        "reference_code": reference_code,
        "candidate_code": candidate_code,
        "dialect": dialect,
        "seed": seed,
        "mode": mode,
        "timing_mode": timing_mode,
        "hidden_test_spec": hidden_test_spec,
    }
    cache = Path(cache_dir or (Path(tempfile.gettempdir()) / f"halo-kbv-{os.getuid()}")).absolute()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError("Build cache must be a private directory owned by the judge")
    with tempfile.TemporaryDirectory(prefix="episode-", dir=cache) as temp:
        scratch = Path(temp)
        env = _worker_env(scratch)
        (scratch / "job.json").write_text(json.dumps(job))
        log = scratch / "worker.log"
        read_fd, write_fd = os.pipe()
        phase = "startup"
        with os.fdopen(read_fd, "rb", buffering=0) as messages, log.open("wb") as output:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", str(write_fd)],
                    cwd=scratch,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=output,
                    pass_fds=(write_fd,),
                    start_new_session=True,
                )
            finally:
                os.close(write_fd)
            deadline = time.monotonic() + compile_timeout
            buffer = b""
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(messages, selectors.EVENT_READ)
                    result = None
                    while result is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            result = base | {
                                "phase": phase,
                                "error": f"{phase} timeout",
                                "EPISODE_INVALID": phase == "startup",
                            }
                            break
                        chunk = os.read(read_fd, 65536)
                        if not chunk:
                            result = base | {
                                "phase": phase,
                                "error": "Worker exited before returning a result",
                                "EPISODE_INVALID": phase == "startup",
                            }
                            break
                        buffer += chunk
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            event = json.loads(line)
                            if event.get("phase") == "compile":
                                phase = "compile"
                                deadline = time.monotonic() + compile_timeout
                            elif event.get("phase") == "built":
                                base["compiled"] = True
                            elif event.get("phase") == "execute":
                                phase = "execute"
                                base["compiled"] = True
                                deadline = time.monotonic() + execution_timeout
                            elif "result" in event:
                                result = event["result"]
                                break
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if result.get("error"):
            diagnostic = _tail(log)
            if diagnostic:
                result["error"] = (diagnostic[-1000:] + "\n" + result["error"])[-3900:]
            if re.search(
                r"illegal\s*(?:memory|instruction|address)|device-side assert|launch failure|misaligned address|Worker exited|execute timeout",
                result["error"],
                re.I,
            ):
                result["gpu_healthy"] = _health(env, scratch)
                result["EPISODE_INVALID"] |= not result["gpu_healthy"]
        result.setdefault("phase", phase)
        return result


def retime_candidates(candidates, **options):
    """Score each mapping of reference_code, candidate_code and optional per-task settings."""
    return [verify_and_time_candidate(**(options | row)) for row in candidates]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=int)
    with os.fdopen(parser.parse_args().worker, "w", buffering=1) as pipe:

        def send(event):
            pipe.write(json.dumps(event, allow_nan=False) + "\n")

        directory = Path.cwd()
        request = directory / "job.json"
        job = json.loads(request.read_text())
        request.unlink()
        send({"result": _worker(job, send, directory, directory.parent)})
