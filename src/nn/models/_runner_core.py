"""Model-independent execution and runtime helpers for graph runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from execution import (
    Executable,
    InputBindingMode,
    PreparedProgramSet,
    ProfileResult,
    build_execution_plan,
    compile_schedule,
    prepare,
)
from graph.ops import GraphOp
from observability import stage
from schedule import KernelLimits, create_schedule, plan_memory
from schedule.memory import MemoryConstraints


def _validate_sampling_options(
    *,
    temperature: Any,
    top_k: Any,
    rng: np.random.Generator | None,
) -> tuple[float, int | None, np.random.Generator | None]:
    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise TypeError("temperature must be a finite non-negative number")
    temperature_value = float(temperature)
    if not np.isfinite(temperature_value) or temperature_value < 0:
        raise ValueError("temperature must be a finite non-negative number")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer or None")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator or None")
    return temperature_value, None if top_k is None else int(top_k), rng


def _validate_token_callback(
    on_token: Callable[[int], None] | None,
) -> Callable[[int], None] | None:
    if on_token is not None and not callable(on_token):
        raise TypeError("on_token must be callable or None")
    return on_token


def _validated_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("logits must be a non-empty rank-1 array")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("logits must be numeric")
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must contain only finite values")
    return values


def _sample_validated_logits(
    values: np.ndarray,
    *,
    temperature: float,
    top_k: int | None,
    rng: np.random.Generator | None,
) -> int:
    if temperature == 0:
        return int(np.argmax(values))

    scaled = values.astype(np.float64, copy=False) / float(temperature)
    candidate_count = values.size if top_k is None else min(int(top_k), values.size)
    order = np.argsort(-scaled, kind="stable")[:candidate_count]
    shifted = scaled[order] - np.max(scaled[order])
    probabilities = np.exp(shifted)
    total = probabilities.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("logits produced degenerate sampling probabilities")
    probabilities /= total
    if not np.all(np.isfinite(probabilities)) or not np.isclose(
        probabilities.sum(dtype=np.float64), 1.0, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("logits produced invalid sampling probabilities")
    generator = np.random.default_rng() if rng is None else rng
    return int(generator.choice(order, p=probabilities))


def sample_logits(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample one token on the host from a finite one-dimensional logit row."""
    values = _validated_logits(logits)
    temperature_value, top_k_value, rng_value = _validate_sampling_options(
        temperature=temperature, top_k=top_k, rng=rng
    )
    return _sample_validated_logits(
        values,
        temperature=temperature_value,
        top_k=top_k_value,
        rng=rng_value,
    )


def _node_name(schedule: object, logical_buffer_id: int, fallback: str) -> str:
    buffers = cast(Any, schedule).buffers
    node = buffers[logical_buffer_id].node
    name = getattr(node, "name", None)
    if not isinstance(name, str) or not name:
        return fallback
    return name


def _constant_bindings(schedule: Any, plan: Any) -> tuple[np.ndarray, ...]:
    values: list[np.ndarray] = []
    for index, reference in enumerate(plan.constants):
        node = schedule.buffers[reference.logical_buffer_id].node
        value = node.attrs.get("value")
        if not isinstance(value, np.ndarray):
            raise TypeError(f"execution constant {index} is not a native ndarray")
        if not value.flags.c_contiguous:
            raise ValueError(f"execution constant {index} is not C-contiguous")
        values.append(value)
    return tuple(values)


class GraphExecutable:
    """Named-binding facade over one prepared execution executable."""

    def __init__(
        self,
        *,
        schedule: Any,
        plan: Any,
        memory_plan: Any,
        executable: Executable,
        constants: tuple[object, ...],
        program_set: PreparedProgramSet | None = None,
        compiled: tuple[object, ...] = (),
    ) -> None:
        self.schedule = schedule
        self.plan = plan
        self.memory_plan = memory_plan
        self.executable = executable
        self.program_set = program_set
        self.compiled = compiled
        self.constants = constants
        self.input_names = tuple(
            _node_name(
                schedule, reference.logical_buffer_id, f"input_{reference.input_index}"
            )
            for reference in plan.inputs
        )
        if len(set(self.input_names)) != len(self.input_names):
            raise ValueError("execution graph input names must be unique")
        self._closed = False

    @classmethod
    def from_prepared(
        cls,
        *,
        schedule: Any,
        plan: Any,
        memory_plan: Any,
        runtime: Any,
        program_set: PreparedProgramSet,
        constants: tuple[object, ...],
        stable_inputs: tuple[object, ...] = (),
        compiled: tuple[Any, ...] = (),
    ) -> GraphExecutable:
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            program_set=program_set,
            constants=cast(Any, constants),
            stable_inputs=cast(Any, stable_inputs),
        )
        try:
            return cls(
                schedule=schedule,
                plan=plan,
                memory_plan=memory_plan,
                executable=executable,
                constants=constants,
                program_set=program_set,
                compiled=compiled,
            )
        except Exception:
            executable.clear()
            raise

    def run(
        self, bindings: Mapping[str, object] | Sequence[tuple[str, object]]
    ) -> tuple[object, ...]:
        """Run with named external inputs in the plan-derived positional order."""
        return tuple(self.executable.run(cast(Any, self._ordered_bindings(bindings))))

    def _ordered_bindings(
        self, bindings: Mapping[str, object] | Sequence[tuple[str, object]]
    ) -> tuple[object, ...]:
        """Validate named bindings and return the plan-derived positional tuple."""
        if self._closed:
            raise RuntimeError("graph executable has been closed")
        try:
            items = (
                tuple(bindings.items())
                if isinstance(bindings, Mapping)
                else tuple(bindings)
            )
        except (AttributeError, TypeError) as error:
            raise TypeError(
                "bindings must be a mapping or an iterable of name/value pairs"
            ) from error
        names: list[str] = []
        values: dict[str, object] = {}
        for item in items:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("bindings entries must be (name, value) pairs")
            name, value = item
            if not isinstance(name, str):
                raise TypeError("binding names must be strings")
            if name in values:
                raise ValueError(f"duplicate binding name: {name!r}")
            names.append(name)
            values[name] = value
        expected = set(self.input_names)
        received = set(names)
        missing = [name for name in self.input_names if name not in received]
        unexpected = [name for name in names if name not in expected]
        if missing or unexpected:
            details: list[str] = []
            if missing:
                details.append("missing " + ", ".join(missing))
            if unexpected:
                details.append("unexpected " + ", ".join(unexpected))
            raise ValueError("invalid graph bindings: " + "; ".join(details))
        return tuple(values[name] for name in self.input_names)

    def run_profiled(
        self, bindings: Mapping[str, object] | Sequence[tuple[str, object]]
    ) -> tuple[tuple[object, ...], ProfileResult]:
        """Run ordinary per-kernel profiling, deliberately bypassing replay."""
        outputs, profile = self.executable.run_profiled(
            cast(Any, self._ordered_bindings(bindings))
        )
        return tuple(outputs), profile

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.executable.clear()

    clear = close

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("graph executable has been closed")
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _graph_binding_diagnostics(
    executable: GraphExecutable, *, include_plan_details: bool = False
) -> dict[str, object]:
    """Capture planned graph bindings and backend replay accounting."""
    replay = executable.executable
    modes = tuple(executable.plan.input_binding_modes)
    names = executable.input_names
    input_bytes = tuple(
        int(np.prod(tuple(node.shape), dtype=np.int64)) * np.dtype(node.dtype).itemsize
        for reference in executable.plan.inputs
        for node in (executable.schedule.buffers[reference.logical_buffer_id].node,)
    )
    stable_names = tuple(
        name
        for name, mode in zip(names, modes, strict=True)
        if mode is InputBindingMode.STABLE
    )
    staged_names = tuple(
        name
        for name, mode in zip(names, modes, strict=True)
        if mode is InputBindingMode.STAGED
    )
    stable_bytes = sum(
        size
        for size, mode in zip(input_bytes, modes, strict=True)
        if mode is InputBindingMode.STABLE
    )
    staged_bytes = sum(
        size
        for size, mode in zip(input_bytes, modes, strict=True)
        if mode is InputBindingMode.STAGED
    )
    resource = getattr(replay, "_replay_resource", None)
    resource_bytes = (
        int(cast(Any, resource).replay_staging_bytes)
        if resource is not None and hasattr(resource, "replay_staging_bytes")
        else None
    )
    staging = getattr(resource, "input_staging", ()) if resource is not None else ()
    backend = getattr(resource, "binding_diagnostics", None)
    if include_plan_details:
        actual_staging = resource_bytes or 0
        result: dict[str, object] = {
            "replay_enabled": replay.replay_enabled,
            "replay_reason": replay.replay_reason,
            "input_names": names,
            "input_binding_modes": tuple(mode.name for mode in modes),
            "stable_input_names": stable_names,
            "staged_input_names": staged_names,
            "stable_input_count": len(stable_names),
            "staged_input_count": len(staged_names),
            "stable_input_bytes": stable_bytes,
            "staged_input_bytes": staged_bytes,
            "direct_input_count": len(stable_names),
            "direct_input_bytes": stable_bytes,
            "planned_stable_input_bytes": stable_bytes,
            "planned_staged_input_bytes": staged_bytes,
            "planned_staged_bytes": staged_bytes,
            "replay_staging_bytes": actual_staging,
            "actual_replay_staging_bytes": actual_staging,
            "kernel_count": len(executable.compiled),
        }
        if isinstance(backend, dict):
            result["binding_diagnostics"] = dict(backend)
        return result

    staged_count = len(staged_names)
    stable_count = len(stable_names)
    if isinstance(backend, dict):
        staged_count = int(backend.get("staged_input_count", staged_count))
        staged_bytes = int(backend.get("staged_input_bytes", staged_bytes))
        stable_count = int(backend.get("stable_input_count", stable_count))
        stable_bytes = int(backend.get("stable_input_bytes", stable_bytes))
    replay_staging_bytes = resource_bytes
    if replay_staging_bytes is None:
        replay_staging_bytes = sum(int(getattr(item, "nbytes", 0)) for item in staging)
    return {
        "replay_enabled": replay.replay_enabled,
        "replay_reason": replay.replay_reason,
        "input_binding_modes": tuple(mode.name for mode in modes),
        "staged_input_count": staged_count,
        "staged_input_bytes": staged_bytes,
        "stable_input_count": stable_count,
        "stable_input_bytes": stable_bytes,
        "direct_input_count": stable_count,
        "direct_input_bytes": stable_bytes,
        "replay_staging_bytes": replay_staging_bytes,
    }


def _run_graph(
    executable: GraphExecutable,
    bindings: Mapping[str, object] | Sequence[tuple[str, object]],
    *,
    profile: bool,
) -> tuple[tuple[object, ...], ProfileResult | None]:
    if profile:
        return executable.run_profiled(bindings)
    return executable.run(bindings), None


@dataclass(frozen=True, slots=True)
class GraphProfile:
    """One graph-labelled common-runtime profiling observation."""

    graph: str
    result: ProfileResult


@dataclass(frozen=True, slots=True)
class ProfiledStep:
    """Host logits and per-graph profiles for one transactional token step."""

    logits: np.ndarray
    graphs: tuple[GraphProfile, ...]


@dataclass(frozen=True, slots=True)
class _GraphSpec:
    outputs: tuple[Tensor, ...]
    schedule: Any
    plan: Any
    memory_plan: Any
    compiled: tuple[Any, ...]


def _build_graph_spec(
    outputs: tuple[Tensor, ...],
    *,
    backend: Any,
    limits: KernelLimits | None = None,
    name: str,
    stable_input_nodes: tuple[object, ...] = (),
    stage_prefix: str = "gpt2",
    error_prefix: str = "GPT-2",
    memory_constraints: MemoryConstraints | None = None,
) -> _GraphSpec:
    with stage(f"{stage_prefix}.graph.{name}"):
        schedule = create_schedule(outputs, limits=limits)
        memory_plan = (
            plan_memory(schedule, constraints=memory_constraints)
            if memory_constraints is not None
            else plan_memory(schedule)
        )
        stable_ids: set[int] = set()
        for stable_node in stable_input_nodes:
            matches = [
                logical_id
                for logical_id, buffer in enumerate(schedule.buffers)
                if buffer.node is stable_node
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{error_prefix} stable input node for {name!r} must occur exactly once"
                )
            logical_id = matches[0]
            if logical_id not in memory_plan.external_input_buffer_ids:
                raise ValueError(
                    f"{error_prefix} stable input node for {name!r} is not a plan input"
                )
            stable_ids.add(logical_id)
        if len(stable_ids) != len(stable_input_nodes):
            raise ValueError(
                f"{error_prefix} stable input nodes for {name!r} must be unique"
            )
        input_binding_modes = tuple(
            InputBindingMode.STABLE
            if logical_id in stable_ids
            else InputBindingMode.STAGED
            for logical_id in memory_plan.external_input_buffer_ids
        )
        compiled = compile_schedule(schedule, backend=backend)
        plan = build_execution_plan(
            schedule,
            memory_plan,
            compiled,
            backend=backend,
            input_binding_modes=input_binding_modes,
        )
    return _GraphSpec(outputs, schedule, plan, memory_plan, compiled)


def _clear_unprepared(backend: Any, compiled: tuple[Any, ...]) -> None:
    clearer = getattr(backend, "clear", None)
    if not callable(clearer):
        return
    for bundle in compiled:
        with suppress(Exception):
            clearer(bundle.resource)


def _ordered_stable_bindings(
    spec: _GraphSpec,
    node_bindings: tuple[tuple[object, object], ...],
    *,
    error_prefix: str = "GPT-2",
) -> tuple[object, ...]:
    """Order explicit model adapters by the plan's STABLE input subset."""
    bindings = {id(node): value for node, value in node_bindings}
    if len(bindings) != len(node_bindings):
        raise ValueError(f"{error_prefix} stable input nodes must be unique")
    result: list[object] = []
    for ref, mode in zip(spec.plan.inputs, spec.plan.input_binding_modes, strict=True):
        if mode is not InputBindingMode.STABLE:
            continue
        node = spec.schedule.buffers[ref.logical_buffer_id].node
        try:
            result.append(bindings[id(node)])
        except KeyError as error:
            raise ValueError(
                f"{error_prefix} stable input adapter is missing"
            ) from error
    if len(result) != len(node_bindings):
        raise ValueError(
            f"{error_prefix} stable input adapter count does not match the plan"
        )
    return tuple(result)


def _torch_dtype_for_engine(dtype: np.dtype, torch: Any) -> object:
    """Return the explicit Torch dtype corresponding to one engine dtype."""
    value = np.dtype(dtype)
    names = {
        np.dtype("bool"): "bool",
        np.dtype("int8"): "int8",
        np.dtype("int16"): "int16",
        np.dtype("int32"): "int32",
        np.dtype("int64"): "int64",
        np.dtype("uint8"): "uint8",
        np.dtype("float16"): "float16",
        np.dtype("float32"): "float32",
        np.dtype("float64"): "float64",
    }
    name = names.get(value)
    if name is not None and hasattr(torch, name):
        return getattr(torch, name)
    bfloat16 = getattr(torch, "bfloat16", None)
    if bfloat16 is not None and value.itemsize == 2 and value.name == "bfloat16":
        return bfloat16
    raise TypeError(f"unsupported engine dtype for CUDA ownership: {value}")


def _owned_stream_scope(runtime: object) -> Any:
    scope = getattr(runtime, "_owned_stream", None)
    return scope() if callable(scope) else nullcontext()


def _cuda_tensor(buffer: object, name: str) -> Any:
    tensor = getattr(buffer, "tensor", None)
    if tensor is None:
        raise TypeError(f"GPU {name} must be a TorchCudaBuffer adapter")
    return cast(Any, tensor)


def _adapt_cuda_tensor(
    runtime: object,
    owned_tensors: list[object],
    tensor: object,
    *,
    writable: bool = True,
) -> object:
    """Adapt and retain a runner-owned Torch CUDA tensor."""
    adapter = getattr(runtime, "adapt_buffer", None)
    if not callable(adapter):
        raise TypeError(
            "GPU runtime must provide adapt_buffer(...) for runner-owned tensors"
        )
    result = adapter(tensor, writable=writable)
    owned_tensors.append(tensor)
    return result


def _own_cuda_array(
    runtime: object,
    torch: Any,
    owned_tensors: list[object],
    value: np.ndarray,
    *,
    writable: bool = False,
) -> object:
    """Copy one host ndarray to an owned CUDA adapter on the runtime stream."""
    if torch is None:
        raise TypeError("GPU runtime must expose its Torch module")
    dtype = _torch_dtype_for_engine(value.dtype, torch)
    with _owned_stream_scope(runtime):
        host_value = np.array(value, copy=True, order="C")
        tensor = torch.as_tensor(host_value, dtype=dtype, device="cuda:0")
        if not bool(tensor.is_contiguous()):
            tensor = tensor.contiguous()
        return _adapt_cuda_tensor(runtime, owned_tensors, tensor, writable=writable)


def _gpu_constant_bindings(
    runtime: object,
    torch: Any,
    owned_tensors: list[object],
    constant_buffers: list[object],
    values: tuple[np.ndarray, ...],
) -> tuple[object, ...]:
    """Own immutable graph constants and retain their CUDA tensors."""
    bindings = tuple(
        _own_cuda_array(runtime, torch, owned_tensors, value, writable=False)
        for value in values
    )
    constant_buffers.extend(bindings)
    return bindings


def _gpu_parameter_bindings(
    runtime: object,
    torch: Any,
    owned_tensors: list[object],
    parameter_arrays: Mapping[str, np.ndarray],
    parameter_buffers: dict[str, object],
    layer_parameters: tuple[dict[str, np.ndarray], ...],
    *,
    layer_prefix: str,
) -> tuple[dict[str, object], ...]:
    """Own unique parameter arrays and return per-layer adapter bindings."""
    by_array: dict[int, object] = {}

    def bind(key: str, value: np.ndarray) -> object:
        identity = id(value)
        result = by_array.get(identity)
        if result is None:
            result = _own_cuda_array(
                runtime, torch, owned_tensors, value, writable=False
            )
            by_array[identity] = result
        parameter_buffers[key] = result
        return result

    for key, value in parameter_arrays.items():
        bind(key, value)
    return tuple(
        {
            name: bind(f"{layer_prefix}.{index}.{name}", value)
            for name, value in parameters.items()
        }
        for index, parameters in enumerate(layer_parameters)
    )


def _parameter_array(
    parameter: Tensor,
    *,
    key: str,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype,
) -> np.ndarray:
    if parameter.node.op is not GraphOp.CONST:
        raise ValueError(f"model parameter {key!r} must be a Tensor CONST")
    value = parameter.node.attrs.get("value")
    if not isinstance(value, np.ndarray):
        raise TypeError(f"model parameter {key!r} must contain an ndarray CONST")
    expected_shape = parameter.shape if shape is None else shape
    if value.shape != expected_shape:
        raise ValueError(
            f"model parameter {key!r} has shape {value.shape}, expected {expected_shape}"
        )
    if value.dtype != dtype:
        raise ValueError(
            f"model parameter {key!r} has dtype {value.dtype}, expected {dtype}"
        )
    if not value.flags.c_contiguous:
        raise ValueError(f"model parameter {key!r} must be C-contiguous")
    return value


def _replace_parameter_inputs(
    module: Any,
    dtype: np.dtype,
    device: DeviceLike = "cpu",
    *,
    model_name: str = "GPT-2",
) -> tuple[str, ...]:
    named = tuple(module.named_parameters())
    if not named:
        raise ValueError(f"{model_name} block template has no parameters")
    paths = tuple(name for name, _ in named)
    for path, parameter in named:
        owner, leaf = module._owner_for_parameter(path)
        replacement = Tensor.input(path, parameter.shape, dtype=dtype, device=device)
        setattr(owner, leaf, replacement)
    return paths


def _prepare_graph_with_backend(
    spec: _GraphSpec,
    *,
    runtime: Any,
    backend: Any,
    constants: tuple[object, ...] | None = None,
    stable_inputs: tuple[object, ...] = (),
) -> GraphExecutable:
    if constants is None:
        try:
            constants = _constant_bindings(spec.schedule, spec.plan)
        except Exception:
            _clear_unprepared(backend, spec.compiled)
            raise
    executable = prepare(
        spec.plan,
        schedule=spec.schedule,
        runtime=runtime,
        memory_plan=spec.memory_plan,
        compiled=spec.compiled,
        backend=backend,
        constants=cast(Any, constants),
        stable_inputs=cast(Any, stable_inputs),
    )
    try:
        return GraphExecutable(
            schedule=spec.schedule,
            plan=spec.plan,
            memory_plan=spec.memory_plan,
            executable=executable,
            constants=constants,
            compiled=spec.compiled,
        )
    except Exception:
        executable.clear()
        raise


__all__ = [
    "GraphExecutable",
    "GraphProfile",
    "ProfiledStep",
    "sample_logits",
]
