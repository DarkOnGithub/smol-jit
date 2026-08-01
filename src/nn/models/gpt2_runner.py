"""Reusable C execution runner for the backend-independent GPT-2 graph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from execution import (
    Executable,
    PreparedProgramSet,
    build_execution_plan,
    compile_schedule,
    prepare,
    prepare_program_set,
)
from graph.ops import GraphOp
from observability import progress, stage
from schedule import KernelLimits, create_schedule, plan_memory

from ..layers import LayerNorm, Linear
from .gpt2 import GPT, Block, _model_dtype
from .gpt2_loader import load_gpt2_pretrained


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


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
        constants: tuple[np.ndarray, ...],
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
            _node_name(schedule, reference.logical_buffer_id, f"input_{reference.input_index}")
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
        constants: tuple[np.ndarray, ...],
        compiled: tuple[Any, ...] = (),
    ) -> GraphExecutable:
        executable = prepare(
            plan,
            schedule=schedule,
            runtime=runtime,
            memory_plan=memory_plan,
            program_set=program_set,
            constants=constants,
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

    def run(self, bindings: Mapping[str, object] | Sequence[tuple[str, object]]) -> tuple[object, ...]:
        """Run with named external inputs in the plan-derived positional order."""
        if self._closed:
            raise RuntimeError("graph executable has been closed")
        try:
            items = tuple(bindings.items()) if isinstance(bindings, Mapping) else tuple(bindings)
        except (AttributeError, TypeError) as error:
            raise TypeError("bindings must be a mapping or an iterable of name/value pairs") from error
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
        ordered = tuple(values[name] for name in self.input_names)
        return tuple(self.executable.run(cast(Any, ordered)))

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
) -> _GraphSpec:
    with stage(f"gpt2.graph.{name}"):
        schedule = create_schedule(outputs, limits=limits, use_cache=False)
        memory_plan = plan_memory(schedule)
        compiled = compile_schedule(schedule, backend=backend)
        plan = build_execution_plan(schedule, memory_plan, compiled, backend=backend)
    return _GraphSpec(outputs, schedule, plan, memory_plan, compiled)


def _clear_unprepared(backend: Any, compiled: tuple[Any, ...]) -> None:
    clearer = getattr(backend, "clear", None)
    if not callable(clearer):
        return
    for bundle in compiled:
        with suppress(Exception):
            clearer(bundle.resource)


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
        raise ValueError(f"model parameter {key!r} has shape {value.shape}, expected {expected_shape}")
    if value.dtype != dtype:
        raise ValueError(f"model parameter {key!r} has dtype {value.dtype}, expected {dtype}")
    if not value.flags.c_contiguous:
        raise ValueError(f"model parameter {key!r} must be C-contiguous")
    return value


def _replace_parameter_inputs(block: Block, dtype: np.dtype) -> tuple[str, ...]:
    named = tuple(block.named_parameters())
    if not named:
        raise ValueError("GPT-2 block template has no parameters")
    paths = tuple(name for name, _ in named)
    for path, parameter in named:
        owner, leaf = block._owner_for_parameter(path)
        replacement = Tensor.input(path, parameter.shape, dtype=dtype)
        setattr(owner, leaf, replacement)
    return paths


class GPT2Runner:
    """Compile and execute reusable GPT-2 embedding, block, and head graphs."""

    def __init__(
        self,
        model: GPT,
        *,
        max_complexity: int = 100,
        replay: str = "auto",
        device: DeviceLike = "cpu",
        backend: object | None = None,
        runtime: object | None = None,
    ) -> None:
        if not isinstance(model, GPT):
            raise TypeError("model must be a GPT or GPT2LMHeadModel")
        if device != "cpu":
            raise ValueError("GPT-2 runner currently supports device='cpu' only")
        if replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        max_complexity = _require_positive_int("max_complexity", max_complexity)
        self.model = model
        self.config = model.config
        self.dtype = _model_dtype(model.dtype)
        self.max_complexity = max_complexity
        self.replay = replay
        self.runtime = runtime
        self.backend = backend
        self.embed_executable: GraphExecutable | None = None
        self.block_executables: tuple[GraphExecutable, GraphExecutable] | None = None
        self.head_executable: GraphExecutable | None = None
        self._block_parameter_names: tuple[str, ...] = ()
        self._layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._closed = False
        self._position = 0
        head_dim = self.config.embd_size // self.config.num_heads
        self.key_cache = tuple(
            np.zeros((1, self.config.num_heads, self.config.context_length, head_dim), dtype=self.dtype)
            for _ in range(self.config.num_layers)
        )
        self.value_cache = tuple(np.zeros_like(cache) for cache in self.key_cache)

        built: list[GraphExecutable] = []
        try:
            if self.backend is None or self.runtime is None:
                from backends.c import (
                    CBackend,
                    CExecutionRuntime,
                    COptions,
                    discover_clang,
                )

                if self.backend is None:
                    try:
                        clang = discover_clang()
                    except Exception as error:
                        raise RuntimeError(
                            "GPT-2 runner requires clang; install clang or provide a backend"
                        ) from error
                    self.backend = CBackend(
                        COptions(clang_path=clang, fast_math=False, replay=replay)
                    )
                if self.runtime is None:
                    self.runtime = CExecutionRuntime()
            with stage("gpt2.runner.compile", graphs=3):
                self._compile_graphs(built)
        except Exception:
            for executable in reversed(built):
                with suppress(Exception):
                    executable.close()
            self._closed = True
            raise

    @classmethod
    def from_pretrained(cls, checkpoint_or_model_id: str, **kwargs: Any) -> GPT2Runner:
        model_kwargs = {key: kwargs.pop(key) for key in ("dtype", "device") if key in kwargs}
        model = load_gpt2_pretrained(checkpoint_or_model_id, **model_kwargs)
        return cls(model, **kwargs)

    @property
    def position(self) -> int:
        return self._position

    @property
    def block_parameter_names(self) -> tuple[str, ...]:
        return self._block_parameter_names

    @property
    def compiled_kernel_count(self) -> int:
        executables = [self.embed_executable, self.head_executable]
        if self.block_executables is not None:
            executables.extend(self.block_executables)
        seen: set[int] = set()
        total = 0
        for executable in executables:
            if executable is not None and id(executable.compiled) not in seen:
                seen.add(id(executable.compiled))
                total += len(executable.compiled)
        return total

    def _compile_graphs(self, built: list[GraphExecutable]) -> None:
        config = self.config
        dtype = self.dtype
        self._parameter_arrays = {
            "wte": _parameter_array(self.model.transformer.wte.weight, key="transformer.wte.weight", dtype=dtype),
            "wpe": _parameter_array(self.model.transformer.wpe.weight, key="transformer.wpe.weight", dtype=dtype),
            "ln_f.weight": _parameter_array(cast(Tensor, self.model.transformer.ln_f.weight), key="transformer.ln_f.weight", dtype=dtype),
            "ln_f.bias": _parameter_array(cast(Tensor, self.model.transformer.ln_f.bias), key="transformer.ln_f.bias", dtype=dtype),
            "lm_head": _parameter_array(self.model.lm_head.weight, key="lm_head.weight", dtype=dtype),
        }
        token_ids = Tensor.input("token_ids", (1,), dtype=np.int64)
        position = Tensor.input("position", (1,), dtype=np.int64)
        wte = Tensor.input("transformer.wte.weight", (config.vocab_size, config.embd_size), dtype=dtype)
        wpe = Tensor.input("transformer.wpe.weight", (config.context_length, config.embd_size), dtype=dtype)
        embed_spec = _build_graph_spec(
            (wte.embedding(token_ids) + wpe.embedding(position),),
            backend=self.backend,
            name="embed",
        )
        self.embed_executable = _prepare_graph_with_backend(embed_spec, runtime=self.runtime, backend=self.backend)
        built.append(self.embed_executable)

        template = Block(config, dtype=dtype)
        template_parameters = tuple(template.named_parameters())
        template_shapes = {name: parameter.shape for name, parameter in template_parameters}
        self._block_parameter_names = _replace_parameter_inputs(template, dtype)
        hidden = Tensor.input("hidden", (1, config.embd_size), dtype=dtype)
        key_cache = Tensor.input(
            "key_cache",
            (1, config.num_heads, config.context_length, config.embd_size // config.num_heads),
            dtype=dtype,
        )
        value_cache = Tensor.input(
            "value_cache",
            (1, config.num_heads, config.context_length, config.embd_size // config.num_heads),
            dtype=dtype,
        )
        block_hidden, block_key, block_value = template.forward_step(
            hidden, position, key_cache, value_cache
        )
        layer_parameters: list[dict[str, np.ndarray]] = []
        for index, layer in enumerate(configured_layers(self.model)):
            current = tuple(layer.named_parameters())
            if tuple(name for name, _ in current) != self._block_parameter_names:
                raise ValueError("GPT-2 layer parameter names do not match the block template")
            parameters: dict[str, np.ndarray] = {}
            for name, parameter in current:
                expected_shape = template_shapes[name]
                if parameter.shape != expected_shape:
                    raise ValueError(
                        f"transformer.h.{index}.{name} has shape {parameter.shape}, "
                        f"expected {expected_shape}"
                    )
                parameters[name] = _parameter_array(
                    parameter,
                    key=f"transformer.h.{index}.{name}",
                    shape=expected_shape,
                    dtype=dtype,
                )
            layer_parameters.append(parameters)
        self._layer_parameters = tuple(layer_parameters)
        block_spec = _build_graph_spec(
            (block_hidden, block_key, block_value),
            backend=self.backend,
            limits=KernelLimits(max_complexity=self.max_complexity),
            name="block",
        )
        try:
            constants = _constant_bindings(block_spec.schedule, block_spec.plan)
        except Exception:
            _clear_unprepared(self.backend, block_spec.compiled)
            raise
        program_set = prepare_program_set(
            block_spec.plan,
            schedule=block_spec.schedule,
            memory_plan=block_spec.memory_plan,
            compiled=block_spec.compiled,
            backend=self.backend,
        )
        block_pair: list[GraphExecutable] = []
        try:
            block_pair.append(
                GraphExecutable.from_prepared(
                    schedule=block_spec.schedule,
                    plan=block_spec.plan,
                    memory_plan=block_spec.memory_plan,
                    runtime=self.runtime,
                    program_set=program_set,
                    constants=constants,
                    compiled=block_spec.compiled,
                )
            )
            block_pair.append(
                GraphExecutable.from_prepared(
                    schedule=block_spec.schedule,
                    plan=block_spec.plan,
                    memory_plan=block_spec.memory_plan,
                    runtime=self.runtime,
                    program_set=program_set,
                    constants=constants,
                    compiled=block_spec.compiled,
                )
            )
            program_set.close()
        except Exception:
            for executable in reversed(block_pair):
                with suppress(Exception):
                    executable.close()
            with suppress(Exception):
                program_set.close()
            raise
        self.block_executables = (block_pair[0], block_pair[1])
        built.extend(block_pair)

        head_hidden = Tensor.input("hidden", (1, config.embd_size), dtype=dtype)
        ln_weight = Tensor.input("transformer.ln_f.weight", (config.embd_size,), dtype=dtype)
        ln_bias = Tensor.input("transformer.ln_f.bias", (config.embd_size,), dtype=dtype)
        lm_head_weight = Tensor.input("lm_head.weight", (config.vocab_size, config.embd_size), dtype=dtype)
        norm = LayerNorm(config.embd_size, dtype=dtype)
        norm.weight = ln_weight
        norm.bias = ln_bias
        projection = Linear(config.embd_size, config.vocab_size, bias=False, dtype=dtype)
        projection.weight = lm_head_weight
        head_spec = _build_graph_spec(
            (projection(norm(head_hidden)),), backend=self.backend, name="head"
        )
        self.head_executable = _prepare_graph_with_backend(head_spec, runtime=self.runtime, backend=self.backend)
        built.append(self.head_executable)


    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("GPT-2 runner has been closed")

    def reset(self) -> None:
        self._check_open()
        for cache in (*self.key_cache, *self.value_cache):
            cache.fill(0)
        self._position = 0

    def _preflight_tokens(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        reserved_future_steps: int = 0,
    ) -> np.ndarray:
        """Validate a complete token sequence before any execution step."""
        self._check_open()
        if (
            isinstance(reserved_future_steps, bool)
            or not isinstance(reserved_future_steps, Integral)
            or reserved_future_steps < 0
        ):
            raise ValueError("reserved_future_steps must be a non-negative integer")
        values = np.asarray(token_ids)
        if values.ndim != 1:
            raise ValueError("token_ids must have rank 1")
        if values.size == 0:
            raise ValueError("token_ids must be non-empty")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("token_ids must use an integer dtype")
        if np.any(values < 0) or np.any(values >= self.config.vocab_size):
            raise ValueError(f"token_ids must be in [0, {self.config.vocab_size})")
        required = self._position + int(values.size) + int(reserved_future_steps)
        if required > self.config.context_length:
            raise ValueError(
                "token sequence plus reserved future steps exceeds GPT-2 context length"
            )
        return np.ascontiguousarray(values, dtype=np.int64)

    def _step_validated(self, token: int) -> np.ndarray:
        """Execute one token already covered by a complete preflight."""
        if self._position >= self.config.context_length:
            raise ValueError("GPT-2 context length is exhausted")
        token_array = np.asarray([token], dtype=np.int64)
        position = np.asarray([self._position], dtype=np.int64)
        assert self.embed_executable is not None
        assert self.block_executables is not None
        assert self.head_executable is not None
        expected_row_shape = (
            1,
            self.config.num_heads,
            1,
            self.config.embd_size // self.config.num_heads,
        )
        hidden = self.embed_executable.run(
            {
                "token_ids": token_array,
                "position": position,
                "transformer.wte.weight": self._parameter_arrays["wte"],
                "transformer.wpe.weight": self._parameter_arrays["wpe"],
            }
        )[0]
        new_rows: list[tuple[np.ndarray, np.ndarray]] = []
        for layer, parameters in enumerate(self._layer_parameters):
            bindings: dict[str, object] = {
                "hidden": hidden,
                "position": position,
                "key_cache": self.key_cache[layer],
                "value_cache": self.value_cache[layer],
            }
            bindings.update(parameters)
            outputs = self.block_executables[layer % 2].run(bindings)
            hidden = outputs[0]
            key_row = np.asarray(outputs[1])
            value_row = np.asarray(outputs[2])
            if key_row.shape != expected_row_shape or value_row.shape != expected_row_shape:
                raise ValueError(f"block {layer} returned a K/V row with the wrong shape")
            new_rows.append(
                (
                    np.array(key_row, dtype=self.dtype, copy=True, order="C"),
                    np.array(value_row, dtype=self.dtype, copy=True, order="C"),
                )
            )
        logits_array = np.asarray(
            self.head_executable.run(
                {
                    "hidden": hidden,
                    "transformer.ln_f.weight": self._parameter_arrays["ln_f.weight"],
                    "transformer.ln_f.bias": self._parameter_arrays["ln_f.bias"],
                    "lm_head.weight": self._parameter_arrays["lm_head"],
                }
            )[0]
        )
        if logits_array.shape != (1, self.config.vocab_size):
            raise ValueError("GPT-2 head returned logits with the wrong shape")
        logits = np.array(
            logits_array,
            dtype=self.dtype,
            copy=True,
            order="C",
        )
        for cache, (key, _value) in zip(self.key_cache, new_rows, strict=True):
            cache[:, :, self._position : self._position + 1, :] = key
        for cache, (_key, value) in zip(self.value_cache, new_rows, strict=True):
            cache[:, :, self._position : self._position + 1, :] = value
        self._position += 1
        return logits

    def step(self, token_id: int | np.ndarray) -> np.ndarray:
        self._check_open()
        token = np.asarray(token_id)
        if token.shape == ():
            token = token.reshape(1)
        values = self._preflight_tokens(token)
        return self._step_validated(int(values[0]))

    def _prefill_validated(self, values: np.ndarray) -> np.ndarray:
        logits: np.ndarray | None = None
        total = len(values)
        for index, token in enumerate(values, start=1):
            logits = self._step_validated(int(token))
            progress("gpt2.generation.prefill", index, total)
        assert logits is not None
        return logits

    def prefill(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        values = self._preflight_tokens(token_ids)
        with stage("gpt2.generation.prefill", total=len(values)):
            return self._prefill_validated(values)

    def _generate(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        temperature_value, top_k_value, rng_value = _validate_sampling_options(
            temperature=temperature, top_k=top_k, rng=rng
        )
        prompt = self._preflight_tokens(
            token_ids, reserved_future_steps=max_new_tokens
        )
        with stage("gpt2.generation.prefill", total=len(prompt)):
            logits = self._prefill_validated(prompt)
        generated: list[int] = []
        for index in range(1, max_new_tokens + 1):
            token = _sample_validated_logits(
                _validated_logits(logits[0]),
                temperature=temperature_value,
                top_k=top_k_value,
                rng=rng_value,
            )
            generated.append(token)
            logits = self.step(token)
            progress("gpt2.generation.decode", index, max_new_tokens)
        return np.concatenate((prompt, np.asarray(generated, dtype=np.int64)))

    def generate(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        with stage("gpt2.generation", max_new_tokens=max_new_tokens):
            return self._generate(
                token_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                rng=rng,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error: Exception | None = None
        for executable in (
            self.embed_executable,
            *(self.block_executables or ()),
            self.head_executable,
        ):
            if executable is not None:
                try:
                    executable.close()
                except Exception as error:  # noqa: BLE001 - finish all runner cleanup
                    if first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        self._check_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def configured_layers(model: GPT) -> tuple[Block, ...]:
    return tuple(cast(Block, layer) for layer in model.transformer.h)


def _prepare_graph_with_backend(
    spec: _GraphSpec,
    *,
    runtime: Any,
    backend: Any,
) -> GraphExecutable:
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
        constants=constants,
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
    "GPT2Runner",
    "GraphExecutable",
    "sample_logits",
]
