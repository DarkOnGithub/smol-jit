"""CPU/C transactional runner for the Qwen3.5 one-token graph."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from numbers import Integral
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from execution import build_execution_plan, compile_schedule, prepare_program_set
from observability import progress, stage
from schedule import KernelLimits, create_schedule, plan_memory
from schedule.memory import MemoryConstraints

from .._validation import _validate_positive_int
from ._runner_core import (
    GraphExecutable,
    GraphProfile,
    ProfiledStep,
    _clear_unprepared,
    _constant_bindings,
    _GraphSpec,
    _parameter_array,
    _prepare_graph_with_backend,
    _replace_parameter_inputs,
    _sample_validated_logits,
    _validate_sampling_options,
    _validated_logits,
)
from .qwen import (
    Qwen35,
    _Qwen35Block,
    _Qwen35LinearBlock,
    _Qwen35Rotary,
)
from .qwen_loader import load_qwen_pretrained


def _engine_dtype(dtype: Any) -> np.dtype:
    try:
        result = np.dtype(dtype)
    except TypeError as error:
        raise TypeError("Qwen35Runner dtype must be float16 or float32") from error
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("Qwen35Runner dtype must be float16 or float32")
    return result


def _cpu_backend(
    backend: object | None, runtime: object | None, replay: str
) -> tuple[object, object, bool]:
    owns_runtime = False
    if backend is None or runtime is None:
        from backends.c import CBackend, CExecutionRuntime, COptions, discover_clang

        if backend is None:
            try:
                clang = discover_clang()
            except Exception as error:
                raise RuntimeError(
                    "Qwen35Runner requires clang; install clang or provide a backend"
                ) from error
            backend = CBackend(COptions(clang_path=clang, fast_math=True, replay=replay))
        if runtime is None:
            runtime = CExecutionRuntime()
            owns_runtime = True
    return backend, runtime, owns_runtime


def _build_qwen_graph_spec(
    outputs: tuple[Tensor, ...],
    *,
    backend: object,
    limits: KernelLimits | None = None,
    name: str,
) -> _GraphSpec:
    """Build a CPU graph with natural C arena alignment for every value."""
    with stage(f"qwen.graph.{name}"):
        schedule = create_schedule(outputs, limits=limits, use_cache=False)
        memory_plan = plan_memory(schedule, constraints=MemoryConstraints(alignment=16))
        compiled = compile_schedule(schedule, backend=backend)
        plan = build_execution_plan(
            schedule,
            memory_plan,
            compiled,
            backend=backend,
        )
    return _GraphSpec(outputs, schedule, plan, memory_plan, compiled)


class Qwen35Runner:
    """Compile and execute Qwen3.5 CPU graphs with transactional host state."""

    device: DeviceLike = "cpu"

    def __init__(
        self,
        model: Qwen35,
        *,
        max_complexity: int = 100,
        replay: str = "auto",
        device: DeviceLike = "cpu",
        backend: object | None = None,
        runtime: object | None = None,
    ) -> None:
        if not isinstance(model, Qwen35):
            raise TypeError("model must be a Qwen35")
        if device != "cpu":
            raise ValueError("Qwen35Runner currently supports device='cpu' only")
        if model.device != "cpu":
            raise ValueError("Qwen35Runner requires a CPU Qwen35 model")
        if replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        self.model = model
        self.config = model.config
        self.dtype = np.dtype(model.dtype)
        self.cache_capacity = model.cache_capacity
        self.max_complexity = _validate_positive_int("max_complexity", max_complexity)
        self.replay = replay
        self.backend: object | None = None
        self.runtime: object | None = None
        self._owns_runtime = False

        self._closed = False
        self._poisoned = False
        self._cleanup_error: Exception | None = None
        self._position = 0
        self.embed_executable: GraphExecutable | None = None
        self.full_executables: tuple[GraphExecutable, ...] = ()
        self.delta_executables: tuple[GraphExecutable, ...] = ()
        self.head_executable: GraphExecutable | None = None
        self._full_program_set: object | None = None
        self._delta_program_set: object | None = None
        self._parameter_arrays: dict[str, np.ndarray] = {}
        self._full_layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._delta_layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._full_parameter_names: tuple[str, ...] = ()
        self._delta_parameter_names: tuple[str, ...] = ()
        self._compiled_specs: list[_GraphSpec] = []
        self._transferred_spec_ids: set[int] = set()
        self._cleared_spec_ids: set[int] = set()
        self._program_set_records: list[dict[str, object]] = []
        self._transaction_full: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        self._transaction_linear: tuple[tuple[np.ndarray, np.ndarray], ...] = ()

        full_count = self.config.layer_types.count("full_attention")
        linear_count = self.config.layer_types.count("linear_attention")
        full_shape = self.config.full_attention_kv_shape_for(
            self.cache_capacity, batch_size=1
        )
        self.key_cache = tuple(
            np.zeros(full_shape, dtype=self.dtype) for _ in range(full_count)
        )
        self.value_cache = tuple(np.zeros_like(value) for value in self.key_cache)
        if linear_count:
            state_shape = self.config.delta_state_shape_for(batch_size=1)
            history_shape = self.config.conv_history_shape_for(batch_size=1)
            self.recurrent_state = tuple(
                np.zeros(state_shape, dtype=np.float32) for _ in range(linear_count)
            )
            self.conv_history = tuple(
                np.zeros(history_shape, dtype=self.dtype) for _ in range(linear_count)
            )
        else:
            self.recurrent_state = ()
            self.conv_history = ()

        built: list[GraphExecutable] = []
        try:
            self.backend, self.runtime, self._owns_runtime = _cpu_backend(
                backend, runtime, replay
            )
            backend_device = getattr(self.backend, "device", None)
            if backend_device is not None and backend_device != "cpu":
                raise ValueError("Qwen35Runner backend must target CPU")
            selected_device = getattr(self.runtime, "selected_device", None)
            if selected_device != "cpu":
                raise ValueError("Qwen35Runner runtime must select CPU")
            with stage("qwen.runner.compile", graphs=4):
                self._compile_graphs(built)
        except Exception:
            self._cleanup_construction(built)
            if self._owns_runtime:
                clearer = getattr(self.runtime, "clear", None)
                if callable(clearer):
                    with suppress(Exception):
                        clearer()
            self._closed = True
            raise

    def _track_spec(self, spec: _GraphSpec) -> None:
        self._compiled_specs.append(spec)

    def _transfer_spec(self, spec: _GraphSpec) -> None:
        self._transferred_spec_ids.add(id(spec))

    def _register_program_set(self, program_set: object) -> dict[str, object]:
        record: dict[str, object] = {"program_set": program_set, "creator_closed": False}
        self._program_set_records.append(record)
        return record

    @staticmethod
    def _close_program_set_creator(record: dict[str, object]) -> None:
        if bool(record["creator_closed"]):
            return
        try:
            cast(Any, record["program_set"]).close()
        finally:
            record["creator_closed"] = True

    def _cleanup_construction(self, built: list[GraphExecutable]) -> None:
        """Release transferred executables before clearing untransferred specs."""
        for executable in reversed(built):
            with suppress(Exception):
                executable.close()
        for record in reversed(self._program_set_records):
            with suppress(Exception):
                self._close_program_set_creator(record)
        for spec in reversed(self._compiled_specs):
            if id(spec) in self._transferred_spec_ids or id(spec) in self._cleared_spec_ids:
                continue
            with suppress(Exception):
                _clear_unprepared(self.backend, spec.compiled)
            self._cleared_spec_ids.add(id(spec))

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        *,
        cache_capacity: int,
        dtype: Any = np.float32,
        max_complexity: int = 100,
        replay: str = "auto",
        backend: object | None = None,
        runtime: object | None = None,
    ) -> Qwen35Runner:
        model = load_qwen_pretrained(
            checkpoint,
            cache_capacity=cache_capacity,
            dtype=dtype,
            device="cpu",
        )
        return cls(
            model,
            max_complexity=max_complexity,
            replay=replay,
            device="cpu",
            backend=backend,
            runtime=runtime,
        )

    def _compile_graphs(self, built: list[GraphExecutable]) -> None:
        config = self.config
        dtype = self.dtype
        self._parameter_arrays = {
            "embed_tokens.weight": _parameter_array(
                self.model.embed_tokens.weight,
                key="embed_tokens.weight",
                dtype=dtype,
            ),
            "norm.weight": _parameter_array(
                self.model.norm.weight, key="norm.weight", dtype=dtype
            ),
        }

        token = Tensor.input("token", (1,), dtype=np.int64)
        position = Tensor.input("position", (1,), dtype=np.int64)
        embed_weight = Tensor.input(
            "embed_tokens.weight", (config.vocab_size, config.hidden_size), dtype=dtype
        )
        embedding = self.model.embed_tokens.__class__(
            config.vocab_size, config.hidden_size, dtype=dtype, device="cpu"
        )
        embedding.weight = embed_weight
        rotary = _Qwen35Rotary(config, device="cpu")
        embed_hidden = embedding(token)
        embed_cos, embed_sin = rotary(position)
        embed_spec = _build_qwen_graph_spec(
            (embed_hidden, embed_cos, embed_sin),
            backend=self.backend,
            name="embed_rope",
        )
        self._track_spec(embed_spec)

        block_specs: dict[str, Any] = {}
        block_templates: dict[str, Any] = {}
        for role in ("full", "delta"):
            if role == "full" and "full_attention" not in config.layer_types:
                continue
            if role == "delta" and "linear_attention" not in config.layer_types:
                continue
            if role == "full":
                template: Any = _Qwen35Block(config, self.cache_capacity, dtype=dtype)
            else:
                template = _Qwen35LinearBlock(config, dtype=dtype)
            parameter_names = _replace_parameter_inputs(
                template, dtype, "cpu", model_name="Qwen3.5"
            )
            block_templates[role] = template
            if role == "full":
                self._full_parameter_names = parameter_names
            else:
                self._delta_parameter_names = parameter_names

        if "full" in block_templates:
            hidden = Tensor.input("hidden", (1, config.hidden_size), dtype=dtype)
            cos = Tensor.input("cos", (1, config.rotary_dim), dtype=np.float32)
            sin = Tensor.input("sin", (1, config.rotary_dim), dtype=np.float32)
            key_cache = Tensor.input(
                "key_cache",
                self.config.full_attention_kv_shape_for(self.cache_capacity),
                dtype=dtype,
            )
            value_cache = Tensor.input(
                "value_cache",
                self.config.full_attention_kv_shape_for(self.cache_capacity),
                dtype=dtype,
            )
            block_position = Tensor.input("position", (1,), dtype=np.int64)
            block_hidden, block_key, block_value = block_templates["full"].forward_step(
                hidden,
                cos,
                sin,
                key_cache,
                value_cache,
                cache_position=block_position,
            )
            block_specs["full"] = _build_qwen_graph_spec(
                (block_hidden, block_key, block_value),
                backend=self.backend,
                limits=KernelLimits(max_complexity=self.max_complexity),
                name="full_block",
            )
            self._track_spec(block_specs["full"])

        if "delta" in block_templates:
            hidden = Tensor.input("hidden", (1, config.hidden_size), dtype=dtype)
            state = Tensor.input("state", self.config.delta_state_shape_for(), dtype=np.float32)
            history = Tensor.input("history", self.config.conv_history_shape_for(), dtype=dtype)
            delta_hidden, delta_state, delta_history = block_templates["delta"].forward_step(
                hidden, state, history
            )
            block_specs["delta"] = _build_qwen_graph_spec(
                (delta_hidden, delta_state, delta_history),
                backend=self.backend,
                limits=KernelLimits(max_complexity=self.max_complexity),
                name="delta_block",
            )
            self._track_spec(block_specs["delta"])

        head_hidden = Tensor.input("hidden", (1, config.hidden_size), dtype=dtype)
        norm_weight = Tensor.input("norm.weight", (config.hidden_size,), dtype=dtype)
        head_embedding = Tensor.input(
            "embed_tokens.weight", (config.vocab_size, config.hidden_size), dtype=dtype
        )
        norm = self.model.norm.__class__(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, device="cpu"
        )
        norm.weight = norm_weight
        head_logits = norm(head_hidden).matmul(head_embedding.T)
        head_spec = _build_qwen_graph_spec(
            (head_logits,),
            backend=self.backend,
            name="head",
        )
        self._track_spec(head_spec)

        for index, layer in enumerate(self.model.layers):
            layer_type = config.layer_types[index]
            parameters = {
                name: _parameter_array(
                    parameter,
                    key=f"layers.{index}.{name}",
                    dtype=dtype,
                )
                for name, parameter in layer.named_parameters()
            }
            if layer_type == "full_attention":
                if tuple(parameters) != self._full_parameter_names:
                    raise ValueError("Qwen full-layer parameter names do not match template")
                self._full_layer_parameters += (parameters,)
            else:
                if tuple(parameters) != self._delta_parameter_names:
                    raise ValueError("Qwen linear-layer parameter names do not match template")
                self._delta_layer_parameters += (parameters,)

        graph_constants = {
            role: _constant_bindings(spec.schedule, spec.plan)
            for role, spec in (
                ("embed_rope", embed_spec),
                *block_specs.items(),
                ("head", head_spec),
            )
        }

        self._transfer_spec(embed_spec)
        self.embed_executable = _prepare_graph_with_backend(
            embed_spec,
            runtime=self.runtime,
            backend=self.backend,
            constants=graph_constants["embed_rope"],
        )
        built.append(self.embed_executable)
        for role in ("full", "delta"):
            if role not in block_specs:
                continue
            spec = block_specs[role]
            self._transfer_spec(spec)
            program_set = prepare_program_set(
                spec.plan,
                schedule=spec.schedule,
                memory_plan=spec.memory_plan,
                compiled=spec.compiled,
                backend=self.backend,
            )
            record = self._register_program_set(program_set)
            executables: list[GraphExecutable] = []
            for _ in range(2):
                executable = GraphExecutable.from_prepared(
                    schedule=spec.schedule,
                    plan=spec.plan,
                    memory_plan=spec.memory_plan,
                    runtime=self.runtime,
                    program_set=program_set,
                    constants=graph_constants[role],
                    compiled=spec.compiled,
                )
                executables.append(executable)
                built.append(executable)
            self._close_program_set_creator(record)
            if role == "full":
                self._full_program_set = program_set
                self.full_executables = tuple(executables)
            else:
                self._delta_program_set = program_set
                self.delta_executables = tuple(executables)
        self._transfer_spec(head_spec)
        self.head_executable = _prepare_graph_with_backend(
            head_spec,
            runtime=self.runtime,
            backend=self.backend,
            constants=graph_constants["head"],
        )
        built.append(self.head_executable)

        self._transaction_full = tuple(
            (
                np.zeros((1, config.num_key_value_heads, 1, config.head_dim), dtype=dtype),
                np.zeros((1, config.num_key_value_heads, 1, config.head_dim), dtype=dtype),
            )
            for _ in self.key_cache
        )
        self._transaction_linear = tuple(
            (
                np.zeros(self.config.delta_state_shape_for(), dtype=np.float32),
                np.zeros(self.config.conv_history_shape_for(), dtype=dtype),
            )
            for _ in self.recurrent_state
        )

    @property
    def position(self) -> int:
        return self._position

    @property
    def compiled_kernel_count(self) -> int:
        executables = (
            (self.embed_executable, self.head_executable)
            + self.full_executables
            + self.delta_executables
        )
        compiled_ids: set[int] = set()
        return sum(
            len(executable.compiled)
            for executable in executables
            if executable is not None and not (id(executable.compiled) in compiled_ids or compiled_ids.add(id(executable.compiled)))
        )

    @staticmethod
    def _executable_diagnostics(executable: GraphExecutable | None) -> dict[str, object] | None:
        if executable is None:
            return None
        replay = executable.executable
        return {
            "replay_enabled": replay.replay_enabled,
            "replay_reason": replay.replay_reason,
            "input_names": executable.input_names,
            "kernel_count": len(executable.compiled),
        }

    @staticmethod
    def _proposal_copy(
        destination: np.ndarray,
        source: object,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype,
        name: str,
    ) -> None:
        value = np.asarray(source)
        if value.shape != shape:
            raise ValueError(f"{name} proposal has shape {value.shape}, expected {shape}")
        if value.dtype != dtype:
            raise ValueError(
                f"{name} proposal has dtype {value.dtype}, expected {dtype.name}"
            )
        np.copyto(destination, value, casting="no")

    @property
    def diagnostics(self) -> dict[str, object]:
        full_graphs = tuple(self._executable_diagnostics(item) for item in self.full_executables)
        delta_graphs = tuple(self._executable_diagnostics(item) for item in self.delta_executables)
        graphs = {
            "embed_rope": self._executable_diagnostics(self.embed_executable),
            "full_block": full_graphs,
            "delta_block": delta_graphs,
            "head": self._executable_diagnostics(self.head_executable),
        }
        executable_values = tuple(
            item
            for item in (
                self.embed_executable,
                *self.full_executables,
                *self.delta_executables,
                self.head_executable,
            )
            if item is not None
        )
        return {
            "device": "cpu",
            "backend": getattr(self.backend, "backend_name", type(self.backend).__name__),
            "runtime": type(self.runtime).__name__,
            "position": self._position,
            "poisoned": self._poisoned,
            "cleanup_error": None if self._cleanup_error is None else str(self._cleanup_error),
            "cache_capacity": self.cache_capacity,
            "graphs": graphs,
            "state_counts": {
                "full_kv": len(self.key_cache),
                "linear_recurrent": len(self.recurrent_state),
                "linear_history": len(self.conv_history),
            },
            "full_arenas": len(self.full_executables),
            "delta_arenas": len(self.delta_executables),
            "full_program_set_shared": len(self.full_executables) == 2
            and len({id(item.program_set) for item in self.full_executables}) == 1,
            "delta_program_set_shared": len(self.delta_executables) == 2
            and len({id(item.program_set) for item in self.delta_executables}) == 1,
            "replay_enabled_for_step": all(
                executable.executable.replay_enabled for executable in executable_values
            ),
        }

    def _check_open(self) -> None:
        if self._poisoned:
            raise RuntimeError("Qwen35Runner has been poisoned by a failed commit")
        if self._closed:
            raise RuntimeError("Qwen35Runner has been closed")

    def reset(self) -> None:
        self._check_open()
        for cache in (*self.key_cache, *self.value_cache):
            cache.fill(0)
        for state in self.recurrent_state:
            state.fill(0)
        for history in self.conv_history:
            history.fill(0)
        self._position = 0

    def _preflight_tokens(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        reserved_future_steps: int = 0,
    ) -> np.ndarray:
        self._check_open()
        if (
            isinstance(reserved_future_steps, bool)
            or not isinstance(reserved_future_steps, Integral)
            or reserved_future_steps < 0
        ):
            raise ValueError("reserved_future_steps must be a non-negative integer")
        values = np.asarray(token_ids)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("token_ids must be a non-empty rank-1 sequence")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("token_ids must use an integer dtype")
        if np.any(values < 0) or np.any(values >= self.config.vocab_size):
            raise ValueError(f"token_ids must be in [0, {self.config.vocab_size})")
        if self._position + values.size + int(reserved_future_steps) > self.cache_capacity:
            raise ValueError("token sequence exceeds Qwen cache capacity")
        return np.ascontiguousarray(values, dtype=np.int64)

    def _run_graph(
        self,
        executable: GraphExecutable,
        bindings: dict[str, object],
        *,
        profile: bool,
    ) -> tuple[tuple[object, ...], object | None]:
        if profile:
            outputs, result = executable.run_profiled(bindings)
            return outputs, result
        return executable.run(bindings), None

    def _execute_step(self, token: int, *, profile: bool) -> tuple[np.ndarray, tuple[GraphProfile, ...]]:
        position = np.asarray([self._position], dtype=np.int64)
        profiles: list[GraphProfile] = []
        assert self.embed_executable is not None and self.head_executable is not None
        embed_outputs, embed_profile = self._run_graph(
            self.embed_executable,
            {
                "token": np.asarray([token], dtype=np.int64),
                "position": position,
                "embed_tokens.weight": self._parameter_arrays["embed_tokens.weight"],
            },
            profile=profile,
        )
        if embed_profile is not None:
            profiles.append(GraphProfile("embed_rope", cast(Any, embed_profile)))
        hidden = np.array(embed_outputs[0], dtype=self.dtype, copy=True, order="C")
        cos = np.array(embed_outputs[1], dtype=np.float32, copy=True, order="C")
        sin = np.array(embed_outputs[2], dtype=np.float32, copy=True, order="C")

        full_index = 0
        delta_index = 0
        full_occurrence = 0
        delta_occurrence = 0
        for physical_index, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                executable = self.full_executables[full_occurrence % 2]
                outputs, result = self._run_graph(
                    executable,
                    {
                        "hidden": hidden,
                        "cos": cos,
                        "sin": sin,
                        "key_cache": self.key_cache[full_index],
                        "value_cache": self.value_cache[full_index],
                        "position": position,
                        **self._full_layer_parameters[full_index],
                    },
                    profile=profile,
                )
                if result is not None:
                    profiles.append(GraphProfile(f"full_block_{physical_index}", cast(Any, result)))
                hidden = np.array(outputs[0], dtype=self.dtype, copy=True, order="C")
                row_shape = (
                    1,
                    self.config.num_key_value_heads,
                    1,
                    self.config.head_dim,
                )
                self._proposal_copy(
                    self._transaction_full[full_index][0],
                    outputs[1],
                    shape=row_shape,
                    dtype=self.dtype,
                    name=f"full layer {physical_index} key",
                )
                self._proposal_copy(
                    self._transaction_full[full_index][1],
                    outputs[2],
                    shape=row_shape,
                    dtype=self.dtype,
                    name=f"full layer {physical_index} value",
                )
                full_index += 1
                full_occurrence += 1
            else:
                executable = self.delta_executables[delta_occurrence % 2]
                outputs, result = self._run_graph(
                    executable,
                    {
                        "hidden": hidden,
                        "state": self.recurrent_state[delta_index],
                        "history": self.conv_history[delta_index],
                        **self._delta_layer_parameters[delta_index],
                    },
                    profile=profile,
                )
                if result is not None:
                    profiles.append(GraphProfile(f"delta_block_{physical_index}", cast(Any, result)))
                hidden = np.array(outputs[0], dtype=self.dtype, copy=True, order="C")
                self._proposal_copy(
                    self._transaction_linear[delta_index][0],
                    outputs[1],
                    shape=self.config.delta_state_shape_for(),
                    dtype=np.dtype(np.float32),
                    name=f"linear layer {physical_index} recurrent state",
                )
                self._proposal_copy(
                    self._transaction_linear[delta_index][1],
                    outputs[2],
                    shape=self.config.conv_history_shape_for(),
                    dtype=self.dtype,
                    name=f"linear layer {physical_index} convolution history",
                )
                delta_index += 1
                delta_occurrence += 1

        logits_output, head_profile = self._run_graph(
            self.head_executable,
            {
                "hidden": hidden,
                "norm.weight": self._parameter_arrays["norm.weight"],
                "embed_tokens.weight": self._parameter_arrays["embed_tokens.weight"],
            },
            profile=profile,
        )
        if head_profile is not None:
            profiles.append(GraphProfile("head", cast(Any, head_profile)))
        logits = np.array(logits_output[0], dtype=self.dtype, copy=True, order="C")
        if logits.shape != (1, self.config.vocab_size):
            raise ValueError("Qwen head returned logits with the wrong shape")
        return logits, tuple(profiles)

    def _commit(self) -> None:
        try:
            for cache, (key, value) in zip(
                zip(self.key_cache, self.value_cache, strict=True),
                self._transaction_full,
                strict=True,
            ):
                np.copyto(
                    cache[0][:, :, self._position : self._position + 1, :],
                    key,
                    casting="no",
                )
                np.copyto(
                    cache[1][:, :, self._position : self._position + 1, :],
                    value,
                    casting="no",
                )
            for state, history, (new_state, new_history) in zip(
                self.recurrent_state,
                self.conv_history,
                self._transaction_linear,
                strict=True,
            ):
                np.copyto(state, new_state, casting="no")
                np.copyto(history, new_history, casting="no")
        except Exception as error:
            self._poisoned = True
            try:
                self.close()
            except Exception as cleanup_error:  # noqa: BLE001 - preserve commit failure
                self._cleanup_error = cleanup_error
            raise RuntimeError("Qwen35Runner commit failed; runner was poisoned") from error
        self._position += 1

    def step(self, token_id: int | np.ndarray) -> np.ndarray:
        self._check_open()
        token = np.asarray(token_id)
        if token.shape == ():
            token = token.reshape(1)
        elif token.shape != (1,):
            raise ValueError("step token must contain exactly one integer")
        values = self._preflight_tokens(token)
        logits, _ = self._execute_step(int(values[0]), profile=False)
        self._commit()
        return logits

    def profile_step(self, token_id: int | np.ndarray) -> ProfiledStep:
        self._check_open()
        token = np.asarray(token_id)
        if token.shape == ():
            token = token.reshape(1)
        elif token.shape != (1,):
            raise ValueError("profile token must contain exactly one integer")
        values = self._preflight_tokens(token)
        logits, profiles = self._execute_step(int(values[0]), profile=True)
        self._commit()
        return ProfiledStep(logits, profiles)

    def prefill(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        values = self._preflight_tokens(token_ids)
        logits: np.ndarray | None = None
        with stage("qwen.generation.prefill", total=len(values)):
            for index, token in enumerate(values, start=1):
                logits = self.step(int(token))
                progress("qwen.generation.prefill", index, len(values))
        assert logits is not None
        return logits

    def generate(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        rng: np.random.Generator | None = None,
        stop_tokens: Sequence[int] | None = None,
    ) -> np.ndarray:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be a non-negative integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        temperature_value, top_k_value, rng_value = _validate_sampling_options(
            temperature=temperature, top_k=top_k, rng=rng
        )
        stops: set[int] = set()
        if stop_tokens is not None:
            try:
                stop_values = tuple(stop_tokens)
            except TypeError as error:
                raise TypeError("stop_tokens must be an iterable of integer IDs") from error
            for item in stop_values:
                if isinstance(item, bool) or not isinstance(item, Integral):
                    raise TypeError("stop_tokens must contain non-boolean integers")
                stops.add(int(item))
        if any(item < 0 or item >= self.config.vocab_size for item in stops):
            raise ValueError("stop_tokens must be valid vocabulary IDs")
        prompt = self._preflight_tokens(
            token_ids, reserved_future_steps=max_new_tokens
        )
        logits = self.prefill(prompt)
        generated: list[int] = []
        with stage("qwen.generation", max_new_tokens=max_new_tokens):
            for index in range(1, max_new_tokens + 1):
                token = _sample_validated_logits(
                    _validated_logits(logits[0]),
                    temperature=temperature_value,
                    top_k=top_k_value,
                    rng=rng_value,
                )
                generated.append(token)
                if token in stops:
                    break
                logits = self.step(token)
                progress("qwen.generation.decode", index, max_new_tokens)
        return np.concatenate((prompt, np.asarray(generated, dtype=np.int64)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error: Exception | None = None
        for executable in (
            self.embed_executable,
            *self.full_executables,
            *self.delta_executables,
            self.head_executable,
        ):
            if executable is not None:
                try:
                    executable.close()
                except Exception as error:  # noqa: BLE001
                    if first_error is None:
                        first_error = error
        self.full_executables = ()
        self.delta_executables = ()
        self._full_program_set = None
        self._delta_program_set = None
        if self._owns_runtime:
            clearer = getattr(self.runtime, "clear", None)
            if callable(clearer):
                try:
                    clearer()
                except Exception as error:  # noqa: BLE001 - report after executable cleanup
                    if first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        self._check_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


__all__ = ["Qwen35Runner"]
