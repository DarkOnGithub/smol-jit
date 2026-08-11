"""CPU/C transactional runner for the Qwen3.5 one-token graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from numbers import Integral
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from execution import prepare_program_set
from observability import progress, stage
from schedule import KernelLimits
from schedule.memory import MemoryConstraints

from .._validation import _validate_positive_int
from ._runner_core import (
    GraphExecutable,
    GraphProfile,
    ProfiledStep,
    _build_graph_spec,
    _clear_unprepared,
    _constant_bindings,
    _cuda_tensor,
    _graph_binding_diagnostics,
    _GraphSpec,
    _ordered_stable_bindings,
    _owned_stream_scope,
    _parameter_array,
    _prepare_graph_with_backend,
    _replace_parameter_inputs,
    _run_graph,
    _sample_validated_logits,
    _validate_sampling_options,
    _validate_token_callback,
    _validated_logits,
)
from ._runner_core import (
    _adapt_cuda_tensor as _adapt_cuda_tensor_core,
)
from ._runner_core import (
    _gpu_constant_bindings as _gpu_constant_bindings_core,
)
from ._runner_core import (
    _gpu_parameter_bindings as _gpu_parameter_bindings_core,
)
from ._runner_core import (
    _own_cuda_array as _own_cuda_array_core,
)
from .qwen import (
    Qwen35,
    _Qwen35Block,
    _Qwen35LinearBlock,
    _Qwen35Rotary,
)
from .qwen_loader import load_qwen_pretrained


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
    stable_input_nodes: tuple[object, ...] = (),
) -> _GraphSpec:
    return _build_graph_spec(
        outputs,
        backend=backend,
        limits=limits,
        name=name,
        stable_input_nodes=stable_input_nodes,
        stage_prefix="qwen",
        error_prefix="Qwen",
        memory_constraints=MemoryConstraints(alignment=16),
    )


def _gpu_rotary(config: Any, position: Tensor) -> tuple[Tensor, Tensor]:
    """Build the same RoPE values with a Triton-friendly interleave view."""
    positions = np.arange(0, config.rotary_dim, 2, dtype=np.float32)
    inverse = np.power(
        config.rope_theta, -(positions / float(config.rotary_dim))
    ).astype(np.float32)
    inverse_frequency = Tensor.tensor(
        np.tile(inverse, 2), dtype=np.float32, device="gpu"
    )
    position_vector = position.cast(np.float32).reshape((1, 1))
    frequencies = position_vector * inverse_frequency
    return frequencies.cos(), frequencies.sin()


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
        triton_options: object | None = None,
    ) -> None:
        if not isinstance(model, Qwen35):
            raise TypeError("model must be a Qwen35")
        if device not in {"cpu", "gpu"}:
            raise ValueError("Qwen35Runner device must be exactly 'cpu' or 'gpu'")
        if model.device != device:
            raise ValueError(f"model device {model.device!r} does not match runner device {device!r}")
        if replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        self.model = model
        self.config = model.config
        self.dtype = np.dtype(model.dtype)
        self.cache_capacity = model.cache_capacity
        self.max_complexity = _validate_positive_int("max_complexity", max_complexity)
        self.replay = replay
        self.device = device
        self.backend: object | None = None
        self.runtime: object | None = None
        self._owns_runtime = False
        self._torch: Any = None
        self._cuda_tensors: list[object] = []
        self._parameter_buffers: dict[str, object] = {}
        self._constant_buffers: list[object] = []
        self._token_buffer: object | None = None
        self._position_buffer: object | None = None

        self._closed = False
        self._poisoned = False
        self._cleanup_error: Exception | None = None
        self._position = 0
        self.embed_executable: GraphExecutable | None = None
        self.full_executables: tuple[GraphExecutable, ...] = ()
        self.delta_executables: tuple[GraphExecutable, ...] = ()
        self.head_executable: GraphExecutable | None = None
        self._parameter_arrays: dict[str, np.ndarray] = {}
        self._full_layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._delta_layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._full_parameter_names: tuple[str, ...] = ()
        self._delta_parameter_names: tuple[str, ...] = ()
        self._compiled_specs: list[_GraphSpec] = []
        self._transferred_spec_ids: set[int] = set()
        self._cleared_spec_ids: set[int] = set()
        self._program_set_records: list[dict[str, object]] = []
        self.key_cache: Any = ()
        self.value_cache: Any = ()
        self.recurrent_state: Any = ()
        self.conv_history: Any = ()
        self._transaction_full: Any = ()
        self._transaction_linear: Any = ()

        full_count = self.config.layer_types.count("full_attention")
        linear_count = self.config.layer_types.count("linear_attention")
        full_shape = (
            self.config.full_attention_kv_shape_for(self.cache_capacity, batch_size=1)
            if full_count > 0
            else None
        )
        if device == "cpu":
            self.key_cache = tuple(
                np.zeros(cast(tuple[int, ...], full_shape), dtype=self.dtype)
                for _ in range(full_count)
            )
            self.value_cache = tuple(np.zeros_like(value) for value in self.key_cache)
        else:
            self.key_cache = ()
            self.value_cache = ()
        if linear_count and device == "cpu":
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
            if device == "cpu":
                self.backend, self.runtime, self._owns_runtime = _cpu_backend(
                    backend, runtime, replay
                )
            else:
                self._setup_gpu(backend, runtime, replay, triton_options)
            backend_device = getattr(self.backend, "device", None)
            if backend_device is not None and backend_device != device:
                raise ValueError(f"Qwen35Runner backend must target {device}")
            selected_device = getattr(self.runtime, "selected_device", None)
            if selected_device != device:
                raise ValueError(f"Qwen35Runner runtime must select {device}")
            if device == "gpu":
                self._initialize_gpu_storage()
            with stage("qwen.runner.compile", graphs=4):
                if device == "cpu":
                    self._compile_graphs(built)
                else:
                    self._compile_gpu_graphs(built)
        except Exception:
            self._cleanup_construction(built)
            if device == "gpu":
                self._parameter_buffers.clear()
                self._constant_buffers.clear()
                self._cuda_tensors.clear()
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

    def _setup_gpu(
        self,
        backend: object | None,
        runtime: object | None,
        replay: str,
        triton_options: object | None,
    ) -> None:
        from backends.triton import TritonBackend, TritonOptions
        from backends.triton.runtime import TorchCudaExecutionRuntime

        if backend is None:
            options: Any = triton_options
            if options is None:
                options = cast(Any, TritonOptions)(replay=replay)
            elif type(options) is not TritonOptions:
                raise TypeError("triton_options must be a TritonOptions instance")
            else:
                typed_options = cast(Any, options)
                if replay != "auto" and typed_options.replay != replay:
                    options = replace(typed_options, replay=replay)
            backend = cast(Any, TritonBackend)(options)
            self.replay = getattr(backend, "options", None)
            self.replay = getattr(self.replay, "replay", replay)
        elif triton_options is not None:
            raise ValueError("triton_options cannot be used with a custom backend")
        if runtime is None:
            backend_options = getattr(cast(Any, backend), "options", None)
            error_checks = getattr(backend_options, "error_checks", True)
            runtime = TorchCudaExecutionRuntime(error_checks=error_checks)
            self._owns_runtime = True
        self.backend = backend
        self.runtime = runtime
        self._torch = getattr(runtime, "_torch", None)
        torch = self._torch
        if torch is None or not bool(torch.cuda.is_available()):
            raise RuntimeError("Qwen35Runner GPU requires CUDA availability")
        if int(torch.cuda.device_count()) < 1:
            raise RuntimeError("Qwen35Runner GPU requires cuda:0")

    def _adapt_cuda_tensor(self, tensor: object, *, writable: bool = True) -> object:
        return _adapt_cuda_tensor_core(
            self.runtime, self._cuda_tensors, tensor, writable=writable
        )

    def _own_cuda_array(self, value: np.ndarray, *, writable: bool = False) -> object:
        return _own_cuda_array_core(
            self.runtime,
            self._torch,
            self._cuda_tensors,
            value,
            writable=writable,
        )

    def _initialize_gpu_storage(self) -> None:
        torch = self._torch
        if torch is None:
            raise TypeError("GPU runtime must expose Torch")
        torch_dtype = getattr(torch, self.dtype.name)
        full_count = self.config.layer_types.count("full_attention")
        linear_count = self.config.layer_types.count("linear_attention")
        # Do not even ask the config for a schedule that is absent.  Apart
        # from avoiding needless allocations, this permits an all-full model
        # without linear metadata and an all-linear model without KV storage.
        full_shape = (
            self.config.full_attention_kv_shape_for(self.cache_capacity)
            if full_count > 0
            else None
        )
        state_shape = self.config.delta_state_shape_for() if linear_count > 0 else None
        history_shape = self.config.conv_history_shape_for() if linear_count > 0 else None
        with _owned_stream_scope(self.runtime):
            self._token_buffer = self._adapt_cuda_tensor(
                torch.zeros((1,), dtype=torch.int64, device="cuda:0")
            )
            self._position_buffer = self._adapt_cuda_tensor(
                torch.zeros((1,), dtype=torch.int64, device="cuda:0")
            )
            self.key_cache = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(cast(tuple[int, ...], full_shape), dtype=torch_dtype, device="cuda:0")
                )
                for _ in range(full_count)
            )
            self.value_cache = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(cast(tuple[int, ...], full_shape), dtype=torch_dtype, device="cuda:0")
                )
                for _ in range(full_count)
            )
            self.recurrent_state = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(
                        cast(tuple[int, ...], state_shape),
                        dtype=torch.float32,
                        device="cuda:0",
                    )
                )
                for _ in range(linear_count)
            )
            self.conv_history = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(
                        cast(tuple[int, ...], history_shape),
                        dtype=torch_dtype,
                        device="cuda:0",
                    )
                )
                for _ in range(linear_count)
            )
            row_shape = (1, self.config.num_key_value_heads, 1, self.config.head_dim)
            self._transaction_full = tuple(
                (
                    self._adapt_cuda_tensor(torch.zeros(row_shape, dtype=torch_dtype, device="cuda:0")),
                    self._adapt_cuda_tensor(torch.zeros(row_shape, dtype=torch_dtype, device="cuda:0")),
                )
                for _ in range(full_count)
            )
            self._transaction_linear = tuple(
                (
                    self._adapt_cuda_tensor(
                        torch.zeros(
                            cast(tuple[int, ...], state_shape),
                            dtype=torch.float32,
                            device="cuda:0",
                        )
                    ),
                    self._adapt_cuda_tensor(
                        torch.zeros(
                            cast(tuple[int, ...], history_shape),
                            dtype=torch_dtype,
                            device="cuda:0",
                        )
                    ),
                )
                for _ in range(linear_count)
            )

    def _gpu_constant_bindings(self, values: tuple[np.ndarray, ...]) -> tuple[object, ...]:
        return _gpu_constant_bindings_core(
            self.runtime,
            self._torch,
            self._cuda_tensors,
            self._constant_buffers,
            values,
        )

    def _build_graph_specs(
        self,
    ) -> tuple[
        _GraphSpec,
        dict[str, _GraphSpec],
        _GraphSpec,
        dict[str, Any],
        dict[str, tuple[object, ...]],
    ]:
        config = self.config
        dtype = self.dtype
        device = self.device
        gpu = device == "gpu"

        def graph_input(name: str, shape: tuple[int, ...], value_dtype: Any) -> Tensor:
            return Tensor.input(name, shape, dtype=value_dtype, device=device)

        token = graph_input("token", (1,), np.int64)
        position = graph_input("position", (1,), np.int64)
        embed_weight = graph_input(
            "embed_tokens.weight", (config.vocab_size, config.hidden_size), dtype
        )
        embedding = self.model.embed_tokens.__class__(
            config.vocab_size, config.hidden_size, dtype=dtype, device=device
        )
        embedding.weight = embed_weight
        cos, sin = (
            _gpu_rotary(config, position)
            if gpu
            else _Qwen35Rotary(config, device="cpu")(position)
        )
        stable_nodes = {
            "embed_rope": (embed_weight.node,) if gpu else (),
        }
        embed_spec = _build_qwen_graph_spec(
            (embedding(token), cos, sin),
            backend=cast(Any, self.backend),
            name="embed_rope",
            stable_input_nodes=stable_nodes["embed_rope"],
        )
        self._track_spec(embed_spec)

        block_specs: dict[str, _GraphSpec] = {}
        block_templates: dict[str, Any] = {}
        limits = KernelLimits(max_complexity=self.max_complexity)
        if "full_attention" in config.layer_types:
            template = _Qwen35Block(
                config, self.cache_capacity, dtype=dtype, device=device
            )
            self._full_parameter_names = _replace_parameter_inputs(
                template, dtype, device, model_name="Qwen"
            )
            block_templates["full"] = template
            hidden = graph_input("hidden", (1, config.hidden_size), dtype)
            block_cos = graph_input("cos", (1, config.rotary_dim), np.float32)
            block_sin = graph_input("sin", (1, config.rotary_dim), np.float32)
            key_cache = graph_input(
                "key_cache",
                config.full_attention_kv_shape_for(self.cache_capacity),
                dtype,
            )
            value_cache = graph_input(
                "value_cache",
                config.full_attention_kv_shape_for(self.cache_capacity),
                dtype,
            )
            block_position = graph_input("position", (1,), np.int64)
            stable_nodes["full"] = (
                tuple(parameter.node for _, parameter in template.named_parameters())
                + (key_cache.node, value_cache.node)
                if gpu
                else ()
            )
            block_specs["full"] = _build_qwen_graph_spec(
                template.forward_step(
                    hidden,
                    block_cos,
                    block_sin,
                    key_cache,
                    value_cache,
                    cache_position=block_position,
                ),
                backend=cast(Any, self.backend),
                limits=limits,
                name="full_block",
                stable_input_nodes=stable_nodes["full"],
            )
            self._track_spec(block_specs["full"])

        if "linear_attention" in config.layer_types:
            template = _Qwen35LinearBlock(config, dtype=dtype, device=device)
            self._delta_parameter_names = _replace_parameter_inputs(
                template, dtype, device, model_name="Qwen"
            )
            block_templates["delta"] = template
            hidden = graph_input("hidden", (1, config.hidden_size), dtype)
            state = graph_input("state", config.delta_state_shape_for(), np.float32)
            history = graph_input("history", config.conv_history_shape_for(), dtype)
            stable_nodes["delta"] = (
                tuple(parameter.node for _, parameter in template.named_parameters())
                + (state.node, history.node)
                if gpu
                else ()
            )
            block_specs["delta"] = _build_qwen_graph_spec(
                template.forward_step(hidden, state, history),
                backend=cast(Any, self.backend),
                limits=limits,
                name="delta_block",
                stable_input_nodes=stable_nodes["delta"],
            )
            self._track_spec(block_specs["delta"])

        head_hidden = graph_input("hidden", (1, config.hidden_size), dtype)
        norm_weight = graph_input("norm.weight", (config.hidden_size,), dtype)
        head_embedding = graph_input(
            "embed_tokens.weight", (config.vocab_size, config.hidden_size), dtype
        )
        norm = self.model.norm.__class__(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            device=device,
        )
        norm.weight = norm_weight
        stable_nodes["head"] = (norm_weight.node, head_embedding.node) if gpu else ()
        head_spec = _build_qwen_graph_spec(
            (norm(head_hidden).matmul(head_embedding.T),),
            backend=cast(Any, self.backend),
            name="head",
            stable_input_nodes=stable_nodes["head"],
        )
        self._track_spec(head_spec)
        return embed_spec, block_specs, head_spec, block_templates, stable_nodes

    def _collect_parameter_arrays(self) -> None:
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
        full: list[dict[str, np.ndarray]] = []
        delta: list[dict[str, np.ndarray]] = []
        for index, (layer_type, layer) in enumerate(
            zip(self.config.layer_types, self.model.layers, strict=True)
        ):
            parameters = {
                name: _parameter_array(
                    parameter, key=f"layers.{index}.{name}", dtype=dtype
                )
                for name, parameter in layer.named_parameters()
            }
            expected = (
                self._full_parameter_names
                if layer_type == "full_attention"
                else self._delta_parameter_names
            )
            if tuple(parameters) != expected:
                role = "full" if layer_type == "full_attention" else "linear"
                raise ValueError(
                    f"Qwen {role}-layer parameter names do not match template"
                )
            (full if layer_type == "full_attention" else delta).append(parameters)
        self._full_layer_parameters = tuple(full)
        self._delta_layer_parameters = tuple(delta)


    def _compile_gpu_graphs(self, built: list[GraphExecutable]) -> None:
        (
            embed_spec,
            block_specs,
            head_spec,
            block_templates,
            stable_nodes,
        ) = self._build_graph_specs()
        self._collect_parameter_arrays()
        self._gpu_block_stable_nodes = {
            role: nodes for role, nodes in stable_nodes.items() if role in block_specs
        }

        constants = {
            "embed_rope": self._gpu_constant_bindings(_constant_bindings(embed_spec.schedule, embed_spec.plan)),
            **{
                role: self._gpu_constant_bindings(_constant_bindings(spec.schedule, spec.plan))
                for role, spec in block_specs.items()
            },
            "head": self._gpu_constant_bindings(_constant_bindings(head_spec.schedule, head_spec.plan)),
        }
        self._gpu_parameter_bindings = _gpu_parameter_bindings_core(
            self.runtime,
            self._torch,
            self._cuda_tensors,
            self._parameter_arrays,
            self._parameter_buffers,
            (),
            layer_prefix="top",
        )
        full_bindings = _gpu_parameter_bindings_core(
            self.runtime, self._torch, self._cuda_tensors, {}, self._parameter_buffers,
            self._full_layer_parameters, layer_prefix="layers.full",
        )
        delta_bindings = _gpu_parameter_bindings_core(
            self.runtime, self._torch, self._cuda_tensors, {}, self._parameter_buffers,
            self._delta_layer_parameters, layer_prefix="layers.delta",
        )
        self._full_layer_bindings = full_bindings
        self._delta_layer_bindings = delta_bindings
        self._gpu_block_templates = block_templates

        embed_stable = _ordered_stable_bindings(
            embed_spec, ((stable_nodes["embed_rope"][0], self._parameter_buffers["embed_tokens.weight"]),), error_prefix="Qwen"
        )
        self._transfer_spec(embed_spec)
        self.embed_executable = _prepare_graph_with_backend(
            embed_spec, runtime=self.runtime, backend=self.backend,
            constants=constants["embed_rope"], stable_inputs=embed_stable,
        )
        built.append(self.embed_executable)

        self._prepare_gpu_blocks(block_specs, constants, built)

        head_stable = _ordered_stable_bindings(
            head_spec,
            ((stable_nodes["head"][0], self._parameter_buffers["norm.weight"]),
             (stable_nodes["head"][1], self._parameter_buffers["embed_tokens.weight"])),
            error_prefix="Qwen",
        )
        self._transfer_spec(head_spec)
        self.head_executable = _prepare_graph_with_backend(
            head_spec, runtime=self.runtime, backend=self.backend,
            constants=constants["head"], stable_inputs=head_stable,
        )
        built.append(self.head_executable)

    def _prepare_gpu_blocks(
        self,
        block_specs: dict[str, _GraphSpec],
        constants: dict[str, tuple[object, ...]],
        built: list[GraphExecutable],
    ) -> None:
        for role, spec in block_specs.items():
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
            parameter_bindings = (
                self._full_layer_bindings if role == "full" else self._delta_layer_bindings
            )
            occurrence = 0
            for physical, layer_type in enumerate(self.config.layer_types):
                if (layer_type == "full_attention") != (role == "full"):
                    continue
                parameter_values = parameter_bindings[occurrence]
                template = self._gpu_block_templates[role]
                stable_pairs = [
                    (parameter.node, parameter_values[name])
                    for name, parameter in template.named_parameters()
                ]
                if role == "full":
                    cache_index = sum(
                        item == "full_attention"
                        for item in self.config.layer_types[:physical]
                    )
                    stable_pairs.extend(
                        [
                            (self._gpu_block_stable_nodes[role][-2], self.key_cache[cache_index]),
                            (self._gpu_block_stable_nodes[role][-1], self.value_cache[cache_index]),
                        ]
                    )
                else:
                    cache_index = sum(
                        item == "linear_attention"
                        for item in self.config.layer_types[:physical]
                    )
                    stable_pairs.extend(
                        [
                            (self._gpu_block_stable_nodes[role][-2], self.recurrent_state[cache_index]),
                            (self._gpu_block_stable_nodes[role][-1], self.conv_history[cache_index]),
                        ]
                    )
                stable_inputs = _ordered_stable_bindings(
                    spec, tuple(stable_pairs), error_prefix="Qwen"
                )
                executable = GraphExecutable.from_prepared(
                    schedule=spec.schedule,
                    plan=spec.plan,
                    memory_plan=spec.memory_plan,
                    runtime=self.runtime,
                    program_set=program_set,
                    constants=constants[role],
                    compiled=spec.compiled,
                    stable_inputs=stable_inputs,
                )
                executables.append(executable)
                built.append(executable)
                occurrence += 1
            self._close_program_set_creator(record)
            if role == "full":
                self.full_executables = tuple(executables)
            else:
                self.delta_executables = tuple(executables)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        *,
        cache_capacity: int,
        dtype: Any = np.float32,
        max_complexity: int = 100,
        replay: str = "auto",
        device: DeviceLike = "cpu",
        backend: object | None = None,
        runtime: object | None = None,
        triton_options: object | None = None,
    ) -> Qwen35Runner:
        model = load_qwen_pretrained(
            checkpoint,
            cache_capacity=cache_capacity,
            dtype=dtype,
            device=device,
        )
        return cls(
            model,
            max_complexity=max_complexity,
            replay=replay,
            device=device,
            backend=backend,
            runtime=runtime,
            triton_options=triton_options,
        )

    def _compile_graphs(self, built: list[GraphExecutable]) -> None:
        config = self.config
        dtype = self.dtype
        embed_spec, block_specs, head_spec, _, _ = self._build_graph_specs()
        self._collect_parameter_arrays()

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
                self.full_executables = tuple(executables)
            else:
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

    def _executable_diagnostics(
        self, executable: GraphExecutable | None
    ) -> dict[str, object] | None:
        if executable is None:
            return None
        return _graph_binding_diagnostics(executable, include_plan_details=True)

    def _role_execution_counts(
        self, role: str, executables: tuple[GraphExecutable, ...]
    ) -> tuple[int, ...]:
        """Return physical invocation counts for each role executable."""
        if not executables:
            return ()
        if self.device == "gpu":
            # GPU preparation has one executable for every physical layer.
            return tuple(1 for _ in executables)
        # CPU keeps two alternating arenas; expand those arenas to the actual
        # physical layer schedule for truthful per-step accounting.
        counts = [0] * len(executables)
        occurrence = 0
        for layer_type in self.config.layer_types:
            if (layer_type == "full_attention") != (role == "full"):
                continue
            counts[occurrence % len(counts)] += 1
            occurrence += 1
        return tuple(counts)

    @staticmethod
    def _program_set_count(executables: tuple[GraphExecutable, ...]) -> int:
        """Count shared sets without exposing Python object identities."""
        sets: list[object] = []
        for executable in executables:
            program_set = executable.program_set
            if program_set is not None and not any(
                program_set is existing for existing in sets
            ):
                sets.append(program_set)
        return len(sets)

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
        full_counts = self._role_execution_counts("full", self.full_executables)
        delta_counts = self._role_execution_counts("delta", self.delta_executables)

        def executable_entries(
            role_graphs: tuple[GraphExecutable, ...], counts: tuple[int, ...]
        ) -> tuple[dict[str, object], ...]:
            entries: list[dict[str, object]] = []
            for index, (executable, count) in enumerate(
                zip(role_graphs, counts, strict=True)
            ):
                snapshot = self._executable_diagnostics(executable)
                assert snapshot is not None
                snapshot = dict(snapshot)
                snapshot["execution_index"] = index
                snapshot["executions_per_step"] = count
                snapshot["replay_staging_bytes_per_step"] = int(
                    cast(Any, snapshot["replay_staging_bytes"])
                ) * count
                snapshot["planned_staged_bytes_per_step"] = int(
                    cast(Any, snapshot["planned_staged_input_bytes"])
                ) * count
                entries.append(snapshot)
            return tuple(entries)

        full_graphs = executable_entries(self.full_executables, full_counts)
        delta_graphs = executable_entries(self.delta_executables, delta_counts)
        embed_graph = self._executable_diagnostics(self.embed_executable)
        head_graph = self._executable_diagnostics(self.head_executable)
        graphs = {
            "embed_rope": embed_graph,
            "full_block": full_graphs,
            "delta_block": delta_graphs,
            "head": head_graph,
        }

        invoked_graphs: tuple[dict[str, object], ...] = tuple(
            graph
            for role_graphs, counts in (
                (full_graphs, full_counts),
                (delta_graphs, delta_counts),
            )
            for graph, count in zip(role_graphs, counts, strict=True)
            for _ in range(count)
        )
        actual_replay_staging = sum(
            int(cast(Any, graph["replay_staging_bytes"]))
            for graph in invoked_graphs
        )
        planned_staged_bytes = sum(
            int(cast(Any, graph["planned_staged_input_bytes"]))
            for graph in invoked_graphs
        )
        for graph in (embed_graph, head_graph):
            if graph is not None:
                actual_replay_staging += int(cast(Any, graph["replay_staging_bytes"]))
                planned_staged_bytes += int(
                    cast(Any, graph["planned_staged_input_bytes"])
                )

        invoked_values: tuple[dict[str, object], ...] = tuple(
            item
            for item in (embed_graph, *invoked_graphs, head_graph)
            if item is not None
        )
        staged_counts: dict[str, object] = {}
        for role, role_graphs in (
            ("embed_rope", (self.embed_executable,)),
            ("full_block", self.full_executables),
            ("delta_block", self.delta_executables),
            ("head", (self.head_executable,)),
        ):
            values: list[dict[str, object]] = []
            for executable in role_graphs:
                if executable is None:
                    continue
                snapshot = self._executable_diagnostics(executable)
                assert snapshot is not None
                values.append(
                    {
                        "stable_inputs": snapshot["stable_input_count"],
                        "staged_inputs": snapshot["staged_input_count"],
                        "staged_bytes": snapshot["planned_staged_input_bytes"],
                        "planned_staged_bytes": snapshot["planned_staged_input_bytes"],
                        "replay_staging_bytes": snapshot["replay_staging_bytes"],
                    }
                )
            staged_counts[role] = tuple(values)
        full_program_sets = self._program_set_count(self.full_executables)
        delta_program_sets = self._program_set_count(self.delta_executables)
        return {
            "device": self.device,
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
            "full_program_set_count": full_program_sets,
            "delta_program_set_count": delta_program_sets,
            "full_program_set_shared": bool(self.full_executables)
            and full_program_sets == 1,
            "delta_program_set_shared": bool(self.delta_executables)
            and delta_program_sets == 1,
            "full_executions_per_step": full_counts,
            "delta_executions_per_step": delta_counts,
            "replay_enabled_for_step": bool(invoked_values)
            and all(bool(graph["replay_enabled"]) for graph in invoked_values),
            "replay_staging_bytes_per_step": actual_replay_staging,
            "actual_replay_staging_bytes_per_step": actual_replay_staging,
            "planned_staged_bytes_per_step": planned_staged_bytes,
            "planned_replay_staging_bytes_per_step": planned_staged_bytes,
            "staged_input_counts_bytes": staged_counts,
            "executions_per_step": 2 + sum(full_counts) + sum(delta_counts),
        }

    def _check_open(self) -> None:
        if self._poisoned:
            raise RuntimeError("Qwen35Runner has been poisoned by a failed commit")
        if self._closed:
            raise RuntimeError("Qwen35Runner has been closed")

    def reset(self) -> None:
        self._check_open()
        if self.device == "gpu":
            with _owned_stream_scope(self.runtime):
                for cache in (*self.key_cache, *self.value_cache, *self.recurrent_state, *self.conv_history):
                    _cuda_tensor(cache, "state").zero_()
                _cuda_tensor(self._token_buffer, "token").zero_()
                _cuda_tensor(self._position_buffer, "position").zero_()
                for row_key, row_value in (*self._transaction_full, *self._transaction_linear):
                    _cuda_tensor(row_key, "transaction").zero_()
                    _cuda_tensor(row_value, "transaction").zero_()
            synchronize = getattr(self.runtime, "synchronize", None)
            if callable(synchronize):
                synchronize()
            self._position = 0
            return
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

    @staticmethod
    def _validate_gpu_proposal(
        value: object,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype,
        name: str,
    ) -> object:
        actual_shape = getattr(value, "shape", None)
        actual_dtype = np.dtype(getattr(value, "dtype", None))
        actual_device = getattr(value, "device", None)
        if actual_shape != shape or actual_dtype != dtype or actual_device != "gpu":
            raise ValueError(
                f"{name} proposal has shape/dtype/device "
                f"{actual_shape}/{actual_dtype}/{actual_device}, expected "
                f"{shape}/{dtype.name}/gpu"
            )
        return value

    def _gpu_commit(self, logits: object) -> np.ndarray:
        try:
            with _owned_stream_scope(self.runtime):
                full_index = 0
                delta_index = 0
                for layer_type in self.config.layer_types:
                    if layer_type == "full_attention":
                        cache_key = _cuda_tensor(self.key_cache[full_index], "key cache")
                        cache_value = _cuda_tensor(self.value_cache[full_index], "value cache")
                        row_key, row_value = self._transaction_full[full_index]
                        cache_key[:, :, self._position : self._position + 1, :].copy_(
                            _cuda_tensor(row_key, "transaction key"), non_blocking=True
                        )
                        cache_value[:, :, self._position : self._position + 1, :].copy_(
                            _cuda_tensor(row_value, "transaction value"), non_blocking=True
                        )
                        full_index += 1
                    else:
                        state, history = self._transaction_linear[delta_index]
                        _cuda_tensor(self.recurrent_state[delta_index], "recurrent state").copy_(
                            _cuda_tensor(state, "transaction state"), non_blocking=True
                        )
                        _cuda_tensor(self.conv_history[delta_index], "conv history").copy_(
                            _cuda_tensor(history, "transaction history"), non_blocking=True
                        )
                        delta_index += 1
            synchronize = getattr(self.runtime, "synchronize", None)
            if callable(synchronize):
                synchronize()
            tensor = _cuda_tensor(logits, "logits")
            detached = tensor.detach() if callable(getattr(tensor, "detach", None)) else tensor
            result = np.array(detached.cpu().numpy(), dtype=self.dtype, copy=True, order="C")
        except Exception as error:
            self._poisoned = True
            try:
                self.close()
            except Exception as cleanup_error:  # noqa: BLE001 - preserve commit failure
                self._cleanup_error = cleanup_error
            raise RuntimeError("Qwen35Runner commit failed; runner was poisoned") from error
        self._position += 1
        return result

    def _execute_step_gpu(
        self, token: int, *, profile: bool
    ) -> tuple[np.ndarray, tuple[GraphProfile, ...]]:
        assert self.embed_executable is not None and self.head_executable is not None
        assert self._token_buffer is not None and self._position_buffer is not None
        with _owned_stream_scope(self.runtime):
            _cuda_tensor(self._token_buffer, "token").fill_(int(token))
            _cuda_tensor(self._position_buffer, "position").fill_(int(self._position))
        profiles: list[GraphProfile] = []
        embed_outputs, result = _run_graph(
            self.embed_executable,
            {
                "token": self._token_buffer,
                "position": self._position_buffer,
                "embed_tokens.weight": self._parameter_buffers["embed_tokens.weight"],
            },
            profile=profile,
        )
        if result is not None:
            profiles.append(GraphProfile("embed_rope", cast(Any, result)))
        hidden, cos, sin = embed_outputs
        full_index = 0
        delta_index = 0
        full_occurrence = 0
        delta_occurrence = 0
        for physical, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                outputs, result = _run_graph(
                    self.full_executables[full_occurrence],
                    {
                        "hidden": hidden,
                        "cos": cos,
                        "sin": sin,
                        "key_cache": self.key_cache[full_index],
                        "value_cache": self.value_cache[full_index],
                        "position": self._position_buffer,
                        **self._full_layer_bindings[full_index],
                    },
                    profile=profile,
                )
                if result is not None:
                    profiles.append(GraphProfile(f"full_block_{physical}", cast(Any, result)))
                hidden = outputs[0]
                row_shape = (1, self.config.num_key_value_heads, 1, self.config.head_dim)
                row_key = self._validate_gpu_proposal(
                    outputs[1], shape=row_shape, dtype=self.dtype, name=f"full layer {physical} key"
                )
                row_value = self._validate_gpu_proposal(
                    outputs[2], shape=row_shape, dtype=self.dtype, name=f"full layer {physical} value"
                )
                with _owned_stream_scope(self.runtime):
                    _cuda_tensor(self._transaction_full[full_index][0], "transaction key").copy_(
                        _cuda_tensor(row_key, "key row"), non_blocking=True
                    )
                    _cuda_tensor(self._transaction_full[full_index][1], "transaction value").copy_(
                        _cuda_tensor(row_value, "value row"), non_blocking=True
                    )
                full_index += 1
                full_occurrence += 1
            else:
                outputs, result = _run_graph(
                    self.delta_executables[delta_occurrence],
                    {
                        "hidden": hidden,
                        "state": self.recurrent_state[delta_index],
                        "history": self.conv_history[delta_index],
                        **self._delta_layer_bindings[delta_index],
                    },
                    profile=profile,
                )
                if result is not None:
                    profiles.append(GraphProfile(f"delta_block_{physical}", cast(Any, result)))
                hidden = outputs[0]
                new_state = self._validate_gpu_proposal(
                    outputs[1],
                    shape=self.config.delta_state_shape_for(),
                    dtype=np.dtype(np.float32),
                    name=f"linear layer {physical} recurrent state",
                )
                new_history = self._validate_gpu_proposal(
                    outputs[2],
                    shape=self.config.conv_history_shape_for(),
                    dtype=self.dtype,
                    name=f"linear layer {physical} convolution history",
                )
                with _owned_stream_scope(self.runtime):
                    _cuda_tensor(self._transaction_linear[delta_index][0], "transaction state").copy_(
                        _cuda_tensor(new_state, "recurrent proposal"), non_blocking=True
                    )
                    _cuda_tensor(self._transaction_linear[delta_index][1], "transaction history").copy_(
                        _cuda_tensor(new_history, "history proposal"), non_blocking=True
                    )
                delta_index += 1
                delta_occurrence += 1

        logits_output, result = _run_graph(
            self.head_executable,
            {
                "hidden": hidden,
                "norm.weight": self._parameter_buffers["norm.weight"],
                "embed_tokens.weight": self._parameter_buffers["embed_tokens.weight"],
            },
            profile=profile,
        )
        if result is not None:
            profiles.append(GraphProfile("head", cast(Any, result)))
        logits = logits_output[0]
        if (
            getattr(logits, "shape", None) != (1, self.config.vocab_size)
            or np.dtype(getattr(logits, "dtype", None)) != self.dtype
            or getattr(logits, "device", None) != "gpu"
        ):
            raise ValueError("Qwen head returned logits with the wrong shape/dtype/device")
        return self._gpu_commit(logits), tuple(profiles)

    def _execute_step(self, token: int, *, profile: bool) -> tuple[np.ndarray, tuple[GraphProfile, ...]]:
        if self.device == "gpu":
            return self._execute_step_gpu(token, profile=profile)
        position = np.asarray([self._position], dtype=np.int64)
        profiles: list[GraphProfile] = []
        assert self.embed_executable is not None and self.head_executable is not None
        embed_outputs, embed_profile = _run_graph(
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
                outputs, result = _run_graph(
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
                outputs, result = _run_graph(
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

        logits_output, head_profile = _run_graph(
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
        if self.device == "cpu":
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
        if self.device == "cpu":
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
        on_token: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        on_token = _validate_token_callback(on_token)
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
                if on_token is not None:
                    on_token(token)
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
        if self.device == "gpu":
            self.embed_executable = None
            self.head_executable = None
            self._gpu_parameter_bindings = ()
            self._gpu_block_templates = {}
            self._gpu_block_stable_nodes = {}
            self._full_layer_bindings = ()
            self._delta_layer_bindings = ()
            self._parameter_arrays.clear()
            self._full_layer_parameters = ()
            self._delta_layer_parameters = ()
            self._full_parameter_names = ()
            self._delta_parameter_names = ()
            self._compiled_specs.clear()
            self._transferred_spec_ids.clear()
            self._cleared_spec_ids.clear()
            self._program_set_records.clear()
            self.key_cache = ()
            self.value_cache = ()
            self.recurrent_state = ()
            self.conv_history = ()
            self._transaction_full = ()
            self._transaction_linear = ()
            self._parameter_buffers.clear()
            self._constant_buffers.clear()
            self._cuda_tensors.clear()
            self._token_buffer = None
            self._position_buffer = None
            runtime = self.runtime
            self.backend = None
            self._torch = None
        else:
            runtime = self.runtime
        if self._owns_runtime:
            clearer = getattr(runtime, "clear", None)
            if callable(clearer):
                try:
                    clearer()
                except Exception as error:  # noqa: BLE001 - report after executable cleanup
                    if first_error is None:
                        first_error = error
        if self.device == "gpu":
            self.runtime = None
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        self._check_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


__all__ = ["Qwen35Runner"]
