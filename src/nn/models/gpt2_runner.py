"""Reusable CPU/C and GPU/Triton execution runner for the GPT-2 graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from numbers import Integral
from typing import Any, Self, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from execution import InputBindingMode, prepare_program_set
from observability import progress, stage
from schedule import KernelLimits

from .._validation import _validate_positive_int
from ..layers import LayerNorm, Linear
from ._runner_core import (
    GraphExecutable,
    GraphProfile,
    ProfiledStep,
    _build_graph_spec,
    _clear_unprepared,
    _constant_bindings,
    _cuda_tensor,
    _GraphSpec,  # noqa: F401 - preserve the legacy module path
    _node_name,  # noqa: F401 - preserve the legacy module path
    _ordered_stable_bindings,
    _owned_stream_scope,
    _parameter_array,
    _prepare_graph_with_backend,
    _replace_parameter_inputs,
    _sample_validated_logits,
    _torch_dtype_for_engine,
    _validate_sampling_options,
    _validate_token_callback,
    _validated_logits,
    sample_logits,
)
from ._runner_core import _adapt_cuda_tensor as _adapt_cuda_tensor_core
from ._runner_core import _gpu_constant_bindings as _gpu_constant_bindings_core
from ._runner_core import _gpu_parameter_bindings as _gpu_parameter_bindings_core
from ._runner_core import _own_cuda_array as _own_cuda_array_core
from .gpt2 import GPT, Block, _model_dtype
from .gpt2_loader import load_gpt2_pretrained


class GPT2Runner:
    """Compile and execute reusable GPT-2 embedding, block, and head graphs."""

    device: DeviceLike

    def __init__(
        self,
        model: GPT,
        *,
        max_complexity: int = 100,
        replay: str = "auto",
        device: DeviceLike = "cpu",
        backend: object | None = None,
        runtime: object | None = None,
        triton_options: object | None = None,
    ) -> None:
        if not isinstance(model, GPT):
            raise TypeError("model must be a GPT or GPT2LMHeadModel")
        if not isinstance(device, str) or device not in {"cpu", "gpu"}:
            raise ValueError("device must be exactly 'cpu' or 'gpu'")
        if model.device != device:
            raise ValueError(
                f"model device {model.device!r} does not match runner device {device!r}"
            )
        if replay not in {"auto", "off", "required"}:
            raise ValueError("replay must be 'auto', 'off', or 'required'")
        max_complexity = _validate_positive_int("max_complexity", max_complexity)
        self.model = model
        self.config = model.config
        self.dtype = _model_dtype(model.dtype)
        self.max_complexity = max_complexity
        self.replay = replay
        self.device = cast(DeviceLike, device)
        self.runtime = runtime
        self.backend = backend
        self._owns_runtime = False
        self._torch = None
        self.embed_executable: GraphExecutable | None = None
        self.block_executables: tuple[GraphExecutable, ...] | None = None
        self.head_executable: GraphExecutable | None = None
        self._block_parameter_names: tuple[str, ...] = ()
        self._block_parameter_nodes: tuple[Tensor, ...] = ()
        self._block_cache_nodes: tuple[object, ...] = ()
        self._layer_parameters: tuple[dict[str, np.ndarray], ...] = ()
        self._layer_parameter_bindings: tuple[dict[str, object], ...] = ()
        self._parameter_buffers: dict[str, object] = {}
        self._constant_buffers: list[object] = []
        self._cuda_tensors: list[object] = []
        self._token_buffer: object | None = None
        self._position_buffer: object | None = None
        self._transaction_rows: tuple[tuple[object, object], ...] = ()
        self._closed = False
        self._position = 0
        head_dim = self.config.embd_size // self.config.num_heads
        cache_shape = (1, self.config.num_heads, self.config.context_length, head_dim)
        if device == "gpu":
            self.key_cache = ()
            self.value_cache = ()
        else:
            self.key_cache = tuple(
                np.zeros(cache_shape, dtype=self.dtype)
                for _ in range(self.config.num_layers)
            )
            self.value_cache = tuple(np.zeros_like(cache) for cache in self.key_cache)

        built: list[GraphExecutable] = []
        try:
            if self.device == "cpu" and (self.backend is None or self.runtime is None):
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
                        COptions(clang_path=clang, fast_math=True, replay=replay)
                    )
                if self.runtime is None:
                    self.runtime = CExecutionRuntime()
            elif self.device == "gpu":
                from backends.triton import TritonBackend, TritonOptions
                from backends.triton.runtime import TorchCudaExecutionRuntime

                if self.backend is None:
                    options: Any = triton_options
                    if options is None:
                        options = TritonOptions(replay=replay)
                    elif type(options) is not TritonOptions:
                        raise TypeError("triton_options must be a TritonOptions instance")
                    elif replay != "auto" and options.replay != replay:
                        options = replace(options, replay=replay)
                    self.backend = TritonBackend(cast(Any, options))
                    self.replay = getattr(self.backend.options, "replay", replay)
                elif triton_options is not None:
                    raise ValueError("triton_options cannot be used with a custom backend")
                if self.runtime is None:
                    backend_options = getattr(self.backend, "options", None)
                    error_checks = getattr(backend_options, "error_checks", True)
                    self.runtime = TorchCudaExecutionRuntime(error_checks=error_checks)
                    self._owns_runtime = True
                self._torch = getattr(self.runtime, "_torch", None)
                self._validate_backend_runtime()
                self._initialize_gpu_storage(cache_shape)

            self._validate_backend_runtime()
            with stage("gpt2.runner.compile", graphs=3):
                self._compile_graphs(built)
        except Exception:
            for executable in reversed(built):
                with suppress(Exception):
                    executable.close()
            if self._owns_runtime and self.runtime is not None:
                with suppress(Exception):
                    clearer = getattr(self.runtime, "clear", None)
                    if callable(clearer):
                        clearer()
            self._closed = True
            raise

    def _validate_backend_runtime(self) -> None:
        backend_device = getattr(self.backend, "device", None)
        if backend_device is not None and backend_device != self.device:
            raise ValueError(
                f"backend device {backend_device!r} does not match runner device {self.device!r}"
            )
        selected_device = getattr(self.runtime, "selected_device", None)
        if selected_device != self.device:
            raise ValueError(
                f"runtime selected device {selected_device!r} does not match runner device "
                f"{self.device!r}"
            )

    def _adapt_cuda_tensor(self, tensor: object, *, writable: bool = True) -> object:
        return _adapt_cuda_tensor_core(
            self.runtime, self._cuda_tensors, tensor, writable=writable
        )

    def _initialize_gpu_storage(self, cache_shape: tuple[int, ...]) -> None:
        torch = self._torch
        if torch is None:
            raise TypeError("GPU runtime must expose its Torch module")
        dtype = _torch_dtype_for_engine(self.dtype, torch)
        with _owned_stream_scope(self.runtime):
            token_tensor = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
            position_tensor = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
            self._token_buffer = self._adapt_cuda_tensor(token_tensor)
            self._position_buffer = self._adapt_cuda_tensor(position_tensor)
            self.key_cache = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(cache_shape, dtype=dtype, device="cuda:0")
                )
                for _ in range(self.config.num_layers)
            )
            self.value_cache = tuple(
                self._adapt_cuda_tensor(
                    torch.zeros(cache_shape, dtype=dtype, device="cuda:0")
                )
                for _ in range(self.config.num_layers)
            )
            row_shape = (1, self.config.num_heads, 1, cache_shape[-1])
            self._transaction_rows = tuple(
                (
                    self._adapt_cuda_tensor(torch.zeros(row_shape, dtype=dtype, device="cuda:0")),
                    self._adapt_cuda_tensor(torch.zeros(row_shape, dtype=dtype, device="cuda:0")),
                )
                for _ in range(self.config.num_layers)
            )

    def _own_cuda_array(self, value: np.ndarray, *, writable: bool = False) -> object:
        torch = self._torch
        if torch is None:
            raise TypeError("GPU runtime must expose its Torch module")
        return _own_cuda_array_core(
            self.runtime,
            torch,
            self._cuda_tensors,
            value,
            writable=writable,
        )

    def _gpu_constant_bindings(
        self, values: tuple[np.ndarray, ...]
    ) -> tuple[object, ...]:
        return _gpu_constant_bindings_core(
            self.runtime,
            self._torch,
            self._cuda_tensors,
            self._constant_buffers,
            values,
        )

    def _gpu_parameter_bindings(self) -> None:
        self._layer_parameter_bindings = _gpu_parameter_bindings_core(
            self.runtime,
            self._torch,
            self._cuda_tensors,
            self._parameter_arrays,
            self._parameter_buffers,
            self._layer_parameters,
            layer_prefix="transformer.h",
        )

    @classmethod
    def from_pretrained(cls, checkpoint_or_model_id: str, **kwargs: Any) -> GPT2Runner:
        model_kwargs = {key: kwargs.pop(key) for key in ("dtype", "device") if key in kwargs}
        model = load_gpt2_pretrained(checkpoint_or_model_id, **model_kwargs)
        if "device" in model_kwargs:
            kwargs["device"] = model_kwargs["device"]
        return cls(model, **kwargs)

    @property
    def position(self) -> int:
        return self._position

    @property
    def block_parameter_names(self) -> tuple[str, ...]:
        return self._block_parameter_names

    def _block_executable_for_layer(self, layer: int) -> GraphExecutable:
        executables = self.block_executables
        if not executables:
            raise RuntimeError("GPT-2 block executables are not prepared")
        index = layer if getattr(self, "device", "cpu") == "gpu" else layer % len(executables)
        return executables[index]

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

    @property
    def diagnostics(self) -> dict[str, object]:
        """Small immutable-at-call-time snapshot for runner evidence."""

        def snapshot(executable: GraphExecutable) -> dict[str, object]:
            replay = executable.executable
            resource = getattr(replay, "_replay_resource", None)
            staging = getattr(resource, "input_staging", ()) if resource is not None else ()
            input_bytes = tuple(
                int(
                    np.prod(
                        tuple(schedule_buffer.node.spec.shape),
                        dtype=np.int64,
                    )
                    * np.dtype(schedule_buffer.node.spec.dtype).itemsize
                )
                for ref in executable.plan.inputs
                for schedule_buffer in (
                    executable.schedule.buffers[ref.logical_buffer_id],
                )
            )
            modes = executable.plan.input_binding_modes
            staged_count = sum(mode is InputBindingMode.STAGED for mode in modes)
            stable_count = sum(mode is InputBindingMode.STABLE for mode in modes)
            staged_bytes = sum(
                nbytes for nbytes, mode in zip(input_bytes, modes, strict=True)
                if mode is InputBindingMode.STAGED
            )
            stable_bytes = sum(
                nbytes for nbytes, mode in zip(input_bytes, modes, strict=True)
                if mode is InputBindingMode.STABLE
            )
            binding = getattr(resource, "binding_diagnostics", None)
            if isinstance(binding, dict):
                staged_count = int(binding.get("staged_input_count", staged_count))
                staged_bytes = int(binding.get("staged_input_bytes", staged_bytes))
                stable_count = int(binding.get("stable_input_count", stable_count))
                stable_bytes = int(binding.get("stable_input_bytes", stable_bytes))
            replay_staging_bytes = (
                int(resource.replay_staging_bytes)
                if resource is not None and hasattr(resource, "replay_staging_bytes")
                else sum(int(getattr(item, "nbytes", 0)) for item in staging)
                if resource is not None
                else 0
            )
            resources = tuple(
                getattr(bundle, "resource", None) for bundle in executable.compiled
            )
            reduction_count = 0
            vector_reduction_count = 0
            for index, item in enumerate(resources):
                kernel = (
                    executable.schedule.kernels[index]
                    if index < len(executable.schedule.kernels)
                    else None
                )
                kernel_text = "" if kernel is None else str(kernel).lower()
                if ":reduce" in kernel_text or "reduce:" in kernel_text:
                    reduction_count += 1
                    source = str(getattr(item, "source", ""))
                    if "tl.arange" in source:
                        vector_reduction_count += 1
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
                "generated_kernel_count": len(resources),
                "reduction_kernel_count": reduction_count,
                "vector_reduction_kernel_count": vector_reduction_count,
                "dot_selected": tuple(bool(getattr(item, "dot_selected", False)) for item in resources),
                "dot_reasons": tuple(str(getattr(item, "dot_reason", "")) for item in resources),
                "kernel_diagnostics": tuple(str(getattr(item, "diagnostics", "")) for item in resources),
                "configs": tuple(
                    {
                        "kwargs": tuple(getattr(item, "config_kwargs", ())),
                        "num_warps": int(getattr(item, "num_warps", 0)),
                        "num_stages": int(getattr(item, "num_stages", 0)),
                        "num_ctas": int(getattr(item, "num_ctas", 0)),
                    }
                    for item in resources
                ),
            }

        graphs: dict[str, object] = {}
        embed = snapshot(self.embed_executable) if self.embed_executable is not None else None
        head = snapshot(self.head_executable) if self.head_executable is not None else None
        block_entries = tuple(snapshot(executable) for executable in (self.block_executables or ()))
        if block_entries and getattr(self, "device", "cpu") == "gpu":
            block_counts = tuple(1 for _ in block_entries)
            invoked_blocks = block_entries[: self.config.num_layers]
        else:
            block_counts = tuple(
                sum(layer % len(block_entries) == index for layer in range(self.config.num_layers))
                for index in range(len(block_entries))
            ) if block_entries else ()
            invoked_blocks = (
                tuple(
                    block_entries[layer % len(block_entries)]
                    for layer in range(self.config.num_layers)
                )
                if block_entries
                else ()
            )
        block_staging_per_step = sum(
            int(entry["replay_staging_bytes"])
            for entry in invoked_blocks
        ) if block_entries else 0
        if embed is not None:
            embed["executions_per_step"] = 1
            embed["replay_staging_bytes_per_step"] = int(embed["replay_staging_bytes"])
            graphs["embed"] = embed
        if block_entries:
            # Keep the original ``block`` entry as a compatibility view of the
            # first executable, while retaining every executable-local replay
            # resource/reason/enabled state below it.
            block = dict(block_entries[0])
            block["executions_per_step"] = self.config.num_layers
            block["replay_staging_bytes_per_step"] = block_staging_per_step
            block_details = tuple(
                {
                    **entry,
                    "execution_index": index,
                    "executions_per_step": block_counts[index],
                    "replay_staging_bytes_per_step": int(entry["replay_staging_bytes"])
                    * block_counts[index],
                }
                for index, (entry, _count) in enumerate(zip(block_entries, block_counts, strict=True))
            )
            block["executables"] = block_details
            graphs["block"] = block
        else:
            block_details = ()
        if head is not None:
            head["executions_per_step"] = 1
            head["replay_staging_bytes_per_step"] = int(head["replay_staging_bytes"])
            graphs["head"] = head
        replay_staging_bytes_per_step = (
            (int(embed["replay_staging_bytes"]) if embed is not None else 0)
            + block_staging_per_step
            + (int(head["replay_staging_bytes"]) if head is not None else 0)
        )
        replay_enabled_for_step = bool(
            embed is not None
            and head is not None
            and invoked_blocks
            and all(bool(entry["replay_enabled"]) for entry in (embed, *invoked_blocks, head))
        )
        return {
            "device": getattr(self, "device", "cpu"),
            "backend": getattr(self.backend, "backend_name", type(self.backend).__name__),
            "runtime": type(self.runtime).__name__,
            "graphs": graphs,
            "replay_staging_bytes_per_step": replay_staging_bytes_per_step,
            "block_executables": block_details,
            "block_executions_per_step": block_counts,
            "block_executable_count": len(block_entries),
            "block_program_set_shared": bool(
                block_entries
                and len({id(executable.program_set) for executable in (self.block_executables or ())})
                == 1
            ),
            "replay_enabled_for_step": replay_enabled_for_step,
        }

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
        token_ids = Tensor.input("token_ids", (1,), dtype=np.int64, device=self.device)
        position = Tensor.input("position", (1,), dtype=np.int64, device=self.device)
        wte = Tensor.input(
            "transformer.wte.weight", (config.vocab_size, config.embd_size),
            dtype=dtype, device=self.device,
        )
        wpe = Tensor.input(
            "transformer.wpe.weight", (config.context_length, config.embd_size),
            dtype=dtype, device=self.device,
        )
        embed_spec = _build_graph_spec(
            (wte.embedding(token_ids) + wpe.embedding(position),),
            backend=self.backend,
            name="embed",
            stable_input_nodes=(wte.node, wpe.node) if self.device == "gpu" else (),
        )

        template = Block(config, dtype=dtype, device=self.device)
        template_parameters = tuple(template.named_parameters())
        template_shapes = {name: parameter.shape for name, parameter in template_parameters}
        self._block_parameter_names = _replace_parameter_inputs(template, dtype, self.device)
        self._block_parameter_nodes = tuple(
            parameter for _, parameter in template.named_parameters()
        )
        hidden = Tensor.input("hidden", (1, config.embd_size), dtype=dtype, device=self.device)
        key_cache = Tensor.input(
            "key_cache",
            (1, config.num_heads, config.context_length, config.embd_size // config.num_heads),
            dtype=dtype, device=self.device,
        )
        value_cache = Tensor.input(
            "value_cache",
            (1, config.num_heads, config.context_length, config.embd_size // config.num_heads),
            dtype=dtype, device=self.device,
        )
        if position.device != self.device:
            raise ValueError("GPT-2 runner position input has the wrong device")
        block_hidden, block_key, block_value = template.forward_step(
            hidden, position, key_cache, value_cache
        )
        self._block_cache_nodes = (key_cache.node, value_cache.node)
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
        try:
            block_spec = _build_graph_spec(
                (block_hidden, block_key, block_value),
                backend=self.backend,
                limits=KernelLimits(max_complexity=self.max_complexity),
                name="block",
                stable_input_nodes=(
                    tuple(parameter.node for parameter in self._block_parameter_nodes)
                    + self._block_cache_nodes
                    if self.device == "gpu"
                    else ()
                ),
            )
        except Exception:
            _clear_unprepared(self.backend, embed_spec.compiled)
            raise

        head_hidden = Tensor.input("hidden", (1, config.embd_size), dtype=dtype, device=self.device)
        ln_weight = Tensor.input("transformer.ln_f.weight", (config.embd_size,), dtype=dtype, device=self.device)
        ln_bias = Tensor.input("transformer.ln_f.bias", (config.embd_size,), dtype=dtype, device=self.device)
        lm_head_weight = Tensor.input(
            "lm_head.weight", (config.vocab_size, config.embd_size), dtype=dtype,
            device=self.device,
        )
        norm = LayerNorm(config.embd_size, dtype=dtype, device=self.device)
        norm.weight = ln_weight
        norm.bias = ln_bias
        projection = Linear(
            config.embd_size, config.vocab_size, bias=False, dtype=dtype, device=self.device
        )
        projection.weight = lm_head_weight
        try:
            head_spec = _build_graph_spec(
                (projection(norm(head_hidden)),),
                backend=self.backend,
                name="head",
                stable_input_nodes=(
                    (ln_weight.node, ln_bias.node, lm_head_weight.node)
                    if self.device == "gpu"
                    else ()
                ),
            )
        except Exception:
            _clear_unprepared(self.backend, embed_spec.compiled)
            _clear_unprepared(self.backend, block_spec.compiled)
            raise

        # Validate every host parameter before the first preparation, then make
        # one long-lived device copy for each unique ndarray identity.
        try:
            if getattr(self, "device", "cpu") == "gpu":
                self._gpu_parameter_bindings()
            else:
                self._layer_parameter_bindings = cast(
                    tuple[dict[str, object], ...], self._layer_parameters
                )
            raw_constants = {
                "embed": _constant_bindings(embed_spec.schedule, embed_spec.plan),
                "block": _constant_bindings(block_spec.schedule, block_spec.plan),
                "head": _constant_bindings(head_spec.schedule, head_spec.plan),
            }
        except Exception:
            for spec in (embed_spec, block_spec, head_spec):
                _clear_unprepared(self.backend, spec.compiled)
            raise
        try:
            if getattr(self, "device", "cpu") == "gpu":
                graph_constants = {
                    name: self._gpu_constant_bindings(values)
                    for name, values in raw_constants.items()
                }
            else:
                graph_constants = raw_constants
        except Exception:
            for spec in (embed_spec, block_spec, head_spec):
                _clear_unprepared(self.backend, spec.compiled)
            raise

        prepared_specs: set[int] = set()
        try:
            embed_stable_inputs = (
                _ordered_stable_bindings(
                    embed_spec,
                    (
                        (wte.node, self._parameter_buffers["wte"]),
                        (wpe.node, self._parameter_buffers["wpe"]),
                    ),
                )
                if self.device == "gpu"
                else ()
            )
            # ``prepare`` takes ownership of compiled resources before it
            # attempts bound replay; its rollback handles failures from this
            # point onward.
            prepared_specs.add(id(embed_spec))
            self.embed_executable = _prepare_graph_with_backend(
                embed_spec, runtime=self.runtime, backend=self.backend,
                constants=graph_constants["embed"],
                stable_inputs=embed_stable_inputs,
            )
            built.append(self.embed_executable)

            prepared_specs.add(id(block_spec))
            program_set = prepare_program_set(
                block_spec.plan,
                schedule=block_spec.schedule,
                memory_plan=block_spec.memory_plan,
                compiled=block_spec.compiled,
                backend=self.backend,
            )
            # The shared set now owns the block compiled resources, including
            # any shared replay resource.  Do not let outer rollback clear
            # them a second time if a layer-local preparation fails.
            block_executables: list[GraphExecutable] = []
            try:
                executable_count = (
                    self.config.num_layers if self.device == "gpu" else 2
                )
                for layer in range(executable_count):
                    layer_bindings = self._layer_parameter_bindings[layer]
                    block_stable_inputs = (
                        _ordered_stable_bindings(
                            block_spec,
                            tuple(
                                (parameter.node, layer_bindings[name])
                                for name, parameter in zip(
                                    self._block_parameter_names,
                                    self._block_parameter_nodes,
                                    strict=True,
                                )
                            )
                            + (
                                (self._block_cache_nodes[0], self.key_cache[layer]),
                                (self._block_cache_nodes[1], self.value_cache[layer]),
                            ),
                        )
                        if self.device == "gpu"
                        else ()
                    )
                    block_executables.append(
                        GraphExecutable.from_prepared(
                            schedule=block_spec.schedule,
                            plan=block_spec.plan,
                            memory_plan=block_spec.memory_plan,
                            runtime=self.runtime,
                            program_set=program_set,
                            constants=graph_constants["block"],
                            stable_inputs=block_stable_inputs,
                            compiled=block_spec.compiled,
                        )
                    )
                program_set.close()
            except Exception:
                for executable in reversed(block_executables):
                    with suppress(Exception):
                        executable.close()
                with suppress(Exception):
                    program_set.close()
                raise
            self.block_executables = tuple(block_executables)
            built.extend(block_executables)

            head_stable_inputs = (
                _ordered_stable_bindings(
                    head_spec,
                    (
                        (ln_weight.node, self._parameter_buffers["ln_f.weight"]),
                        (ln_bias.node, self._parameter_buffers["ln_f.bias"]),
                        (lm_head_weight.node, self._parameter_buffers["lm_head"]),
                    ),
                )
                if self.device == "gpu"
                else ()
            )
            prepared_specs.add(id(head_spec))
            self.head_executable = _prepare_graph_with_backend(
                head_spec, runtime=self.runtime, backend=self.backend,
                constants=graph_constants["head"],
                stable_inputs=head_stable_inputs,
            )
            built.append(self.head_executable)
        except Exception:
            for spec in (embed_spec, block_spec, head_spec):
                if id(spec) not in prepared_specs:
                    _clear_unprepared(self.backend, spec.compiled)
            raise


    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("GPT-2 runner has been closed")

    def reset(self) -> None:
        self._check_open()
        if getattr(self, "device", "cpu") == "gpu":
            with _owned_stream_scope(self.runtime):
                for cache in (*self.key_cache, *self.value_cache):
                    _cuda_tensor(cache, "cache").zero_()
                _cuda_tensor(cast(object, self._token_buffer), "token").zero_()
                _cuda_tensor(cast(object, self._position_buffer), "position").zero_()
            self._position = 0
            return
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

    def profile_step(self, token_id: int | np.ndarray) -> ProfiledStep:
        """Profile one ordinary token step without changing generation state semantics.

        Each graph uses :meth:`Executable.run_profiled`, so replay is bypassed
        while cache writes remain transactional.
        """
        self._check_open()
        token = np.asarray(token_id)
        if token.shape == ():
            token = token.reshape(1)
        values = self._preflight_tokens(token)
        return self._profile_step_validated(int(values[0]))

    def _profile_step_validated(self, token: int) -> ProfiledStep:
        if getattr(self, "device", "cpu") == "gpu":
            return self._profile_step_gpu(token)
        if self._position >= self.config.context_length:
            raise ValueError("GPT-2 context length is exhausted")
        assert self.embed_executable is not None
        assert self.block_executables is not None
        assert self.head_executable is not None
        token_array = np.asarray([token], dtype=np.int64)
        position = np.asarray([self._position], dtype=np.int64)
        profiles: list[GraphProfile] = []
        embed_outputs, profile = self.embed_executable.run_profiled(
            {
                "token_ids": token_array,
                "position": position,
                "transformer.wte.weight": self._parameter_arrays["wte"],
                "transformer.wpe.weight": self._parameter_arrays["wpe"],
            }
        )
        profiles.append(GraphProfile("embed", profile))
        hidden = embed_outputs[0]
        expected_row_shape = (
            1, self.config.num_heads, 1, self.config.embd_size // self.config.num_heads
        )
        new_rows: list[tuple[np.ndarray, np.ndarray]] = []
        for layer, parameters in enumerate(self._layer_parameters):
            outputs, profile = self._block_executable_for_layer(layer).run_profiled(
                {
                    "hidden": hidden,
                    "position": position,
                    "key_cache": self.key_cache[layer],
                    "value_cache": self.value_cache[layer],
                    **parameters,
                }
            )
            profiles.append(GraphProfile(f"block_{layer}", profile))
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
        logits_output, profile = self.head_executable.run_profiled(
            {
                "hidden": hidden,
                "transformer.ln_f.weight": self._parameter_arrays["ln_f.weight"],
                "transformer.ln_f.bias": self._parameter_arrays["ln_f.bias"],
                "lm_head.weight": self._parameter_arrays["lm_head"],
            }
        )
        profiles.append(GraphProfile("head", profile))
        logits_array = np.asarray(logits_output[0])
        if logits_array.shape != (1, self.config.vocab_size):
            raise ValueError("GPT-2 head returned logits with the wrong shape")
        logits = np.array(logits_array, dtype=self.dtype, copy=True, order="C")
        for cache, (key, _value) in zip(self.key_cache, new_rows, strict=True):
            cache[:, :, self._position : self._position + 1, :] = key
        for cache, (_key, value) in zip(self.value_cache, new_rows, strict=True):
            cache[:, :, self._position : self._position + 1, :] = value
        self._position += 1
        return ProfiledStep(logits, tuple(profiles))

    def _profile_step_gpu(self, token: int) -> ProfiledStep:
        if self._position >= self.config.context_length:
            raise ValueError("GPT-2 context length is exhausted")
        assert self.embed_executable is not None
        assert self.block_executables is not None
        assert self.head_executable is not None
        assert self._token_buffer is not None and self._position_buffer is not None
        profiles: list[GraphProfile] = []
        with _owned_stream_scope(self.runtime):
            _cuda_tensor(self._token_buffer, "token").fill_(int(token))
            _cuda_tensor(self._position_buffer, "position").fill_(int(self._position))

        embed_outputs, profile = self.embed_executable.run_profiled(
            {
                "token_ids": self._token_buffer,
                "position": self._position_buffer,
                "transformer.wte.weight": self._parameter_buffers["wte"],
                "transformer.wpe.weight": self._parameter_buffers["wpe"],
            }
        )
        profiles.append(GraphProfile("embed", profile))
        hidden = embed_outputs[0]
        expected_row_shape = (
            1, self.config.num_heads, 1, self.config.embd_size // self.config.num_heads
        )
        for layer, parameters in enumerate(self._layer_parameter_bindings):
            outputs, profile = self._block_executable_for_layer(layer).run_profiled(
                {
                    "hidden": hidden,
                    "position": self._position_buffer,
                    "key_cache": self.key_cache[layer],
                    "value_cache": self.value_cache[layer],
                    **parameters,
                }
            )
            profiles.append(GraphProfile(f"block_{layer}", profile))
            hidden = outputs[0]
            key_row, value_row = outputs[1], outputs[2]
            if (
                key_row.shape != expected_row_shape
                or value_row.shape != expected_row_shape
                or key_row.dtype != self.dtype
                or value_row.dtype != self.dtype
                or key_row.device != "gpu"
                or value_row.device != "gpu"
            ):
                raise ValueError(f"block {layer} returned a K/V row with the wrong shape")
            row_key, row_value = self._transaction_rows[layer]
            with _owned_stream_scope(self.runtime):
                _cuda_tensor(row_key, "transaction key").copy_(
                    _cuda_tensor(key_row, "key row"), non_blocking=True
                )
                _cuda_tensor(row_value, "transaction value").copy_(
                    _cuda_tensor(value_row, "value row"), non_blocking=True
                )

        logits_buffer, profile = self.head_executable.run_profiled(
            {
                "hidden": hidden,
                "transformer.ln_f.weight": self._parameter_buffers["ln_f.weight"],
                "transformer.ln_f.bias": self._parameter_buffers["ln_f.bias"],
                "lm_head.weight": self._parameter_buffers["lm_head"],
            }
        )
        profiles.append(GraphProfile("head", profile))
        output = logits_buffer[0]
        if (
            output.shape != (1, self.config.vocab_size)
            or output.dtype != self.dtype
            or output.device != "gpu"
        ):
            raise ValueError("GPT-2 head returned logits with the wrong shape")
        with _owned_stream_scope(self.runtime):
            for index, (cache, row_value) in enumerate(
                zip(self.key_cache, self._transaction_rows, strict=True)
            ):
                _cuda_tensor(cache, "key cache")[:, :, self._position : self._position + 1, :].copy_(
                    _cuda_tensor(row_value[0], "transaction key"), non_blocking=True
                )
                _cuda_tensor(self.value_cache[index], "value cache")[:, :, self._position : self._position + 1, :].copy_(
                    _cuda_tensor(row_value[1], "transaction value"), non_blocking=True
                )
        synchronize = getattr(self.runtime, "synchronize", None)
        if callable(synchronize):
            synchronize()
        logits_tensor = _cuda_tensor(output, "logits")
        detached = logits_tensor.detach() if callable(getattr(logits_tensor, "detach", None)) else logits_tensor
        logits = np.array(detached.cpu().numpy(), dtype=self.dtype, copy=True, order="C")
        self._position += 1
        return ProfiledStep(logits, tuple(profiles))

    def _step_gpu(self, token: int) -> np.ndarray:
        if self._position >= self.config.context_length:
            raise ValueError("GPT-2 context length is exhausted")
        assert self.embed_executable is not None
        assert self.block_executables is not None
        assert self.head_executable is not None
        assert self._token_buffer is not None and self._position_buffer is not None
        with _owned_stream_scope(self.runtime):
            _cuda_tensor(self._token_buffer, "token").fill_(int(token))
            _cuda_tensor(self._position_buffer, "position").fill_(int(self._position))

        hidden = self.embed_executable.run(
            {
                "token_ids": self._token_buffer,
                "position": self._position_buffer,
                "transformer.wte.weight": self._parameter_buffers["wte"],
                "transformer.wpe.weight": self._parameter_buffers["wpe"],
            }
        )[0]
        expected_row_shape = (
            1, self.config.num_heads, 1, self.config.embd_size // self.config.num_heads
        )
        for layer, parameters in enumerate(self._layer_parameter_bindings):
            bindings: dict[str, object] = {
                "hidden": hidden,
                "position": self._position_buffer,
                "key_cache": self.key_cache[layer],
                "value_cache": self.value_cache[layer],
            }
            bindings.update(parameters)
            outputs = self._block_executable_for_layer(layer).run(bindings)
            hidden = outputs[0]
            key_row, value_row = outputs[1], outputs[2]
            if not hasattr(key_row, "shape") or not hasattr(value_row, "shape"):
                raise TypeError("GPU block outputs must be TorchCudaBuffer adapters")
            if (
                key_row.shape != expected_row_shape
                or value_row.shape != expected_row_shape
                or key_row.dtype != self.dtype
                or value_row.dtype != self.dtype
                or key_row.device != "gpu"
                or value_row.device != "gpu"
            ):
                raise ValueError(f"block {layer} returned a K/V row with the wrong shape")
            row_key, row_value = self._transaction_rows[layer]
            with _owned_stream_scope(self.runtime):
                _cuda_tensor(row_key, "transaction key").copy_(
                    _cuda_tensor(key_row, "key row"), non_blocking=True
                )
                _cuda_tensor(row_value, "transaction value").copy_(
                    _cuda_tensor(value_row, "value row"), non_blocking=True
                )

        logits_buffer = self.head_executable.run(
            {
                "hidden": hidden,
                "transformer.ln_f.weight": self._parameter_buffers["ln_f.weight"],
                "transformer.ln_f.bias": self._parameter_buffers["ln_f.bias"],
                "lm_head.weight": self._parameter_buffers["lm_head"],
            }
        )[0]
        if (
            getattr(logits_buffer, "shape", None) != (1, self.config.vocab_size)
            or getattr(logits_buffer, "dtype", None) != self.dtype
            or getattr(logits_buffer, "device", None) != "gpu"
        ):
            raise ValueError("GPT-2 head returned logits with the wrong shape")

        # Commit only after the head has succeeded.  All copies remain on the
        # runtime's stream; the only host transfer in a GPU step is logits.
        with _owned_stream_scope(self.runtime):
            for index, (cache, row_value) in enumerate(
                zip(self.key_cache, self._transaction_rows, strict=True)
            ):
                _cuda_tensor(cache, "key cache")[:, :, self._position : self._position + 1, :].copy_(
                    _cuda_tensor(row_value[0], "transaction key"), non_blocking=True
                )
                _cuda_tensor(self.value_cache[index], "value cache")[:, :, self._position : self._position + 1, :].copy_(
                    _cuda_tensor(row_value[1], "transaction value"), non_blocking=True
                )
        synchronize = getattr(self.runtime, "synchronize", None)
        if callable(synchronize):
            synchronize()
        logits_tensor = _cuda_tensor(logits_buffer, "logits")
        detached = logits_tensor.detach() if callable(getattr(logits_tensor, "detach", None)) else logits_tensor
        host = detached.cpu().numpy()
        logits = np.array(host, dtype=self.dtype, copy=True, order="C")
        self._position += 1
        return logits

    def _step_validated(self, token: int) -> np.ndarray:
        """Execute one token already covered by a complete preflight."""
        if getattr(self, "device", "cpu") == "gpu":
            return self._step_gpu(token)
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
            outputs = self._block_executable_for_layer(layer).run(bindings)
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
        on_token: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        on_token = _validate_token_callback(on_token)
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
            if on_token is not None:
                on_token(token)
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
        on_token: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        with stage("gpt2.generation", max_new_tokens=max_new_tokens):
            return self._generate(
                token_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                rng=rng,
                on_token=on_token,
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
        if getattr(self, "device", "cpu") == "gpu":
            # Executables own arenas and replay first.  Only then release the
            # runner's long-lived CUDA bindings and its owned stream.
            self._constant_buffers.clear()
            self._parameter_buffers.clear()
            self._layer_parameter_bindings = ()
            self._transaction_rows = ()
            self._token_buffer = None
            self._position_buffer = None
            self._cuda_tensors.clear()
            if self._owns_runtime and self.runtime is not None:
                try:
                    clearer = getattr(self.runtime, "clear", None)
                    if callable(clearer):
                        clearer()
                except Exception as error:  # noqa: BLE001 - finish all cleanup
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


__all__ = [
    "GPT2Runner",
    "GraphExecutable",
    "GraphProfile",
    "ProfiledStep",
    "sample_logits",
]
