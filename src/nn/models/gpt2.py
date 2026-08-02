"""A backend-independent, one-token GPT-2 inference graph.

The graph deliberately has no runtime or scheduler ownership.  A caller builds
one ``forward_step`` graph and can compile/reuse it with fixed-shape token and
cache inputs.  Cache tensors are immutable inputs to the graph; the returned
key/value rows are the only cache update information produced by the model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from backends.backend import DeviceLike
from core import Tensor
from core.tensor import where

from ..containers import ModuleList
from ..core import Module
from ..layers import Embedding, LayerNorm, Linear

type KV = tuple[Tensor, Tensor]
type KVCache = tuple[KV, ...]
type ForwardStepOutput = tuple[Tensor, KVCache]


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _model_dtype(dtype: Any) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("GPT-2 model dtype must be np.float16 or np.float32")
    return result


def _validate_device(device: DeviceLike) -> DeviceLike:
    if not isinstance(device, str) or device not in {"cpu", "gpu"}:
        raise ValueError("device must be one of {'cpu', 'gpu'}")
    return cast(DeviceLike, device)


@dataclass
class GPTConfig:
    """The GPT-2 settings needed to build an inference graph.

    ``block_size`` is a public alias for ``context_length``.  A forward step
    has one shared position for the complete batch; ragged batch positions are
    intentionally unsupported.
    """

    context_length: int = 1024
    vocab_size: int = 50257
    num_layers: int = 12
    embd_size: int = 768
    num_heads: int = 12
    block_size: int | None = None

    def __post_init__(self) -> None:
        if self.block_size is not None:
            _positive_int("block_size", self.block_size)
            if self.context_length != 1024 and self.context_length != self.block_size:
                raise ValueError("context_length and block_size must agree")
            self.context_length = self.block_size
        self.context_length = _positive_int("context_length/block_size", self.context_length)
        self.block_size = self.context_length
        self.vocab_size = _positive_int("vocab_size", self.vocab_size)
        self.num_layers = _positive_int("num_layers", self.num_layers)
        self.embd_size = _positive_int("embd_size", self.embd_size)
        self.num_heads = _positive_int("num_heads", self.num_heads)
        if self.embd_size % self.num_heads:
            raise ValueError("embd_size must be divisible by num_heads")

    @classmethod
    def from_hf_config(cls, config: dict[str, Any]) -> GPTConfig:
        """Translate a Hugging Face GPT-2 config dictionary.

        Both GPT-2's abbreviated names and this module's canonical names are
        accepted.  Unrelated Hugging Face fields are ignored.
        """
        if not isinstance(config, dict):
            raise TypeError("HF GPT-2 config must be a dictionary")

        def value(*names: str, default: Any) -> Any:
            for name in names:
                if name in config and config[name] is not None:
                    return config[name]
            return default

        return cls(
            context_length=int(value("context_length", "block_size", "n_ctx", "n_positions", default=1024)),
            vocab_size=int(value("vocab_size", default=50257)),
            num_layers=int(value("num_layers", "n_layer", default=12)),
            embd_size=int(value("embd_size", "n_embd", default=768)),
            num_heads=int(value("num_heads", "n_head", default=12)),
        )

    @classmethod
    def from_config_file(cls, path: str | Path) -> GPTConfig:
        """Read a local JSON config file, normally ``config.json``."""
        config_path = Path(path).expanduser()
        try:
            with config_path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except OSError as error:
            raise ValueError(f"could not read GPT-2 config file: {config_path}") from error
        if not isinstance(value, dict):
            raise TypeError("GPT-2 config file must contain a JSON object")
        return cls.from_hf_config(value)


class CausalSelfAttention(Module):
    """GPT-2 attention which writes one dynamic row into fixed cache views."""

    device: DeviceLike

    def __init__(self, config: GPTConfig, *, dtype: Any = np.float32, device: DeviceLike = "cpu") -> None:
        super().__init__()
        device = _validate_device(device)
        self.num_heads = config.num_heads
        self.embd_size = config.embd_size
        self.head_dim = config.embd_size // config.num_heads
        self.context_length = config.context_length
        self.dtype = _model_dtype(dtype)
        self.device = device
        self.c_attn = Linear(config.embd_size, 3 * config.embd_size, dtype=self.dtype, device=device)
        self.c_proj = Linear(config.embd_size, config.embd_size, dtype=self.dtype, device=device)

    def _validate_inputs(
        self,
        x: Tensor,
        position: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> None:
        if x.device != self.device:
            raise ValueError(f"attention input must be on device {self.device!r}")
        if x.ndim != 2 or x.shape[-1] != self.embd_size:
            raise ValueError(
                f"attention input must have shape (B, {self.embd_size}), got {x.shape}"
            )
        if position.ndim not in (0, 1) or (position.ndim == 1 and position.shape != (1,)):
            raise ValueError("position must be an int64 scalar or a tensor with shape (1,)")
        if position.dtype != np.dtype(np.int64):
            raise ValueError("position must have dtype np.int64")
        if position.device != self.device:
            raise ValueError(f"position must be on device {self.device!r}")
        batch = x.shape[0]
        expected = (batch, self.num_heads, self.context_length, self.head_dim)
        for name, cache in (("key", key_cache), ("value", value_cache)):
            if cache.shape != expected:
                raise ValueError(f"{name} cache must have shape {expected}, got {cache.shape}")
            if cache.dtype != self.dtype:
                raise ValueError(
                    f"{name} cache must have dtype {self.dtype.name}, got {cache.dtype.name}"
                )
            if cache.device != x.device:
                raise ValueError(f"{name} cache must be on the input device {x.device!r}")

    def forward_step(
        self,
        x: Tensor,
        position: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self._validate_inputs(x, position, key_cache, value_cache)
        batch = x.shape[0]
        position_vector = position if position.ndim == 1 else position.unsqueeze(0)

        qkv = self.c_attn(x)
        query, key, value = qkv.split(3, axis=-1)
        query = query.reshape((batch, self.num_heads, 1, self.head_dim))
        new_key = key.reshape((batch, self.num_heads, 1, self.head_dim))
        new_value = value.reshape((batch, self.num_heads, 1, self.head_dim))

        positions = Tensor.arange(self.context_length, dtype=np.int64, device=self.device)
        selector = positions.eq(position_vector).reshape(
            (1, 1, self.context_length, 1)
        )
        selector = selector.cast(self.dtype)
        updated_key = key_cache * (1 - selector) + new_key * selector
        updated_value = value_cache * (1 - selector) + new_value * selector

        # Scores and softmax are explicitly fp32, including for fp16 models.
        scores = query.cast(np.float32).matmul(updated_key.cast(np.float32).transpose(-2, -1))
        scores = scores / np.sqrt(self.head_dim)
        valid = positions.le(position_vector)
        scores = where(valid, scores, -np.finfo(np.float32).max)
        probabilities = scores.softmax(axis=-1)
        attended = probabilities.matmul(updated_value.cast(np.float32)).cast(self.dtype)
        attended = attended.transpose(1, 2).reshape((batch, self.embd_size))
        return self.c_proj(attended), new_key, new_value

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor, Tensor]:
        return self.forward_step(*args, **kwargs)


class MLP(Module):
    """GPT-2 four-times-expanded MLP with tanh GELU."""

    device: DeviceLike

    def __init__(self, config: GPTConfig, *, dtype: Any = np.float32, device: DeviceLike = "cpu") -> None:
        super().__init__()
        device = _validate_device(device)
        model_dtype = _model_dtype(dtype)
        self.device = device
        self.c_fc = Linear(config.embd_size, 4 * config.embd_size, dtype=model_dtype, device=device)
        self.c_proj = Linear(4 * config.embd_size, config.embd_size, dtype=model_dtype, device=device)

    def forward(self, x: Tensor) -> Tensor:
        if x.device != self.device:
            raise ValueError(f"input must be on device {self.device!r}")
        return self.c_proj(self.c_fc(x).gelu())


class Block(Module):
    """One GPT-2 transformer block."""

    device: DeviceLike

    def __init__(self, config: GPTConfig, *, dtype: Any = np.float32, device: DeviceLike = "cpu") -> None:
        super().__init__()
        device = _validate_device(device)
        model_dtype = _model_dtype(dtype)
        self.device = device
        self.ln_1 = LayerNorm(config.embd_size, dtype=model_dtype, device=device)
        self.attn = CausalSelfAttention(config, dtype=model_dtype, device=device)
        self.ln_2 = LayerNorm(config.embd_size, dtype=model_dtype, device=device)
        self.mlp = MLP(config, dtype=model_dtype, device=device)

    def forward_step(
        self,
        x: Tensor,
        position: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.attn._validate_inputs(x, position, key_cache, value_cache)
        attention, new_key, new_value = self.attn.forward_step(
            self.ln_1(x), position, key_cache, value_cache
        )
        x = x + attention
        x = x + self.mlp(self.ln_2(x))
        return x, new_key, new_value

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor, Tensor]:
        return self.forward_step(*args, **kwargs)


class Transformer(Module):
    """GPT-2 embedding stack and transformer blocks."""

    device: DeviceLike

    def __init__(self, config: GPTConfig, *, dtype: Any = np.float32, device: DeviceLike = "cpu") -> None:
        super().__init__()
        device = _validate_device(device)
        model_dtype = _model_dtype(dtype)
        self.device = device
        self.wte = Embedding(config.vocab_size, config.embd_size, dtype=model_dtype, device=device)
        self.wpe = Embedding(config.context_length, config.embd_size, dtype=model_dtype, device=device)
        self.h = ModuleList(
            Block(config, dtype=model_dtype, device=device) for _ in range(config.num_layers)
        )
        self.ln_f = LayerNorm(config.embd_size, dtype=model_dtype, device=device)
        self.context_length = config.context_length
        self.embd_size = config.embd_size
        self.dtype = model_dtype

    def forward_step(
        self,
        token_ids: Tensor,
        position: Tensor,
        key_cache: Sequence[Tensor],
        value_cache: Sequence[Tensor],
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        if token_ids.device != self.device:
            raise ValueError(f"token_ids must be on device {self.device!r}")
        if position.device != self.device:
            raise ValueError(f"position must be on device {self.device!r}")
        batch = token_ids.shape[0]
        position_vector = position if position.ndim == 1 else position.unsqueeze(0)
        x = self.wte(token_ids) + self.wpe(position_vector).expand((batch, self.embd_size))
        new_keys: list[Tensor] = []
        new_values: list[Tensor] = []
        for index, block in enumerate(self.h):
            x, new_key, new_value = block.forward_step(  # type: ignore[union-attr]
                x, position, key_cache[index], value_cache[index]
            )
            new_keys.append(new_key)
            new_values.append(new_value)
        return self.ln_f(x), tuple(new_keys), tuple(new_values)


class GPT(Module):
    """A compile-reuse-oriented GPT-2 language-model graph."""

    device: DeviceLike

    def __init__(
        self,
        config: GPTConfig,
        *,
        dtype: Any = np.float32,
        device: DeviceLike = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(config, GPTConfig):
            raise TypeError("config must be a GPTConfig")
        device = _validate_device(device)
        self.config = config
        self.dtype = _model_dtype(dtype)
        self.device = device
        self.transformer = Transformer(config, dtype=self.dtype, device=device)
        self.lm_head = Linear(config.embd_size, config.vocab_size, bias=False, dtype=self.dtype, device=device)
        # Keep the alias by identity: Module.load_state_dict also preserves it.
        self.lm_head.weight = self.transformer.wte.weight
        self.eval()

    def _validate_cache(
        self,
        token_ids: Tensor,
        position: Tensor,
        key_cache: Sequence[Tensor],
        value_cache: Sequence[Tensor],
    ) -> None:
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must have shape (B,), got {token_ids.shape}")
        if token_ids.dtype != np.dtype(np.int64):
            raise ValueError("token_ids must have dtype np.int64")
        if token_ids.device != self.device:
            raise ValueError(f"token_ids must be on device {self.device!r}")
        if position.ndim not in (0, 1) or (position.ndim == 1 and position.shape != (1,)):
            raise ValueError("position must be an int64 scalar or a tensor with shape (1,)")
        if position.dtype != np.dtype(np.int64):
            raise ValueError("position must have dtype np.int64")
        if position.device != token_ids.device:
            raise ValueError("position and token_ids must be on the same device")
        try:
            keys = tuple(key_cache)
            values = tuple(value_cache)
        except TypeError as error:
            raise ValueError("key_cache and value_cache must be per-layer Tensor sequences") from error
        if len(keys) != self.config.num_layers or len(values) != self.config.num_layers:
            raise ValueError(
                f"key_cache and value_cache must each contain {self.config.num_layers} layers"
            )
        expected = (token_ids.shape[0], self.config.num_heads, self.config.context_length, self.config.embd_size // self.config.num_heads)
        for layer, (key, value) in enumerate(zip(keys, values, strict=True)):
            if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                raise TypeError(f"cache layer {layer} must contain Tensor key/value inputs")
            if key.shape != expected or value.shape != expected:
                raise ValueError(f"cache layer {layer} must have key/value shape {expected}")
            if key.dtype != self.dtype or value.dtype != self.dtype:
                raise ValueError(f"cache layer {layer} must use model dtype {self.dtype.name}")
            if key.device != token_ids.device or value.device != token_ids.device:
                raise ValueError(f"cache layer {layer} must be on device {self.device!r}")

    def forward_step(
        self,
        token_ids: Tensor,
        position: Tensor,
        key_cache: Sequence[Tensor],
        value_cache: Sequence[Tensor],
    ) -> ForwardStepOutput:
        """Build one shared-position decode step.

        The returned cache is ordered by transformer layer and contains
        ``(new_key_row, new_value_row)`` pairs.  The caller owns writing those
        rows into its persistent cache representation; this method never
        mutates host or device storage.
        """
        self._validate_cache(token_ids, position, key_cache, value_cache)
        keys = tuple(key_cache)
        values = tuple(value_cache)
        hidden, new_keys, new_values = self.transformer.forward_step(
            token_ids, position, keys, values
        )
        logits = self.lm_head(hidden)
        return logits, tuple(zip(new_keys, new_values, strict=True))

    def forward(self, *args: Any, **kwargs: Any) -> ForwardStepOutput:
        return self.forward_step(*args, **kwargs)


class GPT2LMHeadModel(GPT):
    """Hugging Face-compatible public naming for the graph-only model."""


__all__ = [
    "GPT",
    "KV",
    "MLP",
    "Block",
    "CausalSelfAttention",
    "ForwardStepOutput",
    "GPT2LMHeadModel",
    "GPTConfig",
    "KVCache",
    "Transformer",
]
