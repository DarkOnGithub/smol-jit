# Reference: https://github.com/Emericen/tiny-qwen
# This derivative removes vision and MoE support and supports dense text-only inference.

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """The text-only Qwen3.5 configuration used by this reference."""

    n_embed: int
    n_heads: int
    n_kv_heads: int
    n_layer: int
    n_mlp: int
    n_vocab: int
    tie_word_embeddings: bool = True
    rope_theta: float = 10000000.0
    rms_norm_eps: float = 1e-6
    d_head: Optional[int] = None
    layer_types: Optional[Sequence[str]] = None
    n_linear_k_heads: Optional[int] = None
    n_linear_v_heads: Optional[int] = None
    d_linear_k: Optional[int] = None
    d_linear_v: Optional[int] = None
    linear_conv_kernel: int = 4
    partial_rotary_factor: float = 1.0

    def __post_init__(self):
        if self.d_head is None:
            if self.n_embed % self.n_heads:
                raise ValueError("n_embed must be divisible by n_heads")
            self.d_head = self.n_embed // self.n_heads
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.n_layer
        else:
            self.layer_types = list(self.layer_types)
            if len(self.layer_types) != self.n_layer:
                raise ValueError("layer_types must contain one entry per layer")
        valid = {"full_attention", "linear_attention"}
        if any(kind not in valid for kind in self.layer_types):
            raise ValueError(f"layer_types must be one of {sorted(valid)}")

        self.n_linear_k_heads = self.n_linear_k_heads or self.n_kv_heads
        self.n_linear_v_heads = self.n_linear_v_heads or self.n_linear_k_heads
        self.d_linear_k = self.d_linear_k or self.d_head
        self.d_linear_v = self.d_linear_v or self.d_head
        if self.n_linear_v_heads % self.n_linear_k_heads:
            raise ValueError("n_linear_v_heads must be divisible by n_linear_k_heads")
        if self.linear_conv_kernel < 1:
            raise ValueError("linear_conv_kernel must be positive")
        rotary_dim = int(self.d_head * self.partial_rotary_factor)
        if rotary_dim < 2 or rotary_dim > self.d_head or rotary_dim % 2:
            raise ValueError("partial_rotary_factor must produce an even rotary dimension")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "ModelConfig":
        """Parse a dense text config, rejecting multimodal/sparse configs explicitly."""
        outer_values = values
        if "text_config" in values:
            nested = values["text_config"]
            if not isinstance(nested, Mapping):
                raise ValueError("text_config must be a mapping")
            values = nested

        vision_keys = {"vision_config", "visual", "image_token_id", "image_token_index"}
        sparse_keys = {
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        }
        # Official multimodal checkpoints wrap the dense language config in
        # ``text_config`` and keep image metadata at the outer level.  The
        # wrapper is harmless for this reference: use only the nested text
        # config, while still rejecting vision fields embedded in that config.
        found_vision = vision_keys.intersection(values)
        found_sparse = sparse_keys.intersection(set(outer_values) | set(values))
        if found_vision:
            raise ValueError(
                "Qwen3.5 reference is dense text-only; vision config is unsupported: "
                + ", ".join(sorted(found_vision))
            )
        if found_sparse:
            raise ValueError(
                "Qwen3.5 reference is dense text-only; sparse/MoE config is unsupported: "
                + ", ".join(sorted(found_sparse))
            )

        def required(name: str, *aliases: str):
            for key in (name, *aliases):
                if key in values:
                    return values[key]
            raise KeyError(name)

        rope_parameters = values.get("rope_parameters", {})
        if not isinstance(rope_parameters, Mapping):
            rope_parameters = {}
        return cls(
            n_embed=int(required("hidden_size")),
            n_heads=int(required("num_attention_heads")),
            n_kv_heads=int(required("num_key_value_heads")),
            n_layer=int(required("num_hidden_layers")),
            n_mlp=int(required("intermediate_size")),
            n_vocab=int(required("vocab_size")),
            tie_word_embeddings=bool(
                outer_values.get("tie_word_embeddings", values.get("tie_word_embeddings", True))
            ),
            rope_theta=float(rope_parameters.get("rope_theta", values.get("rope_theta", 10000000.0))),
            rms_norm_eps=float(values.get("rms_norm_eps", 1e-6)),
            d_head=int(values["head_dim"]) if values.get("head_dim") is not None else None,
            layer_types=values.get("layer_types"),
            n_linear_k_heads=_optional_int(values.get("linear_num_key_heads")),
            n_linear_v_heads=_optional_int(values.get("linear_num_value_heads")),
            d_linear_k=_optional_int(values.get("linear_key_head_dim")),
            d_linear_v=_optional_int(values.get("linear_value_head_dim")),
            linear_conv_kernel=int(values.get("linear_conv_kernel_dim", 4)),
            partial_rotary_factor=float(
                rope_parameters.get("partial_rotary_factor", values.get("partial_rotary_factor", 1.0))
            ),
        )


def _optional_int(value):
    return None if value is None else int(value)


class KVCache:
    """Per-layer K/V cache for full-attention blocks."""

    def __init__(self, n_layers: int):
        self.cache = [None] * n_layers

    def get_seq_len(self, layer_idx: Optional[int] = None) -> int:
        if layer_idx is not None:
            item = self.cache[layer_idx]
            return 0 if item is None else item[0].shape[2]
        # Layer zero can be a linear-attention layer, so never use it as the
        # sole source of the sequence length.
        lengths = [item[0].shape[2] for item in self.cache if item is not None]
        return max(lengths, default=0)

    @property
    def seq_len(self) -> int:
        return self.get_seq_len()

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor):
        previous = self.cache[layer_idx]
        if previous is not None:
            key = torch.cat((previous[0], key), dim=2)
            value = torch.cat((previous[1], value), dim=2)
        self.cache[layer_idx] = (key.detach(), value.detach())
        return key, value


class DeltaNetCache:
    """Recurrent matrix state and causal-convolution history per linear layer."""

    def __init__(self, n_layers: int):
        self.cache = [None] * n_layers
        self.conv_cache = [None] * n_layers
        self.lengths = [0] * n_layers

    def get(self, layer_idx: int):
        return self.cache[layer_idx]

    def update(self, layer_idx: int, state: torch.Tensor, length: Optional[int] = None):
        self.cache[layer_idx] = state.detach()
        if length is not None:
            self.lengths[layer_idx] = length

    def get_conv(self, layer_idx: int):
        return self.conv_cache[layer_idx]

    def update_conv(self, layer_idx: int, state: torch.Tensor):
        self.conv_cache[layer_idx] = state.detach()

    @property
    def seq_len(self) -> int:
        return max(self.lengths, default=0)


class InferenceCache:
    """Unified cache shared by full-attention and GatedDeltaNet layers."""

    def __init__(self, config: ModelConfig, batch_size: Optional[int] = None, device=None):
        self.kv_cache = KVCache(config.n_layer)
        self.delta_cache = DeltaNetCache(config.n_layer)
        self.config = config
        self.batch_size = batch_size
        self.device = device
        self.tokens_seen = 0

    @staticmethod
    def alloc(config: ModelConfig, batch_size: int, device=None) -> "InferenceCache":
        return InferenceCache(config, batch_size=batch_size, device=device)

    @property
    def seq_len(self) -> int:
        return max(self.tokens_seen, self.kv_cache.seq_len, self.delta_cache.seq_len)

    def advance(self, amount: int):
        self.tokens_seen += int(amount)
        for index, state in enumerate(self.delta_cache.cache):
            if state is not None:
                self.delta_cache.lengths[index] = self.tokens_seen


class RotaryEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.rotary_dim = int(config.d_head * config.partial_rotary_factor)
        positions = torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
        self.register_buffer(
            "inv_freq",
            1.0 / (config.rope_theta ** (positions / self.rotary_dim)),
            persistent=False,
        )

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        frequencies = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq.to(positions.device)
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        return embeddings.cos().to(dtype), embeddings.sin().to(dtype)


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_head = config.d_head
        self.q_proj = nn.Linear(config.n_embed, self.n_heads * self.d_head * 2, bias=False)
        self.k_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.d_head, config.n_embed, bias=False)
        self.q_norm = GemmaRMSNorm(self.d_head, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.d_head, eps=config.rms_norm_eps)

    def forward(self, x, cos, sin, kv_cache: Optional[KVCache] = None, layer_idx=None):
        batch, time, _ = x.shape
        q, gate = self.q_proj(x).view(batch, time, self.n_heads, self.d_head * 2).chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, time, self.n_kv_heads, self.d_head)).transpose(1, 2)
        v = self.v_proj(x).view(batch, time, self.n_kv_heads, self.d_head).transpose(1, 2)
        q, k = self._apply_rotary(q, k, cos, sin)

        past_len = 0
        if kv_cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when using a cache")
            past_len = kv_cache.get_seq_len(layer_idx)
            k, v = kv_cache.update(layer_idx, k, v)

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        key_indices = torch.arange(k.shape[2], device=x.device)
        query_indices = past_len + torch.arange(time, device=x.device)
        causal_mask = key_indices.unsqueeze(0) <= query_indices.unsqueeze(1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)
        y = y.transpose(1, 2).contiguous().view(batch, time, self.n_heads * self.d_head)
        y = y * torch.sigmoid(gate.reshape(batch, time, -1))
        return self.o_proj(y)

    def _apply_rotary(self, q, k, cos, sin):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_rot, q_pass = q[..., : cos.shape[-1]], q[..., cos.shape[-1] :]
        k_rot, k_pass = k[..., : cos.shape[-1]], k[..., cos.shape[-1] :]
        q_rot = q_rot * cos + self._rotate_half(q_rot) * sin
        k_rot = k_rot * cos + self._rotate_half(k_rot) * sin
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)

    @staticmethod
    def _rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class GatedDeltaNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_k_heads = config.n_linear_k_heads
        self.n_v_heads = config.n_linear_v_heads
        self.d_k = config.d_linear_k
        self.d_v = config.d_linear_v
        self.key_dim = self.n_k_heads * self.d_k
        self.value_dim = self.n_v_heads * self.d_v
        self.in_proj_qkv = nn.Linear(config.n_embed, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(config.n_embed, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.n_embed, self.n_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.n_embed, self.n_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, config.n_embed, bias=False)
        conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, config.linear_conv_kernel, groups=conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.n_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.n_v_heads).uniform_(0, 16).log())
        self.norm = RMSNormGated(self.d_v, eps=config.rms_norm_eps)

    def forward(self, x, cache: Optional[DeltaNetCache] = None, layer_idx=None):
        batch, time, _ = x.shape
        if cache is not None and layer_idx is None:
            raise ValueError("layer_idx is required when using a cache")
        qkv = self.in_proj_qkv(x)
        qkv = self._causal_conv(qkv, cache, layer_idx)

        z = self.in_proj_z(x).view(batch, time, self.n_v_heads, self.d_v)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(batch, time, self.n_k_heads, self.d_k)
        k = k.view(batch, time, self.n_k_heads, self.d_k)
        v = v.view(batch, time, self.n_v_heads, self.d_v)
        if self.n_v_heads != self.n_k_heads:
            repeats = self.n_v_heads // self.n_k_heads
            q = q.repeat_interleave(repeats, dim=2)
            k = k.repeat_interleave(repeats, dim=2)

        state = cache.get(layer_idx) if cache is not None else None
        y, state = self._gated_delta_rule(q, k, v, g, beta, state=state)
        if cache is not None:
            cache.update(layer_idx, state)
        y = self.norm(y.reshape(-1, self.d_v), z.reshape(-1, self.d_v))
        return self.out_proj(y.view(batch, time, -1))

    def _causal_conv(self, qkv, cache, layer_idx):
        batch, time, channels = qkv.shape
        kernel = self.conv1d.kernel_size[0]
        history_len = kernel - 1
        history = cache.get_conv(layer_idx) if cache is not None else None
        if history is None:
            history = qkv.new_zeros(batch, channels, history_len)
        elif history.shape[0] != batch:
            raise ValueError("cache batch size does not match input batch size")
        combined = torch.cat((history.to(qkv), qkv.transpose(1, 2)), dim=2)
        convolved = F.conv1d(combined, self.conv1d.weight, groups=channels)
        if cache is not None:
            new_history = combined[:, :, -history_len:] if history_len else combined[:, :, :0]
            cache.update_conv(layer_idx, new_history)
        return F.silu(convolved[:, :, :time].transpose(1, 2))

    def _gated_delta_rule(self, q, k, v, g, beta, state=None):
        output_dtype = q.dtype
        q, k, v, beta, g = [item.transpose(1, 2).contiguous().float() for item in (q, k, v, beta, g)]
        q = self._l2norm(q) / (q.shape[-1] ** 0.5)
        k = self._l2norm(k)
        batch, heads, time, d_k = k.shape
        d_v = v.shape[-1]
        if state is None:
            state = torch.zeros(batch, heads, d_k, d_v, device=v.device, dtype=torch.float32)
        else:
            state = state.to(device=v.device, dtype=torch.float32)
        outputs = []
        for index in range(time):
            q_t, k_t, v_t = q[:, :, index], k[:, :, index], v[:, :, index]
            decay = g[:, :, index].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, :, index].unsqueeze(-1)
            state = state * decay
            delta = (v_t - (state * k_t.unsqueeze(-1)).sum(-2)) * beta_t
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            outputs.append((state * q_t.unsqueeze(-1)).sum(-2))
        output = torch.stack(outputs, dim=2).transpose(1, 2).contiguous()
        return output.to(output_dtype), state

    def _gated_delta_rule_step(self, q, k, v, g, beta, cache, layer_idx):
        output, state = self._gated_delta_rule(q, k, v, g, beta, cache.get(layer_idx))
        cache.update(layer_idx, state)
        return output[:, :, :1]

    @staticmethod
    def _l2norm(x, eps=1e-6):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, n_embed, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embed))
        self.variance_epsilon = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


class GemmaRMSNorm(nn.Module):
    def __init__(self, n_embed, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_embed))
        self.variance_epsilon = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return ((1.0 + self.weight.float()) * x).to(dtype)


class RMSNormGated(nn.Module):
    def __init__(self, n_embed, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embed))
        self.variance_epsilon = eps

    def forward(self, x, gate):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = self.weight * x.to(dtype)
        return x * F.silu(gate.float()).to(dtype)


class DenseMLP(nn.Module):
    """The only feed-forward block in this dense reference."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embed, config.n_mlp, bias=False)
        self.up_proj = nn.Linear(config.n_embed, config.n_mlp, bias=False)
        self.down_proj = nn.Linear(config.n_mlp, config.n_embed, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = GemmaRMSNorm(config.n_embed, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.n_embed, eps=config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = SelfAttention(config)
        self.mlp = DenseMLP(config)

    def forward(self, x, cos, sin, cache: Optional[InferenceCache] = None, layer_idx=None):
        if self.layer_type == "linear_attention":
            delta_cache = cache.delta_cache if cache is not None else None
            x = x + self.linear_attn(self.input_layernorm(x), delta_cache, layer_idx)
        else:
            kv_cache = cache.kv_cache if cache is not None else None
            x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, layer_idx)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    """Qwen3.5 text transformer without the output projection."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.n_vocab, config.n_embed)
        self.rotary_emb = RotaryEmbedding(config)
        self.layers = nn.ModuleList(Block(config, i) for i in range(config.n_layer))
        self.norm = GemmaRMSNorm(config.n_embed, eps=config.rms_norm_eps)

    def forward(self, input_embed, position_ids=None, cache: Optional[InferenceCache] = None):
        batch, time, _ = input_embed.shape
        past_len = cache.seq_len if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + time, device=input_embed.device)
            position_ids = position_ids.unsqueeze(0).expand(batch, -1)
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0).expand(batch, -1)
        if position_ids.shape != (batch, time):
            raise ValueError("position_ids must have shape (batch, sequence)")
        cos, sin = self.rotary_emb(position_ids, input_embed.dtype)
        for layer_idx, layer in enumerate(self.layers):
            input_embed = layer(input_embed, cos, sin, cache=cache, layer_idx=layer_idx)
        if cache is not None:
            cache.advance(time)
        return self.norm(input_embed)


class Qwen3_5(nn.Module):
    """Dense text-only Qwen3.5 language model reference."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # Keep the language_model nesting used by the reference checkpoint names.
        self.model = nn.Module()
        self.model.language_model = Model(config)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(
            config.n_embed, config.n_vocab, bias=False
        )
        self.eval()
        self.requires_grad_(False)

    @classmethod
    def from_config_dict(cls, values: Mapping[str, object]) -> "Qwen3_5":
        return cls(ModelConfig.from_dict(values))

    @classmethod
    def from_pretrained(cls, weights_path: str, device="cpu", dtype=None,
                        device_map=None) -> "Qwen3_5":
        """Load a local dense checkpoint without importing optional packages eagerly."""
        model_path = Path(weights_path).expanduser()
        if not model_path.is_dir():
            raise ValueError(f"Qwen3.5 checkpoint must be a local directory: {model_path}")
        config_path = model_path / "config.json"
        if not config_path.is_file():
            raise ValueError(f"Qwen3.5 checkpoint has no config.json: {model_path}")
        with config_path.open() as handle:
            config = ModelConfig.from_dict(json.load(handle))

        target = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if target.type == "cuda" else torch.float32
        model = cls(config)
        if device_map is None and list(model_path.glob("*.safetensors")):
            try:
                from safetensors import safe_open
            except ImportError:
                safe_open = None
            if safe_open is not None:
                return cls._load_safetensors(model, model_path, target, dtype, safe_open)
        if device_map is None:
            device_map = {"": str(target)}
        try:
            from accelerate import load_checkpoint_and_dispatch
        except ImportError as exc:
            raise ImportError(
                "Loading Qwen3.5 checkpoints requires the optional 'accelerate' package "
                "(and safetensors for .safetensors weights). Install them to load a checkpoint."
            ) from exc
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=str(model_path),
            device_map=device_map,
            dtype=dtype,
            no_split_module_classes=["Block"],
        )
        model.eval()
        model.requires_grad_(False)
        return model

    @staticmethod
    def _load_safetensors(model, model_path, target, dtype, safe_open):
        """Load only language-model keys from a possibly multimodal shard set."""
        index_path = model_path / "model.safetensors.index.json"
        if index_path.is_file():
            with index_path.open() as handle:
                weight_map = json.load(handle).get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
        else:
            shard_names = sorted(path.name for path in model_path.glob("*.safetensors"))
        if not shard_names:
            raise ValueError(f"no safetensors weights found in {model_path}")

        parameters = dict(model.named_parameters())
        loaded = set()
        model.to(device=target, dtype=dtype)
        with torch.no_grad():
            for shard_name in shard_names:
                shard_path = model_path / shard_name
                with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                    for name in shard.keys():
                        parameter = parameters.get(name)
                        if parameter is None:
                            # Vision and MTP tensors are deliberately absent
                            # from this dense reference.
                            continue
                        parameter.copy_(shard.get_tensor(name).to(parameter))
                        loaded.add(name)
        missing = sorted(set(parameters) - loaded)
        if missing:
            raise ValueError(
                "dense Qwen3.5 checkpoint is missing language-model weights: "
                + ", ".join(missing[:8])
                + (" ..." if len(missing) > 8 else "")
            )
        model.eval()
        model.requires_grad_(False)
        return model

    def forward(self, input_ids: torch.Tensor, cache: Optional[InferenceCache] = None,
                position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        embeddings = self.model.language_model.embed_tokens(input_ids)
        hidden = self.model.language_model(embeddings, position_ids=position_ids, cache=cache)
        if self.lm_head is None:
            return hidden @ self.model.language_model.embed_tokens.weight.T
        return self.lm_head(hidden)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 1,
                 stop_tokens: Optional[Sequence[int]] = None, temperature: float = 0.0,
                 top_k: Optional[int] = None) -> torch.Tensor:
        generated = input_ids
        for _, generated in self.generate_stream(
            input_ids, max_new_tokens, stop_tokens, temperature, top_k
        ):
            pass
        return generated

    @torch.no_grad()
    def generate_stream(self, input_ids: torch.Tensor, max_new_tokens: int = 1,
                        stop_tokens: Optional[Sequence[int]] = None, temperature: float = 0.0,
                        top_k: Optional[int] = None):
        self.eval()
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        stop_tokens = set(stop_tokens or (248046, 248045, 248044))
        generated = input_ids
        cache = InferenceCache.alloc(self.config, input_ids.shape[0], input_ids.device)
        logits = self(input_ids, cache=cache)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None:
                    k = min(top_k, next_logits.shape[-1])
                    values, _ = torch.topk(next_logits, k, dim=-1)
                    next_logits = next_logits.masked_fill(
                        next_logits < values[:, [-1]], float("-inf")
                    )
                next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            generated = torch.cat((generated, next_token), dim=1)
            yield int(next_token[0, 0]), generated
            if bool(torch.tensor([int(token) in stop_tokens for token in next_token[:, 0]]).all()):
                break
            logits = self(next_token, cache=cache)


# A spelling without the underscore is convenient for callers while retaining
# the source reference's public class name.
Qwen35 = Qwen3_5


__all__ = [
    "Block", "DenseMLP", "DeltaNetCache", "GatedDeltaNet", "GemmaRMSNorm",
    "InferenceCache", "KVCache", "Model", "ModelConfig", "Qwen35", "Qwen3_5",
    "RMSNorm", "RMSNormGated", "RotaryEmbedding", "SelfAttention",
]
