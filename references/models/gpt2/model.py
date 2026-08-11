"""GPT-2 inference-only reference, derived from https://github.com/saqib1707/gpt2-from-scratch.

This derivative removes the training loop, optimizer/loss path, and backward-pass
support.  It is inference-only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

KV = tuple[torch.Tensor, torch.Tensor]
KVCache = tuple[KV, ...]


@dataclass
class GPTConfig:
    """The small set of GPT-2 settings needed for inference."""

    context_length: int = 1024
    vocab_size: int = 50257
    num_layers: int = 12
    embd_size: int = 768
    num_heads: int = 12
    # ``block_size`` is accepted as a convenient alias used by other GPT-2
    # references.  The model keeps both names available after construction.
    block_size: int | None = None

    def __post_init__(self) -> None:
        if self.block_size is not None:
            if self.context_length != 1024 and self.context_length != self.block_size:
                raise ValueError("context_length and block_size must agree")
            self.context_length = self.block_size
        self.block_size = self.context_length
        if self.context_length <= 0:
            raise ValueError("context_length/block_size must be positive")
        if self.vocab_size <= 0 or self.num_layers <= 0:
            raise ValueError("vocab_size and num_layers must be positive")
        if self.embd_size <= 0 or self.num_heads <= 0:
            raise ValueError("embd_size and num_heads must be positive")
        if self.embd_size % self.num_heads:
            raise ValueError("embd_size must be divisible by num_heads")


class CausalSelfAttention(nn.Module):
    """GPT-2 attention with an optional per-layer key/value cache."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.embd_size = config.embd_size
        self.head_size = config.embd_size // config.num_heads
        self.c_attn = nn.Linear(config.embd_size, 3 * config.embd_size)
        self.c_proj = nn.Linear(config.embd_size, config.embd_size)
        self.c_proj.SCALE_INIT = 1.0

    def _validate_past(
        self,
        past_key_value: KV | None,
        batch_size: int,
        device: torch.device,
    ) -> int:
        if past_key_value is None:
            return 0
        if not isinstance(past_key_value, (tuple, list)) or len(past_key_value) != 2:
            raise ValueError("each cache entry must be a (key, value) pair")
        key, value = past_key_value
        expected = (batch_size, self.num_heads, self.head_size)
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError("cached keys and values must have shape (B, heads, length, head_size)")
        if key.shape != value.shape or tuple(key.shape[:2]) != expected[:2] or key.shape[-1] != expected[-1]:
            raise ValueError("cached key/value shape is inconsistent with this attention layer")
        if key.device != device or value.device != device:
            raise ValueError("cached keys and values must be on the input device")
        return key.shape[2]

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KV | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KV]:
        if x.ndim != 3:
            raise ValueError("attention input must have shape (B, T, C)")
        batch_size, tokens, channels = x.shape
        if channels != self.embd_size:
            raise ValueError("attention input has the wrong embedding dimension")
        past_length = self._validate_past(past_key_value, batch_size, x.device)

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.embd_size, dim=-1)
        q = q.view(batch_size, tokens, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(batch_size, tokens, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(batch_size, tokens, self.num_heads, self.head_size).transpose(1, 2)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)

        total_length = k.shape[2]
        # SDPA's is_causal=True assumes query and key start at position zero.
        # That is not true for a cached chunk, so construct the offset-aware
        # mask explicitly.  A one-token decode can attend to every cached key.
        if past_length > 0 and tokens > 1:
            attention_mask = torch.ones(
                (tokens, total_length), dtype=torch.bool, device=x.device
            ).tril(diagonal=past_length)
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, is_causal=False
            )
        elif past_length > 0:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = attended.transpose(1, 2).contiguous().view(batch_size, tokens, channels)
        out = self.c_proj(out)
        if use_cache or past_key_value is not None:
            return out, (k, v)
        return out


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.embd_size, 4 * config.embd_size)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.embd_size, config.embd_size)
        self.c_proj.SCALE_INIT = 1.0

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    """A GPT-2 transformer block carrying one layer's cache entry."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.embd_size)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.embd_size)
        self.mlp = MLP(config)

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KV | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KV]:
        attention = self.attn(self.ln_1(x), past_key_value, use_cache)
        if use_cache or past_key_value is not None:
            attention_output, present = attention
        else:
            attention_output = attention
            present = None
        x = x + attention_output
        x = x + self.mlp(self.ln_2(x))
        if present is not None:
            return x, present
        return x


class GPT(nn.Module):
    """A compact GPT-2 language model for inference and cached generation."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.embd_size),
                "wpe": nn.Embedding(config.context_length, config.embd_size),
                "h": nn.ModuleList([Block(config) for _ in range(config.num_layers)]),
                "ln_f": nn.LayerNorm(config.embd_size),
            }
        )
        self.lm_head = nn.Linear(config.embd_size, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        self.eval()
        # This reference deliberately has no training/backward path.
        self.requires_grad_(False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "SCALE_INIT"):
                std /= (2 * self.config.num_layers) ** 0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _validate_cache(
        self,
        past_key_values: Sequence[KV] | None,
        batch_size: int,
        device: torch.device,
    ) -> int:
        if past_key_values is None:
            return 0
        if not isinstance(past_key_values, (tuple, list)):
            raise ValueError(  # noqa: TRY004 - preserve reference API behavior
                "past_key_values must be a sequence with one entry per layer"
            )
        if len(past_key_values) != self.config.num_layers:
            raise ValueError("cache layer count does not match the model")
        lengths = []
        for layer, past in zip(self.transformer.h, past_key_values):
            length = layer.attn._validate_past(past, batch_size, device)
            lengths.append(length)
        if not lengths or any(length != lengths[0] for length in lengths[1:]):
            raise ValueError("all cache layers must have the same cached length")
        return lengths[0]

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Sequence[KV] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must have dtype torch.long")
        batch_size, tokens = input_ids.shape
        past_length = self._validate_cache(past_key_values, batch_size, input_ids.device)
        if past_length + tokens > self.config.context_length:
            raise ValueError(
                f"cached sequence length {past_length + tokens} exceeds block_size "
                f"{self.config.context_length}"
            )
        if tokens == 0:
            raise ValueError("input_ids must contain at least one token")

        positions = torch.arange(
            past_length, past_length + tokens, dtype=torch.long, device=input_ids.device
        )
        x = self.transformer.wte(input_ids) + self.transformer.wpe(positions)
        presents = []
        for index, block in enumerate(self.transformer.h):
            past = None if past_key_values is None else past_key_values[index]
            block_output = block(x, past, use_cache or past_key_values is not None)
            if use_cache or past_key_values is not None:
                x, present = block_output
                presents.append(present)
            else:
                x = block_output
        logits = self.lm_head(self.transformer.ln_f(x))
        if use_cache or past_key_values is not None:
            return logits, tuple(presents)
        return logits

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedily (by default) or randomly generate tokens from token IDs."""
        generated = input_ids
        for _, generated in self.generate_stream(
            input_ids, max_new_tokens, temperature, top_k
        ):
            pass
        if generated.ndim == 1:
            generated = generated.unsqueeze(0)
        return generated

    @torch.inference_mode()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
    ):
        """Yield each generated token and the complete sequence so far."""
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        generated = input_ids
        logits, cache = self(generated, use_cache=True)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None:
                    k = min(top_k, next_logits.shape[-1])
                    values, _ = torch.topk(next_logits, k, dim=-1)
                    next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], float("-inf"))
                next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            generated = torch.cat((generated, next_token), dim=1)
            if generated.shape[1] > self.config.context_length:
                raise ValueError("generation would exceed block_size")
            yield int(next_token[0, 0]), generated
            logits, cache = self(next_token, past_key_values=cache, use_cache=True)

    @classmethod
    def from_pretrained(cls, model_type: str = "gpt2") -> GPT:
        """Load an official GPT-2 checkpoint, importing transformers only here."""
        configs = {
            "gpt2": {"num_layers": 12, "num_heads": 12, "embd_size": 768},
            "gpt2-medium": {"num_layers": 24, "num_heads": 16, "embd_size": 1024},
            "gpt2-large": {"num_layers": 36, "num_heads": 20, "embd_size": 1280},
            "gpt2-xl": {"num_layers": 48, "num_heads": 25, "embd_size": 1600},
        }
        checkpoint = Path(model_type).expanduser()
        if checkpoint.is_dir():
            config_path = checkpoint / "config.json"
            if not config_path.is_file():
                raise ValueError(f"local GPT-2 checkpoint has no config.json: {checkpoint}")
            with config_path.open() as handle:
                hf_config = json.load(handle)
            config = GPTConfig(
                context_length=int(hf_config.get("n_ctx", hf_config.get("n_positions", 1024))),
                vocab_size=int(hf_config.get("vocab_size", 50257)),
                num_layers=int(hf_config["n_layer"]),
                embd_size=int(hf_config["n_embd"]),
                num_heads=int(hf_config["n_head"]),
            )
            load_name = str(checkpoint)
        else:
            if model_type not in configs:
                raise ValueError(f"unknown GPT-2 model type or local checkpoint: {model_type}")
            config = GPTConfig(vocab_size=50257, context_length=1024, **configs[model_type])
            load_name = model_type

        try:
            from transformers import GPT2LMHeadModel  # optional dependency
        except ImportError as exc:
            raise ImportError(
                "Loading GPT-2 checkpoints requires the optional 'transformers' package. "
                "Install it to use GPT.from_pretrained."
            ) from exc

        model = cls(config)
        hf_model = GPT2LMHeadModel.from_pretrained(load_name)
        hf_state = hf_model.state_dict()
        state = model.state_dict()
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        with torch.no_grad():
            for key, value in hf_state.items():
                if key.endswith((".attn.masked_bias", ".attn.bias")):
                    continue
                if key not in state:
                    continue
                value = value.T if key.endswith(transposed) else value
                if value.shape != state[key].shape:
                    raise ValueError(f"weight shape mismatch for {key}: {value.shape} != {state[key].shape}")
                state[key].copy_(value)
        model.eval()
        model.requires_grad_(False)
        return model
