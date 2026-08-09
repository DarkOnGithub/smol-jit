"""Small inference helpers for the GPT-2 reference.

Tokenization is intentionally not part of this module.  Callers provide token
IDs, so optional packages such as tiktoken are never imported on module import.
"""

from __future__ import annotations

from typing import Optional

import torch

from .model import GPT


class GPT2Inference:
    """A token-ID generation wrapper around :class:`GPT`."""

    def __init__(self, model: GPT, device: Optional[torch.device | str] = None):
        self.model = model.eval()
        if device is not None:
            self.device = torch.device(device)
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids, dtype=torch.long)
        return self.model.generate(
            input_ids.to(self.device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    # Keep the source project's useful name while returning token IDs rather
    # than printing decoded strings.
    generate_sequences = generate
