from __future__ import annotations

import numpy as np
import pytest
import torch
from _qwen_helpers import (
    cuda_host,
    qwen_config,
    qwen_reference,
    reference_step,
    transfer_runner_weights,
)

from nn.models import Qwen35, Qwen35Runner
from references.models.qwen35.model import InferenceCache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 1,
    reason="Qwen GPU tests require CUDA at cuda:0",
)

def test_gpu_fp16_matches_reference_and_preserves_proposal_state_dtypes() -> None:
    config = qwen_config(
        ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    )
    reference = qwen_reference(config)
    model = Qwen35(config, cache_capacity=5, dtype=np.float16, device="gpu")
    transfer_runner_weights(model, reference)
    runner = Qwen35Runner(model, device="gpu", replay="required")
    cache = InferenceCache.alloc(reference.config, 1)
    try:
        for token in (3, 7):
            expected = reference_step(reference, cache, token)
            actual = runner.step(token)
            np.testing.assert_allclose(
                actual, expected, rtol=4e-2, atol=4e-2
            )
        assert actual.dtype == np.dtype(np.float16)
        assert all(cuda_host(value).dtype == np.dtype(np.float16) for value in runner.key_cache)
        assert all(cuda_host(value).dtype == np.dtype(np.float16) for value in runner.value_cache)
        assert all(cuda_host(value).dtype == np.dtype(np.float32) for value in runner.recurrent_state)
        assert all(cuda_host(value).dtype == np.dtype(np.float16) for value in runner.conv_history)
        assert all(
            cuda_host(pair[0]).dtype == np.dtype(np.float16)
            and cuda_host(pair[1]).dtype == np.dtype(np.float16)
            for pair in runner._transaction_full
        )
        assert all(
            cuda_host(pair[0]).dtype == np.dtype(np.float32)
            and cuda_host(pair[1]).dtype == np.dtype(np.float16)
            for pair in runner._transaction_linear
        )
    finally:
        runner.close()
