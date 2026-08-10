from __future__ import annotations

import numpy as np
import pytest
import torch
from test_nn_qwen_runner import _config, _reference, _reference_step, _transfer

from nn.models import Qwen35, Qwen35Runner
from references.models.qwen35.model import InferenceCache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 1
    or tuple(torch.cuda.get_device_capability(0)) != (8, 6),
    reason="Qwen GPU tests require cuda:0 SM86",
)


def _host(value: object) -> np.ndarray:
    tensor = getattr(value, "tensor", None)
    assert tensor is not None
    return np.asarray(tensor.detach().cpu().numpy())


def test_gpu_fp16_matches_reference_and_preserves_proposal_state_dtypes() -> None:
    config = _config(
        ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    )
    reference = _reference(config)
    model = Qwen35(config, cache_capacity=5, dtype=np.float16, device="gpu")
    _transfer(model, reference)
    runner = Qwen35Runner(model, device="gpu", replay="required")
    cache = InferenceCache.alloc(reference.config, 1)
    try:
        for token in (3, 7):
            expected = _reference_step(reference, cache, token)
            actual = runner.step(token)
            np.testing.assert_allclose(
                actual, expected, rtol=4e-2, atol=4e-2
            )
        assert actual.dtype == np.dtype(np.float16)
        assert all(_host(value).dtype == np.dtype(np.float16) for value in runner.key_cache)
        assert all(_host(value).dtype == np.dtype(np.float16) for value in runner.value_cache)
        assert all(_host(value).dtype == np.dtype(np.float32) for value in runner.recurrent_state)
        assert all(_host(value).dtype == np.dtype(np.float16) for value in runner.conv_history)
        assert all(
            _host(pair[0]).dtype == np.dtype(np.float16)
            and _host(pair[1]).dtype == np.dtype(np.float16)
            for pair in runner._transaction_full
        )
        assert all(
            _host(pair[0]).dtype == np.dtype(np.float32)
            and _host(pair[1]).dtype == np.dtype(np.float16)
            for pair in runner._transaction_linear
        )
    finally:
        runner.close()

