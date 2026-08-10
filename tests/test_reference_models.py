from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from references.models import gpt2, qwen35
from references.models import run as reference_runner


def test_reference_runner_selects_only_pytorch_reference_models() -> None:
    assert reference_runner.GPT is gpt2.GPT
    assert reference_runner.Qwen3_5 is qwen35.Qwen3_5
    assert reference_runner.DEFAULT_CHECKPOINTS == {
        "qwen35": "Qwen/Qwen3.5-0.8B",
        "gpt2": "gpt2",
    }

    parser = reference_runner.build_parser()
    assert parser.parse_args(["--model", "qwen35"]).model == "qwen35"
    assert parser.parse_args(["--model", "gpt2"]).model == "gpt2"


def test_reference_runner_has_no_smol_infer_engine_imports() -> None:
    source_path = ROOT / "references" / "models" / "run.py"
    source = source_path.read_text()
    tree = ast.parse(source, filename=str(source_path))
    imported_modules = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_modules.update(
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        if node.module is not None
    )
    assert "nn" not in imported_modules
    assert "smol_infer" not in imported_modules
    assert "smol-infer" not in source


def test_reference_package_exports_are_importable() -> None:
    assert set(gpt2.__all__) == {
        "Block",
        "CausalSelfAttention",
        "GPT",
        "GPT2Inference",
        "GPTConfig",
        "KV",
        "KVCache",
        "MLP",
    }
    assert set(qwen35.__all__) == {
        "Block",
        "DenseMLP",
        "DeltaNetCache",
        "GatedDeltaNet",
        "GemmaRMSNorm",
        "InferenceCache",
        "KVCache",
        "Model",
        "ModelConfig",
        "Qwen35",
        "Qwen3_5",
        "RMSNorm",
        "RMSNormGated",
        "RotaryEmbedding",
        "SelfAttention",
    }
    for package in (gpt2, qwen35):
        for name in package.__all__:
            assert hasattr(package, name)


def test_qwen35_gemma_rms_norm_preserves_input_dtype() -> None:
    norm = qwen35.GemmaRMSNorm(4)

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        output = norm(torch.ones((2, 4), dtype=dtype))

        assert output.dtype == dtype
