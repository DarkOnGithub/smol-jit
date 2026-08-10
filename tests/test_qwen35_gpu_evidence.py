from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from references.models import qwen35_gpu_evidence as evidence


def _input_bytes(total: int, count: int) -> list[int]:
    return [1] * (count - 1) + [total - count + 1]


def _graph(
    stable_names: tuple[str, ...],
    staged_names: tuple[str, ...],
    *,
    stable_bytes: int,
    staged_bytes: int,
) -> dict[str, object]:
    names = staged_names + stable_names
    modes = ("STAGED",) * len(staged_names) + ("STABLE",) * len(stable_names)
    sizes = _input_bytes(staged_bytes, len(staged_names)) + _input_bytes(
        stable_bytes, len(stable_names)
    )
    inputs = [
        {
            "index": index,
            "mode": mode,
            "nbytes": size,
            "staged": mode == "STAGED",
        }
        for index, (mode, size) in enumerate(zip(modes, sizes, strict=True))
    ]
    binding = {
        "inputs": inputs,
        "staged_input_count": len(staged_names),
        "staged_input_bytes": staged_bytes,
        "stable_input_count": len(stable_names),
        "stable_input_bytes": stable_bytes,
        "direct_input_count": len(stable_names),
        "direct_input_bytes": stable_bytes,
        "replay_staging_bytes": staged_bytes,
    }
    return {
        "replay_enabled": True,
        "replay_reason": None,
        "input_names": names,
        "input_binding_modes": modes,
        "stable_input_names": stable_names,
        "staged_input_names": staged_names,
        "stable_input_count": len(stable_names),
        "staged_input_count": len(staged_names),
        "stable_input_bytes": stable_bytes,
        "staged_input_bytes": staged_bytes,
        "direct_input_count": len(stable_names),
        "direct_input_bytes": stable_bytes,
        "planned_stable_input_bytes": stable_bytes,
        "planned_staged_input_bytes": staged_bytes,
        "planned_staged_bytes": staged_bytes,
        "replay_staging_bytes": staged_bytes,
        "actual_replay_staging_bytes": staged_bytes,
        "binding_diagnostics": binding,
    }


def _diagnostics(*, replay: bool, graphs: bool) -> dict[str, object]:
    result: dict[str, object] = {
        "full_program_set_count": 1,
        "delta_program_set_count": 1,
        "full_program_set_shared": True,
        "delta_program_set_shared": True,
        "full_arenas": 2,
        "delta_arenas": 2,
        "full_executions_per_step": (1, 1),
        "delta_executions_per_step": (1, 1),
        "replay_enabled_for_step": replay,
        "actual_replay_staging_bytes_per_step": 0,
        "replay_staging_bytes_per_step": 0,
        "planned_staged_bytes_per_step": 0,
        "planned_replay_staging_bytes_per_step": 0,
    }
    if not graphs:
        return result
    embed = _graph(
        ("embed_weight",),
        ("token", "position"),
        stable_bytes=1152,
        staged_bytes=16,
    )
    full = _graph(
        ("full_parameters",),
        ("hidden", "position", "cos", "sin"),
        stable_bytes=7584,
        staged_bytes=88,
    )
    delta = _graph(
        ("delta_parameters",),
        ("hidden",),
        stable_bytes=5784,
        staged_bytes=48,
    )
    head = _graph(
        ("head_parameters",),
        ("hidden",),
        stable_bytes=1200,
        staged_bytes=48,
    )
    result["graphs"] = {
        "embed_rope": embed,
        "full_block": (full, deepcopy(full)),
        "delta_block": (delta, deepcopy(delta)),
        "head": head,
    }
    result["replay_enabled_for_step"] = True
    result["actual_replay_staging_bytes_per_step"] = 336
    result["replay_staging_bytes_per_step"] = 336
    result["planned_staged_bytes_per_step"] = 336
    result["planned_replay_staging_bytes_per_step"] = 336
    return result


def _facts() -> dict[str, tuple[str, ...]]:
    return {
        "logits": ("float32",),
        "key_cache": ("float32",),
        "value_cache": ("float32",),
        "conv_history": ("float32",),
        "recurrent_state": ("float32",),
        "transaction_full": ("float32",),
        "transaction_linear": ("float32",),
    }


def _run(*, replay: bool, profiled: bool, diagnostics: dict[str, object]) -> dict[str, object]:
    return {
        "replay_mode": "required" if replay else "off",
        "profiled": profiled,
        "replay_enabled": replay,
        "actual_replay_staging_bytes_per_step": 336 if replay else 0,
        "planned_staged_bytes_per_step": 336 if replay else 0,
        "state_errors_per_step": [0.0, 0.0],
        "logits_max_error": 0.0,
        "state_max_error": 0.0,
        "max_error": 0.0,
        "dtype_facts": _facts(),
        "profile_results": [],
        "diagnostics": diagnostics,
    }


def _record() -> dict[str, object]:
    profile_results = [
        {
            "graph": graph,
            "mode": "ordinary",
            "completed": True,
            "launch_count": 1,
        }
        for _ in range(len(evidence.TOKENS))
        for graph in (
            "embed_rope",
            "delta_block_0",
            "full_block_1",
            "delta_block_2",
            "full_block_3",
            "head",
        )
    ]
    cpu = _run(replay=False, profiled=False, diagnostics=_diagnostics(replay=False, graphs=False))
    off = _run(replay=False, profiled=False, diagnostics=_diagnostics(replay=False, graphs=False))
    required = _run(replay=True, profiled=False, diagnostics=_diagnostics(replay=True, graphs=True))
    profiled = _run(replay=True, profiled=True, diagnostics=_diagnostics(replay=True, graphs=True))
    profiled["profile_results"] = profile_results

    comparisons = {
        name: {
            "max_error": 0.0,
            "logits_max_error": 0.0,
            "state_max_error": 0.0,
        }
        for name in (
            "cpu_vs_reference",
            "gpu_replay_off_vs_reference",
            "gpu_required_vs_reference",
            "gpu_profiled_vs_reference",
        )
    }
    comparisons.update(
        {
            "gpu_replay_off_vs_required": {
                "logits_max_error": 0.0,
                "state_max_error": 0.0,
            },
            "gpu_required_vs_profiled": {
                "logits_max_error": 0.0,
                "state_max_error": 0.0,
            },
        }
    )
    return {
        "schema": evidence.SCHEMA,
        "seed": 20260809,
        "environment": {"capability": [8, 6]},
        "config": {
            "layer_types": list(evidence.LAYERS),
            "vocab_size": 24,
            "hidden_size": 12,
            "dtype": "float32",
        },
        "comparisons": comparisons,
        "runs": {
            "cpu": cpu,
            "gpu_replay_off": off,
            "gpu_required": required,
            "gpu_profiled": profiled,
        },
        "tolerance": evidence.TOLERANCE["float32"],
        "max_errors": {
            "cpu_logits": 0.0,
            "gpu_replay_off_logits": 0.0,
            "gpu_required_logits": 0.0,
            "gpu_profiled_logits": 0.0,
        },
        "gpu_state_max_error": 0.0,
        "replay_enabled": True,
        "replay_staging_bytes_per_step": 336,
        "planned_staged_bytes_per_step": 336,
    }


def test_qwen35_gpu_evidence_schema_validator_accepts_and_rejects_object_identity() -> None:
    record = _record()
    evidence.validate_record(record)
    invalid = deepcopy(record)
    runs = cast(dict[str, object], invalid["runs"])
    required = cast(dict[str, object], runs["gpu_required"])
    required["shared_program_set_ids"] = {"full": 123}
    with pytest.raises(ValueError, match="object identity"):
        evidence.validate_record(invalid)


def test_qwen35_gpu_evidence_validator_rejects_error_and_comparison_shape() -> None:
    invalid = deepcopy(_record())
    comparisons = cast(dict[str, object], invalid["comparisons"])
    comparison = cast(dict[str, object], comparisons["cpu_vs_reference"])
    comparison["state_max_error"] = 0.001
    with pytest.raises(ValueError, match="tolerance"):
        evidence.validate_record(invalid)

    invalid = deepcopy(_record())
    comparisons = cast(dict[str, object], invalid["comparisons"])
    comparison = cast(dict[str, object], comparisons["gpu_required_vs_profiled"])
    comparison.pop("state_max_error")
    with pytest.raises(ValueError, match="malformed"):
        evidence.validate_record(invalid)


def test_qwen35_gpu_evidence_validator_rejects_staging_or_binding_drift() -> None:
    invalid = deepcopy(_record())
    runs = cast(dict[str, object], invalid["runs"])
    required = cast(dict[str, object], runs["gpu_required"])
    required["actual_replay_staging_bytes_per_step"] = 335
    with pytest.raises(ValueError, match="staging"):
        evidence.validate_record(invalid)

    invalid = deepcopy(_record())
    runs = cast(dict[str, object], invalid["runs"])
    required = cast(dict[str, object], runs["gpu_required"])
    diagnostics = cast(dict[str, object], required["diagnostics"])
    graphs = cast(dict[str, object], diagnostics["graphs"])
    embed = cast(dict[str, object], graphs["embed_rope"])
    embed.pop("binding_diagnostics")
    with pytest.raises(ValueError, match="binding_diagnostics"):
        evidence.validate_record(invalid)


def test_qwen35_gpu_evidence_validator_rejects_cpu_off_and_state_contract_drift() -> None:
    invalid = deepcopy(_record())
    runs = cast(dict[str, object], invalid["runs"])
    cpu = cast(dict[str, object], runs["cpu"])
    cpu["replay_mode"] = "required"
    with pytest.raises(ValueError, match="replay mode"):
        evidence.validate_record(invalid)

    invalid = deepcopy(_record())
    runs = cast(dict[str, object], invalid["runs"])
    off = cast(dict[str, object], runs["gpu_replay_off"])
    off["planned_staged_bytes_per_step"] = 1
    with pytest.raises(ValueError, match="staging"):
        evidence.validate_record(invalid)

    invalid = deepcopy(_record())
    runs = cast(dict[str, object], invalid["runs"])
    cpu = cast(dict[str, object], runs["cpu"])
    cpu["state_errors_per_step"] = []
    with pytest.raises(ValueError, match="state error steps"):
        evidence.validate_record(invalid)


def test_qwen35_gpu_evidence_main_output_matches_gpt_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _record()
    monkeypatch.setattr(evidence, "run_evidence", lambda **_kwargs: record)
    output = tmp_path / "qwen-evidence.json"

    assert evidence.main(["--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert output.read_text(encoding="utf-8") == json.dumps(
        record, indent=2, sort_keys=True, default=list
    ) + "\n"
