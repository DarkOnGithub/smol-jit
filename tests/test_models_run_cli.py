from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from references.models.run import build_parser


def test_gpu_device_is_opt_in_and_cpu_remains_default() -> None:
    parser = build_parser()
    assert parser.parse_args([]).device == "cpu"
    assert parser.parse_args(["--device", "gpu"]).device == "gpu"


def test_cli_rejects_unknown_device_at_argument_boundary() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--device", "tpu"])
