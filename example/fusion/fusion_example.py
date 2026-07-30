"""Structural examples for the minimal implicit-fusion scheduler.

The examples count graph and RangeKernel structure only.  They do not execute a
kernel: a requested output gets a boundary, and a producer below that boundary
is fused simply by being absent as a materialized buffer.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from collections import Counter
from math import sqrt
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table

from fusion_common import (
    limits_from_cli,
    schedule_summary,
    tinygrad_available,
    tinygrad_metrics,
    tinygrad_tensor,
)

from core import Tensor  # noqa: E402
from core.tensor import where  # noqa: E402
from schedule import KernelLimits  # noqa: E402


def _f(name: str, shape: tuple[int, ...]) -> Tensor:
    return Tensor.input(name, shape, dtype="float32")


def linear_bias_gelu() -> Tensor:
    x, weight, bias = _f("mlp_x", (2, 8)), _f("mlp_w", (16, 8)), _f("mlp_b", (16,))
    return (x.matmul(weight.transpose(1, 0)) + bias).gelu()


def softmax() -> Tensor:
    return _f("softmax_x", (4, 16)).softmax()


def rmsnorm() -> Tensor:
    x, weight = _f("rms_x", (2, 8)), _f("rms_w", (8,))
    return x * ((x * x).mean(axis=-1, keepdims=True) + 1e-6).rsqrt() * weight


def layernorm() -> Tensor:
    x, weight, bias = _f("ln_x", (2, 8)), _f("ln_w", (8,)), _f("ln_b", (8,))
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / (variance + 1e-5).sqrt() * weight + bias


def attention() -> Tensor:
    query, key, value = _f("q", (2, 4, 8)), _f("k", (2, 4, 8)), _f("v", (2, 4, 8))
    scores = query.matmul(key.transpose(-2, -1)) * (1.0 / sqrt(8))
    return scores.softmax().matmul(value)


def masked_attention() -> Tensor:
    query, key, value = _f("mq", (1, 4, 8)), _f("mk", (1, 4, 8)), _f("mv", (1, 4, 8))
    rows = Tensor.arange(4).reshape(1, 4, 1)
    cols = Tensor.arange(4).reshape(1, 1, 4)
    scores = query.matmul(key.transpose(-2, -1)) * (1.0 / sqrt(8))
    masked = where(cols <= rows, scores, -float("inf"))
    return masked.softmax().matmul(value)


def elementwise_fanout() -> tuple[Tensor, Tensor]:
    x = _f("fanout_x", (4, 8))
    shared = (x + 1).relu()
    return shared * 2, shared + 3


def broadcast_view_chain() -> Tensor:
    x, bias = _f("view_x", (2, 3, 4)), _f("view_bias", (4,))
    return (x.reshape(6, 4) + bias).reshape(2, 3, 4).permute(0, 2, 1).exp()


def multi_reduction_epilogue() -> Tensor:
    x, y = _f("multi_x", (2, 3, 4)), _f("multi_y", (2, 3, 4))
    left = (x * x).sum(axis=1)
    right = (y + 1).sum(axis=1)
    return (left + right).relu()


def incompatible_fanout() -> tuple[Tensor, Tensor]:
    """One shared matrix producer demanded by row and column reductions."""
    producer = _f("incompatible_matrix", (2, 3)) + 1
    return producer.sum(1), producer.max(0)


def transformer_fragment() -> tuple[Tensor, Tensor]:
    x = _f("block_x", (2, 4, 8))
    wq, wk, wv, wo = (_f(name, (8, 8)) for name in ("wq", "wk", "wv", "wo"))
    w1, w2 = _f("w1", (16, 8)), _f("w2", (8, 16))
    q = x.matmul(wq.transpose(1, 0))
    k = x.matmul(wk.transpose(1, 0))
    v = x.matmul(wv.transpose(1, 0))
    attn = (q.matmul(k.transpose(-2, -1)) * (1.0 / sqrt(8))).softmax().matmul(v)
    projected = attn.matmul(wo.transpose(1, 0))
    mlp = x.matmul(w1.transpose(1, 0)).gelu().matmul(w2.transpose(1, 0))
    return projected, mlp


def _tiny_rmsnorm(x: Any, weight: Any) -> Any:
    return x * ((x * x).mean(axis=-1, keepdim=True) + 1e-6).sqrt().reciprocal() * weight


def _tiny_cases() -> dict[str, Callable[[], Any]]:
    if not tinygrad_available():
        return {}
    T = tinygrad_tensor()
    cases: dict[str, Callable[[], Any]] = {
        "linear_bias_gelu": lambda: (
            T.empty(2, 8) @ T.empty(16, 8).transpose(1, 0) + T.empty(16)
        ).gelu(),
        "softmax": lambda: T.empty(4, 16).softmax(),
        "rmsnorm": lambda: _tiny_rmsnorm(T.empty(2, 8), T.empty(8)),
    }

    def tiny_layernorm() -> Any:
        x, weight, bias = T.empty(2, 8), T.empty(8), T.empty(8)
        mean = x.mean(axis=-1, keepdim=True)
        centered = x - mean
        variance = (centered * centered).mean(axis=-1, keepdim=True)
        return centered / (variance + 1e-5).sqrt() * weight + bias

    def tiny_attention() -> Any:
        q, k, v = T.empty(2, 4, 8), T.empty(2, 4, 8), T.empty(2, 4, 8)
        return ((q @ k.transpose(-2, -1)) * (1.0 / sqrt(8))).softmax() @ v

    def tiny_masked_attention() -> Any:
        q, k, v = T.empty(1, 4, 8), T.empty(1, 4, 8), T.empty(1, 4, 8)
        rows, cols = T.arange(4).reshape(1, 4, 1), T.arange(4).reshape(1, 1, 4)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / sqrt(8))
        return (cols <= rows).where(scores, -float("inf")).softmax() @ v

    def tiny_transformer() -> tuple[Any, Any]:
        x = T.empty(2, 4, 8)
        wq, wk, wv, wo = (T.empty(8, 8) for _ in range(4))
        w1, w2 = T.empty(16, 8), T.empty(8, 16)
        q, k, v = x @ wq.transpose(1, 0), x @ wk.transpose(1, 0), x @ wv.transpose(1, 0)
        attn = ((q @ k.transpose(-2, -1)) * (1.0 / sqrt(8))).softmax() @ v
        return attn @ wo.transpose(1, 0), (
            x @ w1.transpose(1, 0)
        ).gelu() @ w2.transpose(1, 0)

    def tiny_fanout() -> tuple[Any, Any]:
        shared = (T.empty(4, 8) + 1).relu()
        return shared * 2, shared + 3

    def tiny_incompatible_fanout() -> tuple[Any, Any]:
        producer = T.empty(2, 3) + 1
        return producer.sum(axis=1), producer.max(axis=0)

    cases.update(
        {
            "layernorm": tiny_layernorm,
            "attention": tiny_attention,
            "masked_attention": tiny_masked_attention,
            "elementwise_fanout": tiny_fanout,
            "incompatible_fanout": tiny_incompatible_fanout,
            "broadcast_view_chain": lambda: (
                (T.empty(2, 3, 4).reshape(6, 4) + T.empty(4))
                .reshape(2, 3, 4)
                .permute(0, 2, 1)
                .exp()
            ),
            "multi_reduction_epilogue": lambda: (
                ((x := T.empty(2, 3, 4)) * x).sum(axis=1)
                + (T.empty(2, 3, 4) + 1).sum(axis=1)
            ).relu(),
            "transformer_fragment": tiny_transformer,
        }
    )
    return cases


CASES: tuple[tuple[str, Callable[[], Tensor | tuple[Tensor, ...]]], ...] = (
    ("linear_bias_gelu", linear_bias_gelu),
    ("softmax", softmax),
    ("rmsnorm", rmsnorm),
    ("layernorm", layernorm),
    ("attention", attention),
    ("masked_attention", masked_attention),
    ("elementwise_fanout", elementwise_fanout),
    ("incompatible_fanout", incompatible_fanout),
    ("broadcast_view_chain", broadcast_view_chain),
    ("multi_reduction_epilogue", multi_reduction_epilogue),
    ("transformer_fragment", transformer_fragment),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tinygrad", action="store_true")
    parser.add_argument("--render-ir", action="store_true")
    parser.add_argument(
        "--details",
        action="store_true",
        help="Show graph, buffer, range, and reduction counts in a secondary table.",
    )
    parser.add_argument(
        "--max-inputs",
        type=int,
        default=0,
        help="Constrained-profile input limit; 0 disables it (default: disabled).",
    )
    parser.add_argument(
        "--max-complexity",
        type=int,
        default=256,
        help="Constrained-profile expression limit; 0 disables it (default: 256).",
    )
    args = parser.parse_args()
    constrained_limits = limits_from_cli(args.max_inputs, args.max_complexity)
    tiny_cases = {} if args.no_tinygrad else _tiny_cases()
    console = Console()
    primary = Table(
        title="Fusion examples — structural kernel counts",
        box=box.SIMPLE,
        expand=False,
        padding=(0, 1),
    )
    primary.add_column("Case", no_wrap=True)
    primary.add_column("Unlimited", justify="right", no_wrap=True)
    primary.add_column("Limited", justify="right", no_wrap=True)
    primary.add_column("tinygrad", justify="right", no_wrap=True)
    rows: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
    for name, builder in CASES:
        outputs = builder()
        tiny: dict[str, int | str] = (
            {"kernels": "skipped", "uops": "skipped", "no_fusion": "skipped"}
            if args.no_tinygrad
            else tinygrad_metrics(tiny_cases[name]())
        )
        unlimited = schedule_summary(outputs, limits=KernelLimits())
        constrained = schedule_summary(builder(), limits=constrained_limits)
        rows.append((name, unlimited, constrained, str(tiny["kernels"])))
        primary.add_row(
            name,
            str(unlimited["kernels"]),
            str(constrained["kernels"]),
            str(tiny["kernels"]),
        )
    console.print(primary)

    noteworthy = Table(
        title="Materialization details (noteworthy cases)",
        box=box.SIMPLE,
        expand=False,
        padding=(0, 1),
    )
    noteworthy.add_column("Case", no_wrap=True)
    noteworthy.add_column("Limited change", no_wrap=True)
    noteworthy.add_column("Boundary reasons", overflow="fold")
    has_noteworthy = False
    for name, unlimited, constrained, _ in rows:
        unlimited_reasons = Counter(
            boundary.reason.name for boundary in unlimited["schedule"].boundaries
        )
        constrained_reasons = Counter(
            boundary.reason.name for boundary in constrained["schedule"].boundaries
        )
        non_requested = any(
            reason != "REQUESTED_OUTPUT" for reason in constrained_reasons
        )
        changed = unlimited["kernels"] != constrained["kernels"]
        if not (non_requested or changed):
            continue
        has_noteworthy = True
        noteworthy.add_row(
            name,
            f"{unlimited['kernels']} -> {constrained['kernels']}"
            if changed
            else "unchanged",
            f"unlimited: {_reason_text(unlimited_reasons)}\n"
            f"limited: {_reason_text(constrained_reasons)}",
        )
    if has_noteworthy:
        console.print(noteworthy)

    if args.details:
        details = Table(
            title="Structural details (unlimited / limited)",
            box=box.SIMPLE,
            expand=False,
            padding=(0, 1),
        )
        details.add_column("Case", no_wrap=True)
        for heading in ("Graph nodes", "Inputs", "Outputs", "Ranges", "Reduce"):
            details.add_column(heading, justify="right", overflow="fold")
        for name, unlimited, constrained, _ in rows:
            details.add_row(
                name,
                _pair(unlimited["graph_nodes"], constrained["graph_nodes"]),
                _pair(unlimited["inputs"], constrained["inputs"]),
                _pair(unlimited["outputs"], constrained["outputs"]),
                _pair(unlimited["ranges"], constrained["ranges"]),
                _pair(unlimited["reductions"], constrained["reductions"]),
            )
        console.print(details)

    if args.render_ir:
        for name, unlimited, constrained, _ in rows:
            console.print(f"\n{name} — smol_unlimited", style=None)
            console.print(unlimited["schedule"].render(), markup=False)
            console.print(f"{name} — smol_constrained", style=None)
            console.print(constrained["schedule"].render(), markup=False)
    console.print(
        "Unlimited is fusion potential; Limited uses illustrative deterministic limits. "
        "tinygrad is a separate scheduler count, not a direct performance comparison."
    )


def _pair(unlimited: object, limited: object) -> str:
    return str(unlimited) if unlimited == limited else f"{unlimited}/{limited}"


def _reason_text(reasons: Counter[str]) -> str:
    return (
        ", ".join(f"{reason}:{count}" for reason, count in sorted(reasons.items()))
        or "-"
    )


if __name__ == "__main__":
    main()
