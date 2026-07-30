"""Count structural fusion for a small, concrete Qwen-like logits graph."""

from __future__ import annotations

import argparse
from math import sqrt
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table

from fusion_common import (  # noqa: E402
    limits_from_cli,
    schedule_summary,
    tinygrad_metrics,
    tinygrad_tensor,
)
from core import Tensor  # noqa: E402
from schedule import KernelLimits  # noqa: E402


BATCH = 1
HIDDEN = 16
HEADS = 2
HEAD_DIM = HIDDEN // HEADS
MLP = 32


def _rmsnorm(x: Tensor, weight: Tensor) -> Tensor:
    return x * ((x * x).mean(axis=-1, keepdims=True) + 1e-6).rsqrt() * weight


def build_qwen_like_logits(*, layers: int, seq_len: int, vocab: int) -> Tensor:
    """Build concrete attention/MLP transformer layers followed by logits."""
    hidden = Tensor.input("qwen_x", (BATCH, seq_len, HIDDEN), dtype="float32")
    for layer in range(layers):
        prefix = f"qwen_{layer}"
        normed = _rmsnorm(
            hidden, Tensor.input(f"{prefix}_ln1", (HIDDEN,), dtype="float32")
        )
        q = normed.matmul(
            Tensor.input(f"{prefix}_q", (HIDDEN, HIDDEN), dtype="float32").transpose(
                1, 0
            )
        )
        k = normed.matmul(
            Tensor.input(f"{prefix}_k", (HIDDEN, HIDDEN), dtype="float32").transpose(
                1, 0
            )
        )
        v = normed.matmul(
            Tensor.input(f"{prefix}_v", (HIDDEN, HIDDEN), dtype="float32").transpose(
                1, 0
            )
        )
        q = q.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        k = k.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        v = v.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        attention = (
            (q.matmul(k.transpose(-2, -1)) * (1.0 / sqrt(HEAD_DIM))).softmax().matmul(v)
        )
        attention = attention.permute(0, 2, 1, 3).reshape(BATCH, seq_len, HIDDEN)
        attention = attention.matmul(
            Tensor.input(f"{prefix}_o", (HIDDEN, HIDDEN), dtype="float32").transpose(
                1, 0
            )
        )
        residual = hidden + attention
        mlp_input = _rmsnorm(
            residual, Tensor.input(f"{prefix}_ln2", (HIDDEN,), dtype="float32")
        )
        gate = mlp_input.matmul(
            Tensor.input(f"{prefix}_gate", (MLP, HIDDEN), dtype="float32").transpose(
                1, 0
            )
        ).silu()
        up = mlp_input.matmul(
            Tensor.input(f"{prefix}_up", (MLP, HIDDEN), dtype="float32").transpose(1, 0)
        )
        hidden = residual + (gate * up).matmul(
            Tensor.input(f"{prefix}_down", (HIDDEN, MLP), dtype="float32").transpose(
                1, 0
            )
        )
    return hidden.matmul(
        Tensor.input("qwen_lm_head", (vocab, HIDDEN), dtype="float32").transpose(1, 0)
    )


def _tiny_rmsnorm(x: Any, weight: Any) -> Any:
    return x * ((x * x).mean(axis=-1, keepdim=True) + 1e-6).sqrt().reciprocal() * weight


def tinygrad_qwen_like_logits(*, layers: int, seq_len: int, vocab: int) -> Any:
    """Build the same concrete graph with tinygrad, without realizing it."""
    T = tinygrad_tensor()
    hidden = T.empty(BATCH, seq_len, HIDDEN)
    for _ in range(layers):
        normed = _tiny_rmsnorm(hidden, T.empty(HIDDEN))
        q = normed @ T.empty(HIDDEN, HIDDEN).transpose(1, 0)
        k = normed @ T.empty(HIDDEN, HIDDEN).transpose(1, 0)
        v = normed @ T.empty(HIDDEN, HIDDEN).transpose(1, 0)
        q = q.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        k = k.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        v = v.reshape(BATCH, seq_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        attention = (q @ k.transpose(-2, -1) * (1.0 / sqrt(HEAD_DIM))).softmax() @ v
        attention = attention.permute(0, 2, 1, 3).reshape(BATCH, seq_len, HIDDEN)
        attention = attention @ T.empty(HIDDEN, HIDDEN).transpose(1, 0)
        residual = hidden + attention
        mlp_input = _tiny_rmsnorm(residual, T.empty(HIDDEN))
        gate = (mlp_input @ T.empty(MLP, HIDDEN).transpose(1, 0)).silu()
        up = mlp_input @ T.empty(MLP, HIDDEN).transpose(1, 0)
        hidden = residual + (gate * up) @ T.empty(HIDDEN, MLP).transpose(1, 0)
    return hidden @ T.empty(vocab, HIDDEN).transpose(1, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument(
        "--no-tinygrad",
        action="store_true",
        help="Skip building and scheduling the tinygrad comparison graph.",
    )
    parser.add_argument(
        "--no-constrained",
        action="store_true",
        help="Skip the limited-profile smol reschedule.",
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
        default=1024,
        help="Constrained-profile expression limit; 0 disables it (default: 1024).",
    )
    args = parser.parse_args()
    if args.layers <= 0 or args.seq_len <= 0 or args.vocab <= 0:
        parser.error("layers, seq-len, and vocab must be positive")

    console = Console()
    constrained_limits = limits_from_cli(args.max_inputs, args.max_complexity)
    with console.status("Scheduling smol unlimited graph..."):
        logits = build_qwen_like_logits(
            layers=args.layers, seq_len=args.seq_len, vocab=args.vocab
        )
        unlimited = schedule_summary(logits, limits=KernelLimits())

    if args.no_constrained:
        constrained: dict[str, Any] | None = None
    elif (
        constrained_limits.max_inputs is None
        and constrained_limits.max_complexity is None
    ):
        constrained = unlimited
    else:
        with console.status("Scheduling smol limited graph..."):
            constrained = schedule_summary(
                build_qwen_like_logits(
                    layers=args.layers, seq_len=args.seq_len, vocab=args.vocab
                ),
                limits=constrained_limits,
            )

    if args.no_tinygrad:
        tiny: dict[str, int | str] = {
            "kernels": "skipped",
            "uops": "skipped",
            "no_fusion": "skipped",
        }
    elif tinygrad_tensor() is None:
        tiny = {"kernels": "n/a", "uops": "n/a", "no_fusion": "n/a"}
    else:
        with console.status("Building and scheduling tinygrad comparison..."):
            tiny = tinygrad_metrics(
                tinygrad_qwen_like_logits(
                    layers=args.layers, seq_len=args.seq_len, vocab=args.vocab
                )
            )

    tiny_kernels = tiny["kernels"]
    tiny_ratio = (
        f"{int(tiny['no_fusion']) / int(tiny_kernels):.1f}"
        if isinstance(tiny_kernels, int)
        and tiny_kernels
        and isinstance(tiny["no_fusion"], int)
        else "-"
    )
    tiny_reason = f"no_fusion={tiny['no_fusion']}"
    if tiny_ratio != "-":
        tiny_reason += f" ({tiny_ratio}/kernel)"
    console.print(
        f"Qwen-like structural count  shape={logits.shape}  graph_nodes={unlimited['graph_nodes']}"
    )
    table = Table(
        title=f"layers={args.layers}  seq_len={args.seq_len}  vocab={args.vocab}",
        box=box.SIMPLE,
        expand=False,
        padding=(0, 1),
    )
    table.add_column("Policy", no_wrap=True)
    table.add_column("Kernels", justify="right", no_wrap=True)
    table.add_column("Boundaries / UOps", justify="right", no_wrap=True)
    table.add_column("Reasons / no-fusion", overflow="fold")
    table.add_row(
        "Smol unlimited",
        str(unlimited["kernels"]),
        str(unlimited["boundaries"]),
        unlimited["boundary_reasons"],
    )
    table.add_row(
        "Smol limited",
        "skipped" if constrained is None else str(constrained["kernels"]),
        "skipped" if constrained is None else str(constrained["boundaries"]),
        "skipped" if constrained is None else constrained["boundary_reasons"],
    )
    table.add_row(
        "tinygrad scheduler",
        str(tiny["kernels"]),
        str(tiny["uops"]),
        tiny_reason,
    )
    console.print(table)
    console.print(
        "Unlimited is fusion potential; constrained uses an illustrative deterministic "
        "limit, not backend tuning. Tinygrad counts are separate scheduler counts, "
        "not direct performance equivalents. No RangeKernel is executed."
    )


if __name__ == "__main__":
    main()
