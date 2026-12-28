"""VRAM-aware Ollama model recommendations for laptop GPUs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TextIO

# Leave room for the Windows desktop compositor, CUDA context, and KV cache.
HEADROOM_GB = 0.75
DEFAULT_VRAM_GB = 8.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params: str
    quantization: str
    vram_gb: float
    default_ctx: int
    max_ctx: int
    role: str
    notes: str


@dataclass(frozen=True)
class Recommendation:
    name: str
    params: str
    quantization: str
    vram_gb: float
    num_ctx: int
    role: str
    fits: bool
    notes: str


CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="llama3.2:1b",
        params="1B",
        quantization="Q4_K_M",
        vram_gb=1.3,
        default_ctx=8192,
        max_ctx=16384,
        role="chat",
        notes="Fastest option when VRAM is tight or the GPU is also driving a display.",
    ),
    ModelSpec(
        name="llama3.2:3b",
        params="3B",
        quantization="Q4_K_M",
        vram_gb=2.4,
        default_ctx=8192,
        max_ctx=16384,
        role="chat",
        notes="Comfortable daily driver on 8 GB VRAM with a large context window.",
    ),
    ModelSpec(
        name="qwen2.5:3b-instruct",
        params="3B",
        quantization="Q4_K_M",
        vram_gb=2.3,
        default_ctx=8192,
        max_ctx=16384,
        role="chat",
        notes="Strong small instruct model; useful when 7B context would spill.",
    ),
    ModelSpec(
        name="qwen2.5:7b-instruct-q4_K_M",
        params="7B",
        quantization="Q4_K_M",
        vram_gb=4.7,
        default_ctx=4096,
        max_ctx=8192,
        role="chat",
        notes="Best general 7B fit for an 8 GB laptop GPU at 4k context.",
    ),
    ModelSpec(
        name="mistral:7b-instruct-q4_K_M",
        params="7B",
        quantization="Q4_K_M",
        vram_gb=4.4,
        default_ctx=4096,
        max_ctx=8192,
        role="chat",
        notes="Solid instruct model; slightly smaller footprint than Qwen 7B Q4.",
    ),
    ModelSpec(
        name="deepseek-r1:7b",
        params="7B",
        quantization="Q4_K_M",
        vram_gb=4.7,
        default_ctx=4096,
        max_ctx=8192,
        role="reason",
        notes="Reasoning model. Keep num_ctx at 4096 so chain-of-thought stays on GPU.",
    ),
    ModelSpec(
        name="nomic-embed-text",
        params="137M",
        quantization="F16",
        vram_gb=0.4,
        default_ctx=2048,
        max_ctx=8192,
        role="embed",
        notes="Local embedding model for the offline RAG index.",
    ),
    ModelSpec(
        name="llama3.1:8b-instruct-q4_K_M",
        params="8B",
        quantization="Q4_K_M",
        vram_gb=5.0,
        default_ctx=4096,
        max_ctx=8192,
        role="chat",
        notes="Fits 8 GB at 4k context if the desktop is not using much VRAM.",
    ),
    ModelSpec(
        name="qwen2.5:14b-instruct-q4_K_M",
        params="14B",
        quantization="Q4_K_M",
        vram_gb=9.0,
        default_ctx=2048,
        max_ctx=4096,
        role="chat",
        notes="Needs more than 8 GB VRAM for full GPU offload.",
    ),
    ModelSpec(
        name="llama3.1:70b-instruct-q4_K_M",
        params="70B",
        quantization="Q4_K_M",
        vram_gb=40.0,
        default_ctx=2048,
        max_ctx=4096,
        role="chat",
        notes="Desktop/server class. Will not stay resident on an 8 GB laptop GPU.",
    ),
)


def parse_nvidia_smi_memory(output: str) -> float | None:
    """Parse `nvidia-smi --query-gpu=memory.total` CSV output into GiB."""
    values: list[float] = []
    for raw_line in output.splitlines():
        line = raw_line.strip().lower().replace("mib", "").replace("mb", "").strip()
        if not line or line.startswith("memory"):
            continue
        token = line.split(",")[0].strip()
        try:
            mib = float(token)
        except ValueError:
            continue
        if mib > 0:
            values.append(mib)
    if not values:
        return None
    # Laptop reports often show 8188 MiB for an "8 GB" part.
    return round(max(values) / 1024.0, 2)


def detect_vram_gb(
    runner: Callable[[Sequence[str]], str] | None = None,
) -> float | None:
    """Return the largest NVIDIA GPU memory size in GiB, if nvidia-smi works."""
    command = [
        "nvidia-smi",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        if runner is not None:
            output = runner(command)
        else:
            if shutil.which("nvidia-smi") is None:
                return None
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = completed.stdout
    except (OSError, subprocess.SubprocessError, TimeoutError):
        return None
    return parse_nvidia_smi_memory(output)


def suggested_ctx(spec: ModelSpec, vram_gb: float) -> int:
    """Return the catalog context window that stays comfortable on this GPU."""
    leftover = vram_gb - spec.vram_gb - HEADROOM_GB
    if leftover < 0:
        return min(spec.default_ctx, 2048)
    return spec.default_ctx


def fits_gpu(spec: ModelSpec, vram_gb: float) -> bool:
    return spec.vram_gb + HEADROOM_GB <= vram_gb + 0.05


def recommend(vram_gb: float, *, include_unfit: bool = False) -> list[Recommendation]:
    if vram_gb <= 0:
        raise ValueError("vram_gb must be positive")

    rows: list[Recommendation] = []
    for spec in CATALOG:
        fits = fits_gpu(spec, vram_gb)
        if not fits and not include_unfit:
            continue
        rows.append(
            Recommendation(
                name=spec.name,
                params=spec.params,
                quantization=spec.quantization,
                vram_gb=spec.vram_gb,
                num_ctx=suggested_ctx(spec, vram_gb) if fits else spec.default_ctx,
                role=spec.role,
                fits=fits,
                notes=spec.notes,
            )
        )
    rows.sort(key=lambda item: (not item.fits, item.role != "chat", item.vram_gb, item.name))
    return rows


def format_recommendations(vram_gb: float, rows: Sequence[Recommendation]) -> str:
    lines = [
        f"VRAM budget: {vram_gb:.1f} GiB  ·  headroom reserved: {HEADROOM_GB:.2f} GiB",
        "",
        f"{'Model':<34} {'Quant':<8} {'VRAM':>6} {'num_ctx':>8} {'Role':<7} Fit",
        "-" * 78,
    ]
    for row in rows:
        fit = "yes" if row.fits else "no"
        lines.append(
            f"{row.name:<34} {row.quantization:<8} {row.vram_gb:>5.1f}G {row.num_ctx:>8} {row.role:<7} {fit}"
        )
        lines.append(f"  {row.notes}")
    if not rows:
        lines.append("No catalog models fit this VRAM budget.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ollama-local-llm recommend",
        description="Recommend Ollama models and context windows that fit GPU VRAM.",
    )
    parser.add_argument(
        "--vram-gb",
        type=float,
        help="GPU memory in GiB. Defaults to nvidia-smi detection, then 8.",
    )
    parser.add_argument(
        "--include-unfit",
        action="store_true",
        help="Also list catalog models that will not stay fully on GPU.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def resolve_vram_gb(explicit: float | None, detector: Callable[[], float | None] | None = None) -> tuple[float, str]:
    if explicit is not None:
        return explicit, "flag"
    detect = detector or detect_vram_gb
    detected = detect()
    if detected is not None:
        return detected, "nvidia-smi"
    return DEFAULT_VRAM_GB, "default"


def main(
    argv: list[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    detector: Callable[[], float | None] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    try:
        vram_gb, source = resolve_vram_gb(args.vram_gb, detector=detector)
        rows = recommend(vram_gb, include_unfit=args.include_unfit)
    except ValueError as exc:
        print(str(exc), file=stderr)
        return 2

    if args.json:
        payload = {
            "vram_gb": vram_gb,
            "source": source,
            "headroom_gb": HEADROOM_GB,
            "models": [asdict(row) for row in rows],
        }
        print(json.dumps(payload, indent=2), file=stdout)
        return 0

    print(f"Source: {source}", file=stdout)
    print(format_recommendations(vram_gb, rows), file=stdout)
    return 0
