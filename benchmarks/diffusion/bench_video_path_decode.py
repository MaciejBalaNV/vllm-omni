# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
r"""Compare video-file decoding at two local Git revisions in one CPU process.

Run with NumPy, Pillow, PyAV, and ImageIO with FFmpeg support installed. Both
revisions use the same interpreter, dependencies, and clip. The default uses
ImageIO's configured reader. Repeat with --imageio-plugin pyav to measure the
cost of ImageIO's PyAV wrapper against direct PyAV decoding.

    python benchmarks/diffusion/bench_video_path_decode.py clip.mp4 \
        --base-ref 86b1d74d1 --candidate-ref b13145a6e --max-frames 33
"""

from __future__ import annotations

import argparse
import gc
import math
import platform
import statistics
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import NamedTuple
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = "vllm_omni/diffusion/utils/video_decode.py"


class Sample(NamedTuple):
    latency_ms: float
    gc_ms: float
    gen2_collections: int


def load_decoder(ref: str) -> tuple[str, Callable]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=REPO_ROOT,
        text=True,
        stderr=subprocess.PIPE,
    ).strip()
    filename = f"{commit}:{DECODER_PATH}"
    source = subprocess.check_output(["git", "show", filename], cwd=REPO_ROOT, text=True, stderr=subprocess.PIPE)
    module = ModuleType(f"video_decode_{commit}")
    exec(compile(source, filename, "exec"), vars(module))
    return commit, module.decode_path_video_frames


def output_signature(decode: Callable) -> tuple[tuple[int, ...], ...]:
    frames = decode()
    if not frames or any(frame.dtype.name != "uint8" or frame.ndim != 3 or frame.shape[2] != 3 for frame in frames):
        raise ValueError("Expected at least one HWC RGB uint8 frame")
    return tuple(frame.shape for frame in frames)


def measure(decode: Callable) -> Sample:
    gc_start = gc_seconds = 0.0
    gen2_collections = 0

    def report_gc(phase: str, info: dict[str, int]) -> None:
        nonlocal gc_start, gc_seconds, gen2_collections
        if phase == "start":
            gc_start = perf_counter()
        else:
            gc_seconds += perf_counter() - gc_start
            gen2_collections += info["generation"] == 2

    gc.callbacks.append(report_gc)
    try:
        start = perf_counter()
        frames = decode()
        elapsed_ms = (perf_counter() - start) * 1_000
    finally:
        gc.callbacks.remove(report_gc)
    # Release the decoded frames outside the measurement.
    del frames
    return Sample(elapsed_ms, gc_seconds * 1_000, gen2_collections)


def print_results(samples: list[list[Sample]]) -> None:
    print(f"{'revision':<10} {'p50 ms':>10} {'p95 ms':>10} {'GC ms/call':>12} {'gen2 total':>12}")
    medians = []
    for label, results in zip(("baseline", "candidate"), samples, strict=True):
        latencies = sorted(sample.latency_ms for sample in results)
        p50 = statistics.median(latencies)
        p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
        avg_gc = statistics.mean(sample.gc_ms for sample in results)
        gen2_total = sum(sample.gen2_collections for sample in results)
        medians.append(p50)
        print(f"{label:<10} {p50:>10.2f} {p95:>10.2f} {avg_gc:>12.2f} {gen2_total:>12}")
    print(f"p50 speedup (baseline / candidate) = {medians[0] / medians[1]:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path, help="Local input video")
    parser.add_argument("--base-ref", required=True, help="Git ref before the change")
    parser.add_argument("--candidate-ref", default="HEAD", help="Git ref after the change (default: HEAD)")
    parser.add_argument("--max-frames", type=int, help="Frame limit (default: decode the whole clip)")
    parser.add_argument("--keep", choices=("first", "last"), default="first")
    parser.add_argument("--warmup", type=int, default=3, help="Excluded warmup calls per revision (default: 3)")
    parser.add_argument("--iters", type=int, default=30, help="Measured calls per revision (default: 30)")
    parser.add_argument("--imageio-plugin", help="Override the ImageIO reader, for example pyav")
    args = parser.parse_args()
    clip = args.clip.resolve()
    if not clip.is_file():
        parser.error(f"Video file does not exist: {clip}")
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be nonnegative and --iters must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")

    import av
    import imageio
    import imageio.v3 as iio
    import numpy as np
    import PIL

    try:
        base_commit, baseline = load_decoder(args.base_ref)
        candidate_commit, candidate = load_decoder(args.candidate_ref)
    except subprocess.CalledProcessError as exc:
        parser.error(exc.stderr.strip())
    decoders = [partial(decode, clip, max_frames=args.max_frames, keep=args.keep) for decode in (baseline, candidate)]

    with iio.imopen(clip, "r", plugin=args.imageio_plugin) as reader:
        legacy_format = getattr(reader, "_format", None)
        reader_name = getattr(legacy_format, "name", type(reader).__name__)

    print(f"Baseline {base_commit}\nCandidate {candidate_commit}")
    print(f"Python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    print(f"PyAV {av.__version__}, ImageIO {imageio.__version__}, NumPy {np.__version__}, Pillow {PIL.__version__}")
    print(f"ImageIO reader: {reader_name} | clip: {clip} ({clip.stat().st_size} bytes)")
    print(f"keep={args.keep}, max_frames={args.max_frames}, warmup={args.warmup}, iters={args.iters}, concurrency=1")

    samples: list[list[Sample]] = [[], []]
    imiter = iio.imiter if args.imageio_plugin is None else partial(iio.imiter, plugin=args.imageio_plugin)
    with patch.object(iio, "imiter", imiter):
        base_signature, candidate_signature = map(output_signature, decoders)
        if base_signature != candidate_signature:
            raise SystemExit("Decoders returned different frame counts or shapes")
        print(f"Both returned {len(base_signature)} RGB uint8 frames (first frame HWC: {base_signature[0]})")

        for iteration in range(args.warmup + args.iters):
            # Alternate which revision runs first to distribute order effects.
            order = (0, 1) if iteration % 2 == 0 else (1, 0)
            for index in order:
                if iteration < args.warmup:
                    decoders[index]()
                else:
                    samples[index].append(measure(decoders[index]))

    print_results(samples)


if __name__ == "__main__":
    main()
