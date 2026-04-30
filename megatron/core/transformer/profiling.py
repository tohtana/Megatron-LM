# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Small opt-in profiling helpers for Transformer internals."""

from __future__ import annotations

import copy
import os
import time
from contextlib import contextmanager
from typing import Any

import torch

NVTX_RANGE_PREFIX = "attn_moe_block::"

ATTENTION_BLOCK_NAMES = (
    "A0_qkv",
    "A1_rotary",
    "A2_core_attention",
    "A3_output_projection",
)
MOE_BLOCK_NAMES = (
    "M0_router",
    "M1_dispatch_preprocess",
    "M2_token_dispatch",
    "M3_dispatch_postprocess",
    "M4_experts",
    "M5_combine_preprocess",
    "M6_token_combine",
)
PROFILE_BLOCK_NAMES = (*ATTENTION_BLOCK_NAMES, *MOE_BLOCK_NAMES)

_ENV_ENABLED = "MEGATRON_ATTN_MOE_BLOCK_PROFILE"
_ENV_COLLECT_STATS = "MEGATRON_ATTN_MOE_BLOCK_PROFILE_STATS"


def _env_enabled(name: str) -> bool:
    value = os.getenv(name)
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


_enabled = _env_enabled(_ENV_ENABLED)
_collect_stats = _env_enabled(_ENV_COLLECT_STATS)
_collect_cuda_timing = True
_collect_memory = True
_block_stats: dict[str, dict[str, Any]] = {}


def set_block_profiling(
    enabled: bool,
    *,
    collect_stats: bool | None = None,
    collect_cuda_timing: bool | None = None,
    collect_memory: bool | None = None,
) -> None:
    """Enable or disable profiling ranges in the current Python process."""

    global _enabled, _collect_stats, _collect_cuda_timing, _collect_memory
    _enabled = bool(enabled)
    if collect_stats is not None:
        _collect_stats = bool(collect_stats)
    if collect_cuda_timing is not None:
        _collect_cuda_timing = bool(collect_cuda_timing)
    if collect_memory is not None:
        _collect_memory = bool(collect_memory)


def reset_block_stats() -> None:
    """Clear collected per-block timing and memory stats."""

    _block_stats.clear()


def get_block_stats(*, reset: bool = False) -> dict[str, dict[str, Any]]:
    """Return collected per-block stats from the current Python process."""

    result: dict[str, dict[str, Any]] = {}
    for block_name, stats in _block_stats.items():
        count = int(stats.get("count", 0))
        copied = copy.deepcopy(stats)
        if count > 0:
            wall_total = copied.get("forward_wall_ms_total")
            cuda_total = copied.get("forward_cuda_ms_total")
            copied["forward_wall_ms_mean"] = (
                None if wall_total is None else float(wall_total) / count
            )
            copied["forward_cuda_ms_mean"] = (
                None if cuda_total is None else float(cuda_total) / count
            )
        result[block_name] = copied
    if reset:
        reset_block_stats()
    return result


def get_profile_block_names() -> tuple[str, ...]:
    """Return the stable ordered block names emitted by this helper."""

    return PROFILE_BLOCK_NAMES


def _record_stats(
    block_name: str,
    *,
    wall_ms: float,
    cuda_ms: float | None,
    peak_allocated_bytes: int | None,
    peak_reserved_bytes: int | None,
) -> None:
    stats = _block_stats.setdefault(
        block_name,
        {
            "count": 0,
            "forward_wall_ms_total": 0.0,
            "forward_cuda_ms_total": None,
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
        },
    )
    stats["count"] = int(stats["count"]) + 1
    stats["forward_wall_ms_total"] = float(stats["forward_wall_ms_total"]) + wall_ms
    if cuda_ms is not None:
        if stats["forward_cuda_ms_total"] is None:
            stats["forward_cuda_ms_total"] = 0.0
        stats["forward_cuda_ms_total"] = float(stats["forward_cuda_ms_total"]) + cuda_ms
    if peak_allocated_bytes is not None:
        previous = stats["peak_allocated_bytes"]
        stats["peak_allocated_bytes"] = (
            peak_allocated_bytes if previous is None else max(int(previous), peak_allocated_bytes)
        )
    if peak_reserved_bytes is not None:
        previous = stats["peak_reserved_bytes"]
        stats["peak_reserved_bytes"] = (
            peak_reserved_bytes if previous is None else max(int(previous), peak_reserved_bytes)
        )


@contextmanager
def profile_block(block_name: str):
    """Emit an NVTX/record_function range and optionally collect block stats."""

    if not _enabled:
        yield
        return

    label = f"{NVTX_RANGE_PREFIX}{block_name}"
    pushed_nvtx = False
    collect_stats = _collect_stats
    cuda_available = torch.cuda.is_available()
    start_event = None
    end_event = None
    device = None

    with torch.profiler.record_function(label):
        if cuda_available:
            try:
                torch.cuda.nvtx.range_push(label)
                pushed_nvtx = True
            except Exception:
                pushed_nvtx = False
        if collect_stats:
            start_s = time.perf_counter()
            if cuda_available:
                device = torch.cuda.current_device()
                if _collect_memory:
                    torch.cuda.reset_peak_memory_stats(device)
                if _collect_cuda_timing:
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(torch.cuda.current_stream(device))
        try:
            yield
        finally:
            cuda_ms = None
            peak_allocated = None
            peak_reserved = None
            if collect_stats:
                if cuda_available and start_event is not None and end_event is not None:
                    end_event.record(torch.cuda.current_stream(device))
                    end_event.synchronize()
                    cuda_ms = float(start_event.elapsed_time(end_event))
                wall_ms = (time.perf_counter() - start_s) * 1000.0
                if cuda_available and device is not None and _collect_memory:
                    peak_allocated = int(torch.cuda.max_memory_allocated(device))
                    peak_reserved = int(torch.cuda.max_memory_reserved(device))
                _record_stats(
                    block_name,
                    wall_ms=wall_ms,
                    cuda_ms=cuda_ms,
                    peak_allocated_bytes=peak_allocated,
                    peak_reserved_bytes=peak_reserved,
                )
            if pushed_nvtx:
                torch.cuda.nvtx.range_pop()
