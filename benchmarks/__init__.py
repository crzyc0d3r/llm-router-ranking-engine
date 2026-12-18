"""Offline performance and quality benchmark suite for router business use cases."""

from __future__ import annotations

from .bench_use_cases import (
    SCALING_PROFILES,
    benchmark_use_case,
    main,
    run_benchmarks,
    run_scaling_checks,
)

__all__ = [
    "SCALING_PROFILES",
    "benchmark_use_case",
    "main",
    "run_benchmarks",
    "run_scaling_checks",
]
