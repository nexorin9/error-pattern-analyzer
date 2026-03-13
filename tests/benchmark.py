"""
Performance Benchmark Suite for Error Pattern Analyzer.

This module provides benchmark tests for measuring:
- Generation speed (tokens/sec)
- Memory usage peaks
- Model loading time
- Pattern extraction performance

Usage:
    python -m tests.benchmark
"""

import os
import sys
import time
import json
import threading
import tracemalloc
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from llm_client import LLMClient
except ImportError:
    LLMClient = None

try:
    from pattern_extractor import PatternExtractor
except ImportError:
    PatternExtractor = None


@dataclass
class BenchmarkResult:
    """Benchmark result data class."""
    name: str
    metric: str
    value: float
    unit: str
    timestamp: str
    details: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BenchmarkRunner:
    """Runner for performance benchmarks."""

    def __init__(self):
        self.results: List[BenchmarkResult] = []
        self.start_time: Optional[float] = None
        self.memory_snapshots: List[Any] = []

    def start_timer(self) -> float:
        """Start the timer and return start time."""
        self.start_time = time.time()
        return self.start_time

    def end_timer(self) -> float:
        """End the timer and return elapsed time in seconds."""
        if self.start_time is None:
            raise RuntimeError("Timer not started. Call start_timer() first.")
        return time.time() - self.start_time

    def start_memory_tracking(self) -> None:
        """Start tracking memory usage."""
        tracemalloc.start()

    def get_memory_snapshot(self) -> tuple:
        """Get current memory snapshot."""
        return tracemalloc.take_snapshot()

    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        current, peak = tracemalloc.get_traced_memory()
        return peak / (1024 * 1024)  # Convert to MB

    def stop_memory_tracking(self) -> None:
        """Stop tracking memory usage."""
        tracemalloc.stop()

    def record_result(
        self,
        name: str,
        metric: str,
        value: float,
        unit: str,
        details: Optional[Dict[str, Any]] = None
    ) -> BenchmarkResult:
        """Record a benchmark result."""
        result = BenchmarkResult(
            name=name,
            metric=metric,
            value=value,
            unit=unit,
            timestamp=datetime.now().isoformat(),
            details=details or {}
        )
        self.results.append(result)
        return result

    def run_benchmark(
        self,
        name: str,
        func,
        *args,
        warmup_runs: int = 1,
        repeat: int = 3,
        **kwargs
    ) -> BenchmarkResult:
        """Run a benchmark function multiple times and record results."""
        # Warmup runs to initialize caches
        for _ in range(warmup_runs):
            func(*args, **kwargs)

        # Actual runs
        run_times = []
        for i in range(repeat):
            self.start_timer()
            result = func(*args, **kwargs)
            elapsed = self.end_timer()
            run_times.append(elapsed)

        avg_time = sum(run_times) / len(run_times)
        return self.record_result(
            name=name,
            metric="time",
            value=avg_time,
            unit="seconds",
            details={
                "runs": repeat,
                "min_time": min(run_times),
                "max_time": max(run_times),
                "results": result
            }
        )

    def run_generation_benchmark(
        self,
        client: LLMClient,
        prompt: str = "What is the capital of France?",
        n_runs: int = 5,
        max_tokens: int = 128
    ) -> List[BenchmarkResult]:
        """Benchmark text generation speed."""
        results = []

        # Warmup
        if client:
            try:
                client.generate("Warmup", max_tokens=64)
            except Exception:
                pass

        for i in range(n_runs):
            self.start_timer()
            self.start_memory_tracking()

            try:
                response = client.generate(prompt, max_tokens=max_tokens) if client else ""
                elapsed = self.end_timer()

                # Calculate tokens per second (estimate)
                est_tokens = max_tokens * 0.5  # Approximate
                tps = est_tokens / elapsed if elapsed > 0 else 0

                results.append(self.record_result(
                    name="generation",
                    metric="tokens_per_second",
                    value=tps,
                    unit="tokens/s",
                    details={
                        "run": i + 1,
                        "elapsed_seconds": elapsed,
                        "estimated_tokens": est_tokens,
                        "response_length": len(response) if response else 0
                    }
                ))
            except Exception as e:
                results.append(self.record_result(
                    name="generation",
                    metric="error",
                    value=1.0,
                    unit="errors",
                    details={
                        "run": i + 1,
                        "error": str(e)
                    }
                ))

        return results

    def run_model_loading_benchmark(self) -> List[BenchmarkResult]:
        """Benchmark model loading time."""
        results = []

        if LLMClient is None:
            results.append(self.record_result(
                name="model_load",
                metric="status",
                value=0.0,
                unit="skipped",
                details={"reason": "LLMClient not available"}
            ))
            return results

        # Try different model configurations
        configs = [
            {"use_local": False, "model_name": "mistral-7b"},
            {"use_local": True, "model_name": "mistral-7b", "device": "cpu"}
        ]

        for i, config in enumerate(configs):
            self.start_timer()
            try:
                client = LLMClient(**config)
                elapsed = self.end_timer()

                results.append(self.record_result(
                    name="model_load",
                    metric="time",
                    value=elapsed,
                    unit="seconds",
                    details={
                        "config": config,
                        "success": True
                    }
                ))
            except Exception as e:
                results.append(self.record_result(
                    name="model_load",
                    metric="error",
                    value=1.0,
                    unit="errors",
                    details={
                        "config": config,
                        "error": str(e)
                    }
                ))

        return results

    def run_pattern_extraction_benchmark(
        self,
        extractor: PatternExtractor,
        prompt: str = "What is 2+2?",
        n_generations: int = 3,
        reference: str = "4"
    ) -> List[BenchmarkResult]:
        """Benchmark pattern extraction performance."""
        results = []

        if extractor is None:
            results.append(self.record_result(
                name="pattern_extraction",
                metric="status",
                value=0.0,
                unit="skipped",
                details={"reason": "PatternExtractor not available"}
            ))
            return results

        # Warmup
        try:
            extractor.detect_error_pattern(prompt, reference=reference, n_generations=2)
        except Exception:
            pass

        for i in range(3):
            self.start_timer()
            self.start_memory_tracking()

            try:
                result = extractor.detect_error_pattern(
                    prompt,
                    reference=reference,
                    n_generations=n_generations
                )
                elapsed = self.end_timer()

                results.append(self.record_result(
                    name="pattern_extraction",
                    metric="time",
                    value=elapsed,
                    unit="seconds",
                    details={
                        "n_generations": n_generations,
                        "patterns_found": len(result.get("detected_patterns", [])),
                        "hallucination_detected": result.get("hallucination_detected", False)
                    }
                ))
            except Exception as e:
                results.append(self.record_result(
                    name="pattern_extraction",
                    metric="error",
                    value=1.0,
                    unit="errors",
                    details={
                        "error": str(e)
                    }
                ))

        return results

    def run_memory_benchmark(
        self,
        client: LLMClient,
        prompt: str = "Generate a long text about AI.",
        max_tokens: int = 512
    ) -> BenchmarkResult:
        """Benchmark peak memory usage."""
        self.start_timer()
        self.start_memory_tracking()

        try:
            if client:
                response = client.generate(prompt, max_tokens=max_tokens)
            else:
                response = ""
        except Exception as e:
            response = f"Error: {e}"

        elapsed = self.end_timer()
        peak_mb = self.get_memory_usage_mb()
        self.stop_memory_tracking()

        return self.record_result(
            name="memory_usage",
            metric="peak_memory",
            value=peak_mb,
            unit="MB",
            details={
                "elapsed_seconds": elapsed,
                "response_length": len(response),
                "max_tokens": max_tokens
            }
        )

    def generate_report(self) -> Dict[str, Any]:
        """Generate a comprehensive benchmark report."""
        return {
            "timestamp": datetime.now().isoformat(),
            "results": [r.to_dict() for r in self.results],
            "summary": self._generate_summary()
        }

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary statistics from results."""
        summary = {}

        # Group results by name
        grouped: Dict[str, List[BenchmarkResult]] = {}
        for result in self.results:
            if result.name not in grouped:
                grouped[result.name] = []
            grouped[result.name].append(result)

        # Calculate stats for each group
        for name, results in grouped.items():
            metrics = [r.value for r in results]
            summary[name] = {
                "count": len(results),
                "avg": sum(metrics) / len(metrics) if metrics else 0,
                "min": min(metrics) if metrics else 0,
                "max": max(metrics) if metrics else 0
            }

        return summary


def run_all_benchmarks() -> Dict[str, Any]:
    """Run all benchmarks and return the report."""
    runner = BenchmarkRunner()

    print("=" * 60)
    print("Error Pattern Analyzer - Performance Benchmarks")
    print("=" * 60)

    # Test 1: Model Loading
    print("\n[1/4] Benchmarking model loading time...")
    load_results = runner.run_model_loading_benchmark()
    for r in load_results:
        print(f"  {r.metric}: {r.value:.2f} {r.unit}")

    # Test 2: Generation Speed
    print("\n[2/4] Benchmarking generation speed...")
    client = None
    try:
        client = LLMClient(use_local=False, model_name="mistral-7b")
    except Exception as e:
        print(f"  Warning: Could not create LLMClient: {e}")

    if client:
        gen_results = runner.run_generation_benchmark(client, n_runs=2)
        for r in gen_results:
            if r.metric == "tokens_per_second":
                print(f"  {r.name}: {r.value:.1f} {r.unit}")
    else:
        print("  Skipped: LLMClient not available")

    # Test 3: Pattern Extraction
    print("\n[3/4] Benchmarking pattern extraction...")
    extractor = None
    try:
        from llm_client import LLMClient
        client_for_extractor = LLMClient(use_local=False, model_name="mistral-7b")
        extractor = PatternExtractor(llm_client=client_for_extractor)
    except Exception as e:
        print(f"  Warning: Could not create PatternExtractor: {e}")

    if extractor:
        pattern_results = runner.run_pattern_extraction_benchmark(extractor, n_generations=2)
        for r in pattern_results:
            if r.metric == "time":
                print(f"  {r.name}: {r.value:.2f} seconds")
    else:
        print("  Skipped: PatternExtractor not available")

    # Test 4: Memory Usage
    print("\n[4/4] Benchmarking memory usage...")
    mem_result = runner.run_memory_benchmark(client, max_tokens=128)
    print(f"  Peak memory: {mem_result.value:.1f} MB")

    # Generate report
    report = runner.generate_report()
    return report


def save_report(report: Dict[str, Any], output_path: str = None) -> str:
    """Save benchmark report to JSON file."""
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "benchmark_results.json"
        )

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    return output_path


if __name__ == "__main__":
    # Run benchmarks
    report = run_all_benchmarks()

    # Save results
    output_file = save_report(report)
    print(f"\nBenchmark results saved to: {output_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    for name, stats in report["summary"].items():
        print(f"\n{name}:")
        print(f"  Count: {stats['count']}")
        print(f"  Avg:   {stats['avg']:.4f}")
        print(f"  Min:   {stats['min']:.4f}")
        print(f"  Max:   {stats['max']:.4f}")
