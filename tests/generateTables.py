#!/usr/bin/env python3
"""Plots LCS performance for all 4 variants from the CSVs testScript.sh writes:
results_sequentialBase.csv, results_naiveParallel.csv, results_naiveMpi.csv,
results_parallelMpi.csv.

Usage: generateTables.py [results_dir] [plots_dir]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe categorical palette, assigned in fixed order.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]


def load_csv(path, casts):
    if not path.exists():
        return None
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: cast(row[k]) for k, cast in casts.items()})
    return rows


def load_sequential_baseline(results_dir):
    rows = load_csv(results_dir / "results_sequentialBase.csv",
                     {"size": int, "score": int, "time": float})
    if not rows:
        return None
    return {r["size"]: r["time"] for r in rows}


def plot_omp_only_variant(rows, seq_baseline, out_dir, prefix, label, threads_caption):
    sizes = sorted({r["size"] for r in rows})
    threads = sorted({r["threads"] for r in rows})
    by_key = {(r["threads"], r["size"]): r for r in rows}

    fig, ax = plt.subplots(figsize=(7, 5))
    if seq_baseline:
        seq_times = [seq_baseline[s] for s in sizes if s in seq_baseline]
        ax.plot(sizes, seq_times, marker="o", linewidth=2, color=PALETTE[0], label="Sequential")
    for i, t in enumerate(threads):
        par_times = [by_key[(t, s)]["time"] for s in sizes]
        ax.plot(sizes, par_times, marker="o", linewidth=2,
                color=PALETTE[(i + 1) % len(PALETTE)], label=f"{label} ({t} threads)")
    ax.set_xlabel("Input size (characters)")
    ax.set_ylabel("Execution time (s)")
    ax.set_title(f"{label}: execution time vs. input size")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_time_vs_size.png", dpi=150)
    plt.close(fig)

    if seq_baseline:
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, s in enumerate(sizes):
            if s not in seq_baseline:
                continue
            speedups = [seq_baseline[s] / by_key[(t, s)]["time"] for t in threads]
            ax.plot(threads, speedups, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
        ax.axhline(1.0, color="#999999", linewidth=1, linestyle="--")
        ax.set_xlabel("OMP_NUM_THREADS")
        ax.set_ylabel("Speedup (sequential time / time)")
        ax.set_title(f"{label}: speedup vs. requested thread count")
        ax.set_xticks(threads)
        ax.grid(True, linewidth=0.5, alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_speedup_vs_threads.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, s in enumerate(sizes):
        par_times = [by_key[(t, s)]["time"] for t in threads]
        ax.plot(threads, par_times, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
    ax.set_xlabel("OMP_NUM_THREADS")
    ax.set_ylabel("Parallel execution time (s)")
    ax.set_title(f"{label}: time vs. requested thread count\n({threads_caption})")
    ax.set_xticks(threads)
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_time_vs_threads.png", dpi=150)
    plt.close(fig)


def plot_naive_mpi(rows, seq_baseline, out_dir):
    sizes = sorted({r["size"] for r in rows})
    ranks = sorted({r["ranks"] for r in rows})
    by_key = {(r["ranks"], r["size"]): r for r in rows}

    fig, ax = plt.subplots(figsize=(7, 5))
    if seq_baseline:
        seq_times = [seq_baseline[s] for s in sizes if s in seq_baseline]
        ax.plot(sizes, seq_times, marker="o", linewidth=2, color=PALETTE[0], label="Sequential")
    for i, r in enumerate(ranks):
        times = [by_key[(r, s)]["time"] for s in sizes]
        ax.plot(sizes, times, marker="o", linewidth=2,
                color=PALETTE[(i + 1) % len(PALETTE)], label=f"naiveMpi ({r} ranks)")
    ax.set_xlabel("Input size (characters)")
    ax.set_ylabel("Execution time (s)")
    ax.set_title("naiveMpi: execution time vs. input size")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "naiveMpi_time_vs_size.png", dpi=150)
    plt.close(fig)

    if seq_baseline:
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, s in enumerate(sizes):
            if s not in seq_baseline:
                continue
            speedups = [seq_baseline[s] / by_key[(r, s)]["time"] for r in ranks]
            ax.plot(ranks, speedups, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
        ax.axhline(1.0, color="#999999", linewidth=1, linestyle="--")
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("Speedup (sequential time / MPI time)")
        ax.set_title(
            "naiveMpi: speedup vs. MPI rank count\n"
            "(one blocking message per element - naive on purpose)"
        )
        ax.set_xticks(ranks)
        ax.grid(True, linewidth=0.5, alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "naiveMpi_speedup_vs_ranks.png", dpi=150)
        plt.close(fig)


def plot_mpi_omp_variant(rows, seq_baseline, out_dir, prefix, label):
    sizes = sorted({r["size"] for r in rows})
    threads = sorted({r["threads"] for r in rows})
    ranks = sorted({r["ranks"] for r in rows})
    by_key = {(r["ranks"], r["threads"], r["size"]): r for r in rows}
    max_threads = max(threads)

    # time vs threads, at ranks=1 (pure OpenMP scaling within a single MPI rank)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, s in enumerate(sizes):
        times = [by_key[(1, t, s)]["time"] for t in threads]
        ax.plot(threads, times, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
    ax.set_xlabel("OMP_NUM_THREADS")
    ax.set_ylabel("Execution time (s)")
    ax.set_title(f"{label}: time vs. thread count (1 MPI rank)")
    ax.set_xticks(threads)
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_time_vs_threads.png", dpi=150)
    plt.close(fig)

    # time vs ranks, at the largest thread count (MPI scaling with OpenMP saturated)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, s in enumerate(sizes):
        times = [by_key[(r, max_threads, s)]["time"] for r in ranks]
        ax.plot(ranks, times, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
    ax.set_xlabel("MPI ranks")
    ax.set_ylabel("Execution time (s)")
    ax.set_title(f"{label}: time vs. MPI rank count ({max_threads} threads/rank)")
    ax.set_xticks(ranks)
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_time_vs_ranks.png", dpi=150)
    plt.close(fig)

    # speedup vs threads at ranks=1, relative to the sequential baseline
    if seq_baseline:
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, s in enumerate(sizes):
            if s not in seq_baseline:
                continue
            speedups = [seq_baseline[s] / by_key[(1, t, s)]["time"] for t in threads]
            ax.plot(threads, speedups, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=f"size={s}")
        ax.axhline(1.0, color="#999999", linewidth=1, linestyle="--")
        ax.set_xlabel("OMP_NUM_THREADS")
        ax.set_ylabel("Speedup (sequential time / time)")
        ax.set_title(f"{label}: speedup vs. thread count (1 MPI rank)")
        ax.set_xticks(threads)
        ax.grid(True, linewidth=0.5, alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_speedup_vs_threads.png", dpi=150)
        plt.close(fig)


def plot_comparison(datasets, out_dir):
    """datasets: list of (label, {size: best_time})"""
    sizes = sorted(set().union(*(d.keys() for _, d in datasets)))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (label, times) in enumerate(datasets):
        xs = [s for s in sizes if s in times]
        ys = [times[s] for s in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=label)
    ax.set_xlabel("Input size (characters)")
    ax.set_ylabel("Best execution time (s, log scale)")
    ax.set_yscale("log")
    ax.set_title("Best time per variant vs. input size")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_best_time.png", dpi=150)
    plt.close(fig)


def plot_sequential_fraction(datasets, out_dir):
    """datasets: list of (label, {size: seqPercent}), measured at each
    variant's most-parallel configuration (max threads/ranks)."""
    sizes = sorted(set().union(*(d.keys() for _, d in datasets)))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (label, percents) in enumerate(datasets):
        xs = [s for s in sizes if s in percents]
        ys = [percents[s] for s in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, color=PALETTE[i % len(PALETTE)], label=label)
    ax.set_xlabel("Input size (characters)")
    ax.set_ylabel("Sequential (non-parallelizable) time, % of total")
    ax.set_ylim(bottom=0)
    ax.set_title("Fraction of time spent outside the parallel region\n(file I/O and setup - Amdahl's law fs)")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "sequential_fraction.png", dpi=150)
    plt.close(fig)


def main():
    script_dir = Path(__file__).resolve().parent
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else script_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_baseline = load_sequential_baseline(results_dir)
    comparison = []
    if seq_baseline:
        comparison.append(("sequentialBase", seq_baseline))

    seq_fraction = []

    omp_only_schema = {"threads": int, "size": int, "score": int, "time": float,
                        "seqTime": float, "seqPercent": float}

    naive_rows = load_csv(results_dir / "results_naiveParallel.csv", omp_only_schema)
    if naive_rows:
        plot_omp_only_variant(naive_rows, seq_baseline, out_dir, "naiveParallel", "naiveParallel",
                               "kernel spawns one thread per row and ignores OMP_NUM_THREADS")
        best = {}
        for r in naive_rows:
            best[r["size"]] = min(best.get(r["size"], float("inf")), r["time"])
        comparison.append(("naiveParallel (best threads)", best))
        max_threads = max(r["threads"] for r in naive_rows)
        seq_fraction.append(("naiveParallel", {r["size"]: r["seqPercent"] for r in naive_rows if r["threads"] == max_threads}))
    else:
        print("Skipping naiveParallel: results_naiveParallel.csv not found")

    naive_mpi_schema = {"ranks": int, "size": int, "score": int, "time": float,
                         "seqTime": float, "seqPercent": float}

    naive_mpi_rows = load_csv(results_dir / "results_naiveMpi.csv", naive_mpi_schema)
    if naive_mpi_rows:
        plot_naive_mpi(naive_mpi_rows, seq_baseline, out_dir)
        best = {}
        for r in naive_mpi_rows:
            best[r["size"]] = min(best.get(r["size"], float("inf")), r["time"])
        comparison.append(("naiveMpi (best ranks)", best))
        max_ranks = max(r["ranks"] for r in naive_mpi_rows)
        seq_fraction.append(("naiveMpi", {r["size"]: r["seqPercent"] for r in naive_mpi_rows if r["ranks"] == max_ranks}))
    else:
        print("Skipping naiveMpi: results_naiveMpi.csv not found")

    mpi_schema = {"ranks": int, "threads": int, "size": int, "score": int, "time": float,
                  "seqTime": float, "seqPercent": float}

    parallel_mpi_rows = load_csv(results_dir / "results_parallelMpi.csv", mpi_schema)
    if parallel_mpi_rows:
        plot_mpi_omp_variant(parallel_mpi_rows, seq_baseline, out_dir, "parallelMpi", "parallelMpi")
        best = {}
        for r in parallel_mpi_rows:
            best[r["size"]] = min(best.get(r["size"], float("inf")), r["time"])
        comparison.append(("parallelMpi (best ranks/threads)", best))
        max_ranks = max(r["ranks"] for r in parallel_mpi_rows)
        max_threads = max(r["threads"] for r in parallel_mpi_rows)
        seq_fraction.append(("parallelMpi", {r["size"]: r["seqPercent"] for r in parallel_mpi_rows
                                              if r["ranks"] == max_ranks and r["threads"] == max_threads}))
    else:
        print("Skipping parallelMpi: results_parallelMpi.csv not found")

    if len(comparison) >= 2:
        plot_comparison(comparison, out_dir)
    else:
        print("Skipping comparison_best_time.png: fewer than 2 datasets available")

    if seq_fraction:
        plot_sequential_fraction(seq_fraction, out_dir)
    else:
        print("Skipping sequential_fraction.png: no seqPercent data available")

    print(f"Wrote plots to {out_dir}")


if __name__ == "__main__":
    main()
