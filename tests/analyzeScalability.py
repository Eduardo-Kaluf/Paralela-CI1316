#!/usr/bin/env python3
"""Derives Amdahl's law, speedup, and efficiency tables for each parallel LCS
variant (naiveParallel, naiveMpi, parallelMpi) from the mean-timing CSVs
testScript.sh writes.

Methodology (documented here since the assignment requires it to be explained
in the report):

- Sequential fraction (fs): each parallel program is instrumented to measure
  SeqTime (file I/O + setup - inherently non-parallelizable, every worker
  redoes it) and ParTime (the actual parallel region) separately. At P=1 there
  is no parallel speedup yet, so SeqTime and ParTime at P=1 are exactly the
  non-parallelizable and parallelizable portions of the algorithm's total
  work. fs = SeqTime(P=1) / (SeqTime(P=1) + ParTime(P=1)), per input size
  (fs is measured, not assumed constant, since the fixed I/O cost becomes a
  smaller fraction of the total as the input - and so the parallel work -
  grows).
- Theoretical max speedup (Amdahl's law): S(P) = 1 / (fs + (1 - fs) / P).
  As P -> infinity, S -> 1 / fs.
- Actual speedup: Speedup(P, N) = time_sequentialBase(N) / time_variant(P, N),
  using the same sequentialBase.c binary as the common reference for all three
  variants.
- Efficiency: Efficiency(P, N) = Speedup(P, N) / P.

parallelMpi is MPI+OpenMP hybrid, so it needs a single P ("threads/processes")
axis for its table. P here means total parallel workers = ranks * threads,
split as (ranks, threads) in a deliberate near-square growth so both the MPI
and OpenMP axes get exercised: 1->(1,1), 2->(2,1), 4->(2,2), 8->(4,2),
16->(4,4). This is a filtered view of the full ranks x threads grid already
collected for the per-dimension charts in generateTables.py - no extra runs.

Usage: analyzeScalability.py [results_dir] [tables_dir]
"""
import csv
import sys
from pathlib import Path

AMDAHL_PROCESSORS = [1, 2, 4, 8, 16, 32, 64]

PARALLEL_MPI_SPLIT = {1: (1, 1), 2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4)}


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
                     {"size": int, "score": int, "time": float, "time_std": float})
    if not rows:
        return None
    return {r["size"]: r["time"] for r in rows}


def write_csv_table(path, sizes, p_values, cell):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size"] + [str(p) for p in p_values])
        for s in sizes:
            writer.writerow([s] + [f"{cell(s, p):.4f}" for p in p_values])


def markdown_table(title, sizes, p_values, cell, unit=""):
    lines = [f"### {title}", ""]
    header = "| N | " + " | ".join(f"{p} {unit}".strip() for p in p_values) + " |"
    sep = "|---" * (len(p_values) + 1) + "|"
    lines.append(header)
    lines.append(sep)
    for s in sizes:
        row = [f"N={s}"] + [f"{cell(s, p):.2f}" for p in p_values]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def amdahl_speedup(fs, p):
    if p == "inf":
        return 1.0 / fs
    return 1.0 / (fs + (1 - fs) / p)


def analyze_variant(label, rows, p_of_row, seq_baseline, tables_dir, md_sections):
    sizes = sorted({r["size"] for r in rows})
    p_values = sorted({p_of_row(r) for r in rows})
    by_key = {(p_of_row(r), r["size"]): r for r in rows}

    # fs measured at P=1 (no speedup yet, so SeqTime/ParTime there is the
    # actual non-parallelizable/parallelizable split of the algorithm).
    if 1 not in p_values:
        print(f"Skipping {label}: no P=1 data available to derive fs")
        return
    fs_by_size = {}
    for s in sizes:
        r = by_key.get((1, s))
        if r is None:
            continue
        total = r["seqTime"] + r["time"]
        fs_by_size[s] = r["seqTime"] / total if total > 0 else 0.0

    # --- Theoretical max speedup (Amdahl's law) ---
    amdahl_p_values = AMDAHL_PROCESSORS + ["inf"]

    def amdahl_cell(s, p):
        return amdahl_speedup(fs_by_size[s], p)

    write_csv_table(tables_dir / f"amdahl_{label}.csv", sizes, amdahl_p_values, amdahl_cell)
    md_sections.append(markdown_table(f"{label}: theoretical max speedup (Amdahl's law)",
                                       sizes, amdahl_p_values, amdahl_cell))

    # --- Actual measured speedup ---
    def speedup_cell(s, p):
        r = by_key.get((p, s))
        if r is None or r["time"] <= 0 or s not in seq_baseline:
            return float("nan")
        return seq_baseline[s] / r["time"]

    write_csv_table(tables_dir / f"speedup_{label}.csv", sizes, p_values, speedup_cell)
    md_sections.append(markdown_table(f"{label}: measured speedup", sizes, p_values, speedup_cell))

    # --- Efficiency ---
    def efficiency_cell(s, p):
        sp = speedup_cell(s, p)
        return sp / p if sp == sp else float("nan")  # sp == sp is false for NaN

    write_csv_table(tables_dir / f"efficiency_{label}.csv", sizes, p_values, efficiency_cell)
    md_sections.append(markdown_table(f"{label}: efficiency", sizes, p_values, efficiency_cell))

    print(f"{label}: fs by size = " + ", ".join(f"N={s}: {fs_by_size[s]:.4f}" for s in sizes if s in fs_by_size))


def main():
    script_dir = Path(__file__).resolve().parent
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir
    tables_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else script_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seq_baseline = load_sequential_baseline(results_dir)
    if not seq_baseline:
        print("No results_sequentialBase.csv found - cannot compute speedup/efficiency.")
        return

    md_sections = [
        "# Amdahl's law, speedup, and efficiency tables",
        "",
        "fs (sequential fraction) is measured from each variant's own P=1 run: "
        "SeqTime/(SeqTime+ParTime) at P=1, since at P=1 there is no parallel "
        "speedup yet and that split is exactly the algorithm's "
        "non-parallelizable vs. parallelizable portions.",
        "",
    ]

    omp_schema = {"threads": int, "size": int, "score": int, "time": float, "time_std": float,
                  "seqTime": float, "seqTime_std": float, "seqPercent": float, "seqPercent_std": float}
    naive_rows = load_csv(results_dir / "results_naiveParallel.csv", omp_schema)
    if naive_rows:
        analyze_variant("naiveParallel", naive_rows, lambda r: r["threads"], seq_baseline, tables_dir, md_sections)
    else:
        print("Skipping naiveParallel: results_naiveParallel.csv not found")

    mpi_only_schema = {"ranks": int, "size": int, "score": int, "time": float, "time_std": float,
                        "seqTime": float, "seqTime_std": float, "seqPercent": float, "seqPercent_std": float}
    naive_mpi_rows = load_csv(results_dir / "results_naiveMpi.csv", mpi_only_schema)
    if naive_mpi_rows:
        analyze_variant("naiveMpi", naive_mpi_rows, lambda r: r["ranks"], seq_baseline, tables_dir, md_sections)
    else:
        print("Skipping naiveMpi: results_naiveMpi.csv not found")

    hybrid_schema = {"ranks": int, "threads": int, "size": int, "score": int, "time": float, "time_std": float,
                      "seqTime": float, "seqTime_std": float, "seqPercent": float, "seqPercent_std": float}
    parallel_mpi_rows = load_csv(results_dir / "results_parallelMpi.csv", hybrid_schema)
    if parallel_mpi_rows:
        split_lookup = {(r, t): p for p, (r, t) in PARALLEL_MPI_SPLIT.items()}

        def p_of_hybrid_row(r):
            return split_lookup.get((r["ranks"], r["threads"]))

        filtered = [r for r in parallel_mpi_rows if p_of_hybrid_row(r) is not None]
        analyze_variant("parallelMpi", filtered,
                         lambda r: split_lookup[(r["ranks"], r["threads"])],
                         seq_baseline, tables_dir, md_sections)
    else:
        print("Skipping parallelMpi: results_parallelMpi.csv not found")

    report_path = tables_dir / "report_tables.md"
    report_path.write_text("\n".join(md_sections))
    print(f"Wrote CSV tables and {report_path}")


if __name__ == "__main__":
    main()
