#!/usr/bin/env python3
"""Builds the timing tables for the report as PNG images (plus CSV for item 4):

- time_<variant>.png: total run time (mean ± sample standard deviation over the
  repeated runs) for every input size and thread/process count, with the
  sequential version's total time as the first column for reference.
  parallelMpi gets one table per number of MPI processes.
- seq_vs_par.png / seq_vs_par.csv: for each input size, the sequential
  (non-parallelizable: reading the input files) and parallelizable parts of the
  sequential execution, and the sequential percentage (item 4 of the report).

Usage: timeTables.py [results_dir] [tables_dir]
"""
import csv
import sys
from pathlib import Path

from benchData import load_sequential, load_variant, mean_std
from tableImage import save_table_png

EXTERNAL_TIMING_NOTE = ("Atenção: o tempo do sequentialBase destes CSVs foi medido fora do programa "
                        "(inclui a criação do processo). Rode o testScript.sh novamente.")
DERIVED_STD_NOTE = ("Desvio do tempo total estimado como sqrt(dp_paralelo² + dp_sequencial²): "
                    "CSV gerado antes da coluna total existir.")


def time_table(path, title, rows, column_key, column_label, seq_by_size, seq_external):
    sizes = sorted({r["size"] for r in rows})
    columns = sorted({r[column_key] for r in rows})
    by_key = {(r[column_key], r["size"]): r for r in rows}

    header = ["N", "Sequencial"] + [column_label(c) for c in columns]
    table_rows = []
    for s in sizes:
        seq = seq_by_size.get(s)
        line = [f"{s}", mean_std(seq["total"], seq["total_std"]) if seq else "-"]
        for c in columns:
            r = by_key.get((c, s))
            line.append(mean_std(r["total"], r["total_std"]) if r else "-")
        table_rows.append(line)

    notes = ["Tempo total em segundos (média ± desvio padrão)"]
    if any(r["total_derived"] for r in rows):
        notes.append(DERIVED_STD_NOTE)
    if seq_external:
        notes.append(EXTERNAL_TIMING_NOTE)
    save_table_png(path, title, header, table_rows, notes)


def seq_vs_par_table(tables_dir, source_rows, source_label, extra_notes):
    sizes = sorted(r["size"] for r in source_rows)
    by_size = {r["size"]: r for r in source_rows}

    header = ["N", "Tempo total (s)", "Parte sequencial (s)", "Parte paralelizável (s)", "% sequencial"]
    png_rows = []
    with open(tables_dir / "seq_vs_par.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "total", "total_std", "seqTime", "seqTime_std",
                         "parTime", "parTime_std", "seqPercent"])
        for s in sizes:
            r = by_size[s]
            # Percentage over the means (the metrics are computed on the averages).
            pct = 100.0 * r["seqTime"] / (r["seqTime"] + r["time"])
            writer.writerow([s, r["total"], r["total_std"], r["seqTime"], r["seqTime_std"],
                             r["time"], r["time_std"], pct])
            png_rows.append([f"{s}", mean_std(r["total"], r["total_std"]),
                             mean_std(r["seqTime"], r["seqTime_std"]),
                             mean_std(r["time"], r["time_std"]), f"{pct:.3f}%"])

    notes = [f"Fonte: {source_label}. Parte sequencial = leitura dos arquivos; "
             "parte paralelizável = alocação, cálculo e liberação da matriz.",
             "% sequencial = sequencial / (sequencial + paralelizável), sobre as médias"] + extra_notes
    save_table_png(tables_dir / "seq_vs_par.png", "Tempo sequencial × paralelizável", header, png_rows, notes)


def main():
    script_dir = Path(__file__).resolve().parent
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir
    tables_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else script_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seq_rows = load_sequential(results_dir) or []
    seq_by_size = {r["size"]: r for r in seq_rows}
    seq_external = any(r["external_timing"] for r in seq_rows)
    if not seq_rows:
        print("results_sequentialBase.csv not found - tables will have no sequential column")

    naive_rows = load_variant(results_dir, "naiveParallel")
    if naive_rows:
        time_table(tables_dir / "time_naiveParallel.png", "naiveParallel: tempo de execução",
                   naive_rows, "threads", lambda t: f"{t} thr", seq_by_size, seq_external)

    naive_mpi_rows = load_variant(results_dir, "naiveMpi")
    if naive_mpi_rows:
        time_table(tables_dir / "time_naiveMpi.png", "naiveMpi: tempo de execução",
                   naive_mpi_rows, "ranks", lambda r: f"{r} proc", seq_by_size, seq_external)

    parallel_mpi_rows = load_variant(results_dir, "parallelMpi")
    if parallel_mpi_rows:
        for ranks in sorted({r["ranks"] for r in parallel_mpi_rows}):
            rows = [r for r in parallel_mpi_rows if r["ranks"] == ranks]
            label = "processo MPI" if ranks == 1 else "processos MPI"
            time_table(tables_dir / f"time_parallelMpi_{ranks}proc.png",
                       f"parallelMpi: tempo de execução com {ranks} {label}",
                       rows, "threads", lambda t: f"{t} thr", seq_by_size, seq_external)

    # Item 4 must come from the sequential execution. Older sequentialBase CSVs
    # (timed from outside, no split) can't provide it, so fall back to
    # parallelMpi with 1 process x 1 thread and say so in the table.
    if seq_rows and not seq_external:
        seq_vs_par_table(tables_dir, seq_rows, "sequentialBase", [])
    elif parallel_mpi_rows:
        fallback = [r for r in parallel_mpi_rows if r["ranks"] == 1 and r["threads"] == 1]
        seq_vs_par_table(tables_dir, fallback, "parallelMpi com 1 processo × 1 thread",
                         ["O CSV do sequentialBase ainda não tem a divisão sequencial/paralela: "
                          "rode o testScript.sh novamente."])

    print(f"Wrote time tables to {tables_dir}")


if __name__ == "__main__":
    main()
