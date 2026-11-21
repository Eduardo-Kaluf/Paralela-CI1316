#!/usr/bin/env python3
"""Derives Amdahl's law, speedup, and efficiency tables for each parallel LCS
variant (naiveParallel, naiveMpi, parallelMpi) from the mean-timing CSVs
testScript.sh writes. Each table is saved both as CSV (raw numbers) and as PNG
(for the report).

Methodology (documented here since the assignment requires it to be explained
in the report):

- Sequential fraction (fs): measured on the sequential execution
  (sequentialBase), which is instrumented to time its non-parallelizable part
  (SeqTime: reading the input files) and its parallelizable part (ParTime:
  allocating, computing and freeing the score matrix - the same scope as
  parallelMpi() in the MPI versions) separately.
  fs = SeqTime / (SeqTime + ParTime), per input size. The same fs feeds item 4
  (timeTables.py) and the Amdahl table here, so both come from one measurement.
  Older sequentialBase CSVs (timed from outside, no split) fall back to each
  variant's own P=1 run, flagged in the table.
- Theoretical max speedup (Amdahl's law): S(P) = 1 / (fs + (1 - fs) / P).
  As P -> infinity, S -> 1 / fs.
- Actual speedup: Speedup(P, N) = total_sequentialBase(N) / total_variant(P, N),
  where "total" is each program's whole internal run time (sequential part +
  parallel part), all computed over the means of the repeated runs.
- Efficiency: Efficiency(P, N) = Speedup(P, N) / P.
- Weak scalability: N = 12500 * sqrt(P), so the work per worker (N^2 / P)
  stays constant; weak efficiency = T_total(P=1) / T_total(P) (ideal = 1).

parallelMpi is MPI+OpenMP hybrid, so it needs a single P ("threads/processes")
axis for its table. P here means total parallel workers = ranks * threads,
split as (ranks, threads): 1->(1,1), 2->(1,2), 4->(1,4), 8->(4,2), 16->(4,4),
i.e. one node's cores are filled first, then all 4 nodes are used. Since
testScript.sh runs only 1 and 4 MPI processes, this is a filtered view of that
ranks x threads grid.

Usage: analyzeScalability.py [results_dir] [tables_dir]
"""
import csv
import sys
from pathlib import Path

from benchData import PARALLEL_MPI_SPLIT, load_sequential, load_variant, mean_std, sequential_total_by_size
from tableImage import save_table_png

AMDAHL_PROCESSORS = [1, 2, 4, 8, 16, 32, 64]


EXTERNAL_TIMING_NOTE = ("Atenção: o tempo do sequentialBase destes CSVs foi medido fora do programa "
                        "(inclui a criação do processo). Rode o testScript.sh novamente.")


def write_csv_table(path, sizes, p_values, cell):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size"] + [str(p) for p in p_values])
        for s in sizes:
            writer.writerow([s] + [f"{cell(s, p):.4f}" for p in p_values])


def save_png_table(path, title, sizes, p_values, p_labels, cell, footnotes):
    header = ["N"] + [p_labels[p] for p in p_values]
    rows = [[f"{s}"] + [f"{cell(s, p):.2f}" for p in p_values] for s in sizes]
    save_table_png(path, title, header, rows, footnotes)


def amdahl_speedup(fs, p):
    if p == "inf":
        return 1.0 / fs
    return 1.0 / (fs + (1 - fs) / p)


def fraction_by_size(rows):
    """fs = SeqTime / (SeqTime + ParTime) per input size, over the means."""
    fs = {}
    for r in rows:
        total = r["seqTime"] + r["time"]
        fs[r["size"]] = r["seqTime"] / total if total > 0 else 0.0
    return fs


def amdahl_table(tables_dir, name, title, fs_by_size, footnotes):
    sizes = sorted(fs_by_size)
    p_values = AMDAHL_PROCESSORS + ["inf"]
    labels = {p: ("∞" if p == "inf" else str(p)) for p in p_values}

    def cell(s, p):
        return amdahl_speedup(fs_by_size[s], p)

    write_csv_table(tables_dir / f"{name}.csv", sizes, p_values, cell)
    save_png_table(tables_dir / f"{name}.png", title, sizes, p_values, labels, cell,
                   ["S(P) = 1 / (fs + (1 - fs) / P)"] + footnotes)


def analyze_variant(label, rows, p_of_row, p_label, seq_total, seq_external, tables_dir):
    sizes = sorted({r["size"] for r in rows})
    p_values = sorted({p_of_row(r) for r in rows})
    by_key = {(p_of_row(r), r["size"]): r for r in rows}
    p_labels = {p: p_label(p) for p in p_values}

    # Amdahl normally comes from the sequential execution (see main). Only
    # older sequentialBase CSVs, which have no sequential/parallel split, fall
    # back to this variant's own P=1 run.
    if seq_external and 1 in p_values:
        fs_by_size = fraction_by_size([r for r in rows if p_of_row(r) == 1])
        amdahl_table(tables_dir, f"amdahl_{label}",
                     f"{label}: speedup máximo teórico (Lei de Amdahl)", fs_by_size,
                     [f"fs medido no {label} com P = 1: o CSV do sequentialBase ainda não tem a divisão "
                      "sequencial/paralela. Rode o testScript.sh novamente."])
        print(f"{label}: fs by size = " + ", ".join(f"N={s}: {fs_by_size[s]:.4f}" for s in sorted(fs_by_size)))

    # --- Actual measured speedup, over each program's whole (total) run time ---
    def speedup_cell(s, p):
        r = by_key.get((p, s))
        if r is None or r["total"] <= 0 or s not in seq_total:
            return float("nan")
        return seq_total[s] / r["total"]

    notes = ["Speedup = tempo total do sequentialBase / tempo total da versão paralela (médias)"]
    if seq_external:
        notes.append(EXTERNAL_TIMING_NOTE)

    write_csv_table(tables_dir / f"speedup_{label}.csv", sizes, p_values, speedup_cell)
    save_png_table(tables_dir / f"speedup_{label}.png", f"{label}: speedup medido",
                   sizes, p_values, p_labels, speedup_cell, notes)

    # --- Efficiency ---
    def efficiency_cell(s, p):
        sp = speedup_cell(s, p)
        return sp / p if sp == sp else float("nan")  # sp == sp is false for NaN

    write_csv_table(tables_dir / f"efficiency_{label}.csv", sizes, p_values, efficiency_cell)
    save_png_table(tables_dir / f"efficiency_{label}.png", f"{label}: eficiência",
                   sizes, p_values, p_labels, efficiency_cell,
                   ["Eficiência = speedup / P"] + notes[1:])


def weak_scaling_table(rows, tables_dir, name="weak_scaling"):
    """Weak scalability: N grows with sqrt(P), so the work per worker (N^2 / P)
    stays constant. Weak efficiency = T(P=1) / T(P), over the means (ideal = 1)."""
    rows = sorted(rows, key=lambda r: r["P"])
    base = next((r for r in rows if r["P"] == 1), None)
    if base is None:
        print("Skipping weak scalability table: no P=1 run")
        return

    header = ["P", "Configuração", "N", "Tempo total (s)", "Eficiência"]
    png_rows = []
    with open(tables_dir / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["P", "ranks", "threads", "size", "work_per_worker", "total", "total_std", "weak_efficiency"])
        for r in rows:
            eff = base["total"] / r["total"]
            work = r["size"] ** 2 / r["P"]
            writer.writerow([r["P"], r["ranks"], r["threads"], r["size"], f"{work:.4g}",
                             r["total"], r["total_std"], f"{eff:.4f}"])
            png_rows.append([f"{r['P']}", f"{r['ranks']} proc × {r['threads']} thr", f"{r['size']}",
                             mean_std(r["total"], r["total_std"]), f"{eff:.2f}"])

    save_table_png(tables_dir / f"{name}.png", "parallelMpi: escalabilidade fraca", header, png_rows,
                   ["N cresce com a raiz de P, mantendo o trabalho por worker (N²/P) constante",
                    "Eficiência fraca = tempo total com P = 1 / tempo total com P (médias); ideal = 1"])


def check_scores(seq_rows, variant, rows):
    """The parallel result must match the sequential one for every input size."""
    expected = {r["size"]: r["score"] for r in seq_rows}
    bad = [r for r in rows if r["size"] in expected and r["score"] != expected[r["size"]]]
    for r in bad:
        print(f"WARNING: {variant} score {r['score']} != sequentialBase {expected[r['size']]} "
              f"(size={r['size']}, ranks={r.get('ranks')}, threads={r.get('threads')})")
    if not bad:
        print(f"{variant}: all {len(rows)} scores match sequentialBase")


def main():
    script_dir = Path(__file__).resolve().parent
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir
    tables_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else script_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seq_rows = load_sequential(results_dir)
    if not seq_rows:
        print("No results_sequentialBase.csv found - cannot compute speedup/efficiency.")
        return
    seq_total = sequential_total_by_size(seq_rows)
    seq_external = any(r["external_timing"] for r in seq_rows)

    # Amdahl's law depends only on fs, measured once on the sequential
    # execution, so a single table serves every parallel variant.
    if not seq_external:
        fs_by_size = fraction_by_size(seq_rows)
        amdahl_table(tables_dir, "amdahl", "Speedup máximo teórico (Lei de Amdahl)", fs_by_size,
                     ["fs = T_seq / (T_seq + T_par), medido na execução sequencial (sequentialBase)"])
        print("fs by size (sequentialBase) = " + ", ".join(f"N={s}: {fs_by_size[s]:.4f}" for s in sorted(fs_by_size)))

    naive_rows = load_variant(results_dir, "naiveParallel")
    if naive_rows:
        analyze_variant("naiveParallel", naive_rows, lambda r: r["threads"], lambda p: f"{p} thr",
                        seq_total, seq_external, tables_dir)
    else:
        print("Skipping naiveParallel: results_naiveParallel.csv not found")

    naive_mpi_rows = load_variant(results_dir, "naiveMpi")
    if naive_mpi_rows:
        analyze_variant("naiveMpi", naive_mpi_rows, lambda r: r["ranks"], lambda p: f"{p} proc",
                        seq_total, seq_external, tables_dir)
    else:
        print("Skipping naiveMpi: results_naiveMpi.csv not found")

    parallel_mpi_rows = load_variant(results_dir, "parallelMpi")
    if parallel_mpi_rows:
        check_scores(seq_rows, "parallelMpi", parallel_mpi_rows)
        split_lookup = {(r, t): p for p, (r, t) in PARALLEL_MPI_SPLIT.items()}
        filtered = [r for r in parallel_mpi_rows if (r["ranks"], r["threads"]) in split_lookup]

        def hybrid_label(p):
            ranks, threads = PARALLEL_MPI_SPLIT[p]
            return f"P={p}\n({ranks} proc × {threads} thr)"

        analyze_variant("parallelMpi", filtered, lambda r: split_lookup[(r["ranks"], r["threads"])],
                        hybrid_label, seq_total, seq_external, tables_dir)
    else:
        print("Skipping parallelMpi: results_parallelMpi.csv not found")

    # Weak scalability on 1 machine (weak_scaling.png) and on 4 machines (weak_scaling_cluster.png)
    for variant, name in [("weak_parallelMpi", "weak_scaling"), ("weakCluster_parallelMpi", "weak_scaling_cluster")]:
        weak_rows = load_variant(results_dir, variant)
        if weak_rows:
            weak_scaling_table(weak_rows, tables_dir, name)
        else:
            print(f"Skipping {name}: results_{variant}.csv not found")

    print(f"Wrote CSV and PNG tables to {tables_dir}")


if __name__ == "__main__":
    main()
