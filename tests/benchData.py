"""Shared loading of the benchmark CSVs written by testScript.sh.

Every row comes back with a "total" / "total_std" pair (the program's whole
internal run time). Newer runs measure it directly (TotalTime). CSVs written
before that column existed are still accepted:

- parallel variants: total = time + seqTime (exact for the mean); total_std is
  estimated as sqrt(time_std^2 + seqTime_std^2), which assumes both parts vary
  independently. Such rows carry total_derived=True.
- sequentialBase: older runs were timed from outside the program (bash `date`),
  which includes process startup and has no sequential/parallel split. Such
  rows carry external_timing=True.
"""
import csv
import math

VARIANT_KEYS = {
    "naiveParallel": ["threads"],
    "naiveMpi": ["ranks"],
    "parallelMpi": ["ranks", "threads"],
    "weak_parallelMpi": ["P", "ranks", "threads"],         # weak scalability, 1 machine
    "weakCluster_parallelMpi": ["P", "ranks", "threads"],  # weak scalability, 4 machines
}

FLOAT_COLUMNS = ["time", "time_std", "seqTime", "seqTime_std",
                 "seqPercent", "seqPercent_std", "total", "total_std"]


def _read_rows(path, int_columns):
    if not path.exists():
        return None
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {c: int(raw[c]) for c in int_columns + ["size", "reps", "score"] if raw.get(c)}
            for c in FLOAT_COLUMNS:
                if raw.get(c):
                    row[c] = float(raw[c])
            rows.append(row)
    return rows or None


def load_sequential(results_dir):
    rows = _read_rows(results_dir / "results_sequentialBase.csv", [])
    if not rows:
        return None
    for r in rows:
        r["external_timing"] = "seqTime" not in r
        r["total_derived"] = False
        if "total" not in r:
            r["total"] = r["time"]
            r["total_std"] = r["time_std"]
    return rows


def load_variant(results_dir, name):
    rows = _read_rows(results_dir / f"results_{name}.csv", VARIANT_KEYS[name])
    if not rows:
        return None
    for r in rows:
        r["total_derived"] = "total" not in r
        if r["total_derived"]:
            r["total"] = r["time"] + r["seqTime"]
            r["total_std"] = math.sqrt(r["time_std"] ** 2 + r["seqTime_std"] ** 2)
    return rows


# parallelMpi is MPI+OpenMP: P = total workers = ranks * threads, split as
# (ranks, threads). One node's cores are filled first, then all 4 nodes are used.
# Shared by the tables (analyzeScalability.py) and the plots (generateTables.py)
# so both always show the same configurations.
PARALLEL_MPI_SPLIT = {1: (1, 1), 2: (1, 2), 4: (1, 4), 8: (4, 2), 16: (4, 4)}


def sequential_total_by_size(seq_rows):
    return {r["size"]: r["total"] for r in seq_rows} if seq_rows else {}


def mean_std(mean, std):
    """Formats 'mean ± std' with significant figures, so both 0.0004 s and 8.97 s stay readable."""
    return f"{mean:.4g} ± {std:.2g}"
