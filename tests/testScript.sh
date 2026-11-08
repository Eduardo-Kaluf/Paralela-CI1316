#!/bin/bash
# Benchmarks all 4 LCS variants (sequentialBase, naiveParallel, naiveMpi,
# parallelMpi) across input sizes, OpenMP thread counts, and MPI
# rank counts, writing one CSV per variant for generateTables.py to plot.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$SCRIPT_DIR/data"
PLOTS_DIR="$SCRIPT_DIR/plots"

SIZES=(100 200 500 1000)
THREADS=(1 2 4 8 16)
RANKS=(1 2 4)

# Each OpenMP thread stack defaults to 8MB; the naive kernel spawns one thread
# per row, so cap the stack size to keep memory sane at the larger sizes.
export OMP_STACKSIZE=2M

make -C "$PROJECT_DIR" all

mkdir -p "$DATA_DIR" "$PLOTS_DIR"

gen_sequence() {
	local size="$1"
	local file="$2"
	if [ ! -f "$file" ]; then
		# tr gets SIGPIPE once head has read enough bytes; that's expected, not a failure.
		tr -dc 'ACGT' < /dev/urandom | head -c "$size" > "$file" || true
	fi
}

for size in "${SIZES[@]}"; do
	gen_sequence "$size" "$DATA_DIR/${size}A.in"
	gen_sequence "$size" "$DATA_DIR/${size}B.in"
done

parse_field() {
	# $1 = program output, $2 = field name (e.g. "Score")
	echo "$1" | awk -F': ' -v f="$2" '$1==f{print $2}'
}

# naiveMpi/parallelMpi require an explicit clusterRows/clusterColumns grid -
# pick a close-to-square shape for each rank count we benchmark.
grid_for() {
	case "$1" in
		1) echo "1 1" ;;
		2) echo "2 1" ;;
		4) echo "2 2" ;;
		*) echo "$1 1" ;;
	esac
}

echo "=== sequentialBase ==="
echo "size,score,timeNs" > "$SCRIPT_DIR/results_sequentialBase.csv"
for size in "${SIZES[@]}"; do
	startNs=$(date +%s%N)
	output="$("$PROJECT_DIR/sequentialBase" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in")"
	endNs=$(date +%s%N)
	score=$(parse_field "$output" "Score")
	elapsedNs=$((endNs - startNs))
	echo "$size,$score,$elapsedNs" >> "$SCRIPT_DIR/results_sequentialBase.csv"
	echo "size=$size score=$score time=${elapsedNs}ns"
done

echo "=== naiveParallel ==="
echo "threads,size,score,time" > "$SCRIPT_DIR/results_naiveParallel.csv"
for numThreads in "${THREADS[@]}"; do
	export OMP_NUM_THREADS="$numThreads"
	for size in "${SIZES[@]}"; do
		output="$("$PROJECT_DIR/naiveParallel" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in")"
		score=$(parse_field "$output" "ParScore")
		time=$(parse_field "$output" "ParTime")
		echo "$numThreads,$size,$score,$time" >> "$SCRIPT_DIR/results_naiveParallel.csv"
		echo "threads=$numThreads size=$size time=${time}s"
	done
done
unset OMP_NUM_THREADS

echo "=== naiveMpi ==="
echo "ranks,size,score,time" > "$SCRIPT_DIR/results_naiveMpi.csv"
for ranks in "${RANKS[@]}"; do
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	for size in "${SIZES[@]}"; do
		output="$(mpirun -np "$ranks" --oversubscribe "$PROJECT_DIR/naiveMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
		score=$(parse_field "$output" "Score")
		time=$(parse_field "$output" "Time")
		echo "$ranks,$size,$score,$time" >> "$SCRIPT_DIR/results_naiveMpi.csv"
		echo "ranks=$ranks size=$size time=${time}s"
	done
done

echo "=== parallelMpi ==="
echo "ranks,threads,size,score,time" > "$SCRIPT_DIR/results_parallelMpi.csv"
for ranks in "${RANKS[@]}"; do
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	for numThreads in "${THREADS[@]}"; do
		export OMP_NUM_THREADS="$numThreads"
		for size in "${SIZES[@]}"; do
			output="$(mpirun -np "$ranks" --oversubscribe -x OMP_NUM_THREADS "$PROJECT_DIR/parallelMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
			score=$(parse_field "$output" "Score")
			time=$(parse_field "$output" "Time")
			echo "$ranks,$numThreads,$size,$score,$time" >> "$SCRIPT_DIR/results_parallelMpi.csv"
			echo "ranks=$ranks threads=$numThreads size=$size time=${time}s"
		done
	done
done
unset OMP_NUM_THREADS

python3 "$SCRIPT_DIR/generateTables.py" "$SCRIPT_DIR" "$PLOTS_DIR"
