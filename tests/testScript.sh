#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$SCRIPT_DIR/data"
PLOTS_DIR="$SCRIPT_DIR/plots"
TABLES_DIR="$SCRIPT_DIR/tables"

SIZES=(50 500 5000 10000 20000 40000 50000)
THREADS=(1 2 4 8 16)

HOSTFILE="$PROJECT_DIR/hostfile"
RANKS=(1 4)
PMPI_RANKS=(1 4)
MPI_BIND=(--bind-to none)
REPS=30

# Each OpenMP thread stack defaults to 8MB; the naive kernel spawns one thread
# per row, so cap the stack size to keep memory sane at the larger sizes.
export OMP_STACKSIZE=2M

make -C "$PROJECT_DIR" all

mkdir -p "$DATA_DIR" "$PLOTS_DIR" "$TABLES_DIR"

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
		8) echo "4 2" ;;
		16) echo "4 4" ;;
		*) echo "$1 1" ;;
	esac
}

# mean and sample standard deviation (n-1) of newline-separated numbers on stdin
stats() {
	awk '
		{ sum += $1; vals[NR] = $1; n = NR }
		END {
			if (n == 0) { print "0 0"; exit }
			mean = sum / n
			var = 0
			for (i = 1; i <= n; i++) var += (vals[i] - mean) ^ 2
			std = (n > 1) ? sqrt(var / (n - 1)) : 0
			printf "%.9f %.9f\n", mean, std
		}
	'
}

run_and_stats() {
	local score_field="$1" time_field="$2" seqtime_field="$3" seqpct_field="$4" total_field="$5"
	shift 5
	local times=() seqtimes=() seqpcts=() totals=() score="" output=""
	for _ in $(seq 1 "$REPS"); do
		output="$("$@")"
		score=$(parse_field "$output" "$score_field")
		times+=("$(parse_field "$output" "$time_field")")
		seqtimes+=("$(parse_field "$output" "$seqtime_field")")
		seqpcts+=("$(parse_field "$output" "$seqpct_field")")
		totals+=("$(parse_field "$output" "$total_field")")
	done
	read -r timeMean timeStd <<< "$(printf '%s\n' "${times[@]}" | stats)"
	read -r seqMean seqStd <<< "$(printf '%s\n' "${seqtimes[@]}" | stats)"
	read -r pctMean pctStd <<< "$(printf '%s\n' "${seqpcts[@]}" | stats)"
	read -r totMean totStd <<< "$(printf '%s\n' "${totals[@]}" | stats)"
	echo "$score $timeMean $timeStd $seqMean $seqStd $pctMean $pctStd $totMean $totStd"
}

# WEAK_ONLY=1 skips the sequential and strong-scaling runs and only redoes the
# two weak-scalability tests (the existing CSVs of the other tests are kept).
if [ "${WEAK_ONLY:-0}" != 1 ]; then

echo "=== sequentialBase (${REPS}x per size) ==="
echo "size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std,total,total_std" > "$SCRIPT_DIR/results_sequentialBase.csv"
for size in "${SIZES[@]}"; do
	read -r score timeMean timeStd seqMean seqStd pctMean pctStd totMean totStd <<< "$(run_and_stats Score ParTime SeqTime SeqPercent TotalTime \
		"$PROJECT_DIR/sequentialBase" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in")"
	echo "$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd,$totMean,$totStd" >> "$SCRIPT_DIR/results_sequentialBase.csv"
	echo "size=$size score=$score total=${totMean}s(+/-${totStd}) seqPercent=${pctMean}%"
done

echo "=== parallelMpi (${REPS}x per config) ==="
echo "ranks,threads,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std,total,total_std" > "$SCRIPT_DIR/results_parallelMpi.csv"
for ranks in "${PMPI_RANKS[@]}"; do
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	for numThreads in "${THREADS[@]}"; do
		export OMP_NUM_THREADS="$numThreads"
		for size in "${SIZES[@]}"; do
			read -r score timeMean timeStd seqMean seqStd pctMean pctStd totMean totStd <<< "$(run_and_stats Score Time SeqTime SeqPercent TotalTime \
				mpirun --hostfile "$HOSTFILE" -np "$ranks" "${MPI_BIND[@]}" -x OMP_NUM_THREADS -x OMP_STACKSIZE "$PROJECT_DIR/parallelMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
			echo "$ranks,$numThreads,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd,$totMean,$totStd" >> "$SCRIPT_DIR/results_parallelMpi.csv"
			echo "ranks=$ranks threads=$numThreads size=$size time=${timeMean}s(+/-${timeStd}) seqPercent=${pctMean}%"
		done
	done
done
unset OMP_NUM_THREADS

fi # WEAK_ONLY

# Weak scalability: a single machine, growing both the number of MPI processes
# and the number of OpenMP threads per process. P = processes * threads, and N
# grows with sqrt(P) so the work per worker (N^2 / P) stays constant. P = 8 and
# P = 16 put more workers than the machine's 4 cores (no SMT).
WEAK_BASE_N=12500
WEAK_CONFIGS=("1 1 1" "2 1 2" "4 2 2" "8 2 4" "16 4 4")   # "P processes threads"
WEAK_HOST="${WEAK_HOST:-${HOSTNAME:-$(uname -n)}}"   # bash sets HOSTNAME; `hostname` may not be installed

echo "=== parallelMpi weak scalability on $WEAK_HOST (${REPS}x per config) ==="
echo "P,ranks,threads,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std,total,total_std" > "$SCRIPT_DIR/results_weak_parallelMpi.csv"
for config in "${WEAK_CONFIGS[@]}"; do
	read -r P ranks numThreads <<< "$config"
	export OMP_NUM_THREADS="$numThreads"
	size=$(awk -v n="$WEAK_BASE_N" -v p="$P" 'BEGIN { printf "%d", n * sqrt(p) + 0.5 }')
	gen_sequence "$size" "$DATA_DIR/${size}A.in"
	gen_sequence "$size" "$DATA_DIR/${size}B.in"
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	# --host <machine>:<ranks> puts all the processes on that one machine.
	read -r score timeMean timeStd seqMean seqStd pctMean pctStd totMean totStd <<< "$(run_and_stats Score Time SeqTime SeqPercent TotalTime \
		mpirun --host "$WEAK_HOST:$ranks" -np "$ranks" "${MPI_BIND[@]}" -x OMP_NUM_THREADS -x OMP_STACKSIZE "$PROJECT_DIR/parallelMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
	echo "$P,$ranks,$numThreads,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd,$totMean,$totStd" >> "$SCRIPT_DIR/results_weak_parallelMpi.csv"
	echo "weak P=$P (${ranks} proc x ${numThreads} thr on $WEAK_HOST, grid ${gridRows}x${gridCols}) size=$size total=${totMean}s(+/-${totStd})"
done
unset OMP_NUM_THREADS

# Weak scalability on the 4 machines (hostfile, 1 process per machine): the
# same P values, filling one machine's cores first and then using all 4 machines.
WEAK_CLUSTER_CONFIGS=("1 1 1" "2 1 2" "4 1 4" "8 4 2" "16 4 4")   # "P processes threads"

echo "=== parallelMpi weak scalability on 4 machines (${REPS}x per config) ==="
echo "P,ranks,threads,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std,total,total_std" > "$SCRIPT_DIR/results_weakCluster_parallelMpi.csv"
for config in "${WEAK_CLUSTER_CONFIGS[@]}"; do
	read -r P ranks numThreads <<< "$config"
	export OMP_NUM_THREADS="$numThreads"
	size=$(awk -v n="$WEAK_BASE_N" -v p="$P" 'BEGIN { printf "%d", n * sqrt(p) + 0.5 }')
	gen_sequence "$size" "$DATA_DIR/${size}A.in"
	gen_sequence "$size" "$DATA_DIR/${size}B.in"
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	read -r score timeMean timeStd seqMean seqStd pctMean pctStd totMean totStd <<< "$(run_and_stats Score Time SeqTime SeqPercent TotalTime \
		mpirun --hostfile "$HOSTFILE" -np "$ranks" "${MPI_BIND[@]}" -x OMP_NUM_THREADS -x OMP_STACKSIZE "$PROJECT_DIR/parallelMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
	echo "$P,$ranks,$numThreads,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd,$totMean,$totStd" >> "$SCRIPT_DIR/results_weakCluster_parallelMpi.csv"
	echo "weak (4 machines) P=$P (${ranks} proc x ${numThreads} thr, grid ${gridRows}x${gridCols}) size=$size total=${totMean}s(+/-${totStd})"
done
unset OMP_NUM_THREADS

python3 "$SCRIPT_DIR/generateTables.py" "$SCRIPT_DIR" "$PLOTS_DIR"
python3 "$SCRIPT_DIR/analyzeScalability.py" "$SCRIPT_DIR" "$TABLES_DIR"
python3 "$SCRIPT_DIR/timeTables.py" "$SCRIPT_DIR" "$TABLES_DIR"

