#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$SCRIPT_DIR/data"
PLOTS_DIR="$SCRIPT_DIR/plots"
TABLES_DIR="$SCRIPT_DIR/tables"

SIZES=(200 500 1000)
THREADS=(1 2 4 8 16)
RANKS=(1 2 4 8 16)

# parallelMpi's grid is ranks x threads; keep ranks capped at 4 here so the
# worst-case combination (4 ranks x 16 threads = 64-way oversubscription)
# stays survivable. naiveMpi has no OMP layer, so its
# own RANKS sweep above can safely go all the way to 16.
PMPI_RANKS=(1 2 4)
REPS=20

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

# Runs "$@" REPS times and extracts four named fields from its output, printing
# "score timeMean timeStd seqTimeMean seqTimeStd seqPercentMean seqPercentStd".
run_and_stats() {
	local score_field="$1" time_field="$2" seqtime_field="$3" seqpct_field="$4"
	shift 4
	local times=() seqtimes=() seqpcts=() score="" output=""
	for _ in $(seq 1 "$REPS"); do
		output="$("$@")"
		score=$(parse_field "$output" "$score_field")
		times+=("$(parse_field "$output" "$time_field")")
		seqtimes+=("$(parse_field "$output" "$seqtime_field")")
		seqpcts+=("$(parse_field "$output" "$seqpct_field")")
	done
	read -r timeMean timeStd <<< "$(printf '%s\n' "${times[@]}" | stats)"
	read -r seqMean seqStd <<< "$(printf '%s\n' "${seqtimes[@]}" | stats)"
	read -r pctMean pctStd <<< "$(printf '%s\n' "${seqpcts[@]}" | stats)"
	echo "$score $timeMean $timeStd $seqMean $seqStd $pctMean $pctStd"
}

echo "=== sequentialBase (${REPS}x per size) ==="
echo "size,reps,score,time,time_std" > "$SCRIPT_DIR/results_sequentialBase.csv"
for size in "${SIZES[@]}"; do
	timesNs=()
	score=""
	for _ in $(seq 1 "$REPS"); do
		startNs=$(date +%s%N)
		output="$("$PROJECT_DIR/sequentialBase" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in")"
		endNs=$(date +%s%N)
		score=$(parse_field "$output" "Score")
		timesNs+=("$((endNs - startNs))")
	done
	read -r meanNs stdNs <<< "$(printf '%s\n' "${timesNs[@]}" | stats)"
	timeMean=$(awk -v n="$meanNs" 'BEGIN{printf "%.9f", n/1e9}')
	timeStd=$(awk -v n="$stdNs" 'BEGIN{printf "%.9f", n/1e9}')
	echo "$size,$REPS,$score,$timeMean,$timeStd" >> "$SCRIPT_DIR/results_sequentialBase.csv"
	echo "size=$size score=$score time=${timeMean}s (+/-${timeStd}s)"
done

echo "=== naiveParallel (${REPS}x per config) ==="
echo "threads,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std" > "$SCRIPT_DIR/results_naiveParallel.csv"
for numThreads in "${THREADS[@]}"; do
	export OMP_NUM_THREADS="$numThreads"
	for size in "${SIZES[@]}"; do
		read -r score timeMean timeStd seqMean seqStd pctMean pctStd <<< "$(run_and_stats ParScore ParTime SeqTime SeqPercent \
			"$PROJECT_DIR/naiveParallel" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in")"
		echo "$numThreads,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd" >> "$SCRIPT_DIR/results_naiveParallel.csv"
		echo "threads=$numThreads size=$size time=${timeMean}s(+/-${timeStd}) seqPercent=${pctMean}%"
	done
done
unset OMP_NUM_THREADS

echo "=== naiveMpi (${REPS}x per config) ==="
echo "ranks,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std" > "$SCRIPT_DIR/results_naiveMpi.csv"
for ranks in "${RANKS[@]}"; do
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	for size in "${SIZES[@]}"; do
		read -r score timeMean timeStd seqMean seqStd pctMean pctStd <<< "$(run_and_stats Score Time SeqTime SeqPercent \
			mpirun -np "$ranks" --oversubscribe "$PROJECT_DIR/naiveMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
		echo "$ranks,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd" >> "$SCRIPT_DIR/results_naiveMpi.csv"
		echo "ranks=$ranks size=$size time=${timeMean}s(+/-${timeStd}) seqPercent=${pctMean}%"
	done
done

echo "=== parallelMpi (${REPS}x per config) ==="
echo "ranks,threads,size,reps,score,time,time_std,seqTime,seqTime_std,seqPercent,seqPercent_std" > "$SCRIPT_DIR/results_parallelMpi.csv"
for ranks in "${PMPI_RANKS[@]}"; do
	read -r gridRows gridCols <<< "$(grid_for "$ranks")"
	for numThreads in "${THREADS[@]}"; do
		export OMP_NUM_THREADS="$numThreads"
		for size in "${SIZES[@]}"; do
			read -r score timeMean timeStd seqMean seqStd pctMean pctStd <<< "$(run_and_stats Score Time SeqTime SeqPercent \
				mpirun -np "$ranks" --oversubscribe -x OMP_NUM_THREADS "$PROJECT_DIR/parallelMpi" "$DATA_DIR/${size}A.in" "$DATA_DIR/${size}B.in" "$gridRows" "$gridCols")"
			echo "$ranks,$numThreads,$size,$REPS,$score,$timeMean,$timeStd,$seqMean,$seqStd,$pctMean,$pctStd" >> "$SCRIPT_DIR/results_parallelMpi.csv"
			echo "ranks=$ranks threads=$numThreads size=$size time=${timeMean}s(+/-${timeStd}) seqPercent=${pctMean}%"
		done
	done
done
unset OMP_NUM_THREADS

python3 "$SCRIPT_DIR/generateTables.py" "$SCRIPT_DIR" "$PLOTS_DIR"
python3 "$SCRIPT_DIR/analyzeScalability.py" "$SCRIPT_DIR" "$TABLES_DIR"
