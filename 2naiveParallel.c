#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#include "sharedLibs.h"

int parallelLCS(mtype **scoreMatrix, int numColumns, int numRows, char *seqA, char *seqB) {
	// Assuming we have infinite threads (cores)
	// If we process only the amount of threads the CPU has, it can be too little and the
	// overhead will take a huge amount of time
	#pragma omp parallel num_threads(numRows)
	{
        const int id = omp_get_thread_num();
        const int nThreads = omp_get_num_threads();
        const int i = id + 1;
    	for (int offSet = 0; offSet < numColumns + nThreads - 1; offSet++) {
            const int j = offSet - id + 1;

            if (j >= 1 && j <= numColumns) {
                if (seqA[j - 1] == seqB[i - 1])
                    scoreMatrix[i][j] = scoreMatrix[i - 1][j - 1] + 1;
                else
                    scoreMatrix[i][j] = max(scoreMatrix[i-1][j], scoreMatrix[i][j-1]);
            }

            #pragma omp barrier
        }
    }

	return scoreMatrix[numRows][numColumns];
}

int main(int argc, char **argv) {
	const double totalStart = omp_get_wtime();

	//read both sequences
	char *seqA = read_seq(argv[1]);
	char *seqB = read_seq(argv[2]);

	//find out sizes
	const int sizeA = strlen(seqA);
	const int sizeB = strlen(seqB);

	//initialize LCS score matrix
	mtype **parallelScoreMatrix = allocateScoreMatrix(sizeA, sizeB);
	initScoreMatrix(parallelScoreMatrix, sizeA, sizeB);

	//run function
	const double start = omp_get_wtime();
	const mtype parallelScore = parallelLCS(parallelScoreMatrix, sizeA, sizeB, seqA, seqB);
	const double parallelTime = omp_get_wtime() - start;

	freeScoreMatrix(parallelScoreMatrix, sizeB);

	const double totalTime = omp_get_wtime() - totalStart;
	const double seqTime = totalTime - parallelTime;

	//print score and timings
	printf("Score: %d\n", parallelScore);
	printf("ParTime: %f\n", parallelTime);
	printf("SeqTime: %f\n", seqTime);
	printf("SeqPercent: %f\n", (seqTime / totalTime) * 100.0);
	printf("TotalTime: %f\n", totalTime);

	return EXIT_SUCCESS;
}
