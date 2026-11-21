#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#include "sharedLibs.h"

int LCS(mtype **scoreMatrix, int sizeA, int sizeB, char * seqA, char *seqB) {
	for (int i = 1; i < sizeB + 1; i++) {
		for (int j = 1; j < sizeA + 1; j++) {
			if (seqA[j - 1] == seqB[i - 1]) {
				/* if elements in both sequences match,
				 the corresponding score will be the score from
				 previous elements + 1*/
				scoreMatrix[i][j] = scoreMatrix[i - 1][j - 1] + 1;
			} else {
				/* else, pick the maximum value (score) from left and upper elements*/
				scoreMatrix[i][j] =
						max(scoreMatrix[i-1][j], scoreMatrix[i][j-1]);
			}
		}
	}
	return scoreMatrix[sizeB][sizeA];
}

void sendMpiMessage(mtype *buffer, int count, int destICluster, int destJCluster, int clusterColumns) {
	const int destRank = destICluster *clusterColumns + destJCluster;
	for (int k = 0; k < count; k++)
		MPI_Send(&buffer[k], 1, MPI_UNSIGNED_SHORT, destRank, 0, MPI_COMM_WORLD);
}

void receiveMpiMessage(mtype *buffer, int count, int srcICluster, int srcJCluster, int clusterColumns) {
	const int srcRank = srcICluster *clusterColumns + srcJCluster;
	for (int k = 0; k < count; k++)
		MPI_Recv(&buffer[k], 1, MPI_UNSIGNED_SHORT, srcRank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

// Block decomposition based on "Implementation and Performance Evaluation of Parallel LCS on a Multicore Cluster" (Lauredo et al., SSCAD 2014)
int parallelMpi(int numColumns, int numRows, int clusterColumns, int clusterRows, char *seqA, char *seqB, int mpiRank) {
	int const iCluster = mpiRank / clusterColumns;
	int const jCluster = mpiRank % clusterColumns;

	// Plain division (numColumns / clusterColumns) does not work, breaks when there is a remainder,
	// the last block in each dimension absorbs it
	int const baseChunkColumns = numColumns / clusterColumns;
	int const baseChunkRows = numRows / clusterRows;
	int const chunkColumns = (jCluster == clusterColumns - 1) ? (numColumns - baseChunkColumns * (clusterColumns - 1)) : baseChunkColumns;
	int const chunkRows = (iCluster == clusterRows - 1) ? (numRows - baseChunkRows * (clusterRows - 1)) : baseChunkRows;

	char *currentA = seqA + jCluster * baseChunkColumns;
	char *currentB = seqB + iCluster * baseChunkRows;

	mtype **MP = allocateScoreMatrix(chunkColumns, chunkRows);

	// If we aren't the first one executing then we need info from the previous cluster
	for (int j = 0; j <= chunkColumns; j++)
		MP[0][j] = 0;

	if (iCluster > 0)
		receiveMpiMessage(MP[0], chunkColumns + 1, iCluster - 1, jCluster, clusterColumns);

	for (int i = 0; i <= chunkRows; i++)
		MP[i][0] = 0;

	if (jCluster > 0) {
		mtype *firstColumn = (mtype *) malloc((chunkRows + 1) *sizeof(mtype));
		receiveMpiMessage(firstColumn, chunkRows + 1, iCluster, jCluster - 1, clusterColumns);

		for (int i = 0; i <= chunkRows; i++)
			MP[i][0] = firstColumn[i];

		free(firstColumn);
	}

	int const lcs = LCS(MP, chunkColumns, chunkRows, currentA, currentB);

	if (iCluster < clusterRows - 1)
		sendMpiMessage(MP[chunkRows], chunkColumns + 1, iCluster + 1, jCluster, clusterColumns);

	if (jCluster < clusterColumns - 1) {
		mtype *lastColumn = (mtype *) malloc((chunkRows + 1) *sizeof(mtype));

		for (int i = 0; i <= chunkRows; i++)
			lastColumn[i] = MP[i][chunkColumns];

		sendMpiMessage(lastColumn, chunkRows + 1, iCluster, jCluster + 1, clusterColumns);
		free(lastColumn);
	}

	freeScoreMatrix(MP, chunkRows);

	if (jCluster == clusterColumns - 1 && iCluster == clusterRows - 1)
		return lcs;

	return -1;
}

int main(int argc, char **argv) {
	MPI_Init(&argc, &argv);

	const double totalStart = MPI_Wtime();

	int mpiRank, mpiSize;
	MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
	MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);

	printRankInfo(mpiRank, mpiSize);

	//read both sequences
	char *seqA = read_seq(argv[1]);
	char *seqB = read_seq(argv[2]);

	//find out sizes
	const int sizeA = strlen(seqA);
	const int sizeB = strlen(seqB);

	int clusterRows, clusterColumns;
	pickClusterGrid(argc, argv, mpiRank, &clusterRows, &clusterColumns);

	if (clusterRows * clusterColumns != mpiSize) {
		if (mpiRank == 0)
			fprintf(stderr, "clusterRows (%d) *clusterColumns (%d) must equal the MPI world size (%d)\n", clusterRows, clusterColumns, mpiSize);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	const double start = MPI_Wtime();
	const int score = parallelMpi(sizeA, sizeB, clusterColumns, clusterRows, seqA, seqB, mpiRank);
	const double parallelTime = MPI_Wtime() - start;

	free(seqA);
	free(seqB);

	const double totalTime = MPI_Wtime() - totalStart;
	const double seqTime = totalTime - parallelTime;

	// only the bottom-right cluster holds the final score
	if (score != -1) {
		printf("Score: %d\n", score);
		printf("Time: %f\n", parallelTime);
		printf("SeqTime: %f\n", seqTime);
		printf("SeqPercent: %f\n", (seqTime / totalTime) * 100.0);
		printf("TotalTime: %f\n", totalTime);
	}

	MPI_Finalize();

	return EXIT_SUCCESS;
}
