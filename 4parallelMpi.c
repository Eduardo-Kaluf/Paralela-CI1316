#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <mpi.h>

#include "sharedLibs.h"

#define TILE_SIZE 64

static void computeTile(mtype **scoreMatrix, char *seqA, char *seqB, int rowStart, int rowEnd, int colStart, int colEnd) {
	for (int i = rowStart; i < rowEnd; i++) {
		for (int j = colStart; j < colEnd; j++) {
			if (seqA[j - 1] == seqB[i - 1])
				scoreMatrix[i][j] = scoreMatrix[i - 1][j - 1] + 1;
			else
				scoreMatrix[i][j] = max(scoreMatrix[i-1][j], scoreMatrix[i][j-1]);
		}
	}
}

int parallelLCS(mtype ** scoreMatrix, int numColumns, int numRows, char *seqA, char *seqB) {
	const int tileRows = (numRows + TILE_SIZE - 1) / TILE_SIZE;
	const int tileCols = (numColumns + TILE_SIZE - 1) / TILE_SIZE;
	char *dep = (char *) malloc((size_t) tileRows *tileCols *sizeof(char));

	#pragma omp parallel
	#pragma omp single
	{
		for (int ti = 0; ti < tileRows; ti++) {
			for (int tj = 0; tj < tileCols; tj++) {

				int rowStart = 1 + ti * TILE_SIZE;
				int rowEnd = rowStart + TILE_SIZE;
				if (rowEnd > numRows + 1)
					rowEnd = numRows + 1;

				int colStart = 1 + tj * TILE_SIZE;
				int colEnd = colStart + TILE_SIZE;
				if (colEnd > numColumns + 1)
					colEnd = numColumns + 1;

				char *self = &dep[ti * tileCols + tj];

				if (ti > 0 && tj > 0) {
					char *up = &dep[(ti - 1) * tileCols + tj];
					char *left = &dep[ti * tileCols + (tj - 1)];
					#pragma omp task depend(in: *up, *left) depend(out: *self) firstprivate(rowStart, rowEnd, colStart, colEnd)
					computeTile(scoreMatrix, seqA, seqB, rowStart, rowEnd, colStart, colEnd);
				} else if (ti > 0) {
					char *up = &dep[(ti - 1) * tileCols + tj];
					#pragma omp task depend(in: *up) depend(out: *self) firstprivate(rowStart, rowEnd, colStart, colEnd)
					computeTile(scoreMatrix, seqA, seqB, rowStart, rowEnd, colStart, colEnd);
				} else if (tj > 0) {
					char *left = &dep[ti * tileCols + (tj - 1)];
					#pragma omp task depend(in: *left) depend(out: *self) firstprivate(rowStart, rowEnd, colStart, colEnd)
					computeTile(scoreMatrix, seqA, seqB, rowStart, rowEnd, colStart, colEnd);
				} else {
					#pragma omp task depend(out: *self) firstprivate(rowStart, rowEnd, colStart, colEnd)
					computeTile(scoreMatrix, seqA, seqB, rowStart, rowEnd, colStart, colEnd);
				}
			}
		}
	}

	free(dep);
	return scoreMatrix[numRows][numColumns];
}

// Sends a row/column of the local score matrix to the cluster at (destICluster, destJCluster)
void sendMpiMessage(mtype *buffer, int count, int destICluster, int destJCluster, int clusterColumns) {
	const int destRank = destICluster *clusterColumns + destJCluster;
	MPI_Send(buffer, count, MPI_UNSIGNED_SHORT, destRank, 0, MPI_COMM_WORLD);
}

// Receives a row/column of a neighbour's score matrix into buffer
void receiveMpiMessage(mtype *buffer, int count, int srcICluster, int srcJCluster, int clusterColumns) {
	const int srcRank = srcICluster *clusterColumns + srcJCluster;
	MPI_Recv(buffer, count, MPI_UNSIGNED_SHORT, srcRank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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
		mtype *firstColumn = (mtype *) malloc((chunkRows + 1) * sizeof(mtype));
		receiveMpiMessage(firstColumn, chunkRows + 1, iCluster, jCluster - 1, clusterColumns);
		for (int i = 0; i <= chunkRows; i++)
			MP[i][0] = firstColumn[i];
		free(firstColumn);
	}

	int const lcs = parallelLCS(MP, chunkColumns, chunkRows, currentA, currentB);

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
			fprintf(stderr, "clusterRows (%d) *clusterColumns (%d) must equal the MPI world size (%d)\n",
					clusterRows, clusterColumns, mpiSize);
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
