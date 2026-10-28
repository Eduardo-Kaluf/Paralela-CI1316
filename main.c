#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#ifndef max
#define max( a, b ) ( ((a) > (b)) ? (a) : (b) )
#endif

typedef unsigned short mtype;

/* Read sequence from a file to a char vector.
 Filename is passed as parameter */

char* read_seq(char *fname) {
	//file pointer
	FILE *fseq = NULL;
	//sequence size
	long size = 0;
	//sequence pointer
	char *seq = NULL;
	//sequence index
	int i = 0;

	//open file
	fseq = fopen(fname, "rt");
	if (fseq == NULL ) {
		printf("Error reading file %s\n", fname);
		exit(1);
	}

	//find out sequence size to allocate memory afterwards
	fseek(fseq, 0L, SEEK_END);
	size = ftell(fseq);
	rewind(fseq);

	//allocate memory (sequence)
	seq = (char *) calloc(size + 1, sizeof(char));
	if (seq == NULL ) {
		printf("Erro allocating memory for sequence %s.\n", fname);
		exit(1);
	}

	//read sequence from file
	while (!feof(fseq)) {
		seq[i] = fgetc(fseq);
		if ((seq[i] != '\n') && (seq[i] != EOF))
			i++;
	}
	//insert string terminator
	seq[i] = '\0';

	//close file
	fclose(fseq);

	//return sequence pointer
	return seq;
}

mtype ** allocateScoreMatrix(int sizeA, int sizeB) {
	int i;
	//Allocate memory for LCS score matrix
	mtype ** scoreMatrix = (mtype **) malloc((sizeB + 1) * sizeof(mtype *));
	for (i = 0; i < (sizeB + 1); i++)
		scoreMatrix[i] = (mtype *) malloc((sizeA + 1) * sizeof(mtype));
	return scoreMatrix;
}

void initScoreMatrix(mtype ** scoreMatrix, int sizeA, int sizeB) {
	int i, j;
	//Fill first line of LCS score matrix with zeroes
	for (j = 0; j < (sizeA + 1); j++)
		scoreMatrix[0][j] = 0;

	//Do the same for the first collumn
	for (i = 1; i < (sizeB + 1); i++)
		scoreMatrix[i][0] = 0;
}

int LCS(mtype ** scoreMatrix, int sizeA, int sizeB, char * seqA, char *seqB) {
	int i, j;
	for (i = 1; i < sizeB + 1; i++) {
		for (j = 1; j < sizeA + 1; j++) {
			if (seqA[j - 1] == seqB[i - 1]) {
				scoreMatrix[i][j] = scoreMatrix[i - 1][j - 1] + 1;
			} else {
				scoreMatrix[i][j] = max(scoreMatrix[i-1][j], scoreMatrix[i][j-1]);
			}
		}
	}
	return scoreMatrix[sizeB][sizeA];
}

int parallelLCS(mtype ** scoreMatrix, int numColumns, int numRows, char * seqA, char *seqB) {
	// Assuming we have infinite threads
	// For a generic solution this has to be split into processing chunks (TODO)
	// If we process only the amount of threads the CPU has, it can be too little and the overhead will take a huge amount of time
	#pragma omp parallel num_threads(numRows)
	{
        int id = omp_get_thread_num();
        int nThreads = omp_get_num_threads();
        int i = id + 1;
    	for (int offSet = 0; offSet < numColumns + nThreads - 1; offSet++) {
            int j = offSet - id + 1;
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

// Implementacao e Avaliacao de Desempenho do LCS Paralelo em Cluster Multicore
int parallelMpi(mtype ** scoreMatrix, int numColumns, int numRows, int clusterColumns, int clusterRows, char * seqA, char *seqB, int mpiRank) {
//     iCluster = mpiRank / clusterColumns
//     jCluster = mpiRank % clusterColumns
//
//     chunkColumns = numColumns / clusterColumns
//     chunkRows = numRows    / clusterRows
//
       // Where should it start using the sequence
//     currentA = seqA + jCluster * chunkColumns
//     currentB = seqB + iCluster * chunkRows
//
//     MP = alloc_matrix(chunkRows + 1, chunkColumns + 1)
//
       // If we aren't the first one executing then we need info from the previous cluster
//     MP[0][0..chunkColumns] = 0
//     if (iCluster > 0)
//          MP[0][0..chunkColumns] = receiveMpiMessage(iCluster - 1, jCluster)
//     MP[0..chunkRows][0] = 0
//     if (jCluster > 0)
//          MP[0..chunkRows][0] = receiveMpiMessage(iCluster, jCluster - 1)
//
//     lcs = parallelLCS(MP, chunkColumns, chunkRows, currentA, currentB)
//
//     if (iCluster < clusterRows - 1)
//          sendMpiMessage (MP[chunkRows][0..chunkColumns], iCluster + 1, jCluster)
//
//     if (jCluster < clusterColumns - 1)
//          sendMpiMessage (MP[0..chunkRows][chunkColumns], iCluster, jCluster + 1)
//
//     free(MP)
//
//     if (jCluster == clusterColumns − 1 && iCluster == clusterRows − 1)
//          return lcs
//     else
//          return -1;
}

void printMatrix(char * seqA, char * seqB, mtype ** scoreMatrix, int sizeA,
		int sizeB) {
	int i, j;

	//print header
	printf("Score Matrix:\n");
	printf("========================================\n");

	//print LCS score matrix allong with sequences

	printf("    ");
	printf("%5c   ", ' ');

	for (j = 0; j < sizeA; j++)
		printf("%5c   ", seqA[j]);
	printf("\n");
	for (i = 0; i < sizeB + 1; i++) {
		if (i == 0)
			printf("    ");
		else
			printf("%c   ", seqB[i - 1]);
		for (j = 0; j < sizeA + 1; j++) {
			printf("%5d   ", scoreMatrix[i][j]);
		}
		printf("\n");
	}
	printf("========================================\n");
}

void freeScoreMatrix(mtype **scoreMatrix, int sizeB) {
	int i;
	for (i = 0; i < (sizeB + 1); i++)
		free(scoreMatrix[i]);
	free(scoreMatrix);
}

int main(int argc, char ** argv) {
	// sequence pointers for both sequences
	char *seqA, *seqB;

	// sizes of both sequences
	int sizeA, sizeB;

	//read both sequences
	seqA = read_seq("fileA.in");
	seqB = read_seq("fileB.in");

	//find out sizes
	sizeA = strlen(seqA);
	sizeB = strlen(seqB);

	// allocate LCS score matrix
	mtype ** scoreMatrix = allocateScoreMatrix(sizeA, sizeB);

	//initialize LCS score matrix
	initScoreMatrix(scoreMatrix, sizeA, sizeB);

	//fill up the rest of the matrix and return final score (element locate at the last line and collumn)
	mtype score = LCS(scoreMatrix, sizeA, sizeB, seqA, seqB);

	/* if you wish to see the entire score matrix,
	 for debug purposes, define DEBUGMATRIX. */
#ifdef DEBUGMATRIX
	printMatrix(seqA, seqB, scoreMatrix, sizeA, sizeB);
#endif

	//print score
	printf("\nScore: %d\n", score);

	//free score matrix
	freeScoreMatrix(scoreMatrix, sizeB);

	return EXIT_SUCCESS;
}
