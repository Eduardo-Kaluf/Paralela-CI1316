#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sharedLibs.h"

int LCS(mtype **scoreMatrix, int sizeA, int sizeB, char *seqA, char *seqB) {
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

int main(int argc, char **argv) {
	//read both sequences
	char *seqA = read_seq(argv[1]);
	char *seqB = read_seq(argv[2]);

	//find out sizes
	const int sizeA = strlen(seqA);
	const int sizeB = strlen(seqB);

	// allocate LCS score matrix
	mtype **scoreMatrix = allocateScoreMatrix(sizeA, sizeB);

	//initialize LCS score matrix
	initScoreMatrix(scoreMatrix, sizeA, sizeB);

	//fill up the rest of the matrix and return final score (element locate at the last line and collumn)
	mtype score = LCS(scoreMatrix, sizeA, sizeB, seqA, seqB);

	//print score
	printf("\nScore: %d\n", score);

	//free score matrix
	freeScoreMatrix(scoreMatrix, sizeB);

	return EXIT_SUCCESS;
}
