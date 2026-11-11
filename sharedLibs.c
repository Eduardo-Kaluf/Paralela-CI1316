#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#include "sharedLibs.h"

char *read_seq(char *fname) {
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

void freeScoreMatrix(mtype **scoreMatrix, int sizeB) {
    int i;
    for (i = 0; i < (sizeB + 1); i++)
        free(scoreMatrix[i]);
    free(scoreMatrix);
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

void printMatrix(char *seqA, char *seqB, mtype **scoreMatrix, int sizeA, int sizeB) {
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

void pickClusterGrid(int argc, char **argv, int mpiRank, int *clusterRows, int *clusterColumns) {
    if (argc <= 4) {
        if (mpiRank == 0)
            fprintf(stderr, "Usage: <program> <seqA> <seqB> <clusterRows> <clusterColumns>\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    *clusterRows = atoi(argv[3]);
    *clusterColumns = atoi(argv[4]);
}

void printRankInfo(int mpiRank, int mpiSize) {
    char hostname[MPI_MAX_PROCESSOR_NAME];
    int hostnameLen = 0;

    MPI_Get_processor_name(hostname, &hostnameLen);

    printf("Rank %d of %d running on %s\n", mpiRank, mpiSize, hostname);

    fflush(stdout);
}
