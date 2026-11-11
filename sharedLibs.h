#ifndef SHAREDLIBS_H
#define SHAREDLIBS_H

#ifndef max
#define max( a, b ) ( ((a) > (b)) ? (a) : (b) )
#endif

typedef unsigned short mtype;

char* read_seq(char *fname);

mtype ** allocateScoreMatrix(int sizeA, int sizeB);

void freeScoreMatrix(mtype **scoreMatrix, int sizeB);

void initScoreMatrix(mtype ** scoreMatrix, int sizeA, int sizeB);

void printMatrix(char * seqA, char * seqB, mtype ** scoreMatrix, int sizeA, int sizeB);

void pickClusterGrid(int argc, char **argv, int mpiRank, int *clusterRows, int *clusterColumns);

void printRankInfo(int mpiRank, int mpiSize);

#endif //SHAREDLIBS_H
