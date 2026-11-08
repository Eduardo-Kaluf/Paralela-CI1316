CC      = mpicc
CFLAGS  = -Wall -Wextra -g -std=c99 -fopenmp
BINS    = sequentialBase naiveParallel naiveMpi parallelMpi

.PHONY: all clean

.DEFAULT_GOAL := sequentialBase

all: $(BINS)

sequentialBase: 1sequentialBase.c sharedLibs.c
	$(CC) $(CFLAGS) $^ -o $@

naiveParallel: 2naiveParallel.c sharedLibs.c
	$(CC) $(CFLAGS) $^ -o $@

naiveMpi: 3naiveMpi.c sharedLibs.c
	$(CC) $(CFLAGS) $^ -o $@

parallelMpi: 4parallelMpi.c sharedLibs.c
	$(CC) $(CFLAGS) $^ -o $@

clean:
	rm -f *.o *~ $(BINS)
