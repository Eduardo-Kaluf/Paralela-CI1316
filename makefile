CC      = mpicc

# 	pass the flag MODE=<option> in the command line: make MODE=debug
MODE 	?= optimized 

ifeq ($(MODE), debug) 
#	DEBUG: normal without compiler optimizations
	MODE_FLAGS 	= -g -O0
else
# 	OPTIMIZED: Maybe put the march=native and the -flto too?
 	MODE_FLAGS 	= -O3 
endif

CFLAGS  = -Wall -Wextra -std=c99 -fopenmp $(MODE_FLAGS)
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
