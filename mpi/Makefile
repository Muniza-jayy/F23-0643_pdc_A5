# Build all Q1/Q2 MPI programs:  make        Run them all:  make run
CC      = mpicc
CFLAGS  = -Wall -Wextra -O2
BIN     = bin
SRCS    = $(wildcard q1/*.c) $(wildcard q2/*.c)
PROGS   = $(patsubst %.c,$(BIN)/%,$(notdir $(SRCS))) $(BIN)/q1c_alltoall_ssend

all: $(BIN) $(PROGS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/%: q1/%.c
	$(CC) $(CFLAGS) -o $@ $<

$(BIN)/%: q2/%.c
	$(CC) $(CFLAGS) -o $@ $<

# Same 1C source with MPI_Ssend: proves no reliance on buffering
$(BIN)/q1c_alltoall_ssend: q1/q1c_alltoall.c
	$(CC) $(CFLAGS) -DUSE_SSEND -o $@ $<

run: all
	./run_all.sh

clean:
	rm -rf $(BIN) outputs

.PHONY: all run clean
