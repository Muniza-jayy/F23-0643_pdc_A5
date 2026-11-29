/*
 * Program 1B - Version 1: Ring with BLOCKING sends (deadlock fixed by ordering)
 * ---------------------------------------------------------------------------
 * Each process sends its rank to next = (rank+1)%p and receives from
 * prev = (rank-1+p)%p.
 *
 * Why naive code is unsafe: if EVERY process calls MPI_Send first, each one
 * may block until the matching MPI_Recv is posted. Since all processes are
 * stuck in MPI_Send, nobody reaches MPI_Recv -> circular wait -> deadlock
 * (it only "works" when the MPI library buffers small messages eagerly,
 * which the standard does not guarantee).
 *
 * Fix: break the circular wait by ordering the calls by parity:
 *   even ranks : Send to next, then Recv from prev
 *   odd ranks  : Recv from prev, then Send to next
 * Every even sender is matched by an odd receiver that is already waiting,
 * so at least one pair always makes progress. For odd p, ranks p-1 and 0 are
 * both even, but rank 1 (odd) receives first, which unblocks rank 0, and the
 * chain of completions propagates around the ring.
 *
 * Build: mpicc -Wall -O2 -o q1b_ring_blocking q1b_ring_blocking.c
 * Run:   mpirun -np 4 ./q1b_ring_blocking
 *        mpirun -np 6 ./q1b_ring_blocking
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Abort all processes with a readable message if an MPI call fails. */
#define MPI_CHECK(call)                                                   \
    do {                                                                  \
        int _err = (call);                                                \
        if (_err != MPI_SUCCESS) {                                        \
            char _msg[MPI_MAX_ERROR_STRING];                              \
            int _len;                                                     \
            MPI_Error_string(_err, _msg, &_len);                          \
            fprintf(stderr, "MPI error at %s:%d: %s\n", __FILE__,         \
                    __LINE__, _msg);                                      \
            MPI_Abort(MPI_COMM_WORLD, _err);                              \
        }                                                                 \
    } while (0)

#define TAG_RING 0

int main(int argc, char *argv[])
{
    int rank, p;

    /* MPI_Init: start the MPI environment. */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* Return error codes to the caller so MPI_CHECK can handle them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: who am I, and how many are we. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    if (p < 2) {
        if (rank == 0)
            fprintf(stderr, "Error: ring needs at least 2 processes.\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int next = (rank + 1) % p;
    int prev = (rank - 1 + p) % p;
    int sent = rank;
    int val = -1;
    MPI_Status status;

    if (rank % 2 == 0) {
        /* Even rank: MPI_Send first (blocking) - its odd neighbour 'next'
         * has already posted MPI_Recv, so this send can complete. */
        MPI_CHECK(MPI_Send(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
        /* Then MPI_Recv the value coming from 'prev'. */
        MPI_CHECK(MPI_Recv(&val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                           &status));
    } else {
        /* Odd rank: MPI_Recv first, satisfying the even sender 'prev'. */
        MPI_CHECK(MPI_Recv(&val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                           &status));
        /* Then MPI_Send our rank on to 'next' (an even rank now waiting). */
        MPI_CHECK(MPI_Send(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
    }

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sent, next, val, prev);

    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
