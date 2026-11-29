/*
 * Program 1B - Version 2: Ring with NON-BLOCKING communication (always safe)
 * --------------------------------------------------------------------------
 * Each process sends its rank to next = (rank+1)%p and receives from
 * prev = (rank-1+p)%p, using MPI_Irecv + MPI_Isend + MPI_Waitall.
 *
 * Why this is deadlock-free: MPI_Isend / MPI_Irecv return immediately after
 * *posting* the operation, so no process ever blocks before its receive is
 * posted. MPI_Waitall then completes both operations; because every receive
 * is already posted, every send can be matched -> no circular wait,
 * regardless of the call order or of library buffering.
 *
 * Build: mpicc -Wall -O2 -o q1b_ring_nonblocking q1b_ring_nonblocking.c
 * Run:   mpirun -np 4 ./q1b_ring_nonblocking
 *        mpirun -np 6 ./q1b_ring_nonblocking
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
    /* Return error codes so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: process id and process count. */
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
    int sent = rank;  /* send buffer: must not be modified until Waitall */
    int val = -1;     /* receive buffer: valid only after Waitall        */
    MPI_Request reqs[2];
    MPI_Status stats[2];

    /* MPI_Irecv: post a non-blocking receive of 1 int from 'prev'.
     * Posting the receive first lets the incoming message land directly
     * in 'val' without extra buffering. */
    MPI_CHECK(MPI_Irecv(&val, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                        &reqs[0]));

    /* MPI_Isend: post a non-blocking send of our rank to 'next'. */
    MPI_CHECK(MPI_Isend(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD,
                        &reqs[1]));

    /* MPI_Waitall: block until BOTH requests complete; after this 'val'
     * holds the received data and 'sent' may be reused. */
    MPI_CHECK(MPI_Waitall(2, reqs, stats));

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sent, next, val, prev);

    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
