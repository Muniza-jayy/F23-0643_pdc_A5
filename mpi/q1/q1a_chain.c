/*
 * Program 1A: Point-to-Point Message Chain
 * ----------------------------------------
 * Runs with exactly 4 processes:
 *   P0: x = 42             --(tag 100)--> P1
 *   P1: x = x * 2  (84)    --(tag 101)--> P2
 *   P2: x = x + 10 (94)    --(tag 102)--> P3
 *   P3: prints final value (94)
 *
 * Build: mpicc -Wall -O2 -o q1a_chain q1a_chain.c
 * Run:   mpirun -np 4 ./q1a_chain
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Error-checking wrapper: if an MPI call fails, print the MPI error string
 * and abort every process in the communicator. */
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

#define REQUIRED_PROCS 4
#define TAG_P0_TO_P1 100
#define TAG_P1_TO_P2 101
#define TAG_P2_TO_P3 102

int main(int argc, char *argv[])
{
    int rank, size, x;
    MPI_Status status;

    /* MPI_Init: start the MPI runtime; must precede every other MPI call. */
    MPI_CHECK(MPI_Init(&argc, &argv));

    /* Make MPI calls return error codes instead of aborting silently,
     * so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    /* MPI_Comm_rank: this process's id (0..size-1) in MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: total number of processes launched. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size != REQUIRED_PROCS) {
        if (rank == 0)
            fprintf(stderr, "Error: this program needs exactly %d processes "
                            "(got %d). Use: mpirun -np 4 ./q1a_chain\n",
                    REQUIRED_PROCS, size);
        /* MPI_Finalize: shut down MPI cleanly before exiting with error. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        x = 42;
        /* MPI_Send: blocking send of 1 MPI_INT to rank 1 with tag 100. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_P0_TO_P1, MPI_COMM_WORLD));
        printf("Process 0: initialized x = %d, sent %d to P1\n", x, x);
    } else if (rank == 1) {
        /* MPI_Recv: blocking receive of 1 MPI_INT from rank 0, tag 100. */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 0, TAG_P0_TO_P1, MPI_COMM_WORLD,
                           &status));
        int recvd = x;
        x *= 2;
        /* MPI_Send: forward the doubled value to rank 2 with tag 101. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 2, TAG_P1_TO_P2, MPI_COMM_WORLD));
        printf("Process 1: received %d from P0, sent %d (x*2) to P2\n",
               recvd, x);
    } else if (rank == 2) {
        /* MPI_Recv: receive the doubled value from rank 1, tag 101. */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 1, TAG_P1_TO_P2, MPI_COMM_WORLD,
                           &status));
        int recvd = x;
        x += 10;
        /* MPI_Send: forward x+10 to rank 3 with tag 102. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 3, TAG_P2_TO_P3, MPI_COMM_WORLD));
        printf("Process 2: received %d from P1, sent %d (x+10) to P3\n",
               recvd, x);
    } else { /* rank == 3 */
        /* MPI_Recv: receive the final value from rank 2, tag 102. */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 2, TAG_P2_TO_P3, MPI_COMM_WORLD,
                           &status));
        printf("Process 3: received %d from P2 -> FINAL VALUE = %d\n", x, x);
    }

    /* MPI_Finalize: release MPI resources; no MPI calls after this. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
