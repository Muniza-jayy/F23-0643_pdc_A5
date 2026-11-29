/*
 * Program 1C: Bidirectional all-to-all exchange using only MPI_Send/MPI_Recv
 * --------------------------------------------------------------------------
 * Every process r holds local_data[i] = r*10 + i  (i = 0..p-1).
 * Process r sends local_data[j] to process j (j != r) and stores the integer
 * it receives from process j in recv_buf[j]. recv_buf[r] keeps its own
 * local_data[r]. Afterwards, on process j: recv_buf[i] == i*10 + j.
 *
 * DEADLOCK-FREE STRATEGY (pairwise ordered exchange):
 *   Each process walks through its partners j = 0,1,...,p-1 in ascending
 *   order. For the pair (rank, j):
 *       lower rank : MPI_Send  then MPI_Recv
 *       higher rank: MPI_Recv  then MPI_Send
 *   - Inside one pair, exactly one side sends while the other receives, so
 *     the pair never has both sides blocked in MPI_Send.
 *   - Across pairs, every process visits the pairs {min,max} in the same
 *     global (lexicographic) order: P_i handles (0,i),(1,i),...,(i-1,i),
 *     (i,i+1),...  A process can only wait on a partner that is busy with
 *     an EARLIER pair in that global order, so the wait-for graph has no
 *     cycle -> no deadlock, even if MPI_Send is fully synchronous.
 *   Proof that we never rely on eager buffering: compile with -DUSE_SSEND
 *   and every MPI_Send becomes MPI_Ssend (fully synchronous); the program
 *   still completes.
 *
 * Build: mpicc -Wall -O2 -o q1c_alltoall q1c_alltoall.c
 * Run:   mpirun -np 3 ./q1c_alltoall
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

#define TAG_A2A 7

/* SEND is MPI_Send by default; -DUSE_SSEND swaps in MPI_Ssend (same
 * signature, but it never buffers) to demonstrate deadlock freedom. */
#ifdef USE_SSEND
#define SEND MPI_Ssend
#else
#define SEND MPI_Send
#endif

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

    int *local_data = malloc(p * sizeof(int));
    int *recv_buf = malloc(p * sizeof(int));
    if (!local_data || !recv_buf) {
        fprintf(stderr, "Process %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (int i = 0; i < p; i++) {
        local_data[i] = rank * 10 + i;
        recv_buf[i] = -1;
    }
    recv_buf[rank] = local_data[rank]; /* own slot: no communication needed */

    MPI_Status status;
    for (int j = 0; j < p; j++) {
        if (j == rank)
            continue;
        if (rank < j) {
            /* Lower rank of the pair: MPI_Send local_data[j] to j first ... */
            MPI_CHECK(SEND(&local_data[j], 1, MPI_INT, j, TAG_A2A,
                               MPI_COMM_WORLD));
            /* ... then MPI_Recv j's element destined for us into recv_buf[j]. */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_A2A,
                               MPI_COMM_WORLD, &status));
        } else {
            /* Higher rank of the pair: MPI_Recv first (matches j's send) ... */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_A2A,
                               MPI_COMM_WORLD, &status));
            /* ... then MPI_Send local_data[j] back to j (j is now receiving). */
            MPI_CHECK(SEND(&local_data[j], 1, MPI_INT, j, TAG_A2A,
                               MPI_COMM_WORLD));
        }
    }

    /* Verify: on process 'rank', recv_buf[i] must equal i*10 + rank. */
    int ok = 1;
    for (int i = 0; i < p; i++)
        if (recv_buf[i] != i * 10 + rank)
            ok = 0;

    /* Build the whole line first so lines from different ranks don't mix. */
    char line[1024];
    int off = snprintf(line, sizeof line, "Process %d: recv_buf[] = [", rank);
    for (int i = 0; i < p && off < (int)sizeof line; i++)
        off += snprintf(line + off, sizeof line - off, "%s%d",
                        i ? ", " : "", recv_buf[i]);
    snprintf(line + off, sizeof line - off, "]  -> %s",
             ok ? "VERIFIED (recv_buf[i] == i*10 + rank)" : "MISMATCH");
    printf("%s\n", line);

    free(local_data);
    free(recv_buf);
    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
