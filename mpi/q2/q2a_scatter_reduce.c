/*
 * Program 2A: Parallel array sum with MPI_Scatter + MPI_Reduce
 * ------------------------------------------------------------
 * Root builds arr[i] = i + 1 for i = 0..N-1 (N = 1,000,000), MPI_Scatter
 * hands each of the p processes an equal chunk of N/p elements, each process
 * sums its chunk, and MPI_Reduce(MPI_SUM) combines the partial sums at root.
 * Root checks the result against N*(N+1)/2 and prints PASS/FAIL + time.
 *
 * If p does not divide N, the N % p leftover elements at the tail are summed
 * by root itself (MPI_Scatter requires equal counts).
 *
 * Build: mpicc -Wall -O2 -o q2a_scatter_reduce q2a_scatter_reduce.c
 * Run:   mpirun -np 1 ./q2a_scatter_reduce
 *        mpirun -np 2 ./q2a_scatter_reduce
 *        mpirun -np 4 ./q2a_scatter_reduce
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

#define N 1000000

int main(int argc, char *argv[])
{
    int rank, p;
    int *arr = NULL;

    /* MPI_Init: start the MPI environment. */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* Return error codes so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: process id and process count. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    int chunk = N / p;     /* elements per process via MPI_Scatter */
    int leftover = N % p;  /* tail elements summed by root         */

    if (rank == 0) {
        arr = malloc((size_t)N * sizeof(int));
        if (!arr) {
            fprintf(stderr, "Root: malloc failed\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (int i = 0; i < N; i++)
            arr[i] = i + 1;
    }

    int *local = malloc((size_t)chunk * sizeof(int));
    if (!local && chunk > 0) {
        fprintf(stderr, "Process %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* MPI_Barrier: line all processes up so the timer measures only the
     * parallel section, not process start-up skew. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* MPI_Wtime: wall-clock time in seconds (start of parallel section). */
    double t0 = MPI_Wtime();

    /* MPI_Scatter: root splits arr into p contiguous blocks of 'chunk' ints;
     * block k is delivered into 'local' on rank k (root keeps block 0). */
    MPI_CHECK(MPI_Scatter(arr, chunk, MPI_INT, local, chunk, MPI_INT, 0,
                          MPI_COMM_WORLD));

    long long local_sum = 0;
    for (int i = 0; i < chunk; i++)
        local_sum += local[i];
    if (rank == 0)
        for (int i = N - leftover; i < N; i++)
            local_sum += arr[i];

    long long global_sum = 0;
    /* MPI_Reduce: add every process's local_sum (MPI_SUM over
     * MPI_LONG_LONG) and deliver the result to root only. */
    MPI_CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM,
                         0, MPI_COMM_WORLD));

    /* MPI_Wtime: end of the parallel section. */
    double elapsed = MPI_Wtime() - t0;

    /* MPI_Gather (reporting only): collect every rank's local_sum at root
     * so root can print them in rank order. Output written by different
     * ranks is not ordered by MPI, so printing from each rank would mix
     * lines into root's summary. */
    long long *partials = NULL;
    if (rank == 0) {
        partials = malloc(p * sizeof(long long));
        if (!partials) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    MPI_CHECK(MPI_Gather(&local_sum, 1, MPI_LONG_LONG, partials, 1,
                         MPI_LONG_LONG, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        for (int r = 0; r < p; r++)
            printf("Process %d: summed %d elements, local_sum = %lld\n", r,
                   chunk + (r == 0 ? leftover : 0), partials[r]);
        free(partials);
    }

    if (rank == 0) {
        long long expected = (long long)N * (N + 1) / 2;
        printf("----------------------------------------------\n");
        printf("p = %d, N = %d, chunk = %d\n", p, N, chunk);
        printf("Global sum  = %lld\n", global_sum);
        printf("Expected    = %lld  (N*(N+1)/2)\n", expected);
        printf("Result      : %s\n", global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time (Scatter + local sum + Reduce): %.6f s\n",
               elapsed);
        free(arr);
    }

    free(local);
    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
