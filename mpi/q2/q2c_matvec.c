/*
 * Program 2C: Matrix-vector multiplication y = A*x with Bcast/Scatter/Gather
 * --------------------------------------------------------------------------
 * Root builds an M x M matrix A[i][j] = i + j and vector x[i] = i + 1
 * (M = 8). x is broadcast to everyone with MPI_Bcast, the rows of A are
 * distributed with MPI_Scatter (M/p rows each), every process computes its
 * slice of y, and MPI_Gather assembles the full y at root. Root then
 * recomputes y serially and compares element by element.
 *
 * Build: mpicc -Wall -O2 -o q2c_matvec q2c_matvec.c
 * Run:   mpirun -np 2 ./q2c_matvec
 *        mpirun -np 4 ./q2c_matvec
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

#define M 8

int main(int argc, char *argv[])
{
    int rank, p;
    double A[M * M];   /* row-major; only meaningful on root */
    double x[M];
    double y[M];

    /* MPI_Init: start the MPI environment. */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* Return error codes so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: process id and process count. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    if (M % p != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: M = %d must be divisible by p = %d "
                            "(use p = 1, 2, 4 or 8)\n", M, p);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int rows = M / p;  /* rows of A owned by each process */

    if (rank == 0) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < M; j++)
                A[i * M + j] = i + j;
            x[i] = i + 1;
        }
    }

    /* MPI_Bcast: copy the whole vector x (M doubles) from root to all. */
    MPI_CHECK(MPI_Bcast(x, M, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    double local_A[M * M];   /* big enough for any p >= 1 */
    double local_y[M];

    /* MPI_Scatter: A is row-major, so 'rows' consecutive rows are
     * rows*M contiguous doubles. Rank k receives rows [k*rows, (k+1)*rows). */
    MPI_CHECK(MPI_Scatter(A, rows * M, MPI_DOUBLE, local_A, rows * M,
                          MPI_DOUBLE, 0, MPI_COMM_WORLD));

    /* Local multiply: local_y[r] = sum_j local_A[r][j] * x[j]. */
    for (int r = 0; r < rows; r++) {
        double s = 0.0;
        for (int j = 0; j < M; j++)
            s += local_A[r * M + j] * x[j];
        local_y[r] = s;
    }
    /* MPI_Gather: each rank sends its 'rows' results; root stores them in
     * rank order, which is exactly the row order of y. */
    MPI_CHECK(MPI_Gather(local_y, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE, 0,
                         MPI_COMM_WORLD));

    if (rank == 0) {
        double y_serial[M];
        int ok = 1;
        for (int i = 0; i < M; i++) {
            double s = 0.0;
            for (int j = 0; j < M; j++)
                s += A[i * M + j] * x[j];
            y_serial[i] = s;
            if (y_serial[i] != y[i]) /* exact: all values are small ints */
                ok = 0;
        }
        /* Root prints the row ownership itself: printing from every rank
         * would interleave with this table (MPI does not order stdout). */
        printf("p = %d, M = %d, rows per process = %d\n", p, M, rows);
        for (int r = 0; r < p; r++)
            printf("  Process %d: computed rows %d..%d\n", r, r * rows,
                   (r + 1) * rows - 1);
        printf("------------------------------------------\n");
        printf("  i |  y_parallel |  y_serial\n");
        for (int i = 0; i < M; i++)
            printf(" %2d | %11.1f | %9.1f\n", i, y[i], y_serial[i]);
        printf("Parallel vs serial: %s\n", ok ? "MATCH (PASS)" : "MISMATCH (FAIL)");
    }

    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
