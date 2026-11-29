/*
 * Program 2B: Distributed prime counter with MPI_Bcast + MPI_Gather
 * -----------------------------------------------------------------
 * Root reads a and b from argv, packs them into range[2] = {a, b} and
 * broadcasts them with ONE MPI_Bcast. Process r checks
 *     [a + r*chunk, a + (r+1)*chunk - 1]   (clamped to b),
 * where chunk = ceil((b - a + 1) / p) so the whole range is covered even
 * when p does not divide its length. Local counts are collected at root
 * with MPI_Gather into counts[p].
 *
 * Build: mpicc -Wall -O2 -o q2b_prime_counter q2b_prime_counter.c
 * Run:   mpirun -np 4 ./q2b_prime_counter 2 100000
 *        (known answer: pi(100000) = 9592 primes)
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

/* Trial division by 2, 3 and then 6k +/- 1 up to sqrt(n). */
static int is_prime(long n)
{
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0 || n % 3 == 0) return 0;
    for (long d = 5; d * d <= n; d += 6)
        if (n % d == 0 || n % (d + 2) == 0)
            return 0;
    return 1;
}

int main(int argc, char *argv[])
{
    int rank, p;
    long range[2] = {0, 0}; /* packed {a, b} for the single broadcast */

    /* MPI_Init: start the MPI environment. */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* Return error codes so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: process id and process count. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    int valid = 1;
    if (rank == 0) {
        if (argc != 3) {
            fprintf(stderr, "Usage: mpirun -np <p> %s <a> <b>\n", argv[0]);
            valid = 0;
        } else {
            char *e1, *e2;
            range[0] = strtol(argv[1], &e1, 10);
            range[1] = strtol(argv[2], &e2, 10);
            if (*e1 || *e2 || range[0] > range[1]) {
                fprintf(stderr, "Error: need integers a <= b\n");
                valid = 0;
            }
        }
    }
    /* MPI_Bcast: tell everyone whether the input was valid so all ranks
     * exit together instead of hanging in the next collective. */
    MPI_CHECK(MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD));
    if (!valid) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* MPI_Bcast: ONE call sends the packed 2-element array {a, b} from
     * root to all processes. */
    MPI_CHECK(MPI_Bcast(range, 2, MPI_LONG, 0, MPI_COMM_WORLD));
    long a = range[0], b = range[1];

    long len = b - a + 1;
    long chunk = (len + p - 1) / p;            /* ceiling division */
    long lo = a + (long)rank * chunk;
    long hi = a + (long)(rank + 1) * chunk - 1;
    if (hi > b) hi = b;                         /* clamp last block   */

    int local_count = 0;
    for (long n = lo; n <= hi; n++)
        local_count += is_prime(n);

    int *counts = NULL;
    if (rank == 0) {
        counts = malloc(p * sizeof(int));
        if (!counts) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    /* MPI_Gather: each rank contributes 1 int (its local_count); root
     * receives them in rank order into counts[0..p-1]. */
    MPI_CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0,
                         MPI_COMM_WORLD));

    if (rank == 0) {
        int total = 0;
        printf("Range [%ld, %ld], p = %d, chunk = %ld\n", a, b, p, chunk);
        for (int r = 0; r < p; r++) {
            long rlo = a + (long)r * chunk;
            long rhi = a + (long)(r + 1) * chunk - 1;
            if (rhi > b) rhi = b;
            printf("  Process %d: range [%ld, %ld] -> local count = %d\n",
                   r, rlo, rhi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %ld and %ld: %d\n", a, b, total);
        if (a == 2 && b == 100000)
            printf("Verification vs known pi(100000) = 9592: %s\n",
                   total == 9592 ? "PASS" : "FAIL");
        free(counts);
    }

    /* MPI_Finalize: clean shutdown of MPI. */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
