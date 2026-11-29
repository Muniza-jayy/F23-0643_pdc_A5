# Q1 & Q2: MPI C programs

## Build and run

You need Open MPI (`brew install open-mpi` on macOS, `sudo apt install openmpi-bin libopenmpi-dev` on Ubuntu).

```bash
cd mpi
make          # compiles everything into bin/
make run      # runs every program with the required -np values; saves outputs/*.txt
```

`run_all.sh` passes `--oversubscribe`, so p = 6 also works on machines with fewer cores.

## Programs

| Program | File | Run | Key idea |
|---|---|---|---|
| 1A chain | `q1/q1a_chain.c` | `mpirun -np 4 bin/q1a_chain` | Tags 100/101/102 on each hop. 42 → 84 → 94 |
| 1B blocking ring | `q1/q1b_ring_blocking.c` | `-np 4` / `-np 6` | Even ranks send first and odd ranks receive first, which breaks the circular wait |
| 1B non-blocking ring | `q1/q1b_ring_nonblocking.c` | `-np 4` / `-np 6` | `MPI_Irecv` + `MPI_Isend` + `MPI_Waitall` |
| 1C all-to-all | `q1/q1c_alltoall.c` | `mpirun -np 3 bin/q1c_alltoall` | Pairwise ordered exchange: lower rank sends first. All ranks visit pairs in the same global order, so the wait-for graph has no cycle. `bin/q1c_alltoall_ssend` is the same code built with `MPI_Ssend`, which shows it does not rely on buffering |
| 2A sum | `q2/q2a_scatter_reduce.c` | `-np 1/2/4` | `MPI_Scatter` + `MPI_Reduce(MPI_SUM)`, PASS/FAIL check, `MPI_Wtime` |
| 2B primes | `q2/q2b_prime_counter.c` | `mpirun -np 4 bin/q2b_prime_counter 2 100000` | One `MPI_Bcast` of `{a,b}`, `MPI_Gather` of counts. Total 9592 ✔ |
| 2C mat-vec | `q2/q2c_matvec.c` | `-np 2` / `-np 4` | `MPI_Bcast` x, `MPI_Scatter` rows, `MPI_Gather` y, serial check |

Every program checks each MPI return code with an `MPI_CHECK` macro (the error handler is set to `MPI_ERRORS_RETURN`). On failure the macro prints the error string and calls `MPI_Abort`.

The captured terminal output of every run is in [`outputs/`](outputs/). Use these files, or re-run `make run`, when taking the screenshots. In the ring and 1C programs the order of the printed lines varies from run to run, because the processes print concurrently. The values themselves are always the same.
