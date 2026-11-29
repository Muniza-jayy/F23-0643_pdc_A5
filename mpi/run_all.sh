#!/usr/bin/env bash
# Runs every Q1/Q2 program with the process counts the assignment asks for
# and saves each output to outputs/<name>.txt (also echoed to the terminal).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
MPIRUN="mpirun --oversubscribe"

run() {  # run <outfile> <np> <cmd...>
    local out=$1 np=$2; shift 2
    echo "\$ mpirun -np $np $*" | tee "outputs/$out.txt"
    $MPIRUN -np "$np" "$@" 2>&1 | tee -a "outputs/$out.txt"
    echo | tee -a "outputs/$out.txt"
}

run q1a_chain_np4              4 bin/q1a_chain
run q1b_ring_blocking_np4      4 bin/q1b_ring_blocking
run q1b_ring_blocking_np6      6 bin/q1b_ring_blocking
run q1b_ring_nonblocking_np4   4 bin/q1b_ring_nonblocking
run q1b_ring_nonblocking_np6   6 bin/q1b_ring_nonblocking
run q1c_alltoall_np3           3 bin/q1c_alltoall
run q1c_alltoall_ssend_np3     3 bin/q1c_alltoall_ssend
run q2a_scatter_reduce_np1     1 bin/q2a_scatter_reduce
run q2a_scatter_reduce_np2     2 bin/q2a_scatter_reduce
run q2a_scatter_reduce_np4     4 bin/q2a_scatter_reduce
run q2b_prime_counter_np4      4 bin/q2b_prime_counter 2 100000
run q2c_matvec_np2             2 bin/q2c_matvec
run q2c_matvec_np4             4 bin/q2c_matvec
