#!/bin/bash
# compile each test with bmpi and with Open MPI, run with 4 processes, compare sorted output
cd "$(dirname "$0")"
for t in t*.c; do
  n=${t%.c}
  gcc -O2 -Wall -pthread -fopenmp -I ../../assets/bmpi $t -o /tmp/b_$n 2>/tmp/b_$n.err || { echo "BMPI COMPILE FAIL $t"; cat /tmp/b_$n.err; continue; }
  mpicc -O2 -fopenmp $t -o /tmp/o_$n 2>/tmp/o_$n.err || { echo "OMPI COMPILE FAIL $t"; head /tmp/o_$n.err; continue; }
  timeout 30 /tmp/b_$n > /tmp/b_$n.out 2>&1; eb=$?
  timeout 60 mpirun --oversubscribe --allow-run-as-root -np 4 /tmp/o_$n > /tmp/o_$n.out 2>&1; eo=$?
  if diff <(sort /tmp/b_$n.out) <(sort /tmp/o_$n.out) >/tmp/d_$n; then echo "SAME $t (exit $eb/$eo)"; else echo "DIFF $t (exit $eb/$eo)"; cat /tmp/d_$n | head -30; fi
done
