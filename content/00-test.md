---
title: Smoke test
part: Part I · Foundations
focus: test
time: 1 h
summary: test
---
## A section

```c
#include <stdio.h>
#include <omp.h>
int main(void) {
    int n = 0;
    #pragma omp parallel reduction(+:n)
    n += 1;
    printf("threads: %d\n", n > 0);
    return 0;
}
```

```c
// mpirun -np 3
#include <stdio.h>
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r, s;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    int t;
    MPI_Allreduce(&r, &t, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("rank %d of %d total %d\n", r, s, t);
    MPI_Finalize();
    return 0;
}
```

```c deadlock
// mpirun -np 2
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r, x = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Recv(&x, 1, MPI_INT, 1 - r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Finalize();
    return 0;
}
```

:::exercise Sum of ranks
Return the sum of all ranks.
```c starter
#include <mpi.h>
int rank_sum(MPI_Comm c) { int r; MPI_Comm_rank(c, &r); return r; }
```
```c solution
#include <mpi.h>
int rank_sum(MPI_Comm c) { int r, s; MPI_Comm_rank(c, &r); MPI_Allreduce(&r, &s, 1, MPI_INT, MPI_SUM, c); return s; }
```
```c tests
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); CM_RANK(r);
    CHECK_INT(rank_sum(MPI_COMM_WORLD), 6);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L2** test
:::

:::quiz single
Q?
- [x] a
- [ ] b
> because
:::

:::widget schedule
:::
