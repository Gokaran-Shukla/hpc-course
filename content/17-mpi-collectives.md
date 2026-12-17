---
title: "MPI IV: Collective Communication"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★★ Core
time: 14 h
summary: Operations in which all processes of a communicator take part. The rules (every process calls, in the same order, with matching arguments; no tags; no synchronisation implied); barrier; broadcast; reduce and allreduce with all predefined operations, MINLOC/MAXLOC and the pair types, MPI_IN_PLACE, user-defined operations and reproducibility; scatter, gather and allgather and their v-variants with counts and displacements; all-to-all (alltoall, alltoallv, alltoallw); prefix sums (scan, exscan); reduce-scatter; the algorithms inside (binomial trees, recursive doubling, rings, Rabenseifner, pipelining) and their α–β costs; nonblocking collectives and overlap; MPI-4 persistent collectives; common errors and deadlocks with collectives. Project - distributed k-means clustering built from broadcast, allreduce, gather and MAXLOC.
---

Point-to-point messages involve two processes. Many parallel algorithms, however, need **all** processes to cooperate: distribute input data, combine partial results, agree on a convergence criterion, redistribute a matrix. Writing these with sends and receives is tedious, error-prone and slow: Module 14's project combined results at rank 0 with P − 1 sequential receives, while a tree needs only ⌈log₂ P⌉ steps. **Collective operations** provide these patterns as single calls, implemented with algorithms tuned for each machine. In practice, most MPI programs spend much of their communication time in a handful of collectives, above all `MPI_Allreduce`.

## 17.1 The rules of collectives

1. **Every process** of the communicator must call the collective; a collective on `MPI_COMM_WORLD` involves all processes, a collective on a sub-communicator (Module 19) only its members.
2. All processes must call the collectives on a given communicator **in the same order**. Collectives are matched by their order, not by tags (there are none).
3. The arguments must be **consistent**: the same root, the same operation, and matching amounts of data (the type signature of what one process sends must match what the other receives).
4. A blocking collective returns when the calling process's part is complete: its buffers may be reused (and for the receiving part, the result is there). It does **not** imply synchronisation: apart from `MPI_Barrier`, a process may leave a collective before others have entered it (e.g. the root of a broadcast can return as soon as its data is sent). Don't rely on either behaviour.
5. Collective and point-to-point traffic on the same communicator **don't interfere**: a collective never matches an `MPI_Recv`, and vice versa.

Root-based collectives (broadcast, reduce, scatter, gather) take a `root` argument: the rank that sends or receives "for everyone". Arguments that only matter at the root (e.g. the receive buffer of a gather) are ignored on other ranks.

:::quiz multi
Which programs are erroneous (P ≥ 2)?
- [x] `if (rank == 0) MPI_Bcast(&x, 1, MPI_INT, 0, comm);` with no broadcast on other ranks
- [x] Rank 0 calls `MPI_Bcast` then `MPI_Reduce`; the other ranks call `MPI_Reduce` then `MPI_Bcast`
- [x] Rank 0 calls `MPI_Bcast(…, root = 0, …)`, the others `MPI_Bcast(…, root = 1, …)`
- [ ] All ranks call `MPI_Bcast(buf, 1, MPI_INT, 0, comm)`, but only rank 0's `buf` holds a meaningful value
> Every process must call every collective, in the same order, with the same root. In a broadcast, only the root's buffer contents matter: that's the point.
:::

## 17.2 Barrier and broadcast

**`MPI_Barrier(comm)`** blocks until all processes of `comm` have called it. It's the only collective that guarantees synchronisation. Correct MPI programs rarely need it (messages and other collectives already order what must be ordered); its legitimate uses are timing (Module 14's `MPI_Barrier` before `MPI_Wtime`), tidying output, and separating phases when debugging. A barrier costs about log₂ P latencies.

**`MPI_Bcast(buf, count, type, root, comm)`** copies `count` elements from the root's `buf` into `buf` on every other process. Every process passes the same `count` and `type` (strictly: matching type signatures).

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    struct { int n; double tol; } params = {0, 0};
    if (rank == 0) { params.n = 1000; params.tol = 1e-8; }       /* e.g. read from an input file */
    MPI_Bcast(&params, sizeof params, MPI_BYTE, 0, MPI_COMM_WORLD);
    printf("rank %d: n = %d, tol = %g\n", rank, params.n, params.tol);
    MPI_Finalize();
    return 0;
}
```

Broadcasting a struct as `MPI_BYTE`s is fine between processes of the same architecture (the normal case on a cluster); Module 18 shows how to describe it with a derived datatype instead.

A typical program structure: rank 0 reads the input and **broadcasts** the parameters, everyone computes, results are **reduced** or **gathered** to rank 0, which writes the output. (For large inputs, MPI-IO lets every process read its part directly, Module 21.)

## 17.3 Reductions

**`MPI_Reduce(sendbuf, recvbuf, count, type, op, root, comm)`** combines the `count` elements of every process's `sendbuf` element by element with the operation `op`, and puts the result in the root's `recvbuf`. **`MPI_Allreduce`** (no root) puts it in every process's `recvbuf`: equivalent to a reduce followed by a broadcast, but faster.

The predefined operations:

| Op | Meaning | Types |
|---|---|---|
| `MPI_SUM`, `MPI_PROD` | sum, product | integers, floating point, complex |
| `MPI_MAX`, `MPI_MIN` | maximum, minimum | integers, floating point |
| `MPI_LAND`, `MPI_LOR`, `MPI_LXOR` | logical and, or, xor | integers (C), `MPI_C_BOOL` |
| `MPI_BAND`, `MPI_BOR`, `MPI_BXOR` | bitwise and, or, xor | integers, `MPI_BYTE` |
| `MPI_MAXLOC`, `MPI_MINLOC` | max / min **and the index** where it occurs | pair types (below) |
| `MPI_REPLACE`, `MPI_NO_OP` | only for one-sided accumulate operations | (Module 20) |

**`MPI_MAXLOC` and `MPI_MINLOC`** reduce pairs (value, index): the result is the extreme value and the index of the process (or element) that has it; for ties, the **smallest** index. The pair types are `MPI_DOUBLE_INT` (a struct of a `double` and an `int`), `MPI_FLOAT_INT`, `MPI_LONG_INT`, `MPI_2INT`, `MPI_SHORT_INT` and `MPI_LONG_DOUBLE_INT`. The index is usually the rank, but it can be anything, e.g. a global element index.

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double x = (rank * 37) % 11 + 0.5;                            /* 0.5, 4.5, 8.5, 1.5 */
    double sum, mx;
    MPI_Reduce(&x, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);      /* only rank 0 gets it */
    MPI_Allreduce(&x, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);       /* everyone gets it    */

    struct { double val; int rank; } in = {x, rank}, out;
    MPI_Allreduce(&in, &out, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

    int v[3] = {rank, rank * rank, 1}, tot[3];
    MPI_Allreduce(v, tot, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);         /* element by element */
    if (rank == 0) printf("sum %g (only valid on the root)\n", sum);
    if (rank == size - 1)
        printf("rank %d: max %g, min %g on rank %d, sums %d %d %d\n",
               rank, mx, out.val, out.rank, tot[0], tot[1], tot[2]);
    MPI_Finalize();
    return 0;
}
```

**`MPI_IN_PLACE`.** To reduce into the same buffer that holds the input, pass `MPI_IN_PLACE` as the send buffer: in `MPI_Allreduce` on every process (`MPI_Allreduce(MPI_IN_PLACE, buf, n, …)`), in `MPI_Reduce` **only on the root** (the other ranks pass their data as usual; their `recvbuf` is ignored). It saves a buffer and a copy. Passing the same pointer as both buffers without `MPI_IN_PLACE` is erroneous (the buffers must not alias).

**User-defined operations.** `MPI_Op_create(func, commute, &op)` registers a function `void func(void *in, void *inout, int *len, MPI_Datatype *type)` that computes `inout[i] = in[i] ∘ inout[i]` for `i < *len`. The operation must be **associative**; `commute = 1` declares it also commutative, allowing MPI more freedom in the order. Example: the maximum absolute value, or the product of 2×2 matrices (associative but not commutative). Free it with `MPI_Op_free`.

```c
// mpirun -np 4
#include <stdio.h>
#include <math.h>
#include <mpi.h>

/* inout[i] = the value with the larger magnitude, keeping its sign */
static void absmax(void *in, void *inout, int *len, MPI_Datatype *type) {
    (void)type;
    double *a = in, *b = inout;
    for (int i = 0; i < *len; i++)
        if (fabs(a[i]) > fabs(b[i])) b[i] = a[i];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double x = (rank % 2 ? -1.0 : 1.0) * (rank + 1);             /* 1, -2, 3, -4 */
    MPI_Op op;
    MPI_Op_create(absmax, 1, &op);                                 /* commutative */
    double r;
    MPI_Allreduce(&x, &r, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
    if (rank == 0) printf("value with the largest magnitude: %g\n", r);
    MPI_Op_free(&op);
    MPI_Finalize();
    return 0;
}
```

**Reproducibility.** Floating-point addition is not associative, so the result of an `MPI_SUM` reduction depends on the order in which partial sums are combined, which depends on the algorithm, the number of processes and possibly the message sizes. The MPI standard only "advises" implementations to return the same result for the same inputs, process count and distribution, and most do; but results with 4 and 8 processes will usually differ in the last bits. When bit-reproducibility matters: reduce in a fixed order yourself (gather and add sequentially, slow), use higher precision or compensated (Kahan) summation in a user-defined operation, or use integer/fixed-point accumulation, which is associative.

:::quiz single
Four processes hold x = 3, 7, 7, 2 and call `MPI_Allreduce` with `MPI_MAXLOC` on (x, rank) pairs. What does every process get?
- [ ] (7, 2)
- [x] (7, 1)
- [ ] (7, 1) on even ranks and (7, 2) on odd ranks
- [ ] (19, 3)
> For equal values, MAXLOC returns the smallest index: rank 1.
:::

:::quiz multi
Which uses of `MPI_IN_PLACE` are correct?
- [x] `MPI_Allreduce(MPI_IN_PLACE, buf, n, MPI_DOUBLE, MPI_SUM, comm)` on all ranks
- [x] `MPI_Reduce(MPI_IN_PLACE, buf, n, MPI_DOUBLE, MPI_SUM, 0, comm)` on rank 0, and `MPI_Reduce(buf, NULL, n, MPI_DOUBLE, MPI_SUM, 0, comm)` on the others
- [ ] `MPI_Reduce(MPI_IN_PLACE, buf, n, MPI_DOUBLE, MPI_SUM, 0, comm)` on all ranks
- [ ] `MPI_Allreduce(buf, buf, n, MPI_DOUBLE, MPI_SUM, comm)` on all ranks
> In MPI_Reduce, only the root may pass MPI_IN_PLACE (the others must supply their data). Aliased buffers without MPI_IN_PLACE are erroneous.
:::

:::exercise Every rank needs the mean
`global_mean(x, n)` is called by every process with its local array; it must return the mean of **all** elements of all processes, **on every process**. The starter returns the right value only on rank 0. Fix it.
```c starter
#include <mpi.h>
double global_mean(const double *x, int n) {
    double local[2] = {0, (double)n}, global[2] = {0, 0};
    for (int i = 0; i < n; i++) local[0] += x[i];
    MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global[1] > 0 ? global[0] / global[1] : 0.0;
}
```
```c solution
#include <mpi.h>
double global_mean(const double *x, int n) {
    double local[2] = {0, (double)n}, global[2] = {0, 0};      /* {sum, count} */
    for (int i = 0; i < n; i++) local[0] += x[i];
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);   /* result on every rank */
    return global[1] > 0 ? global[0] / global[1] : 0.0;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    double x[4];
    int n = rank + 1;                                  /* 1, 2, 3, 4 elements: 10 in total */
    for (int i = 0; i < n; i++) x[i] = rank;           /* 0 + 1+1 + 2+2+2 + 3+3+3+3 = 20 */
    CHECK_DBL(global_mean(x, n), 2.0, 1e-12);
    CHECK_DBL(global_mean(x, 0), 0.0, 0);              /* no elements anywhere */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** Reduce two numbers at once, the local sum and the local count, packed in one array: one collective instead of two. The count must be reduced too, because the processes have different numbers of elements (a mean of the local means would be wrong).
- **L4** The local sum.
- **L5** `MPI_Allreduce` delivers the element-wise sums to **every** process. The starter's `MPI_Reduce` delivered them only to the root; on the other ranks `global` stayed {0, 0} and they returned 0. Using `MPI_Reduce` followed by `MPI_Bcast` would also be correct, but `MPI_Allreduce` is one call and usually faster.
- **L6** Guard against division by zero when there are no elements at all (the second test).
:::

:::exercise Where is the maximum?
`argmax_global(x, n, &owner)` returns the largest element of all processes' arrays (on every process) and stores in `*owner` the rank that holds it; for equal maxima on several ranks, the lowest rank. Every rank has at least one element. The starter finds the right value but the wrong owner. Use `MPI_MAXLOC`.
```c starter
#include <mpi.h>
double argmax_global(const double *x, int n, int *owner) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    double g;
    MPI_Allreduce(&m, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    *owner = rank;
    return g;
}
```
```c solution
#include <mpi.h>
double argmax_global(const double *x, int n, int *owner) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    struct { double val; int rank; } in, out;              /* the layout of MPI_DOUBLE_INT */
    in.val = x[0];
    for (int i = 1; i < n; i++) if (x[i] > in.val) in.val = x[i];
    in.rank = rank;
    MPI_Allreduce(&in, &out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    *owner = out.rank;                                     /* lowest rank among equal maxima */
    return out.val;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    double a[3] = {rank, 10.0 - rank, 2.0 * rank};     /* maxima 10, 9, 8, 7: rank 0 wins */
    int who = -1;
    CHECK_DBL(argmax_global(a, 3, &who), 10.0, 0);
    CHECK_INT(who, 0);
    double b[2] = {1.0, rank == 2 || rank == 3 ? 5.0 : 4.0};   /* tie between ranks 2 and 3 */
    CHECK_DBL(argmax_global(b, 2, &who), 5.0, 0);
    CHECK_INT(who, 2);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5** A struct with a `double` followed by an `int`: exactly the layout `MPI_DOUBLE_INT` describes (including any padding the compiler adds, since MPI defines the type as this C struct).
- **L6–L7** The local maximum.
- **L8** The index part: here the rank, because the question is which process holds it.
- **L9** `MPI_MAXLOC` keeps the larger value **and its index**; for equal values it keeps the smaller index, which gives "the lowest rank" in the tie of the second test. The starter's `MPI_MAX` lost the information about where the maximum came from, and every rank claimed it itself.
- **L10–L11** Every process gets both parts, because it's an allreduce.
:::

## 17.4 Scatter, gather and allgather

**`MPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm)`**: the root's `sendbuf` is split into P consecutive blocks of `sendcount` elements; block i goes to rank i (including the root itself). `sendcount` is the count **per process**, not the total.

**`MPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm)`**: the reverse: each process sends `sendcount` elements, and the root stores the block from rank i at position i·`recvcount` of `recvbuf`.

**`MPI_Allgather`**: like gather, but every process receives the full concatenated array (a gather followed by a broadcast, but faster).

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int all[64], mine[2];
    if (rank == 0) for (int i = 0; i < 2 * size; i++) all[i] = 10 * i;   /* 0 10 20 ... */
    MPI_Scatter(all, 2, MPI_INT, mine, 2, MPI_INT, 0, MPI_COMM_WORLD);  /* 2 per process */
    mine[0] += rank; mine[1] += rank;                                   /* local work */
    int back[64];
    MPI_Allgather(mine, 2, MPI_INT, back, 2, MPI_INT, MPI_COMM_WORLD);  /* everyone gets all */
    if (rank == size - 1) {
        printf("rank %d sees:", rank);
        for (int i = 0; i < 2 * size; i++) printf(" %d", back[i]);
        printf("\n");
    }
    MPI_Finalize();
    return 0;
}
```

**Uneven blocks: the v-variants.** When processes hold different amounts, use `MPI_Scatterv`, `MPI_Gatherv` and `MPI_Allgatherv`. The root side takes two arrays of length P: **counts** (how many elements to/from rank i) and **displacements** (where rank i's block starts in the root's buffer, in elements). Typically the blocks are consecutive, so the displacements are the **exclusive prefix sum** of the counts: displs[0] = 0, displs[i] = displs[i−1] + counts[i−1]. But they needn't be: gaps, reordering and (for scatter) overlap are allowed.

```c norun
/* gather a variable number of ints from every rank to rank 0 */
int n = local_count;
int counts[P], displs[P];
MPI_Gather(&n, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);       /* 1. root learns the counts */
if (rank == 0) {
    displs[0] = 0;
    for (int i = 1; i < P; i++) displs[i] = displs[i - 1] + counts[i - 1];
}
MPI_Gatherv(local, n, MPI_INT, all, counts, displs, MPI_INT, 0, comm);   /* 2. the data */
```

`MPI_IN_PLACE` works here too: at the root of a gather (its own block is already in place in `recvbuf`), at the root of a scatter (as `recvbuf`: it keeps its block where it is), and in allgather on all ranks.

:::quiz single
With 4 processes, rank 0 calls `MPI_Scatter(a, 3, MPI_INT, b, 3, MPI_INT, 0, comm)`. How many ints must `a` hold, and which ones does rank 2 receive?
- [ ] 3; `a[2]`
- [x] 12; `a[6]`, `a[7]`, `a[8]`
- [ ] 12; `a[2]`, `a[6]`, `a[10]`
- [ ] 3; all three
> sendcount is per process: block i is a[3i … 3i+2].
:::

:::exercise Gather blocks of different sizes
`gather_all(local, n, out)` is called by every process with `n` local ints (n may differ between processes and may be 0). On rank 0, it must store all elements in rank order, consecutively, in `out` and return the total number; other ranks return 0. The starter computes the displacements incorrectly. Fix it.
```c starter
#include <mpi.h>
int gather_all(const int *local, int n, int *out) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int counts[64], displs[64];
    MPI_Gather(&n, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int total = 0;
    if (rank == 0)
        for (int i = 0; i < size; i++) { displs[i] = i * counts[i]; total += counts[i]; }
    MPI_Gatherv(local, n, MPI_INT, out, counts, displs, MPI_INT, 0, MPI_COMM_WORLD);
    return total;
}
```
```c solution
#include <mpi.h>
int gather_all(const int *local, int n, int *out) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int counts[64], displs[64];
    MPI_Gather(&n, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);   /* root learns all counts */
    int total = 0;
    if (rank == 0)
        for (int i = 0; i < size; i++) { displs[i] = total; total += counts[i]; }   /* exclusive prefix sum */
    MPI_Gatherv(local, n, MPI_INT, out, counts, displs, MPI_INT, 0, MPI_COMM_WORLD);
    return total;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    int ns[4] = {2, 0, 3, 1};                          /* rank 1 contributes nothing */
    int local[3], out[16];
    for (int i = 0; i < ns[rank]; i++) local[i] = 10 * rank + i;
    int tot = gather_all(local, ns[rank], out);
    if (rank == 0) {
        int expect[6] = {0, 1, 20, 21, 22, 30};
        CHECK_INT(tot, 6);
        for (int i = 0; i < 6; i++) CHECK_INT(out[i], expect[i]);
    } else CHECK_INT(tot, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L7** First the root needs every rank's count: a gather of one `int` per process.
- **L9–L10** Each block starts where the previous ones end: the displacement of rank i is the sum of the counts of ranks 0 … i − 1, an **exclusive prefix sum**, computed in the same loop as the total. The starter's `i * counts[i]` is only right when all counts are equal; with counts 2, 0, 3, 1 it put rank 2's block at 6 and rank 3's at 3, overlapping and leaving gaps.
- **L11** `MPI_Gatherv`: every process sends its `n` elements (zero is allowed); only the root uses `counts`, `displs` and `out`.
:::

## 17.5 All-to-all

**`MPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm)`**: every process sends a **different** block to every other process: block j of process i's `sendbuf` goes to process j, where it is stored as block i of `recvbuf`. Viewing the data as a P × P matrix of blocks (rows = senders), all-to-all is a **transpose**. It's the communication pattern of distributed matrix transposes, multi-dimensional FFTs (Module 28), and of redistributing data by key (e.g. sorting, Module 28).

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int send[16], recv[16];
    for (int j = 0; j < size; j++) send[j] = 10 * rank + j;       /* row `rank` of a matrix */
    MPI_Alltoall(send, 1, MPI_INT, recv, 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 0; r < size; r++) {                               /* print in rank order */
        if (r == rank) {
            printf("rank %d now holds column %d:", rank, rank);
            for (int j = 0; j < size; j++) printf(" %2d", recv[j]);
            printf("\n");
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}
```

**`MPI_Alltoallv`** has send counts and displacements and receive counts and displacements per partner (a common pattern: an `MPI_Alltoall` of the counts first, then `MPI_Alltoallv` of the data, the "counts first" scheme of Module 16.8). **`MPI_Alltoallw`** additionally allows a different datatype per partner and displacements in bytes. All-to-all is the most expensive collective: every process sends P − 1 messages and the total volume grows with P², which is why it often limits the scalability of FFT-based codes.

## 17.6 Prefix sums and reduce-scatter

**`MPI_Scan(sendbuf, recvbuf, count, type, op, comm)`**: an **inclusive** prefix reduction: rank i receives x₀ ∘ x₁ ∘ … ∘ xᵢ.
**`MPI_Exscan`**: **exclusive**: rank i receives x₀ ∘ … ∘ xᵢ₋₁; the result on rank 0 is **undefined** (set it yourself).

The typical use: each process has nᵢ items and needs to know where its items start in a global numbering, i.e. the offset n₀ + … + nᵢ₋₁. That's `MPI_Exscan` with `MPI_SUM`, the distributed version of the displacements computed in the gather exercise. It's needed for writing to a shared file (Module 21), numbering particles or mesh nodes globally, and parallel compaction.

**`MPI_Reduce_scatter_block(sendbuf, recvbuf, recvcount, type, op, comm)`**: reduce P·`recvcount` elements element-wise (like an allreduce), but give each process only its block of `recvcount` elements of the result. **`MPI_Reduce_scatter`** allows different block sizes. When each process needs only part of the reduced vector (e.g. in a distributed sparse matrix–vector product, or the first half of an allreduce), this moves much less data than `MPI_Allreduce`.

:::exercise Global numbering with an exclusive scan
Each process has `n` items. `first_global_index(n)` must return the global index of the process's first item when the items are numbered consecutively in rank order (rank 0's items first). The starter uses `MPI_Scan`. Fix it with `MPI_Exscan`, remembering what `MPI_Exscan` leaves on rank 0.
```c starter
#include <mpi.h>
long first_global_index(long n) {
    long offset = 0;
    MPI_Scan(&n, &offset, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    return offset;
}
```
```c solution
#include <mpi.h>
long first_global_index(long n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    long offset = 0;
    MPI_Exscan(&n, &offset, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);   /* n_0 + ... + n_{rank-1} */
    if (rank == 0) offset = 0;                                        /* undefined on rank 0 */
    return offset;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    long ns[4] = {5, 0, 7, 2}, expect[4] = {0, 5, 5, 12};
    CHECK(first_global_index(ns[rank]) == expect[rank]);
    long big = 3000000000L;                            /* counts beyond the int range */
    CHECK(first_global_index(big) == big * rank);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** `MPI_Exscan` with `MPI_SUM` gives rank i the sum of the values of ranks 0 … i − 1: exactly the number of items before its own. The starter's inclusive `MPI_Scan` also added the process's own `n`, so every offset was too large by `n` (rank 0 got 5 instead of 0).
- **L7** The standard leaves the output of `MPI_Exscan` on rank 0 **undefined** (there's nothing before it); some implementations leave the buffer unchanged, others don't. Setting it explicitly makes the function correct everywhere. (An alternative: `MPI_Scan` and subtract `n`.)
- `MPI_LONG` because global counts easily exceed 2³¹ on large runs (the second test); the MPI-4 large-count functions (`MPI_Exscan_c` and others) take `MPI_Count` element counts, but the values being summed are what matters here.
:::

## 17.7 What happens inside: algorithms and costs

MPI libraries implement each collective with several algorithms and choose among them by message size and process count (and the machine's topology). Knowing the main ones explains collective performance. With latency α, transfer time b = 1/β per byte (β the bandwidth, as in Module 15), message size n and P processes:

| Collective | Algorithm | Time (approx.) | Good for |
|---|---|---|---|
| Bcast | binomial tree | ⌈log₂ P⌉ (α + nb) | small n |
| Bcast | scatter + allgather (van de Geijn) | 2 log₂ P · α + 2 nb | large n |
| Bcast / Reduce | pipelined chain or tree (n split into segments) | ≈ (P + segments) α + nb | very large n |
| Reduce | binomial tree | ⌈log₂ P⌉ (α + nb + nγ) | small n |
| Allreduce | recursive doubling | log₂ P (α + nb + nγ) | small n |
| Allreduce | ring (reduce-scatter + allgather) | 2(P−1) α + 2 n b (P−1)/P | large n, bandwidth-optimal |
| Allreduce | Rabenseifner (recursive halving + doubling) | 2 log₂ P α + 2 nb (P−1)/P | large n |
| Allgather | ring | (P − 1)(α + nb/P) | large n |
| Allgather | recursive doubling / Bruck | log₂ P α + nb (P−1)/P | small n |
| Alltoall | pairwise exchange | (P − 1)(α + nb/P) | large n |
| Alltoall | Bruck | log₂ P α + (n b/2) log₂ P | small n |
| Barrier | dissemination | ⌈log₂ P⌉ α | |

(γ is the time per byte of the reduction arithmetic; for Allgather/Alltoall, n is the total data per process.)

Two lessons:

- **Small messages: latency dominates**, and the log₂ P algorithms win. An allreduce of one double on 100 000 processes costs about 17 latencies, a few tens of microseconds: cheap, but in an iterative solver that performs two allreduces per iteration (dot products), these synchronising collectives are often what limits strong scaling (Module 27).
- **Large messages: bandwidth dominates**, and the best algorithms move each byte only about twice, independent of P. A large allreduce takes roughly twice the time of sending the data once, however many processes take part. (This is also why ring-allreduce is used in distributed deep learning.)

:::widget collective
:::

Implementations also exploit the hierarchy of the machine: combine within a node through shared memory, then between nodes, then distribute within the node again. You can usually override the algorithm choice (e.g. Open MPI's `coll_tuned_*_algorithm` MCA parameters, MPICH's `MPIR_CVAR_*_INTRA_ALGORITHM` variables) for experiments; the defaults are tuned but not perfect for every machine.

:::quiz single
Using the table, roughly how does the time of a **large** allreduce (ring or Rabenseifner) change when P grows from 64 to 4096 processes with the same n per process?
- [ ] It grows 64 times
- [ ] It grows by log₂ 4096 / log₂ 64 = 2 times
- [x] It stays almost the same (≈ 2nb), plus a latency term that grows with P (ring) or log P (Rabenseifner)
- [ ] It shrinks, because each process sends less
> The bandwidth term 2nb(P−1)/P is almost independent of P. The latency term is what grows.
:::

:::quiz multi
Why can a binomial-tree broadcast be a poor choice for a 100 MB message?
- [x] Each of the log₂ P rounds transfers the full 100 MB, so the time is about log₂ P · nb
- [ ] Trees can't be used for large messages
- [x] Algorithms that split the message (scatter + allgather, pipelining) need only about 2nb
- [ ] The root runs out of memory
> For large messages, the bandwidth term matters: log₂ P × 100 MB versus ≈ 2 × 100 MB.
:::

## 17.8 Nonblocking and persistent collectives

MPI-3 added nonblocking versions of every collective: `MPI_Ibarrier`, `MPI_Ibcast`, `MPI_Ireduce`, `MPI_Iallreduce`, `MPI_Iallgather`, `MPI_Ialltoall`, `MPI_Iscan`, and so on, plus the v- and w-variants. They return a request immediately; complete it with `MPI_Wait`/`MPI_Test` like a point-to-point request.

```c norun
double local = dot_local(r, r, n), global;
MPI_Request req;
MPI_Iallreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm, &req);
precondition(z, r, n);                    /* independent work while the reduction proceeds */
MPI_Wait(&req, MPI_STATUS_IGNORE);        /* now `global` is valid */
```

Rules: all processes must start the nonblocking collectives on a communicator in the same order (just like blocking ones); a nonblocking collective never matches a blocking one; several may be outstanding at once; and the buffers follow the same rules as nonblocking point-to-point (don't touch until completion). Uses: overlapping a reduction with independent computation (pipelined Krylov solvers restructure the algorithm to have such work), hiding the cost of a barrier or broadcast, and termination detection (`MPI_Ibarrier` in NBX, Module 16). The progress caveats of Module 16.5 apply even more: a collective consists of many internal messages, each of which needs progress.

**Persistent collectives (MPI-4)**: `MPI_Allreduce_init`, `MPI_Bcast_init`, `MPI_Alltoall_init` and so on create a request that is started with `MPI_Start` and completed with `MPI_Wait` repeatedly, exactly like persistent point-to-point requests. The library can choose the algorithm and allocate resources once. Use them for collectives with the same arguments in every iteration. (They're implemented in MPICH ≥ 4.0 and Open MPI ≥ 5.0; the course's MPI doesn't provide them.)

**Neighbourhood collectives** (`MPI_Neighbor_allgather`, `MPI_Neighbor_alltoall` and their v/w variants) are collectives over the neighbours of a process topology rather than all processes: Module 19.

:::quiz single
Rank 0 calls `MPI_Ibcast` and later `MPI_Wait`; the other ranks call the blocking `MPI_Bcast` with matching arguments. Is this correct?
- [ ] Yes: nonblocking and blocking operations match each other, as in point-to-point
- [x] No: a nonblocking collective doesn't match a blocking collective
- [ ] Yes, but only for the root
- [ ] No, because `MPI_Ibcast` needs a tag
> Unlike point-to-point, collectives must be called in the same (blocking or nonblocking) form by all processes.
:::

## 17.9 Errors and deadlocks with collectives

A collective called by only some of the processes can't complete. The most common cause is a collective inside a branch that not every process takes:

```c exit
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double local = rank, total = 0;
    if (local > 0)                                   /* rank 0 skips the reduction ... */
        MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);                     /* ... and waits here for the others */
    printf("rank %d: total %g\n", rank, total);
    MPI_Finalize();
    return 0;
}
```

What happens depends on the implementation, because the processes are now in **different** collectives. Here, the course's MPI matches rank 0's barrier against the others' allreduce, notices that the amounts of data don't agree and stops the program with an error. Other implementations may hang (the most common outcome), report an error, or, worst of all, silently match the wrong collectives and compute garbage. The fix is to call the collective on every process and let the **data** express the difference (here: rank 0 contributes 0).

Other classic mistakes:

| Mistake | Effect |
|---|---|
| a collective inside `if (rank == 0)` or a data-dependent branch | hang (or, if the collectives then mismatch, wrong data or a crash) |
| different collectives in a different order on different ranks | hang, or wrong data if they happen to match |
| different `root` on different ranks | hang or wrong data |
| `sendcount` meant as the total instead of per process (scatter/gather) | out-of-bounds reads/writes or truncation errors |
| counts/types that don't match between sender and receiver | `MPI_ERR_TRUNCATE` or garbage |
| a blocking point-to-point receive that waits for a message which is sent only after a collective the receiver never reaches | hang: point-to-point and collective ordering interact |
| relying on a collective (other than barrier) to synchronise, e.g. timing after `MPI_Bcast` | wrong timings |
| using a buffer as both input and output without `MPI_IN_PLACE` | undefined results |

Most of these are caught by MPI correctness checkers such as MUST (Module 24), which also verify that collective arguments are consistent across processes.

## Review quiz

:::quiz single
Which collective gives **every** process the element-wise sum of all processes' vectors?
- [ ] `MPI_Reduce`
- [x] `MPI_Allreduce`
- [ ] `MPI_Reduce_scatter_block`
- [ ] `MPI_Scan`
> Reduce gives it to the root only; reduce-scatter gives each process one block; scan gives prefix sums.
:::

:::quiz multi
Which statements about blocking collectives are true?
- [x] All processes of the communicator must call them in the same order
- [ ] They synchronise all processes (no process leaves before all have entered)
- [x] They don't match point-to-point messages
- [ ] They use tags to distinguish concurrent collectives
- [x] On return, the caller's buffers may be reused
> Only MPI_Barrier guarantees synchronisation; collectives have no tags and are matched by order.
:::

:::quiz single
Four processes call `MPI_Scan` with `MPI_SUM` on the values 1, 2, 3, 4 (rank order). What does rank 2 receive? And with `MPI_Exscan`?
- [ ] 3 and 6
- [x] 6 and 3
- [ ] 10 and 6
- [ ] 6 and undefined
> Inclusive: 1 + 2 + 3 = 6. Exclusive: 1 + 2 = 3. Only rank 0's Exscan result is undefined.
:::

:::quiz multi
`MPI_Alltoall(send, 2, MPI_INT, recv, 2, MPI_INT, comm)` with P = 3. Which statements are true?
- [x] `send` and `recv` each hold 6 ints
- [x] `send[2]` and `send[3]` of rank 0 go to rank 1
- [x] They arrive in `recv[0]` and `recv[1]` on rank 1
- [ ] Every process receives rank 0's whole send buffer
> Block j of process i (2 ints each) becomes block i of process j.
:::

:::quiz single
Which collective is best when each of P processes needs a **different** part of the element-wise sum of large vectors held by all processes?
- [ ] `MPI_Allreduce`, then each process picks its part
- [x] `MPI_Reduce_scatter` (or `MPI_Reduce_scatter_block`)
- [ ] `MPI_Reduce` to rank 0, then `MPI_Scatter`
- [ ] `MPI_Alltoall`
> Reduce-scatter computes and delivers only each process's part: about half the traffic of an allreduce, and no single root bottleneck.
:::

:::quiz single
In `MPI_Gatherv`, what do the `displs` mean?
- [ ] Byte offsets in each sender's buffer
- [x] For each rank i, the position (in elements of the receive type) in the root's receive buffer where rank i's data is placed
- [ ] The number of elements each rank sends
- [ ] The ranks in the order the root should receive them
> counts[i] says how many, displs[i] says where, both on the root only.
:::

:::quiz multi
A user-defined reduction operation …
- [x] must be associative
- [ ] must be commutative
- [x] is created with `MPI_Op_create` and freed with `MPI_Op_free`
- [x] computes `inout[i] = in[i] ∘ inout[i]` for all `i < *len`
- [ ] may only be used with `MPI_DOUBLE`
> Commutativity is optional (declare it if true; MPI then has more freedom). Any datatype the function understands can be used.
:::

:::quiz single
Why can `MPI_Allreduce` with `MPI_SUM` give slightly different results with 4 and with 8 processes on the same data?
- [ ] Because of a bug in the MPI library
- [ ] Because of message corruption
- [x] Because floating-point addition is not associative and the partial sums are combined in a different order
- [ ] Because MPI converts doubles to floats
> Different process counts mean different groupings of the additions.
:::

:::quiz single
A barrier is called before the timing loop and `MPI_Wtime` is read by every rank before and after. Which time should be reported for the parallel step?
- [ ] Rank 0's time
- [ ] The average over the ranks
- [x] The maximum over the ranks (e.g. `MPI_Reduce` with `MPI_MAX`)
- [ ] The minimum over the ranks
> The step is finished only when the slowest process is. Averages hide load imbalance (report them as well if useful).
:::

:::quiz multi
Which statements about nonblocking collectives are correct?
- [x] Several can be in progress at the same time on one communicator
- [x] All processes must start them in the same order
- [ ] They match the corresponding blocking collectives
- [x] Their buffers must not be accessed until completion (except reading send buffers)
> Same matching-by-order rule as blocking collectives, but blocking and nonblocking forms don't match each other.
:::

## Challenge questions

1. **Build an allreduce from point-to-point.** Write the recursive-doubling allreduce (sum of one double) for P a power of two, using `MPI_Sendrecv`. How many steps does it take, and how would you handle P that is not a power of two?

:::answer Answer
In step k = 0, 1, …, log₂ P − 1, each rank exchanges its current partial sum with partner = rank XOR 2ᵏ and adds the received value:

```c norun
double sum = x;
for (int mask = 1; mask < size; mask <<= 1) {
    int partner = rank ^ mask;
    double other;
    MPI_Sendrecv(&sum, 1, MPI_DOUBLE, partner, 0, &other, 1, MPI_DOUBLE, partner, 0, comm, MPI_STATUS_IGNORE);
    sum += other;
}
```

After step k, each rank holds the sum over a group of 2ᵏ⁺¹ ranks (those that differ from it only in the lowest k + 1 bits); after log₂ P steps, the sum over all. log₂ P steps, each costing α + nb (+ the addition): the small-message optimum. Note that partners add in different orders (a + b on one side, b + a on the other), which gives the same result for addition of two numbers, but for P > 2 the grouping differs between ranks, so in floating point different ranks could in principle get slightly different sums; implementations avoid this by making sure all ranks combine in the same order (e.g. lower rank's value first). For P not a power of two: let the P − 2^⌊log₂ P⌋ "extra" ranks first send their values to partners among the first ranks, run recursive doubling on the remaining power of two, then send the result back to the extra ranks: two additional steps.
:::

2. **Allgather or allreduce?** P processes each own n/P elements of a vector x and need the whole vector. A colleague implements this with `MPI_Allreduce`: each process puts its part into a zero-initialised array of length n and sums. Compare with `MPI_Allgather` in the α–β model (b = 1/β, the time per byte).

:::answer Answer
Both give the right result (adding zeros is exact). Allgather (ring or Bruck): about log₂ P α (small) or (P−1)α + nb(P−1)/P (ring): each process receives the n(P−1)/P elements it lacks, once. Allreduce on n elements: the bandwidth-optimal algorithms move about 2nb(P−1)/P and also perform n additions per step of the reduce-scatter phase: roughly twice the data volume plus arithmetic, and the full n-element buffer must be allocated and zeroed on every process. So the allreduce trick costs about 2× more for large vectors. It's useful only when the parts are not contiguous blocks or the ownership is irregular, and even then `MPI_Allgatherv` (with counts and displacements, or derived datatypes) is usually better.
:::

3. **Is the reduction deterministic?** You need bit-identical results for any number of processes in a global sum of 10⁹ doubles. Propose two methods and their costs.

:::answer Answer
(a) **Fixed-order reduction**: each process computes partial sums of fixed-size **chunks of the global index range** (e.g. 4096 elements each, independent of P), then all chunk sums are combined in a fixed tree order by global chunk index, for example by gathering them (10⁹/4096 ≈ 244 000 doubles, 2 MB) and summing on each process in the same order. The result depends only on the chunking, not on P. Cost: one allgather of the chunk sums plus a small serial sum. (b) **Exact accumulation**: accumulate in a wide fixed-point format (e.g. a "superaccumulator" or the binned ReproBLAS approach, or simply 128-bit integers if the range is known), which makes addition associative; then a normal `MPI_Allreduce` with a user-defined operation combining the accumulators is exact and independent of order. Cost: more work per element (a few times a plain sum) and larger reduction messages. A cheaper but not bitwise method is compensated (Kahan/Neumaier) summation, which makes the result much more accurate, so differences between P are smaller, but not zero.
:::

## Plan your project: distributed k-means clustering

Implement Lloyd's k-means algorithm for N = 400 000 points in 2-D and K = 4 clusters, distributed in blocks over the processes:

1. **Data**: each process generates its own block of points from the **global** point index with a reproducible hash-based random generator: points scattered (Gaussian noise) around 4 hidden centres. No data is sent.
2. **Initialisation**: rank 0 chooses K of its points as initial centres and **broadcasts** them.
3. **Iteration**: each process assigns each of its points to the nearest centre and computes per-cluster sums of x, y and counts; one **allreduce** combines these 3K numbers; every process then computes the new centres itself (identically). Two more allreduces give the total inertia (sum of squared distances) and the number of points whose label changed; stop when no label changes.
4. **Report**: the cluster sizes per process (**gather**), and the point farthest from its centre and the rank that holds it (**MAXLOC**).

**Design decisions**

- Generating the data from global indices makes the data set identical for every process count, so the results can be compared between runs with different `// mpirun -np`.
- All processes compute the new centres redundantly from the allreduced sums, instead of rank 0 computing and broadcasting them: one collective per iteration instead of two.
- Pack the per-cluster sums and counts into **one** array so one allreduce does all of it (latency!); use `MPI_IN_PLACE`.
- The convergence test (number of changed labels) must be a **global** decision: if one process stopped while others continued, the collectives would no longer match and the program would hang.
- Report the maximum time over processes.

**Milestones**: (1) data generation and a serial k-means (1 process); (2) distributed version, compare with the serial results; (3) convergence test and reporting; (4) run with 1, 2, 3 and 4 processes and check that iterations, centres and sizes agree.

**Extensions**: k-means++ initialisation (choosing centres with probability proportional to squared distance needs an allreduce and a broadcast per centre); replace the three allreduces by one; use `MPI_Iallreduce` to overlap the inertia reduction with the next assignment step; count how much time is spent in collectives with `MPI_Wtime`.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define NPTS 400000        /* global number of points */
#define K 4                /* clusters */
#define MAXIT 50

/* a reproducible pseudo-random number in [0,1) from an integer key (splitmix64) */
static double hash01(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (x >> 11) * 0x1.0p-53;
}
/* point g: drawn around one of 4 true centres, with Gaussian noise (Box-Muller) */
static void make_point(long g, double *x, double *y) {
    static const double cx[4] = {-2.0, 3.0, 0.5, 4.0}, cy[4] = {1.0, 2.5, -3.0, -1.5};
    int c = (int)(hash01(4 * g) * 4);
    double r = sqrt(-2 * log(1 - hash01(4 * g + 1))), th = 2 * M_PI * hash01(4 * g + 2);
    *x = cx[c] + 0.8 * r * cos(th);
    *y = cy[c] + 0.8 * r * sin(th);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* 1. every rank generates its block of the data set */
    long lo = (long)rank * NPTS / size, hi = (long)(rank + 1) * NPTS / size;
    int n = (int)(hi - lo);
    double *px = malloc(n * sizeof(double)), *py = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) make_point(lo + i, &px[i], &py[i]);

    /* 2. initial centres: rank 0 picks K of its points and broadcasts them */
    double cen[2 * K];
    if (rank == 0)
        for (int k = 0; k < K; k++) { cen[2 * k] = px[k * 1000]; cen[2 * k + 1] = py[k * 1000]; }
    MPI_Bcast(cen, 2 * K, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* 3. Lloyd iterations: assign locally, combine sums and counts globally */
    int *label = malloc(n * sizeof(int));
    double t0 = MPI_Wtime(), inertia = 0;
    int it, changed = 1;
    for (it = 0; it < MAXIT && changed; it++) {
        double sum[3 * K] = {0};                       /* per cluster: sum x, sum y, count */
        double local_inertia = 0;
        int local_changed = 0;
        for (int i = 0; i < n; i++) {
            int best = 0;
            double bd = 1e300;
            for (int k = 0; k < K; k++) {
                double dx = px[i] - cen[2 * k], dy = py[i] - cen[2 * k + 1], d = dx * dx + dy * dy;
                if (d < bd) { bd = d; best = k; }
            }
            if (it == 0 || label[i] != best) local_changed++;
            label[i] = best;
            sum[3 * best] += px[i]; sum[3 * best + 1] += py[i]; sum[3 * best + 2] += 1;
            local_inertia += bd;
        }
        MPI_Allreduce(MPI_IN_PLACE, sum, 3 * K, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&local_inertia, &inertia, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&local_changed, &changed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        for (int k = 0; k < K; k++)
            if (sum[3 * k + 2] > 0) {
                cen[2 * k] = sum[3 * k] / sum[3 * k + 2];
                cen[2 * k + 1] = sum[3 * k + 1] / sum[3 * k + 2];
            }
        if (rank == 0 && (it < 3 || !changed))
            printf("iteration %2d: %6d labels changed, inertia %.6e\n", it, changed, inertia);
    }
    double t = MPI_Wtime() - t0;

    /* 4. cluster sizes, gathered per rank to rank 0 to show the distribution of work */
    int cnt[K] = {0}, all[64 * K];
    for (int i = 0; i < n; i++) cnt[label[i]]++;
    MPI_Gather(cnt, K, MPI_INT, all, K, MPI_INT, 0, MPI_COMM_WORLD);

    /* 5. the point farthest from its centre, and its owner: MPI_MAXLOC */
    struct { double d; int rank; } far = {0, rank}, gfar;
    for (int i = 0; i < n; i++) {
        double dx = px[i] - cen[2 * label[i]], dy = py[i] - cen[2 * label[i] + 1];
        if (dx * dx + dy * dy > far.d) far.d = dx * dx + dy * dy;
    }
    MPI_Reduce(&far, &gfar, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("converged after %d iterations in %.3f s\n", it, t);
        for (int k = 0; k < K; k++) {
            int tot = 0;
            for (int r = 0; r < size; r++) tot += all[r * K + k];
            printf("centre %d: (%7.4f, %7.4f)  %6d points  [per rank:", k, cen[2 * k], cen[2 * k + 1], tot);
            for (int r = 0; r < size; r++) printf(" %d", all[r * K + k]);
            printf("]\n");
        }
        printf("farthest point: distance %.4f, on rank %d\n", sqrt(gfar.d), gfar.rank);
    }
    free(px); free(py); free(label);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L7–L9** 400 000 points, 4 clusters, at most 50 iterations.
- **L12–L18** A counter-based random generator (the splitmix64 finaliser): a pure function of the key, so the "random" value for a given key is the same on every process and in every run. Bits 11–63 are scaled to [0, 1).
- **L20–L26** Point g belongs to one of four hidden centres (chosen by one hash) and is displaced by Gaussian noise with standard deviation 0.8 (Box–Muller from two more hashes). Using keys 4g, 4g + 1, 4g + 2 keeps the streams of different points apart. `1 - hash01(…)` lies in (0, 1], so the logarithm is finite.
- **L35–L38** Each process generates only its own block of the global index range: the data is never stored in one place, and it's the same data set for any number of processes.
- **L41–L44** Rank 0 picks points 0, 1000, 2000 and 3000 of its block as initial centres (it has 100 000 with 4 processes; the code assumes at least 3001, i.e. P ≤ 133) and broadcasts the 8 coordinates. After `MPI_Bcast`, all processes hold identical centres.
- **L51–L53** Per-iteration accumulators: for each cluster, the sum of x, the sum of y and the count, all as doubles in one array, so one allreduce combines them.
- **L54–L65** The assignment step: for each local point, the nearest centre (squared distance is enough to compare). A point counts as "changed" if its label differs from the previous iteration (in iteration 0 every point counts). Then add the point to its cluster's sums and its squared distance to the inertia.
- **L66** One allreduce of 3K = 12 doubles with `MPI_IN_PLACE`: afterwards every process has the global sums and counts.
- **L67–L68** Two more allreduces, for the inertia and the number of changed labels. (They could be merged into the first one by appending them to the array, as an extension suggests: three latencies become one.)
- **L69–L73** Every process computes the new centres from the same global numbers in the same order, so all processes have bit-identical centres without a broadcast. Empty clusters keep their old centre.
- **L74–L75** Progress output for the first iterations and the last one.
- **L50** The loop condition uses `changed`, the **global** count from L68: all processes see the same value and stop in the same iteration, so their collectives stay matched.
- **L80–L82** Each process counts its points per cluster; `MPI_Gather` collects the K counts of every process at rank 0 (rank r's block starts at `all[r * K]`).
- **L85–L90** The largest squared distance of a point from its centre on this process, paired with the rank; `MPI_MAXLOC` returns the largest over all processes together with the rank that holds it.
- **L92–L102** Rank 0 prints the iterations, the centres, the total size of each cluster with its distribution over processes, and the farthest point.

**Output on the course runner**

```text
iteration  0: 400000 labels changed, inertia 2.104200e+06
iteration  1:  68070 labels changed, inertia 7.078146e+05
iteration  2:  11084 labels changed, inertia 5.103942e+05
iteration  6:      0 labels changed, inertia 5.050906e+05
converged after 7 iterations in 0.035 s
centre 0: ( 0.4963, -3.0013)  100163 points  [per rank: 24970 24944 25068 25181]
centre 1: ( 2.9993,  2.5045)  100126 points  [per rank: 25411 24883 24710 25122]
centre 2: ( 4.0067, -1.5010)   99785 points  [per rank: 24832 24877 25265 24811]
centre 3: (-2.0014,  0.9985)   99926 points  [per rank: 24787 25296 24957 24886]
farthest point: distance 3.8671, on rank 3
```

**The clustering.** The algorithm finds the four hidden centres, (0.5, −3), (3, 2.5), (4, −1.5) and (−2, 1), to within 0.01, which is what the noise allows with about 100 000 points per cluster. The inertia falls quickly in the first iterations and the labels stop changing after the 7th. (The centres are numbered in the order of the initial guesses, not of the hidden centres.)

**Independence of the process count.** Run it with `// mpirun -np 1` and `-np 3`: the iteration counts, the changed-label counts, the inertia (to the printed 7 digits), the centres and the cluster sizes are the same; only the per-rank breakdown and the owner of the farthest point change (with one process, it's on rank 0; with three, on rank 2: the same point, in a different block). Exact agreement of the labels is not guaranteed in general: the allreduced sums can differ in the last bits for different P, and a point exactly halfway between two centres could flip. With 400 000 random points it doesn't happen here; Challenge question 3 is about making such results bit-reproducible.

**Communication.** The program sends very little: one broadcast of 8 doubles, three allreduces of 12, 1 and 1 numbers per iteration (21 in total), one gather and one reduce. That is the typical shape of data-parallel algorithms whose data stays distributed: heavy local work, plus a few small, latency-bound collectives that every process needs. With α ≈ 1–2 µs per tree level, each allreduce costs a few microseconds even on hundreds of processes, while the assignment step costs about 30 ns per point (a few milliseconds per iteration with 100 000 points per process). The time (0.035 s on the runner, 0.016 s on the dedicated test machine with the course's MPI and 0.017 s with Open MPI) is almost entirely computation. The collectives would become significant only with very few points per process, and then merging the three allreduces into one (an extension) would cut their cost by a factor of three.
:::
