---
title: "Dense and Sparse Linear Algebra"
part: Part V · Parallel Algorithms and Applications
focus: ★★★ Core
time: 12 h
summary: Linear algebra is the computational core of most scientific codes. Dense - the BLAS levels and why only level 3 can reach peak, cache blocking, the communication lower bound for matrix multiplication; parallel matrix multiplication with 1-D algorithms, SUMMA and Cannon on a 2-D process grid, and 2.5-D algorithms; block-cyclic distribution and why ScaLAPACK uses it; parallel LU with partial pivoting, panel factorisation and look-ahead; tile algorithms and task runtimes (PLASMA, DPLASMA, SLATE); the HPL benchmark; libraries (BLAS implementations, LAPACK, ScaLAPACK, ELPA, MAGMA). Sparse - storage formats (COO, CSR, CSC, ELLPACK, SELL-C-sigma, block CSR) and their trade-offs; sparse matrix-vector products in parallel with ghost entries, communication patterns and overlap; reordering (RCM) and partitioning; sparse direct solvers; eigenvalue solvers (dense and Lanczos/Arnoldi). Project - SUMMA versus a 1-D algorithm for distributed dense matrix multiplication, with measured and modelled communication volume.
---

Every simulation code ends up multiplying matrices, solving linear systems or computing eigenvalues: quantum chemistry and DFT are dominated by dense eigenproblems, finite elements by sparse solvers, machine learning by dense matrix products. Linear algebra is also the best-studied area of parallel algorithms, with libraries tuned for decades. You will rarely write these kernels yourself in production; this module explains what the libraries do, so you can choose and use them well, and lays out the patterns (2-D distributions, panel broadcasts, ghost entries) that recur in other algorithms.

## 27.1 Dense linear algebra: BLAS levels and intensity

The **BLAS** (Basic Linear Algebra Subprograms) define three levels:

| Level | Example | Flops | Data | Intensity |
|---|---|---|---|---|
| 1: vector-vector | axpy y ← αx + y, dot | O(n) | O(n) | O(1): memory-bound |
| 2: matrix-vector | gemv y ← Ax + y | O(n²) | O(n²) | O(1): memory-bound |
| 3: matrix-matrix | gemm C ← AB + C | O(n³) | O(n²) | O(n): can be compute-bound |

Only level 3 reuses each element many times, so only level 3 can approach a processor's peak. LAPACK's algorithms (LU, Cholesky, QR, eigensolvers) are therefore formulated as **blocked** algorithms that do most of their work in gemm.

**Cache blocking.** A naive triple loop streams B through the cache n times. Dividing the matrices into b × b blocks that fit in cache gives each element loaded from memory about b reuses: the data moved falls from O(n³) to O(n³/b). Tuned BLAS (OpenBLAS, BLIS, Intel MKL, AMD AOCL, vendor GPU libraries) block for every level of the memory hierarchy and use hand-written vector micro-kernels; they reach 80–95 % of peak, typically 10–50 times more than a simple loop. Always call them.

**The communication lower bound.** For classical O(n³) matrix multiplication, any algorithm on a machine with fast memory of size M must move Ω(n³/√M) words between slow and fast memory (Hong–Kung). In parallel, with P processes each storing O(n²/P) words, each process must send or receive Ω(n²/√P) words. 2-D algorithms (SUMMA, Cannon) achieve that bound; 1-D algorithms don't.

## 27.2 Parallel dense matrix multiplication

**1-D algorithm.** Each process owns a block of rows of A, B and C. To compute its rows of C = AB it needs **all** of B: an `MPI_Allgather`. Each process receives n²(P − 1)/P words, almost n², however many processes there are: communication doesn't shrink while the computation per process does (n³/P), so the algorithm stops scaling. The same row distribution with a vector is fine for matrix-*vector* products (this module's MPI exercise), because a vector is small.

**SUMMA** (Scalable Universal Matrix Multiplication Algorithm, van de Geijn and Watts). Arrange the processes in a √P × √P grid (or pr × pc); every matrix is distributed in 2-D blocks. C = Σₖ A(:, k-panel) · B(k-panel, :) is computed panel by panel: for each panel of b columns of A and b rows of B, the processes owning the A panel **broadcast it along their process row**, those owning the B panel **broadcast it along their process column**, and every process updates its block of C with a local gemm. Each process receives about 2n²/√P words: √P times less than the 1-D algorithm. SUMMA works for rectangular grids and matrices, overlaps well (pipelined broadcasts), and is the basis of ScaLAPACK's PDGEMM and of most distributed libraries. This module's project implements it with `MPI_Cart_sub` communicators (Module 19).

**Cannon's algorithm** achieves the same volume on a square, periodic √P × √P grid by first skewing A and B (shifting row i of A left by i and column j of B up by j), then alternating a local multiplication with a cyclic shift of A by one to the left and B by one up, √P times. It uses only nearest-neighbour messages, but needs a square grid and is harder to generalise.

**2.5-D and 3-D algorithms** (Solomonik and Demmel): if memory allows storing c copies of the matrices, arrange the processes as √(P/c) × √(P/c) × c; each layer computes part of the sum, and the results are reduced. Communication falls by √c more, down to n²/P^(2/3) for the 3-D case (c = P^(1/3)): useful at very large scale for problems that are small relative to the machine.

## 27.3 Dense factorisations and the block-cyclic distribution

**LU with partial pivoting** (A = PLU) is the dense solver for general systems; Cholesky (A = LLᵀ) for SPD; QR for least squares. The blocked right-looking LU repeats: factor a panel of b columns (with pivot searches: a reduction over the column), apply the row swaps, solve for a block row of U (a triangular solve), and update the trailing matrix with a gemm. The trailing update is O(n³) work and parallelises well; the panel factorisation is on the critical path and has little parallelism.

As the factorisation proceeds, the active part of the matrix shrinks towards the bottom right. With a plain block distribution, the processes owning the top-left blocks would finish early and sit idle: severe load imbalance (Module 25). The **2-D block-cyclic distribution** fixes this: the matrix is cut into nb × nb blocks, and block (I, J) goes to process (I mod pr, J mod pc). Every process keeps owning part of the trailing matrix until the end, while blocks remain large enough for efficient level-3 BLAS. ScaLAPACK, Elemental and SLATE use it; nb is typically 32–512.

:::exercise Who owns index i?
In a 1-D block-cyclic distribution with block size `nb` over `P` processes, global index i lies in block ⌊i/nb⌋, which belongs to process ⌊i/nb⌋ mod P; on that process it is stored at local index (⌊i/nb⌋ div P)·nb + (i mod nb), i.e. after the earlier blocks that the process owns. `bc_map(i, nb, P, &owner, &local)` must compute both. The starter computes the local index of a plain cyclic distribution. Fix it.
```c starter
void bc_map(int i, int nb, int P, int *owner, int *local) {
    *owner = (i / nb) % P;
    *local = i / P;
}
```
```c solution
void bc_map(int i, int nb, int P, int *owner, int *local) {
    int block = i / nb;                      /* global block number */
    *owner = block % P;                      /* blocks are dealt out round-robin */
    *local = (block / P) * nb + i % nb;      /* earlier blocks of mine, then the offset inside the block */
}
```
```c tests
int main(void) {
    int o, l;
    bc_map(0, 2, 3, &o, &l);  CHECK_INT(o, 0); CHECK_INT(l, 0);
    bc_map(3, 2, 3, &o, &l);  CHECK_INT(o, 1); CHECK_INT(l, 1);     /* block 1 */
    bc_map(7, 2, 3, &o, &l);  CHECK_INT(o, 0); CHECK_INT(l, 3);     /* block 3: process 0's second block */
    bc_map(13, 2, 3, &o, &l); CHECK_INT(o, 0); CHECK_INT(l, 5);     /* block 6: process 0's third block */
    bc_map(5, 1, 4, &o, &l);  CHECK_INT(o, 1); CHECK_INT(l, 1);     /* nb = 1: plain cyclic */
    return CM_DONE();
}
```
- **L2** Indices are grouped into blocks of `nb` consecutive entries.
- **L3** Block number `block` goes to process `block mod P`: process 0 gets blocks 0, P, 2P, …
- **L4** On its owner, block `block` is the (block div P)-th block stored, so it starts at local index (block div P)·nb; the entry lies `i mod nb` further. For nb = 1 this reduces to the cyclic formula i div P, which is why the starter worked only in that case. ScaLAPACK's `INDXG2P` and `INDXG2L` compute exactly these (with a configurable first process), and the 2-D distribution applies the same map independently to rows and columns.
:::

**Look-ahead and tiles.** Because the panel factorisation is sequential, good implementations factor the next panel as soon as its columns are updated, overlapping it with the rest of the trailing update ("look-ahead"). Tile algorithms (PLASMA for multicore, DPLASMA/PaRSEC and SLATE for distributed and GPU systems) go further: the matrix is a grid of tiles, each operation on tiles is a task with dependences, and a runtime schedules the resulting DAG (Module 8's task model, at scale). Communication-avoiding LU (CALU, tournament pivoting) and QR (TSQR) reduce the panel's latency cost.

**HPL**, the High-Performance Linpack benchmark behind the TOP500 list, solves a dense random system with exactly this algorithm (2-D block-cyclic LU with look-ahead) and reports the flop rate. It is compute-bound and communication-friendly, so it shows close to peak; HPCG (a sparse CG benchmark) shows the memory-bound reality of most applications, often 1–3 % of peak.

**Libraries**: BLAS (OpenBLAS, BLIS, MKL, AOCL; cuBLAS and rocBLAS on GPUs), LAPACK (single node), ScaLAPACK (the classic distributed library), ELPA (distributed dense eigensolvers, used by many DFT codes), SLATE (the modern ScaLAPACK successor, GPU-aware), MAGMA (hybrid CPU/GPU), Elemental, and the dense parts of PETSc and Trilinos.

## 27.4 Sparse matrices: storage formats

A sparse matrix stores only its nonzeros. The common formats:

- **COO** (coordinate): three arrays row, col, val. Easy to build (append entries in any order), poor for computation.
- **CSR** (compressed sparse row): `val` and `col` for the nonzeros row by row, and `rowptr[i]` = start of row i in them (n + 1 entries). The standard format for SpMV and for libraries (PETSc's AIJ, hypre's ParCSR).
- **CSC**: the same by columns; used by sparse direct solvers.
- **ELLPACK (ELL)**: every row padded to the same length, stored column-major: regular, good for SIMD and GPUs, wasteful if row lengths vary. **SELL-C-σ** sorts rows by length within windows of σ and pads only within chunks of C rows: the best of both for vector units and GPUs.
- **Block CSR (BCSR/BAIJ)**: nonzeros in small dense blocks (e.g. 3 × 3 for 3 degrees of freedom per node): fewer indices, better vectorisation.

:::exercise From COO to CSR
`coo_to_csr` converts `nnz` entries in arbitrary order (`row`, `col`, `val`) of an n-row matrix to CSR: `rowptr[0..n]`, and `colout`/`valout` holding each row's entries contiguously, in the order in which they appear in the input. The starter computes `rowptr` correctly but copies the entries in input order, which is correct only if the input is already sorted by row. Fix it.
```c starter
#include <stdlib.h>
void coo_to_csr(int n, int nnz, const int *row, const int *col, const double *val,
                int *rowptr, int *colout, double *valout) {
    for (int i = 0; i <= n; i++) rowptr[i] = 0;
    for (int k = 0; k < nnz; k++) rowptr[row[k] + 1]++;
    for (int i = 0; i < n; i++) rowptr[i + 1] += rowptr[i];
    for (int k = 0; k < nnz; k++) { colout[k] = col[k]; valout[k] = val[k]; }
}
```
```c solution
#include <stdlib.h>
void coo_to_csr(int n, int nnz, const int *row, const int *col, const double *val,
                int *rowptr, int *colout, double *valout) {
    for (int i = 0; i <= n; i++) rowptr[i] = 0;
    for (int k = 0; k < nnz; k++) rowptr[row[k] + 1]++;          /* count the entries of each row */
    for (int i = 0; i < n; i++) rowptr[i + 1] += rowptr[i];      /* prefix sum: where each row starts */
    int *next = malloc(n * sizeof(int));                         /* next free slot in each row */
    for (int i = 0; i < n; i++) next[i] = rowptr[i];
    for (int k = 0; k < nnz; k++) {
        int d = next[row[k]]++;                                  /* scatter entry k into its row */
        colout[d] = col[k];
        valout[d] = val[k];
    }
    free(next);
}
```
```c tests
int main(void) {
    int row[4] = {2, 0, 1, 0}, col[4] = {1, 0, 2, 2};
    double val[4] = {5, 1, 3, 2};
    int rp[4], c[4];
    double v[4];
    coo_to_csr(3, 4, row, col, val, rp, c, v);
    CHECK_INT(rp[0], 0); CHECK_INT(rp[1], 2); CHECK_INT(rp[2], 3); CHECK_INT(rp[3], 4);
    CHECK_INT(c[0], 0); CHECK_INT(c[1], 2); CHECK_INT(c[2], 2); CHECK_INT(c[3], 1);
    CHECK_DBL(v[0], 1, 0); CHECK_DBL(v[1], 2, 0); CHECK_DBL(v[2], 3, 0); CHECK_DBL(v[3], 5, 0);
    return CM_DONE();
}
```
- **L5–L6** A **counting sort** by row: count the entries per row (shifted by one), then a prefix sum turns the counts into row start positions. After it, `rowptr[i]` is the start of row i and `rowptr[n] = nnz`.
- **L7–L13** Scatter every entry to the next free position of its row. Keeping a separate `next` array leaves `rowptr` intact; the scatter is stable, so entries of the same row keep their input order. Total cost O(n + nnz), far cheaper than sorting by comparison.
- Real assembly also **sums duplicates** (finite elements add contributions from several elements to the same entry) and often sorts columns within each row; parallel assembly (PETSc's `MatSetValues` plus `MatAssemblyBegin/End`) first sends entries to the process owning their row, which is a sparse all-to-all.
:::

**Sparse matrix-vector product (SpMV).** In CSR:

```c norun
for (int i = 0; i < n; i++) {
    double s = 0;
    for (int k = rowptr[i]; k < rowptr[i + 1]; k++) s += val[k] * x[col[k]];
    y[i] = s;
}
```

Each nonzero costs 2 flops and at least 12 bytes (an 8-byte value and a 4-byte column index), plus irregular accesses to x: an intensity below 0.17 flop/byte. SpMV is **memory-bound**; its speed is predicted well by bandwidth / 12 bytes per nonzero, and the main optimisations reduce traffic: smaller indices, blocking, symmetric storage, reordering for locality of x.

:::exercise Every row starts from zero
`spmv(n, rowptr, col, val, x, y)` must compute y = A x for a CSR matrix, **overwriting** y. The starter accumulates into y, so it is correct only if y happened to be zero. Fix it.
```c starter
void spmv(int n, const int *rowptr, const int *col, const double *val, const double *x, double *y) {
    for (int i = 0; i < n; i++)
        for (int k = rowptr[i]; k < rowptr[i + 1]; k++) y[i] += val[k] * x[col[k]];
}
```
```c solution
void spmv(int n, const int *rowptr, const int *col, const double *val, const double *x, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0;                                    /* accumulate row i in a register */
        for (int k = rowptr[i]; k < rowptr[i + 1]; k++) s += val[k] * x[col[k]];
        y[i] = s;                                        /* one store per row */
    }
}
```
```c tests
int main(void) {
    /* [[4 -1 0] [-1 4 -1] [0 -1 4]] */
    int rp[4] = {0, 2, 5, 7}, c[7] = {0, 1, 0, 1, 2, 1, 2};
    double v[7] = {4, -1, -1, 4, -1, -1, 4}, x[3] = {1, 2, 3}, y[3] = {99, 99, 99};
    spmv(3, rp, c, v, x, y);
    CHECK_DBL(y[0], 2, 0); CHECK_DBL(y[1], 4, 0); CHECK_DBL(y[2], 10, 0);
    spmv(3, rp, c, v, x, y);                             /* calling it twice gives the same result */
    CHECK_DBL(y[1], 4, 0);
    return CM_DONE();
}
```
- **L3–L5** The sum for row i lives in a local variable: correct whatever y held before, and better code too: the compiler keeps `s` in a register instead of loading and storing `y[i]` for every nonzero (it can't do that with `y[i] +=` because y might alias x or val).
- In iterative solvers, y is a reused work vector, so the starter's bug would add the previous iteration's product: a silent, plausible-looking error. If you do want y ← y + Ax (as BLAS gemv offers with β = 1), make it an explicit parameter.
:::

## 27.5 Distributed sparse matrices and SpMV

Distribute the rows (and the corresponding entries of x and y) in blocks, chosen by a partitioner to balance nonzeros and minimise cut edges (Module 25). Each process's rows reference some columns whose x entries live on other processes: the **ghost** (or halo) entries. Setting up a distributed SpMV:

1. Each process lists the distinct non-local columns its rows reference, and from the distribution determines their owners.
2. It tells each owner which entries it needs (counts with `MPI_Alltoall`, then the indices with `MPI_Alltoallv`, or the neighbourhood collectives with a graph topology from `MPI_Dist_graph_create_adjacent`, Module 19).
3. Column indices are renumbered: local columns first, ghosts after them, so the local SpMV reads from one array [x_local | x_ghost].

Then each product is: post receives for ghosts and sends of the entries others need (`MPI_Irecv`/`MPI_Isend`, or `MPI_Ineighbor_alltoallv`); multiply the **diagonal block** (local columns only) while messages are in flight; wait; multiply the **off-diagonal block** (ghost columns). PETSc's MPIAIJ format stores exactly these two blocks. For matrices from meshes, each process talks to a handful of neighbours, and communication is proportional to the partition boundary.

:::exercise Row-distributed matrix-vector product
A dense n × n matrix is distributed by rows: each process has `nloc = n/P` consecutive rows (row-major, `A[i*n + j]`), and the vector x is distributed the same way (`x[0..nloc)` is this process's part). `matvec_rows` must compute this process's part of y = A x. The starter multiplies only by the local part of x (the diagonal block). Fix it.
```c starter
#include <stdlib.h>
#include <mpi.h>
void matvec_rows(const double *A, int nloc, int n, const double *x, double *y, MPI_Comm comm) {
    int rank;
    MPI_Comm_rank(comm, &rank);
    for (int i = 0; i < nloc; i++) {
        double s = 0;
        for (int j = 0; j < nloc; j++) s += A[i * n + rank * nloc + j] * x[j];
        y[i] = s;
    }
}
```
```c solution
#include <stdlib.h>
#include <mpi.h>
void matvec_rows(const double *A, int nloc, int n, const double *x, double *y, MPI_Comm comm) {
    double *xf = malloc(n * sizeof(double));
    MPI_Allgather(x, nloc, MPI_DOUBLE, xf, nloc, MPI_DOUBLE, comm);   /* everyone gets all of x */
    for (int i = 0; i < nloc; i++) {
        double s = 0;
        for (int j = 0; j < n; j++) s += A[i * n + j] * xf[j];
        y[i] = s;
    }
    free(xf);
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, n = 8, nloc = 2;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double A[16], x[2], y[2];
    for (int i = 0; i < nloc; i++)
        for (int j = 0; j < n; j++) A[i * n + j] = rank * nloc + i + j;   /* A(i,j) = i + j */
    for (int j = 0; j < nloc; j++) x[j] = rank * nloc + j + 1;          /* x_j = j + 1 */
    matvec_rows(A, nloc, n, x, y, MPI_COMM_WORLD);
    CM_RANK(rank);
    for (int i = 0; i < nloc; i++) CHECK_DBL(y[i], 36.0 * (rank * nloc + i) + 168, 1e-12);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4–L5** Every row of A touches every entry of x, so each process needs the whole vector: one `MPI_Allgather` (all blocks have the same size here; `MPI_Allgatherv` handles unequal blocks). For a dense matrix this costs n words per process, negligible next to the n²/P flops; for a sparse matrix you'd fetch only the ghost entries, as described above.
- **L6–L10** The local rows times the full vector.
- In the test, y_i = Σⱼ (i + j)(j + 1) = 36i + 168. The starter computed only the diagonal block's contribution, which would give each process a different, wrong answer; such bugs are easy to miss if you test only with P = 1, where the diagonal block is the whole matrix. Always test with several process counts.
:::

**Reordering.** The order of unknowns affects locality and fill-in. Reverse Cuthill–McKee (RCM) reduces the bandwidth (nonzeros cluster near the diagonal, so x accesses are local); nested dissection and minimum-degree orderings (METIS, AMD) reduce fill-in for direct solvers. Within a process, renumbering by a space-filling curve or RCM improves cache use for SpMV.

**Sparse direct solvers** (MUMPS, SuperLU_DIST, PARDISO, STRUMPACK, PaStiX, CHOLMOD) factor A = LU with fill-reducing orderings, using dense kernels on "supernodes" and elimination-tree parallelism. They're robust (no convergence issues) and ideal for many right-hand sides, but memory grows faster than the matrix, especially in 3-D (O(n^{4/3}) for 3-D grids with nested dissection), so iterative methods (Module 26) are used for the largest problems, often with a sparse direct solver as a coarse-level or subdomain solver.

## 27.6 Eigenvalue problems

**Dense symmetric** eigenproblems (e.g. Hamiltonians in DFT) are solved by reduction to tridiagonal form (Householder, O(n³)), a tridiagonal eigensolver (divide and conquer, MRRR), and back-transformation. In distributed memory: ScaLAPACK's PDSYEVD/PDSYEVR, **ELPA** (two-stage reduction via a banded matrix, usually much faster), and SLATE; on GPUs, MAGMA and cuSOLVER. Computing all eigenpairs costs O(n³) and scales to thousands of processes for n of tens of thousands or more.

**Sparse** eigenproblems, when only a few eigenpairs are needed: Lanczos (symmetric) and Arnoldi (general) build a Krylov space with repeated SpMVs, like CG; Krylov–Schur, Davidson and LOBPCG are robust variants; shift-and-invert finds interior eigenvalues at the cost of factorisations. Libraries: SLEPc (on PETSc), ARPACK/PARPACK, Anasazi (Trilinos), and the solvers inside electronic-structure codes.

## Review quiz

:::quiz single
Why can only level-3 BLAS reach close to peak floating-point performance?
- [ ] Because levels 1 and 2 aren't parallelised
- [x] Because only level 3 performs O(n) flops per data element, so data can be reused from cache; levels 1 and 2 do O(1) and are memory-bound
- [ ] Because level 3 uses integers
- [ ] Because level 3 avoids loops
> Intensity: O(n) for gemm, O(1) for gemv and axpy.
:::

:::quiz single
In the 1-D (row-distributed) dense matrix multiplication, how much data must each process receive, and what does that mean for scaling?
- [ ] n²/P words: it scales perfectly
- [x] About n² words regardless of P: communication per process doesn't shrink while computation does, so it stops scaling
- [ ] n words
- [ ] Nothing
> Each process needs all of B. SUMMA reduces this to about 2n²/√P.
:::

:::quiz multi
Which statements about SUMMA are true?
- [x] All three matrices are distributed in 2-D blocks over a process grid
- [x] For each panel, the A panel is broadcast along process rows and the B panel along process columns
- [x] Each process receives about 2n²/√P words in total
- [ ] It requires a square number of processes
- [x] It is the basis of ScaLAPACK's distributed gemm
> SUMMA works on any pr × pc grid; Cannon needs a square, periodic grid.
:::

:::quiz single
Why do dense factorisations use a 2-D block-cyclic rather than a plain block distribution?
- [ ] It uses less memory
- [x] As the factorisation proceeds, the active (trailing) part shrinks; block-cyclic keeps every process owning part of it until the end, balancing the load while keeping blocks large for BLAS 3
- [ ] It makes pivoting unnecessary
- [ ] It's required by MPI
> A plain block distribution would leave the processes owning the top-left blocks idle.
:::

:::quiz single
With block size nb = 4 and P = 3 processes in a 1-D block-cyclic distribution, which process owns global index 29, and at what local index?
- [x] Process 1, local 9
- [ ] Process 1, local 5
- [ ] Process 2, local 9
- [ ] Process 0, local 13
> Block ⌊29/4⌋ = 7; 7 mod 3 = 1; local index 2·4 + 29 mod 4 = 9.
:::

:::quiz multi
Which statements about CSR storage are true?
- [x] It stores values and column indices row by row, plus n + 1 row pointers
- [x] Row i's entries are at positions rowptr[i] to rowptr[i+1] − 1
- [ ] It allows inserting a new entry in O(1) time
- [x] Converting from COO takes O(n + nnz) with a counting sort
> Inserting into CSR means shifting everything after it; assemble in COO or with preallocation.
:::

:::quiz single
Roughly how many bytes per nonzero must a CSR SpMV move at minimum (double values, 32-bit indices), and what does that imply?
- [ ] 1 byte: compute-bound
- [x] About 12 bytes for 2 flops: memory-bound, so performance ≈ bandwidth / 12 nonzeros per second
- [ ] 0 bytes once in cache
- [ ] 64 bytes: latency-bound
> Plus the x and y traffic. HPCG exposes this.
:::

:::quiz multi
How is a distributed SpMV organised efficiently?
- [x] Determine once which ghost entries of x each process needs and from whom
- [x] Renumber columns so that ghost entries follow the local ones
- [x] Start the ghost exchange, multiply the diagonal block, wait, then multiply the off-diagonal block
- [ ] Allgather the whole vector x before every product
> Allgather is fine for dense matrices; for sparse ones it would move far more than necessary.
:::

:::quiz single
What does a fill-reducing ordering (nested dissection, AMD) do for a sparse direct solver?
- [ ] It makes the matrix symmetric
- [x] It permutes rows and columns so that the factors L and U have far fewer nonzeros, saving memory and time
- [ ] It removes the need for pivoting
- [ ] It converts the matrix to CSC
> Fill-in can otherwise make the factors nearly dense.
:::

:::quiz single
Why does HPL achieve a much larger fraction of peak than HPCG on the same machine?
- [ ] HPCG is badly implemented
- [x] HPL (dense LU) is dominated by gemm and compute-bound; HPCG (sparse CG with SpMV and multigrid) is memory-bound
- [ ] HPL uses single precision
- [ ] HPCG runs on fewer nodes
> HPCG typically reaches a few per cent of peak; that's representative of many applications.
:::

:::quiz multi
Which libraries are used for distributed dense linear algebra or eigenproblems?
- [x] ScaLAPACK
- [x] ELPA
- [x] SLATE
- [ ] METIS
- [x] Elemental
> METIS is a graph partitioner.
:::

:::quiz single
A code needs the 10 lowest eigenvalues of a sparse symmetric matrix with 10⁸ rows. What is the appropriate method?
- [ ] Dense reduction to tridiagonal form with ScaLAPACK
- [x] A Krylov method (Lanczos/Krylov–Schur, LOBPCG, Davidson), e.g. via SLEPc
- [ ] Gaussian elimination
- [ ] Power iteration on the dense matrix
> Dense methods would need 10¹⁶ words of memory; Krylov methods need only SpMVs and a few vectors.
:::

## Challenge questions

1. **SUMMA versus 1-D at scale.** For N = 65536 on P = 4096 processes, compare the words each process receives with the 1-D algorithm and with SUMMA, and the time at 10 GB/s per process. Compare with the computation time at 50 GFLOP/s per process.

:::answer Answer
1-D: N²(P − 1)/P ≈ 4.29·10⁹ words = 34.4 GB per process: 3.4 s at 10 GB/s. SUMMA: 2N²(√P − 1)/P = 2 · 4.29·10⁹ · 63/4096 ≈ 1.32·10⁸ words = 1.06 GB: 0.11 s. Computation: 2N³/P = 2 · 2.81·10¹⁴ / 4096 ≈ 1.37·10¹¹ flops: 2.75 s at 50 GFLOP/s. So the 1-D algorithm spends more time communicating than computing (efficiency below 50 %), while SUMMA's communication is 4 % of the computation and can be overlapped with it. (Memory: the 1-D algorithm also needs the full B on every process: 34 GB, likely more than a node has per process.)
:::

2. **Load balance in LU.** In a right-looking LU of an n × n matrix with a 2 × 2 process grid and a plain block distribution (each process owns one quarter), estimate what fraction of the trailing-update work the process owning the top-left quarter does, compared with an even split.

:::answer Answer
The trailing update at step k touches the (n − k) × (n − k) bottom-right submatrix; its work is ∝ (n − k)². The top-left quarter (rows and columns < n/2) is part of the trailing matrix only while k < n/2, and then only the part with indices between k and n/2: (n/2 − k)². Total work ∝ ∫₀ⁿ (n − k)² dk = n³/3. Top-left: ∫₀^{n/2} (n/2 − k)² dk = n³/24, i.e. 1/8 of the total instead of 1/4. The bottom-right process does ∫₀ⁿ min(n − k, n/2)² dk = (n/2)²·(n/2) + n³/24 = n³/8 + n³/24 = n³/6, i.e. 1/2 of the total. So the step time is set by the bottom-right process, doing twice its fair share: efficiency at most 50 %. Block-cyclic distribution with small blocks spreads the bottom-right region over all processes and restores nearly even work.
:::

3. **Ghost exchange volume.** A 2-D 5-point Laplacian on a 1000 × 1000 grid is distributed over 16 processes, first in 16 horizontal strips, then in a 4 × 4 grid of blocks. How many ghost entries of x does an interior process need per SpMV in each case?

:::answer Answer
Strips: each strip is 62.5 rows (say 62–63) × 1000 columns; an interior strip needs the row above and the row below: 2 × 1000 = 2000 ghost entries. Blocks: 250 × 250; an interior block needs one row or column on each side: 4 × 250 = 1000 ghost entries, from 4 neighbours. Blocks halve the volume here, and the advantage grows with P (strips: 2N regardless of P; blocks: 4N/√P). The 5-point stencil has no diagonal neighbours, so corners aren't needed; a 9-point stencil would add 4 corner entries.
:::

## Plan your project: distributed matrix multiplication with SUMMA

Multiply two N × N matrices (N = 512) on P processes with two algorithms, verify that both give the same result, and compare the time and the communication volume, measured and modelled:

1. **1-D**: each process owns N/P rows of A, B and C, gathers all of B with `MPI_Allgather`, and multiplies.
2. **SUMMA**: processes form a pr × pc grid (`MPI_Dims_create`, `MPI_Cart_create`); each owns an (N/pr) × (N/pc) block of A, B and C. For each panel of width b = 32, the owners broadcast the A panel along their process row and the B panel along their process column (communicators from `MPI_Cart_sub`), and everyone updates C with a local multiplication.

Report the time, the words each process receives (the maximum over processes), GFLOP/s, and checksums of C; then print the model's prediction of the words received for larger P.

**Design decisions**

- Initialise every entry from a formula of its global indices, so that each distribution builds its own part without communication, and choose values that are small multiples of a power of two: all products and sums are then **exact** in double precision, and the two algorithms' checksums must agree exactly, despite different summation orders.
- Verify with two checksums: the plain sum of C, which can also be computed independently as Σₖ (column sum k of A)·(row sum k of B) in O(N²), and a position-weighted sum, which would detect misplaced blocks that a plain sum can't.
- The A panel is a set of b columns of the local block: not contiguous, so pack it into a buffer before the broadcast (or use `MPI_Type_vector`, Module 18). The B panel is b consecutive rows: contiguous, no packing needed.
- Write the local multiplication in i-k-j order so the innermost loop runs contiguously over rows of B and C (and vectorises). In production you'd call `cblas_dgemm`.

**Milestones**: (1) the 1-D version and the checksums for 1, 2 and 4 processes; (2) the process grid and the 2-D distribution (check the checksums with no multiplication: the sum of A computed from the blocks); (3) SUMMA; (4) the communication count and the model; (5) time both for several P.

**Extensions**: use `MPI_Ibcast` to broadcast the next panel while computing with the current one (double buffering); replace the local loop by a BLAS call and compare GFLOP/s; implement Cannon's algorithm with `MPI_Sendrecv_replace` on a periodic grid; distribute block-cyclically; add OpenMP to the local multiplication and run hybrid.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define N 512                   /* global matrices are N x N */
#define B 32                    /* SUMMA panel width */

/* entries are small multiples of 1/32, so every product and sum below is exact in double */
static double a_el(int i, int j) { return ((i * 7 + j * 3) % 11 - 5) / 4.0; }
static double b_el(int i, int j) { return ((i * 5 + j * 2) % 13 - 6) / 8.0; }

/* C (m x n, row stride ldc) += A (m x k, stride lda) * B (k x n, stride ldb): i-k-j order, inner loop contiguous */
static void gemm(int m, int n, int k, const double *A, int lda, const double *Bm, int ldb, double *C, int ldc) {
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            double a = A[i * lda + p];
            for (int j = 0; j < n; j++) C[i * ldc + j] += a * Bm[p * ldb + j];
        }
}

/* sum of C and a position-weighted sum, over the block with global origin (r0, c0) */
static void checksums(const double *C, int m, int n, int r0, int c0, double *s) {
    double loc[2] = {0, 0};
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            loc[0] += C[i * n + j];
            loc[1] += C[i * n + j] * ((r0 + i + 2 * (c0 + j)) % 7);
        }
    MPI_Allreduce(loc, s, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    double flops = 2.0 * N * N * N, s1[2], s2[2], t1, t2;
    long recv1, recv2;

    /* ---- 1. 1-D algorithm: rows of A, B and C; every process gathers all of B ---- */
    {
        int m = N / P, r0 = rank * m;
        double *A = malloc(m * N * sizeof(double)), *Bl = malloc(m * N * sizeof(double));
        double *Bfull = malloc(N * N * sizeof(double)), *C = calloc(m * N, sizeof(double));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < N; j++) { A[i * N + j] = a_el(r0 + i, j); Bl[i * N + j] = b_el(r0 + i, j); }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Allgather(Bl, m * N, MPI_DOUBLE, Bfull, m * N, MPI_DOUBLE, MPI_COMM_WORLD);
        gemm(m, N, N, A, N, Bfull, N, C, N);
        double t = MPI_Wtime() - t0;
        MPI_Allreduce(&t, &t1, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        recv1 = (long)(P - 1) * m * N;                     /* words received from others */
        checksums(C, m, N, r0, 0, s1);
        free(A); free(Bl); free(Bfull); free(C);
    }

    /* ---- 2. SUMMA on a pr x pc process grid: every matrix in 2-D blocks ---- */
    {
        int dims[2] = {0, 0}, periods[2] = {0, 0}, coords[2], keep_col[2] = {0, 1}, keep_row[2] = {1, 0};
        MPI_Dims_create(P, 2, dims);
        MPI_Comm grid, row_comm, col_comm;
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
        MPI_Cart_coords(grid, rank, 2, coords);
        MPI_Cart_sub(grid, keep_col, &row_comm);            /* my process row: ranks = column coordinate */
        MPI_Cart_sub(grid, keep_row, &col_comm);            /* my process column: ranks = row coordinate */
        int pr = dims[0], pc = dims[1], m = N / pr, n = N / pc, r0 = coords[0] * m, c0 = coords[1] * n;
        double *A = malloc(m * n * sizeof(double)), *Bl = malloc(m * n * sizeof(double)), *C = calloc(m * n, sizeof(double));
        double *Ap = malloc(m * B * sizeof(double)), *Bp = malloc(B * n * sizeof(double));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) { A[i * n + j] = a_el(r0 + i, c0 + j); Bl[i * n + j] = b_el(r0 + i, c0 + j); }
        recv2 = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int k = 0; k < N; k += B) {
            int acol = k / n, arow = k / m;                 /* who owns columns k.. of A, rows k.. of B */
            if (coords[1] == acol)                          /* pack my piece of the A panel (m x B) */
                for (int i = 0; i < m; i++) memcpy(&Ap[i * B], &A[i * n + k % n], B * sizeof(double));
            MPI_Bcast(Ap, m * B, MPI_DOUBLE, acol, row_comm);
            if (coords[0] == arow)                          /* B panel rows are contiguous already */
                memcpy(Bp, &Bl[(k % m) * n], B * n * sizeof(double));
            MPI_Bcast(Bp, B * n, MPI_DOUBLE, arow, col_comm);
            if (coords[1] != acol) recv2 += m * B;
            if (coords[0] != arow) recv2 += B * n;
            gemm(m, n, B, Ap, B, Bp, n, C, n);              /* C += A panel * B panel */
        }
        double t = MPI_Wtime() - t0;
        MPI_Allreduce(&t, &t2, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        checksums(C, m, n, r0, c0, s2);
        if (rank == 0) printf("process grid %d x %d, panel width %d\n", pr, pc, B);
        free(A); free(Bl); free(C); free(Ap); free(Bp);
        MPI_Comm_free(&row_comm); MPI_Comm_free(&col_comm); MPI_Comm_free(&grid);
    }

    long r1max, r2max;
    MPI_Reduce(&recv1, &r1max, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&recv2, &r2max, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        double expect = 0;                                  /* sum(C) = sum_k (column sum of A)(row sum of B) */
        for (int k = 0; k < N; k++) {
            double ca = 0, rb = 0;
            for (int i = 0; i < N; i++) { ca += a_el(i, k); rb += b_el(k, i); }
            expect += ca * rb;
        }
        printf("C = A B with N = %d on %d processes (%.1f MFLOP)\n\n", N, P, flops / 1e6);
        printf("%-8s %12s %16s %10s %9s\n", "method", "time s", "words received", "GFLOP/s", "sum(C)");
        printf("%-8s %12.4f %16ld %10.2f %9.1f\n", "1-D", t1, r1max, flops / t1 / 1e9, s1[0]);
        printf("%-8s %12.4f %16ld %10.2f %9.1f\n", "SUMMA", t2, r2max, flops / t2 / 1e9, s2[0]);
        printf("expected sum %.1f; weighted checksums %.1f and %.1f: %s\n", expect, s1[1], s2[1],
               s1[0] == expect && s2[0] == expect && s1[1] == s2[1] ? "identical" : "DIFFERENT");
        printf("\nwords received per process (model, N = %d): 1-D N^2 (P-1)/P, SUMMA 2 N^2 (sqrt P - 1)/P\n", N);
        for (int q = 4; q <= 4096; q *= 4) {
            int sq = 1;
            while ((sq + 1) * (sq + 1) <= q) sq++;
            printf("  P = %4d: 1-D %8.0f   SUMMA %8.0f   ratio %5.1f\n", q, (double)N * N * (q - 1) / q,
                   2.0 * N * N * (sq - 1) / q, (q - 1.0) / (2.0 * (sq - 1)));
        }
    }
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L7–L12** Sizes, and the entries of A and B as functions of their global indices. The values are multiples of 1/4 and 1/8, so their products are multiples of 1/32, and every sum stays exact in double precision. The two algorithms add in different orders, but they must still produce bit-identical matrices.
- **L14–L21** The local kernel C += A·B for row-major blocks with arbitrary row strides (`lda`, `ldb`, `ldc`, as in BLAS). It uses the i-k-j order: `a` is loaded once, and the inner loop runs contiguously over a row of B and a row of C, so it vectorises. A tuned `dgemm` would be several times faster (Section 27.1).
- **L23–L32** Two checksums over the whole matrix, each process contributing its block (with its global origin `r0`, `c0`). The weighted sum detects blocks in the wrong place, which a plain sum can't.
- **L39–L40** The flop count 2N³, and per-process counters for the words received.
- **L43–L58** The 1-D algorithm. It assumes P divides N (true for powers of two up to 512). Each process builds its N/P rows of A and B, and then:
    - **L51**: gathers B from everyone. Every process ends up with all N² entries and receives (P − 1)·(N/P)·N of them, which **L55** records.
    - **L52**: one local multiplication of its rows of A by the whole of B.
- **L62–L69** The process grid. `MPI_Dims_create` chooses pr × pc as square as possible (2 × 2 for 4 processes, 2 × 1 for 2), and `MPI_Cart_create` builds the grid. `MPI_Cart_sub` creates two communicators:
    - **row_comm**: keeps dimension 1, so it contains this process's process row, and the rank in it is the column coordinate.
    - **col_comm**: keeps dimension 0, so it contains this process's process column.
  
    Each process owns the m × n block of A, B and C whose global origin is (`r0`, `c0`).

- **L77–L88** The SUMMA loop over panels of B = 32 columns of A, which are also B rows of B:
    - **L78**: the panel's columns of A belong to process column `k / n`, and its rows of B to process row `k / m`.
    - **L79–L81**: in each process row, the process in the owning column packs its m × 32 piece of the A panel (32 values from each of its m rows) and broadcasts it along the row. The root is given as the rank in `row_comm`, which is the column coordinate.
    - **L82–L84**: the same down each process column for the B panel. Its 32 rows are contiguous, so a single `memcpy` suffices.
    - **L85–L86**: count the words received by non-root processes.
    - **L87**: every process adds the product of the two panels to its block of C. After all N/32 panels, C = Σ over panels = A·B.
- **L91–L94** Checksums of the SUMMA result, then the communicators are freed.
- **L97–L99** The largest number of words any process received.
- **L101–L106** The expected sum of C, computed independently in O(N²): Σᵢⱼ Cᵢⱼ = Σₖ (Σᵢ Aᵢₖ)(Σⱼ Bₖⱼ).
- **L107–L112** The results, and an exact comparison of all checksums. Because every value is exact, `==` is the right test here.
- **L113–L119** The model of the words received per process, for P = 4, 16, …, 4096. 1-D: N²(P − 1)/P. SUMMA: 2N²(√P − 1)/P. The ratio grows like √P/2.

**Output on the course runner**

```text
process grid 2 x 2, panel width 32
C = A B with N = 512 on 4 processes (268.4 MFLOP)

method         time s   words received    GFLOP/s    sum(C)
1-D            0.0758           196608       3.54      -0.6
SUMMA          0.1329           131072       2.02      -0.6
expected sum -0.6; weighted checksums -31.4 and -31.4: identical

words received per process (model, N = 512): 1-D N^2 (P-1)/P, SUMMA 2 N^2 (sqrt P - 1)/P
  P =    4: 1-D   196608   SUMMA   131072   ratio   1.5
  P =   16: 1-D   245760   SUMMA    98304   ratio   2.5
  P =   64: 1-D   258048   SUMMA    57344   ratio   4.5
  P =  256: 1-D   261120   SUMMA    30720   ratio   8.5
  P = 1024: 1-D   261888   SUMMA    15872   ratio  16.5
  P = 4096: 1-D   262080   SUMMA     8064   ratio  32.5
```

**Reading the results.**

- **Correctness.** Both algorithms give exactly the same matrix. The plain sums equal the independently computed −0.6, and the weighted checksums agree bit for bit. Because all the values are exactly representable, this is a strict test that a tolerance-based comparison could not offer: a single misplaced panel or a wrong broadcast root would change the weighted sum.
- **Communication volume.** The measured counts match the model exactly: 196608 words for the 1-D algorithm and 131072 for SUMMA on 4 processes. At this scale, SUMMA's advantage is only a factor of 1.5. The model shows how the gap opens with P. The 1-D volume tends to N² = 262144 words per process. SUMMA's volume falls like 2N²/√P, so the ratio is 16.5 at 1024 processes and 32.5 at 4096.
- **Times on the course runner.** SUMMA was the slower of the two here: 0.133 s against 0.076 s. On the runner, 4 processes share 2 throttled cores. SUMMA performs 32 broadcasts (two per panel), and each one synchronises its row or column of processes. On an oversubscribed machine, every synchronisation can mean waiting for a descheduled process to get CPU time again. The 1-D algorithm synchronises only once.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores:
    - 1 process: 0.069 s and 0.070 s (about 3.9 GFLOP/s), so the panel-by-panel computation costs nothing extra.
    - 2 processes: 0.030 s for 1-D and 0.036 s for SUMMA. With 2 processes, the grid is 2 × 1 and both algorithms move the same 131072 words.
  
    The superlinear speedup of the 1-D version (0.069 → 0.030 s) comes from the cache: each process's half of A and C fits better.

- **What this means.** On a handful of processes, both algorithms work, and the simpler one may even be faster. SUMMA's advantage is asymptotic: it is the only one of the two whose communication shrinks with P. That shrinking is what decides the result at hundreds or thousands of processes, as in challenge 1, and it is what you'd find in ScaLAPACK's and SLATE's distributed gemm. Two caveats about the local kernel:
    - Its 3.5–4 GFLOP/s per core is about a tenth of what a tuned `dgemm` reaches. With BLAS, the computation becomes 10 times faster, while the communication stays the same. Communication then matters 10 times more, which strengthens the case for SUMMA.
    - The next improvement would be to overlap: start the broadcast of panel k + 1 with `MPI_Ibcast` while computing with panel k.
:::
