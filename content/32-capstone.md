---
title: "Capstone: A Hybrid MPI + OpenMP Heat Solver, End to End"
part: Part VI · HPC in Practice and Capstone
focus: ★★★ Core
time: 15 h
summary: The whole course in one program. A complete, verified, hybrid parallel solver for the 2-D heat equation, built the way production codes are built - a 2-D Cartesian process topology with remainder-aware block decomposition, derived datatypes for column halos, nonblocking halo exchange overlapped with the interior update, OpenMP threads inside each process with the right thread level, a stability-limited explicit time step, verification against an exact solution with a measured convergence order, a timing breakdown that separates computation from waiting and quantifies load balance, and a collective MPI-IO checkpoint with a subarray view that is read back and checked. The module reviews the design decisions with references to the modules that introduced them, gives exercises on each building block, a performance and scaling plan, a list of extensions that turn the capstone into a research-grade code, and a map of where to go after this course.
---

This last module puts the course together. The capstone is a complete program, of the kind you'd write for real research or engineering, built from parts that you've met one at a time:

| Building block | Where it came from |
|---|---|
| SPMD structure, block decomposition with remainders | Modules 14, 25 |
| 2-D Cartesian topology, neighbours with `MPI_PROC_NULL` | Module 19 |
| Column halos with `MPI_Type_vector` | Module 18 |
| Nonblocking halo exchange overlapped with computation | Module 16 |
| Explicit stencil time stepping and its stability limit | Module 26 |
| OpenMP work sharing inside each process, `MPI_THREAD_FUNNELED` | Modules 5, 6, 22, 23 |
| Verification against an exact solution, convergence order | Modules 26, 31 |
| Timing breakdown, load balance (POP metrics) | Module 24 |
| Collective MPI-IO checkpoint with a subarray view | Module 21 |

Work through the exercises first: each one is a building block of the capstone. Then follow the project plan. Build the program yourself in stages before reading the reference solution.

## 32.1 The problem

The heat equation ∂u/∂t = α∇²u on the unit square with u = 0 on the boundary has the exact solution

  u(x, y, t) = e^(−2π²αt) · sin(πx) · sin(πy)

for the initial condition sin(πx)·sin(πy). Discretised with the 5-point stencil and forward Euler (FTCS, Module 26) on an N × N interior grid with spacing h = 1/(N + 1):

  u_new = u + k·(u_N + u_S + u_W + u_E − 4u),  k = αΔt/h² ≤ 1/4 for stability.

With Δt at 90 % of the limit, the time error is O(Δt) = O(h²), like the spatial error. So the maximum error at the final time should fall by about 4 each time N is doubled: a test of the whole program, including the parallel parts. A missing halo, a wrong neighbour or an off-by-one in the decomposition would spoil the convergence, and would usually make the result depend on the number of processes.

**Why a known solution matters.** "The plot looks right" catches only gross errors. An exact solution gives a number to check, and checking how that number changes with resolution proves that the discretisation is implemented consistently. Run it with several process counts as well, and the parallelisation is verified too: the error must be bitwise identical, because the explicit update involves no reductions.

## 32.2 Exercises on the building blocks

:::exercise Blocks with remainders, in each dimension
`block(n, p, c, &len, &start)` must give the length and the first index (0-based) of block c when n points are divided among p blocks as evenly as possible: the first n mod p blocks get one extra point. The starter gives every block ⌊n/p⌋ points, losing the remainder. Fix it.
```c starter
void block(int n, int p, int c, int *len, int *start) {
    *len = n / p;
    *start = c * (n / p);
}
```
```c solution
void block(int n, int p, int c, int *len, int *start) {
    int base = n / p, extra = n % p;
    *len = base + (c < extra);                       /* the first `extra` blocks get one more */
    *start = c * base + (c < extra ? c : extra);     /* plus one for each earlier longer block */
}
```
```c tests
int main(void) {
    int len, start, total = 0, next = 0;
    for (int c = 0; c < 3; c++) {                    /* 10 points in 3 blocks: 4, 3, 3 */
        block(10, 3, c, &len, &start);
        CHECK_INT(start, next);                      /* contiguous, no gaps or overlaps */
        next = start + len;
        total += len;
    }
    CHECK_INT(total, 10);
    block(10, 3, 0, &len, &start); CHECK_INT(len, 4);
    block(10, 3, 2, &len, &start); CHECK_INT(len, 3); CHECK_INT(start, 7);
    block(2, 4, 3, &len, &start);  CHECK_INT(len, 0);   /* more blocks than points: empty blocks */
    return CM_DONE();
}
```
- **L2–L3** The first n mod p blocks have length ⌊n/p⌋ + 1, the rest ⌊n/p⌋. The lengths differ by at most one, so the load is balanced to within a single row or column.
- **L4** Block c starts after c blocks of `base` points, plus one extra point for every earlier block that was longer: c of them if c < extra, otherwise all `extra`.
- The capstone applies this separately to the rows (over the process grid's first dimension) and the columns (second dimension). The starter loses n mod p points: with N = 128 on a 3 × 1 grid, 2 rows would never be computed. Always check that the lengths add up to n.
:::

:::exercise One column as a datatype
In a row-major array with `ncols` doubles per row (halos included), `make_column(nrows, ncols, &t)` must create and commit a datatype that describes one column of `nrows` elements: `nrows` blocks of 1 double, `ncols` doubles apart. The starter describes `nrows` consecutive doubles, which is part of a row. Fix it.
```c starter
#include <mpi.h>
void make_column(int nrows, int ncols, MPI_Datatype *t) {
    (void)ncols;
    MPI_Type_contiguous(nrows, MPI_DOUBLE, t);
    MPI_Type_commit(t);
}
```
```c solution
#include <mpi.h>
void make_column(int nrows, int ncols, MPI_Datatype *t) {
    MPI_Type_vector(nrows, 1, ncols, MPI_DOUBLE, t);   /* count, blocklength, stride (in doubles) */
    MPI_Type_commit(t);
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double a[4][5];                                    /* 4 rows of 5 */
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 5; j++) a[i][j] = 10 * i + j;
    MPI_Datatype col;
    make_column(4, 5, &col);
    CM_RANK(rank);
    if (rank == 0) MPI_Send(&a[0][2], 1, col, 1, 0, MPI_COMM_WORLD);       /* column 2 */
    else {
        double c[4];
        MPI_Recv(c, 4, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i < 4; i++) CHECK_DBL(c[i], 10 * i + 2, 0);       /* 2, 12, 22, 32 */
    }
    MPI_Type_free(&col);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** `MPI_Type_vector(count, blocklength, stride, oldtype)`: `nrows` blocks of one double each, each starting `ncols` doubles after the previous one. Sent from `&a[0][2]`, it picks a[0][2], a[1][2], … down the column.
- **L4** Commit it before use. Create it once, as the capstone does in its setup, not every time step.
- A receiver can use any type with the same *type signature* (here, 4 doubles), so the receiver in the test unpacks the column into a contiguous buffer. The capstone receives straight into its halo column with the same vector type. No packing loop is needed, and MPI can transfer strided data efficiently.
:::

:::exercise Neighbours on a non-periodic process grid
`neighbours(cart, &up, &down, &left, &right)` must return the ranks of the four neighbours in a 2-D Cartesian communicator (dimension 0: up/down, dimension 1: left/right), with `MPI_PROC_NULL` where there is no neighbour because the process lies on the edge of the grid. The starter computes ranks by arithmetic, which fails at the edges (and wherever the communicator reordered the ranks). Fix it.
```c starter
#include <mpi.h>
void neighbours(MPI_Comm cart, int *up, int *down, int *left, int *right) {
    int rank, dims[2], periods[2], coords[2];
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_get(cart, 2, dims, periods, coords);
    *up = rank - dims[1];
    *down = rank + dims[1];
    *left = rank - 1;
    *right = rank + 1;
}
```
```c solution
#include <mpi.h>
void neighbours(MPI_Comm cart, int *up, int *down, int *left, int *right) {
    MPI_Cart_shift(cart, 0, 1, up, down);       /* source = coordinate - 1, destination = + 1 */
    MPI_Cart_shift(cart, 1, 1, left, right);    /* MPI_PROC_NULL beyond a non-periodic edge */
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int dims[2] = {2, 2}, periods[2] = {0, 0}, rank, u, d, l, r;
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);   /* no reordering: rank = 2 row + col */
    MPI_Comm_rank(cart, &rank);
    neighbours(cart, &u, &d, &l, &r);
    CM_RANK(rank);
    int want[4][4] = {{MPI_PROC_NULL, 2, MPI_PROC_NULL, 1},       /* rank 0 at (0,0) */
                      {MPI_PROC_NULL, 3, 0, MPI_PROC_NULL},       /* rank 1 at (0,1) */
                      {0, MPI_PROC_NULL, MPI_PROC_NULL, 3},       /* rank 2 at (1,0) */
                      {1, MPI_PROC_NULL, 2, MPI_PROC_NULL}};      /* rank 3 at (1,1) */
    CHECK_INT(u, want[rank][0]); CHECK_INT(d, want[rank][1]);
    CHECK_INT(l, want[rank][2]); CHECK_INT(r, want[rank][3]);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** `MPI_Cart_shift(comm, dim, disp, &source, &dest)` returns the ranks at coordinate −disp (source) and +disp (destination) along `dim`. With non-periodic dimensions, a neighbour beyond the edge is `MPI_PROC_NULL`.
- **L4** The same along dimension 1.
- With `MPI_PROC_NULL` as a partner, sends and receives complete immediately and do nothing, so the halo exchange needs no special cases at the physical boundary: the halo there keeps its boundary value (0 in the capstone). The starter returned rank −2 as rank 0's upper neighbour, which is an invalid rank and an MPI error. Rank 1's right neighbour came out as 2, which is a valid rank on the wrong side of the grid: a silent bug. It also ignored rank reordering, which `MPI_Cart_create` may do when its `reorder` argument is 1.
:::

:::exercise The observed order of convergence
`observed_order(e1, e2, h1, h2)` must return the convergence order p estimated from errors e1 and e2 measured at grid spacings h1 and h2, assuming e ≈ C·hᵖ: p = ln(e1/e2) / ln(h1/h2). The starter assumes the spacing was halved. Fix it.
```c starter
#include <math.h>
double observed_order(double e1, double e2, double h1, double h2) {
    (void)h1; (void)h2;
    return log2(e1 / e2);
}
```
```c solution
#include <math.h>
double observed_order(double e1, double e2, double h1, double h2) {
    return log(e1 / e2) / log(h1 / h2);
}
```
```c tests
int main(void) {
    CHECK_DBL(observed_order(4e-4, 1e-4, 0.1, 0.05), 2.0, 1e-12);      /* halved: factor 4 -> order 2 */
    CHECK_DBL(observed_order(9e-4, 1e-4, 0.3, 0.1), 2.0, 1e-12);       /* divided by 3: factor 9 -> order 2 */
    CHECK_DBL(observed_order(2.233e-5, 5.630e-6, 1.0 / 129, 1.0 / 257), 2.0, 0.02);   /* the capstone */
    return CM_DONE();
}
```
- **L3** From e₁ = C·h₁ᵖ and e₂ = C·h₂ᵖ: e₁/e₂ = (h₁/h₂)ᵖ, so p = ln(e₁/e₂)/ln(h₁/h₂). The starter is correct only for h₁/h₂ = 2. The capstone's grids have h = 1/(N + 1), so going from N = 128 to N = 256 doesn't halve h exactly (257/129 ≈ 1.992), although the difference is small.
- An observed order close to the theoretical one (2 here) is strong evidence that the code is correct. An order of 1, or one that varies erratically, points to a bug: a boundary condition of lower order, an inconsistent time step, or missing halo updates. Use at least three resolutions in practice, and make sure the errors aren't dominated by the solver tolerance or by rounding.
:::

## 32.3 Design of the capstone

**Data layout.**

- Each process stores its (nr + 2) × (nc + 2) block, row-major, including one layer of halo cells all around.
- At the physical boundary, the halos are never written: their neighbour is `MPI_PROC_NULL`. They keep the value 0, which implements the Dirichlet condition for free.
- Two arrays, `u` and `un`, are swapped by pointer after every step. No copying.

**Communication.** One halo exchange per step: four `MPI_Irecv` calls into the halo rows and columns, and four `MPI_Isend` calls of the edge rows and columns. Rows are contiguous; columns use the vector datatype. The tags pair each send with the matching receive on the neighbour: what I send *up* arrives at my upper neighbour as coming from *below*.

**Overlap.**

- While the messages are in flight, update the cells that don't need halo values: rows 2 … nr − 1 and columns 2 … nc − 1.
- Then wait for all eight requests, and update the one-cell-wide ring along the block's edges.
- For a block of m × m points, the interior is (m − 2)² of the m² cells. Almost all the computation can hide the communication.
- Overlap only happens if MPI actually progresses the messages in the background, which is not guaranteed (Module 16). The timing breakdown shows whether it does.

**Threads.**

- Each update is an OpenMP `parallel for` over rows, with a static schedule. An `if` clause keeps the tiny boundary updates serial.
- Unless `OMP_NUM_THREADS` is set, the program divides the node's cores among the ranks that share the node, so processes × threads never exceeds the cores.
- Only the main thread calls MPI, between parallel regions, so `MPI_THREAD_FUNNELED` is enough. It is requested explicitly with `MPI_Init_thread`.
- First-touch placement (Module 9) would initialise `u` in a parallel loop with the same schedule.

**Time step.** Δt is 90 % of the stability limit h²/(4α), adjusted so that a whole number of steps ends exactly at T_END. The exact solution is then compared at precisely the right time.

**Measurements.** The program records:

- the total time;
- the time spent computing (the interior update, plus the boundary updates after the wait);
- the time spent waiting in `MPI_Waitall`.

The maximum and the mean over processes give the load balance, mean/max of the compute time (POP's load balance, Module 24). The wait time measures the communication that overlap didn't hide, plus the waiting caused by imbalance.

**Verification.**

- The maximum error against the exact solution, which must be the same for every process count.
- A collective MPI-IO checkpoint: every process writes its block, without halos, into its place in one global file, using a subarray view for the file and another subarray type for memory, which skips the halos. The file is then read back and compared bit for bit.

## Review quiz

:::quiz single
Why does the capstone's halo exchange need no special code for processes on the physical boundary?
- [ ] Boundary processes don't exchange halos at all
- [x] Their missing neighbours are MPI_PROC_NULL, so the corresponding sends and receives do nothing and the halo keeps its boundary value (0)
- [ ] MPI automatically applies Dirichlet conditions
- [ ] The boundary rows are handled by rank 0
> MPI_Cart_shift returns MPI_PROC_NULL beyond non-periodic edges.
:::

:::quiz single
Which cells can be updated before the halo exchange has completed?
- [ ] None
- [x] Those whose 5-point stencil doesn't touch the halo: rows 2 … nr − 1 and columns 2 … nc − 1 of the local block
- [ ] Only the boundary ring
- [ ] All of them, if the halos are initialised to zero
> The ring of cells adjacent to the halo must wait.
:::

:::quiz multi
Which thread support level suffices for the capstone, and why?
- [x] MPI_THREAD_FUNNELED, because only the main thread makes MPI calls, outside the OpenMP parallel regions
- [ ] MPI_THREAD_MULTIPLE, because threads exist
- [x] It must be requested with MPI_Init_thread, and the provided level should be checked
- [ ] MPI_THREAD_SINGLE, because OpenMP threads don't count
> SINGLE means only one thread exists in the process, which isn't true with OpenMP.
:::

:::quiz single
With 2 × 2 processes, each owning a 64 × 64 block, how many halo values does an interior process receive per step, and how many cells does it update?
- [ ] 64 and 4096
- [x] Up to 4 × 64 = 256 halo values, for 4096 cell updates
- [ ] 4096 and 4096
- [ ] 8 and 64
> With 2 × 2 processes, each process has only 2 neighbours (it's in a corner); in larger grids, interior processes have 4.
:::

:::quiz single
The capstone's error at t = 0.02 is 2.233·10⁻⁵ with N = 128 and 5.630·10⁻⁶ with N = 256. What is the observed order of convergence?
- [ ] 1
- [x] About 2 (a ratio of 3.97 for a spacing ratio of 1.99)
- [ ] 3
- [ ] 4
> Second order, as expected for the 5-point stencil with Δt ∝ h².
:::

:::quiz multi
What can you conclude if the capstone's error differs between runs with 1 and 4 processes?
- [x] There's a bug in the parallelisation: the explicit update has no reductions, so results must be identical
- [x] Likely suspects: a wrong neighbour, a missing or mis-tagged halo message, an off-by-one in the block decomposition or in the global coordinates of a block
- [ ] Nothing: floating-point results always differ with P
- [ ] The time step must be reduced
> Results depend on the process count only through operations whose order changes; this code has none in the update.
:::

:::quiz single
What does the ratio of mean to maximum compute time across processes measure?
- [ ] Communication efficiency
- [x] Load balance: how well the work is distributed (1 = perfect)
- [ ] Parallel speedup
- [ ] Memory bandwidth
> It's POP's load-balance efficiency (Module 24).
:::

:::quiz single
Why does the checkpoint use a subarray type for memory as well as for the file?
- [ ] Because MPI-IO requires two types
- [x] The local array includes halo cells; the memory subarray selects only the interior block, so no copy into a separate buffer is needed
- [ ] To compress the data
- [ ] To convert from row-major to column-major
> The file view places each block in the global file; the memory type skips the halos.
:::

:::quiz multi
Which would be good next steps to make the capstone faster on a real cluster?
- [x] One OpenMP parallel region per time step instead of one per update call, to reduce fork-join overhead
- [x] Larger blocks per process (weak scaling) or fewer, larger processes with more threads (hybrid)
- [x] Checking whether MPI progresses messages during the interior update, and helping it (MPI_Test calls, or a progress thread)
- [ ] Making every process write a checkpoint every step
> Checkpoint at the Young/Daly interval (Module 31), not every step.
:::

:::quiz single
On a machine with 2 cores, the capstone with N = 512 takes 7.3 s on 1 process with 1 thread, 4.4 s with 1 process and 2 threads, and 4.6 s with 2 processes and 1 thread each. What does this suggest?
- [ ] OpenMP is broken
- [x] Both forms of parallelism give similar speedups (about 1.6), limited mainly by memory bandwidth, which the two cores share; the choice between them matters less than the problem size per core
- [ ] MPI is always faster
- [ ] The code is compute-bound
> A stencil is memory-bound (Module 26); two cores share one memory system.
:::

## Challenge questions

1. **Predict the strong-scaling limit.** On a cluster, a 5-point update costs about 1 ns per cell on one core, and a halo message costs 2 µs + 8 bytes × 0.1 ns. For a 4096 × 4096 grid, estimate the time per step on 16, 256 and 4096 processes (square process grids, overlap ignored), and where the efficiency drops below 50 %.

:::answer Answer
The grid has 1.68·10⁷ cells, about 16.8 ms per step on one core.

| P | Block | Compute | Messages | Total | Efficiency |
|---|---|---|---|---|---|
| 16 | 1024 × 1024 | 1.05 ms | 4 × (2 µs + 0.8 µs) ≈ 11 µs | about 1.06 ms | 99 % |
| 256 | 256 × 256 | 65.5 µs | 4 × (2 + 0.2) µs ≈ 8.8 µs | 74 µs | 89 % |
| 4096 | 64 × 64 | 4.1 µs | 4 × 2.05 µs ≈ 8.2 µs | 12.3 µs | 33 % |

The four messages of a step are counted sequentially here, which is conservative: posted together, their latencies partly overlap.

Efficiency falls below 50 % at around 1000–2000 processes, where a block is roughly 100 × 100. Overlap would hide up to (m − 2)²/m² of the message time and extend the useful range somewhat. Beyond that point, only a larger problem (weak scaling) or fewer messages per step (deep halos, Module 26) help.
:::

2. **Why bitwise identical?** Explain why the capstone's maximum error is exactly the same with 1, 2, 3 and 4 processes, while the plain sums in Module 31 differed.

:::answer Answer
Each cell's new value is computed by the same expression, from the same five values, in the same order, whichever process owns it. Halo values are copies of the neighbours' values, transferred exactly, so the update is bitwise identical in any decomposition.

The maximum error is then a maximum over identical numbers. The maximum is exact and associative, so `MPI_Reduce` with `MPI_MAX` gives the same result in any order. Module 31's sums involved additions in different groupings, and floating-point addition isn't associative.

If the capstone had a reduction (an energy integral, or a CG solve for an implicit method), only that quantity would depend on P, unless it used an exact reduction.
:::

3. **Make it implicit.** Outline how to change the capstone to backward Euler, (I − αΔt∇²)u_new = u, so that much larger time steps are possible. What changes in the parallel structure?

:::answer Answer
Each step now solves a sparse SPD system, using CG with a good preconditioner (Module 26), or a library (PETSc or hypre, Module 30).

**What stays the same.** The matrix-vector product is the same 5-point stencil, matrix-free, and it reuses the capstone's halo exchange. The decomposition, the datatypes, the overlap and the I/O also stay.

**What's new.**

- Every CG iteration has two global reductions. These are latency-bound at scale, and they make results depend on P unless they are exact (Module 31).
- Each time step needs many CG iterations, so the cost per step rises, but the number of steps falls by orders of magnitude.
- The convergence tolerance must be chosen below the discretisation error.
- A preconditioner is needed for scalable iteration counts, ideally multigrid. Simple Jacobi gives O(N) iterations per step.

**Verification.** Backward Euler is first order in time, so with Δt ∝ h the observed order would be 1. Crank–Nicolson restores second order.

**When it pays.** For a short simulation like this one, explicit stepping is cheaper. For long times, or for fine grids, where Δt ∝ h² becomes prohibitive, the implicit method wins.
:::

## Plan your project: the capstone

Build a hybrid MPI + OpenMP solver for the 2-D heat equation that runs on any number of processes and threads, verifies itself, measures itself, and writes a checkpoint.

**Requirements**

1. N × N interior grid (N = 128 to start), α = 1, final time 0.02, initial condition sin(πx)·sin(πy), u = 0 on the boundary.
2. A 2-D Cartesian process grid from `MPI_Dims_create`, with blocks of remainder-aware size, so that any process count works, including 3.
3. Halo exchange with nonblocking point-to-point calls; columns described by a vector datatype created once.
4. Overlap: update the interior while the halo messages are in flight, then the boundary ring.
5. OpenMP in the update loops; `MPI_Init_thread` with `MPI_THREAD_FUNNELED`.
6. Δt at 90 % of the stability limit, adjusted to reach the final time exactly.
7. Output: the maximum error against the exact solution, the throughput, and the compute and wait times (maximum and mean over processes) with the load balance.
8. A collective MPI-IO checkpoint of the final field (without halos), read back and compared.

**Milestones**

1. Single process, no MPI calls beyond init/finalize. Get the update and the error right, and confirm second-order convergence with N = 64, 128, 256.
2. 1-D decomposition (rows only) with blocking `MPI_Sendrecv` halos. The error must be identical for 1, 2, 3 and 4 processes.
3. 2-D decomposition with the column datatype and the Cartesian topology. Same check.
4. Nonblocking halos with overlap, and timing.
5. OpenMP threads. Check that the results are still identical, then time different splits between processes and threads.
6. The checkpoint.
7. A scaling study on a real machine, as in Module 24: strong scaling at N = 4096, weak scaling at a fixed block per process, and a hybrid comparison of P × T combinations on one node.

**Testing.** Automate milestone 2's check: a script that runs 1, 2, 3, 4 and 6 processes, and compares the printed error. Any difference is a bug.

**Extensions** (each worth a mini-project)

- **3-D**: a 7-point stencil, a 3-D Cartesian grid, and face datatypes with `MPI_Type_create_subarray`.
- **Implicit time stepping** with CG (challenge 3), then multigrid.
- **Neighbourhood collectives** (`MPI_Neighbor_alltoallw`) instead of eight point-to-point calls.
- **Deep halos** (k steps per exchange), and measure the trade-off.
- **GPU offload** of the update with OpenMP `target` (Module 12), one GPU per rank.
- **Restart** from the checkpoint at the Young/Daly interval, with a test that a restarted run gives bitwise the same result as an uninterrupted one.
- **HDF5 output** (Module 30) and visualisation in ParaView.
- **A Slurm script** for a hybrid run with binding, and a verification of the binding (Module 31).

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <mpi.h>

#define N 128                     /* interior points per dimension */
#define ALPHA 1.0                 /* diffusivity */
#define T_END 0.02                /* simulated time */

/* ---------------- the distributed grid ---------------- */
typedef struct {
    MPI_Comm cart;
    int rank, P, dims[2], coords[2], up, down, left, right;
    int nr, nc, r0, c0;           /* my interior rows/columns and their global origin (1-based) */
    MPI_Datatype col;             /* one column of my interior, stride nc + 2 */
    double h;
} grid;

#define IX(g, i, j) ((i) * ((g)->nc + 2) + (j))   /* local (i, j), 0 and nr+1 / nc+1 are halos */

static void block(int n, int p, int c, int *len, int *start) {   /* remainder-aware 1-D block */
    *len = n / p + (c < n % p);
    *start = c * (n / p) + (c < n % p ? c : n % p);
}

static void grid_init(grid *g, MPI_Comm comm) {
    int periods[2] = {0, 0};
    MPI_Comm_size(comm, &g->P);
    g->dims[0] = g->dims[1] = 0;
    MPI_Dims_create(g->P, 2, g->dims);
    MPI_Cart_create(comm, 2, g->dims, periods, 1, &g->cart);      /* reorder allowed */
    MPI_Comm_rank(g->cart, &g->rank);
    MPI_Cart_coords(g->cart, g->rank, 2, g->coords);
    MPI_Cart_shift(g->cart, 0, 1, &g->up, &g->down);             /* MPI_PROC_NULL at the edges */
    MPI_Cart_shift(g->cart, 1, 1, &g->left, &g->right);
    block(N, g->dims[0], g->coords[0], &g->nr, &g->r0);
    block(N, g->dims[1], g->coords[1], &g->nc, &g->c0);
    g->r0++; g->c0++;                                              /* global interior indices start at 1 */
    MPI_Type_vector(g->nr, 1, g->nc + 2, MPI_DOUBLE, &g->col);
    MPI_Type_commit(&g->col);
    g->h = 1.0 / (N + 1);
}

/* start the halo exchange: 4 receives into the halos, 4 sends of my edge rows/columns */
static void halo_start(grid *g, double *u, MPI_Request req[8]) {
    int r = g->nr, c = g->nc;
    MPI_Irecv(&u[IX(g, 0, 1)],     c, MPI_DOUBLE, g->up,    0, g->cart, &req[0]);
    MPI_Irecv(&u[IX(g, r + 1, 1)], c, MPI_DOUBLE, g->down,  1, g->cart, &req[1]);
    MPI_Irecv(&u[IX(g, 1, 0)],     1, g->col,     g->left,  2, g->cart, &req[2]);
    MPI_Irecv(&u[IX(g, 1, c + 1)], 1, g->col,     g->right, 3, g->cart, &req[3]);
    MPI_Isend(&u[IX(g, 1, 1)],     c, MPI_DOUBLE, g->up,    1, g->cart, &req[4]);
    MPI_Isend(&u[IX(g, r, 1)],     c, MPI_DOUBLE, g->down,  0, g->cart, &req[5]);
    MPI_Isend(&u[IX(g, 1, 1)],     1, g->col,     g->left,  3, g->cart, &req[6]);
    MPI_Isend(&u[IX(g, 1, c)],     1, g->col,     g->right, 2, g->cart, &req[7]);
}

/* FTCS update of rows i0..i1, columns j0..j1 (inclusive) */
static void update(grid *g, const double *u, double *un, double k, int i0, int i1, int j0, int j1) {
    #pragma omp parallel for schedule(static) if ((i1 - i0 + 1) * (j1 - j0 + 1) >= 4096)   /* small: no threads */
    for (int i = i0; i <= i1; i++)
        for (int j = j0; j <= j1; j++)
            un[IX(g, i, j)] = u[IX(g, i, j)] + k * (u[IX(g, i - 1, j)] + u[IX(g, i + 1, j)]
                              + u[IX(g, i, j - 1)] + u[IX(g, i, j + 1)] - 4 * u[IX(g, i, j)]);
}

static double exact(double x, double y, double t) {
    return exp(-2 * M_PI * M_PI * ALPHA * t) * sin(M_PI * x) * sin(M_PI * y);
}

/* write the global field with MPI-IO (each process its block, through a subarray view), read it back */
static int checkpoint_roundtrip(grid *g, const double *u, const char *name) {
    int gsz[2] = {N, N}, lsz[2] = {g->nr, g->nc}, start[2] = {g->r0 - 1, g->c0 - 1};
    int msz[2] = {g->nr + 2, g->nc + 2}, mstart[2] = {1, 1};
    MPI_Datatype filetype, memtype;
    MPI_Type_create_subarray(2, gsz, lsz, start, MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_create_subarray(2, msz, lsz, mstart, MPI_ORDER_C, MPI_DOUBLE, &memtype);   /* skip halos */
    MPI_Type_commit(&filetype); MPI_Type_commit(&memtype);
    MPI_File fh;
    MPI_File_open(g->cart, name, MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);
    MPI_File_write_all(fh, u, 1, memtype, MPI_STATUS_IGNORE);
    double *back = calloc((size_t)(g->nr + 2) * (g->nc + 2), sizeof(double));
    MPI_File_read_at_all(fh, 0, back, 1, memtype, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
    int same = 1, all;
    for (int i = 1; i <= g->nr; i++)
        for (int j = 1; j <= g->nc; j++) same &= back[IX(g, i, j)] == u[IX(g, i, j)];
    MPI_Allreduce(&same, &all, 1, MPI_INT, MPI_LAND, g->cart);
    free(back);
    MPI_Type_free(&filetype); MPI_Type_free(&memtype);
    return all;
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);   /* only the main thread calls MPI */
    grid g;
    grid_init(&g, MPI_COMM_WORLD);
    if (!getenv("OMP_NUM_THREADS")) {                     /* default: share the node's cores among its ranks */
        MPI_Comm node;
        int local;
        MPI_Comm_split_type(g.cart, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
        MPI_Comm_size(node, &local);
        int t = omp_get_num_procs() / local;
        omp_set_num_threads(t > 0 ? t : 1);
        MPI_Comm_free(&node);
    }
    size_t len = (size_t)(g.nr + 2) * (g.nc + 2);
    double *u = calloc(len, sizeof(double)), *un = calloc(len, sizeof(double));   /* halos 0 = boundary */
    for (int i = 1; i <= g.nr; i++)
        for (int j = 1; j <= g.nc; j++) u[IX(&g, i, j)] = exact((g.r0 + i - 1) * g.h, (g.c0 + j - 1) * g.h, 0);

    double dt = 0.9 * g.h * g.h / (4 * ALPHA);                        /* 90 % of the stability limit */
    int steps = (int)ceil(T_END / dt);
    dt = T_END / steps;                                               /* land exactly on T_END */
    double k = ALPHA * dt / (g.h * g.h);
    if (g.rank == 0)
        printf("heat equation on %d x %d points, %d x %d processes x %d threads, %d steps (k = %.3f)\n",
               N, N, g.dims[0], g.dims[1], omp_get_max_threads(), steps, k);

    double t_comp = 0, t_wait = 0, t0 = MPI_Wtime();
    for (int s = 0; s < steps; s++) {
        MPI_Request req[8];
        double a = MPI_Wtime();
        halo_start(&g, u, req);
        if (g.nr > 2 && g.nc > 2) update(&g, u, un, k, 2, g.nr - 1, 2, g.nc - 1);   /* interior: no halos */
        double b = MPI_Wtime();
        MPI_Waitall(8, req, MPI_STATUSES_IGNORE);
        double c = MPI_Wtime();
        update(&g, u, un, k, 1, 1, 1, g.nc);                          /* the boundary ring of my block */
        update(&g, u, un, k, g.nr, g.nr, 1, g.nc);
        if (g.nr > 2) {
            update(&g, u, un, k, 2, g.nr - 1, 1, 1);
            update(&g, u, un, k, 2, g.nr - 1, g.nc, g.nc);
        }
        double *tmp = u; u = un; un = tmp;
        t_comp += (b - a) + (MPI_Wtime() - c);
        t_wait += c - b;
    }
    double t_total = MPI_Wtime() - t0;

    /* verification against the exact solution */
    double err = 0, gerr;
    for (int i = 1; i <= g.nr; i++)
        for (int j = 1; j <= g.nc; j++)
            err = fmax(err, fabs(u[IX(&g, i, j)] - exact((g.r0 + i - 1) * g.h, (g.c0 + j - 1) * g.h, T_END)));
    MPI_Reduce(&err, &gerr, 1, MPI_DOUBLE, MPI_MAX, 0, g.cart);

    /* performance breakdown: max and mean over processes */
    double tl[3] = {t_total, t_comp, t_wait}, tmax[3], tsum[3];
    MPI_Reduce(tl, tmax, 3, MPI_DOUBLE, MPI_MAX, 0, g.cart);
    MPI_Reduce(tl, tsum, 3, MPI_DOUBLE, MPI_SUM, 0, g.cart);
    int io_ok = checkpoint_roundtrip(&g, u, "heat_final.dat");

    if (g.rank == 0) {
        printf("max error vs exact solution at t = %.3f: %.3e (peak value %.4f)\n", T_END, gerr,
               exp(-2 * M_PI * M_PI * ALPHA * T_END));
        printf("time %.3f s: %.1f Mupdates/s; compute %.3f s (max) / %.3f s (mean), halo wait %.3f / %.3f s\n",
               tmax[0], (double)N * N * steps / tmax[0] / 1e6, tmax[1], tsum[1] / g.P, tmax[2], tsum[2] / g.P);
        printf("load balance (mean/max compute) %.2f; checkpoint write + read back: %s\n",
               tsum[1] / g.P / tmax[1], io_ok ? "identical" : "MISMATCH");
    }
    MPI_Type_free(&g.col);
    MPI_Comm_free(&g.cart);
    free(u); free(un);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L9–L11** Problem parameters.
- **L14–L20** Everything a process needs to know about its place in the distributed grid:
    - the Cartesian communicator, its rank and coordinates in the process grid;
    - the four neighbours;
    - the size of its block and the block's global origin;
    - the column datatype;
    - the grid spacing.
  
    Keeping this in one struct, instead of global variables, makes the code reusable, for example as a library (Module 30).

- **L22** Local indexing: (nr + 2) × (nc + 2) values per process, row-major, with row and column 0 and nr + 1 / nc + 1 as halos.
- **L24–L27** The remainder-aware block decomposition of the first exercise.
- **L29–L45** Setup:
    - **L33**: `MPI_Dims_create` chooses a process grid as square as possible, which minimises the halo surface (Module 25).
    - **L34**: the Cartesian communicator, non-periodic, with reordering allowed, so MPI may renumber ranks to match the hardware.
    - **L37–L38**: the neighbours, with `MPI_PROC_NULL` at the edges (third exercise).
    - **L39–L41**: block sizes and global origins in each dimension. Global interior indices start at 1, so cell (i, j) of the block sits at x = (r0 + i − 1)·h.
    - **L42–L43**: the column type: nr doubles, nc + 2 apart (second exercise). It is created once.
- **L48–L58** The nonblocking halo exchange: four receives directly into the halo rows and columns, and four sends of the outermost owned rows and columns. Tag 0 means "travelling downwards" and tag 1 "upwards" (similarly 2 and 3 for columns), so each receive matches the right send even between the same pair of processes. At the physical boundary, the partner is `MPI_PROC_NULL`, and the call completes immediately without touching the buffer.
- **L61–L67** The FTCS update of a rectangle of cells, threaded over rows with a static schedule. `u` is only read and `un` only written, so the iterations are independent. The `if` clause runs small rectangles, such as the one-cell-wide boundary rows and columns, without starting a team of threads: below a few thousand cells, the fork/join costs more than the work (Module 5).
- **L69–L71** The exact solution.
- **L74–L95** The checkpoint round trip (Module 21):
    - **L78**: a file type that places this block at its global position in the N × N file.
    - **L79**: a memory type that selects the interior of the local array and skips the halos.
    - **L82–L84**: open the file collectively, set the view, and write with one collective call. MPI can then aggregate the many small pieces into large file accesses.
    - **L85–L87**: read everything back into a fresh array, with explicit offset 0 in the view.
    - **L88–L91**: compare bit for bit, and combine the verdicts with a logical AND across processes.
- **L98–L99** Initialise MPI with the thread level the program needs (Module 22). The provided level could be checked as in Module 30.
- **L102–L110** Unless the user set `OMP_NUM_THREADS`, share the node's cores among the ranks on that node. `MPI_Comm_split_type` with `MPI_COMM_TYPE_SHARED` groups the ranks that share memory (Module 20), and its size is the number of ranks per node. This prevents the oversubscription disaster of Module 23: 4 ranks × 2 threads on 2 cores, with spinning OpenMP threads, can be more than 10 times slower. On a cluster, the job script sets the layout explicitly instead (Module 31).
- **L111–L114** Allocate both arrays with zeroed halos, and set the initial condition from global coordinates.
- **L116–L119** The time step: 90 % of the stability limit, rounded so that an integer number of steps lands exactly on T_END. k = αΔt/h² is then just below 0.25.
- **L124–L142** The time loop:
    - **L128–L129**: start the halo exchange, then update the interior rows 2 … nr − 1 and columns 2 … nc − 1, which need no halo values, while the messages travel.
    - **L131**: wait for all eight requests.
    - **L133–L138**: update the boundary ring: first and last row, then first and last column without the corners already done. These cells read halo values.
    - **L139**: swap the arrays.
    - **L140–L141**: accumulate the compute time (before and after the wait) and the wait time separately.
- **L146–L150** The maximum error against the exact solution at T_END, reduced with `MPI_MAX`.
- **L153–L156** Maximum and sum of the three times over processes (for the mean), then the checkpoint.
- **L158–L165** Report:
    - the error and the exact peak value, for scale;
    - the throughput in million cell updates per second;
    - the compute and wait times (maximum and mean);
    - the load balance;
    - the checkpoint verdict.
- **L166–L170** Free the datatype, the communicator and the arrays. A well-behaved program cleans up what it created.

**Output on the course runner**

```text
heat equation on 128 x 128 points, 2 x 2 processes x 1 threads, 1480 steps (k = 0.225)
max error vs exact solution at t = 0.020: 2.233e-05 (peak value 0.6738)
time 0.124 s: 194.8 Mupdates/s; compute 0.023 s (max) / 0.022 s (mean), halo wait 0.103 / 0.102 s
load balance (mean/max compute) 0.97; checkpoint write + read back: identical
```

**Reading the results.**

- **Correctness.** The maximum error, 2.233·10⁻⁵, is identical with 1, 2, 3 and 4 processes (1 × 1, 2 × 1, 3 × 1 and 2 × 2 grids, the 3 × 1 one with unequal blocks), with 2 threads per process, and with both MPI implementations. With N = 256 it falls to 5.630·10⁻⁶: an observed order of 2.0, which is the fourth exercise applied to the real code. The checkpoint reads back bit for bit. The decomposition, the halos, the datatypes, the overlap and the I/O are all verified.
- **Scale.** The error is 3.3·10⁻⁵ relative to the peak of the solution, 0.674. That is the accuracy of a 128 × 128 grid with this scheme, and the convergence study says how to improve it.
- **Times on the course runner.** The run took 0.124 s. Of that, 0.023 s was computation (the largest on any process; the mean was 0.022 s, so the load balance is 0.97). The other 0.10 s was spent waiting for halos. Each block is only 64 × 64 cells, about 4 µs of work per step on a dedicated core. The runner shares 2 throttled cores among 4 processes, so each of the 1480 halo exchanges usually means waiting for a neighbour that isn't running at that moment. The wait time measures that, not the network.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores, one thread per process unless stated.

    | N | Configuration | Time | Updates/s |
    |---|---|---|---|
    | 128 | 1 process | 0.024 s | 1.0 billion |
    | 128 | 2 processes | 0.025 s | — |
    | 128 | 4 processes on 2 cores | 0.052 s | — |
    | 512 (23 393 steps) | 1 process | 7.3 s | 0.84 billion |
    | 512 | 1 process × 2 threads | 4.4 s | — |
    | 512 | 2 processes | 4.6 s | — |

    At N = 128, 2 processes bring no speedup: the problem is too small. Oversubscribing with 4 processes doubles the time. At N = 512, both 2 threads and 2 processes speed the run up by 1.6. The two cores share one memory system, and the stencil is memory-bound (Module 26), so pure MPI and pure OpenMP perform alike. That is typical on one node; across nodes, the hybrid layout reduces the number of messages and the halo memory (Module 23).

- **A lesson from building it.** The first version of this program parallelised every update with OpenMP, including the one-cell-wide boundary strips, and used 2 threads per process regardless of the core count. Under the course's test harness (4 processes × 2 threads on 2 cores), it ran so slowly that the run timed out. Two fixes solved it: the `if` clause, so that tiny updates run serially, and the default thread count that divides the cores among the ranks of a node. Both are now in the code. One parallel region per time step would reduce the fork/join overhead further (see the quiz).
- **Where to go next.** Follow the project plan's milestone 7. On a real cluster, measure strong and weak scaling, compare P × T layouts, and use the compute/wait breakdown to see where efficiency is lost. Then pick an extension. Each one is a step towards a production solver.
:::

## Where to go from here

You now have the foundations that the rest of HPC builds on. Some directions to go deeper:

- **GPUs.** CUDA or HIP, then a portability layer (Kokkos, SYCL, OpenMP offload), GPU-aware MPI and NCCL. The companion CUDA course on this site covers CUDA in depth.
- **Libraries.** Learn PETSc or Trilinos well. Use the PETSc tutorials (`src/ksp/ksp/tutorials`, `src/snes/tutorials`) with `-log_view`.
- **Performance engineering.** Hager and Wellein, *Introduction to High Performance Computing for Scientists and Engineers*, and the LIKWID and roofline tutorials.
- **MPI in depth.** Gropp, Lusk and Skjellum, *Using MPI*, and Gropp, Hoefler, Thakur and Lusk, *Using Advanced MPI*. The MPI 4.1 standard document itself is very readable.
- **OpenMP in depth.** Mattson, He and Koniges, *The OpenMP Common Core*, and van der Pas, Stotzer and Terboven, *Using OpenMP — The Next Step*.
- **Parallel algorithms.** Grama, Gupta, Karypis and Kumar, *Introduction to Parallel Computing*; Eijkhout, *Introduction to High-Performance Scientific Computing* (free online).
- **Practice.** Join a project that runs at scale, take part in a hackathon (many centres run GPU hackathons), and try the student cluster competitions at SC and ISC.

The best way to consolidate what you've learnt is to take a code you care about and run the whole loop on it: measure, model, optimise, parallelise, verify, scale.
