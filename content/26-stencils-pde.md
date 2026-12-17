---
title: "Stencils and PDE Solvers"
part: Part V · Parallel Algorithms and Applications
focus: ★★★ Core
time: 12 h
summary: The most common workload in HPC - partial differential equations on grids - and how to solve them in parallel. Finite-difference discretisation and stencils; boundary conditions with ghost cells (Dirichlet, Neumann, periodic); explicit time stepping and its stability limit (CFL); deep halos and communication-avoiding time stepping; temporal blocking for caches; implicit methods and why they lead to large sparse linear systems; stationary iterative methods (Jacobi, Gauss-Seidel, red-black ordering, SOR with the optimal relaxation parameter) and their convergence rates; multigrid and why it is optimal; Krylov methods - conjugate gradients, the global reductions that limit them at scale, pipelined and communication-avoiding variants, preconditioning (Jacobi, block Jacobi/ILU, additive Schwarz, multigrid); performance of stencil codes (memory-bound, vectorisation, OpenMP plus MPI). Project - a parallel 2-D Poisson solver comparing Jacobi, red-black SOR and conjugate gradients.
---

Most of the world's supercomputer time is spent on partial differential equations (PDEs): weather and climate, combustion, aerodynamics, plasma physics, seismic imaging, electronic structure. Discretised on a grid, a PDE becomes either a **stencil** applied repeatedly (explicit time stepping) or a **large sparse linear system** (implicit methods, steady states). This module covers both, with the parallel aspects that the previous modules prepared: halos (Modules 15–16 and 18), collectives (17), topologies (19), hybrid parallelism (23) and performance models (24).

## 26.1 From PDE to stencil

Take Poisson's equation −∇²u = f on the unit square with u = 0 on the boundary, and a uniform grid of spacing h. Replacing the second derivatives by central differences,

  ∂²u/∂x² ≈ (u(i−1,j) − 2u(i,j) + u(i+1,j)) / h²,

gives at every interior point the **5-point stencil**

  (4u(i,j) − u(i−1,j) − u(i+1,j) − u(i,j−1) − u(i,j+1)) / h² = f(i,j).

This approximation is second-order accurate: the error is O(h²), so halving h divides the error by 4 (this module's project shows it). In 3-D the analogue is the 7-point stencil; higher-order schemes use wider stencils (e.g. 13 or 25 points). These need deeper halos.

Written for all N² unknowns at once, this is a linear system **A u = f**. A is sparse (5 nonzeros per row), symmetric and positive definite (SPD). Its condition number grows like 1/h² ≈ N². That growth is what makes simple iterative methods slow on fine grids.

**Boundary conditions with ghost cells.** Each process stores its block plus a layer of ghost cells (the halo), as in Module 15. On a physical boundary, the ghost cells implement the boundary condition:

- **Dirichlet** (u = g): set the ghost value to g (or treat the boundary points as known).
- **Neumann** (∂u/∂n = g): set the ghost value to the mirrored interior value plus 2h·g.
- **Periodic**: the ghost cells come from the other side of the domain, which with MPI simply means a periodic Cartesian topology (`MPI_Cart_create` with `periods = 1`, Module 19).

On internal boundaries, the ghost values come from the neighbour by a halo exchange. A process doesn't need to know which kind of boundary it has if `MPI_PROC_NULL` is used for missing neighbours, as in the project.

## 26.2 Explicit time stepping

For the heat equation ∂u/∂t = α∇²u, the forward Euler method (FTCS: forward in time, central in space) gives

  u_new(i,j) = u(i,j) + α·Δt/h² · (u(i−1,j) + u(i+1,j) + u(i,j−1) + u(i,j+1) − 4u(i,j)).

Each step is one stencil sweep plus one halo exchange: perfectly parallel. But it is only **stable** if

  Δt ≤ h² / (2dα)   (d = number of dimensions; with spacings hx, hy: Δt ≤ 1 / (2α(1/hx² + 1/hy²))).

For a larger Δt, errors grow exponentially. Halving h divides the allowed Δt by 4, so a simulation to a fixed end time costs 2^d·4 = 16 times more work in 2-D for each halving. For hyperbolic equations (waves, advection) the corresponding **CFL condition** is Δt ≤ C·h / (wave speed): milder, but still tied to the finest cell.

:::exercise The stable time step
`max_dt(hx, hy, alpha)` must return the largest stable time step of the explicit 2-D heat equation with grid spacings `hx` and `hy`: 1 / (2α(1/hx² + 1/hy²)). The starter uses the 1-D limit. Fix it.
```c starter
double max_dt(double hx, double hy, double alpha) {
    (void)hy;
    return hx * hx / (2 * alpha);
}
```
```c solution
double max_dt(double hx, double hy, double alpha) {
    return 1.0 / (2 * alpha * (1 / (hx * hx) + 1 / (hy * hy)));
}
```
```c tests
int main(void) {
    CHECK_DBL(max_dt(0.1, 0.1, 1.0), 0.0025, 1e-15);       /* h^2 / 4 alpha for equal spacing */
    CHECK_DBL(max_dt(0.1, 0.2, 1.0), 0.004, 1e-15);
    CHECK_DBL(max_dt(0.01, 0.01, 0.5), 5e-5, 1e-18);
    return CM_DONE();
}
```
- **L2** The update multiplies the current error mode by the amplification factor 1 − 4αΔt(sin²(kx·hx/2)/hx² + sin²(ky·hy/2)/hy²). The worst mode has both sines equal to 1, so the factor is 1 − 4αΔt(1/hx² + 1/hy²). Stability requires this factor to stay ≥ −1, which gives the formula.
- The starter's 1-D limit hx²/(2α) is twice too large for a square 2-D grid, so the simulation would blow up after a few hundred steps. In 3-D with equal spacing the limit is h²/(6α).
:::

**Deep halos (communication-avoiding time stepping).** With a halo of depth k, a process can perform k steps between exchanges. It updates a shrinking region each step and recomputes some of its neighbours' cells redundantly. Each exchange is then larger, but there are k times fewer of them, which pays off when latency dominates (small blocks, many processes).

**Temporal blocking** applies the same idea to caches: instead of sweeping the whole local grid once per time step, which is memory-bound (Module 24), update a cache-sized tile for several time steps before moving on. Wavefront and diamond tiling are the standard forms. Tools such as Pluto and the YASK and Devito code generators automate it.

## 26.3 Implicit methods lead to linear systems

When the stability limit forces a far smaller Δt than accuracy requires ("stiff" problems, e.g. diffusion on fine grids), implicit methods are used. Backward Euler evaluates the Laplacian at the new time: (I − αΔt∇²_h)u_new = u. Crank–Nicolson averages the two times, which gives second order in time. Both are unconditionally stable, but each step requires solving a sparse SPD system that looks just like Poisson's. Steady states (Poisson, elasticity, Stokes) are linear or nonlinear systems directly. Solving **A x = b** in parallel is therefore the central task, and the rest of this module is about it.

Direct sparse solvers (sparse LU or Cholesky: MUMPS, SuperLU_DIST, PARDISO) are robust. But their fill-in grows quickly in 3-D, and they scale less well. For large grid problems, iterative methods dominate.

## 26.4 Stationary iterative methods

Split A = D − L − U (diagonal, strictly lower, strictly upper).

**Jacobi** updates every point from the old values of its neighbours:

  u_new(i,j) = (h²f(i,j) + u(i−1,j) + u(i+1,j) + u(i,j−1) + u(i,j+1)) / 4.

It is perfectly parallel: one halo exchange per sweep, as for explicit time stepping. But it converges very slowly. Each sweep reduces the slowest error mode only by a factor of about 1 − π²h²/2, so reducing the error by a factor ε takes about 2·ln(1/ε)/(π²h²) = O(N²) sweeps. The project needs 11540 sweeps for N = 64.

**Gauss–Seidel** uses new values as soon as they are computed. It converges twice as fast as Jacobi, but in the natural (lexicographic) order each point depends on the previous one, which is a sequential chain. **Red–black ordering** breaks the chain. Colour the grid like a chessboard (red if i + j is even). Red points depend only on black ones and vice versa, so all red points can be updated in parallel, then all black ones. That takes two half-sweeps, each followed by a halo exchange. For wider stencils, more colours are needed (multicolour ordering).

:::exercise Red before black
`rb_sweep(u, f, n, h)` performs one red–black Gauss–Seidel sweep for the 1-D problem −u″ = f with u[0] = u[n+1] = 0: first update all odd i (1, 3, 5, …), then all even i (2, 4, …), each with u[i] = (h²f[i] + u[i−1] + u[i+1]) / 2. The starter sweeps in natural order. Fix it.
```c starter
void rb_sweep(double *u, const double *f, int n, double h) {
    for (int i = 1; i <= n; i++)
        u[i] = (h * h * f[i] + u[i - 1] + u[i + 1]) / 2;
}
```
```c solution
void rb_sweep(double *u, const double *f, int n, double h) {
    for (int colour = 1; colour >= 0; colour--)          /* odd ("red") points first, then even */
        for (int i = 2 - colour; i <= n; i += 2)         /* colour 1: i = 1, 3, ...; colour 0: i = 2, 4, ... */
            u[i] = (h * h * f[i] + u[i - 1] + u[i + 1]) / 2;
}
```
```c tests
int main(void) {
    double u[6] = {0, 0, 0, 0, 0, 0}, f[6] = {0, 1, 1, 1, 1, 0};
    rb_sweep(u, f, 4, 1.0);
    CHECK_DBL(u[1], 0.5, 1e-15);  CHECK_DBL(u[3], 0.5, 1e-15);     /* odd points from the old zeros */
    CHECK_DBL(u[2], 1.0, 1e-15);  CHECK_DBL(u[4], 0.75, 1e-15);    /* even points from the new odd ones */
    CHECK_DBL(u[0], 0.0, 0);      CHECK_DBL(u[5], 0.0, 0);         /* boundaries untouched */
    return CM_DONE();
}
```
- **L2–L3** Two half-sweeps. In the first, every odd point is computed from its even neighbours (still old values), so the order of the updates within the half-sweep doesn't matter, and they can be split among threads or processes freely. In the second, every even point uses the new odd values. In a distributed code, a halo exchange goes between the two half-sweeps.
- **L4** The 1-D version of the update: the stencil −u[i−1] + 2u[i] − u[i+1] = h²f[i] solved for u[i].
- In the test, the natural order gives 0.5, 0.75, 0.875, 0.9375: each value depends on the one computed just before it, and that dependence chain is what prevents parallelisation. Red–black gives 0.5, 1.0, 0.5, 0.75. The values differ after one sweep, but both orderings converge to the same solution. Red–black converges at the same rate as natural-order Gauss–Seidel for this problem.
:::

**Successive over-relaxation (SOR)** extrapolates each Gauss–Seidel update: u ← u + ω(u_GS − u) with 1 < ω < 2. For the model problem, the optimal ω = 2/(1 + sin(πh)) reduces the number of iterations from O(N²) to O(N). The project's 64 × 64 grid needs 210 iterations instead of 11540. For general problems ω must be estimated, and red–black SOR keeps the same parallel structure.

**Multigrid.** Jacobi and Gauss–Seidel remove high-frequency error components (wavelength of a few cells) very quickly. Smooth components, by contrast, are removed slowly, because information spreads only one cell per sweep. Multigrid exploits this: smooth error on a fine grid looks oscillatory on a coarser grid. A **V-cycle** runs these steps:

1. A few smoothing sweeps (Gauss–Seidel or weighted Jacobi).
2. Compute the residual and **restrict** it to a grid with twice the spacing.
3. Solve the coarse error equation recursively, down to a tiny grid solved directly.
4. **Prolong** (interpolate) the correction back to the fine grid and add it.
5. Smooth again.

The number of V-cycles needed is **independent of N**, so the total work is O(number of unknowns). That makes multigrid an *optimal* method. Algebraic multigrid (AMG: hypre's BoomerAMG, ML/MueLu, PETSc's GAMG) builds the coarse levels from the matrix alone, for unstructured problems.

Multigrid is harder to parallelise in one respect. Coarse grids have too few points per process: communication dominates and many processes go idle. Implementations therefore **agglomerate** the coarse levels onto fewer processes, or solve them redundantly.

## 26.5 Krylov methods: conjugate gradients

For SPD systems, the **conjugate gradient (CG)** method chooses each search direction A-conjugate to all previous ones. It finds the exact solution in at most n steps (in exact arithmetic), and in practice reaches a tolerance ε in O(√κ·ln(1/ε)) iterations, where κ is the condition number. For the 2-D Poisson matrix κ ∝ N², so CG needs O(N) iterations, like optimal SOR but without a parameter to tune.

```text
x = 0; r = b; p = r; rr = r·r
repeat:
    q = A p                       one halo exchange + stencil
    alpha = rr / (p·q)            global reduction 1
    x = x + alpha p; r = r − alpha q
    rr_new = r·r                  global reduction 2   (also the convergence test)
    p = r + (rr_new / rr) p; rr = rr_new
```

:::exercise From steepest descent to conjugate gradients
`cg1d(n, b, x, tol)` must solve the n × n system with the tridiagonal matrix tridiag(−1, 2, −1) by conjugate gradients, starting from x = 0. It stops when ‖r‖/‖b‖ ≤ tol and returns the number of iterations. The starter sets the new search direction to the residual (β = 0), which is the method of steepest descent: correct, but extremely slow. Fix it.
```c starter
#include <math.h>
#include <stdlib.h>
static void matvec(int n, const double *p, double *q) {
    for (int i = 0; i < n; i++)
        q[i] = 2 * p[i] - (i > 0 ? p[i - 1] : 0) - (i < n - 1 ? p[i + 1] : 0);
}
int cg1d(int n, const double *b, double *x, double tol) {
    double *r = malloc(n * sizeof(double)), *p = malloc(n * sizeof(double)), *q = malloc(n * sizeof(double));
    double rr = 0;
    for (int i = 0; i < n; i++) { x[i] = 0; r[i] = b[i]; p[i] = b[i]; rr += r[i] * r[i]; }
    double bb = rr;
    int it = 0;
    while (sqrt(rr / bb) > tol && it < 200000) {
        it++;
        matvec(n, p, q);
        double pq = 0;
        for (int i = 0; i < n; i++) pq += p[i] * q[i];
        double alpha = rr / pq, rn = 0;
        for (int i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * q[i]; rn += r[i] * r[i]; }
        double beta = 0;                          /* new direction: just the residual */
        rr = rn;
        for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
    }
    free(r); free(p); free(q);
    return it;
}
```
```c solution
#include <math.h>
#include <stdlib.h>
static void matvec(int n, const double *p, double *q) {
    for (int i = 0; i < n; i++)
        q[i] = 2 * p[i] - (i > 0 ? p[i - 1] : 0) - (i < n - 1 ? p[i + 1] : 0);
}
int cg1d(int n, const double *b, double *x, double tol) {
    double *r = malloc(n * sizeof(double)), *p = malloc(n * sizeof(double)), *q = malloc(n * sizeof(double));
    double rr = 0;
    for (int i = 0; i < n; i++) { x[i] = 0; r[i] = b[i]; p[i] = b[i]; rr += r[i] * r[i]; }
    double bb = rr;
    int it = 0;
    while (sqrt(rr / bb) > tol && it < 200000) {
        it++;
        matvec(n, p, q);
        double pq = 0;
        for (int i = 0; i < n; i++) pq += p[i] * q[i];
        double alpha = rr / pq, rn = 0;
        for (int i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * q[i]; rn += r[i] * r[i]; }
        double beta = rn / rr;                    /* keeps p A-conjugate to all earlier directions */
        rr = rn;
        for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
    }
    free(r); free(p); free(q);
    return it;
}
```
```c tests
int main(void) {
    int n = 100;
    double b[100], x[100];
    for (int i = 0; i < n; i++) b[i] = 1;
    int it = cg1d(n, b, x, 1e-10);
    CHECK(it <= 60);
    double err = 0;
    for (int i = 0; i < n; i++) err = fmax(err, fabs(x[i] - (i + 1) * (n - i) / 2.0));   /* exact solution */
    CHECK_DBL(err / 1275.0, 0, 1e-6);
    return CM_DONE();
}
```
- **L3–L6** The matrix is never stored: `matvec` applies the stencil, with zeros outside the domain. Real stencil codes do exactly the same ("matrix-free").
- **L9–L11** x = 0, so r = b; the first direction is the residual.
- **L13–L21** One iteration. α minimises the error along p; x and r are updated, and the new ‖r‖² is computed in the same loop (fusing loops saves a pass over memory).
- **L22–L24** The only difference from the starter. β = r_new·r_new / r·r adds just enough of the old direction to make the new direction A-conjugate to all previous ones. So CG never undoes progress made along earlier directions, and the error in the space they span is exactly zero. Steepest descent (β = 0) zigzags instead: it needs about κ·ln(1/ε)/2 iterations, here tens of thousands. CG needs at most one iteration per distinct eigencomponent of b. For b = 1, only the 50 symmetric modes appear, so CG finishes in about 50 iterations.
- The tolerance is relative. With κ ≈ 4000, a residual of 10⁻¹⁰ guarantees a relative error below about 4·10⁻⁷, which the test checks.
:::

**The scalability problem: global reductions.** Each CG iteration contains two dot products, each an `MPI_Allreduce` of one number. An allreduce costs about 2·log₂P·α (Module 17): microseconds that don't shrink as P grows. Worse, it synchronises all processes, so any noise or imbalance is paid at every iteration. With enough processes, the local work per iteration falls below the reduction latency, and CG stops scaling. Remedies:

- **Pipelined CG** (Ghysels–Vanroose): rearranges the recurrences so that a single reduction per iteration can be started with `MPI_Iallreduce` and overlapped with the matrix-vector product. It is available in PETSc as KSPPIPECG.
- **s-step / communication-avoiding CG**: computes s iterations' worth of basis vectors with one reduction (a Gram matrix), at some cost in numerical stability.
- **Fewer iterations**: a better preconditioner.

:::exercise A global norm
In a distributed solver, each process holds `n` entries of the residual vector. `global_norm(r, n, comm)` must return the Euclidean norm of the **whole** vector, identical on every process. The starter computes the local norm and adds the norms of all processes. Fix it.
```c starter
#include <math.h>
#include <mpi.h>
double global_norm(const double *r, int n, MPI_Comm comm) {
    double s = 0, g;
    for (int i = 0; i < n; i++) s += r[i] * r[i];
    s = sqrt(s);
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, comm);
    return g;
}
```
```c solution
#include <math.h>
#include <mpi.h>
double global_norm(const double *r, int n, MPI_Comm comm) {
    double s = 0, g;
    for (int i = 0; i < n; i++) s += r[i] * r[i];           /* my part of the sum of squares */
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, comm);    /* everyone gets the global sum */
    return sqrt(g);                                         /* the root comes last */
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double r[2] = {rank + 1, rank + 1};                     /* squares: 2 * (1 + 4 + 9 + 16) = 60 */
    double g = global_norm(r, 2, MPI_COMM_WORLD);
    CM_RANK(rank);
    CHECK_DBL(g, sqrt(60.0), 1e-12);
    double z[1] = {0};
    CHECK_DBL(global_norm(z, rank == 0 ? 1 : 0, MPI_COMM_WORLD), 0, 0);   /* empty parts are fine */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5** Sums of squares can be added across processes; norms can't (‖a‖ + ‖b‖ ≠ √(‖a‖² + ‖b‖²)). The starter returned the sum of the processes' norms: 14.1 instead of 7.75 in the test. A convergence test based on it would stop too late, or, with a different mistake, too early, and the error would depend on the number of processes, a classic symptom.
- **L6** `MPI_Allreduce`, not `MPI_Reduce`: every process needs the norm, because all of them must take the same decision to stop iterating. If only rank 0 knew the norm, the others would keep iterating, and the program would deadlock in the next halo exchange.
- **L7** The square root is applied once, to the global sum.
- For very long vectors, or values of very different magnitudes, a sum of squares can overflow or lose precision. LAPACK's `dnrm2` scales as it goes, and MPI codes can do the same with a user-defined reduction operator (Module 17). For residual norms in solvers, the plain sum is standard.
:::

**Preconditioning.** Solve M⁻¹A x = M⁻¹b, with M ≈ A cheap to invert. The preconditioned CG applies z = M⁻¹r each iteration. Common choices for parallel codes:

- **Jacobi** (M = diagonal of A): perfectly parallel but weak.
- **Block Jacobi with ILU or IC**: each process factors its own diagonal block incompletely. It needs no communication, and gets weaker as P grows, because the blocks get smaller.
- **Additive Schwarz**: like block Jacobi, but the blocks overlap by a few cells, which is more robust.
- **Multigrid** (geometric or algebraic) as the preconditioner: iteration counts independent of N, the method of choice for elliptic problems at scale.
- **Deflation or coarse spaces**: added to domain decomposition to restore scalability.

For nonsymmetric systems, GMRES (with restarts) and BiCGStab play CG's role. GMRES needs more reductions per iteration, one per basis vector.

## 26.6 Performance of stencil codes

A 5-point update performs about 6 flops and moves at least 16 bytes: one value read and one written, if the neighbours stay in cache. That is an arithmetic intensity of about 0.4 flop/byte, so stencils are **memory-bound** on every modern machine (roofline, Module 24). Optimisations, in order of usual importance:

1. **Contiguous inner loops and vectorisation.** The inner loop runs over the contiguous index (Module 10).
2. **Fewer passes over memory.** Fuse loops (as in the CG exercise), avoid copies (swap pointers, as in the project's Jacobi), and use temporal blocking.
3. **Layer conditions.** Keep enough rows in cache that each value is loaded from memory only once; in 3-D this may require spatial blocking.
4. **OpenMP within the node.** First-touch placement (Module 9), static schedule.
5. **Overlap halos with the interior** (Module 16) and use derived datatypes for the non-contiguous faces (Module 18).

Most production codes use a library for the solver: PETSc, hypre and Trilinos (Module 30) provide all the methods above, and have been tuned for decades.

## Review quiz

:::quiz single
How does the error of the 5-point finite-difference approximation behave when the grid spacing h is halved?
- [ ] It halves
- [x] It falls by about a factor of 4 (second-order accuracy)
- [ ] It falls by a factor of 16
- [ ] It doesn't change
> Central differences are O(h²). The project shows 2.2·10⁻⁵ at N = 64 and 5.6·10⁻⁶ at N = 128.
:::

:::quiz single
An explicit 2-D heat equation solver runs stably with Δt = 10⁻⁴. The grid spacing is halved in both directions. What is the largest stable Δt now, and how much more work does the simulation to the same end time need?
- [ ] 5·10⁻⁵; 2 times
- [ ] 5·10⁻⁵; 8 times
- [x] 2.5·10⁻⁵; 16 times (4 times the points, 4 times the steps)
- [ ] 10⁻⁴; 4 times
> Δt ∝ h². That's the reason for implicit methods.
:::

:::quiz multi
Which statements about ghost cells are true?
- [x] Ghost cells on internal boundaries are filled by halo exchanges with neighbouring processes
- [x] Dirichlet, Neumann and periodic conditions can all be implemented by filling ghost cells appropriately
- [x] A stencil of radius 2 needs ghost layers of depth at least 2
- [ ] Ghost cells must be exchanged only once at the start of the run
> They're refreshed before every sweep (or every k sweeps with deep halos).
:::

:::quiz single
Why does Gauss–Seidel in the natural order parallelise poorly, and how does red–black ordering fix it?
- [ ] It needs more memory; red–black uses less
- [x] Each update uses the value just computed for the previous point, a sequential chain; with red–black colouring, points of one colour depend only on the other colour, so each half-sweep is fully parallel
- [ ] It's numerically unstable; red–black is stable
- [ ] It needs global reductions; red–black doesn't
> Two half-sweeps, each followed by a halo exchange.
:::

:::quiz single
How does the number of Jacobi iterations for the 2-D Poisson problem grow with the number of points per dimension N (fixed tolerance)?
- [ ] O(1)
- [ ] O(log N)
- [ ] O(N)
- [x] O(N²)
> The slowest mode is damped by only 1 − O(h²) per sweep. SOR with optimal ω and CG need O(N), multigrid O(1).
:::

:::quiz multi
Which statements about multigrid are true?
- [x] Smoothers like Gauss–Seidel quickly remove high-frequency error but are slow on smooth error
- [x] Smooth error on a fine grid can be removed efficiently on coarser grids
- [x] The number of V-cycles needed is independent of the grid size, so the total work is proportional to the number of unknowns
- [ ] Coarse grids are trivially parallel because they're small
- [x] Algebraic multigrid builds its coarse levels from the matrix without needing a geometric grid
> Coarse levels have too little work per process; implementations agglomerate them onto fewer processes.
:::

:::quiz single
What communication does one iteration of (unpreconditioned) CG on a distributed grid need?
- [ ] Only one halo exchange
- [x] One halo exchange for the matrix-vector product and two global reductions (dot products)
- [ ] One all-to-all
- [ ] None: CG is embarrassingly parallel
> The reductions are global synchronisation points; they limit strong scaling.
:::

:::quiz multi
Which techniques reduce the cost of CG's global reductions at large scale?
- [x] Pipelined CG, which overlaps a single non-blocking reduction (MPI_Iallreduce) with the matrix-vector product
- [x] s-step (communication-avoiding) CG
- [x] A better preconditioner, so fewer iterations are needed
- [ ] Replacing MPI_Allreduce by MPI_Reduce followed by nothing
> Every process needs the scalars α and β, so a reduce alone is not enough.
:::

:::quiz single
Why does block Jacobi preconditioning with ILU on each process become less effective as more processes are used?
- [ ] ILU becomes unstable
- [x] The blocks get smaller, so more of the matrix's coupling is ignored, and the iteration count grows
- [ ] It needs more communication per iteration
- [ ] It can only be used with power-of-two process counts
> That's why overlap (additive Schwarz) and coarse spaces or multigrid are added.
:::

:::quiz single
What is the approximate arithmetic intensity of a 5-point stencil sweep in double precision, if neighbours come from cache?
- [ ] 10 flop/byte: compute-bound
- [x] About 0.4 flop/byte: memory-bound
- [ ] 0 flop/byte
- [ ] 100 flop/byte
> About 6 flops per 16 bytes moved. The roofline puts it far left of the ridge point.
:::

:::quiz multi
Which are reasons to use an implicit method instead of an explicit one?
- [x] The explicit stability limit would force a much smaller time step than accuracy requires
- [x] The problem is stiff (very different time scales)
- [ ] Implicit methods need no linear solver
- [ ] Implicit methods are always cheaper per step
> Each implicit step solves a linear system, but far fewer steps may be needed.
:::

:::quiz single
In the project, red–black SOR needs 210 iterations and Jacobi needs 11540 on a 64 × 64 grid. Each SOR iteration does two halo exchanges and Jacobi one. Roughly how many halo exchanges does SOR need, compared with Jacobi?
- [x] About 420 vs 11540: about 27 times fewer
- [ ] The same
- [ ] Twice as many
- [ ] 210 vs 11540
> Two exchanges per SOR iteration (one per colour).
:::

## Challenge questions

1. **Deep halos.** A 1-D explicit stencil code exchanges a halo of 1 cell with each neighbour per step. Each process owns 1000 cells, the update costs 1 ns per cell, and a message costs α = 2 µs + 8 bytes × 0.1 ns per byte. Compare the communication time per step with halo depth 1 (exchange every step) and depth 8 (exchange every 8 steps). Count both directions as concurrent, and include the redundant computation of the extra cells.

:::answer Answer
**Depth 1.** Each step sends one 8-byte message each way, concurrently: about 2 µs + 0.8 ns ≈ 2.0 µs. The computation is 1000 cells × 1 ns = 1 µs, so communication dominates: 3 µs per step.

**Depth 8.** Every 8 steps, send 8 cells each way: 2 µs + 64 × 0.1 ns ≈ 2.01 µs, which is 0.25 µs per step. In the 8 steps after an exchange, a process updates its 1000 cells plus a shrinking band of halo cells: 7 + 6 + … + 0 = 28 extra cells on each side, 56 in all. That is 56 ns of redundant work over 8 steps, about 7 ns per step. Total per step: 1 µs + 0.007 µs + 0.25 µs ≈ 1.26 µs instead of 3 µs, a 2.4 times speedup.

Deep halos pay off when latency dominates, and the deeper the halo, the more redundant work. The optimum depth balances the two.
:::

2. **Why is f = sin(πx)sin(πy) a bad test?** In a first version of this module's project, f was 2π² sin(πx)sin(πy), and CG converged in one iteration. Explain why. Why is the exact solution chosen in the project, u = x(1 − x)eˣ · y(1 − y)eʸ, a better test?

:::answer Answer
sin(πx)sin(πy), sampled on the grid, is an **eigenvector** of the discrete 5-point Laplacian: the discrete sine modes are exactly its eigenvectors. If the right-hand side is an eigenvector, the first CG step finds the exact multiple of it, so CG converges in one iteration. Jacobi and SOR would also behave untypically, because only one error mode is present.

The function x(1 − x)eˣ · y(1 − y)eʸ satisfies the boundary condition, has a known Laplacian, and contains all sine modes. So it exercises the solvers as a real problem would.

It's also not a low-degree polynomial in each direction. For example, x(1 − x)y(1 − y) would be reproduced *exactly* by the 5-point stencil (its fourth derivatives vanish), which hides discretisation errors and with them a whole class of bugs. Choosing a manufactured solution that is "generic" is a basic rule of verification: the method of manufactured solutions.
:::

3. **Scaling CG.** On a 3-D problem with 10⁹ unknowns, a CG iteration takes 0.5 s on 1000 processes, of which 2 × 20 µs is spent in the two allreduces. Estimate the time per iteration on 100 000 processes (strong scaling), assuming perfect scaling of the local work and the halo exchange, and an allreduce cost proportional to log₂P. What fraction of the time is reduction?

:::answer Answer
**Local work and halo.** On 1000 processes these take 0.5 s − 40 µs ≈ 0.49996 s. At 100 000 processes, 100 times as many, this falls to ≈ 5.0 ms.

**Allreduce.** The cost grows with log₂P: log₂(10⁵)/log₂(10³) ≈ 16.6/9.97 ≈ 1.67, so each allreduce takes about 33 µs, and two take 67 µs.

**Total.** About 5.07 ms per iteration; the reductions are 1.3 % of it. Still fine: the problem is large enough.

**The real limits** come later or elsewhere:

- At 10⁷ processes (100 unknowns each), the local work would be about 50 µs, comparable to the reductions.
- Noise and imbalance are amplified by the global synchronisation (Module 24): the slowest of 10⁵ processes sets the pace at every reduction.
- Iteration counts grow if the preconditioner weakens with P.

That's why pipelined CG and scalable (multigrid) preconditioners matter for the largest runs.
:::

## Plan your project: a parallel 2-D Poisson solver

Solve −∇²u = f on the unit square with u = 0 on the boundary, on an N × N interior grid (N = 64), distributed over the processes in blocks of rows. Use a manufactured solution, u = x(1 − x)eˣ · y(1 − y)eʸ, so that you can measure the true error. Compare three methods to a relative residual of 10⁻⁶:

1. **Jacobi**
2. **Red–black SOR** with the optimal ω = 2/(1 + sin(πh))
3. **Conjugate gradients**

Report for each:

- the iterations
- the time
- the final relative residual
- the maximum error against the exact solution

**Design decisions**

- **Storage.** Each process stores its rows plus one ghost row above and below, and the boundary columns (always 0), in one array of (nloc + 2) × (N + 2) doubles. Rows are contiguous, so a halo row is a single message: no derived datatype is needed for a 1-D row decomposition (a 2-D decomposition would need `MPI_Type_vector` for the columns, Module 18).
- **Halo exchange.** Two `MPI_Sendrecv` calls, with `MPI_PROC_NULL` for the missing neighbours of the first and last process. The physical boundary then needs no special case: its ghost row simply stays 0.
- **Red–black colouring.** It must be based on the **global** row index, so that the colouring is consistent across process boundaries.
- **Convergence tests.** A residual norm costs a halo exchange, a sweep and two allreduces. Jacobi and SOR therefore check it only every 10 iterations. CG gets its residual norm for free from the recurrence.
- **Matrix-free.** A is never stored: `apply_A` applies the stencil.

**Milestones**

1. Grid setup, the exact solution, and the residual norm. Check that the residual of the exact solution is small but not zero: it is the discretisation error.
2. Jacobi. Check that the error approaches the discretisation error.
3. Red–black SOR. Verify that the results don't depend on the number of processes.
4. CG.
5. Double N and observe how the iterations and the error change.

**Extensions**

- Switch to a 2-D process grid with `MPI_Cart_create` and column datatypes.
- Add a Jacobi-preconditioned CG, and then a simple two-grid or multigrid preconditioner.
- Overlap the halo exchange with the interior update.
- Replace the dot products by a pipelined variant with `MPI_Iallreduce`.
- Add OpenMP to the sweeps.
- Time each phase (computation, halo exchange, reductions) separately, as in Module 22.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define N 64                    /* interior points per dimension */
#define TOL 1e-6                /* stop when ||f - A u|| / ||f|| < TOL */
#define MAXIT 40000

static int rank, size, nloc, row0, up, down;   /* I own global rows row0+1 .. row0+nloc */
static double h, *f;
#define IX(i, j) ((i) * (N + 2) + (j))        /* local row 0..nloc+1 (0 and nloc+1 are halos), column 0..N+1 */
#define LEN ((nloc + 2) * (N + 2))

static void halo(double *u) {                  /* exchange one row with each neighbour */
    MPI_Sendrecv(&u[IX(1, 0)], N + 2, MPI_DOUBLE, up, 0, &u[IX(nloc + 1, 0)], N + 2, MPI_DOUBLE, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&u[IX(nloc, 0)], N + 2, MPI_DOUBLE, down, 1, &u[IX(0, 0)], N + 2, MPI_DOUBLE, up, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}
static double dot(const double *a, const double *b) {   /* global dot product over the interior */
    double s = 0, g;
    for (int i = 1; i <= nloc; i++)
        for (int j = 1; j <= N; j++) s += a[IX(i, j)] * b[IX(i, j)];
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return g;
}
static void apply_A(const double *u, double *q) {   /* q = A u (5-point -Laplacian); u's halos must be current */
    for (int i = 1; i <= nloc; i++)
        for (int j = 1; j <= N; j++)
            q[IX(i, j)] = (4 * u[IX(i, j)] - u[IX(i - 1, j)] - u[IX(i + 1, j)]
                           - u[IX(i, j - 1)] - u[IX(i, j + 1)]) / (h * h);
}
static double rel_residual(double *u, double *r) {  /* ||f - A u|| / ||f|| */
    halo(u);
    apply_A(u, r);
    for (int i = 1; i <= nloc; i++)
        for (int j = 1; j <= N; j++) r[IX(i, j)] = f[IX(i, j)] - r[IX(i, j)];
    return sqrt(dot(r, r) / dot(f, f));
}

static int jacobi(double *u, double *r) {
    double *a = u, *b = calloc(LEN, sizeof(double));   /* halos and boundary columns stay 0 in b */
    int it;
    for (it = 1; it <= MAXIT; it++) {
        halo(a);
        for (int i = 1; i <= nloc; i++)
            for (int j = 1; j <= N; j++)
                b[IX(i, j)] = 0.25 * (h * h * f[IX(i, j)] + a[IX(i - 1, j)] + a[IX(i + 1, j)]
                                      + a[IX(i, j - 1)] + a[IX(i, j + 1)]);
        double *t = a; a = b; b = t;                       /* a: the newest iterate */
        if (it % 10 == 0 && rel_residual(a, r) < TOL) break;
    }
    if (a != u) { memcpy(u, a, LEN * sizeof(double)); b = a; }   /* result back into u */
    free(b);
    return it;
}

static int rbsor(double *u, double *r, double omega) {  /* red-black successive over-relaxation */
    int it;
    for (it = 1; it <= MAXIT; it++) {
        for (int colour = 0; colour < 2; colour++) {
            halo(u);                                        /* neighbours of this colour: the other colour */
            for (int i = 1; i <= nloc; i++)
                for (int j = 1 + (row0 + i + 1 + colour) % 2; j <= N; j += 2) {   /* (global row + j) % 2 == colour */
                    double gs = 0.25 * (h * h * f[IX(i, j)] + u[IX(i - 1, j)] + u[IX(i + 1, j)]
                                        + u[IX(i, j - 1)] + u[IX(i, j + 1)]);
                    u[IX(i, j)] += omega * (gs - u[IX(i, j)]);
                }
        }
        if (it % 10 == 0 && rel_residual(u, r) < TOL) break;
    }
    return it;
}

static int cg(double *x, double *r) {           /* conjugate gradients from x = 0 */
    double *p = calloc(LEN, sizeof(double)), *q = calloc(LEN, sizeof(double));
    memcpy(r, f, LEN * sizeof(double));         /* r = f - A*0 */
    memcpy(p, r, LEN * sizeof(double));
    double rr = dot(r, r), ff = rr;
    int it;
    for (it = 1; it <= MAXIT; it++) {
        halo(p);
        apply_A(p, q);
        double alpha = rr / dot(p, q);
        for (int k = 0; k < LEN; k++) { x[k] += alpha * p[k]; r[k] -= alpha * q[k]; }
        double rr_new = dot(r, r);
        if (sqrt(rr_new / ff) < TOL) break;
        double beta = rr_new / rr;
        rr = rr_new;
        for (int k = 0; k < LEN; k++) p[k] = r[k] + beta * p[k];
    }
    free(p); free(q);
    return it;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    nloc = N / size + (rank < N % size);                       /* block distribution of the rows */
    row0 = rank * (N / size) + (rank < N % size ? rank : N % size);
    up = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    down = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    h = 1.0 / (N + 1);
    f = calloc(LEN, sizeof(double));
    double *exact = calloc(LEN, sizeof(double)), *u = malloc(LEN * sizeof(double)), *r = calloc(LEN, sizeof(double));
    for (int i = 1; i <= nloc; i++)
        for (int j = 1; j <= N; j++) {
            double x = (row0 + i) * h, y = j * h;
            double gx = (x - x * x) * exp(x), gy = (y - y * y) * exp(y);          /* g(t) = t(1-t)e^t */
            double gxx = -(3 * x + x * x) * exp(x), gyy = -(3 * y + y * y) * exp(y);  /* g''(t) */
            exact[IX(i, j)] = gx * gy;                                           /* u = g(x) g(y) */
            f[IX(i, j)] = -(gxx * gy + gx * gyy);                                /* f = -Laplacian u */
        }
    const char *name[3] = {"Jacobi", "red-black SOR", "CG"};
    double omega = 2 / (1 + sin(M_PI * h));                    /* the optimal SOR parameter */
    if (rank == 0)
        printf("Poisson -lap u = f on %d x %d interior points, %d processes, tolerance %.0e\n"
               "optimal SOR omega = %.4f\n\n%-14s %10s %10s %14s %12s\n", N, N, size, TOL, omega,
               "method", "iterations", "time s", "rel. residual", "max error");
    for (int m = 0; m < 3; m++) {
        memset(u, 0, LEN * sizeof(double));
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        int it = m == 0 ? jacobi(u, r) : m == 1 ? rbsor(u, r, omega) : cg(u, r);
        double t = MPI_Wtime() - t0, tmax;
        MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        double res = rel_residual(u, r), err = 0, gerr;
        for (int i = 1; i <= nloc; i++)
            for (int j = 1; j <= N; j++) err = fmax(err, fabs(u[IX(i, j)] - exact[IX(i, j)]));
        MPI_Reduce(&err, &gerr, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) printf("%-14s %10d %10.3f %14.1e %12.3e\n", name[m], it, tmax, res, gerr);
    }
    free(f); free(exact); free(u); free(r);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L8–L10** Problem size, the tolerance on the relative residual ‖f − Au‖/‖f‖, and a safety limit on the iterations.
- **L12–L15** Global state for brevity: this process owns `nloc` rows starting after global row `row0`, and its neighbours are `up` and `down`. `IX` indexes the local array of (nloc + 2) × (N + 2) values: row 0 and row nloc + 1 are the ghost rows, and columns 0 and N + 1 are the physical boundary (always 0).
- **L17–L22** The halo exchange. First, every process sends its first row up and receives its lower ghost row from below. Then it sends its last row down and receives its upper ghost row from above. With `MPI_PROC_NULL` at the ends, the ghost rows at the physical boundary are left alone (0). Each row is contiguous, so it is one message of N + 2 doubles.
- **L23–L29** A global dot product: a local sum over the owned points, then one `MPI_Allreduce`, so every process gets the same value (this module's exercise).
- **L30–L35** The matrix-free operator: q = Au for the 5-point stencil. The caller must have refreshed the ghost rows.
- **L36–L42** The relative residual: one halo exchange, one stencil application, and two dot products. That's why Jacobi and SOR compute it only every 10 iterations. (‖f‖ could be computed once, of course.)
- **L44–L59** Jacobi with two buffers. `b` is computed entirely from `a`, then the pointers are swapped: no copying. At the end, the newest iterate may be in either buffer. If it's in the allocated one, it is copied into `u`, and the buffer that is no longer needed is freed.
- **L61–L76** Red–black SOR, in place. For each colour: refresh the halos (the neighbours of this colour's points have the other colour, and they have just changed), then update this colour's points. The start column `1 + (row0 + i + 1 + colour) % 2` selects the points where (global row + column) % 2 == colour. Using the global row makes the colouring consistent across process boundaries. **L68–L70**: compute the Gauss–Seidel value and over-relax towards it by ω.
- **L78–L97** CG, as in this module's pseudocode. **L80–L82**: x = 0, so r = f and p = r. **L85–L87**: the matrix-vector product needs p's halos; α needs one reduction. **L88**: x and r are updated over the whole local array; the ghost entries of x pick up harmless values, which are overwritten by the next halo exchange before use. **L89–L90**: the second reduction gives the new residual norm, which serves as the convergence test, so CG's test costs nothing extra. **L91–L93**: the new search direction.
- **L103–L106** Block distribution of the N rows (the remainder-aware formula of Module 14), and the neighbours, with `MPI_PROC_NULL` at the ends.
- **L110–L117** The manufactured solution u = g(x)g(y) with g(t) = t(1 − t)eᵗ, which vanishes on the boundary, and its exact right-hand side f = −(g″(x)g(y) + g(x)g″(y)), where g″(t) = −(3t + t²)eᵗ.
- **L119** The optimal SOR parameter for the model problem: 1.9078 for N = 64.
- **L124–L136** For each method, start from u = 0, synchronise, time the solve (the slowest process's time), then recompute the residual independently of the solver, and the maximum error against the exact solution (an `MPI_Reduce` with `MPI_MAX`).

**Output on the course runner**

```text
Poisson -lap u = f on 64 x 64 interior points, 4 processes, tolerance 1e-06
optimal SOR omega = 1.9078

method         iterations     time s  rel. residual    max error
Jacobi              11540      0.929        9.9e-07    2.226e-05
red-black SOR         210      0.019        9.1e-07    2.202e-05
CG                    158      0.017        9.3e-07    2.202e-05
```

**Reading the results.**

- **Iterations (deterministic, the same with any number of processes and any MPI library).** Jacobi needs 11540 sweeps. The estimate 2·ln(10⁶)/(π²h²) ≈ 11800 is close. Optimal red–black SOR needs 210 iterations, and CG needs 158. Because Jacobi's count grows as O(N²) and the others' as O(N), the gap widens with N. At N = 128, SOR needs 430 iterations and CG 319 (both doubled), while Jacobi would need about 46000: four times as many. In my run it hit the 40000 limit before reaching the tolerance.
- **Error.** All three solutions differ from the exact solution by 2.2·10⁻⁵. That is the **discretisation error** of the 5-point stencil, not a solver error: solving the discrete system more accurately can't reduce it. At N = 128 the error falls to 5.6·10⁻⁶, a factor of 3.9 for half the spacing: second order, as predicted. Jacobi's slightly larger error (2.226 vs 2.202·10⁻⁵) shows that its remaining algebraic error is still visible at this tolerance, because its residual decreases slowly and hides a larger error. A tolerance should always be chosen well below the discretisation error.
- **Process count.** The iteration counts and errors don't depend on the number of processes. The red–black colouring uses global indices, so it is identical for 1, 2 or 4 processes. Jacobi and CG are mathematically independent of the decomposition, and only the rounding of the dot products differs.
- **Times on the course runner.** The runner shares 2 cores among 4 processes. There, a Jacobi sweep took 80 µs (0.929 s / 11540) for 1024 points per process, about 1 ns of computation per point. Nearly all the time is communication and waiting. CG was the fastest here, at 0.017 s; SOR took 0.019 s.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores.

    | Method | 1 process | 2 processes |
    |---|---|---|
    | Jacobi | 0.069 s | 0.086 s |
    | SOR | about 2 ms | about 2 ms |
    | CG | about 2 ms | about 2 ms |

    A 64 × 64 grid is far too small to parallelise. A Jacobi sweep of 4096 points takes about 6 µs on one core. Two processes halve that to 3 µs, but add two `MPI_Sendrecv` calls of about 1 µs each, plus an allreduce every 10 sweeps. That is the strong-scaling limit of Module 24, reached at just 2 processes. With 1000 × 1000 points per process, the same code scales well, because a sweep takes milliseconds and the halo is still only one row.

- **The lesson.** For 64 × 64 points, choosing a better algorithm gave a factor of 55 (Jacobi → CG). Adding processes gave nothing. For real problems both matter, but the algorithm comes first: an O(N²) method on 1000 processes loses to an O(N) one on 10. Multigrid, which needs O(1) iterations, would win by another large factor.
:::
