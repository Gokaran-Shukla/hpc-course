---
title: "Particles, N-Body Methods and Molecular Dynamics"
part: Part V · Parallel Algorithms and Applications
focus: ★★ Important
time: 10 h
summary: Particle methods - molecular dynamics, astrophysical N-body, smoothed-particle hydrodynamics, particle-in-cell - and how they are parallelised. Time integration with velocity Verlet and why symplectic integrators conserve energy; all-pairs forces and their parallel algorithms (replicated data with allgather, the systolic ring, force decomposition); short-range forces with cutoffs, cell lists and Verlet neighbour lists with a skin; periodic boundaries and the minimum-image convention; spatial domain decomposition with ghost (halo) particles, particle migration and Newton's third law across processes (half-shell, eighth-shell, midpoint and neutral-territory methods); long-range forces with Ewald summation, particle-mesh Ewald (PME, using distributed FFTs), Barnes-Hut trees and the fast multipole method; load balancing for clustered particles; GPUs and the production codes (LAMMPS, GROMACS, NAMD, OpenMM, HOOMD, GADGET, ChaNGa). Project - a parallel gravitational N-body code comparing the allgather and ring algorithms and checking energy conservation.
---

Particle methods follow many bodies that interact through forces: atoms in molecular dynamics (MD), stars and dark-matter particles in cosmology, fluid parcels in smoothed-particle hydrodynamics, charged particles in plasma simulations. Their parallelisation combines ideas from the previous modules: domain decomposition and halos (Modules 15, 26), dynamic load balancing (25), FFTs (28) and trees. MD codes like GROMACS, LAMMPS and NAMD are among the most heavily used and best optimised programs on supercomputers.

## 29.1 Time integration

Newton's equations m·a = F(x) are integrated with a fixed time step. The standard is **velocity Verlet** (equivalently leapfrog):

```text
v ← v + (Δt/2)·a          half kick
x ← x + Δt·v              drift
a ← F(x)/m                new forces: the expensive part
v ← v + (Δt/2)·a          half kick
```

It is second-order accurate, needs only one force evaluation per step, is time-reversible and **symplectic**: it exactly conserves a "shadow" energy close to the true one, so the energy error stays bounded and oscillates instead of drifting over millions of steps. Non-symplectic methods such as forward Euler, or even higher-order Runge–Kutta, make energy drift systematically. Energy conservation is therefore a sensitive test of an MD code's correctness: a bug in the forces, in a halo exchange or in a migration usually shows up as energy drift.

:::exercise Velocity Verlet
`vv_step(x, v, a, dt, force)` advances one particle of unit mass by one velocity Verlet step: half kick, drift, new acceleration `force(x)`, half kick. `*a` holds the acceleration at the current position on entry and must hold the new one on exit. The starter uses forward Euler, whose energy grows steadily. Fix it.
```c starter
void vv_step(double *x, double *v, double *a, double dt, double (*force)(double)) {
    *x += dt * *v;
    *v += dt * *a;
    *a = force(*x);
}
```
```c solution
void vv_step(double *x, double *v, double *a, double dt, double (*force)(double)) {
    *v += 0.5 * dt * *a;        /* half kick with the old force */
    *x += dt * *v;              /* drift with the mid-step velocity */
    *a = force(*x);             /* force at the new position */
    *v += 0.5 * dt * *a;        /* half kick with the new force */
}
```
```c tests
#include <math.h>
static double spring(double x) { return -x; }
int main(void) {
    double x = 1, v = 0, a = spring(x), dt = 0.01;
    for (int s = 0; s < 10000; s++) vv_step(&x, &v, &a, dt, spring);   /* 100 time units, ~16 periods */
    double e = 0.5 * v * v + 0.5 * x * x;
    CHECK_DBL(e, 0.5, 2e-5);                         /* energy stays within dt^2/8 of 0.5 */
    CHECK_DBL(x, cos(100.0), 2e-3);                  /* and the phase is still right */
    return CM_DONE();
}
```
- **L2–L5** The four lines of the algorithm. The force is evaluated once per step; it's reused as the old force of the next step, which is why `*a` is carried between calls.
- For the harmonic oscillator, the energy oscillates within about dt²/8 of its true value forever. The starter (forward Euler with x first, then v with the old acceleration) multiplies the energy by about (1 + dt²) every step: after 10⁴ steps it has grown by e¹ ≈ 2.7. In a molecular simulation, such a drift heats the system until it explodes.
- In a parallel code, the positions update between the two kicks is where halo exchanges and migration happen: the force evaluation needs up-to-date positions of neighbouring particles.
:::

## 29.2 All-pairs forces

Gravity and electrostatics act between all pairs: N(N − 1)/2 interactions, O(N²). For up to some 10⁵ bodies, or when every pair matters (e.g. accurate few-body astrophysics, with special hardware like GRAPE in the past or GPUs now), direct summation is used. Parallel algorithms for P processes, each owning N/P bodies:

- **Replicated data**: every process gathers all positions (`MPI_Allgather`) and computes the forces on its own bodies. Simple; memory O(N) per process; communication N words per process per step.
- **Systolic ring**: the blocks of positions travel around a ring of processes (`MPI_Sendrecv_replace` to the right neighbour, from the left one); after P − 1 shifts, every process has seen every block. Same communication volume, but memory O(N/P), and each shift can overlap with the computation on the current block (with nonblocking calls and two buffers). This module's project implements both.
- **Force decomposition**: arrange processes in a √P × √P grid; process (i, j) computes the interactions between block i and block j, and the forces are reduced along rows. Communication falls to O(N/√P) per process, like SUMMA (Module 27).
- **Newton's third law** (F_ji = −F_ij) halves the arithmetic, but the reaction forces must be sent back to the owners; in the ring algorithm, carry the accumulated forces along with the positions for half the ring.

The arithmetic intensity is high (about 20 flops per pair, the positions reused N times), so all-pairs codes reach a large fraction of peak, especially on GPUs, where each thread block loads a tile of positions into shared memory (the classic GPU Gems N-body example).

## 29.3 Short-range forces: cutoffs, cell lists and neighbour lists

Most MD force fields have short-range terms (van der Waals/Lennard-Jones, the real-space part of electrostatics) that are truncated at a cutoff r_c, typically 1–1.5 nm, so each atom interacts with roughly a hundred neighbours: the work is O(N), if we can find the neighbours without checking all pairs.

- **Cell lists**: divide the box into cells of side ≥ r_c and bin the particles by cell (a counting sort, as for CSR in Module 27). A particle's neighbours lie in its own cell and the 26 adjacent cells (in 3-D).
- **Verlet neighbour lists**: for each particle, list all particles within r_c + skin, built from cell lists. Reuse the list for many steps, as long as no particle can have entered the cutoff sphere unseen: rebuild when the largest displacement since the last build exceeds **skin/2** (two particles moving towards each other each by up to skin/2 close a gap of the full skin). Typical skins of 0.1–0.3 nm let a list last 10–20 steps.
- **Periodic boundaries**: the simulation box is replicated in all directions; a particle near one face interacts with images of particles near the opposite face. With box length L and r_c < L/2, the **minimum-image convention** uses, for each pair, the nearest image: wrap each component of the separation into [−L/2, L/2).

:::exercise The minimum image
`min_image(dx, L)` must return the separation component dx mapped to the nearest periodic image, in [−L/2, L/2]. dx can be any multiple of L away (e.g. after particles have crossed the box several times without being wrapped). The starter only handles dx slightly above L/2. Fix it.
```c starter
#include <math.h>
double min_image(double dx, double L) {
    if (dx > L / 2) dx -= L;
    return dx;
}
```
```c solution
#include <math.h>
double min_image(double dx, double L) {
    return dx - L * nearbyint(dx / L);      /* subtract the nearest whole number of box lengths */
}
```
```c tests
int main(void) {
    CHECK_DBL(min_image(0.3, 10), 0.3, 1e-15);
    CHECK_DBL(min_image(9.0, 10), -1.0, 1e-15);       /* the image on the other side is closer */
    CHECK_DBL(min_image(-9.0, 10), 1.0, 1e-15);
    CHECK_DBL(min_image(23.0, 10), 3.0, 1e-14);       /* several boxes away */
    CHECK_DBL(min_image(-36.5, 10), 3.5, 1e-14);
    return CM_DONE();
}
```
- **L3** dx/L rounded to the nearest integer is the number of whole boxes between the particle and its nearest image; subtracting that many box lengths leaves a value in [−L/2, L/2] (ties at exactly ±L/2 are rare and either image is correct). `nearbyint` rounds to nearest without raising floating-point exceptions; `round` (ties away from zero) works too.
- The starter missed negative separations and separations of more than one box: in the test it returns 23 and −36.5, so those pairs would be treated as far apart and their force dropped.
- Production codes avoid the division by multiplying by a precomputed 1/L, and for triclinic boxes apply the same idea in fractional coordinates.
:::

:::exercise When to rebuild the neighbour list
A Verlet list built with cutoff r_c + skin stays valid while no pair can have come closer than r_c without being in the list. `need_rebuild(disp, n, skin)` gets the displacements (`disp[3*i]`, `disp[3*i+1]`, `disp[3*i+2]`) of all n particles since the last build and must return 1 if the list must be rebuilt now. The starter rebuilds only when some particle has moved more than the whole skin. Fix it.
```c starter
#include <math.h>
int need_rebuild(const double *disp, int n, double skin) {
    double maxd2 = 0;
    for (int i = 0; i < n; i++) {
        double d2 = disp[3 * i] * disp[3 * i] + disp[3 * i + 1] * disp[3 * i + 1] + disp[3 * i + 2] * disp[3 * i + 2];
        if (d2 > maxd2) maxd2 = d2;
    }
    return sqrt(maxd2) > skin;
}
```
```c solution
#include <math.h>
int need_rebuild(const double *disp, int n, double skin) {
    double maxd2 = 0;
    for (int i = 0; i < n; i++) {
        double d2 = disp[3 * i] * disp[3 * i] + disp[3 * i + 1] * disp[3 * i + 1] + disp[3 * i + 2] * disp[3 * i + 2];
        if (d2 > maxd2) maxd2 = d2;
    }
    return 2 * sqrt(maxd2) > skin;          /* two particles may each have moved maxd towards each other */
}
```
```c tests
int main(void) {
    double d[6] = {0.04, 0, 0, 0, 0, 0};
    CHECK_INT(need_rebuild(d, 2, 0.1), 0);           /* 0.04 < skin/2 = 0.05: still safe */
    d[0] = 0.06;
    CHECK_INT(need_rebuild(d, 2, 0.1), 1);           /* 0.06 > 0.05: a pair could have closed 0.12 > skin */
    double e[6] = {0, 0.03, 0.04, 0, 0, 0};          /* |d| = 0.05: exactly at the limit, still safe */
    CHECK_INT(need_rebuild(e, 2, 0.1), 0);
    return CM_DONE();
}
```
- **L4–L7** The largest displacement since the list was built (squared, to avoid n square roots).
- **L8** A pair that was just outside r_c + skin can come within r_c only if the two particles approach each other by more than the skin. Each moved at most `maxd`, so the gap closed by at most 2·maxd. The starter's criterion allows 2·skin, so pairs can enter the cutoff unseen: their forces are missing, which shows up as energy drift. A tighter (and common) variant uses the sum of the two largest displacements instead of twice the largest.
- In parallel, the decision must be global: compute the local maximum and combine with `MPI_Allreduce(…, MPI_MAX, …)`, so all processes rebuild in the same step (rebuilding also triggers migration and new halos).
:::

## 29.4 Spatial domain decomposition

For short-range forces with many particles, the box is divided into P subdomains (a 3-D Cartesian process grid, Module 19); each process owns the particles in its subdomain. Every step it needs the positions of particles within r_c (+ skin) of its boundary that are owned by neighbours: **ghost particles**, exchanged like a halo but with variable counts. A standard trick ("staged" exchange, as in LAMMPS) exchanges in x first, then y including the ghosts just received, then z: 6 messages instead of 26, and corners come along automatically.

**Migration**: particles that have moved out of a subdomain are sent to the neighbour that now owns them. With neighbour lists, migration and ghost lists are redone only at list rebuilds; in between, only ghost *positions* are exchanged (the same particles, in the same order), and after the force computation, forces on ghosts are sent back to their owners if Newton's third law was applied across the boundary ("reverse communication").

:::exercise Migrate particles to the neighbours
Positions on a periodic line of length L are distributed over P processes: process r owns [lo, hi) = [r·L/P, (r + 1)·L/P). After a time step, some of its particles have moved out of its interval, but never by more than one interval width. `migrate(x, n, lo, hi, L, comm)` must send each leaving particle to the left or right neighbour (periodically), wrapping positions that crossed 0 or L back into [0, L), keep the others, append the received particles to `x` (whose capacity is large enough) and return the new count. The starter only removes the leavers. Fix it.
```c starter
#include <stdlib.h>
#include <mpi.h>
int migrate(double *x, int n, double lo, double hi, double L, MPI_Comm comm) {
    (void)L; (void)comm;
    int keep = 0;
    for (int i = 0; i < n; i++)
        if (x[i] >= lo && x[i] < hi) x[keep++] = x[i];
    return keep;
}
```
```c solution
#include <stdlib.h>
#include <mpi.h>
int migrate(double *x, int n, double lo, double hi, double L, MPI_Comm comm) {
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    int left = (rank - 1 + P) % P, right = (rank + 1) % P;
    double *sl = malloc((n + 1) * sizeof(double)), *sr = malloc((n + 1) * sizeof(double));
    int nl = 0, nr = 0, keep = 0;
    for (int i = 0; i < n; i++) {
        if (x[i] < lo) sl[nl++] = x[i] < 0 ? x[i] + L : x[i];          /* left, wrapping across 0 */
        else if (x[i] >= hi) sr[nr++] = x[i] >= L ? x[i] - L : x[i];   /* right, wrapping across L */
        else x[keep++] = x[i];
    }
    int fl, fr;                                         /* how many arrive from left / right */
    MPI_Sendrecv(&nl, 1, MPI_INT, left, 0, &fr, 1, MPI_INT, right, 0, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&nr, 1, MPI_INT, right, 1, &fl, 1, MPI_INT, left, 1, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sl, nl, MPI_DOUBLE, left, 2, x + keep, fr, MPI_DOUBLE, right, 2, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sr, nr, MPI_DOUBLE, right, 3, x + keep + fr, fl, MPI_DOUBLE, left, 3, comm, MPI_STATUS_IGNORE);
    free(sl); free(sr);
    return keep + fr + fl;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double x[8] = {rank + 0.5, rank - 0.2, rank + 1.3, rank + 0.9};   /* one leaves left, one right */
    int n = migrate(x, 4, rank, rank + 1, 4.0, MPI_COMM_WORLD);
    CM_RANK(rank);
    CHECK_INT(n, 4);                                   /* 2 kept + 1 from each neighbour */
    double s = 0;
    int inside = 1;
    for (int i = 0; i < n; i++) { s += x[i]; if (x[i] < rank || x[i] >= rank + 1) inside = 0; }
    CHECK(inside);
    CHECK_DBL(s, 4.0 * rank + 2.5, 1e-12);            /* r+0.5, r+0.9, r+0.8 (from the right), r+0.3 (from the left) */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L7** Periodic neighbours: process 0's left neighbour is P − 1.
- **L10–L14** Sort the particles into three groups: going left, going right, staying (compacted in place). The direction is decided **before** wrapping: a particle of process 0 at −0.2 must go left to process P − 1 and arrive as L − 0.2; deciding after wrapping would send it right.
- **L15–L17** Exchange the counts: what I send left arrives at my left neighbour as "from the right", so each `MPI_Sendrecv` sends in one direction and receives from the other. Different tags keep the two directions apart when left and right are the same process (P = 2) or myself (P = 1).
- **L18–L19** Exchange the particles, receiving directly behind the kept ones: first those from the right, then those from the left.
- The starter lost every particle that crossed a boundary: in the test, each process keeps only 2 of 4. In a real code, each particle carries its velocity, force, type, charge and ID; pack them into one buffer or use a derived datatype for the particle struct (Module 18). Checking the global particle count (an `MPI_Allreduce`) every few hundred steps is a cheap safety net.
:::

**Who computes a pair across a boundary?** If both processes compute the interaction between particles on either side, each uses the full neighbour shell and no forces have to be sent back ("full shell", redundant arithmetic). With **half-shell** methods, only one process computes each such pair (e.g. the owner of the particle with the lower coordinate), halving the arithmetic but requiring reverse communication of forces. **Eighth-shell** (GROMACS) and **midpoint** / **neutral-territory** methods (Shaw's Anton, NAMD) assign each interaction to the process owning a region near the pair's midpoint, reducing the import volume further at large P.

## 29.5 Long-range forces

Electrostatics (1/r) can't be truncated without serious artefacts. The standard methods:

- **Ewald summation** splits the Coulomb sum into a short-range real-space part (screened by erfc, cut off like Lennard-Jones) and a smooth long-range part summed in reciprocal (Fourier) space: O(N^{3/2}) when balanced.
- **Particle-mesh Ewald (PME)** and P3M compute the reciprocal part on a grid: spread the charges onto a mesh, solve Poisson's equation with a 3-D FFT, interpolate the forces back: O(N log N). In parallel, the distributed 3-D FFT (Module 28) with its all-to-all transposes limits scaling, so GROMACS dedicates a separate group of "PME ranks" to the FFTs (functional decomposition, Module 25), overlapping them with the real-space work.
- **Tree codes (Barnes–Hut)**: build an octree over the particles; for a distant cell (size s, distance d with s/d < θ), use its total mass at its centre of mass (or a multipole expansion) instead of the individual particles: O(N log N). Parallel tree codes distribute particles by a space-filling curve (Module 25) and fetch remote tree nodes on demand (locally essential trees, or RMA as in Module 20).
- **Fast multipole method (FMM)**: interactions between distant cells via multipole-to-local translations: O(N), with controllable accuracy; good scalability because communication is limited to tree neighbours (exaFMM, ScalFMM, PVFMM).
- **Particle-in-cell (PIC)**, for plasmas: particles deposit charge and current on a grid, fields are solved on the grid (FFT or a stencil-based Maxwell solver), and particles are pushed by interpolated fields: particles and grid each need their own decomposition and load balancing.

## 29.6 Load balance, GPUs and the production codes

Particles cluster (liquids and vapour, proteins in water, galaxies), so equal subdomain volumes don't mean equal work. MD codes adjust the subdomain boundaries dynamically (GROMACS's dynamic load balancing shifts the cell boundaries by measured force times; LAMMPS's `balance` and `fix balance` use recursive bisection), and cosmology codes partition along space-filling curves weighted by work (Module 25).

**GPUs** now do most MD work: GROMACS, NAMD, OpenMM, AMBER's pmemd.cuda, HOOMD-blue and LAMMPS's KOKKOS and GPU packages compute nonbonded forces, PME and often integration on the GPU, using cluster-pair neighbour lists that map well onto warps. Many simulations run on one or a few GPUs; strong scaling across many GPUs is limited by communication latency per step (a step may take only 1 ms).

**The codes**: GROMACS (biomolecular, extremely optimised), NAMD (Charm++-based, very large systems), LAMMPS (materials, very general, many potentials), OpenMM (GPU-first, Python API), AMBER, CHARMM, HOOMD-blue, CP2K and Quantum ESPRESSO (ab initio MD), GADGET, AREPO, ChaNGa and SWIFT (cosmology), WarpX and PIConGPU (PIC). Unless the physics is new, use one of them.

## Review quiz

:::quiz single
Why is velocity Verlet the standard integrator for molecular dynamics?
- [ ] It's fourth-order accurate
- [x] It's symplectic and time-reversible: the energy error stays bounded over very long runs, with only one force evaluation per step
- [ ] It needs no force evaluations
- [ ] It allows arbitrarily large time steps
> Higher-order non-symplectic methods drift; Verlet's error oscillates.
:::

:::quiz single
In the systolic ring algorithm for all-pairs forces, how much memory does each process need for positions, and how many communication steps are there per force evaluation?
- [ ] O(N) memory, 1 step
- [x] O(N/P) memory (its own block plus one visiting block), P − 1 shift steps
- [ ] O(N²/P) memory, log P steps
- [ ] O(1) memory, N steps
> Replicated data (allgather) needs O(N) memory per process.
:::

:::quiz multi
Which statements about cell lists and Verlet neighbour lists are true?
- [x] Cells of side at least r_c guarantee that all neighbours lie in the 27 surrounding cells (3-D)
- [x] A Verlet list includes pairs within r_c + skin and can be reused for several steps
- [x] The list must be rebuilt when the largest displacement since the last build exceeds skin/2
- [ ] Neighbour lists make the force computation O(N²)
> They make it O(N) for a fixed density and cutoff.
:::

:::quiz single
With periodic boundaries in a box of length 10 and r_c = 3, two particles are at x = 0.5 and x = 9.8. What separation does the minimum-image convention use?
- [ ] 9.3
- [x] 0.7 (through the periodic boundary)
- [ ] 10.3
- [ ] They don't interact
> 9.3 − 10·round(0.93) = −0.7: distance 0.7, within the cutoff.
:::

:::quiz multi
In a spatial domain decomposition MD code, what happens around each process boundary?
- [x] Ghost (halo) particles within the cutoff of the boundary are imported from neighbours
- [x] Particles that leave the subdomain migrate to the neighbour owning their new position
- [x] With Newton's third law across boundaries, forces on ghosts are sent back to their owners
- [ ] All particles are broadcast to all processes every step
> A staged exchange (x, then y, then z) handles edges and corners with 6 messages.
:::

:::quiz single
Why do MD codes use PME (or P3M) instead of cutting off electrostatic forces?
- [ ] Coulomb forces are always negligible beyond 1 nm
- [x] The 1/r interaction decays too slowly; truncation causes serious artefacts, while PME handles the long-range part accurately on a grid with FFTs in O(N log N)
- [ ] PME avoids communication
- [ ] PME is O(N²) but more accurate
> The real-space part is still cut off; only the smooth long-range part goes through the FFT.
:::

:::quiz single
What limits the scalability of PME on many processes, and how does GROMACS address it?
- [ ] Memory; it compresses the grid
- [x] The distributed 3-D FFT's all-to-all transposes; GROMACS runs PME on a separate subset of ranks, overlapping it with the real-space work
- [ ] The integrator; it uses Runge–Kutta
- [ ] Neighbour lists; it disables them
> Fewer ranks in the all-to-all means fewer, larger messages.
:::

:::quiz multi
Which methods compute long-range gravitational or electrostatic forces in less than O(N²)?
- [x] Barnes–Hut tree codes, O(N log N)
- [x] The fast multipole method, O(N)
- [x] Particle-mesh methods (PME, P3M), O(N log N)
- [ ] Cell lists with a cutoff
> Cell lists are for short-range forces only.
:::

:::quiz single
In a Barnes–Hut tree code, when is a cell's multipole approximation used instead of its individual particles?
- [ ] Always
- [x] When the cell is far enough away relative to its size: s/d < θ, the opening angle
- [ ] When the cell contains only one particle
- [ ] When the cell is in the same process
> Smaller θ: more accurate and more expensive.
:::

:::quiz single
A simulation of a liquid in contact with its vapour is decomposed into equal slabs. What problem arises and what is the remedy?
- [ ] None
- [x] Slabs in the dense liquid have many more particles and interactions than those in the vapour; boundaries must be adjusted by measured work (dynamic load balancing)
- [ ] The vapour slabs need more memory
- [ ] The time step must be reduced
> Equal volumes don't mean equal work when density varies.
:::

:::quiz multi
Which checks are useful for detecting bugs in a parallel particle code?
- [x] Conservation of total energy (with a symplectic integrator) and momentum
- [x] Conservation of the global particle count after migration
- [x] Identical results (up to rounding) for different numbers of processes
- [ ] Faster run times
> Forces missing at boundaries typically show up as energy drift.
:::

:::quiz single
Halving the time step of velocity Verlet reduces the energy error of a run over a fixed time by about what factor?
- [ ] 2
- [x] 4 (the method is second order)
- [ ] 8
- [ ] 16
> The project shows 2.6·10⁻⁶ → 6.6·10⁻⁷.
:::

## Challenge questions

1. **Newton's third law in the ring.** In the ring algorithm, each pair is computed twice: once on each owner. Describe how to compute each pair once, with the reaction forces reaching their owners, and what it costs in communication.

:::answer Answer
Pass the visiting block around only **half** the ring (⌊P/2⌋ shifts, with care for the pair of blocks exactly opposite when P is even: compute it on one side only), carrying an array of accumulated forces with it. At each step, compute the interactions between the local block and the visiting block once, adding F_ij to the local particles and −F_ij to the visiting block's force array. After the half circuit, send the visiting block's forces back to its owner (one more message, or continue shifting back). Arithmetic halves; each message carries positions and forces (twice the data), but there are half as many shifts, so the communication volume is about the same, plus one return message. It pays when computation dominates, as it does for all-pairs forces.
:::

2. **Ghost volume.** A cubic box of side 20 nm with 800 000 atoms (100 per nm³) is decomposed over 512 processes (8 × 8 × 8), with r_c + skin = 1.2 nm. How many ghost atoms does each process import with a full-shell scheme, and how does this compare with its own atoms?

:::answer Answer
Each subdomain is 2.5 nm on a side with 2.5³ × 100 = 1562 atoms. With full shell, it imports all atoms within 1.2 nm of its faces: the volume of a cube of side 2.5 + 2·1.2 = 4.9 nm minus its own: 4.9³ − 2.5³ = 117.6 − 15.6 = 102 nm³, about 10 200 atoms: 6.5 times as many ghosts as owned atoms. At this granularity communication dominates (and the ghost-pair computations too). Remedies: fewer, larger subdomains (hybrid MPI + OpenMP or GPUs), half-shell or eighth-shell methods (importing from only half or an eighth of the surrounding region), and midpoint methods, which reduce the import region further. This is why MD strong scaling stops at roughly a few hundred atoms per core.
:::

3. **Is it a bug?** A colleague's MD code conserves energy to 10⁻⁶ on 1 process but drifts by 10⁻³ over the same run on 8 processes. List three likely causes.

:::answer Answer
(1) Missing interactions across process boundaries: the ghost region is narrower than r_c + skin, or ghosts are imported only at list rebuilds while positions of ghosts aren't updated every step. (2) The neighbour-list rebuild decision is local: one process rebuilds while others don't, or the criterion uses the full skin instead of skin/2 (this module's exercise), so some pairs enter the cutoff unseen near boundaries. (3) Migration loses or duplicates particles (check the global count), or reverse force communication (Newton's third law across boundaries) is missing or applied twice. Less likely but possible: periodic images of ghosts handled wrongly at the box edge (minimum image applied to ghost positions that were already shifted). Comparing forces from the 1-process and 8-process runs for the same configuration usually pinpoints the particles near the faulty boundary.
:::

## Plan your project: a parallel N-body code

Simulate N = 1024 bodies under softened gravity (G = 1, each of mass 1/N, softening length 0.05), starting at rest uniformly distributed in the unit ball (a "cold collapse"), for 100 velocity Verlet steps of Δt = 0.005. Distribute the bodies in blocks of N/P. Implement the force computation twice:

1. **Allgather**: gather all positions, compute the forces on my bodies.
2. **Ring**: pass blocks of positions around the processes with `MPI_Sendrecv_replace`.

Check that both give the same forces, then integrate with the ring version, printing the total energy and the rms radius every 25 steps, the relative energy change, and the interaction rate.

**Design decisions**

- Generate initial positions from the body's global index with a counter-based generator (Module 28), so the run is identical for any number of processes.
- Store positions as an array of structs `{x, y, z}`; a block of n bodies is 3n doubles, sent as `MPI_DOUBLE` (a struct of doubles has no padding).
- Softening: use 1/√(r² + ε²) for the potential and the corresponding force. With it, the self-interaction (i = j) contributes zero force and a constant potential term −1/ε per body, which is the same in every run, so it can stay in.
- The potential energy is computed in the same loop as the forces; each pair is counted from both sides, hence the factor ½.
- The energy is a global sum (`MPI_Allreduce`); it should stay constant to within a small, Δt²-dependent error.

**Milestones**: (1) initial conditions and the allgather forces, checking that the total force (momentum change) is zero; (2) the ring forces, matching to rounding; (3) the integrator and the energy check; (4) halve Δt and confirm that the energy error falls by about 4; (5) time with 1, 2 and 4 processes.

**Extensions**: overlap the ring shifts with computation (`MPI_Isend`/`MPI_Irecv` with two buffers); use Newton's third law with a half ring (challenge 1); add OpenMP to the force loop (hybrid); vectorise the inner loop with structure-of-arrays storage and `#pragma omp simd` (Module 10); replace direct summation with a Barnes–Hut tree for N = 10⁵.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define N 1024                  /* particles (P must divide N) */
#define STEPS 100
#define DT 0.005
#define EPS2 (0.05 * 0.05)      /* softening length squared */

typedef struct { double x, y, z; } vec;

static double u01(uint64_t i) {             /* counter-based uniform number in [0,1) */
    i += 0x9E3779B97F4A7C15ull;
    i = (i ^ (i >> 30)) * 0xBF58476D1CE4E5B9ull;
    i = (i ^ (i >> 27)) * 0x94D049BB133111EBull;
    return ((i ^ (i >> 31)) >> 11) * 0x1.0p-53;
}

/* forces on my n particles from the block of m particles `src`; adds the potential (each pair counted twice) */
static void accumulate(const vec *me, int n, const vec *src, int m, vec *acc, double *pot) {
    double mass = 1.0 / N;
    for (int i = 0; i < n; i++) {
        double ax = 0, ay = 0, az = 0, p = 0;
        for (int j = 0; j < m; j++) {
            double dx = src[j].x - me[i].x, dy = src[j].y - me[i].y, dz = src[j].z - me[i].z;
            double r2 = dx * dx + dy * dy + dz * dz + EPS2;    /* softened: no singularity, i == j adds 0 force */
            double rinv = 1 / sqrt(r2), rinv3 = rinv * rinv * rinv;
            ax += dx * rinv3; ay += dy * rinv3; az += dz * rinv3;
            p -= rinv;
        }
        acc[i].x += mass * ax; acc[i].y += mass * ay; acc[i].z += mass * az;
        *pot += 0.5 * mass * mass * p;
    }
}

/* (a) replicated: gather all positions, then compute */
static double forces_allgather(const vec *mine, int n, vec *acc, vec *all) {
    double pot = 0;
    MPI_Allgather(mine, 3 * n, MPI_DOUBLE, all, 3 * n, MPI_DOUBLE, MPI_COMM_WORLD);
    memset(acc, 0, n * sizeof(vec));
    accumulate(mine, n, all, N, acc, &pot);
    return pot;
}

/* (b) ring (systolic): pass blocks of positions around; memory O(N/P) */
static double forces_ring(const vec *mine, int n, vec *acc, vec *buf, int rank, int P) {
    double pot = 0;
    int left = (rank - 1 + P) % P, right = (rank + 1) % P;
    memcpy(buf, mine, n * sizeof(vec));
    memset(acc, 0, n * sizeof(vec));
    for (int s = 0; s < P; s++) {
        accumulate(mine, n, buf, n, acc, &pot);             /* interact with the visiting block */
        if (s < P - 1)                                       /* pass it on: send right, receive from left */
            MPI_Sendrecv_replace(buf, 3 * n, MPI_DOUBLE, right, 0, left, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    return pot;
}

static double energy(const vec *v, int n, double pot) {     /* total kinetic + potential energy */
    double k = 0, e[2], g[2];
    for (int i = 0; i < n; i++) k += 0.5 / N * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z);
    e[0] = k; e[1] = pot;
    MPI_Allreduce(e, g, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return g[0] + g[1];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int n = N / P, first = rank * n;
    vec *x = malloc(n * sizeof(vec)), *v = calloc(n, sizeof(vec)), *a = malloc(n * sizeof(vec)), *a2 = malloc(n * sizeof(vec));
    vec *all = malloc(N * sizeof(vec)), *buf = malloc(n * sizeof(vec));
    for (int i = 0; i < n; i++) {                            /* uniform in the unit ball, at rest */
        uint64_t g = 4 * (uint64_t)(first + i);
        double r = cbrt(u01(g)), ct = 2 * u01(g + 1) - 1, ph = 2 * M_PI * u01(g + 2), st = sqrt(1 - ct * ct);
        x[i] = (vec){r * st * cos(ph), r * st * sin(ph), r * ct};
    }

    /* 1. both algorithms must give the same forces */
    double t0 = MPI_Wtime();
    double p1 = forces_allgather(x, n, a, all);
    double t1 = MPI_Wtime();
    double p2 = forces_ring(x, n, a2, buf, rank, P);
    double t2 = MPI_Wtime();
    double d = 0, amax = 0, gd, ga, tg, tr, ta[2] = {t1 - t0, t2 - t1}, tm[2];
    for (int i = 0; i < n; i++) {
        d = fmax(d, fabs(a[i].x - a2[i].x) + fabs(a[i].y - a2[i].y) + fabs(a[i].z - a2[i].z));
        amax = fmax(amax, fabs(a[i].x) + fabs(a[i].y) + fabs(a[i].z));
    }
    MPI_Allreduce(&d, &gd, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&amax, &ga, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(ta, tm, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    tg = tm[0]; tr = tm[1];
    double e0 = energy(v, n, p1);
    if (rank == 0) {
        printf("%d bodies, %d processes, %d interactions per force evaluation\n", N, P, N * N);
        printf("one force evaluation: allgather %.4f s, ring %.4f s\n", tg, tr);
        printf("largest force difference between the algorithms: %.1e (relative %.1e)\n\n", gd, gd / ga);
    }

    /* 2. velocity Verlet with the ring algorithm; watch the total energy */
    MPI_Barrier(MPI_COMM_WORLD);
    double ts = MPI_Wtime(), pot = p2, rms0 = 0, g0;
    for (int i = 0; i < n; i++) rms0 += x[i].x * x[i].x + x[i].y * x[i].y + x[i].z * x[i].z;
    MPI_Allreduce(&rms0, &g0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) printf("%6s %8s %14s %14s\n", "step", "time", "energy", "rms radius");
    if (rank == 0) printf("%6d %8.3f %14.8f %14.6f\n", 0, 0.0, e0, sqrt(g0 / N));
    for (int s = 1; s <= STEPS; s++) {
        for (int i = 0; i < n; i++) {                        /* half kick, drift */
            v[i].x += 0.5 * DT * a2[i].x; v[i].y += 0.5 * DT * a2[i].y; v[i].z += 0.5 * DT * a2[i].z;
            x[i].x += DT * v[i].x; x[i].y += DT * v[i].y; x[i].z += DT * v[i].z;
        }
        pot = forces_ring(x, n, a2, buf, rank, P);           /* new forces */
        for (int i = 0; i < n; i++) {                        /* second half kick */
            v[i].x += 0.5 * DT * a2[i].x; v[i].y += 0.5 * DT * a2[i].y; v[i].z += 0.5 * DT * a2[i].z;
        }
        double e = energy(v, n, pot);
        if (s % 25 == 0) {
            double rr = 0, gr;
            for (int i = 0; i < n; i++) rr += x[i].x * x[i].x + x[i].y * x[i].y + x[i].z * x[i].z;
            MPI_Allreduce(&rr, &gr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if (rank == 0) printf("%6d %8.3f %14.8f %14.6f\n", s, s * DT, e, sqrt(gr / N));
        }
        if (s == STEPS && rank == 0) printf("\nrelative energy change %.1e\n", fabs(e - e0) / fabs(e0));
    }
    double tsim = MPI_Wtime() - ts, tmax;
    MPI_Allreduce(&tsim, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) printf("%d steps in %.3f s: %.2f million interactions per second\n", STEPS, tmax,
                          (double)N * N * STEPS / tmax / 1e6);
    free(x); free(v); free(a); free(a2); free(all); free(buf);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L9–L14** Problem size, steps, time step and softening. A body's position is a struct of three doubles.
- **L16–L21** A counter-based uniform random number in [0, 1): splitmix64 of the counter, with the top 53 bits scaled by 2⁻⁵³.
- **L24–L38** The interaction kernel. For each of my bodies, sum the softened accelerations from a block of `m` source bodies: aᵢ = Σⱼ mⱼ (xⱼ − xᵢ) / (r² + ε²)^{3/2}. The potential −mᵢmⱼ/√(r² + ε²) is accumulated with the factor ½ because every pair appears twice in total. The self-term (j = i) has dx = 0, so it adds no force, only the constant −1/ε to the potential. The three accumulators stay in registers; the mass is applied once per body.
- **L41–L47** Replicated data: one `MPI_Allgather` of 3n doubles per process gives everyone all N positions, then my bodies interact with all of them.
- **L50–L61** The ring:
    - Start with my own block in the travelling buffer.
    - For P steps, interact with the visiting block, then pass it to the right and receive the next one from the left.
    - `MPI_Sendrecv_replace` sends and receives in the same buffer, which MPI handles safely, so only one block-sized buffer is needed.
    - After P − 1 shifts every block has visited every process. The last shift would only bring back my own block, so it is skipped.
- **L63–L69** The total energy: kinetic (each body has mass 1/N) plus potential, both summed over all processes in one `MPI_Allreduce` of two values.
- **L76–L83** Block distribution, and initial positions uniform in the unit ball: radius ∛u (uniform in volume), cos θ uniform in [−1, 1], φ uniform in [0, 2π). Each body uses the four counters 4i … 4i + 3, so its position depends only on its global index i.
- **L86–L105** Compute the forces both ways, time each, and compare:
    - The largest difference is relative to the largest force.
    - Both algorithms add the same terms in a different order (the ring starts with its own block), so they may differ in the last bits.
    - The energy at the start is all potential (the bodies are at rest).
- **L108–L113** Start timing the simulation, and print the initial rms radius.
- **L114–L131** Velocity Verlet:
    - **L115–L118**: half kick and drift.
    - **L119**: new forces with the ring algorithm.
    - **L120–L122**: second half kick.
    - **L123–L130**: the energy is computed every step, which is cheap compared with the forces. The rms radius is printed every 25 steps, and the relative energy change at the end.
- **L132–L135** The time of the slowest process, and the interaction rate, N² per step.

**Output on the course runner**

```text
1024 bodies, 4 processes, 1048576 interactions per force evaluation
one force evaluation: allgather 0.0172 s, ring 0.0201 s
largest force difference between the algorithms: 2.9e-15 (relative 1.5e-15)

  step     time         energy     rms radius
     0    0.000    -0.60563360       0.773099
    25    0.125    -0.60563354       0.767144
    50    0.250    -0.60563332       0.749104
    75    0.375    -0.60563287       0.718422
   100    0.500    -0.60563200       0.674069

relative energy change 2.6e-06
100 steps in 1.875 s: 55.94 million interactions per second
```

**Reading the results.**

- **The two algorithms agree.** Their forces differ by at most 1.5·10⁻¹⁵ relative to the largest force. That is rounding from adding the same terms in a different order: the ring starts with each process's own block. With one process, the difference is exactly 0.
- **Physics.** The cold sphere starts to collapse under its own gravity: the rms radius shrinks from 0.773 to 0.674 in 0.5 time units, and potential energy turns into kinetic energy. The total energy stays constant to 2.6·10⁻⁶, and the error grows as the system contracts and the bodies speed up. Halving the time step (Δt = 0.0025, 200 steps) reduces the change to 6.6·10⁻⁷, a factor of 3.9. That is the second-order behaviour of velocity Verlet, and a useful test: if the energy error does *not* fall like Δt², the forces are inconsistent with the potential (a bug).
- **Reproducibility.** The energies and radii are identical with 1, 2 or 4 processes, and with Open MPI, to all printed digits. The initial conditions depend only on global indices.
- **Times on the course runner.** One force evaluation took 17–20 ms on the runner, and 100 steps took 1.9 s: 56 million interactions per second. With 4 processes on 2 shared cores, the ring's 3 shifts per evaluation also cost a context switch each.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores, three times each:

    | Processes | Time for 100 steps | Interactions per second |
    |---|---|---|
    | 1 | 0.36–0.47 s | 220–290 million |
    | 2 | 0.19–0.34 s | 310–550 million |

    The force loop is compute-bound, about 20 flops per pair, so it scales almost perfectly once the machine is quiet. One evaluation is 1M interactions in a few ms, while the ring moves only a few KB per shift (6–12 KB).

- **Room for improvement.** About 300 million interactions per second per core is far from the hardware limit. A structure-of-arrays layout with `#pragma omp simd` and single-precision reciprocal square roots, the standard tricks, reaches several billion per core. Newton's third law (challenge 1) halves the arithmetic again. On a GPU, the same N² algorithm runs at hundreds of billions of interactions per second.
:::
