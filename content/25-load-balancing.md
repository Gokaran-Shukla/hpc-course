---
title: "Domain Decomposition and Load Balancing"
part: Part IV · Hybrid Programming and Performance at Scale
focus: ★★★ Core
time: 10 h
summary: How to divide work and data among processes so that everyone is equally busy and communication is small. Data versus functional decomposition; block, cyclic and block-cyclic distributions and when each is right; surface-to-volume and the choice of 1-D, 2-D or 3-D decompositions; sources of imbalance (heterogeneous cost, adaptivity, moving particles, heterogeneous hardware) and how to measure it (max/mean, POP load balance); static partitioning - weighted 1-D partitioning with prefix sums, recursive coordinate bisection, space-filling curves (Morton and Hilbert), graph and hypergraph partitioning (METIS, ParMETIS, Scotch, KaHIP, Zoltan); dynamic load balancing - master-worker and self-scheduling, work stealing, diffusion, periodic repartitioning with data migration and its cost-benefit decision, over-decomposition and task-based runtimes (Charm++, HPX, StarPU); load balancing on heterogeneous nodes. Project - a 1-D simulation with a moving hot spot, comparing a static partition with periodic weighted repartitioning and data migration by MPI_Alltoallv.
---

A parallel program runs as fast as its slowest process. Earlier modules divided work evenly by **count** (rows, points, cells), which is right when every unit costs the same. Real applications rarely oblige: the cost per cell varies with the physics (chemistry where a flame burns, refinement where a shock is, particles where matter clusters), it changes as the simulation evolves, and the hardware itself may differ (CPU and GPU parts of a node). This module is about dividing work so that it's **balanced** while keeping communication **small**, and about re-dividing it when it drifts.

## 25.1 Decomposition basics

**Data (domain) decomposition**: each process owns part of the data and performs the work on it ("owner computes"). The standard for simulations. **Functional decomposition**: different processes perform different tasks (a solver and an I/O server, the components of a coupled model); usually combined with data decomposition inside each component.

**Distributions of an index range of n items over P processes:**

| Distribution | Item i belongs to | Pros | Cons |
|---|---|---|---|
| block | ⌊i·P/n⌋ (or the remainder-aware formula of Module 14) | contiguous: few neighbours, good locality | imbalance if cost varies with i |
| cyclic | i mod P | balances smoothly varying cost | every neighbour pair lies on different processes: terrible for stencils |
| block-cyclic(b) | ⌊i/b⌋ mod P | compromise; standard for dense linear algebra (ScaLAPACK) | more complex indexing |

**Dimensionality.** For a d-dimensional grid of N^d points, a 1-D decomposition (slabs) gives each process 2 neighbours and a halo of 2·N^(d−1) points regardless of P; a 2-D or 3-D decomposition gives more neighbours but halos that shrink as P grows (∝ N^(d−1)/P^((d−1)/d) for blocks). Communication per process falls with the **surface-to-volume ratio**; cubes (squares) are best. The domain decomposition widget shows the numbers.

:::widget halo
:::

## 25.2 Measuring imbalance

With per-process work (or time) Wᵢ:

- **imbalance factor** λ = max Wᵢ / mean Wᵢ (1 is perfect; 1.25 means the slowest process has 25 % more than average, and the others wait that long);
- POP's **load balance** = mean/max = 1/λ (Module 24);
- the time lost per step is max − mean, summed over all processes: P·(max − mean).

Measure work, not just time, when possible (counts of cells, particles, iterations): times include waiting and noise, work counts don't. But time is what matters in the end; when costs per item are unknown, measure the time per item and use it as the weight for the next partitioning.

## 25.3 Static partitioning

When the cost of each item is known (or can be estimated) before the run, partition once with **weights**.

**Weighted 1-D partitioning.** Items in a fixed order with weights wᵢ: compute the prefix sums and cut where they cross k·W/P for k = 1 … P − 1. O(n), optimal up to one item per cut, and the basis of most more sophisticated methods (which first order the items in 1-D, then cut).

:::exercise Cut a weighted list into equal parts
`partition(w, n, P, b)` must fill `b[0..P]` so that part p owns items `[b[p], b[p+1])`, consecutive, with total weights as equal as possible: each cut `b[p]` (0 < p < P) is placed at the boundary between items whose prefix sum (the total weight of all items before it) is closest to the target p·W/P, W being the total weight (on a tie, the earlier boundary). `b[0] = 0`, `b[P] = n`. The starter splits by **count**. Fix it.
```c starter
#include <math.h>
void partition(const double *w, int n, int P, int *b) {
    (void)w;
    for (int p = 0; p <= P; p++) b[p] = (int)((long)p * n / P);
}
```
```c solution
#include <math.h>
void partition(const double *w, int n, int P, int *b) {
    double total = 0;
    for (int i = 0; i < n; i++) total += w[i];
    double acc = 0;                                   /* weight of items [0, j) */
    int j = 0;
    b[0] = 0;
    for (int p = 1; p < P; p++) {
        double target = total * p / P;
        while (j < n && fabs(acc + w[j] - target) < fabs(acc - target)) {
            acc += w[j];                              /* moving the cut right gets closer */
            j++;
        }
        b[p] = j;                                     /* part p starts at item j */
    }
    b[P] = n;
}
```
```c tests
int main(void) {
    double w[8] = {1, 1, 1, 1, 1, 1, 6, 4};            /* total 16: targets 4, 8, 12 */
    int b[5];
    partition(w, 8, 4, b);
    CHECK_INT(b[0], 0); CHECK_INT(b[1], 4); CHECK_INT(b[2], 6); CHECK_INT(b[3], 7); CHECK_INT(b[4], 8);
    double u[6] = {1, 1, 1, 1, 1, 1};                  /* equal weights: same as by count */
    int c[4];
    partition(u, 6, 3, c);
    CHECK_INT(c[1], 2); CHECK_INT(c[2], 4); CHECK_INT(c[3], 6);
    return CM_DONE();
}
```
- **L3–L4** The total weight W.
- **L5–L7** `acc` is the prefix sum at the current boundary `j`, i.e. the weight of everything left of a cut placed there.
- **L8–L15** For each target p·W/P, move the boundary to the right as long as that brings the prefix sum strictly closer to the target. Because prefix sums only grow, the distance first falls and then rises, so stopping at the first non-improvement finds the closest boundary. The boundary never moves left, so the parts are consecutive and the whole method is a single O(n + P) sweep.
- **L16** Close the list.
- In the first test the count-based starter gives parts [0,2), [2,4), [4,6), [6,8) with weights 2, 2, 2, 10: the slowest part has 2.5 times the ideal 4. The weighted cuts 4, 6, 7 give weights 4, 2, 6, 4: a maximum of 6, which is the best possible here because the single item of weight 6 can't be divided.
:::

**Multidimensional data: order first, then cut.** For points in 2-D or 3-D (particles, mesh cells), a 1-D cut of an arbitrary order would produce scattered, poorly shaped parts. Two classic approaches:

- **Recursive coordinate bisection (RCB)**: split the set at the (weighted) median of the coordinate along the longest dimension of its bounding box; recurse on both halves until there are P parts (for P not a power of two, split in proportion, e.g. 3:2 for 5 parts). Parts are boxes: compact, simple to describe, cheap to compute and to update incrementally.
- **Space-filling curves (SFC)**: map each point to its position along a curve that visits every cell of a 2^k × 2^k (× 2^k) grid, such that points close on the curve are close in space; sort by that key and cut the sorted list with weighted 1-D partitioning. The **Morton (Z-order)** curve's key is simply the bits of the coordinates **interleaved**; the **Hilbert** curve has better locality (no long jumps) at a slightly higher cost. SFC partitioning is very fast, easy to parallelise (a parallel sort), and incremental: when weights change, only the cuts move. It's used in many particle and adaptive-mesh codes (e.g. p4est, many N-body codes).

:::exercise A Morton (Z-order) key
`morton2(x, y)` takes two 16-bit coordinates and returns the 32-bit Morton key in which bit k of `x` goes to bit 2k and bit k of `y` to bit 2k + 1. The starter puts the bits in the wrong places. Fix it.
```c starter
#include <stdint.h>
uint32_t morton2(uint16_t x, uint16_t y) {
    uint32_t key = 0;
    for (int k = 0; k < 16; k++) {
        key |= (uint32_t)((x >> k) & 1) << k;
        key |= (uint32_t)((y >> k) & 1) << (k + 16);
    }
    return key;
}
```
```c solution
#include <stdint.h>
uint32_t morton2(uint16_t x, uint16_t y) {
    uint32_t key = 0;
    for (int k = 0; k < 16; k++) {
        key |= (uint32_t)((x >> k) & 1) << (2 * k);        /* x bits on even positions */
        key |= (uint32_t)((y >> k) & 1) << (2 * k + 1);    /* y bits on odd positions  */
    }
    return key;
}
```
```c tests
int main(void) {
    CHECK(morton2(0, 0) == 0);
    CHECK(morton2(1, 0) == 1);
    CHECK(morton2(0, 1) == 2);
    CHECK(morton2(1, 1) == 3);
    CHECK(morton2(2, 0) == 4);                         /* the Z pattern: (0,0) (1,0) (0,1) (1,1) (2,0) ... */
    CHECK(morton2(3, 5) == 39);                        /* x = 011, y = 101 -> 100111 */
    CHECK(morton2(65535, 65535) == 0xFFFFFFFFu);
    return CM_DONE();
}
```
- **L5–L6** Interleaving puts bit k of x at position 2k and bit k of y at 2k + 1, so the key compares both coordinates at every level of resolution at once: the highest pair of bits says which quadrant of the whole domain a point is in, the next pair which quadrant of that quadrant, and so on. Sorting by this key visits the quadrants recursively in a Z pattern. The starter concatenated the coordinates (y in the high half, x in the low): sorting by that key orders points row by row, which cuts the domain into long thin strips instead of compact blocks.
- Fast implementations use bit tricks ("magic numbers" to spread bits: `x = (x | x << 8) & 0x00FF00FF; …`) or the BMI2 instruction `pdep`; the loop is clearer.
:::

:::exercise Split at the median, not the middle
One step of recursive coordinate bisection: `rcb_cut(x, n)` receives the coordinates of `n` points (n even, all distinct) along the dimension being split and must return a cut value such that exactly half of the points lie below it: the midpoint between the two middle values of the sorted coordinates. The array must not be modified. The starter cuts at the centre of the bounding box, which is fine for uniformly spread points but not for clustered ones. Fix it.
```c starter
#include <stdlib.h>
#include <string.h>
double rcb_cut(const double *x, int n) {
    double lo = x[0], hi = x[0];
    for (int i = 1; i < n; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
    return (lo + hi) / 2;
}
```
```c solution
#include <stdlib.h>
#include <string.h>
static int cmp(const void *a, const void *b) {
    double u = *(const double *)a, v = *(const double *)b;
    return (u > v) - (u < v);
}
double rcb_cut(const double *x, int n) {
    double *s = malloc(n * sizeof(double));
    memcpy(s, x, n * sizeof(double));             /* don't reorder the caller's points */
    qsort(s, n, sizeof(double), cmp);
    double cut = (s[n / 2 - 1] + s[n / 2]) / 2;   /* between the two middle values */
    free(s);
    return cut;
}
```
```c tests
int main(void) {
    double x[8] = {0.1, 0.9, 0.2, 0.15, 0.3, 10.0, 0.25, 0.05};   /* clustered near 0, one far point */
    double cut = rcb_cut(x, 8);
    int below = 0;
    for (int i = 0; i < 8; i++) below += x[i] < cut;
    CHECK_INT(below, 4);
    CHECK_DBL(cut, 0.2250, 1e-12);
    CHECK_DBL(x[5], 10.0, 0);                                     /* input unchanged */
    double u[4] = {4, 1, 3, 2};
    CHECK_DBL(rcb_cut(u, 4), 2.5, 1e-12);
    return CM_DONE();
}
```
- **L3–L6** A comparison function for `qsort`; `(u > v) - (u < v)` gives −1, 0 or 1 without the overflow or rounding problems of returning `u - v` converted to int.
- **L8–L10** Sort a private copy: the caller's array holds point coordinates in their storage order, which other arrays (masses, IDs) may mirror.
- **L11** With n even, half of the sorted values are at indices 0 … n/2 − 1, so any cut strictly between `s[n/2 − 1]` and `s[n/2]` splits them evenly; the midpoint is the conventional choice. In the test, the starter cut at (0.05 + 10)/2 ≈ 5.03, leaving 7 points on one side and 1 on the other: the bounding box is dominated by a single outlier. The median gives 4 and 4.
- Sorting costs O(n log n); production RCB uses a selection algorithm (quickselect, `std::nth_element`, O(n)), and in parallel a distributed median search (bisection on the cut value with an `MPI_Allreduce` of counts per trial), with weights in place of counts.
:::

**Graph partitioning.** For unstructured meshes and sparse matrices, the natural model is a **graph**: vertices = cells or rows (weighted by cost), edges = data dependencies (weighted by communication volume). Partition the vertices into P parts of nearly equal weight while **minimising the edge cut** (the communication). This is NP-hard, but multilevel heuristics work extremely well: coarsen the graph by merging vertices, partition the small graph, then project back while refining (Kernighan–Lin/Fiduccia–Mattheyses). Libraries: **METIS** (serial), **ParMETIS** (parallel), **Scotch/PT-Scotch**, **KaHIP**, and **Zoltan**/Zoltan2 (a toolkit with geometric, graph and hypergraph methods). Hypergraph models (PaToH, Zoltan) capture communication volume exactly for some problems (e.g. sparse matrix-vector products) where graph edge cuts only approximate it. Graph partitioners give better cuts than geometric methods, at a higher cost and with less incremental behaviour.

## 25.4 Dynamic load balancing

When the cost distribution changes during the run, the partition must change too.

**Self-scheduling (master–worker, work queues).** Workers request work items from a central source: a master process (two-sided) or a shared counter (`MPI_Fetch_and_op`, Module 20's project). Automatically balanced, at the cost of one request per work item (use chunks; guided self-scheduling shrinks the chunk size as work runs out); the master/counter can become a bottleneck at large scale. Natural for independent tasks (parameter sweeps, Monte Carlo, ray tracing, Mandelbrot).

**Work stealing.** Each process has its own queue; an idle process **steals** work from a randomly chosen victim. No central bottleneck, provably efficient (Cilk, TBB and OpenMP task runtimes use it within a node; distributed versions use RMA or active messages).

**Diffusion.** Overloaded processes pass work to underloaded neighbours, iteratively, like heat diffusing; only local communication, converges over several steps; suited to slowly changing loads.

**Periodic repartitioning with migration** (the common choice for simulations): every k steps (or when imbalance exceeds a threshold), measure costs, compute a new partition (often from the old one: SFC cuts or incremental graph repartitioning), and **migrate** data to new owners (with `MPI_Alltoallv`, or the neighbourhood variants). The decision is a cost–benefit trade-off:

  repartition if (T_max − T_mean) × (steps until the next opportunity) > T_repartition + T_migration

Repartitioning too often wastes time moving data; too rarely lets imbalance accumulate. Predicting the cost at the **middle** of the next period (rather than using the current costs) helps when the load moves steadily, as in this module's project.

:::exercise Is rebalancing worth it?
`worth_rebalancing(tmax, tmean, steps, cost)` must return 1 when the time saved by perfect balance over the next `steps` steps (each step currently lasts `tmax`, and would last `tmean` if balanced) exceeds the one-off `cost` of repartitioning and migrating, and 0 otherwise. The starter compares a single step's saving with the cost. Fix it.
```c starter
int worth_rebalancing(double tmax, double tmean, int steps, double cost) {
    (void)steps;
    return (tmax - tmean) > cost;
}
```
```c solution
int worth_rebalancing(double tmax, double tmean, int steps, double cost) {
    double saving = (tmax - tmean) * steps;    /* time won back until the next decision */
    return saving > cost;
}
```
```c tests
int main(void) {
    CHECK_INT(worth_rebalancing(1.2, 1.0, 50, 3.0), 1);    /* saves 10 s, costs 3 s */
    CHECK_INT(worth_rebalancing(1.2, 1.0, 10, 3.0), 0);    /* saves 2 s, costs 3 s */
    CHECK_INT(worth_rebalancing(1.0, 1.0, 1000, 0.1), 0);  /* already balanced */
    return CM_DONE();
}
```
- **L2** Each step lasts as long as the slowest process; with perfect balance it would last the mean time. Over the `steps` steps until the next opportunity to rebalance, the total saving is (max − mean) × steps, assuming the imbalance would otherwise persist. The starter compared one step's saving (0.2 s) with the cost (3 s) and never rebalanced, even when 50 steps of imbalance were at stake.
- **L3** Rebalance only if it pays. Real codes add a safety margin (the imbalance may not persist, the new partition isn't perfect) and measure `cost` from previous rebalancing steps.
:::

**Over-decomposition and task-based runtimes.** Create many more work units than processes (e.g. 8–64 "chares" per core in **Charm++**, tasks in **HPX**, **StarPU**, **PaRSEC**, **Legion**, OpenMP tasks within a node) and let a runtime map them to processors and **migrate** them when loads change, measuring their costs automatically. Communication is expressed between work units, not processes. This makes load balancing (and overlap of communication with computation) largely automatic, at the price of a different programming model. Many of the largest adaptive codes (NAMD, ChaNGa, Enzo-E) use it.

**Heterogeneous nodes.** When CPUs and GPUs both compute, give each a share proportional to its measured speed (weights per process), or let the GPU take the bulk and the CPU handle irregular parts; on GPU-only codes, one process per GPU with equal parts is the norm.

## Review quiz

:::quiz single
Which distribution is best for a 2-D stencil computation with uniform cost per point?
- [x] Blocks in 2-D (one rectangle per process)
- [ ] Cyclic over points
- [ ] Random assignment of points
- [ ] Block-cyclic with block size 1
> Uniform cost needs no balancing trick; compact blocks minimise the halo.
:::

:::quiz single
Per-process work is 10, 12, 8, 30 units. What is the imbalance factor max/mean, and how much time is wasted per step relative to perfect balance?
- [ ] 3.75; none
- [x] 2.0; the step takes 30 instead of 15 units, so half of all processes' time is waiting
- [ ] 1.5; one third
- [ ] 30; 25 units
> mean = 15, max = 30. Total time available 4 × 30 = 120, used 60.
:::

:::quiz multi
Which statements about space-filling-curve partitioning are true?
- [x] Points are sorted by their position along the curve and the sorted list is cut into parts of equal weight
- [x] Nearby points on the curve are close in space, so parts are reasonably compact
- [x] Changing weights only move the cuts, which makes repartitioning cheap and incremental
- [ ] It minimises the communication volume exactly
- [ ] It only works for uniform grids of 2^k cells
> SFC gives good but not optimal parts; graph partitioners usually give smaller cuts. Coordinates are discretised onto a 2^k grid only to compute keys.
:::

:::quiz single
What do graph partitioners like METIS optimise?
- [ ] The number of processes
- [x] Equal vertex weight per part (balance) while minimising the total weight of cut edges (communication)
- [ ] The diameter of each part
- [ ] The number of neighbours of process 0
> Balance constraint plus edge-cut objective, solved with multilevel heuristics.
:::

:::quiz multi
Which are dynamic load-balancing strategies?
- [x] Self-scheduling from a shared counter
- [x] Work stealing
- [x] Periodic repartitioning with data migration
- [x] Over-decomposition with a migrating runtime (Charm++)
- [ ] A fixed block distribution computed at start-up
> The last one is static.
:::

:::quiz single
A simulation's load imbalance costs 0.05 s per step (max − mean). Repartitioning and migrating costs 2 s. Imbalance persists for about 100 steps. Should it rebalance?
- [x] Yes: it saves about 5 s for a cost of 2 s
- [ ] No: 0.05 s < 2 s
- [ ] Only if P is a power of two
- [ ] It depends on the network only
> Compare the saving over the period with the one-off cost.
:::

:::quiz single
Why can a cyclic distribution be a poor choice even when it balances the load perfectly?
- [ ] It doesn't work with MPI
- [x] Neighbouring items land on different processes, so stencil-type computations need to communicate almost everything
- [ ] It's slower to compute the owner
- [ ] It needs more memory
> Balance and locality conflict; block-cyclic and SFC/graph methods look for a compromise.
:::

:::quiz multi
What is true about over-decomposition (many work units per core)?
- [x] It lets a runtime balance load by moving work units between processors
- [x] It enables overlap: while one unit waits for data, another can compute
- [ ] It has no overhead
- [x] Charm++, HPX and similar runtimes are built on it
> More, smaller units mean more scheduling and communication overhead; the grain size must be tuned.
:::

:::quiz single
In recursive coordinate bisection, where is each set split?
- [ ] At the centre of its bounding box
- [x] At the (weighted) median coordinate along one dimension, usually the longest
- [ ] At a random point
- [ ] At the mean coordinate of the points
> The median (by weight) gives equal halves; the bounding-box centre or the mean don't when points are clustered.
:::

:::quiz single
A memory-bound code runs on nodes with one CPU socket and one GPU; the GPU part is 5 times faster. How should the work be split between a CPU process and a GPU process?
- [ ] Equally
- [x] About 1/6 to the CPU and 5/6 to the GPU, then adjusted by measured times
- [ ] All to the GPU, always
- [ ] All to the CPU
> Weights proportional to measured speed; whether the CPU share is worth the extra complexity depends on the code.
:::

## Challenge questions

1. **RCB by hand.** Eight points with unit weight: (1,1), (2,8), (3,3), (4,7), (6,2), (7,9), (8,4), (9,6). Partition them into 4 parts with RCB (split the longer dimension of the bounding box at the median; ties: x first). Give the parts.

:::answer Answer
Bounding box: x from 1 to 9 (length 8), y from 1 to 9 (length 8): equal, so split x first. Sorted by x: 1, 2, 3, 4 | 6, 7, 8, 9: the median splits {(1,1), (2,8), (3,3), (4,7)} and {(6,2), (7,9), (8,4), (9,6)}. Left half: box x 1–4 (3), y 1–8 (7): split y; sorted y: 1, 3 | 7, 8 → {(1,1), (3,3)} and {(4,7), (2,8)}. Right half: box x 6–9 (3), y 2–9 (7): split y; sorted y: 2, 4 | 6, 9 → {(6,2), (8,4)} and {(9,6), (7,9)}. Four parts of two points each, compact boxes: lower-left, upper-left, lower-right, upper-right.
:::

2. **Imbalance and Amdahl.** In a code where 90 % of the time is in a perfectly parallel loop and the per-process work of that loop has λ = 1.3 (max/mean), what is the speedup on 64 processes compared with λ = 1?

:::answer Answer
With serial fraction 0.1: time on P processes = 0.1 + 0.9·λ/P (the parallel phase lasts as long as the most loaded process). λ = 1: 0.1 + 0.9/64 = 0.1141 → speedup 8.77. λ = 1.3: 0.1 + 1.17/64 = 0.1183 → speedup 8.45. Here the serial fraction dominates, so the imbalance costs only 4 %. Without the serial part (s = 0), the speedup would drop from 64 to 64/1.3 ≈ 49: imbalance matters most when the code is otherwise scalable, which is precisely when it becomes the limit.
:::

3. **Why predict the weights?** In this module's project, the partition is computed from the weights expected in the **middle** of the next 10-step period rather than from the current weights. Why does that help, and what would you do if the load didn't move predictably?

:::answer Answer
The hot spot moves 15 cells per step, i.e. 150 cells per period, comparable to its width (about 400 cells for most of its weight). A partition based on the current position is exactly right only at the first step of the period and increasingly wrong afterwards; one based on the middle of the period is never off by more than half a period's movement, which roughly halves the average error. Without a predictable motion: measure the actual cost of each cell during the last period (timers or counters) and use the **average** over that period as weights, rebalance more often if the migration cost allows, or use a self-scheduling/over-decomposition scheme that adapts continuously. Many codes also apply hysteresis: rebalance only when λ exceeds a threshold (e.g. 1.1), to avoid paying for small gains.
:::

## Plan your project: dynamic repartitioning of a 1-D domain

Simulate a 1-D domain of 4096 cells for 200 steps, distributed over the processes in contiguous blocks. The cost of a cell is w(c, step) = 1 + 20·exp(−((c − centre)/200)²), where the centre of the hot spot moves from cell 500 to cell 3500 during the run. Updating a cell costs work proportional to its weight. Compare:

1. **Static**: equal numbers of cells per process, never changed.
2. **Dynamic**: every 10 steps, compute a new **weighted** 1-D partition (prefix sums) from the weights expected in the middle of the next period, and **migrate** the cells to their new owners with one `MPI_Alltoallv`.

For each version report the average imbalance factor max/mean (in work units, so the result is deterministic), the "parallel work" (the sum over steps of the busiest process's work, which is what the run time is proportional to on dedicated cores) compared with the ideal, the number of cells sent, the wall time, and a checksum of the final cell values (which must agree).

**Design decisions**

- Every process can compute all weights itself (they're given by a formula); in a real code they would be measured per cell and gathered (an `MPI_Allgatherv` of per-cell costs, or of per-process totals with a model).
- Partition boundaries `b[0..P]` describe ownership; each process stores its cells at their **global** index in a full-length array, which makes migration simple (a real code would store only its part plus an offset).
- For the migration, each process intersects its old range with every process's new range (what it sends) and its new range with every old range (what it receives): counts and displacements for `MPI_Alltoallv`.
- The cell values must not depend on which process computed them, so the results can be compared exactly (up to the order of the final sum).

**Milestones**: (1) the weight function and the static version with imbalance statistics; (2) the weighted partition function (this module's exercise); (3) the migration; (4) compare static and dynamic for 2 and 4 processes; (5) try rebalancing every 5 and every 40 steps and see the trade-off.

**Extensions**: measure the actual time per cell instead of using the formula; add halo exchanges between neighbouring cells (a stencil) and include their cost; implement the cost–benefit test (this module's exercise) to decide when to rebalance; try a diffusion scheme where each process only exchanges cells with its two neighbours.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define NC 4096            /* cells */
#define STEPS 200
#define EVERY 10           /* rebalance period (steps) */

/* cost of cell c at a given step: 1 everywhere, plus a "hot spot" that moves across the domain */
static double weight(int c, int step) {
    double centre = 500 + 3000.0 * step / STEPS, d = (c - centre) / 200;
    return 1 + 20 * exp(-d * d);
}
/* the work on one cell: about weight * 100 floating-point updates; the cell's value just
   accumulates its weight, so the final values don't depend on who computed them */
double sink;
static double work(double v, double w) {
    double x = v;
    int n = (int)(w * 100);
    for (int k = 0; k < n; k++) x = x * 0.999 + 0.001;
    sink += x;
    return v + w;
}
/* boundaries[0..P]: part p owns cells [b[p], b[p+1]); each cut at the boundary whose prefix
   weight is closest to p/P of the total (the weighted partition of this module's exercise) */
static void partition(const double *w, int n, int P, int *b) {
    double total = 0;
    for (int c = 0; c < n; c++) total += w[c];
    double acc = 0;
    int j = 0;
    b[0] = 0;
    for (int p = 1; p < P; p++) {
        double target = total * p / P;
        while (j < n && fabs(acc + w[j] - target) < fabs(acc - target)) acc += w[j++];
        b[p] = j;
    }
    b[P] = n;
}

static double run(int dynamic, int rank, int size, double *checksum, double *imb_avg, double *simtime,
                  long *migrated) {
    int b[65], nb[65];
    for (int p = 0; p <= size; p++) b[p] = (int)((long)p * NC / size);   /* start: equal counts */
    double *v = malloc(NC * sizeof(double)), *w = malloc(NC * sizeof(double));
    for (int c = b[rank]; c < b[rank + 1]; c++) v[c] = 0;                 /* my cells only */
    double imb_sum = 0, sim = 0, t0 = MPI_Wtime();
    long moved = 0;
    for (int s = 0; s < STEPS; s++) {
        if (dynamic && s > 0 && s % EVERY == 0) {
            /* repartition by the weights expected in the middle of the next period
               (known to everyone here; in real codes they are measured or predicted) */
            for (int c = 0; c < NC; c++) w[c] = weight(c, s + EVERY / 2);
            partition(w, NC, size, nb);
            /* migrate: send each cell I own to its new owner (one MPI_Alltoallv) */
            int sc[64] = {0}, sd[64], rc[64] = {0}, rd[64];
            for (int p = 0; p < size; p++) {
                int lo = b[rank] > nb[p] ? b[rank] : nb[p], hi = b[rank + 1] < nb[p + 1] ? b[rank + 1] : nb[p + 1];
                sc[p] = hi > lo ? hi - lo : 0; sd[p] = hi > lo ? lo : 0;           /* my cells going to p */
                lo = nb[rank] > b[p] ? nb[rank] : b[p]; hi = nb[rank + 1] < b[p + 1] ? nb[rank + 1] : b[p + 1];
                rc[p] = hi > lo ? hi - lo : 0; rd[p] = hi > lo ? lo : 0;           /* p's cells coming to me */
            }
            double *nv = malloc(NC * sizeof(double));
            for (int p = 0; p < size; p++) if (p != rank) moved += sc[p];
            MPI_Alltoallv(v, sc, sd, MPI_DOUBLE, nv, rc, rd, MPI_DOUBLE, MPI_COMM_WORLD);
            free(v); v = nv;
            memcpy(b, nb, (size + 1) * sizeof(int));
        }
        double mywork = 0;
        for (int c = b[rank]; c < b[rank + 1]; c++) {
            double wc = weight(c, s);
            v[c] = work(v[c], wc);
            mywork += wc;
        }
        double mx, sum;                               /* imbalance in work units (deterministic) */
        MPI_Allreduce(&mywork, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&mywork, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        imb_sum += mx / (sum / size);
        sim += mx;                                    /* a step lasts as long as the busiest rank */
    }
    double t = MPI_Wtime() - t0, tmax, s = 0;
    for (int c = b[rank]; c < b[rank + 1]; c++) s += v[c] * (1 + c % 5);
    MPI_Allreduce(&s, checksum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Reduce(&moved, migrated, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    *imb_avg = imb_sum / STEPS;
    *simtime = sim;
    if (rank == 0) {
        printf("%-8s final boundaries:", dynamic ? "dynamic" : "static");
        for (int p = 0; p <= size; p++) printf(" %d", b[p]);
        printf("\n");
    }
    free(v); free(w);
    return tmax;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double c0, c1, i0, i1, s0, s1;
    long m0 = 0, m1 = 0;
    double t0 = run(0, rank, size, &c0, &i0, &s0, &m0);
    double t1 = run(1, rank, size, &c1, &i1, &s1, &m1);
    if (rank == 0) {
        double ideal = 0;                             /* total work / P, summed over steps */
        for (int s = 0; s < STEPS; s++)
            for (int c = 0; c < NC; c++) ideal += weight(c, s) / size;
        printf("\n%-8s %13s %14s %9s %10s %8s\n", "version", "avg max/mean", "parallel work", "vs ideal",
               "cells sent", "time s");
        printf("%-8s %13.3f %14.0f %8.0f%% %10ld %8.3f\n", "static", i0, s0, 100 * s0 / ideal, m0, t0);
        printf("%-8s %13.3f %14.0f %8.0f%% %10ld %8.3f\n", "dynamic", i1, s1, 100 * s1 / ideal, m1, t1);
        printf("checksums %.6f and %.6f: relative difference %.1e\n", c0, c1, fabs(c0 - c1) / fabs(c0));
    }
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L13–L16** The cost model: weight 1 everywhere plus a Gaussian bump of height 20 and width ~200 cells, whose centre moves linearly from cell 500 to 3500 during the 200 steps (15 cells per step).
- **L19–L26** The work on one cell: about 100·w floating-point updates (accumulated into a global so they can't be optimised away). The cell's value itself just accumulates its weight, so it is independent of which process computed it.
- **L29–L41** The weighted partition of this module's exercise: each cut at the boundary whose prefix weight is closest to p/P of the total.
- **L45–L48** Start with equal numbers of cells per process. Each process keeps a full-length array but only touches its own range `[b[rank], b[rank+1])`.
- **L52–L56** Every 10 steps in the dynamic version: compute the weights expected 5 steps ahead (the middle of the coming period) and the new boundaries `nb`. Every process computes the same partition, so no communication is needed to agree on it.
- **L58–L64** Migration plan: for every process p, the cells this process sends to p are the intersection of its **old** range with p's **new** range; the cells it receives from p are the intersection of its **new** range with p's **old** range. Since the cells are stored at their global index, the displacement of each block is simply its first cell index.
- **L65–L69** One `MPI_Alltoallv` moves all cells to their new owners (blocks of 0 cells, i.e. no change, cost nothing); the new array replaces the old one, and the new boundaries become current. Cells that stay with the same process are copied too (the p = rank block): simple, if not the cheapest.
- **L71–L76** One step: update my cells, summing my work in weight units.
- **L77–L81** The imbalance of this step, max/mean of the work, and the "parallel work" of the step: the busiest process's work, which determines the step's duration on dedicated cores. Measured in work units, these numbers are deterministic, unlike times.
- **L83–L86** A checksum of the final values (weighted by cell index) and the slowest process's wall time.
- **L87–L89** Total cells sent to other processes, the average imbalance and the total parallel work.
- **L109–L111** The ideal parallel work: the total work divided by P, step by step.
- **L112–L116** The comparison table and the two checksums, which may differ only in the last bits (the final sum is formed in a different order for different partitions).

**Output on the course runner**

```text
static   final boundaries: 0 1024 2048 3072 4096
dynamic  final boundaries: 0 2796 3357 3496 4096

version   avg max/mean  parallel work  vs ideal cells sent   time s
static           2.615        1462780      262%          0    1.061
dynamic          1.293         723133      129%       9309    1.406
checksums 6711076.275686 and 6711076.275686: relative difference 1.4e-14
```

**Reading the results.**

- **The work-based numbers are the result, and they are deterministic.** They are the same on every machine and with any MPI library. With the static partition, the process holding the hot spot has on average 2.6 times the mean work. The run's "parallel work", which is what its time is proportional to on dedicated cores, is 262 % of the ideal. Periodic weighted repartitioning cuts the average imbalance to 1.29, and the parallel work falls to 129 % of the ideal: half as much. That is a predicted speedup of 2.0 from load balancing alone.
- **Why not 100 %?** Within each 10-step period the hot spot moves 150 cells while the partition stays fixed. The hot spot is also only about 400 cells wide, so its cells are a large share of a part, and every bit of drift shows. Rebalancing every 5 steps brings the dynamic version to 114 % (try it), with about the same total migration, since the cells move in smaller batches. Every 40 steps gives 199 %, with half the migration.
- **The final boundaries tell the story.** At the end the hot spot is near cell 3500. Processes 1 and 2 own only 561 and 139 cells around it, while process 0 owns 2796 cheap cells: equal work, very unequal counts.
- **Migration volume.** 9309 cells were sent in 19 repartitionings, about 490 per repartitioning, or 12 % of the domain. Here a cell is one double, so that is about 4 KiB. In a real code a cell carries many variables, and its neighbours' connectivity, so migration costs much more. That cost is exactly what the cost–benefit test in this module's exercise weighs.
- **The checksums agree to 1.4·10⁻¹⁴.** The two runs differ only in the order of the final sum, which proves that migration lost or duplicated no cell.
- **Times on the course runner.** There, the dynamic version was *slower*: 1.41 s against 1.06 s. The runner executes the 4 processes on 2 shared, throttled cores. When processes outnumber cores, the operating system time-slices them, so the busiest process no longer determines the step time. The total work does, and repartitioning doesn't reduce that. What remains is the overhead: the migration and the extra synchronisation of an oversubscribed run. Load balancing pays off only when each process has a core of its own.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores with 2 processes. The model predicts a speedup of 1774217/1288140 = 1.38: 159 % → 115 % of the ideal. Measured: 0.384 s → 0.238 s, a speedup of 1.6. That is somewhat better than predicted, because the work per cell isn't exactly proportional to the weight: the integer truncation in `work()` and the cache behaviour of smaller parts both play a part. With 4 processes on 4 dedicated cores, expect close to the predicted factor of 2.
:::
