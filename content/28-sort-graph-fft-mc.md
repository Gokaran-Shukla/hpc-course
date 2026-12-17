---
title: "Sorting, Graphs, FFTs and Monte Carlo"
part: Part V · Parallel Algorithms and Applications
focus: ★★ Important
time: 10 h
summary: Four families of algorithms with very different parallel structure. Sorting - the shared-memory options (parallel merge sort with tasks, radix sort), sorting networks (bitonic sort), and distributed sample sort with splitter selection by regular sampling, bucket exchange with MPI_Alltoallv and the effect of skewed keys and duplicates. Graphs - irregular, latency-bound computation; distributed BFS (level-synchronous frontier exchange, 1-D and 2-D partitioning, direction optimisation, Graph500), connected components, PageRank as repeated SpMV, and graph frameworks (GraphBLAS, CombBLAS, Galois). FFTs - the Cooley-Tukey algorithm, and multi-dimensional distributed FFTs with slab and pencil decompositions whose cost is dominated by all-to-all transposes (FFTW-MPI, P3DFFT, 2DECOMP&FFT, heFFTe). Monte Carlo - embarrassingly parallel but only with correct parallel random numbers - independent streams, skip-ahead, counter-based generators (Philox, Threefry, splitmix), reproducibility independent of the process count, and combining statistics (mean and variance) across processes. Project - a distributed sample sort with equal-range versus sampled splitters on uniform and skewed keys.
---

The stencils and matrices of the previous modules are **regular**: the communication pattern is known in advance and is the same for every iteration. The algorithms in this module range from regular but globally coupled (FFTs: every output depends on every input) through data-dependent (sorting: who sends what to whom depends on the keys) to irregular and latency-bound (graphs) and embarrassingly parallel (Monte Carlo). Together with Modules 26–27 and 29, they cover most of the "dwarfs" (Berkeley's computational motifs) of scientific computing.

## 28.1 Sorting

**Shared memory.** Merge sort parallelises naturally with tasks (Module 8): sort the two halves as tasks, then merge; the merge itself can be parallelised by splitting both inputs at matching positions (binary search for the median of the union). **Radix sort** (by digits of the key, least-significant first, each pass a counting sort) is O(n·w/b) for w-bit keys and b-bit digits and parallelises with per-thread histograms and a prefix sum: the fastest choice for integer keys on CPUs and GPUs. Libraries: C++17 `std::sort(std::execution::par, …)`, TBB's `parallel_sort`, GNU parallel mode, CUB/Thrust on GPUs.

**Sorting networks.** **Bitonic sort** (Batcher) is a fixed sequence of compare-exchange steps, O(n log² n) comparisons in log n (log n + 1)/2 stages, independent of the data: ideal for SIMD and GPUs, and in distributed form (each "element" a sorted block, each compare-exchange a merge-split with a partner at distance 2^k) for small process counts. Its extra log factor makes it lose to sample sort at scale.

**Distributed sample sort** (bucket sort with sampled splitters) is the standard distributed algorithm:

1. Each process sorts its local keys.
2. Choose P − 1 **splitters** that divide the key space into P buckets of nearly equal size: each process contributes s regularly spaced samples from its sorted keys (`MPI_Allgather`), everyone sorts the P·s samples and picks every s-th one. With s ≥ P (**regular sampling**, PSRS) no bucket exceeds about twice the average; larger oversampling brings the maximum closer to the mean.
3. Each process splits its sorted keys at the splitters (binary search, or one pass) and counts the keys per bucket.
4. `MPI_Alltoall` of the counts, then `MPI_Alltoallv` of the keys: bucket p goes to process p.
5. Each process merges the P sorted runs it received (a P-way merge with a heap, or simply sorts them).

The result is globally sorted (all keys on process p are ≤ all keys on process p + 1), but parts have unequal sizes; if equal sizes are required, a final rebalancing step shifts keys between neighbours (computed with a prefix sum, `MPI_Exscan`). Each key moves once over the network: sample sort is communication-optimal for large n/P. Splitting the key range into equal intervals instead of sampling works only for uniformly distributed keys; real data (timestamps, power-law values, many duplicates) can put almost everything into one bucket, as the project shows.

:::exercise Which bucket?
Given P − 1 sorted splitters s₀ ≤ s₁ ≤ … ≤ s_{P−2}, a key k belongs to bucket b where b is the number of splitters ≤ k (so bucket b holds s_{b−1} ≤ k < s_b). `bucket_of(k, s, nsplit)` must compute it with a binary search (O(log P)). The starter's binary search counts the splitters **strictly less** than k, which puts keys equal to a splitter in the wrong bucket. Fix it.
```c starter
#include <stdint.h>
int bucket_of(uint64_t k, const uint64_t *s, int nsplit) {
    int lo = 0, hi = nsplit;                /* answer in [lo, hi] */
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (s[mid] < k) lo = mid + 1; else hi = mid;
    }
    return lo;
}
```
```c solution
#include <stdint.h>
int bucket_of(uint64_t k, const uint64_t *s, int nsplit) {
    int lo = 0, hi = nsplit;                /* answer in [lo, hi] */
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (s[mid] <= k) lo = mid + 1;      /* splitter mid is <= k: k lies after it */
        else hi = mid;
    }
    return lo;                              /* number of splitters <= k */
}
```
```c tests
int main(void) {
    uint64_t s[3] = {10, 20, 20};
    CHECK_INT(bucket_of(5, s, 3), 0);
    CHECK_INT(bucket_of(10, s, 3), 1);       /* equal to a splitter: the bucket that starts there */
    CHECK_INT(bucket_of(15, s, 3), 1);
    CHECK_INT(bucket_of(20, s, 3), 3);       /* duplicates: bucket 2 = [20, 20) is empty */
    CHECK_INT(bucket_of(99, s, 3), 3);
    CHECK_INT(bucket_of(7, s, 0), 0);        /* P = 1: no splitters */
    return CM_DONE();
}
```
- **L3–L7** A binary search for the first splitter **greater** than k ("upper bound"). The invariant: all splitters before `lo` are ≤ k, all from `hi` on are > k. When the range is empty, `lo` counts the splitters ≤ k.
- The difference from the starter (lower bound, `<`) only shows for keys equal to a splitter, which is exactly when it matters: the splitters were taken *from the keys*, so every splitter value occurs. The convention must also match the one used when computing the send counts; if two parts of a code disagree, a key can be sent to the wrong process and the result is no longer sorted.
- Duplicated splitters (here 20, 20) make an empty bucket; with many equal keys, one bucket may still get too many. Robust implementations break ties by (key, original position) so that equal keys can be split across processes.
:::

:::exercise Exchange the buckets
`exchange(keys, n, split, out, comm)` receives this process's **sorted** keys and the P − 1 splitters (bucket p = keys k with split[p−1] ≤ k < split[p]) and must send bucket p to process p, storing everything it receives in `out` (in order of the sending rank) and returning how many keys it received. The starter assumes every bucket holds n/P keys. Fix it: count the bucket sizes, exchange the counts, then exchange the keys.
```c starter
#include <stdlib.h>
#include <mpi.h>
int exchange(const int *keys, int n, const int *split, int *out, MPI_Comm comm) {
    (void)split;
    int P;
    MPI_Comm_size(comm, &P);
    int m = n / P;
    MPI_Alltoall(keys, m, MPI_INT, out, m, MPI_INT, comm);
    return m * P;
}
```
```c solution
#include <stdlib.h>
#include <mpi.h>
int exchange(const int *keys, int n, const int *split, int *out, MPI_Comm comm) {
    int P;
    MPI_Comm_size(comm, &P);
    int *sc = calloc(P, sizeof(int)), *rc = malloc(P * sizeof(int));
    int *sd = malloc(P * sizeof(int)), *rd = malloc(P * sizeof(int));
    for (int i = 0, b = 0; i < n; i++) {                 /* keys are sorted: buckets are consecutive */
        while (b < P - 1 && keys[i] >= split[b]) b++;
        sc[b]++;
    }
    MPI_Alltoall(sc, 1, MPI_INT, rc, 1, MPI_INT, comm);  /* now I know what each process sends me */
    int total = 0;
    for (int p = 0; p < P; p++) {
        sd[p] = p ? sd[p - 1] + sc[p - 1] : 0;           /* where bucket p starts in keys */
        rd[p] = total;                                   /* where p's keys go in out */
        total += rc[p];
    }
    MPI_Alltoallv(keys, sc, sd, MPI_INT, out, rc, rd, MPI_INT, comm);
    free(sc); free(rc); free(sd); free(rd);
    return total;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int keys[6] = {rank, 10 + rank, 20 + rank, 21 + rank, 22 + rank, 23 + rank};
    int split[3] = {10, 20, 30}, out[24];
    int got = exchange(keys, 6, split, out, MPI_COMM_WORLD);
    int want[4] = {4, 4, 16, 0};                       /* bucket sizes: 1, 1 and 4 from every process */
    CM_RANK(rank);
    CHECK_INT(got, want[rank]);
    long s = 0;
    for (int i = 0; i < got; i++) s += out[i];
    long ws[4] = {6, 46, 4 * 86 + 4 * 6, 0};           /* 0+1+2+3; 10+..+13; sum over r of (86 + 4r) */
    CHECK_INT(s, ws[rank]);
    if (rank == 1) { CHECK_INT(out[0], 10); CHECK_INT(out[3], 13); }   /* in order of the sender */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L7–L10** One pass over the sorted keys: advance the bucket index whenever the key reaches the next splitter (consistent with `bucket_of`: a key equal to a splitter starts the next bucket).
- **L11** Each process knows only what it sends; the receive counts are the transpose of everyone's send counts, which is exactly what an `MPI_Alltoall` of one integer per pair computes.
- **L12–L17** Displacements: send displacements are prefix sums of the send counts (the buckets are consecutive in `keys`), receive displacements prefix sums of the receive counts.
- **L18** The data exchange. Each process receives P sorted runs, one per sender; a P-way merge (or a sort) finishes the job.
- The starter's equal-sized `MPI_Alltoall` sends one key to each process regardless of value: here the result is neither sorted nor complete. Note also the buffer sizing: a receiving process can get far more than n keys (rank 2 gets 16 here), so real codes allocate after the count exchange.
:::

## 28.2 Graph algorithms

Graph algorithms (search, shortest paths, connectivity, centrality, PageRank) on large, irregular graphs (social networks, web graphs, road networks, meshes, biological networks) have very little computation per edge and highly irregular memory access and communication: they are **latency- and bandwidth-bound**, with poor locality and severe load imbalance from skewed degree distributions (a few vertices with millions of edges).

**Distributed breadth-first search (BFS)**, the Graph500 kernel, level by level:

1. The current **frontier** (the vertices at distance d) is distributed by vertex owner.
2. Each process scans the adjacency lists of its frontier vertices and, for each neighbour, sends "visit v with parent u" to v's owner (aggregated per destination: one `MPI_Alltoallv` per level).
3. Owners mark unvisited vertices as visited at distance d + 1; they form the next frontier.
4. An `MPI_Allreduce` decides whether the next frontier is empty.

With a **1-D** partition (vertices and their edges distributed), every level may involve all-to-all communication. A **2-D** partition of the adjacency matrix (as in SUMMA) restricts communication to process rows and columns: O(√P) partners instead of P. **Direction optimisation** (Beamer): when the frontier is large, it's cheaper for unvisited vertices to look for *any* parent in the frontier (bottom-up) than for the frontier to push to all neighbours (top-down), which cuts the edges examined by an order of magnitude on low-diameter graphs.

Other kernels follow similar patterns: connected components by label propagation (each vertex repeatedly takes the minimum label of its neighbours) or union-find with pointer jumping; single-source shortest paths by delta-stepping; PageRank by repeated SpMV with the transition matrix (Module 27).

**Linear-algebra view.** Many graph algorithms are sparse matrix operations over a **semiring**: BFS is repeated SpMV over (OR, AND), shortest paths over (min, +). **GraphBLAS** standardises this (SuiteSparse:GraphBLAS; CombBLAS for distributed memory), so that graph codes inherit the optimisations of sparse linear algebra. Other frameworks: Galois, Gunrock (GPU), HavoqGT, and asynchronous many-task runtimes, which suit the fine-grained irregularity better than bulk-synchronous MPI.

## 28.3 Fast Fourier transforms

The FFT computes the discrete Fourier transform of n values in O(n log n) instead of O(n²). The radix-2 Cooley–Tukey algorithm splits the input into even and odd indices, transforms each half recursively and combines them with "butterflies" (multiplications by the twiddle factors e^(−2πik/n)). FFTs are used for spectral PDE solvers (turbulence, plasma), Poisson solvers, convolutions and correlations, signal and image processing, and long-range forces in molecular dynamics (PME, Module 29).

**Within a node**, use a library: FFTW (with its planner), Intel MKL, cuFFT/rocFFT on GPUs, or KISS FFT/pocketfft for small dependencies; FFTW's OpenMP threads parallelise the transforms.

**Distributed multi-dimensional FFTs.** A 3-D FFT of an N × N × N grid is N² 1-D FFTs along x, then along y, then along z. Each 1-D transform needs all the data along its line on one process, so the distribution must change between the stages: a **global transpose**, implemented with `MPI_Alltoall(v)`.

- **Slab decomposition** (1-D): each process owns N/P planes (all of x and y for some z). It transforms in x and y locally, transposes once (all-to-all over all processes) so that each owns complete z lines, and transforms in z. At most N processes can be used.
- **Pencil decomposition** (2-D): processes form a P₁ × P₂ grid; each owns a pencil (complete lines in one direction). Two transposes, each an all-to-all within a sub-communicator (row or column of the process grid, `MPI_Cart_sub`), with up to N² processes.

Each transpose moves essentially the **whole data set** across the network. With n = N³ points, the computation is O(n log n / P) per process and the communication O(n/P) words per process per transpose, but via all-to-alls whose aggregate bandwidth is limited by the network's bisection: distributed FFTs are communication-bound at scale, and libraries work hard to overlap and to use the best transpose algorithm. Libraries: FFTW-MPI (slabs), P3DFFT and 2DECOMP&FFT (pencils), heFFTe (GPUs), AccFFT, and the FFTs inside PETSc and many application codes.

## 28.4 Monte Carlo and parallel random numbers

Monte Carlo methods estimate a quantity as the average of a function over random samples; the statistical error falls as σ/√N for N samples. Independent samples make Monte Carlo **embarrassingly parallel**: each process draws N/P samples and the results are combined with one reduction at the end. Markov chain Monte Carlo (MCMC), whose samples form a sequence, parallelises by running independent chains, or by parallelising each update (e.g. checkerboard updates of a lattice, like red–black ordering).

The hard part is the **random numbers**: the streams on different processes must be statistically independent, and ideally the results reproducible.

- **Same seed everywhere**: every process produces the same samples. A classic bug: P times the work for the accuracy of one process.
- **Seed = rank**: usually different, but nothing guarantees that the streams don't overlap or correlate (for many simple generators, streams from nearby seeds are visibly correlated).
- **Skip-ahead / block splitting**: one long sequence, process p starts at position p·N/P. Needs a generator that can jump ahead efficiently (LCGs, xoshiro's `jump()`, PCG's `advance()`, MRG32k3a).
- **Leapfrog**: process p takes elements p, p + P, p + 2P, … Requires an efficient stride, and can expose correlations at the stride.
- **Counter-based generators** (Random123's Philox and Threefry, splitmix64, Squares): the random number is a cryptographic-style hash of (key, counter). Sample i simply uses counter i: perfectly parallel, no state, jump-ahead for free, and the result for sample i is independent of which process or thread computes it. Results are then **reproducible for any process count**, as in this module's project, which generates key i from i alone. cuRAND, rocRAND, oneMKL, JAX and NumPy (`Philox`) offer them.

Never use `rand()`: its quality is poor, its period short, and it isn't thread-safe.

:::exercise Jump ahead in a linear congruential generator
The LCG x_{k+1} = a·x_k + c (mod 2⁶⁴) can jump n steps at once: x_{k+n} = A·x_k + C with A = aⁿ and C = c·(aⁿ⁻¹ + … + a + 1), all mod 2⁶⁴. `lcg_jump(a, c, n, &A, &C)` must compute A and C in O(log n) operations, so that process p can start its stream at position p·n without generating the numbers before it. The starter computes A correctly but takes C = c·n, which is only right for a = 1. Fix it (hint: build the jump for 2^j steps by composing the jump for 2^(j−1) steps with itself).
```c starter
#include <stdint.h>
void lcg_jump(uint64_t a, uint64_t c, uint64_t n, uint64_t *A, uint64_t *C) {
    uint64_t An = 1, ap = a;
    for (uint64_t m = n; m; m >>= 1) {
        if (m & 1) An *= ap;
        ap *= ap;
    }
    *A = An;
    *C = c * n;
}
```
```c solution
#include <stdint.h>
void lcg_jump(uint64_t a, uint64_t c, uint64_t n, uint64_t *A, uint64_t *C) {
    uint64_t An = 1, Cn = 0;           /* the jump accumulated so far: x -> An x + Cn */
    uint64_t ap = a, cp = c;           /* the jump by 2^j steps: x -> ap x + cp */
    for (uint64_t m = n; m; m >>= 1) {
        if (m & 1) {                   /* include 2^j steps: apply (ap, cp) after (An, Cn) */
            An = ap * An;
            Cn = ap * Cn + cp;
        }
        cp = (ap + 1) * cp;            /* jump of 2^(j+1) steps = jump of 2^j twice */
        ap = ap * ap;
    }
    *A = An;
    *C = Cn;
}
```
```c tests
int main(void) {
    uint64_t a = 6364136223846793005ull, c = 1442695040888963407ull, A, C;
    uint64_t x = 12345;
    for (int i = 0; i < 1000; i++) x = a * x + c;              /* 1000 single steps */
    lcg_jump(a, c, 1000, &A, &C);
    CHECK(A * 12345 + C == x);
    lcg_jump(a, c, 1, &A, &C);
    CHECK(A == a && C == c);
    lcg_jump(a, c, 0, &A, &C);
    CHECK(A == 1 && C == 0);                                   /* zero steps: the identity */
    uint64_t y = 777, A2, C2;
    for (int i = 0; i < 37; i++) y = a * y + c;
    lcg_jump(a, c, 37, &A2, &C2);
    CHECK(A2 * 777 + C2 == y);
    return CM_DONE();
}
```
- **L3–L4** Affine maps x ↦ A·x + C compose: applying (A₂, C₂) after (A₁, C₁) gives (A₂A₁, A₂C₁ + C₂). `(An, Cn)` is the jump assembled so far, `(ap, cp)` the jump by 2^j steps.
- **L5–L9** For each set bit of n, append the 2^j-step jump: An ← ap·An, Cn ← ap·Cn + cp.
- **L10–L11** Square the 2^j-step jump: composing (ap, cp) with itself gives (ap², ap·cp + cp) = (ap², (ap + 1)·cp). Note that `cp` must be updated **before** `ap` is squared.
- All arithmetic is mod 2⁶⁴ automatically through unsigned overflow, which C defines. The loop runs log₂ n times: jumping 10¹⁸ steps takes 60 iterations. This is how PCG's `advance()` works; xoshiro's `jump()` uses a precomputed polynomial instead.
- The starter's C = c·n is the sum of n copies of c, ignoring that each earlier increment is multiplied by a at every later step.
:::

**Combining statistics.** The mean is combined by a weighted average; the variance needs care. Summing x and x² and computing E[x²] − E[x]² suffers catastrophic cancellation when the mean is large relative to the spread. The stable way is to keep (n, mean, M₂ = Σ(x − mean)²) per process (Welford's online update) and combine pairs with Chan's formula; the combination is associative, so it works as a user-defined reduction operator (`MPI_Op_create`, Module 17).

:::exercise Combine two partial statistics
Two processes have computed (nₐ, meanₐ, M2ₐ) and (n_b, mean_b, M2_b) for their samples, where M2 = Σ(x − mean)². `combine` must produce the statistics of the union: n = nₐ + n_b, δ = mean_b − meanₐ, mean = meanₐ + δ·n_b/n, M2 = M2ₐ + M2_b + δ²·nₐ·n_b/n (Chan et al.). The starter averages the means without weights and adds the M2 values. Fix it.
```c starter
typedef struct { double n, mean, m2; } stats;
stats combine(stats a, stats b) {
    stats r;
    r.n = a.n + b.n;
    r.mean = (a.mean + b.mean) / 2;
    r.m2 = a.m2 + b.m2;
    return r;
}
```
```c solution
typedef struct { double n, mean, m2; } stats;
stats combine(stats a, stats b) {
    stats r;
    r.n = a.n + b.n;
    if (r.n == 0) { r.mean = 0; r.m2 = 0; return r; }       /* two empty parts */
    double delta = b.mean - a.mean;
    r.mean = a.mean + delta * b.n / r.n;                    /* weighted by the sample counts */
    r.m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / r.n;   /* plus the spread between the means */
    return r;
}
```
```c tests
int main(void) {
    /* {1, 2, 3}: mean 2, M2 = 2;   {10, 20}: mean 15, M2 = 50 */
    stats a = {3, 2, 2}, b = {2, 15, 50};
    stats r = combine(a, b);
    /* union {1, 2, 3, 10, 20}: mean 7.2, M2 = sum (x - 7.2)^2 = 254.8 */
    CHECK_DBL(r.n, 5, 0);
    CHECK_DBL(r.mean, 7.2, 1e-12);
    CHECK_DBL(r.m2, 254.8, 1e-9);
    stats e = {0, 0, 0};
    stats s = combine(e, a);                                /* combining with an empty part */
    CHECK_DBL(s.mean, 2, 0); CHECK_DBL(s.m2, 2, 0);
    return CM_DONE();
}
```
- **L5** Guard the 0/0 case: processes with no samples must still be able to take part in the reduction.
- **L6–L7** The combined mean moves from meanₐ towards mean_b in proportion to b's share of the samples: a weighted average written in a numerically stable form.
- **L8** The total squared deviation from the new mean is the sum of each part's deviations from its own mean plus a term for the distance between the two means. All terms are non-negative: there's no subtraction of large, nearly equal numbers, unlike Σx² − n·mean².
- The variance is M2/(n − 1). In an MPI code, pack (n, mean, m2) into a struct type, wrap `combine` in an `MPI_Op` (the operation is associative though not exactly commutative in floating point; declare it non-commutative if bitwise reproducibility matters), and reduce with `MPI_Allreduce`.
:::

## Review quiz

:::quiz single
In a distributed sample sort, why are splitters chosen by sampling the keys rather than by dividing the key range into equal intervals?
- [ ] Sampling is faster to compute
- [x] Equal intervals balance the buckets only for uniformly distributed keys; sampled splitters adapt to the actual distribution
- [ ] Equal intervals give wrong results
- [ ] MPI requires sampled splitters
> In the project, equal ranges give one process 3.9 times its share for skewed keys; sampled splitters give 1.03.
:::

:::quiz multi
Which steps are part of a distributed sample sort?
- [x] Local sort
- [x] Gather samples and choose P − 1 splitters
- [x] Exchange counts with MPI_Alltoall and keys with MPI_Alltoallv
- [x] Merge (or sort) the received runs locally
- [ ] Broadcast all keys to all processes
> Each key crosses the network once.
:::

:::quiz single
After a sample sort, what is guaranteed about the parts?
- [ ] Every process has exactly n/P keys
- [x] Each part is sorted, and every key on process p is ≤ every key on process p + 1; part sizes may differ
- [ ] Keys are distributed cyclically
- [ ] Each process has the same keys as before, sorted
> Equal part sizes need an extra rebalancing step.
:::

:::quiz single
Why is bitonic sort popular on GPUs despite doing O(n log² n) comparisons?
- [x] Its sequence of compare-exchange operations is fixed and data-independent, which maps perfectly onto SIMD lanes and threads without branching or load imbalance
- [ ] It uses less memory than any other sort
- [ ] It's stable
- [ ] It needs no comparisons
> For large data, radix sort (CUB) is typically faster on GPUs; bitonic shines for small sorts and as a building block.
:::

:::quiz multi
Why are graph algorithms hard to scale on distributed machines?
- [x] Little computation per edge, so they're bound by memory and network latency
- [x] Irregular, data-dependent access and communication patterns
- [x] Skewed degree distributions cause load imbalance
- [ ] They need double precision
> Graph500 rankings differ markedly from TOP500 rankings for these reasons.
:::

:::quiz single
What does direction-optimising BFS do?
- [ ] It searches from both the source and the target
- [x] When the frontier is large, it switches from top-down (frontier vertices push to neighbours) to bottom-up (unvisited vertices look for any parent in the frontier), examining far fewer edges
- [ ] It reorders vertices by degree
- [ ] It uses depth-first search for large frontiers
> Bottom-up can stop at the first parent found.
:::

:::quiz single
In a 3-D FFT with a pencil decomposition, what dominates communication?
- [ ] Halo exchanges with 6 neighbours
- [x] Two global transposes, each an all-to-all within a row or column of the process grid, that move essentially all the data
- [ ] A single broadcast
- [ ] Nothing: FFTs are embarrassingly parallel
> Slab decompositions need one transpose over all processes but are limited to N processes.
:::

:::quiz single
A Monte Carlo code seeds every process's generator with the same constant. What happens?
- [ ] Each process produces independent samples
- [x] All processes produce the same samples, so P times the work gives the accuracy of one process
- [ ] The program crashes
- [ ] The results become more accurate
> A classic and silent bug: the error bars computed from the combined samples would also be wrong (too small).
:::

:::quiz multi
What advantages do counter-based random number generators (Philox, Threefry, splitmix) have for parallel codes?
- [x] Sample i is computed directly from (key, i), so any process or thread can generate any sample
- [x] Results can be reproducible regardless of the number of processes
- [x] No per-stream state needs to be stored or advanced
- [ ] They are cryptographically secure for all purposes
> Some are derived from cryptographic designs but they're not meant for cryptography.
:::

:::quiz single
Why should variances be combined with Chan's formula rather than from sums of x and x²?
- [ ] It's faster
- [x] E[x²] − E[x]² subtracts two nearly equal large numbers when the mean is large relative to the spread, losing most significant digits (catastrophic cancellation)
- [ ] Sums of x² can't be reduced with MPI
- [ ] Chan's formula gives a different, better-defined variance
> The math is the same; the numerics differ.
:::

:::quiz multi
Which statements about Monte Carlo parallelisation are true?
- [x] Independent samples can be distributed freely, with one reduction at the end
- [x] The statistical error decreases like 1/√N, so P processes reduce it by √P for fixed time per process
- [ ] MCMC chains can always be split into independent pieces without care
- [x] Lattice MCMC updates can be parallelised with a checkerboard (red–black) ordering
> A single Markov chain is sequential by nature; independent chains each need burn-in.
:::

:::quiz single
Which formulation lets graph algorithms reuse sparse linear algebra infrastructure?
- [ ] Converting graphs to dense matrices
- [x] Expressing them as sparse matrix–vector operations over semirings (e.g. BFS over (OR, AND), shortest paths over (min, +)), as GraphBLAS does
- [ ] Using FFTs
- [ ] Sorting the edges
> CombBLAS and SuiteSparse:GraphBLAS implement this.
:::

## Challenge questions

1. **Distributed FFT cost.** A 3-D FFT of 2048³ complex doubles (16 bytes each) runs on 4096 processes with a pencil decomposition (64 × 64). Each process can sustain 5 GB/s in all-to-all exchanges, and computes at 10 GFLOP/s on FFTs (5n log₂ n flops for n points). Estimate the compute and communication times.

:::answer Answer
n = 2048³ ≈ 8.59·10⁹ points, 137 GB in total, 33.6 MB per process. Flops: 5 n log₂ n = 5 · 8.59·10⁹ · 33 ≈ 1.42·10¹² in total, 3.46·10⁸ per process: 35 ms. Communication: two transposes, each sending almost all of a process's data (63/64 of it leaves the process): about 2 × 33 MB = 66 MB per process at 5 GB/s: 13 ms, plus latency (63 messages per transpose). So communication is about a third of the total in this optimistic model; in practice all-to-all bandwidth across the whole machine is limited by the bisection, and measured transposes are often slower than the computation. That's why FFT-based codes spend so much effort on transposes (overlap, GPU-aware MPI, reduced precision for communication).
:::

2. **Load imbalance from duplicates.** 25 % of all keys in a sample sort on 8 processes have the same value. What is the best possible maximum part size relative to the mean if buckets must contain all copies of a key, and how can it be fixed?

:::answer Answer
All copies of the frequent key must go to one process, which then holds at least 25 % of the keys: 2 times the mean (12.5 %), however good the splitters are. Fix: make keys unique by sorting on (key, tiebreaker) pairs, with the tiebreaker the original global position (or rank and local index). Splitters are then pairs as well, the frequent value can be split across processes, and the parts can be balanced to within the sampling error; the output is still sorted by key, with equal keys ordered by the tiebreaker (which also makes the sort stable).
:::

3. **How many samples?** A Monte Carlo estimate on one process has a standard error of 0.01 after 1 hour. How long does an estimate with error 0.001 take on 64 processes, and what if the code had seeded every process identically?

:::answer Answer
The error scales as 1/√N, so a 10 times smaller error needs 100 times the samples: 100 process-hours, i.e. 100/64 ≈ 1.56 hours on 64 processes (plus negligible reduction cost). With identical seeds, all 64 processes produce the same samples: after 1.56 hours you'd have the information of 1.56 process-hours, an error of 0.01/√1.56 ≈ 0.008, and worse, error estimates computed from the combined (duplicated) samples would claim 0.001: a wrong result with a confidently wrong error bar.
:::

## Plan your project: a distributed sample sort

Sort 2²⁰ 64-bit keys distributed over P processes, and compare two ways of choosing splitters on two key distributions:

- splitters: **equal ranges** of the 64-bit key space, versus **sampled** (64 regularly spaced samples per process, gathered and sorted, every 64th one chosen);
- keys: **uniform** random, versus **skewed** (a random value shifted right by a random 0–47 bits, so most keys are small).

For each of the four combinations, report the time, the load imbalance (largest part / average), and verify that the result is globally sorted and is a permutation of the input.

**Design decisions**

- Generate key i from i alone with a counter-based generator (splitmix64), so that the input, and therefore the sorted output, is the same for any process count.
- Verify "globally sorted" in two parts: each part sorted locally, and each process's first key ≥ the last key of the nearest non-empty part to its left (pass the running maximum along the processes with send/receive).
- Verify "same keys" with order-independent fingerprints: the sum and the sum of squares of all keys, mod 2⁶⁴ (unsigned overflow), before and after. Two different multisets can collide, but it's very unlikely and catches lost or duplicated keys.
- Count bucket sizes in one pass over the sorted keys; use `MPI_Alltoall` for the counts and `MPI_Alltoallv` for the keys; finish with a local sort of the received keys (a P-way merge would be O(n log P) instead of O(n log n)).

**Milestones**: (1) key generation and the verification functions (verify an unsorted input fails); (2) local sort, equal-range splitters and the exchange; (3) sampled splitters; (4) the skewed distribution and the imbalance measurement; (5) run with 1, 2, 4 processes and compare.

**Extensions**: replace the final sort by a P-way merge with a min-heap; add (key, index) tie-breaking and test with many duplicate keys; rebalance the parts to exactly n/P with `MPI_Exscan` and a second exchange; compare with a bitonic sort across processes for P a power of two; use OpenMP for the local sorts.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <mpi.h>

#define NTOTAL (1 << 20)        /* keys in total */
#define OVERSAMPLE 64           /* samples per process for the splitters */

static uint64_t splitmix64(uint64_t x) {     /* a counter-based generator: key i depends only on i */
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static uint64_t make_key(long i, int skewed) {
    uint64_t r = splitmix64(i);
    return skewed ? r >> (splitmix64(i + NTOTAL) % 48) : r;    /* skewed: most keys are small */
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* sort the keys distributed over the processes; returns the new local array, its length in *n */
static uint64_t *sample_sort(uint64_t *keys, long *n, int sampled, int rank, int P, double *imb) {
    qsort(keys, *n, sizeof(uint64_t), cmp_u64);                       /* 1. local sort */
    uint64_t *split = malloc((P > 1 ? P - 1 : 1) * sizeof(uint64_t));
    if (sampled) {                                                    /* 2a. regular sampling */
        uint64_t smp[OVERSAMPLE], *all = malloc((size_t)OVERSAMPLE * P * sizeof(uint64_t));
        for (int s = 0; s < OVERSAMPLE; s++) smp[s] = keys[(2 * s + 1) * *n / (2 * OVERSAMPLE)];
        MPI_Allgather(smp, OVERSAMPLE, MPI_UINT64_T, all, OVERSAMPLE, MPI_UINT64_T, MPI_COMM_WORLD);
        qsort(all, (size_t)OVERSAMPLE * P, sizeof(uint64_t), cmp_u64);
        for (int p = 1; p < P; p++) split[p - 1] = all[(long)p * OVERSAMPLE];
        free(all);
    } else                                                            /* 2b. equal ranges of the key space */
        for (int p = 1; p < P; p++) split[p - 1] = (UINT64_MAX / P) * p;
    int *sc = calloc(P, sizeof(int)), *rc = malloc(P * sizeof(int)), *sd = malloc(P * sizeof(int)), *rd = malloc(P * sizeof(int));
    for (long i = 0, b = 0; i < *n; i++) {                            /* 3. bucket sizes: one pass, keys are sorted */
        while (b < P - 1 && keys[i] >= split[b]) b++;
        sc[b]++;
    }
    MPI_Alltoall(sc, 1, MPI_INT, rc, 1, MPI_INT, MPI_COMM_WORLD);    /* 4. who sends me how much */
    long total = 0;
    for (int p = 0; p < P; p++) { sd[p] = p ? sd[p - 1] + sc[p - 1] : 0; rd[p] = total; total += rc[p]; }
    uint64_t *out = malloc((total ? total : 1) * sizeof(uint64_t));
    MPI_Alltoallv(keys, sc, sd, MPI_UINT64_T, out, rc, rd, MPI_UINT64_T, MPI_COMM_WORLD);   /* 5. exchange */
    qsort(out, total, sizeof(uint64_t), cmp_u64);                     /* 6. sort what I received */
    long mx;
    MPI_Allreduce(&total, &mx, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    *imb = (double)mx / ((double)NTOTAL / P);                         /* largest bucket / average */
    free(split); free(sc); free(rc); free(sd); free(rd); free(keys);
    *n = total;
    return out;
}

/* globally sorted? (each part sorted, and my first key >= the previous process's last key) */
static int check_sorted(const uint64_t *k, long n, int rank, int P) {
    int ok = 1;
    for (long i = 1; i < n; i++) if (k[i - 1] > k[i]) ok = 0;
    /* pass the largest key so far to the right (empty parts pass on what they received) */
    uint64_t prev = 0, mine;
    if (rank > 0) MPI_Recv(&prev, 1, MPI_UINT64_T, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (n > 0 && k[0] < prev) ok = 0;
    mine = n > 0 ? k[n - 1] : prev;
    if (rank < P - 1) MPI_Send(&mine, 1, MPI_UINT64_T, rank + 1, 0, MPI_COMM_WORLD);
    int all;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return all;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    long lo = (long)NTOTAL * rank / P, hi = (long)NTOTAL * (rank + 1) / P;
    if (rank == 0) printf("sample sort of %d 64-bit keys on %d processes\n\n%-9s %-15s %8s %10s %8s %s\n",
                          NTOTAL, P, "keys", "splitters", "time s", "max/mean", "sorted", "same keys");
    for (int skewed = 0; skewed < 2; skewed++)
        for (int sampled = 0; sampled < 2; sampled++) {
            long n = hi - lo;
            uint64_t *k = malloc(n * sizeof(uint64_t)), sums[2] = {0, 0}, after[2] = {0, 0}, g0[2], g1[2];
            for (long i = 0; i < n; i++) {
                k[i] = make_key(lo + i, skewed);
                sums[0] += k[i]; sums[1] += k[i] * k[i];             /* order-independent fingerprints (mod 2^64) */
            }
            double imb;
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            k = sample_sort(k, &n, sampled, rank, P, &imb);
            double t = MPI_Wtime() - t0, tmax;
            MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            for (long i = 0; i < n; i++) { after[0] += k[i]; after[1] += k[i] * k[i]; }
            MPI_Allreduce(sums, g0, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(after, g1, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            int sorted = check_sorted(k, n, rank, P);
            if (rank == 0)
                printf("%-9s %-15s %8.3f %10.3f %8s %s\n", skewed ? "skewed" : "uniform",
                       sampled ? "sampled" : "equal ranges", tmax, imb, sorted ? "yes" : "NO",
                       g0[0] == g1[0] && g0[1] == g1[1] ? "yes" : "NO");
            free(k);
        }
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L8–L9** The problem size, and the number of samples each process contributes to the splitter choice.
- **L11–L16** splitmix64, a counter-based generator: a fixed sequence of additions, xor-shifts and multiplications turns any 64-bit counter into a well-mixed 64-bit value. Key i depends only on i.
- **L17–L20** The keys. Uniform: the hash of i. Skewed: the same value shifted right by 0–47 bits (chosen by a second hash), so most keys are many orders of magnitude smaller than the maximum: about half of them below 2⁴⁰, for instance.
- **L21–L24** The comparison function for `qsort`, written without subtraction (a difference of `uint64_t` values can't be returned as an `int`).
- **L28** Step 1: sort the local keys.
- **L30–L36** Step 2a, sampled splitters. Each process takes 64 samples from the middle of 64 equal segments of its sorted keys. `MPI_Allgather` gives everyone all 64·P samples, and everyone sorts them identically. The splitters are every 64th sample, so each bucket holds about 1/P of the samples and hence of the keys. Every process computes the same splitters without further communication.
- **L37–L38** Step 2b, the naive alternative: split the 64-bit range into P equal intervals.
- **L39–L43** Step 3: bucket sizes in one pass, possible because the keys are sorted. A key equal to a splitter starts the next bucket (this module's first exercise).
- **L44–L48** Steps 4 and 5: exchange the counts, compute the displacements (send: prefix sums of my bucket sizes; receive: prefix sums of what the others send me), allocate the receive buffer at its now-known size, and exchange the keys (this module's second exercise).
- **L49** Step 6: sort the P received runs. Since each run is already sorted, a P-way merge would be cheaper (see the extensions).
- **L50–L55** The imbalance: the largest part divided by the average NTOTAL/P. The input array is freed, and the new array and its length are returned.
- **L59–L71** The global sortedness check. Locally, every adjacent pair must be in order. Across processes, a running maximum is passed down the line of ranks: each process checks its first key against the largest key to its left, and forwards its own last key, or the received value if its part is empty. This is a sequential chain of P messages: fine for a check, but it shows why `MPI_Scan` exists (a scan with `MPI_MAX` would compute the same in O(log P) steps).
- **L78** This process generates global keys `lo` to `hi − 1`: the block distribution of Module 14.
- **L81–L104** The four experiments:
    - **L85–L88**: generate the keys and add them to the fingerprints. Unsigned overflow makes these sums mod 2⁶⁴, which doesn't depend on the order of the additions.
    - **L90–L94**: time the sort; the slowest process's time is reported.
    - **L95–L98**: recompute the fingerprints after the sort and check sortedness.
    - **L99–L102**: report.

**Output on the course runner**

```text
sample sort of 1048576 64-bit keys on 4 processes

keys      splitters         time s   max/mean   sorted same keys
uniform   equal ranges       0.153      1.001      yes yes
uniform   sampled            0.143      1.026      yes yes
skewed    equal ranges       0.905      3.897      yes yes
skewed    sampled            0.151      1.029      yes yes
```

**Reading the results.**

- **Correctness.** All four runs are globally sorted, and the fingerprints agree: no key was lost or duplicated. The imbalance figures depend only on the keys, the process count and the splitter rule. They are the same for every MPI library and every run.
- **Uniform keys.** Equal ranges balance almost perfectly (1.001). For uniform keys, equal ranges *are* the ideal splitters, and only random fluctuations remain. Sampled splitters give 1.026: with 64 samples per process, the splitter positions carry a small sampling error. More samples reduce it, at the cost of a larger gather and sort.
- **Skewed keys.** Equal ranges are disastrous here. The first interval, below 2⁶⁴/4, contains every key shifted by 2 or more bits, plus half of those shifted by 1 and a quarter of the unshifted ones: (46 + 0.5 + 0.25)/48 = 97.4 % of all keys. So one process receives 3.897 times its share, and the others are nearly idle. Sampled splitters don't care about the distribution and give 1.029.
- **Times on the course runner.** The skewed, equal-range sort took 0.905 s, 6 times longer than the others (0.14–0.15 s). The overloaded process sorts almost all the keys alone, and on the throttled runner the rest of the run waits for it. Load balance determines the time, as Module 25 showed. Every other number on the runner is around 0.15 s.
- **Measured on a dedicated machine.** I ran Open MPI on 2 dedicated cores. With 2 processes, the sampled sort took 0.082–0.085 s; with 1 process, the sorts took 0.15–0.17 s. The skewed equal-range sort took 0.110 s, with an imbalance of 1.98. The speedup is below 2 even with good splitters. The exchange moves half the data, and the code sorts twice, locally and after the exchange. A P-way merge in place of the second sort, and radix sorting for integer keys, are the standard improvements.
- **The general lesson.** Any decomposition that assumes a distribution — of keys, particles, work or graph degrees — fails on data that doesn't follow it. Sampling the actual data costs one small collective and makes the algorithm robust.
:::
