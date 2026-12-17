---
title: "OpenMP V: Memory, Caches, NUMA and Thread Affinity"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 11 h
summary: Why the same parallel loop can run ten times faster or slower depending on how it uses memory. Cache lines, associativity and conflict misses, prefetching, TLBs and huge pages; spatial and temporal locality, loop order, loop tiling (blocking), array-of-structures versus structure-of-arrays; bandwidth saturation; false sharing measured and cured (privatisation, padding, alignment); NUMA, the first-touch policy, parallel initialisation, numactl and interleaving; OpenMP thread affinity in full (OMP_PLACES, OMP_PROC_BIND, places, partitions, the affinity routines and display); OpenMP 5 memory allocators and memory spaces; non-temporal stores. Project - a memory-effects laboratory measuring loop order, blocking, false sharing and data layout.
---

Module 1 showed that a core can perform arithmetic far faster than memory can feed it. In a parallel program the gap grows: all cores share the memory bandwidth of their socket, caches are kept coherent line by line, and on multi-socket nodes memory is physically split between sockets. A parallel loop that ignores these facts may not scale at all. This module covers what you need to write OpenMP code that uses the memory system well.

## 9.1 How caches work

Caches store copies of memory in **lines** of 64 bytes (on x86 and most ARM servers; 128 bytes on Apple M-series and IBM POWER, 256 bytes on Fujitsu A64FX). A load of one `double` brings its whole line into the cache; neighbouring data then comes for free.

A cache is organised in **sets**: a line can only be stored in the set selected by some bits of its address, and each set holds a few lines (**associativity**, typically 8–16 ways in L1/L2). Misses come in three kinds:

- **Compulsory**: the first access to a line.
- **Capacity**: the working set is larger than the cache.
- **Conflict**: too many lines map to the same set, even though the cache as a whole has room. Strides that are large powers of two are the usual culprit: walking down a column of a 4096 × 4096 `double` matrix touches addresses 32 KiB apart, which all map to the same set of a 32 KiB 8-way L1, so only 8 of them fit at a time. **Padding** the leading dimension (allocating rows of 4096 + 8 elements) spreads them over all sets.

Other mechanisms to know:

- **Hardware prefetchers** detect sequential and constant-stride streams and fetch lines ahead of use, hiding latency. Irregular access (pointer chasing, random indices) defeats them.
- **TLB** (translation lookaside buffer): a cache of virtual-to-physical page translations. With 4 KiB pages, a TLB of ~1500 entries covers only 6 MiB; random accesses over larger data cause TLB misses on top of cache misses. **Huge pages** (2 MiB, or 1 GiB) cover far more memory per entry; Linux's *transparent huge pages* use them automatically for large allocations when enabled.
- **Write-allocate**: on most CPUs, writing to a line not in the cache first *reads* it from memory. A loop `a[i] = b[i]` therefore moves 3 × 8 bytes per element, not 2 × 8. **Non-temporal (streaming) stores** write directly to memory without reading the line, saving that traffic for large arrays that won't be read again soon (`#pragma omp simd nontemporal(a)` in OpenMP 5.0, or `_mm_stream_pd`).

:::exercise Which cache sets does a stride touch?
A cache with `sets` sets and `line`-byte lines puts address `a` in set ⌊a / line⌋ mod sets. Write `int sets_touched(long stride, int count, int line, int sets)` returning how many **distinct** sets `count` accesses at addresses 0, stride, 2·stride, … use.
```c starter
int sets_touched(long stride, int count, int line, int sets) {
    int used[4096] = {0}, n = 0;
    for (int k = 0; k < count; k++) {
        long addr = k * stride;
        int s = (int)(addr % sets);
        if (!used[s]) { used[s] = 1; n++; }
    }
    return n;
}
```
```c solution
int sets_touched(long stride, int count, int line, int sets) {
    int used[4096] = {0}, n = 0;
    for (int k = 0; k < count; k++) {
        long addr = (long)k * stride;
        int s = (int)((addr / line) % sets);       /* line number first, then the set */
        if (!used[s]) { used[s] = 1; n++; }
    }
    return n;
}
```
```c tests
int main(void) {
    CHECK_INT(sets_touched(64, 64, 64, 64), 64);              /* consecutive lines: every set */
    CHECK_INT(sets_touched(4096 * 8, 64, 64, 64), 1);        /* a column of a 4096-wide double matrix */
    CHECK_INT(sets_touched(4104 * 8, 64, 64, 64), 64);       /* the same with rows padded by 8 doubles */
    CHECK_INT(sets_touched(128, 64, 64, 64), 32);
    CHECK_INT(sets_touched(8, 64, 64, 64), 8);                /* 64 doubles in a row span 8 lines */
    return CM_DONE();
}
```
- **L4** The byte address of the k-th access (cast to `long` first so the product can't overflow an `int`).
- **L5** The set is chosen by the **line number**, `addr / line`, not by the byte address: all bytes of one line live in the same set. The starter took the byte address modulo the number of sets, which treats every 64 bytes as if they were in different places and gets every test with a stride that is a multiple of 64 wrong.
- **L6** Count each set the first time it's used.
The tests show why padding matters: a stride of 4096 doubles (32 KiB) puts every access in **one** set, so an 8-way cache keeps only 8 of the 64 lines and the rest are conflict misses; padding each row by 8 doubles makes the column walk use all 64 sets.
:::

## 9.2 Locality: loop order, tiling and data layout

**Spatial locality**: use all of each line you load. In C, a 2-D array is stored **row by row** (row-major), so the inner loop must run over the **last** index:

```c perf
#include <stdio.h>
#include <omp.h>

#define N 1024
static double A[N][N];

int main(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) A[i][j] = 1.0;
    double s = 0, t0 = omp_get_wtime();
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) s += A[i][j];    /* along rows */
    double t1 = omp_get_wtime();
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) s += A[i][j];    /* down columns */
    double t2 = omp_get_wtime();
    printf("rows: %.1f ms, columns: %.1f ms (sum %.0f)\n", (t1 - t0) * 1e3, (t2 - t1) * 1e3, s);
    return 0;
}
```

Down a column, each access uses 8 bytes of a 64-byte line and the next access is 8 KiB away, so the line is usually evicted before its other 7 values are used: about 8 times more memory traffic, and no help from the hardware's sequential prefetching.

**Temporal locality**: reuse data while it is still in the cache. **Loop tiling** (blocking) restructures a loop nest so that it works on blocks small enough to fit in cache. Matrix transposition is the simplest example: reading rows and writing columns means one of the two arrays is always accessed with a large stride. Processing 32 × 32 tiles keeps both the source tile and the destination tile in cache:

```c norun
for (int ii = 0; ii < n; ii += T)                 /* for each tile row ... */
    for (int jj = 0; jj < n; jj += T)             /* ... and tile column */
        for (int i = ii; i < ii + T && i < n; i++)
            for (int j = jj; j < jj + T && j < n; j++)
                b[j * n + i] = a[i * n + j];      /* both tiles stay in cache */
```

Tiling is the main optimisation of matrix multiplication (Module 27), stencils (cache and temporal blocking, Module 26), and many other kernels. The best tile size depends on the cache size; typical choices make a few tiles fit in L1 or L2.

**Data layout.** An **array of structures** (AoS), `struct Particle { double x, y, z, vx, vy, vz, m, q; } p[n];`, keeps each particle's fields together. A loop that uses only `m` loads 64 bytes to use 8. A **structure of arrays** (SoA), `double *x, *y, … *m;`, stores each field contiguously: loops over one or a few fields use every byte they load, and vectorise naturally (Module 10). Hybrid layouts (**AoSoA**: blocks of, say, 8 particles stored as SoA) combine the benefits for codes that use all fields of a particle together.

:::quiz single
In C, `double a[1000][1000]`: which loop nest reads memory sequentially?
- [x] `for (i…) for (j…) s += a[i][j];`
- [ ] `for (j…) for (i…) s += a[i][j];`
- [ ] Both do
- [ ] Neither: arrays are stored in random order
> C stores arrays in row-major order: `a[i][j]` and `a[i][j+1]` are adjacent. (Fortran is column-major: the opposite rule.)
:::

:::exercise A cache-blocked transpose
`transpose(n, T, a, b)` sets `b[j*n+i] = a[i*n+j]` for an n × n matrix, working tile by tile with T × T tiles. The starter's tile loops only cover the part of the matrix that is a whole number of tiles, so when n is not a multiple of T the right and bottom edges are never copied. Fix the loop bounds.
```c starter
void transpose(int n, int T, const double *a, double *b) {
    for (int ii = 0; ii + T <= n; ii += T)
        for (int jj = 0; jj + T <= n; jj += T)
            for (int i = ii; i < ii + T; i++)
                for (int j = jj; j < jj + T; j++)
                    b[j * n + i] = a[i * n + j];
}
```
```c solution
void transpose(int n, int T, const double *a, double *b) {
    for (int ii = 0; ii < n; ii += T)                       /* every tile, including partial ones */
        for (int jj = 0; jj < n; jj += T) {
            int iend = ii + T < n ? ii + T : n;             /* clip the tile at the matrix edge */
            int jend = jj + T < n ? jj + T : n;
            for (int i = ii; i < iend; i++)
                for (int j = jj; j < jend; j++)
                    b[j * n + i] = a[i * n + j];
        }
}
```
```c tests
#include <stdlib.h>
static int check(int n, int T) {
    double *a = malloc(n * n * sizeof(double)), *b = malloc(n * n * sizeof(double));
    for (int k = 0; k < n * n; k++) { a[k] = k; b[k] = -1; }
    transpose(n, T, a, b);
    int ok = 1;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (b[j * n + i] != a[i * n + j]) ok = 0;
    free(a); free(b);
    return ok;
}
int main(void) {
    CHECK(check(64, 16));
    CHECK(check(100, 32));      /* 100 = 3 x 32 + 4: partial tiles at the edges */
    CHECK(check(7, 4));
    CHECK(check(5, 8));         /* a tile larger than the matrix */
    return CM_DONE();
}
```
- **L2–L3** Start a tile at every multiple of T below n, including the last, partial one. The starter's condition `ii + T <= n` skipped the last partial tile row and column: with n = 100 and T = 32, rows and columns 96–99 were never transposed; with n = 5 and T = 8, nothing at all.
- **L4–L5** Clip each tile at the matrix boundary with `min(ii + T, n)`.
- **L6–L8** Copy the tile; reads go along rows of `a`, writes along columns of `b`, but within one tile both stay in cache.
:::

:::exercise Tiled storage
Some codes store a matrix **tile by tile**: the n × n matrix (n a multiple of B) is cut into B × B tiles, the tiles are stored one after the other in row-major order of tiles, and inside each tile the elements are stored row-major. Write `long tiled_index(int i, int j, int n, int B)` returning the position of element (i, j) in that storage.
```c starter
long tiled_index(int i, int j, int n, int B) {
    int ti = i / B, tj = j / B;
    return (long)(ti * (n / B) + tj) * B + (i % B) * B + (j % B);
}
```
```c solution
long tiled_index(int i, int j, int n, int B) {
    int ti = i / B, tj = j / B;                    /* which tile */
    long tile = (long)ti * (n / B) + tj;           /* tiles in row-major order */
    return tile * B * B + (i % B) * B + (j % B);   /* each tile holds B*B elements */
}
```
```c tests
int main(void) {
    CHECK_INT(tiled_index(0, 0, 8, 4), 0);
    CHECK_INT(tiled_index(0, 3, 8, 4), 3);
    CHECK_INT(tiled_index(1, 0, 8, 4), 4);
    CHECK_INT(tiled_index(0, 4, 8, 4), 16);      /* first element of the second tile */
    CHECK_INT(tiled_index(4, 0, 8, 4), 32);      /* first element of the third tile */
    CHECK_INT(tiled_index(7, 7, 8, 4), 63);
    CHECK_INT(tiled_index(5, 6, 8, 4), 54);
    return CM_DONE();
}
```
- **L2** The tile coordinates of the element.
- **L3** Tiles are numbered row by row: there are n/B tiles per tile row.
- **L4** Each tile occupies B·B consecutive positions, so tile number `tile` starts at `tile·B·B`; inside the tile, the element's offset is row `i mod B` times B plus column `j mod B`. The starter multiplied the tile number by B instead of B², so tiles overlapped. With this layout, a whole tile is one contiguous block of memory: a tile-wise algorithm reads it sequentially, and it is also the natural unit to send in a message or to schedule as a task (Module 27).
:::

## 9.3 Memory bandwidth in parallel

A single core cannot use all of a socket's memory bandwidth: it is limited by how many cache misses it can have outstanding at once (Module 1's Little's law). Adding cores increases the achieved bandwidth until the memory controllers saturate, typically at 30–60% of the cores of a socket. From then on, **memory-bound loops stop scaling**: STREAM-like kernels on a 64-core socket often reach their maximum with 16–24 threads.

Consequences:

- Measure your kernel's bandwidth and compare with the STREAM result of the machine (Module 2's roofline). If you're at the bandwidth limit, more threads won't help; reducing traffic will (blocking, fusion, smaller data types, avoiding write-allocate).
- Using all sockets of a node gives you the bandwidth of all of them, **if** each thread's data is in its own socket's memory (next section).

## 9.4 False sharing

Module 3 introduced **false sharing**: threads writing *different* variables that sit in the *same* cache line force the line to move between their cores on every write. The project measures it; typical slowdowns are 5–20× for tight loops. The classic victim is an array of per-thread accumulators:

```c norun
double partial[NTHREADS];                          /* 8 doubles share one 64-byte line */
#pragma omp parallel
{ int t = omp_get_thread_num();
  for (…) partial[t] += f(i); }                    /* every write invalidates the others' copies */
```

Cures, best first:

1. **Privatise**: accumulate in a local variable (in a register) and write the shared slot once at the end, or use a `reduction` clause.
2. **Pad**: give each slot its own line, e.g. `struct { double v; char pad[56]; } partial[NTHREADS];` with the array aligned to 64 bytes (`_Alignas(64)`, `aligned_alloc(64, …)`).
3. **Distribute data in large blocks**: with `schedule(static)` each thread writes long contiguous ranges, so only the lines at block boundaries are shared. Fine-grained cyclic schedules on write-heavy loops (`schedule(static, 1)` writing `a[i]`) cause false sharing on every line.

:::exercise A padded per-thread slot
Define `Slot`, a per-thread counter padded to exactly one 64-byte cache line, with the counter in a field named `v`, and declare `slots`, an array of 8 of them aligned to 64 bytes. The tests check the size, the alignment of each element and that the counters work.
```c starter
#include <stdint.h>
typedef struct { long v; char pad[64]; } Slot;
Slot slots[8];
```
```c solution
#include <stdint.h>
typedef struct { long v; char pad[64 - sizeof(long)]; } Slot;   /* exactly one line */
_Alignas(64) Slot slots[8];                                      /* each element starts a line */
```
```c tests
#include <omp.h>
int main(void) {
    CHECK_INT((long)sizeof(Slot), 64);
    for (int t = 0; t < 8; t++) CHECK_INT((long)((uintptr_t)&slots[t] % 64), 0);
    #pragma omp parallel num_threads(4)
    {
        int t = omp_get_thread_num();
        for (int k = 0; k < 1000; k++) slots[t].v++;
    }
    CHECK_INT(slots[0].v + slots[1].v + slots[2].v + slots[3].v, 4000);
    return CM_DONE();
}
```
- **L2** The padding fills the rest of the line: 64 − 8 = 56 bytes, so `sizeof(Slot)` is exactly 64. The starter's `pad[64]` made each slot 72 bytes, so slots straddle line boundaries and neighbouring threads' counters can still share a line.
- **L3** `_Alignas(64)` (C11) aligns the array's start to a line boundary; with 64-byte elements, every element then starts its own line. (For heap arrays use `aligned_alloc(64, n * sizeof(Slot))`.)
:::

## 9.5 NUMA and first touch

A node with several sockets is a **NUMA** system: each socket has its own memory controllers and DRAM, and a core reaches the other socket's memory through an inter-socket link (UPI, Infinity Fabric) with lower bandwidth and higher latency (typically 1.3–2× the latency). Large CPUs are often divided into several NUMA domains even within one socket (AMD EPYC "NPS4", Intel "SNC" modes).

On Linux, a page of memory is physically allocated on the NUMA node of the core that **first touches** (writes) it, not where `malloc` was called: `malloc` only reserves address space. Consequently:

- **Initialise data in parallel, with the same thread distribution as the computation.** If one thread initialises an array with a serial loop, the whole array lands on that thread's socket, and later every thread on the other socket accesses remote memory: the parallel loop gets the bandwidth of one socket at best.
- Use `schedule(static)` (same bounds, same thread count, threads bound with `OMP_PROC_BIND`) for both the initialisation and the compute loops, so each thread first-touches exactly the pages it will use.
- Beware of `calloc` + serial code and of `memset`: they touch everything from one thread. Pages are placed at their first *write*; reading an untouched page maps a shared zero page, which isn't a placement yet.

```c norun
double *a = malloc(n * sizeof(double));       /* no pages placed yet */
#pragma omp parallel for schedule(static)
for (long i = 0; i < n; i++) a[i] = 0.0;      /* each thread places its own block of pages */
/* ... later, every compute loop: */
#pragma omp parallel for schedule(static)
for (long i = 0; i < n; i++) a[i] = …;        /* same distribution: all accesses local */
```

When data can't be distributed sensibly (all threads read the same table, or access is random), **interleave** it over all NUMA nodes so that every thread sees average bandwidth: `numactl --interleave=all ./prog`, or an OpenMP allocator with the interleaved partition trait (section 9.7). Useful tools: `numactl -H` (topology and free memory per node), `numactl --cpunodebind=0 --membind=0` (bind a process to one node), `numastat -p PID` (where a process's memory lives), `lstopo`.

:::quiz single
A 2-socket node runs a memory-bound loop with 64 threads (32 per socket, bound). The arrays were initialised by a serial loop. What bandwidth will the loop achieve, roughly?
- [ ] The full bandwidth of both sockets
- [x] At most about the bandwidth of one socket, since all pages are on the initialising thread's socket and half the threads access them remotely
- [ ] Twice the bandwidth of both sockets
- [ ] It depends only on the number of threads
> First touch put all pages in one socket's memory; parallel initialisation would spread them.
:::

:::quiz multi
Which practices give good NUMA placement for an OpenMP code whose threads each work on their own part of large arrays?
- [x] Initialise the arrays in a parallel loop with the same static schedule as the compute loops
- [x] Bind threads to cores (`OMP_PROC_BIND`, `OMP_PLACES`), so they don't migrate away from their pages
- [ ] Use `memset` to clear the arrays right after `malloc`
- [ ] Use `schedule(dynamic)` for the compute loops
> memset touches every page from one thread; dynamic schedules change which thread processes which block.
:::

## 9.6 Thread affinity in OpenMP

OpenMP controls where threads run with two settings:

**`OMP_PLACES`** defines the list of **places**, each a set of hardware threads a thread may run on:

| Value | Each place is |
|---|---|
| `threads` | one hardware thread |
| `cores` | one core (all its hardware threads) |
| `ll_caches` (5.1) | the cores sharing a last-level cache |
| `numa_domains` (5.1) | a NUMA domain |
| `sockets` | a socket |
| `cores(8)` | the first 8 cores |
| `{0:4},{4:4},{8:4}` | explicit: places of 4 CPUs starting at 0, 4, 8 |

**`OMP_PROC_BIND`** (or the `proc_bind` clause) says how a team's threads are assigned to places:

- `false`: threads are not bound (the OS may move them);
- `true`: bound, using the implementation's default policy;
- `primary` (`master` before 5.1): all threads in the same place as the primary thread;
- `close`: threads in consecutive places starting at the primary's place (fills one region first: good for cache sharing);
- `spread`: threads spread evenly over the places (maximises aggregate bandwidth and cache capacity), and each thread's **partition** is a sub-range of places, so nested teams stay within it. A list such as `spread,close` sets the policy per nesting level.

Routines: `omp_get_num_places()`, `omp_get_place_num()`, `omp_get_place_num_procs(p)`, `omp_get_partition_num_places()`, `omp_get_proc_bind()`; `omp_display_affinity(format)` / `omp_capture_affinity` and the environment variables `OMP_DISPLAY_AFFINITY=true` and `OMP_AFFINITY_FORMAT` (e.g. `"thread %n on host %H, CPUs %A"`) to print where each thread runs:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    printf("places: %d, binding policy: %d\n", omp_get_num_places(), (int)omp_get_proc_bind());
    #pragma omp parallel num_threads(2)
    {
        #pragma omp critical
        omp_display_affinity("thread %n of %N: CPU set %A");
    }
    return 0;
}
```

On the runner (no `OMP_PLACES` set), there are no places and binding is off: the threads may run on either CPU. On a real node run with `OMP_PLACES=cores OMP_PROC_BIND=close` and each thread reports its own core. Guidelines:

- For memory-bound codes using a whole socket or node: `OMP_PLACES=cores`, `OMP_PROC_BIND=spread` (or `close` when the thread count equals the core count, where both give the same result).
- For hybrid MPI + OpenMP: the launcher binds each rank to its cores (Module 4); inside, `close` keeps the rank's threads together.
- Hardware threads (SMT): for most HPC codes, one thread per core is best; try 2 per core for latency-bound codes.

:::quiz single
With 4 threads, `OMP_PLACES=cores` on a 16-core socket and `OMP_PROC_BIND=spread`, where do the threads run?
- [ ] On cores 0, 1, 2, 3
- [x] On cores 0, 4, 8 and 12 (one in each quarter of the socket)
- [ ] All on core 0
- [ ] Anywhere; spread does not bind
> spread divides the 16 places into 4 partitions of 4 and puts one thread at the start of each.
:::

## 9.7 OpenMP memory allocators

OpenMP 5.0 added a portable way to ask for different kinds of memory. A **memory space** describes the storage (`omp_default_mem_space`, `omp_large_cap_mem_space`, `omp_const_mem_space`, `omp_high_bw_mem_space` such as HBM, `omp_low_lat_mem_space`); an **allocator** adds traits:

| Trait | Values |
|---|---|
| `omp_atk_alignment` | alignment in bytes |
| `omp_atk_partition` | `omp_atv_environment`, `nearest`, `blocked`, `interleaved` (how pages are spread over NUMA domains) |
| `omp_atk_pinned` | page-locked memory (for fast GPU or network transfers) |
| `omp_atk_fallback` | what to do if the request can't be met (`default_mem_fb`, `null_fb`, `abort_fb`) |
| `omp_atk_access`, `omp_atk_pool_size`, `omp_atk_sync_hint` | who accesses it, pool size, contention |

```c
#include <stdio.h>
#include <stdint.h>
#include <omp.h>

int main(void) {
    omp_alloctrait_t traits[] = {{omp_atk_alignment, 64}, {omp_atk_partition, omp_atv_interleaved}};
    omp_allocator_handle_t al = omp_init_allocator(omp_default_mem_space, 2, traits);
    double *a = omp_alloc(1000000 * sizeof(double), al);
    printf("allocated at %p, 64-byte aligned: %s\n", (void *)a, (uintptr_t)a % 64 == 0 ? "yes" : "no");
    omp_free(a, al);
    omp_destroy_allocator(al);
    return 0;
}
```

Predefined allocators exist for the common cases (`omp_default_mem_alloc`, `omp_high_bw_mem_alloc`, `omp_large_cap_mem_alloc`, …), and the `allocate` directive and clause apply allocators to variables, including private copies. Support for traits varies (GCC honours alignment; NUMA partition traits need libnuma/memkind), so check what your implementation does.

## Review quiz

:::quiz multi
Which changes can reduce conflict misses when walking down the columns of a large matrix whose row length is a power of two?
- [x] Padding each row with a few extra elements
- [x] Transposing or tiling the algorithm so columns aren't walked with a large stride
- [ ] Making the row length an even larger power of two
- [ ] Using more threads
> Power-of-two strides map many accesses into the same cache sets.
:::

:::quiz single
Why can `b[i] = a[i]` on large arrays move 24 bytes per element instead of 16?
- [ ] Because of false sharing
- [x] Because of write-allocate: the line of `b` is read from memory before being overwritten
- [ ] Because doubles are 12 bytes
- [ ] Because of the TLB
> Non-temporal (streaming) stores avoid the extra read.
:::

:::quiz multi
Which statements about the first-touch policy are correct?
- [x] A page is placed on the NUMA node of the thread that first writes it
- [ ] A page is placed where `malloc` was called
- [x] A serial initialisation loop places all pages on one NUMA node
- [x] Parallel initialisation with the compute loop's static schedule places each thread's data near it
> malloc only reserves virtual addresses; physical placement happens on first touch.
:::

:::quiz single
Two threads update `counter[0]` and `counter[1]` of a `long counter[2]` in a tight loop. Measured on a 2-core machine, the loop is 7 times slower than when each thread uses a local variable. Why?
- [ ] The updates race and must be retried
- [x] The two counters share a cache line, which bounces between the cores on every write (false sharing)
- [ ] The counters are not aligned
- [ ] Local variables are always 7 times faster
> No data is logically shared; the coherence protocol works per line.
:::

:::quiz single
A loop reads 8-byte doubles with a stride of 16 elements (128 bytes). What fraction of the bytes brought into the cache does it use, with 64-byte lines?
- [ ] 100%
- [ ] 50%
- [x] 12.5%
- [ ] 25%
> Each access uses 8 bytes of a 64-byte line, and no other access touches that line.
:::

:::quiz multi
Which statements about huge pages are true?
- [x] One TLB entry covers 2 MiB instead of 4 KiB
- [x] They reduce TLB misses for random accesses over large arrays
- [ ] They make caches larger
- [x] Linux can use them automatically (transparent huge pages)
> Huge pages change address translation, not the caches.
:::

:::quiz single
On a 2-socket node, a team of 8 threads uses `OMP_PLACES=sockets` and `OMP_PROC_BIND=spread`. Where may each thread run?
- [ ] Each on its own core
- [x] 4 threads anywhere on socket 0, 4 threads anywhere on socket 1
- [ ] All on socket 0
- [ ] Anywhere on the node
> Each place is a whole socket; spread distributes the threads over the two places, and within its place a thread can move between the socket's cores.
:::

:::quiz multi
Which loops suffer from false sharing (8 threads, 8-byte elements, 64-byte lines)?
- [x] `#pragma omp parallel for schedule(static, 1)` over `a[i] = f(i)`
- [ ] `#pragma omp parallel for schedule(static)` over `a[i] = f(i)` for a large array
- [x] Each thread increments `count[omp_get_thread_num()]` in a hot loop
- [ ] Each thread reads `a[0]` repeatedly
> Cyclic distribution makes neighbouring elements (in one line) belong to different threads. Reading shared data never causes coherence invalidations.
:::

:::quiz single
Why can an array of 64-byte structures be about 8 times slower than a separate array of doubles when a loop only uses one 8-byte field?
- [ ] Structures can't be vectorised at all
- [x] Every cache line loaded contains one useful double out of eight, so the loop moves 8 times more data
- [ ] Structures are always stored on the stack
- [ ] The compiler inserts padding between fields
> For memory-bound loops, time is proportional to the bytes moved.
:::

## Challenge questions

1. **A NUMA puzzle.** A code initialises arrays in parallel with `schedule(static)`, then runs its compute loops with `schedule(static)` too, yet a profile shows that half of the memory traffic is remote. The run used `OMP_NUM_THREADS=64` on a 2 × 32-core node without `OMP_PROC_BIND`. What happened?

:::answer Answer
Without binding, the OS scheduler may run a thread on any core and may move it later. During initialisation, thread t (whose static block is fixed) may have run on socket 0, and then been migrated to socket 1 during the compute phase (or vice versa), so its block is now remote. With 64 threads on 64 cores the scheduler moves threads less, but any migration (e.g. due to OS noise, or threads started in a different order) breaks the correspondence between threads and pages. Fix: `OMP_PROC_BIND=close` (or `spread`) and `OMP_PLACES=cores`, so thread t runs on the same core in both phases.
:::

2. **AoS or SoA?** An N-body code computes forces with all coordinates and masses of every particle (x, y, z, m), and integrates positions and velocities once per step. Which layout and why?

:::answer Answer
The force loop dominates (O(n²) or O(n·neighbours) work), and it reads x, y, z, m for many particles: SoA (four arrays x[], y[], z[], m[]) lets the inner loop over particles vectorise with contiguous loads, and uses every byte of each line. AoS with only {x, y, z, m} (32 bytes) would also use all bytes of each line, but needs gather/shuffle operations to vectorise. The full particle struct with velocities, forces, charges, etc. (64+ bytes) would waste most of each line in the force loop. Common choice: SoA (or AoSoA blocks of 8 or 16 particles) for the fields used in the force loop; the integration step, which touches all fields once per step, is cheap either way.
:::

3. **Tile size.** For a blocked transpose of doubles on a core with a 48 KiB L1 and 2 MiB L2, what tile size would you try first, and why not much larger or smaller?

:::answer Answer
Each tile of T × T doubles needs a source tile and a destination tile in cache: 2 × 8T² bytes. For L1 (48 KiB): 16T² ≤ ~40 KiB leaves T ≈ 48–50; T = 32 (16 KiB for both tiles) is a safe first choice; T = 64 (64 KiB) already exceeds L1 but fits L2. Much smaller tiles (T = 4) use only parts of each cache line when writing columns (a column of 4 doubles touches 4 lines, using 32 bytes of each) and add loop overhead; much larger tiles (T = 512) don't fit, so the destination's lines are evicted before they are complete, and the benefit disappears. Measure T = 16, 32, 64, 128 and keep the best.
:::

## Plan your project: a memory-effects laboratory

Write `memlab.c`, four small experiments that each isolate one effect of this module:

1. **Loop order**: sum a 1024 × 1024 matrix along rows and down columns.
2. **Blocking**: transpose it naively and with 32 × 32 tiles; check the result.
3. **False sharing**: two threads each increment their own counter 2·10⁷ times, with the counters (a) in the same cache line, (b) padded to separate lines, (c) in local variables.
4. **Data layout**: sum the masses of 1 Mi particles stored as an array of 64-byte structures and as a plain array of masses.

**Design decisions**

- Time every experiment as the best of several runs with `omp_get_wtime`.
- Make sure the compiler can't remove the work: accumulate results into a global `sink` and use it, and make the counters `volatile` so every increment really goes to memory (in the cache), as in real code that updates shared data in a loop.
- Predict each ratio before running: columns vs rows (≈ the number of doubles per cache line, 8, if nothing else intervenes), naive vs blocked transpose, false sharing vs padded, AoS vs SoA (≈ 64/8 = 8, the ratio of bytes loaded).

**Milestones**: one experiment at a time, each with its own printout; then the predictions versus measurements.

**Extensions**: vary the tile size; repeat the loop-order experiment with N = 2048 and N = 2048 + 8 to see conflict misses (on a machine with enough memory); add a two-thread STREAM triad with serial versus parallel initialisation (on a 2-socket machine); compare AoS and SoA for a loop that uses all fields.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N 1024
static double A[N][N], Bm[N][N];                         /* 8 MiB each */

static double best_of(int reps, double (*f)(void)) {
    double best = 1e30;
    for (int r = 0; r < reps; r++) { double t0 = omp_get_wtime(); f(); double t = omp_get_wtime() - t0; if (t < best) best = t; }
    return best;
}
/* --- 1. loop order: row-major arrays must be traversed along rows --- */
static double sink;
static double sum_rows(void) { double s = 0; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) s += A[i][j]; sink += s; return s; }
static double sum_cols(void) { double s = 0; for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) s += A[i][j]; sink += s; return s; }
/* --- 2. transpose: naive vs cache-blocked --- */
static double transpose_naive(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) Bm[j][i] = A[i][j];
    return 0;
}
static double transpose_blocked(void) {
    const int T = 32;                                   /* 32 x 32 doubles = 8 KiB per tile */
    for (int ii = 0; ii < N; ii += T)
        for (int jj = 0; jj < N; jj += T)
            for (int i = ii; i < ii + T; i++)
                for (int j = jj; j < jj + T; j++) Bm[j][i] = A[i][j];
    return 0;
}
/* --- 3. false sharing: per-thread counters in one cache line vs padded --- */
#define ITER 20000000
static volatile long packed[8];                          /* 8 counters in one 64-byte line */
static struct { volatile long v; char pad[56]; } padded[8] __attribute__((aligned(64)));
static double count_packed(void) {
    #pragma omp parallel num_threads(2)
    { int t = omp_get_thread_num(); for (long k = 0; k < ITER; k++) packed[t]++; }
    return 0;
}
static double count_padded(void) {
    #pragma omp parallel num_threads(2)
    { int t = omp_get_thread_num(); for (long k = 0; k < ITER; k++) padded[t].v++; }
    return 0;
}
static double count_local(void) {
    #pragma omp parallel num_threads(2)
    { int t = omp_get_thread_num(); volatile long c = 0; for (long k = 0; k < ITER; k++) c++; padded[t].v = c; }
    return 0;
}
/* --- 4. array of structures vs structure of arrays --- */
#define NP (1 << 20)
typedef struct { double x, y, z, vx, vy, vz, m, q; } Particle;   /* 64 bytes per particle */
static Particle *aos;
static double *soa_m;
static double mass_aos(void) { double s = 0; for (long i = 0; i < NP; i++) s += aos[i].m; sink += s; return s; }
static double mass_soa(void) { double s = 0; for (long i = 0; i < NP; i++) s += soa_m[i]; sink += s; return s; }

int main(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) A[i][j] = i + 0.001 * j;
    aos = malloc(NP * sizeof(Particle)); soa_m = malloc(NP * sizeof(double));
    for (long i = 0; i < NP; i++) { aos[i] = (Particle){0, 0, 0, 0, 0, 0, 1.0 + (i & 7), 0}; soa_m[i] = aos[i].m; }

    printf("1. sum of a %dx%d matrix   along rows: %6.1f ms   along columns: %6.1f ms\n", N, N,
           best_of(3, sum_rows) * 1e3, best_of(3, sum_cols) * 1e3);
    double tn = best_of(3, transpose_naive), tb = best_of(3, transpose_blocked);
    int ok = 1;
    for (int i = 0; i < N; i += 97) for (int j = 0; j < N; j += 89) if (Bm[j][i] != A[i][j]) ok = 0;
    printf("2. transpose                naive: %6.1f ms   blocked 32x32: %6.1f ms   (%s)\n",
           tn * 1e3, tb * 1e3, ok ? "correct" : "WRONG");
    printf("3. 2 threads x %d increments   same cache line: %6.1f ms   padded: %6.1f ms   local: %6.1f ms\n", ITER,
           best_of(3, count_packed) * 1e3, best_of(3, count_padded) * 1e3, best_of(3, count_local) * 1e3);
    printf("4. total mass of %d particles   array of structs: %6.2f ms   struct of arrays: %6.2f ms\n", NP,
           best_of(5, mass_aos) * 1e3, best_of(5, mass_soa) * 1e3);
    free(aos); free(soa_m);
    return sink == 42.0;           /* use the results so they are not optimised away (exit code 0) */
}
```
- **L5–L6** Two 1024 × 1024 matrices (8 MiB each, larger than the caches), static so they don't use the stack.
- **L8–L11** A helper running a function several times and returning the best time.
- **L14–L16** Loop order: the same sum along rows (inner loop over `j`) and down columns (inner loop over `i`). Each adds its result to `sink`.
- **L18–L21** The naive transpose: reads `A` along rows, writes `Bm` down columns.
- **L22–L29** The blocked transpose: the same work in 32 × 32 tiles (N is a multiple of 32, so no edge handling is needed here).
- **L31–L33** The counters: eight `volatile long` in one 64-byte line, and eight padded to 64 bytes each and aligned.
- **L34–L38** Two threads increment adjacent counters in the shared line.
- **L39–L43** The same with padded counters.
- **L44–L48** The same with a local counter (on each thread's stack; `volatile` keeps it in memory), written once at the end.
- **L50–L55** 1 Mi particles of 64 bytes (64 MiB) versus an 8-byte mass array (8 MiB), and the two sums.
- **L58–L60** Initialisation.
- **L62–L72** Run and print each experiment, checking a sample of the transposed elements.
- **L74** Return 0 (unless `sink` happens to be exactly 42, which it never is): using `sink` keeps the compiler from removing the sums.

Output on the course's runner:

```text
1. sum of a 1024x1024 matrix   along rows:    1.3 ms   along columns:    4.8 ms
2. transpose                naive:    6.9 ms   blocked 32x32:    4.4 ms   (correct)
3. 2 threads x 20000000 increments   same cache line:   90.0 ms   padded:   59.1 ms   local:   25.1 ms
4. total mass of 1048576 particles   array of structs:   6.28 ms   struct of arrays:   1.37 ms
```

On a dedicated 2-core cloud machine (Intel Xeon at 2.1 GHz, 48 KiB L1 and 2 MiB L2 per core):

```text
1. sum of a 1024x1024 matrix   along rows:    0.7 ms   along columns:    9.3 ms
2. transpose                naive:   11.6 ms   blocked 32x32:    4.2 ms   (correct)
3. 2 threads x 20000000 increments   same cache line:   44.7 ms   padded:    6.4 ms   local:    5.8 ms
4. total mass of 1048576 particles   array of structs:   2.67 ms   struct of arrays:    0.71 ms
```

1. **Loop order**: columns are 13 times slower than rows on the dedicated machine (3.7 on the runner, whose caches and memory behave differently). More than the 8× that "one useful double per line" predicts: the 8 KiB stride between consecutive accesses is a power of two, so the column walk also suffers conflict misses and a TLB miss every few accesses, and the hardware prefetcher can't help.
2. **Blocking**: the 32 × 32 tiled transpose is 2.8 times faster than the naive one (1.6 on the runner). In the naive version every write to `Bm[j][i]` touches a different line 8 KiB away; with tiles, the 32 lines being written stay in L1 until all 8 doubles of each are filled.
3. **False sharing**: on the dedicated machine, two threads incrementing neighbouring counters take 7 times longer than with the counters on separate lines: each increment must take the line away from the other core. Padding fixes it completely (6.4 ms ≈ the local-variable time). On the runner, the two threads rarely run at the same instant (its CPU quota makes them take turns), so the effect shrinks and everything is slower: a reminder that false sharing only exists when threads run truly concurrently, which is exactly the situation on a real HPC node.
4. **Layout**: the structure of arrays is 3.8 times (runner: 4.6 times) faster for a loop over one field. The array of structures moves 64 bytes per particle to use 8; the gain is less than 8× because the hardware prefetcher keeps the AoS stream flowing and part of the time goes to the additions.

Each of these effects is a factor of 3 to 13 on a single core, larger than the speedup most codes get from their first few threads, which is why memory-aware code comes first and parallelisation second.
:::
