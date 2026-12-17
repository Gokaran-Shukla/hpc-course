---
title: "OpenMP IX: Debugging, Correctness Tools and Performance Tuning"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 10 h
summary: Finding and fixing what goes wrong in shared-memory programs, and making them fast. A catalogue of OpenMP bugs and their symptoms; a systematic debugging procedure (one thread, serial build, varying thread counts, default(none)); ThreadSanitizer and how it works (happens-before, vector clocks, shadow memory), its false positives with GCC's runtime and the Archer tool; AddressSanitizer, UndefinedBehaviorSanitizer, Valgrind's Helgrind and DRD; debugging deadlocks and crashes with gdb and parallel debuggers; reproducible floating-point results; profiling (perf, likwid, VTune, Score-P, TAU, HPCToolkit) and hardware counters; reading a profile; a tuning checklist in the right order; the cost of OpenMP constructs. Project - debugging and tuning a broken program step by step.
---

Parallel programs fail in ways serial programs don't: results that change from run to run, hangs that appear once in a hundred runs, crashes only with many threads, and code that gets slower with more cores. This module gives you a method and the tools for both correctness and performance, the skills that separate someone who can write OpenMP from someone who can deliver a working, fast OpenMP code.

## 13.1 A catalogue of OpenMP bugs

| Bug | Typical symptom | Cure |
|---|---|---|
| **Data race** on a shared variable (missing `private`, `reduction`, `atomic`) | results vary between runs and thread counts; correct with 1 thread | privatise, reduce, or synchronise |
| **Uninitialised private** (`private` where `firstprivate` was meant) | garbage values, sometimes zero | `firstprivate`, or initialise inside |
| **Missing barrier** / wrong `nowait` | stale values, rarely wrong | remove `nowait`, add a barrier |
| **Barrier or work-sharing construct not reached by all threads** (inside `if (tid == 0)`, inside a loop iteration) | hang (deadlock) | restructure: every thread must meet every barrier |
| **Lock-order deadlock** | hang, sometimes | acquire locks in a fixed order |
| **Stack overflow** from large private arrays or deep recursion in threads | segmentation fault only with OpenMP | heap allocation, or `OMP_STACKSIZE` |
| **Lost task results** (firstprivate default) | zeros or stale values from tasks | `shared(result)` + `taskwait` |
| **Hidden shared state** in library calls (`rand`, `strtok`, static buffers) | wrong or slow results | reentrant (`_r`) versions, private state |
| **Floating-point non-reproducibility** | last digits change with thread count | fixed-order combination (section 13.4) |
| **False sharing**, **oversubscription**, **missing binding / first touch** | correct but slow | Module 9 |

## 13.2 A debugging procedure

When a parallel program gives wrong results:

1. **Run with `OMP_NUM_THREADS=1`.** Still wrong? The bug is not a race; debug it as serial code (the parallel version may still have privatisation errors that show with one thread, e.g. uninitialised private variables).
2. **Compile without `-fopenmp`** (the serial build). It should give the same results as one thread; if it doesn't, look for code that depends on OpenMP being present.
3. **Run with 2, 3, 4, … threads, several times each.** Results that differ between runs indicate a race or non-deterministic floating-point combination; results that differ by thread count but are stable per count suggest work-division logic (block bounds, remainders) or reduction order.
4. **Add `default(none)`** to the suspicious regions and fix every compile error: half of all races are found this way.
5. **Run a race detector** (section 13.3).
6. **Make it fail more often**: more threads than cores (`OMP_NUM_THREADS=16` on 2 cores) changes interleavings; small schedules (`schedule(dynamic,1)`) mix iterations across threads.
7. **Bisect**: disable parallel regions one at a time (an `if(0)` clause) until the problem disappears.

For hangs: attach a debugger and look at every thread's stack (`gdb -p PID`, then `thread apply all bt`). Threads waiting in a barrier (`gomp_team_barrier_wait`, `__kmp_wait`) while another is elsewhere tell you which barrier is unbalanced; threads in `omp_set_lock` reveal lock cycles. Parallel debuggers (Linaro DDT, TotalView) show all threads (and MPI processes) side by side.

## 13.3 Race detectors

**ThreadSanitizer** (TSan, `-fsanitize=thread -g`, in GCC and Clang) instruments every memory access and synchronisation operation. For each thread it maintains a **vector clock** (its own logical time and what it knows of every other thread's time); synchronisation (lock release then acquire, barrier, thread join) propagates clocks and so builds the **happens-before** relation of Module 3. For every memory location TSan keeps a few recent accesses in **shadow memory**; an access that conflicts with a previous one (different thread, at least one write) that does not happen before it is reported as a data race, with both stack traces. Programs run 5–15 times slower and use 5–10 times more memory.

Two practical caveats:

- TSan finds races that **occur in the run**; code paths not executed are not checked. Run tests that exercise all parallel paths.
- TSan only understands synchronisation it sees. GCC's OpenMP runtime (libgomp) is not built with TSan instrumentation, so barriers and reductions inside libgomp are invisible and TSan may report **false positives** across OpenMP synchronisation. The LLVM toolchain provides **Archer**, a TSan-based tool that receives OpenMP's synchronisation events through OMPT and is accurate for OpenMP programs (`clang -fopenmp -fsanitize=thread`, with Archer loaded via `OMP_TOOL_LIBRARIES`). Intel Inspector is another OpenMP-aware option.

```c exit
// gcc-flags: -fsanitize=thread -g -O1
#include <stdio.h>

int main(void) {
    long count = 0;
    #pragma omp parallel for num_threads(2)
    for (int i = 0; i < 100000; i++) count++;     /* a real race: every thread updates count */
    printf("count = %ld\n", count);
    return 0;
}
```

TSan reports the race on `count` with the two conflicting accesses and exits with status 66 (if your environment supports TSan; some sandboxes don't allow its memory layout). Fix it with `reduction(+:count)` and the report disappears. **Valgrind**'s Helgrind and DRD find races without recompiling, much more slowly and also with false positives around OpenMP runtimes. **AddressSanitizer** (`-fsanitize=address`) catches out-of-bounds accesses and use-after-free, which in threaded code often come from wrong block bounds or freeing data while other threads still use it; **UndefinedBehaviorSanitizer** (`-fsanitize=undefined`) catches integer overflow in index computations and similar errors.

:::exercise Vector clocks: does a happen before b?
Race detectors decide ordering with vector clocks: event *a* (with clock `va`) happens before event *b* (clock `vb`) if `va[k] ≤ vb[k]` for every thread k and `va ≠ vb`. Two events are **concurrent** if neither happens before the other. Write `int happens_before(const int *va, const int *vb, int n)` and `int concurrent(const int *va, const int *vb, int n)`.
```c starter
int happens_before(const int *va, const int *vb, int n) {
    for (int k = 0; k < n; k++) if (va[k] < vb[k]) return 1;
    return 0;
}
int concurrent(const int *va, const int *vb, int n) {
    return !happens_before(va, vb, n);
}
```
```c solution
int happens_before(const int *va, const int *vb, int n) {
    int strictly = 0;
    for (int k = 0; k < n; k++) {
        if (va[k] > vb[k]) return 0;        /* a knows something b doesn't: not before b */
        if (va[k] < vb[k]) strictly = 1;    /* b has seen more in at least one component */
    }
    return strictly;                         /* all <= and not all equal */
}
int concurrent(const int *va, const int *vb, int n) {
    return !happens_before(va, vb, n) && !happens_before(vb, va, n);
}
```
```c tests
int main(void) {
    int a[3] = {2, 0, 0}, b[3] = {2, 1, 0}, c[3] = {0, 1, 0}, d[3] = {3, 0, 0};
    CHECK_INT(happens_before(a, b, 3), 1);      /* b saw a's work and did more */
    CHECK_INT(happens_before(b, a, 3), 0);
    CHECK_INT(happens_before(a, a, 3), 0);      /* an event doesn't happen before itself */
    CHECK_INT(happens_before(c, d, 3), 0);
    CHECK_INT(concurrent(c, d, 3), 1);          /* unsynchronised: a write in either is a race */
    CHECK_INT(concurrent(a, b, 3), 0);
    CHECK_INT(concurrent(d, b, 3), 1);
    return CM_DONE();
}
```
- **L4** If a's clock is ahead of b's in any component, a includes knowledge that b doesn't have, so a can't have happened before b. The starter returned "before" as soon as any single component was smaller, ignoring components that were larger.
- **L5–L7** All components ≤, and at least one strictly smaller: a happens before b. Equal clocks are the same event, not "before".
- **L9–L10** Concurrent means unordered in both directions. Two conflicting accesses with concurrent clocks are exactly what TSan reports as a data race. The starter called every non-"before" pair concurrent, including pairs where b happens before a.
:::

## 13.4 Reproducible results

Floating-point addition is not associative, so a parallel sum depends on how it's grouped: with `reduction(+:s)` the result changes with the thread count (and possibly with scheduling). For regression testing, debugging, and some scientific requirements, you want **bit-identical** results regardless of the number of threads. The standard technique: decouple the grouping from the thread count.

- Split the data into a **fixed number of blocks** (independent of the thread count); sum each block serially in index order; store the partial sums in an array; add the partial sums in a fixed order.
- Any scheduling of the blocks over threads then gives the same result.
- For results independent even of the block count and machine, use compensated (Kahan/Neumaier) summation within blocks, or exact methods (superaccumulators, binned summation as in the ReproBLAS library).

:::exercise A sum that doesn't depend on the thread count
`repro_sum(x, n, T)` must return exactly the same bits for any number of threads T. The starter uses a plain `reduction`, whose grouping depends on T. Rewrite it with a fixed number of blocks (`NB = 64`), each summed serially in order into `part[b]`, and the parts added in order.
```c starter
#include <omp.h>
double repro_sum(const double *x, long n, int T) {
    double s = 0;
    #pragma omp parallel for reduction(+:s) num_threads(T)
    for (long i = 0; i < n; i++) s += x[i];
    return s;
}
```
```c solution
#include <omp.h>
enum { NB = 64 };
double repro_sum(const double *x, long n, int T) {
    double part[NB];
    #pragma omp parallel for num_threads(T) schedule(dynamic)
    for (int b = 0; b < NB; b++) {                      /* any thread may take any block */
        long lo = n * b / NB, hi = n * (b + 1) / NB;
        double s = 0;
        for (long i = lo; i < hi; i++) s += x[i];      /* fixed order inside the block */
        part[b] = s;
    }
    double s = 0;
    for (int b = 0; b < NB; b++) s += part[b];         /* fixed order across blocks */
    return s;
}
```
```c tests
#include <stdlib.h>
int main(void) {
    long n = 100000;
    double *x = malloc(n * sizeof(double));
    for (long i = 0; i < n; i++)
        x[i] = (i % 3 ? 1.0 : -1.0) / (1 + i % 977) * (i % 7 == 0 ? 1e8 : 1.0);   /* order-sensitive data */
    double s1 = repro_sum(x, n, 1);
    int same = 1;
    for (int T = 2; T <= 4; T++) if (repro_sum(x, n, T) != s1) same = 0;
    CHECK(same);                                        /* bit-identical for 1, 2, 3, 4 threads */
    CHECK_DBL(s1, 3708559875.755, 1e-3);
    free(x);
    return CM_DONE();
}
```
- **L2** The number of blocks is a constant, not the number of threads: this is what makes the grouping of the additions independent of T.
- **L5–L11** Blocks are distributed dynamically (to show that even the assignment doesn't matter), but each block is summed serially in index order into its own slot `part[b]`; no slot is shared, so there is no race.
- **L12–L13** The 64 partial sums are added by one thread in block order: the same sequence of additions for any T. With the starter's reduction, the four thread counts gave four different results in the last 4–5 digits for this data.
:::

## 13.5 Stack overflows

Each OpenMP thread has its own stack. The initial thread's stack is usually set by `ulimit -s` (often 8 MB), and the threads created by the runtime get a size chosen by the runtime (`OMP_STACKSIZE`, e.g. `OMP_STACKSIZE=64M`; GCC's default is the system's pthread default). Large automatic arrays inside parallel regions, `private` copies of large arrays, and deep recursion in tasks can overflow these stacks: the program crashes with a segmentation fault that appears only with OpenMP enabled, sometimes only with more threads. Prefer heap allocation for anything larger than a few hundred kilobytes.

:::exercise A big scratch array
Each thread needs a 16 MB scratch array (2 Mi doubles) inside a parallel region. The starter declares it on the thread's stack, which overflows the threads' default stacks and crashes. Allocate it on the heap instead, and free it.
```c starter
#include <omp.h>
#define M (2 * 1024 * 1024)
double scratch_work(int T) {
    double total = 0;
    #pragma omp parallel num_threads(T) reduction(+:total)
    {
        double scratch[M];
        for (long i = 0; i < M; i++) scratch[i] = i * 0.5;
        total += scratch[M - 1];
    }
    return total;
}
```
```c solution
#include <omp.h>
#include <stdlib.h>
#define M (2 * 1024 * 1024)
double scratch_work(int T) {
    double total = 0;
    #pragma omp parallel num_threads(T) reduction(+:total)
    {
        double *scratch = malloc(M * sizeof(double));     /* 16 MB on the heap, one per thread */
        for (long i = 0; i < M; i++) scratch[i] = i * 0.5;
        total += scratch[M - 1];
        free(scratch);
    }
    return total;
}
```
```c tests
int main(void) {
    CHECK_DBL(scratch_work(2), 2 * (2 * 1024 * 1024 - 1) * 0.5, 1e-6);
    CHECK_DBL(scratch_work(3), 3 * (2 * 1024 * 1024 - 1) * 0.5, 1e-6);
    return CM_DONE();
}
```
- **L8** `malloc` takes the 16 MB from the heap, which has no such limit; each thread allocates its own block (the pointer is private because it's declared inside the region). The starter's `double scratch[M]` put 16 MB on each thread's stack: the worker threads' stacks are smaller than that, so the program crashed with a segmentation fault before printing anything.
- **L9–L10** The work is unchanged.
- **L11** Free the memory inside the region, by the thread that allocated it.
:::

## 13.6 Profiling and hardware counters

**Measure before optimising.** Tools, from simple to comprehensive:

| Tool | What it gives |
|---|---|
| `omp_get_wtime()` timers | time of regions you choose |
| `perf stat -e cycles,instructions,cache-misses,…` | hardware counters for the whole run: IPC, cache and TLB misses, branch mispredictions |
| `perf record` / `perf report` (or `gprof`) | where time is spent, by function and line (sampling) |
| **likwid-perfctr** | per-thread FLOP/s, memory bandwidth, cache traffic using predefined groups (`-g MEM_DP`, `-g FLOPS_DP`); `likwid-pin` for binding |
| Intel VTune, AMD uProf | hotspots, threading efficiency (spin and overhead time), memory access analysis, roofline |
| Score-P + Scalasca/Cube/Vampir, TAU, HPCToolkit | traces and profiles of OpenMP regions, barriers, tasks (and MPI): imbalance and waiting time per region |

**Reading a profile.** For each parallel region, compare the time inside the work with the time threads spend **waiting** (at barriers, in locks, idle at the end of an imbalanced loop) and the time in **serial** code between regions. Typical findings and their remedies:

- large serial time → parallelise more code (Amdahl), including initialisation and I/O;
- barrier waiting with uneven per-thread work → load imbalance: change the schedule or decomposition;
- time in locks, atomics, critical sections → contention: privatise;
- low IPC with high cache misses and bandwidth near the machine's limit → memory-bound: improve locality, use the roofline;
- bandwidth far below the machine limit with many threads → NUMA placement or binding problems;
- runtime functions (`gomp_*`, `__kmp_*`) high in the profile → too many small regions or tasks.

:::exercise Estimate the serial fraction from measurements
Measured run times `t[k]` on `p[k]` threads follow Amdahl's law: t(p) = a + b/p, where a is the serial time and b the parallelisable time. Write `double serial_fraction(const int *p, const double *t, int m)` that fits a and b by least squares (a linear regression of t on x = 1/p) and returns s = a / (a + b).
```c starter
double serial_fraction(const int *p, const double *t, int m) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int k = 0; k < m; k++) {
        double x = p[k];
        sx += x; sy += t[k]; sxx += x * x; sxy += x * t[k];
    }
    double b = (m * sxy - sx * sy) / (m * sxx - sx * sx);
    double a = (sy - b * sx) / m;
    return a / (a + b);
}
```
```c solution
double serial_fraction(const int *p, const double *t, int m) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int k = 0; k < m; k++) {
        double x = 1.0 / p[k];                         /* t = a + b * (1/p): linear in 1/p */
        sx += x; sy += t[k]; sxx += x * x; sxy += x * t[k];
    }
    double b = (m * sxy - sx * sy) / (m * sxx - sx * sx);   /* slope: parallel part */
    double a = (sy - b * sx) / m;                           /* intercept: serial part */
    return a / (a + b);                                     /* fraction of the 1-thread time */
}
```
```c tests
int main(void) {
    int p[5] = {1, 2, 4, 8, 16};
    double t[5];
    for (int k = 0; k < 5; k++) t[k] = 10.0 * (0.05 + 0.95 / p[k]);     /* exact Amdahl, s = 0.05 */
    CHECK_DBL(serial_fraction(p, t, 5), 0.05, 1e-12);
    double t2[5] = {100.0, 52.0, 27.5, 15.0, 9.0};                       /* measured, noisy */
    CHECK_DBL(serial_fraction(p, t2, 5), 0.0322, 2e-3);
    return CM_DONE();
}
```
- **L4** Amdahl's time is a straight line in x = 1/p (intercept a: serial time, slope b: parallel time). The starter used x = p, fitting a quantity that isn't linear at all.
- **L5** Accumulate the sums for the least-squares formulas.
- **L7–L8** The standard closed form of linear regression: slope b = (m·Σxy − Σx·Σy)/(m·Σx² − (Σx)²) and intercept a = (Σy − b·Σx)/m.
- **L9** At p = 1 the time is a + b, of which a is serial. For the noisy measurements of the second test, the fit gives s ≈ 3.2%, a Karp–Flatt-style estimate that uses all measurements at once instead of one per thread count.
:::

## 13.7 A tuning checklist, in the right order

1. **Algorithm and problem size**: an O(n log n) method beats any parallelisation of an O(n²) one.
2. **Serial efficiency**: compiler flags, vectorisation (Module 10), memory layout and locality (Module 9). Parallel speedups measured against a slow serial code are worthless.
3. **Parallel coverage**: is everything that takes time parallel? (Amdahl, Module 2.)
4. **Load balance**: schedules, decomposition (Module 6).
5. **Synchronisation and sharing**: fewer barriers, privatised updates, no false sharing (Modules 7, 9).
6. **Memory placement and affinity**: first touch, binding (Module 9).
7. **Thread count and hardware threads**: sometimes fewer threads than cores is fastest for memory-bound codes (less contention), sometimes SMT helps latency-bound codes.
8. **Re-measure after every change**, keep the best, and record what you did.

Typical costs of OpenMP operations, from microbenchmarks such as the EPCC OpenMP suite (orders of magnitude on a modern 2-socket node; few threads at the low end, a full node at the high end):

| Operation | Cost |
|---|---|
| `parallel` region (fork + join) | 1–10 µs |
| barrier | 0.2–5 µs |
| `for` with static schedule (incl. barrier) | 0.5–5 µs |
| `dynamic` chunk | 0.05–0.5 µs per chunk |
| `single`, `critical` (uncontended / contended) | 0.1–1 µs / up to 10 µs |
| `atomic` (uncontended / contended) | 10–20 ns / 100+ ns |
| `reduction` (in a `for`) | a barrier plus a combination step |
| task creation and execution | 0.1–1 µs |

## Review quiz

:::quiz single
A program gives correct results with `OMP_NUM_THREADS=1` and wrong, varying results with 4 threads. What is the most likely class of bug?
- [ ] A compiler bug
- [x] A data race (or another missing synchronisation)
- [ ] Stack overflow
- [ ] An algorithmic error
> Run-to-run variation with more than one thread is the signature of a race.
:::

:::quiz multi
Which statements about ThreadSanitizer are true?
- [x] It reports races that actually occurred in the executed run
- [x] It slows the program down by roughly an order of magnitude
- [ ] It proves the absence of races in all possible executions
- [x] With GCC's libgomp it can report false positives, because the runtime's synchronisation isn't instrumented
> LLVM's Archer integrates OpenMP's synchronisation semantics via OMPT.
:::

:::quiz single
A program hangs. `gdb` shows three threads waiting in a barrier function and one thread inside `omp_set_lock`. What is your first hypothesis?
- [ ] A data race
- [x] The fourth thread is waiting for a lock held by one of the others, which in turn waits at the barrier: a barrier reached while holding a lock (or a lock never released)
- [ ] Stack overflow
- [ ] False sharing
> Never wait at a barrier while holding a lock that another thread needs to reach that barrier.
:::

:::quiz multi
Which of these produce bit-identical sums for any thread count?
- [ ] `reduction(+:s)` with schedule(static)
- [x] Partial sums over a fixed number of blocks, combined in a fixed order
- [x] Exact (superaccumulator) summation
- [ ] Atomic additions into a shared double
> Atomic additions happen in timing-dependent order.
:::

:::quiz single
A code crashes with a segmentation fault inside a parallel region only when more than one thread is used. The region declares `double tmp[1000000];`. What is the likely cause?
- [ ] A data race on tmp
- [x] The 8 MB array overflows the stack of the runtime-created threads
- [ ] tmp is shared
- [ ] A compiler bug
> Allocate on the heap or raise OMP_STACKSIZE.
:::

:::quiz multi
Which profile observations point to load imbalance?
- [x] Large waiting time at the implicit barrier at the end of a loop, concentrated on some threads
- [x] Per-thread work counts that differ strongly
- [ ] High time in `omp_set_lock`
- [ ] Many cache misses with uniform per-thread time
> Lock time indicates contention; cache misses indicate memory behaviour.
:::

:::quiz single
Why should you optimise serial efficiency before measuring parallel speedup?
- [ ] Because parallel code can't be vectorised
- [x] Because a slow serial baseline inflates the speedup and hides that the absolute performance is poor; optimising the serial code may also change the bottleneck (e.g. make it memory-bound)
- [ ] Because OpenMP disables optimisations
- [ ] It doesn't matter
> Report absolute performance (time, FLOP/s, bandwidth) alongside speedups.
:::

:::quiz multi
Which tools give per-thread hardware-counter data such as memory bandwidth or FLOP rate?
- [x] likwid-perfctr
- [x] Intel VTune / AMD uProf
- [x] perf stat (per CPU or per thread with appropriate options)
- [ ] gdb
> Debuggers inspect state; profilers and counter tools measure behaviour.
:::

:::quiz single
In a vector-clock race detector, two writes to the same location by different threads are reported when:
- [ ] Both clocks are equal
- [x] Neither event's clock happens before the other's (they are concurrent)
- [ ] One clock is larger in every component
- [ ] The threads used different locks
> Ordering by synchronisation makes conflicting accesses legal; concurrency makes them a race.
:::

:::quiz single
What does running a program with `OMP_NUM_THREADS=16` on a 2-core machine help with when debugging?
- [ ] Speed
- [x] It changes and multiplies thread interleavings (more preemption), making intermittent races appear more often
- [ ] It removes races
- [ ] It enables TSan
> Oversubscription is bad for performance but useful for exposing timing-dependent bugs.
:::

:::quiz multi
Which bugs does `default(none)` help find at compile time?
- [x] A temporary variable declared outside the region and accidentally shared
- [x] A forgotten reduction variable
- [ ] A barrier inside a conditional
- [ ] False sharing
> default(none) forces a decision for every variable from outside the region; control-flow and performance problems need other tools.
:::

:::quiz single
In the EPCC-style cost table, roughly how much does creating and executing one OpenMP task cost?
- [ ] 1 ns
- [ ] 10 ns
- [x] 0.1–1 µs
- [ ] 1 ms
> Hence tasks should do at least tens of microseconds of work.
:::

## Challenge questions

1. **The bug that appears once in 50 runs.** A code produces a wrong final energy in about 2% of runs with 32 threads, never with 1. TSan reports nothing on your 4-thread test case. What do you do?

:::answer Answer
TSan only finds races that occur in the run it watches, and some races need particular interleavings or more threads, or happen in code paths that the small test doesn't reach. Steps: (1) run TSan (or Archer, if available, to avoid false positives) with the production input or a reduced input that still exercises all parallel paths, with more threads (16–32, even if oversubscribed), several times; (2) add `default(none)` to all parallel regions touched by the energy computation and review every shared variable; (3) check for `nowait` clauses, hidden shared state in functions called from parallel loops (static locals, library calls with internal state), and reductions implemented by hand; (4) make the problem appear more often: `schedule(dynamic,1)`, oversubscription, inserting small random delays (`usleep`) in suspect regions under a debug flag; (5) bisect by serialising regions with `if(0)` until the failure rate drops to zero.
:::

2. **The slower-with-more-threads code.** A loop runs in 1.0 s with 1 thread, 0.6 s with 2, 0.5 s with 4 and 0.9 s with 16 threads on a 16-core node. List the hypotheses and the measurements that would distinguish them.

:::answer Answer
Hypotheses: (a) memory bandwidth saturation: time flattens but shouldn't increase much; measure bandwidth with likwid-perfctr `-g MEM` at each thread count; if it plateaus near the node's STREAM value, the loop is memory-bound. (b) Synchronisation/contention (atomic, critical, lock in the loop): time increases with threads; profile shows time in runtime lock functions; perf shows many cache-line transfers (HITM events). (c) False sharing: increases with threads; check per-thread arrays written in the loop (perf c2c finds contended cache lines). (d) Poor NUMA placement or no binding at 16 threads spanning two sockets: check placement with `OMP_DISPLAY_AFFINITY` and `numastat`; compare serial vs parallel initialisation. (e) Region/scheduling overhead with small loops: profile shows time in `gomp_` functions; the loop's per-iteration work is tiny. Each hypothesis has a distinct signature, so measure before changing code.
:::

3. **Is the speedup real?** A paper reports a 60× speedup on 64 cores against "the serial version", which was compiled with `-O0`. What is wrong, and what should be reported?

:::answer Answer
`-O0` disables register allocation, vectorisation and most optimisations: the serial baseline is artificially slow (often 3–10× slower than `-O2`/`-O3`), so the speedup is inflated and says nothing about the parallel efficiency of a well-optimised code. Report: the baseline compiled with the same optimisation flags (ideally the best serial implementation), absolute times, and absolute performance metrics (GFLOP/s, GB/s compared with the machine's peak and STREAM bandwidth), the hardware, compiler versions and flags, thread placement, and the problem size. A speedup curve without absolute numbers can't be judged.
:::

## Plan your project: debug and tune a broken program

You are given `stats.c`, a program that computes, for 10⁶ samples, (1) the histogram of values into 64 bins, (2) the mean and the maximum, and (3) a "normalised score" per sample. It has four bugs that a reviewer found:

1. the histogram is updated by all threads without synchronisation (a race);
2. a temporary used inside the main loop is declared outside the region (shared: a race);
3. the maximum is computed with `if (v > max) max = v;` on a shared variable (a race);
4. per-thread counters of "large" samples are stored in an array `big[thread]` updated in the loop (false sharing).

Fix the program step by step and check each step:

- **Step A**: fix the correctness bugs (1–3): array reduction for the histogram, declare the temporary inside the loop, `reduction(max:…)`. Check the results against a serial reference and run with different thread counts.
- **Step B**: fix the performance bug (4): local counter, written once.
- **Step C**: make the mean reproducible across thread counts (fixed blocks), and verify bit-identical output for 1–4 threads.

**What to report**: for the buggy and fixed versions, whether the results match the serial reference, and the timings.

**Extensions**: run the buggy version under ThreadSanitizer and map each report to a bug; measure the false-sharing fix on a real multi-core node; add `default(none)` and see which bugs the compiler alone would have found.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define N 1000000
#define NBINS 64
static double v[N], score[N];

/* ---------- the original program, with its four bugs ---------- */
static void buggy(long hist[NBINS], double *mean, double *vmax, long *nbig) {
    long big[16] = {0};                                 /* bug 4: per-thread counters side by side */
    double sum = 0, mx = 0, t;                          /* bug 2: t shared by all threads */
    memset(hist, 0, NBINS * sizeof(long));
    #pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < N; i++) {
        t = v[i] * v[i];
        score[i] = sqrt(t) / (1.0 + t);
        hist[(int)(v[i] * NBINS)]++;                    /* bug 1: unsynchronised histogram */
        if (v[i] > mx) mx = v[i];                       /* bug 3: racy maximum */
        if (v[i] > 0.9) big[omp_get_thread_num()]++;
        sum += v[i];
    }
    *mean = sum / N; *vmax = mx;
    *nbig = 0; for (int k = 0; k < 16; k++) *nbig += big[k];
}

/* ---------- the fixed program ---------- */
enum { NBLK = 64 };
static void fixed(long hist[NBINS], double *mean, double *vmax, long *nbig) {
    double mx = 0, part[NBLK];
    long nb = 0, h[NBINS] = {0};
    #pragma omp parallel for reduction(+:h[:NBINS], nb) reduction(max:mx)   /* fixes 1, 3 and 4 */
    for (long i = 0; i < N; i++) {
        double t = v[i] * v[i];                         /* fix 2: t is private */
        score[i] = sqrt(t) / (1.0 + t);
        h[(int)(v[i] * NBINS)]++;
        if (v[i] > mx) mx = v[i];
        if (v[i] > 0.9) nb++;                           /* fix 4: counted in a private copy */
    }
    #pragma omp parallel for                            /* reproducible mean: fixed blocks */
    for (int b = 0; b < NBLK; b++) {
        long lo = (long)N * b / NBLK, hi = (long)N * (b + 1) / NBLK;
        double s = 0;
        for (long i = lo; i < hi; i++) s += v[i];
        part[b] = s;
    }
    double sum = 0;
    for (int b = 0; b < NBLK; b++) sum += part[b];
    memcpy(hist, h, sizeof h);
    *mean = sum / N; *vmax = mx; *nbig = nb;
}

static int same(const long *a, const long *b) { return memcmp(a, b, NBINS * sizeof(long)) == 0; }

int main(void) {
    unsigned s = 1;
    for (long i = 0; i < N; i++) { s = s * 1103515245u + 12345u; v[i] = (s >> 8) / 16777216.0; }  /* [0,1) */
    long href[NBINS] = {0}, nref = 0; double mref = 0, xref = 0;
    for (long i = 0; i < N; i++) {                      /* serial reference */
        href[(int)(v[i] * NBINS)]++; mref += v[i]; if (v[i] > xref) xref = v[i]; if (v[i] > 0.9) nref++;
    }
    mref /= N;
    printf("serial reference: mean %.17g  max %.9f  big %ld\n\n", mref, xref, nref);
    for (int version = 0; version < 2; version++) {
        printf("%s version:\n", version ? "fixed" : "buggy");
        for (int T = 1; T <= 4; T++) {
            omp_set_num_threads(T);
            long h[NBINS], nbig; double mean, mx;
            double t0 = omp_get_wtime();
            for (int rep = 0; rep < 5; rep++) (version ? fixed : buggy)(h, &mean, &mx, &nbig);
            double dt = (omp_get_wtime() - t0) / 5;
            printf("  %d threads: hist %s, max %s, big %s, mean %.17g  (%.1f ms)\n", T,
                   same(h, href) ? "ok   " : "WRONG", mx == xref ? "ok   " : "WRONG",
                   nbig == nref ? "ok   " : "WRONG", mean, dt * 1e3);
        }
    }
    return 0;
}
```
- **L6–L8** One million samples in [0, 1) and a score per sample.
- **L11–L26** The original code. Its four bugs: `big[16]` puts every thread's counter in the same two cache lines (L12, bug 4, false sharing on L21); the temporary `t` is declared outside the region, so it is shared and threads overwrite each other's value between L17 and L18 (bug 2); the histogram is incremented by all threads without synchronisation (L19, bug 1); the maximum is read and written by all threads (L20, bug 3). Only the sum has a reduction (L15).
- **L29–L52** The fixed code. One `parallel for` (L33) with an array-section reduction for the histogram (fix 1), a sum reduction for the count of large samples (fix 4: each thread counts in a private copy, no shared cache line), and a max reduction (fix 3). `t` is declared inside the loop (L35, fix 2). The mean is computed separately over 64 fixed blocks combined in order (L41–L49), so it is bit-identical for any thread count (Step C).
- **L54** Compares two histograms exactly.
- **L57–L63** Generate the samples with a linear congruential generator and compute the serial reference results.
- **L65–L77** Run both versions with 1–4 threads (5 repetitions each, average time) and check every result against the reference.

Output on the course's runner:

```text
serial reference: mean 0.50001180330389738  max 0.999999106  big 100211

buggy version:
  1 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (3.6 ms)
  2 threads: hist WRONG, max ok   , big ok   , mean 0.50001180330389738  (5.2 ms)
  3 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (3.7 ms)
  4 threads: hist WRONG, max ok   , big ok   , mean 0.50001180330389738  (4.3 ms)
fixed version:
  1 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (1.9 ms)
  2 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (1.5 ms)
  3 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (1.7 ms)
  4 threads: hist ok   , max ok   , big ok   , mean 0.50001180330389738  (1.7 ms)
```

**Read the buggy results carefully: most of them look fine.** Of the three races, only the histogram race produced a wrong result, and not even every time (3 threads happened to be correct in this run, because the runner rarely ran the threads at the same instant). The racy maximum was correct in every run: two threads must be updating it at almost the same moment *and* with values in the wrong order to lose the true maximum, which is rare. The shared temporary `t` (bug 2) silently corrupted some `score` values that this program never checks. And the false-sharing bug (4) is not a correctness bug at all. **Testing alone does not prove the absence of races**: three of the four bugs pass every check here. Code review, `default(none)` and race detectors (which flag a race whenever the conflicting accesses happen, whether or not they change the result) are essential.

**Performance**: on a dedicated 2-core machine the buggy version takes 20 ms with 2 threads (8 times slower than its 1-thread run of 2.6 ms), because every histogram increment and every `big[t]++` moves a contended cache line between the cores; the fixed version takes 1.5 ms. On the runner the threads mostly take turns, so contention is mild and the difference is smaller (5.2 vs 1.5 ms), but the fixed version is still faster with every thread count.

**Reproducibility**: the means are identical here for every version and thread count (the values are all in [0, 1), so reordering the additions doesn't change the rounding at the printed precision for this data). The fixed-block mean guarantees this for any data, as the exercise in section 13.4 showed with data where the plain reduction did change.

**With ThreadSanitizer** (on a machine where it works), the buggy function produces reports for `hist`, `t` and `mx` on the first run, whatever the results: that is why race detectors belong in every OpenMP project's test suite.
:::
