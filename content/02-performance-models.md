---
title: "Measuring and Modelling Parallel Performance"
part: Part I · Foundations of Parallel Computing
focus: ★★★ Core
time: 11 h
summary: How to measure parallel programs honestly and how to predict what they can achieve. Wall-clock versus CPU time, timer resolution, warm-up, repetitions and noise; speedup, efficiency and cost; Amdahl's law and its limit; Gustafson's law, strong and weak scaling and how to present scaling results; the Karp–Flatt metric; the work–span model, parallelism and Brent's bound; the roofline model and arithmetic intensity; load imbalance and overheads. Project - a scaling study of three kernels (compute-bound, memory-bound, partly serial) with speedup, efficiency, Karp–Flatt analysis and roofline interpretation.
---

"It runs faster with more threads" is not a performance analysis. This module gives you the vocabulary and the models that the rest of the course uses: how to time a parallel program so that the numbers mean something, how to express its scalability, and three models that predict the best you can hope for: **Amdahl/Gustafson** (serial fractions), **work–span** (dependencies) and the **roofline** (hardware limits). With them you can tell, for any program, whether it's limited by serial code, by load imbalance, by memory bandwidth or by communication, and therefore what to fix.

## 2.1 Timing a parallel program

Use **wall-clock time** (elapsed real time), not CPU time. The C function `clock()` returns the CPU time consumed by **all threads of the process together**, so a program that runs twice as fast on two threads reports *the same or more* CPU time. This is one of the most common mistakes in parallel benchmarking:

```c perf
#include <stdio.h>
#include <time.h>
#include <omp.h>

int main(void) {
    const long n = 400000000;
    for (int t = 1; t <= 2; t++) {
        clock_t c0 = clock();
        double w0 = omp_get_wtime();
        double s = 0;
        #pragma omp parallel for reduction(+:s) num_threads(t)
        for (long i = 1; i <= n; i++) s += 1.0 / i;
        double wall = omp_get_wtime() - w0;
        double cpu = (double)(clock() - c0) / CLOCKS_PER_SEC;
        printf("%d thread(s): wall %.3f s, CPU (clock) %.3f s, sum %.6f\n", t, wall, cpu, s);
    }
    return 0;
}
```

With two threads the wall time halves while the CPU time stays about the same: the work is the same, it's just done by two cores at once. Good timers:

| Timer | Where | Notes |
|---|---|---|
| `omp_get_wtime()` | OpenMP | wall-clock seconds as a `double`; resolution `omp_get_wtick()` |
| `MPI_Wtime()` | MPI | wall-clock seconds; per process (clocks of different nodes are not synchronised unless `MPI_WTIME_IS_GLOBAL`) |
| `clock_gettime(CLOCK_MONOTONIC, …)` | POSIX | nanosecond resolution, never jumps backwards |
| `clock()`, `time()` | C library | CPU time for all threads / one-second resolution: avoid |

Rules for trustworthy measurements:

1. **Measure long enough.** Timer resolution and the cost of calling the timer must be negligible: time at least milliseconds, or repeat a short operation many times inside the timed region.
2. **Warm up.** The first execution pays for page faults (memory being physically allocated), cold caches, thread creation (OpenMP creates its thread pool at the first parallel region) and lazy initialisation (MPI connection set-up). Discard it, or run the kernel once before timing.
3. **Repeat and report the spread.** Machines are noisy (other processes, frequency changes, interrupts). Report the **minimum** (closest to what the code can do) or the **median** (typical), and the number of repetitions. Shared systems, like the course's runner, are especially noisy.
4. **Make the work observable.** Use the result (print a checksum), or the compiler may delete the computation.
5. **For MPI, synchronise before timing and take the maximum.** A parallel phase is finished when the *slowest* process is finished: `MPI_Barrier`, then time, then reduce the times with `MPI_MAX`.
6. **Fix the environment**: number of threads, thread placement (`OMP_PROC_BIND`, `OMP_PLACES`), CPU frequency if you can. Write it down with the results.

:::quiz single
A program takes 8.0 s on one thread and 2.1 s on four threads, but `clock()` reports 8.4 s for the four-thread run. What happened?
- [ ] The program is slower with four threads
- [x] `clock()` adds up the CPU time of all four threads; the wall-clock time is the one that improved
- [ ] The timer overflowed
- [ ] Four threads did twice the work
> 4 threads × about 2.1 s ≈ 8.4 s of CPU time. The extra 0.4 s over the serial run is parallel overhead.
:::

:::quiz multi
Which practices make a benchmark more trustworthy?
- [x] Running the kernel once before timing it
- [x] Repeating the measurement and reporting the minimum or median
- [x] Printing a value computed from the results
- [ ] Timing a single call of a 5 µs function with a 1 ms resolution timer
- [x] In MPI, timing up to the moment the slowest process finishes
> The fourth option measures mostly timer noise. Repeat short operations many times inside one timed region.
:::

## 2.2 Speedup, efficiency and cost

For a fixed problem, let *T₁* be the time on one processor (ideally the **best serial program**, not the parallel program run with one thread) and *T_P* the time on *P* processors. Then:

- **Speedup** *S(P) = T₁ / T_P*. Ideal (linear) speedup is *S = P*.
- **Parallel efficiency** *E(P) = S(P) / P* (between 0 and 1, or 0–100%). It is the fraction of the processors' time spent usefully.
- **Cost** *C(P) = P · T_P* (processor-seconds). A parallel program is *cost-optimal* if its cost is proportional to *T₁*, i.e. if its efficiency stays bounded away from zero.
- **Overhead** *T_o = P·T_P − T₁*: all the time spent on things the serial program doesn't do (waiting, communicating, extra computation, idling).

Speedup measured against the parallel code on one thread (**relative speedup**) can look better than speedup against the best serial code (**absolute speedup**), because the parallel version may carry overheads even on one thread. Report which one you use.

**Superlinear speedup** (S > P) happens, almost always for one reason: with P processors, each processor's share of the data is smaller and suddenly **fits in its cache** (or, for MPI, the aggregated memory avoids swapping). Search algorithms that stop early can also be superlinear. It is not a free lunch: it means the serial run was penalised by the memory hierarchy.

:::quiz single
A program runs in 120 s on 1 core and 5 s on 32 cores. What are its speedup and efficiency?
- [ ] Speedup 32, efficiency 100%
- [x] Speedup 24, efficiency 75%
- [ ] Speedup 24, efficiency 24%
- [ ] Speedup 6, efficiency 19%
> S = 120 / 5 = 24; E = 24 / 32 = 0.75.
:::

:::quiz multi
Which can cause superlinear speedup?
- [x] Each process's part of the data fits in its cache, while the whole data set didn't fit in one cache
- [x] The combined memory of many nodes avoids paging to disk
- [ ] Adding threads increases the clock frequency
- [x] A parallel search finds a solution early in one process's part of the search space
> All of these change the amount or cost of work, not the parallelism itself.
:::

:::exercise Speedup, efficiency and overhead
Given the serial time `t1` and parallel time `tp` on `p` processors, fill in a `Perf` struct with the speedup, the efficiency (a fraction, not a percentage), the cost `p * tp` and the total overhead `p * tp - t1`.
```c starter
typedef struct { double speedup, efficiency, cost, overhead; } Perf;

Perf analyse(double t1, double tp, int p) {
    Perf r;
    r.speedup = tp / t1;
    r.efficiency = r.speedup * p;
    r.cost = p * tp;
    r.overhead = r.cost - tp;
    return r;
}
```
```c solution
typedef struct { double speedup, efficiency, cost, overhead; } Perf;

Perf analyse(double t1, double tp, int p) {
    Perf r;
    r.speedup = t1 / tp;               /* how many times faster */
    r.efficiency = r.speedup / p;      /* fraction of the ideal speedup */
    r.cost = p * tp;                   /* processor-seconds used */
    r.overhead = r.cost - t1;          /* time spent beyond the useful serial work */
    return r;
}
```
```c tests
int main(void) {
    Perf r = analyse(120, 5, 32);
    CHECK_DBL(r.speedup, 24, 1e-12);
    CHECK_DBL(r.efficiency, 0.75, 1e-12);
    CHECK_DBL(r.cost, 160, 1e-12);
    CHECK_DBL(r.overhead, 40, 1e-12);
    r = analyse(10, 10, 1);
    CHECK_DBL(r.speedup, 1, 1e-12);
    CHECK_DBL(r.overhead, 0, 1e-12);
    r = analyse(100, 20, 4);                 /* superlinear runs give efficiency > 1 */
    CHECK_DBL(r.efficiency, 1.25, 1e-12);
    CHECK_DBL(r.overhead, -20, 1e-12);
    return CM_DONE();
}
```
- **L5** Speedup is old time over new time; the starter had it upside down (giving 0.04 instead of 24).
- **L6** Efficiency divides the speedup by the number of processors; multiplying (the starter) gives nonsense like 768.
- **L7–L8** The cost is the total processor time; subtracting the serial time leaves the overhead. Here 32 processors spend 160 processor-seconds to do 120 seconds of work: 40 processor-seconds went to waiting, communication or extra work. A negative overhead is the signature of superlinear speedup.
:::

## 2.3 Amdahl's law

Suppose a fraction *s* of the serial run time is inherently serial and the rest, *1 − s*, parallelises perfectly. On *P* processors:

*T_P = s·T₁ + (1 − s)·T₁ / P*, so **S(P) = 1 / (s + (1 − s)/P)** and, as P → ∞, **S → 1/s**.

With 5% serial code the speedup can never exceed 20, even on a million cores, and on 64 cores it is only about 15 (efficiency 24%). Amdahl's law (1967) explains why the serial parts of a program (input reading, initialisation, a serial solver phase, output) dominate at scale, and why you must parallelise *everything*, including I/O.

:::widget amdahl p=95 n=32
:::

A useful rearrangement: to reach an efficiency *E* on *P* processors, the serial fraction must satisfy *s ≤ (1/E − 1)/(P − 1)*. For 80% efficiency on 1000 processors, *s* must be below 0.025%.

:::quiz single
10% of a program is serial. What is the largest speedup it can ever achieve, however many processors are used?
- [ ] 9
- [x] 10
- [ ] 90
- [ ] Unlimited
> S(∞) = 1/s = 1/0.1 = 10.
:::

:::quiz single
Using Amdahl's law with s = 0.05, what is the speedup on 16 processors?
- [ ] 16
- [x] about 9.1
- [ ] about 12.3
- [ ] 20
> 1 / (0.05 + 0.95/16) = 1 / 0.109375 ≈ 9.14.
:::

:::exercise Amdahl's law
Write `double amdahl(double s, int p)` returning the predicted speedup on `p` processors for serial fraction `s`, and `int max_procs(double s, double e)` returning the **largest** number of processors for which the predicted efficiency is still at least `e` (assume 0 < s < 1, 0 < e ≤ 1; at least 1).
```c starter
double amdahl(double s, int p) {
    return 1.0 / (s + (1 - s) * p);
}
int max_procs(double s, double e) {
    int p = 1;
    while (amdahl(s, p) / p >= e) p++;
    return p;
}
```
```c solution
double amdahl(double s, int p) {
    return 1.0 / (s + (1 - s) / p);           /* serial part + parallel part shared by p */
}
int max_procs(double s, double e) {
    int p = 1;
    while (amdahl(s, p + 1) / (p + 1) >= e) p++;   /* stop before efficiency drops below e */
    return p;
}
```
```c tests
int main(void) {
    CHECK_DBL(amdahl(0.05, 1), 1.0, 1e-12);
    CHECK_DBL(amdahl(0.05, 16), 9.142857142857, 1e-9);
    CHECK_DBL(amdahl(0.1, 1000000), 9.99991, 1e-4);
    CHECK_DBL(amdahl(0.0, 8), 8.0, 1e-12);
    CHECK_INT(max_procs(0.05, 0.55), 17);         /* bound 1 + (1/0.55 - 1)/0.05 = 17.4 */
    CHECK_INT(max_procs(0.01, 0.81), 24);         /* bound 24.5 */
    CHECK_INT(max_procs(0.5, 0.9), 1);
    return CM_DONE();
}
```
- **L2** The serial fraction takes `s` of the original time whatever `p` is; the parallel fraction is divided by `p`. The starter multiplied, which makes more processors *slower*.
- **L6** Efficiency `S(p)/p` decreases with `p`, so we look for the last `p` for which the efficiency is still ≥ e, by testing `p + 1` before stepping. The starter stepped past the limit and returned the first `p` that **fails**, one too many. Rearranging Amdahl's law gives the bound directly: p ≤ 1 + (1/e − 1)/s, which is 17.4 for s = 0.05 and e = 0.55, so 17 processors. (Avoid testing exactly at the boundary in your own code: floating-point rounding can put an exact boundary on either side.)
:::

## 2.4 Gustafson's law, strong and weak scaling

Amdahl assumes the **problem size is fixed** while processors are added. In practice we usually use more processors to solve **bigger problems** (finer meshes, more particles) in the same time. Gustafson (1988) observed that the serial part often stays about the same while the parallel part grows with the problem. If *s* is the serial fraction **of the parallel run time**, the **scaled speedup** is

**S(P) = s + (1 − s)·P**,

which grows linearly with P. Both laws are correct; they answer different questions, and they define the two standard ways to measure scalability:

| | **Strong scaling** | **Weak scaling** |
|---|---|---|
| What is fixed | the total problem size | the problem size **per processor** |
| Ideal result | time ∝ 1/P (speedup = P) | constant time as P grows |
| Efficiency | *T₁ / (P · T_P)* | *T₁ / T_P* (for P times the problem) |
| Governing law | Amdahl | Gustafson |
| Question answered | how fast can I solve *this* problem? | how big a problem can I solve in a given time? |

Strong scaling eventually always fails: each processor's share becomes so small that overheads (communication, synchronisation, serial parts) dominate. Weak scaling is easier to sustain but still degrades if communication or collective operations grow with P (an `MPI_Allreduce` costs ~log P).

:::widget scaling s=5
:::

**Presenting scaling results.** Plot speedup or time against P on **log–log axes** with the ideal line; also plot efficiency against P. Always state the problem size, the hardware, the number of threads/processes per node and how the timings were taken. A common pitfall: only showing speedup relative to your own slow single-core code; compare with the best known serial implementation too.

:::quiz single
In a weak-scaling experiment the per-process problem size is fixed. The run takes 10.0 s on 1 node and 12.5 s on 64 nodes. What is the weak-scaling efficiency on 64 nodes?
- [ ] 12.5%
- [x] 80%
- [ ] 125%
- [ ] 64%
> Weak-scaling efficiency is T₁ / T_P = 10 / 12.5 = 0.8: ideally the time would not grow at all.
:::

:::quiz multi
Which statements are true?
- [x] Strong scaling keeps the total problem size fixed
- [x] Weak scaling keeps the problem size per processor fixed
- [x] Amdahl's law describes strong scaling; Gustafson's law describes weak scaling
- [ ] A program that strong-scales perfectly to 10 processors will strong-scale perfectly to 10 000
> Strong scaling always ends when per-processor work becomes too small compared with overheads.
:::

:::exercise Weak-scaling efficiency and Gustafson's law
Write `double weak_efficiency(double t1, double tp)` (time on 1 processor with the base problem, time on P processors with P times the problem) and `double gustafson(double s, int p)` returning the scaled speedup for a serial fraction `s` of the parallel run time.
```c starter
double weak_efficiency(double t1, double tp) {
    return t1 / tp / 2;
}
double gustafson(double s, int p) {
    return 1.0 / (s + (1 - s) / p);
}
```
```c solution
double weak_efficiency(double t1, double tp) {
    return t1 / tp;                      /* ideal weak scaling: the time does not grow */
}
double gustafson(double s, int p) {
    return s + (1 - s) * p;              /* the parallel part grows with p */
}
```
```c tests
int main(void) {
    CHECK_DBL(weak_efficiency(10, 12.5), 0.8, 1e-12);
    CHECK_DBL(weak_efficiency(3, 3), 1.0, 1e-12);
    CHECK_DBL(gustafson(0.05, 1), 1.0, 1e-12);
    CHECK_DBL(gustafson(0.05, 1024), 972.85, 1e-9);
    CHECK_DBL(gustafson(0.0, 64), 64, 1e-12);
    return CM_DONE();
}
```
- **L2** In a weak-scaling run each processor does as much work as the single processor did, so ideal behaviour is an unchanged run time and the efficiency is simply the ratio of the times. There is no factor of P (the work is already P times larger).
- **L5** Gustafson's scaled speedup: on P processors the serial part `s` stays, and the parallel part `1 − s` represents P times as much work as one processor could do in that time. The starter used Amdahl's formula, which answers the fixed-size question: 19.6 instead of 972.9 for s = 5% on 1024 processors.
:::

## 2.5 The Karp–Flatt metric

Given measured speedups, what serial fraction would Amdahl's law need to explain them? Solving Amdahl's formula for *s* gives the **experimentally determined serial fraction** (Karp and Flatt, 1990):

**e = (1/S − 1/P) / (1 − 1/P)**

Computing *e* for several values of P is a diagnostic:

- *e* roughly **constant**: the limit is a genuine serial fraction of the code; parallelise the serial part.
- *e* **increasing with P**: the overhead grows with the number of processors (communication, synchronisation, load imbalance, contention). Look at how the parallelisation scales, not at the serial code.

:::quiz single
Measured speedups give Karp–Flatt values e = 0.02 on 4 processors, 0.05 on 16 and 0.11 on 64. What does this suggest?
- [ ] A fixed serial part of about 2% of the code
- [x] Overheads that grow with the number of processors (communication, synchronisation or imbalance)
- [ ] Superlinear speedup
- [ ] Measurement noise only
> A constant serial fraction would give a constant e. Growing e points to parallel overhead.
:::

:::exercise The Karp–Flatt metric
Write `double karp_flatt(double speedup, int p)` returning the experimentally determined serial fraction for a measured `speedup` on `p > 1` processors.
```c starter
double karp_flatt(double speedup, int p) {
    return (1 / speedup - 1.0 / p) / (1 - 1 / p);
}
```
```c solution
double karp_flatt(double speedup, int p) {
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p);
}
```
```c tests
int main(void) {
    CHECK_DBL(karp_flatt(9.142857142857143, 16), 0.05, 1e-12);   /* Amdahl s = 0.05 is recovered */
    CHECK_DBL(karp_flatt(4, 4), 0.0, 1e-12);                      /* perfect speedup */
    CHECK_DBL(karp_flatt(1.8, 2), 0.111111111111, 1e-9);
    CHECK_DBL(karp_flatt(24, 32), 0.010752688172, 1e-9);
    return CM_DONE();
}
```
- **L2** Integer arithmetic is the trap: in the starter, `1 / p` with an `int` p is **0** for p > 1, so the denominator became 1. Writing `1.0 / p` makes the division happen in floating point. The first test shows the metric is exact for an Amdahl program: feeding it the speedup predicted for s = 0.05 gives back 0.05.
:::

## 2.6 Work, span and parallelism

Amdahl's model lumps everything into "serial" and "parallel". A finer model describes a computation as a **directed acyclic graph (DAG)** of tasks, with an edge where one task needs the result of another:

- **Work** *T₁*: the total time of all tasks (the time on one processor).
- **Span** *T_∞* (critical path, depth): the time of the longest chain of dependent tasks, i.e. the time with infinitely many processors.
- **Parallelism** *T₁ / T_∞*: the maximum useful number of processors. Using more than this cannot help.

Two bounds hold for any schedule: *T_P ≥ T₁ / P* (work law) and *T_P ≥ T_∞* (span law). **Brent's theorem** says a greedy scheduler (never idle while work is available) achieves

*T_P ≤ T₁ / P + T_∞*,

so as long as *P* is well below the parallelism, near-linear speedup is possible. Examples:

| Computation | Work | Span | Parallelism |
|---|---|---|---|
| Sum of n numbers, serial loop | n | n | 1 |
| Sum of n numbers, tree reduction | n − 1 | ⌈log₂ n⌉ | n / log n |
| Prefix sum (scan), work-efficient | ~2n | ~2 log₂ n | n / log n |
| Merge sort with parallel merge | n log n | log³ n | n / log² n |
| Matrix multiplication (n × n) | n³ | log n | n³ / log n |

The tree reduction is the key idea behind OpenMP's `reduction` clause and `MPI_Reduce`: reorganise a serial chain into a tree to cut the span from n to log n. Task-based OpenMP (Module 8) lets you express DAGs directly.

:::figure Summing 8 numbers: a serial chain (span 7) and a tree (span 3); both do 7 additions.
<svg viewBox="0 0 640 170" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="11">
<g fill="#4c8bf5"><circle cx="30" cy="30" r="11"/><circle cx="70" cy="30" r="11"/></g>
<g fill="#f2a93b"><circle cx="50" cy="60" r="10"/><circle cx="80" cy="85" r="10"/><circle cx="110" cy="110" r="10"/><circle cx="140" cy="135" r="10"/><circle cx="170" cy="150" r="10"/></g>
<text x="20" y="165" fill="currentColor">serial chain: each + waits for the previous</text>
<g stroke="currentColor" opacity=".6"><line x1="30" y1="40" x2="48" y2="52"/><line x1="70" y1="40" x2="52" y2="52"/><line x1="55" y1="68" x2="75" y2="78"/><line x1="85" y1="93" x2="105" y2="103"/><line x1="115" y1="118" x2="135" y2="128"/><line x1="145" y1="142" x2="163" y2="147"/></g>
<g fill="#4c8bf5"><circle cx="330" cy="25" r="10"/><circle cx="370" cy="25" r="10"/><circle cx="410" cy="25" r="10"/><circle cx="450" cy="25" r="10"/><circle cx="490" cy="25" r="10"/><circle cx="530" cy="25" r="10"/><circle cx="570" cy="25" r="10"/><circle cx="610" cy="25" r="10"/></g>
<g fill="#f2a93b"><circle cx="350" cy="65" r="10"/><circle cx="430" cy="65" r="10"/><circle cx="510" cy="65" r="10"/><circle cx="590" cy="65" r="10"/><circle cx="390" cy="105" r="10"/><circle cx="550" cy="105" r="10"/><circle cx="470" cy="145" r="10"/></g>
<g stroke="currentColor" opacity=".6"><line x1="330" y1="35" x2="347" y2="56"/><line x1="370" y1="35" x2="353" y2="56"/><line x1="410" y1="35" x2="427" y2="56"/><line x1="450" y1="35" x2="433" y2="56"/><line x1="490" y1="35" x2="507" y2="56"/><line x1="530" y1="35" x2="513" y2="56"/><line x1="570" y1="35" x2="587" y2="56"/><line x1="610" y1="35" x2="593" y2="56"/><line x1="350" y1="75" x2="386" y2="96"/><line x1="430" y1="75" x2="394" y2="96"/><line x1="510" y1="75" x2="546" y2="96"/><line x1="590" y1="75" x2="554" y2="96"/><line x1="390" y1="115" x2="466" y2="136"/><line x1="550" y1="115" x2="474" y2="136"/></g>
<text x="230" y="80" fill="currentColor">tree: 3 levels</text>
</svg>
:::

:::quiz single
A computation has work 10⁹ operations and span 10⁶. What is the most processors that can be used effectively?
- [ ] 10⁶
- [x] about 1000 (the parallelism)
- [ ] 10⁹
- [ ] 1
> Parallelism = work/span = 1000. With more processors the span law T_P ≥ 10⁶ dominates.
:::

:::quiz multi
By Brent's theorem, a greedy scheduler runs a DAG with work 10⁸ and span 10⁴ on 100 processors in at most:
- [ ] 10⁴ time units
- [x] 10⁶ + 10⁴ time units
- [x] about 1.01 times the ideal T₁/P
- [ ] 10⁸ time units
> T_P ≤ T₁/P + T_∞ = 10⁶ + 10⁴. Both selected answers describe that bound.
:::

:::exercise Work and span of a tree reduction
A reduction of `n` values with a binary tree performs pairwise additions level by level. Write `long tree_work(long n)` (the number of additions) and `int tree_span(long n)` (the number of levels, i.e. ⌈log₂ n⌉; 0 for n ≤ 1), then `double greedy_bound(long n, int p)` returning Brent's bound T₁/p + T_∞ for this reduction, with each addition taking one time unit.
```c starter
long tree_work(long n) { return n; }
int tree_span(long n) {
    int s = 0;
    while (n > 1) { n /= 2; s++; }
    return s;
}
double greedy_bound(long n, int p) { return (double)tree_work(n) / p; }
```
```c solution
long tree_work(long n) { return n > 1 ? n - 1 : 0; }      /* each addition removes one value */
int tree_span(long n) {
    int s = 0;
    while (n > 1) { n = (n + 1) / 2; s++; }                /* a level halves the count, rounding up */
    return s;
}
double greedy_bound(long n, int p) { return (double)tree_work(n) / p + tree_span(n); }
```
```c tests
int main(void) {
    CHECK_INT(tree_work(8), 7);
    CHECK_INT(tree_work(1), 0);
    CHECK_INT(tree_span(8), 3);
    CHECK_INT(tree_span(5), 3);        /* 5 -> 3 -> 2 -> 1 */
    CHECK_INT(tree_span(1), 0);
    CHECK_INT(tree_span(1000000), 20);
    CHECK_DBL(greedy_bound(1024, 4), 1023.0 / 4 + 10, 1e-12);
    return CM_DONE();
}
```
- **L1** Every addition combines two values into one, so going from n values to 1 takes exactly n − 1 additions, the same as the serial loop: the tree reorganises the work without adding any. The starter counted n.
- **L4** One level pairs the values up; an odd value left over is carried to the next level, so the count becomes ⌈n/2⌉. The starter's `n /= 2` rounds down and undercounts levels for sizes that are not powers of two (5 gave 2 levels instead of 3).
- **L7** Brent's bound adds the span to the perfectly divided work; the starter left the span out.
:::

## 2.7 The roofline model

Amdahl and work–span ignore the hardware. The **roofline model** (Williams, Waterman and Patterson, 2009) adds it, for loops whose cost is dominated by arithmetic and memory traffic. Define a kernel's **arithmetic intensity**

*I = FLOP performed / bytes moved to and from memory (DRAM)*.

Then its attainable performance is

**P_attainable = min(peak FLOP/s, memory bandwidth × I)**.

On log–log axes this is a slanted line (bandwidth-limited) meeting a flat roof (compute-limited) at the **ridge point** *I = peak / bandwidth*, the machine balance from Module 1. Kernels left of the ridge are **memory-bound**: making the arithmetic faster (vectorising, more cores) does not help once the bandwidth is saturated; only reducing traffic (reusing data from cache, using smaller data types, fusing loops) helps. Kernels right of the ridge are **compute-bound**: vectorisation, FMA and parallelisation matter.

Arithmetic intensities of common kernels, in double precision:

| Kernel | FLOP per element | Bytes per element | Intensity |
|---|---|---|---|
| Vector add `c = a + b` | 1 | 24 (2 reads, 1 write) | 0.042 |
| STREAM triad `a = b + s·c` | 2 | 24 | 0.083 |
| Dot product | 2 | 16 | 0.125 |
| 5-point stencil (2-D) | 6 | 16 (1 read, 1 write with ideal reuse) | 0.375 |
| Sparse matrix–vector (CSR) | 2 per non-zero | ~12 per non-zero | ~0.17 |
| Dense matrix multiply (blocked) | 2n³ total | ~(8·3n²) ideal | grows with n |

Almost all of these are far left of a modern ridge point (10–20 FLOP/byte). That is why **most scientific codes are memory-bound**, and why their parallel speedup on one node stops when the memory bandwidth is saturated (the triad in the project).

:::widget roofline
:::

Refinements of the model add ceilings for in-cache bandwidth (L1, L2, L3 rooflines), for non-vectorised or non-FMA code, and for one versus many cores; the principle is the same.

:::quiz single
A kernel performs 2 FLOP for every 16 bytes it moves from memory, on a node with 3 TFLOP/s peak and 200 GB/s bandwidth. What does the roofline model predict?
- [ ] 3 TFLOP/s: compute-bound
- [x] 25 GFLOP/s: memory-bound
- [ ] 200 GFLOP/s
- [ ] 375 GFLOP/s
> I = 0.125 FLOP/byte; bandwidth × I = 200 GB/s × 0.125 = 25 GFLOP/s, far below peak.
:::

:::quiz multi
A loop is memory-bound according to the roofline. Which changes can make it faster?
- [x] Fusing it with the next loop so that data is reused while still in cache
- [x] Storing data in `float` instead of `double` (if the accuracy is sufficient)
- [ ] Vectorising its arithmetic more aggressively
- [x] Blocking (tiling) the loop so each cache line is reused several times before eviction
> Only reducing the bytes moved or increasing their reuse moves a memory-bound kernel up the slanted roof.
:::

:::exercise Roofline prediction
Write `double attainable_gflops(double peak_gflops, double bw_gbs, double intensity)` (the roofline) and `double intensity(double flops, double bytes)`, and `int is_memory_bound(double peak_gflops, double bw_gbs, double intensity)` returning 1 if the kernel is left of the ridge point (strictly below it), else 0.
```c starter
double intensity(double flops, double bytes) { return bytes / flops; }
double attainable_gflops(double peak_gflops, double bw_gbs, double I) {
    return peak_gflops < bw_gbs ? peak_gflops : bw_gbs;
}
int is_memory_bound(double peak_gflops, double bw_gbs, double I) { return I > peak_gflops / bw_gbs; }
```
```c solution
double intensity(double flops, double bytes) { return flops / bytes; }   /* FLOP per byte */
double attainable_gflops(double peak_gflops, double bw_gbs, double I) {
    double mem = bw_gbs * I;                       /* GB/s x FLOP/byte = GFLOP/s */
    return mem < peak_gflops ? mem : peak_gflops;
}
int is_memory_bound(double peak_gflops, double bw_gbs, double I) { return I < peak_gflops / bw_gbs; }
```
```c tests
int main(void) {
    CHECK_DBL(intensity(2, 24), 1.0 / 12, 1e-12);
    CHECK_DBL(attainable_gflops(3000, 200, 0.125), 25, 1e-9);
    CHECK_DBL(attainable_gflops(3000, 200, 100), 3000, 1e-9);
    CHECK_DBL(attainable_gflops(48, 20, 2.4), 48, 1e-9);           /* exactly at the ridge */
    CHECK_INT(is_memory_bound(3000, 200, 0.125), 1);
    CHECK_INT(is_memory_bound(3000, 200, 50), 0);
    CHECK_INT(is_memory_bound(48, 20, 2.4), 0);
    return CM_DONE();
}
```
- **L1** Intensity is FLOP per byte; the starter inverted it.
- **L3–L4** The memory roof is bandwidth × intensity (the units multiply to FLOP/s); the attainable performance is the lower of the two roofs. The starter compared the peak with the raw bandwidth, which aren't even in the same units.
- **L6** The ridge point is peak / bandwidth: below it, the slanted roof is lower and the kernel is memory-bound.
:::

## 2.8 Overheads and load imbalance

Real parallel programs lose time to effects that none of the models above fully capture:

- **Load imbalance**: if processors get unequal amounts of work, everyone waits for the slowest. With per-processor times *t_i*, the run takes *max t_i*, while perfect balance would take *mean t_i*. The **imbalance** *max/mean − 1* is the fraction of time wasted; the **load-balance efficiency** is *mean/max*.
- **Synchronisation**: barriers, locks and waiting for messages.
- **Communication**: latency and bandwidth costs of moving data between processes (Module 15 models them as *α + n/β*).
- **Redundant computation**: work repeated on several processors to avoid communication (sometimes a good trade).
- **Parallel set-up**: creating threads, starting processes, distributing input.
- **Contention** for shared resources: memory bandwidth, network links, the file system.

Performance analysis (Modules 13 and 24) is mostly about finding which of these dominates. The OpenMP loop schedules of Module 6 and the dynamic load balancing of Module 25 attack imbalance; the hiding of communication behind computation (Module 16) attacks communication cost.

:::widget schedule
:::

:::quiz single
Four processes take 10, 10, 10 and 14 seconds for their parts of a parallel phase. What is the load-balance efficiency of that phase?
- [ ] 71%
- [x] about 79%
- [ ] 100%
- [ ] 40%
> The phase lasts max = 14 s; the mean is 11 s; efficiency mean/max = 11/14 ≈ 0.79, i.e. 21% of the processors' time is idle.
:::

:::exercise Load imbalance
Given per-process times `t[0..n-1]`, write `double imbalance(const double *t, int n)` returning `max / mean − 1` (0 for perfectly balanced work).
```c starter
double imbalance(const double *t, int n) {
    double mx = t[0], sum = 0;
    for (int i = 0; i < n; i++) { if (t[i] > mx) mx = t[i]; sum += t[i]; }
    return mx / sum - 1;
}
```
```c solution
double imbalance(const double *t, int n) {
    double mx = t[0], sum = 0;
    for (int i = 0; i < n; i++) { if (t[i] > mx) mx = t[i]; sum += t[i]; }
    return mx / (sum / n) - 1;          /* compare the slowest with the average */
}
```
```c tests
int main(void) {
    double a[4] = {10, 10, 10, 14};
    CHECK_DBL(imbalance(a, 4), 14.0 / 11 - 1, 1e-12);
    double b[3] = {5, 5, 5};
    CHECK_DBL(imbalance(b, 3), 0, 1e-12);
    double c[2] = {1, 3};
    CHECK_DBL(imbalance(c, 2), 0.5, 1e-12);
    return CM_DONE();
}
```
- **L3** One pass finds the maximum and the total.
- **L4** The imbalance compares the slowest process with the **mean**, `sum / n`. The starter divided by the total, giving a negative number for any n > 1. An imbalance of 0.27 (the first test) means the phase takes 27% longer than it would with perfect balance.
:::

## Challenge questions

1. **Amdahl at scale.** A climate code spends 0.1% of its single-core time reading input serially. Ignoring all other overheads, what is its maximum speedup, and its efficiency on 10 000 cores? What would you change?

:::answer Answer
With s = 0.001: S(∞) = 1000. On P = 10 000: S = 1 / (0.001 + 0.999/10000) = 1 / (0.001 + 0.0000999) ≈ 909.9, efficiency ≈ 9.1%. Even 0.1% of serial work wastes over 90% of 10 000 cores.

Changes: read the input **in parallel** (MPI-IO or a parallel library such as HDF5, Module 21), or have each process read only its own part; overlap input with computation; or, if the input must be serial, make it a one-off pre-processing step outside the timed simulation. At this scale every serial step, including logging and output, must be parallel or removed.
:::

2. **Explaining a measured curve.** A program's speedup on one node is 1.9 on 2 cores, 3.6 on 4, 6.0 on 8, 7.1 on 16 and 7.3 on 32. The single-core run performs a STREAM-triad-like loop on 2 GB of data. Which model explains this, and what is the likely cause?

:::answer Answer
The Karp–Flatt values rise with P (0.05, 0.037, 0.048, 0.08, 0.11), so it isn't a fixed serial fraction. The kernel has an intensity of about 0.08 FLOP/byte, deep in the memory-bound region of the roofline. The speedup tracks the **memory bandwidth** available: each added core increases the bandwidth the program can draw until the socket's memory controllers are saturated (here at around 8–16 cores), after which more cores add arithmetic capacity but no bandwidth. The plateau at about 7× is roughly the ratio of the socket bandwidth to the single-core bandwidth. To scale further on more nodes you add more memory systems (MPI across nodes), or reduce memory traffic per FLOP (fusion, blocking, smaller data types).
:::

3. **Designing a weak-scaling experiment.** You have a 2-D heat-equation solver on an N × N grid. Describe a weak-scaling experiment from 1 to 1024 processes, and what you expect to see if each time step needs one halo exchange with neighbours and one global `MPI_Allreduce` (for a convergence check).

:::answer Answer
Keep the work per process constant: if one process handles an N₀ × N₀ grid, P processes should handle an N × N grid with N = N₀·√P (use P = 1, 4, 16, 64, 256, 1024 so that √P is an integer and the process grid is square). Run a fixed number of time steps, time with a barrier before and `MPI_MAX` of the elapsed times after, and plot the time per step and the weak-scaling efficiency T₁/T_P against P on a log axis.

Expected: the halo exchange costs about the same per process at all scales (each process has at most four neighbours and a fixed boundary length), except that from 1 to 4 processes, interior processes acquire neighbours they didn't have (the first steps show a drop). The allreduce costs about α·log₂P, growing slowly, so the time per step creeps up logarithmically: efficiency of perhaps 90–95% at 1024 processes, more if the convergence check is done less often or with a nonblocking `MPI_Iallreduce` overlapped with computation (Module 22).
:::

4. **Roofline for a stencil.** A 2-D 5-point Jacobi update reads one array and writes another, doing 6 FLOP per point (4 additions, 1 subtraction-or-add, 1 multiply). Assuming perfect cache reuse of the neighbours, what is its intensity in double precision, and what performance can it reach on a node with 200 GB/s and 3 TFLOP/s? What happens without reuse?

:::answer Answer
With perfect reuse, each point is read once and written once: 16 bytes per point, so I = 6/16 = 0.375 FLOP/byte. (On most CPUs a write also causes a read of the line into the cache first, "write-allocate", so 24 bytes and I = 0.25 is more realistic unless streaming stores are used.) Attainable: 200 × 0.375 = 75 GFLOP/s (or 50 with write-allocate), 2.5% of peak: memory-bound.

Without reuse each point loads its five neighbours from memory: 5 reads + 1 write = 48 bytes, I = 0.125, and performance drops to 25 GFLOP/s. **Cache blocking** (processing the grid in tiles that fit in cache, Module 9) and **temporal blocking** (doing several time steps on a tile before moving on) are how stencil codes climb the roofline.
:::

## Plan your project: a scaling study

Write `scaling.c`, a small but complete scaling study of three kernels on the machine you're using, and interpret the results with the models of this module.

**The three kernels**

1. **Compute-bound**: for each of N/8 independent values, 64 dependent multiply-adds; almost no memory traffic.
2. **Memory-bound**: the STREAM triad `a[i] = b[i] + 3.0 * c[i]` on three 64 MiB arrays.
3. **Partly serial**: a serial loop over N/16 elements followed by a parallel loop over N elements.

**What to report**: for 1, 2, 4, … up to twice the number of cores, the best-of-5 time, the speedup, the efficiency and the Karp–Flatt serial fraction; then, for the triad on all cores, the achieved bandwidth and GFLOP/s, to place it on the roofline.

**Design decisions**

- *Arrays must be initialised in parallel* with the same `schedule(static)` as the kernels (first touch, Module 1, challenge 3), and before any timing.
- *Same work for every thread count*: this is strong scaling, so N stays fixed.
- *Why go beyond the number of cores?* To see what oversubscription does: with more threads than cores, threads time-share cores and the speedup cannot improve, it can only suffer from extra overhead.
- *Predictions.* Before running, predict for each kernel: which will scale nearly perfectly on 2 cores, which will be limited by bandwidth, and what Amdahl predicts for the partly serial one if the serial loop takes about 5% of the single-thread time.

**Milestones**: (1) the three kernels with a checksum; (2) a timing helper that returns the best of 5 runs; (3) the table with speedup, efficiency and Karp–Flatt; (4) the bandwidth and roofline numbers; (5) a short written interpretation.

**Extensions**: add a weak-scaling mode (N proportional to the number of threads); add a kernel with intensity in between (a 1-D 3-point stencil); plot the results; run it on a large machine and find the core count at which the triad's bandwidth saturates.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N (8L << 20)                       /* 8 Mi doubles = 64 MiB per array */
static double *a, *b, *c;

/* compute-bound: many flops per element, data stays in registers */
static double k_compute(int threads) {
    double s = 0;
    #pragma omp parallel for reduction(+:s) num_threads(threads) schedule(static)
    for (long i = 0; i < N / 8; i++) {
        double x = i * 1e-7;
        for (int k = 0; k < 64; k++) x = x * 0.999 + 0.001;      /* 128 flops on one value */
        s += x;
    }
    return s;
}
/* memory-bound: the STREAM triad a = b + 3c (2 flops per 24 bytes) */
static double k_triad(int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (long i = 0; i < N; i++) a[i] = b[i] + 3.0 * c[i];
    return a[N / 2];
}
/* partly serial: a serial setup phase, then a parallel phase */
static double k_mixed(int threads) {
    double s = 0;
    for (long i = 0; i < N / 16; i++) s += sqrt((double)i);       /* serial part */
    #pragma omp parallel for reduction(+:s) num_threads(threads) schedule(static)
    for (long i = 0; i < N; i++) s += sqrt(b[i] + i);              /* parallel part */
    return s;
}

static double best_time(double (*k)(int), int threads, double *sink) {
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = omp_get_wtime();
        *sink += k(threads);
        double t = omp_get_wtime() - t0;
        if (t < best) best = t;
    }
    return best;
}

int main(void) {
    a = malloc(N * sizeof(double)); b = malloc(N * sizeof(double)); c = malloc(N * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }

    const char *names[] = {"compute-bound", "memory-bound (triad)", "partly serial"};
    double (*kern[])(int) = {k_compute, k_triad, k_mixed};
    int P = omp_get_num_procs();
    double sink = 0;
    printf("%-22s %7s %10s %8s %10s %10s\n", "kernel", "threads", "time (ms)", "speedup", "efficiency", "Karp-Flatt");
    for (int k = 0; k < 3; k++) {
        double t1 = 0;
        for (int p = 1; p <= 2 * P; p *= 2) {
            double t = best_time(kern[k], p, &sink);
            if (p == 1) t1 = t;
            double S = t1 / t, E = S / p;
            double e = p > 1 ? (1 / S - 1.0 / p) / (1 - 1.0 / p) : 0;   /* experimentally determined serial fraction */
            printf("%-22s %7d %10.2f %8.2f %9.0f%% ", names[k], p, t * 1e3, S, 100 * E);
            if (p > 1) printf("%10.3f\n", e); else printf("%10s\n", "-");
        }
    }
    double bytes = 3.0 * N * sizeof(double);
    double t_triad = best_time(k_triad, P, &sink);
    printf("\ntriad with %d threads: %.1f GB/s, %.2f GFLOP/s (intensity %.3f FLOP/byte)\n",
           P, bytes / t_triad / 1e9, 2.0 * N / t_triad / 1e9, 2.0 / 24);
    printf("(checksum %.3e)\n", sink);
    free(a); free(b); free(c);
    return 0;
}
```
- **L6–L7** Problem size and the three arrays, shared by all kernels.
- **L10–L19** The compute-bound kernel: each of N/8 iterations runs a chain of 64 multiply-adds on a value that lives in a register. `reduction(+:s)` gives each thread a private partial sum and adds them at the end (Module 7); `num_threads(threads)` sets the team size for this loop; `schedule(static)` divides the iterations into equal contiguous blocks (Module 6).
- **L21–L25** The triad: 2 FLOP, two 8-byte reads and one 8-byte write per element, intensity 1/12.
- **L27–L33** The partly serial kernel: a loop executed by one thread only (L29), then a parallel loop.
- **L35–L44** Best of 5: the minimum is the measurement least disturbed by other activity. Each result is added to `sink` so the kernels are not optimised away.
- **L47–L49** Allocate the arrays and initialise them **in parallel with the same static schedule** as the kernels, so each thread's part of each array is placed near the core that will use it and all pages are touched before timing.
- **L51–L53** Arrays of names and function pointers let one loop handle all three kernels.
- **L55–L66** For each kernel and each thread count 1, 2, 4, … 2P: time it, compute the speedup relative to 1 thread, the efficiency and the Karp–Flatt metric (L62), and print a table row.
- **L67–L70** The triad on all cores: bytes moved divided by time gives the achieved memory bandwidth; 2 FLOP per element gives the FLOP rate. Together with the intensity this places the kernel on the roofline.

Output (on the course's runner, 2 cores):

```text
kernel                 threads  time (ms)  speedup efficiency Karp-Flatt
compute-bound                1     100.03     1.00       100%          -
compute-bound                2      68.95     1.45        73%      0.379
compute-bound                4      68.83     1.45        36%      0.584
memory-bound (triad)         1      17.51     1.00       100%          -
memory-bound (triad)         2      12.66     1.38        69%      0.447
memory-bound (triad)         4      13.19     1.33        33%      0.671
partly serial                1      21.05     1.00       100%          -
partly serial                2      17.04     1.24        62%      0.619
partly serial                4      17.58     1.20        30%      0.780

triad with 2 threads: 15.7 GB/s, 1.31 GFLOP/s (intensity 0.083 FLOP/byte)
(checksum 2.468e+11)
```

**Reading these numbers (and distrusting them).** This run is a lesson in section 2.1. The runner is a *shared* machine: other people's programs were using its cores at the same time, so our second thread only got part of a core. You can see it in the data: even the compute-bound kernel, which has no serial part and touches no memory, reached only 1.45× on 2 threads, and its Karp–Flatt value (0.38) is absurd for a loop with nothing serial in it. When a kernel that *must* scale doesn't, suspect the machine before the code. Running the same program twice more on the runner gave compute-bound speedups of 1.34 and 1.55 and a partly-serial "speedup" of 0.84: the numbers move by tens of percent from run to run.

On a quiet 2-core machine the same program gives approximately:

| kernel | 1 thread | 2 threads | speedup | Karp–Flatt |
|---|---|---|---|---|
| compute-bound | 61.9 ms | 31.2 ms | 1.98 | 0.01 |
| memory-bound (triad) | 14.2 ms | 7.9 ms | 1.80 | 0.11 |
| partly serial | 19.9 ms | 11.4 ms | 1.75 | 0.14 |

and that is what the models predict:

- **Compute-bound**: almost perfect speedup (1.98) because each core works on its own registers. With 4 threads on 2 cores the time does *not* improve (the threads take turns on the cores), which is why you should never run more compute threads than cores.
- **Memory-bound**: the triad moves 24 bytes per 2 FLOP (intensity 0.083), so it's limited by memory bandwidth, not arithmetic. On this small machine one core can't quite saturate the memory system, so a second core still helps (1.8×); on a large server, the triad speedup flattens after a few cores per socket, exactly the plateau of challenge 2. The measured 15–27 GB/s times 0.083 FLOP/byte gives 1.3–2.3 GFLOP/s, about 1% of the arithmetic peak: a textbook point on the slanted part of the roofline.
- **Partly serial**: the serial loop is about 7% of the single-thread time, and Amdahl predicts S(2) = 1/(0.07 + 0.93/2) ≈ 1.87; the measured 1.75 and Karp–Flatt value 0.14 show some additional overhead (the parallel loop's `sqrt` competes for the same memory traffic, and the threads must start and join). With many cores this kernel could never exceed 1/0.07 ≈ 14×.

**What to take from this project**: time with `omp_get_wtime`, keep the best of several runs, compare each kernel with the model that applies to it, and when the numbers disagree with every model, check whether the machine was really yours. On a cluster, request exclusive nodes (`--exclusive` in SLURM, Module 4) for performance measurements.
:::
