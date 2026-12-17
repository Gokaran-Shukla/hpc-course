---
title: "Performance Analysis and Scalability at Scale"
part: Part IV · Hybrid Programming and Performance at Scale
focus: ★★★ Core
time: 12 h
summary: How to measure, understand and predict the performance of parallel programs. Measurement methodology (what to time, timers and their resolution, warm-up, repetitions, statistics, noise, reporting); strong and weak scaling studies, speedup, efficiency, cost and how to plot them; models - Amdahl, Gustafson, communication terms, the Karp-Flatt metric, isoefficiency, roofline (with measured roofs), and a complete performance model of a stencil code that predicts where strong scaling ends; the POP methodology and its efficiency metrics (load balance, communication, serialisation, transfer, computational scalability); tools - perf, gprof, VTune, LIKWID and PAPI hardware counters, HPCToolkit, Score-P with Scalasca, Cube and Vampir, TAU, Linaro MAP, mpiP, Darshan; system noise; the usual scalability killers and their remedies. Project - a performance laboratory that measures timer overhead, memory bandwidth and compute throughput (the roofs), times three kernels with proper statistics, computes speedup, efficiency and Karp-Flatt, and places a kernel on the measured roofline.
---

"It runs in parallel" is not the goal; "it runs fast enough, and the resources are well used" is. This module is about the craft of finding out how fast a parallel program is, why, and how fast it could be: measuring properly, building models that explain the measurements, using tools to find where time is lost, and recognising the patterns that stop programs from scaling. Earlier modules introduced the pieces (Amdahl in Module 2, roofline in Module 2, the α–β model in Module 15, profiling MPI in Module 22); here they come together.

## 24.1 Measuring properly

**Decide what you measure.** Time-to-solution of the whole run? Time per iteration of the main loop? Throughput (cells updated per second, particles per second, simulated days per day)? Pick the metric users care about, and also measure the parts (computation, communication, I/O) so you can explain it.

**Timers.** `MPI_Wtime()` and `omp_get_wtime()` return wall-clock seconds as a `double`; `MPI_Wtick()`/`omp_get_wtick()` give the resolution (typically 1 ns). `clock_gettime(CLOCK_MONOTONIC, …)` is the POSIX equivalent. Don't use `clock()` (it measures CPU time of the whole process, summed over threads) or `time()` (1 s resolution). A timer call costs tens of nanoseconds: don't time things shorter than a few microseconds individually; time many repetitions instead. In MPI, `MPI_WTIME_IS_GLOBAL` says whether the clocks of different processes are synchronised; usually they aren't, so compare **durations**, not timestamps, across processes.

**Repetitions and statistics.**

- Do a **warm-up** run first (page faults on first touch, cold caches, lazy thread and connection setup, CPU frequency ramp-up).
- Repeat several times and report a robust statistic: the **minimum** (best achievable, least disturbed) or the **median** (typical), plus the spread (min–max or quartiles). The mean is distorted by outliers. For decisions (is version B faster?), compare distributions, not single runs.
- For parallel runs, the time of a step is the **maximum** over processes (Module 17); also look at the spread across processes (load imbalance).
- Report the conditions: machine, compiler and flags, MPI library and version, process/thread counts and binding, problem size, input. Without them, a number can't be reproduced or compared.

**Noise.** Operating system daemons, interrupts, other jobs on shared nodes or sharing the network, CPU frequency changes (turbo, thermal limits), and memory placement all make run times vary. At large scale, noise **amplifies**: a step that synchronises 10 000 processes waits for the one that was interrupted. Run on dedicated nodes when measuring, repeat, and be suspicious of differences smaller than the run-to-run variation. (The course's runner is the extreme case of a noisy shared system.)

:::exercise A robust timing statistic
`robust_time(t, n)` receives `n` repeated measurements of the same operation (in any order) and must return their **median** (for even n, the mean of the two middle values), which unlike the mean is not distorted by a few disturbed runs. Don't modify the caller's array. The starter returns the mean. Fix it.
```c starter
double robust_time(const double *t, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += t[i];
    return s / n;
}
```
```c solution
#include <stdlib.h>
#include <string.h>
static int cmp_d(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}
double robust_time(const double *t, int n) {
    double *s = malloc(n * sizeof(double));
    memcpy(s, t, n * sizeof(double));                 /* sort a copy, not the caller's data */
    qsort(s, n, sizeof(double), cmp_d);
    double m = n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    free(s);
    return m;
}
```
```c tests
int main(void) {
    double t1[7] = {1.02, 0.99, 1.01, 5.0, 1.00, 0.98, 1.03};   /* one disturbed run */
    CHECK_DBL(robust_time(t1, 7), 1.01, 1e-12);
    double t2[4] = {2.0, 1.0, 4.0, 3.0};
    CHECK_DBL(robust_time(t2, 4), 2.5, 1e-12);
    CHECK_DBL(t2[0], 2.0, 0);                          /* caller's array untouched */
    double t3[1] = {0.5};
    CHECK_DBL(robust_time(t3, 1), 0.5, 0);
    return CM_DONE();
}
```
- **L3–L6** A comparison function for `qsort` that returns −1, 0 or 1 without the overflow and rounding pitfalls of returning a difference.
- **L8–L10** Sort a **copy**, so the caller's array (which may hold measurements in run order, useful for spotting drifts) is unchanged.
- **L11** The middle element, or the average of the two middle elements for an even count. In the first test, one run was disturbed (5.0 s instead of about 1 s): the mean of the starter became 1.576, 56 % too slow, while the median is 1.01, unaffected. That robustness is why benchmark tools report the median or the minimum.
:::

## 24.2 Scaling studies

**Strong scaling**: fixed total problem, increasing P. Speedup S(P) = T(1)/T(P), efficiency E(P) = S(P)/P = T(1)/(P·T(P)). Ideal: S = P, E = 1. This answers "how much faster can I get this result?".

**Weak scaling**: fixed problem size **per process**, total size grows with P. Ideal: T(P) = T(1); weak efficiency E_w(P) = T(1)/T(P). This answers "can I solve a P times larger problem in the same time?".

**Baselines**: T(1) should be the best **serial** program, not the parallel program on one process (which may carry parallel overheads), at least when claiming speedups. When the problem doesn't fit on one node, use the smallest feasible count P₀ as the baseline: S(P) = P₀·T(P₀)/T(P).

**Plots**: speedup vs P on log–log axes with the ideal line, or (better for seeing losses) efficiency vs P on a log P axis, or time per step vs P on log–log axes. Use powers of two (or the natural node counts), several repetitions per point, and show the spread.

**Cost and throughput**: the cost P·T(P) (core-hours) rises when efficiency falls; a run at 50 % efficiency costs twice as much compute allocation per result. Often the right operating point is not the fastest run but the one with acceptable efficiency (e.g. ≥ 70 %).

:::quiz single
A weak-scaling study gives T(1) = 10 s, T(64) = 12.5 s per step. What is the weak efficiency at 64 processes?
- [ ] 1.25 %
- [x] 80 %
- [ ] 125 %
- [ ] 12.5 %
> Weak efficiency = T(1)/T(P) = 10/12.5.
:::

:::exercise Strong and weak efficiency
`efficiency(t1, tp, p, weak)` returns the parallel efficiency of a run on `p` processes: for strong scaling (`weak = 0`) from the time `t1` on one process and `tp` on `p` processes for the **same** problem; for weak scaling (`weak = 1`) where `tp` is the time on `p` processes for a `p` times larger problem. The starter uses the strong formula for both. Fix it.
```c starter
double efficiency(double t1, double tp, int p, int weak) {
    (void)weak;
    return t1 / (p * tp);
}
```
```c solution
double efficiency(double t1, double tp, int p, int weak) {
    if (weak) return t1 / tp;                 /* same work per process: ideal tp == t1 */
    return t1 / (p * tp);                     /* same total work: ideal tp == t1 / p */
}
```
```c tests
int main(void) {
    CHECK_DBL(efficiency(100, 25, 4, 0), 1.0, 1e-12);    /* perfect strong scaling */
    CHECK_DBL(efficiency(100, 50, 4, 0), 0.5, 1e-12);
    CHECK_DBL(efficiency(10, 10, 64, 1), 1.0, 1e-12);    /* perfect weak scaling */
    CHECK_DBL(efficiency(10, 12.5, 64, 1), 0.8, 1e-12);
    return CM_DONE();
}
```
- **L2** In weak scaling each process does the same amount of work as the single process did, so the ideal time stays `t1`, and the efficiency is `t1/tp`. The starter divided by `p` again, reporting 1/64 = 1.6 % for a perfect weak-scaling run.
- **L3** In strong scaling the work is shared, so the ideal time is `t1/p` and the efficiency `t1/(p·tp)`, the ratio of ideal to actual time.
:::

## 24.3 Models

**Amdahl** (strong scaling, serial fraction s): T(P) = T(1)·(s + (1 − s)/P), S ≤ 1/s. **Gustafson** (weak scaling): scaled speedup = s + (1 − s)·P. Real programs add overheads that grow with P: communication (α log P for a collective per step, α + n·β-terms for halos whose size depends on the subdomain), load imbalance, synchronisation.

:::widget scaling s=5
:::

**The Karp–Flatt metric.** Given a measured speedup S on P processors, the "experimentally determined serial fraction" is

  e = (1/S − 1/P) / (1 − 1/P)

If e is constant as P grows, the losses behave like an Amdahl serial fraction; if e **grows** with P, parallel overheads (communication, imbalance) are growing; a negative e means superlinear speedup (cache effects, Section 24.6). It's a quick diagnostic from a few measurements.

:::exercise The Karp–Flatt metric
`karp_flatt(S, P)` returns the experimentally determined serial fraction for a measured speedup `S` on `P > 1` processors. The starter's formula is wrong. Fix it.
```c starter
double karp_flatt(double S, int P) {
    return (1.0 / S - 1.0 / P) / (1.0 - P);
}
```
```c solution
double karp_flatt(double S, int P) {
    return (1.0 / S - 1.0 / P) / (1.0 - 1.0 / P);    /* Karp & Flatt, 1990 */
}
```
```c tests
int main(void) {
    CHECK_DBL(karp_flatt(4.0, 4), 0.0, 1e-12);                  /* perfect speedup: no serial part */
    double s = 0.1, P = 8, S = 1.0 / (s + (1 - s) / P);          /* Amdahl with s = 10 % */
    CHECK_DBL(karp_flatt(S, 8), 0.1, 1e-12);                     /* recovers s exactly */
    CHECK(karp_flatt(2.5, 2) < 0);                               /* superlinear: negative */
    return CM_DONE();
}
```
- **L2** Derivation: Amdahl's law with serial fraction e says 1/S = e + (1 − e)/P. Solving for e: 1/S − 1/P = e·(1 − 1/P), so e = (1/S − 1/P)/(1 − 1/P). The starter divided by 1 − P instead of 1 − 1/P, which gives a negative, wrongly scaled value. The tests check that the metric is 0 for perfect speedup, recovers s for a pure Amdahl program, and goes negative for a superlinear speedup.
:::

**Isoefficiency.** How fast must the problem grow with P to keep the efficiency constant? If the overhead (total time lost on all processes) is T_o(W, P) for work W, constant efficiency requires W ∝ T_o(W, P). For a 2-D stencil on an N × N grid with P processes (2-D blocks), overhead per step ∝ P · (N/√P) = N√P (halo exchange) and W ∝ N², so N² ∝ N√P, i.e. N ∝ √P: the problem must grow in proportion to the number of processes (N² ∝ P), i.e. constant work per process, which is weak scaling. A collective per step adds P log P to T_o: W must grow like P log P, slightly faster than P. Algorithms whose isoefficiency function grows quickly (e.g. W ∝ P³ for some dense algorithms with poor decompositions) scale badly.

**Roofline** (Module 2): attainable performance = min(peak, bandwidth × arithmetic intensity). Using **measured** roofs (STREAM for bandwidth, a dense or FMA kernel for peak) rather than vendor numbers gives a realistic upper bound per kernel. This module's project measures both.

:::widget roofline
:::

## 24.4 A performance model of a stencil code

A model that predicts where strong scaling ends needs only a few numbers. Take a 2-D Jacobi code with an N × N grid on P processes (√P × √P blocks), per step:

- **computation**: N²/P points × c seconds per point (c from a single-process run, e.g. 1 ns per point update, memory-bound);
- **communication**: 4 halo messages of N/√P doubles: 4(α + 8N/(√P·β));
- **a residual allreduce** every k steps: (α_c · log₂ P)/k.

T(P) ≈ c·N²/P + 4α + 32N/(√P·β) + α_c·log₂P/k.

Example: N = 8192, c = 1 ns, α = 2 µs, β = 10 GB/s, α_c = 2 µs per tree level, k = 1:

| P | computation | halos | allreduce | T(P) | efficiency |
|---|---|---|---|---|---|
| 1 | 67.1 ms | 0 | 0 | 67.1 ms | 100 % |
| 64 | 1.05 ms | 8 + 3.3 µs | 12 µs | 1.07 ms | 98 % |
| 1024 | 65.5 µs | 8 + 0.8 µs | 20 µs | 94 µs | 69 % |
| 16384 | 4.1 µs | 8 + 0.2 µs | 28 µs | 40 µs | 10 % |

The model tells you: up to about 1000 processes the code scales well; beyond, the **latency** terms (halo latency and especially the allreduce) dominate, and more processes barely help. Remedies follow directly: compute the residual less often (k = 10 cuts the last column by 10), overlap the allreduce (nonblocking, Module 17), use fewer, larger processes (hybrid, Module 23), or wider halos (fewer messages). Validate such a model against a few measurements, then use it to plan runs and optimisations.

## 24.5 The POP methodology

The EU Performance Optimisation and Productivity centre (POP) defined a standard hierarchy of efficiency metrics, computed from a trace or profile (e.g. with Score-P or Extrae/Paraver). With "useful" time = time spent computing (outside MPI/OpenMP runtime), per process:

- **Load balance** LB = average useful time / maximum useful time.
- **Communication efficiency** CommE = maximum useful time / total runtime, split into **serialisation efficiency** (losses due to dependencies, measured on an ideal network) and **transfer efficiency** (losses due to actual data transfer).
- **Parallel efficiency** PE = LB × CommE.
- **Computational scalability** (comparing runs with different P): total useful time at the reference count / total useful time at P; it drops when the computation itself becomes less efficient (more instructions, lower IPC, worse cache use) as P grows.
- **Global efficiency** = PE × computational scalability.

The metrics point to the cause: low LB → rebalance the work (Module 25); low transfer efficiency → reduce or overlap communication; low serialisation efficiency → dependencies and waiting chains; falling computational scalability → redundant work or cache/frequency effects. Values above about 80 % are considered good.

:::exercise POP efficiency metrics
`pop_metrics(useful, P, runtime, &lb, &ce, &pe)` receives the useful (computation) time of each of `P` processes and the total runtime, and returns load balance, communication efficiency and parallel efficiency as defined by POP. The starter's load balance is wrong. Fix it.
```c starter
void pop_metrics(const double *useful, int P, double runtime, double *lb, double *ce, double *pe) {
    double mn = useful[0], mx = useful[0];
    for (int i = 1; i < P; i++) {
        if (useful[i] < mn) mn = useful[i];
        if (useful[i] > mx) mx = useful[i];
    }
    *lb = mn / mx;
    *ce = mx / runtime;
    *pe = *lb * *ce;
}
```
```c solution
void pop_metrics(const double *useful, int P, double runtime, double *lb, double *ce, double *pe) {
    double sum = 0, mx = useful[0];
    for (int i = 0; i < P; i++) {
        sum += useful[i];
        if (useful[i] > mx) mx = useful[i];
    }
    *lb = (sum / P) / mx;            /* average over maximum useful time */
    *ce = mx / runtime;              /* how much of the run the busiest process computes */
    *pe = *lb * *ce;                 /* parallel efficiency = average useful / runtime */
}
```
```c tests
int main(void) {
    double u[4] = {8, 8, 8, 4};                        /* one process has half the work */
    double lb, ce, pe;
    pop_metrics(u, 4, 10, &lb, &ce, &pe);
    CHECK_DBL(lb, 7.0 / 8, 1e-12);                     /* average 7, maximum 8 */
    CHECK_DBL(ce, 0.8, 1e-12);
    CHECK_DBL(pe, 0.7, 1e-12);                         /* = average useful / runtime */
    double v[3] = {5, 5, 5};
    pop_metrics(v, 3, 5, &lb, &ce, &pe);
    CHECK_DBL(pe, 1.0, 1e-12);
    return CM_DONE();
}
```
- **L2–L6** Accumulate the sum and the maximum of the useful times.
- **L7** POP defines load balance as **average/maximum**: it is the fraction of the busiest process's computing time that the average process uses, i.e. how much time is lost waiting for the slowest. The starter's min/max (0.5 in the test) exaggerates the loss: one lightly loaded process wastes its own spare time, but the others are almost fully busy (7/8).
- **L8–L9** Communication efficiency: the fraction of the runtime the busiest process spends computing. The product LB × CommE simplifies to average useful time / runtime, the fraction of all processes' time that was useful work.
:::

## 24.6 Tools

| Need | Tools |
|---|---|
| where does one process spend its time? | `perf record`/`perf report`, gprof (`-pg`), Intel VTune, AMD uProf, HPCToolkit |
| why is a loop slow (cache misses, vectorisation, stalls)? | hardware counters via `perf stat`, **LIKWID** (`likwid-perfctr -g MEM_DP`), **PAPI**; VTune, Intel Advisor (roofline), compiler optimisation reports (`-fopt-info-vec`) |
| MPI time per function and call site | mpiP, IPM, the PMPI profiler of Module 22 |
| timelines of all processes/threads, waiting patterns | **Score-P** + **Vampir** (traces) or **Cube**/**Scalasca** (profiles, automatic wait-state analysis), **Extrae** + **Paraver** (BSC; POP metrics), TAU, Linaro (Arm) MAP |
| I/O behaviour | Darshan |
| GPU kernels and transfers | Nsight Systems / Nsight Compute, rocprof, omnitrace |

Use them in order of cost: a summary profile first (which functions, how much MPI, is it balanced?), then focused counter measurements or traces of a few iterations. Tracing every event of a large run produces enormous data; trace a short, representative window (Score-P filtering, `MPI_Pcontrol`).

Hardware counters to know: cycles and instructions (IPC = instructions per cycle: below ~1 on a modern core suggests stalls), cache and TLB misses per level, memory bandwidth (LLC misses × 64 bytes per second), floating-point operations by vector width (to check vectorisation), branch mispredictions.

## 24.7 Common scalability killers

| Symptom in the scaling curve | Likely cause | Remedy |
|---|---|---|
| speedup flattens early, independent of problem size | serial parts (I/O on rank 0, setup, serial solves) | parallelise them; parallel I/O (Module 21) |
| efficiency drops as P grows, worse for smaller problems | communication latency, collectives per step | aggregate messages, fewer collectives, overlap, hybrid |
| large spread of time in MPI across ranks | load imbalance | better decomposition, dynamic balancing (Module 25) |
| time per step jumps at certain P | process placement, network topology, crossing node/rack boundaries | binding, topology-aware mapping (`reorder` in Cartesian topologies) |
| superlinear speedup (efficiency > 100 %) | subdomains start to fit in cache; or more aggregate memory bandwidth | not a problem, but compare with a fair baseline |
| run-to-run variation grows with P | system noise, network contention | dedicated nodes, fewer synchronisations, report statistics |
| memory use per process doesn't shrink with P | replicated data, O(P) arrays in MPI or the code | distribute data, avoid O(P) structures, hybrid |
| startup or setup grows with P | serial initialisation, all-to-all setup, reading input on every rank | parallel/collective setup, broadcast or MPI-IO |

**Superlinear speedup** deserves a note: when P grows in strong scaling, each process's data shrinks and may start to fit into cache, so each process runs faster per element than the single process did; also, memory-bound code on one core is often limited by the core's ability to keep enough memory requests in flight, not by the memory system, so several cores together get more than proportionally more bandwidth (the project shows both). This is real, but it means the one-process baseline was running in a different regime; compare per-node or against the best baseline.

## Review quiz

:::quiz single
Why should you usually report the median or minimum of repeated timings rather than the mean?
- [ ] The mean is harder to compute
- [x] Disturbed runs (noise) inflate the mean; the median/minimum are robust to a few outliers
- [ ] The minimum is always the true time
- [ ] The standard requires it
> Report the spread too. The minimum shows what's achievable, the median what's typical.
:::

:::quiz multi
Which belong in a reproducible performance report?
- [x] Compiler version and flags
- [x] MPI implementation and version, process/thread counts and binding
- [x] Problem size and input
- [x] The statistic used and the number of repetitions
- [ ] The programmer's name only
> Without the conditions a number can't be interpreted or reproduced.
:::

:::quiz single
A code's speedup on 8 processors is 6. What is the Karp–Flatt serial fraction?
- [ ] 0.25
- [x] About 0.048
- [ ] 0.75
- [ ] About 0.17
> e = (1/6 − 1/8)/(1 − 1/8) = (0.1667 − 0.125)/0.875 ≈ 0.048.
:::

:::quiz single
The Karp–Flatt metric of a code grows from 0.02 at P = 8 to 0.08 at P = 128. What does that suggest?
- [ ] A larger serial fraction in the code itself
- [x] Parallel overheads (communication, imbalance, synchronisation) that grow with P
- [ ] Superlinear speedup
- [ ] Nothing: the metric always grows
> A constant e behaves like an Amdahl serial fraction; growth means overheads increasing with P.
:::

:::quiz multi
In POP's metrics, which statements are true?
- [x] Load balance = average useful time / maximum useful time
- [x] Parallel efficiency = load balance × communication efficiency
- [x] Computational scalability compares total useful time between runs at different process counts
- [ ] Communication efficiency is the fraction of time spent in MPI
> Communication efficiency = max useful / runtime; time in MPI includes waiting due to imbalance, which LB captures.
:::

:::quiz single
In the stencil model of section 24.4, which term limits strong scaling at very large P?
- [ ] The computation term
- [ ] The bandwidth part of the halo exchange
- [x] The latency terms: halo message latency and especially the log P allreduce
- [ ] Memory bandwidth
> Computation and halo volume shrink with P; latency terms don't (and the collective's grows).
:::

:::quiz multi
Which are legitimate reasons for a superlinear speedup?
- [x] Subdomains start fitting into cache
- [x] More cores together sustain more memory bandwidth than one core can use
- [ ] The parallel program does less total work than the serial one, always
- [ ] A measurement error is the only explanation
> Both cache and per-core bandwidth limits are real effects; a different (less work) algorithm would be a reason too, but then the baseline is unfair.
:::

:::quiz single
Which tool would you use first to find out whether a code's main loop is vectorised and how many cache misses it causes?
- [ ] Darshan
- [ ] mpiP
- [x] Hardware counters (LIKWID, perf stat, PAPI) plus the compiler's optimisation report
- [ ] Vampir
> Darshan is for I/O, mpiP and Vampir for MPI-level behaviour.
:::

:::quiz single
A strong-scaling run at 2048 cores has 40 % efficiency; at 512 cores it has 75 %. The 2048-core run gives the result in 30 minutes, the 512-core run in 64 minutes. Which statement is right?
- [ ] The 2048-core run is better in every respect
- [x] The 2048-core run costs about 1.9 times more core-hours per result; whether that's worth the faster answer is a choice
- [ ] The 512-core run is faster
- [ ] Efficiency doesn't affect cost
> Cost = P × T: 2048 × 0.5 h = 1024 core-hours vs 512 × 1.07 h ≈ 546.
:::

:::quiz single
What does the isoefficiency analysis of a 2-D stencil with 2-D decomposition (and no collectives) conclude?
- [ ] The problem must grow like P³ to keep efficiency constant
- [x] The work must grow proportionally to P (constant work per process) to keep efficiency constant
- [ ] Efficiency is constant for any problem size
- [ ] The problem can shrink as P grows
> Overhead ∝ N√P and work ∝ N² give N ∝ √P, i.e. N² ∝ P: weak scaling.
:::

## Challenge questions

1. **Fit a model.** Measured times per step for a fixed problem: T(16) = 40.0 ms, T(64) = 11.5 ms, T(256) = 4.6 ms. Assume T(P) = A/P + B·log₂P. Determine A and B from two points, check the third, and predict the P that minimises T.

:::answer Answer
From P = 16 and 64: A/16 + 4B = 40.0 and A/64 + 6B = 11.5. Multiply the second by 4: A/16 + 24B = 46.0; subtract the first: 20B = 6.0, B = 0.3 ms; then A = 16 × (40 − 1.2) = 620.8 ms. Check P = 256: 620.8/256 + 8 × 0.3 = 2.43 + 2.4 = 4.83 ms against 4.6 measured: within 5 %, a reasonable model. Minimum: dT/dP = −A/P² + B/(P ln 2) = 0 → P = A ln 2 / B = 620.8 × 0.693 / 0.3 ≈ 1434. At P ≈ 1434: T ≈ 0.43 + 0.3 × 10.5 ≈ 3.6 ms; beyond, the log P term makes it slower. In practice the efficiency at that point is low (T(1)/(P·T) with T(1) ≈ 620.8 ms gives ≈ 12 %), so the sensible operating point is much lower, e.g. P = 256 at about 50 %.
:::

2. **Is the imbalance in the computation or the communication?** A profile shows the following per-process times for one run (4 processes, total runtime 100 s): useful computation 90, 70, 75, 60 s. Compute POP's LB, CommE and PE, and say what you would fix first.

:::answer Answer
Average useful = 73.75 s, maximum = 90 s. LB = 73.75/90 = 0.82; CommE = 90/100 = 0.90; PE = 0.82 × 0.90 = 0.74 (= 73.75/100). The largest loss is load imbalance (18 % of the busiest process's time is wasted on average by the others waiting), larger than the communication loss (10 %). Fix the decomposition first: process 0 has 1.5 times the work of process 3. After balancing (all ≈ 73.75 s of work), the runtime would drop to about 73.75/0.90 ≈ 82 s, if communication efficiency stayed the same.
:::

3. **Measuring bandwidth honestly.** STREAM's triad a[i] = b[i] + s·c[i] counts 24 bytes per element. Why can the real memory traffic be 32 bytes per element, how does that affect a roofline built from it, and how can it be avoided?

:::answer Answer
On write-back caches, storing to a[i] first loads the cache line of a into the cache ("write-allocate", read-for-ownership) and later writes it back: 8 bytes read + 8 written for a, plus 16 read for b and c: 32 bytes per element moved, while STREAM counts 24. So STREAM's reported bandwidth underestimates the memory system's actual throughput by 25 % for this kernel, and a roofline built from it has a bandwidth roof that is too low; kernels whose own byte counts don't include write-allocate traffic (like the stencil in this module's project, counted as 16 bytes per element) can then appear to exceed the roof. Remedies: count bytes consistently (include write-allocate traffic for both), or use non-temporal (streaming) stores (`#pragma omp simd nontemporal(a)` in OpenMP 5, or `-qopt-streaming-stores` in Intel compilers), which bypass the cache and avoid the extra read, making the 24 bytes real. Tools like LIKWID measure the actual memory traffic from counters, which avoids the problem entirely.
:::

## Plan your project: a performance laboratory

Write a program that measures, on whatever machine it runs:

1. The **timer**: its resolution (`omp_get_wtick`) and the cost of one call.
2. Three **kernels** on arrays of 4 Mi doubles (32 MiB each), with 1 thread and with all cores: the STREAM triad (memory bandwidth), an FMA-heavy kernel with no memory traffic (compute throughput), and a 3-point stencil (the "application"). For each: warm-up, 9 repetitions, minimum/median/maximum, GFLOP/s and GB/s from the median.
3. **Scaling**: speedup, efficiency and the Karp–Flatt metric per kernel.
4. A **roofline** from the measured roofs: the triad's bandwidth and the FMA kernel's throughput; place the stencil (its arithmetic intensity, attainable and achieved performance, memory- or compute-bound).

**Design decisions**

- Global arrays (so the compiler can't drop the stores) initialised in parallel (first touch).
- A `measure` function that takes a kernel and a thread count, does the warm-up, repeats, sorts the times.
- The FMA kernel uses 8 independent chains per element so that the floating-point units are kept busy (one chain would be limited by the FMA latency, not the throughput), and accumulates a result into a global so the work can't be optimised away.
- Compile with `-O3 -march=native` (the `// gcc-flags:` line) so the compiler can use the CPU's widest vectors and FMA instructions; otherwise the "peak" measured would be that of a 20-year-old instruction set.
- Count flops and bytes per element by hand: triad 2 flops and 24 bytes; stencil 4 flops and 16 bytes (one load stream, one store stream, neighbours reused from cache).

**Milestones**: (1) timer measurements; (2) `measure` and the triad; (3) the other kernels; (4) the scaling table; (5) the roofline placement; (6) run it twice and compare the variation.

**Extensions**: add a fourth kernel with high arithmetic intensity (a blocked matrix multiply) and check that it approaches the compute roof; vary the array size from 32 KiB to 256 MiB and plot the triad bandwidth against size (you'll see each cache level); use `#pragma omp simd nontemporal` stores in the triad and compare (Challenge question 3); run on a cluster node and compare with the vendor's peak numbers.

:::answer Full solution with line-by-line explanation
```c perf
// gcc-flags: -O3 -march=native
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N (1 << 22)        /* 4 Mi doubles per array: 32 MiB, far larger than the caches */
#define REPS 9

double *a, *b, *c;         /* global so the compiler can't drop the stores */

static int cmp(const void *x, const void *y) {
    double d = *(const double *)x - *(const double *)y;
    return (d > 0) - (d < 0);
}
/* run kernel `k` REPS times with `nt` threads after one warm-up run; return min, median, max */
static void measure(void (*k)(int), int nt, double *mn, double *md, double *mx) {
    double t[REPS];
    k(nt);                                            /* warm-up: page faults, caches, thread start */
    for (int r = 0; r < REPS; r++) {
        double t0 = omp_get_wtime();
        k(nt);
        t[r] = omp_get_wtime() - t0;
    }
    qsort(t, REPS, sizeof(double), cmp);
    *mn = t[0]; *md = t[REPS / 2]; *mx = t[REPS - 1];
}

/* 1. STREAM triad: 2 loads + 1 store of 8 bytes, 2 flops per element */
static void triad(int nt) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (long i = 0; i < N; i++) a[i] = b[i] + 3.0 * c[i];
}
/* 2. compute-bound: 8 independent FMA chains of 16 steps per iteration (256 flops), no memory traffic */
double sink;                                          /* global: results that must not be optimised away */
static void fma_kernel(int nt) {
    double s = 0;
    #pragma omp parallel for num_threads(nt) reduction(+:s) schedule(static)
    for (long i = 0; i < N / 64; i++) {
        double x[8];
        for (int k = 0; k < 8; k++) x[k] = 1.0 + 1e-9 * (i + k);
        for (int r = 0; r < 16; r++)
            for (int k = 0; k < 8; k++) x[k] = x[k] * 0.999999 + 1e-7;   /* 2 flops */
        for (int k = 0; k < 8; k++) s += x[k];
    }
    sink = s;
}
/* 3. a 1-D 3-point stencil: 2 arrays streamed, 4 flops per element */
static void stencil(int nt) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (long i = 1; i < N - 1; i++) a[i] = 0.25 * (b[i - 1] + 2.0 * b[i] + b[i + 1]);
}

int main(void) {
    a = malloc(N * sizeof(double)); b = malloc(N * sizeof(double)); c = malloc(N * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) { a[i] = 0; b[i] = 1.0 + i % 7; c[i] = 2.0; }

    /* 0. the timer itself */
    double t0 = omp_get_wtime(), x = 0;
    for (int i = 0; i < 1000000; i++) x += omp_get_wtime();
    double tcall = (omp_get_wtime() - t0) / 1e6;
    int P = omp_get_num_procs();
    sink = x;                                         /* keep the timing loop */
    printf("timer resolution %.1e s, cost of one call %.1f ns, %d cores\n\n", omp_get_wtick(), tcall * 1e9, P);

    const char *name[3] = {"triad", "fma", "stencil"};
    void (*kern[3])(int) = {triad, fma_kernel, stencil};
    double flops[3] = {2.0 * N, (N / 64) * 8.0 * 16 * 2, 4.0 * (N - 2)};   /* per kernel call */
    double bytes[3] = {24.0 * N, 0, 16.0 * (N - 2)};
    double best1[3], bestP[3];
    printf("%-8s %3s %9s %9s %9s %9s %9s\n", "kernel", "thr", "min ms", "median", "max ms", "GFLOP/s", "GB/s");
    int counts[2] = {1, P};                           /* one thread, then all cores */
    for (int k = 0; k < 3; k++)
        for (int q = 0; q < (P > 1 ? 2 : 1); q++) {
            int nt = counts[q];
            double mn, md, mx;
            measure(kern[k], nt, &mn, &md, &mx);
            printf("%-8s %3d %9.2f %9.2f %9.2f %9.2f %9.2f\n", name[k], nt, mn * 1e3, md * 1e3, mx * 1e3,
                   flops[k] / md / 1e9, bytes[k] / md / 1e9);
            if (nt == 1) best1[k] = md;
            bestP[k] = md;
        }

    /* speedup, efficiency and the experimentally determined serial fraction (Karp-Flatt) */
    printf("\n%-8s %8s %10s %12s\n", "kernel", "speedup", "efficiency", "Karp-Flatt e");
    for (int k = 0; k < 3; k++) {
        double S = best1[k] / bestP[k], E = S / P;
        double e = P > 1 ? (1 / S - 1.0 / P) / (1 - 1.0 / P) : 0;
        printf("%-8s %8.2f %9.0f%% %12.3f\n", name[k], S, 100 * E, e);
    }

    /* roofline: measured peaks, the stencil's intensity and its attainable performance */
    double bw = bytes[0] / bestP[0], peak = flops[1] / bestP[1];
    double ai = flops[2] / bytes[2], roof = ai * bw < peak ? ai * bw : peak;
    printf("\nmeasured roofs: %.1f GB/s (triad), %.1f GFLOP/s (fma)\n", bw / 1e9, peak / 1e9);
    printf("stencil: intensity %.3f flop/byte -> attainable %.2f GFLOP/s, achieved %.2f (%.0f%%): %s-bound\n",
           ai, roof / 1e9, flops[2] / bestP[2] / 1e9, 100 * flops[2] / bestP[2] / roof,
           ai * bw < peak ? "memory" : "compute");
    free(a); free(b); free(c);
    return 0;
}
```

**Line by line**

- **L1** Extra compiler flags for the runner: `-O3 -march=native` lets gcc vectorise with the widest instructions the CPU has, including FMA.
- **L6–L9** Three arrays of 4 Mi doubles (32 MiB each), global so the compiler must assume the stores matter.
- **L11–L14** A comparison for `qsort` that returns −1, 0, 1.
- **L16–L26** The measurement procedure: one warm-up call, then 9 timed calls, sorted; minimum, median and maximum are returned.
- **L29–L32** STREAM triad: per element 2 flops, 16 bytes loaded and 8 stored (24 bytes counted, as STREAM does).
- **L35–L46** The compute kernel: for each of N/64 iterations, 8 independent values each go through 16 multiply–add steps: 256 flops, all in registers. Independence matters: a single chain would wait for the result of each FMA (4 cycles of latency) before starting the next, while 8 chains (vectorised by the compiler into one SIMD register, or several) keep the floating-point units busy. The sum goes to the global `sink` so the work isn't removed as dead code.
- **L48–L51** The "application": a 3-point stencil, 4 flops per element; it streams one array in and one out (16 bytes per element), the neighbouring values come from cache.
- **L54–L56** Allocate and initialise in parallel (first touch, Module 9).
- **L59–L64** Time a million calls of `omp_get_wtime` and divide: the cost of one timer call. Accumulating the results into `x` (and storing it in `sink`) keeps the loop from being optimised away.
- **L68–L69** Flops and bytes per kernel call, counted by hand.
- **L72–L82** Each kernel with 1 thread and with all cores; the median is used for the rates and stored for the scaling analysis.
- **L86–L90** Speedup S = T₁/T_P, efficiency S/P and the Karp–Flatt serial fraction e = (1/S − 1/P)/(1 − 1/P).
- **L93–L98** The roofline from measured roofs: bandwidth from the triad, peak from the FMA kernel, both with all cores. The stencil's arithmetic intensity is 4 flops / 16 bytes = 0.25 flop/byte; its attainable performance is min(peak, 0.25 × bandwidth), compared with what it achieved.

**Output on the course runner**

```text
timer resolution 1.0e-09 s, cost of one call 1036.3 ns, 2 cores

kernel   thr    min ms    median    max ms   GFLOP/s      GB/s
triad      1      8.79      9.67     10.20      0.87     10.41
triad      2      7.00      7.81      8.21      1.07     12.89
fma        1      1.50      1.92      2.51      8.75      0.00
fma        2      1.45      1.87      2.08      8.97      0.00
stencil    1      6.95      7.11      8.22      2.36      9.43
stencil    2      5.15      5.71      6.94      2.94     11.75

kernel    speedup efficiency Karp-Flatt e
triad        1.24        62%        0.615
fma          1.03        51%        0.950
stencil      1.25        62%        0.605

measured roofs: 12.9 GB/s (triad), 9.0 GFLOP/s (fma)
stencil: intensity 0.250 flop/byte -> attainable 3.22 GFLOP/s, achieved 2.94 (91%): memory-bound
```

**The timer.** One call of `omp_get_wtime` costs about **1 µs** on the runner, against 30–40 ns on the dedicated test machine. The runner executes programs in a sandbox that intercepts system calls, and there the fast user-space clock (Linux's vDSO) isn't available, so every clock read is a real system call. Lesson: measure your timer before timing short things; here, timing anything shorter than about 100 µs individually would be dominated by the timer itself.

**The "2 cores".** With 2 threads the compute kernel is no faster (speedup 1.03) and the memory kernels gain only 25 %: the runner's two reported cores are not two dedicated cores, as the Karp–Flatt values (0.6–0.95, i.e. "most of the work behaves as if serial") make plain. On a shared machine, the metric is measuring the environment, not the code.

**On a dedicated machine** (2 cores of a 2.1 GHz Xeon with AVX-512, same flags):

```text
timer resolution 1.0e-09 s, cost of one call 32.1 ns, 2 cores

kernel   thr    min ms    median    max ms   GFLOP/s      GB/s
triad      1      7.53      7.75      8.29      1.08     12.99
triad      2      2.13      2.20      3.71      3.81     45.73
fma        1      1.26      1.34      1.43     12.49      0.00
fma        2      0.76      0.77      0.92     21.72      0.00
stencil    1      3.26      4.67      5.69      3.60     14.38
stencil    2      1.44      1.49      2.41     11.22     44.90

kernel    speedup efficiency Karp-Flatt e
triad        3.52       176%       -0.432
fma          1.74        87%        0.150
stencil      3.12       156%       -0.359

measured roofs: 45.7 GB/s (triad), 21.7 GFLOP/s (fma)
stencil: intensity 0.250 flop/byte -> attainable 11.43 GFLOP/s, achieved 11.22 (98%): memory-bound
```

Here every lesson of the module appears. The **compute** kernel scales almost perfectly (87 %; the Karp–Flatt value 0.15 reflects thread start-up and the reduction for a kernel of under a millisecond). The **memory** kernels are **superlinear** (176 % and 156 %, negative Karp–Flatt): one core alone reaches only 13 GB/s, because a single core can only keep a limited number of cache misses in flight, while two cores together reach 45 GB/s. (On this machine the 96 MiB of arrays also fit into its very large 260 MiB L3 cache, so these are cache rather than DRAM bandwidths: "memory bandwidth" always means the bandwidth of whichever level the data lives in.) And the stencil sits right on the roofline: 98 % of the performance its intensity allows, so no amount of instruction-level tuning can make it faster; only increasing its arithmetic intensity can (e.g. temporal blocking, which performs several time steps per pass over the data, Module 26).

The spread between minimum and maximum (often 20–50 %) shows why single measurements mislead, and the difference between the two machines shows why the conditions of a measurement must be reported with it.
:::
