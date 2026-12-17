---
title: "HPC in Practice: Running, Testing, Reproducing and Surviving at Scale"
part: Part VI · HPC in Practice and Capstone
focus: ★★★ Core
time: 10 h
summary: The practical skills that separate a working parallel program from a productive research or engineering workflow. Running on clusters - Slurm job scripts for MPI, OpenMP, hybrid and GPU jobs, srun versus mpirun, process and thread binding and how to verify it, job arrays, dependencies, interactive and heterogeneous jobs, and how the scheduler's backfilling rewards accurate time limits; workflows and ensembles; fault tolerance - checkpoint/restart and the optimal interval, multi-level checkpointing (SCR, VeloC), ULFM and algorithm-based fault tolerance, silent data corruption; reproducibility - floating-point non-associativity, every source of run-to-run differences, deterministic and exact (fixed-point) reductions, compensated summation, and tolerance-based testing; testing and debugging parallel code - unit and regression tests with several process counts, continuous integration, attaching debuggers, parallel debuggers, stack-trace tools for hangs, correctness checkers and sanitizers; energy and cost - power, frequency, energy to solution; and how to report performance honestly. Project - reproducible summation, comparing an ordinary MPI_Allreduce with an exact fixed-point reduction for 1, 2 and 4 processes.
---

The previous modules taught how to write fast parallel programs. This module covers what it takes to *use* them productively and trustworthily on real systems:

- getting jobs through the queue with the right layout;
- surviving failures;
- getting the same answer twice;
- finding bugs that only appear at scale;
- not wasting energy and allocation.

None of it is glamorous, but it decides whether a project succeeds.

## 31.1 Running on a cluster

Module 4 introduced batch systems. Here is the anatomy of a production job script for Slurm, the most common scheduler:

```bash
#!/bin/bash
#SBATCH --job-name=heat3d
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8          # MPI ranks per node
#SBATCH --cpus-per-task=16           # cores (OpenMP threads) per rank: 8 x 16 = 128 cores per node
#SBATCH --time=02:00:00              # be accurate: shorter jobs start sooner (backfill)
#SBATCH --partition=standard
#SBATCH --account=project123
#SBATCH --output=%x-%j.out           # job name and job id in the file name

module purge
module load gcc/13.2 openmpi/5.0 hdf5/1.14

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores OMP_PROC_BIND=close
srun --cpu-bind=cores ./heat3d input.toml
```

The key points:

- **`srun` versus `mpirun`.** Inside a Slurm allocation, `srun` launches the MPI processes with the scheduler's knowledge of the allocation: binding, accounting and clean-up. Most sites recommend it. `mpirun` from Open MPI or MPICH also works when the MPI was built with Slurm support.
- **Layout.** The number of ranks per node times the cores per rank should equal the cores per node. On NUMA nodes, use at least one rank per NUMA domain (or per socket), or one rank per GPU (Module 23).
- **Binding** keeps processes and threads where you put them, which preserves cache and NUMA locality.
    - Check it: print `sched_getcpu()` per rank and thread, or use `srun --cpu-bind=verbose`, `OMP_DISPLAY_AFFINITY=true`, or tools like `xthi`.
    - An unbound or wrongly bound hybrid job can easily be 2–10 times slower, as Module 23 showed with oversubscription.
- **GPU jobs.** Request them with `--gpus-per-node` or `--gpus-per-task`, and give each rank its own GPU (`CUDA_VISIBLE_DEVICES` or the site's wrapper).
- **Time limits and backfill.** The scheduler fills gaps in the schedule with jobs whose time limit fits into them. An honest, tight limit often starts sooner than a generous one. Use `sacct -j <id> --format=JobID,Elapsed,MaxRSS,State` to see what past jobs actually needed.
- **Job arrays** (`--array=0-99`, with `$SLURM_ARRAY_TASK_ID` choosing the input) run parameter sweeps as one submission. **Dependencies** (`--dependency=afterok:<id>`) chain jobs: preprocessing → simulation → analysis, or a restart chain for runs longer than the time limit.
- **Interactive work** (`salloc`, then `srun` inside it) is for debugging and short tests. Login nodes are for editing and compiling, never for running parallel programs.
- **Heterogeneous jobs** (`#SBATCH hetjob`) combine different node types in one job, for example a GPU simulation with a CPU analysis component.

**Ensembles and workflows.** Many projects run thousands of independent simulations: uncertainty quantification, parameter studies, screening. Thousands of tiny jobs overload the scheduler. Better options:

- job arrays;
- packing many tasks into one allocation with a task farm (`MPI_Comm_split` into independent groups, Module 19);
- a workflow manager: Snakemake, Nextflow, Parsl, FireWorks or AiiDA. These track dependencies, restarts and provenance.

## 31.2 Fault tolerance

A large machine fails often. If one node has a mean time between failures (MTBF) of 10 years, a job on 10 000 nodes sees a failure every 8.8 hours on average.

**Checkpoint/restart** (Module 21) is the standard defence: periodically write the state, and restart from the last checkpoint after a failure. With checkpoint cost C and system MTBF M, the expected waste is minimised by the **Young/Daly interval** τ ≈ √(2·C·M), for C ≪ M. Too frequent wastes time writing; too rare wastes time recomputing.

:::exercise The optimal checkpoint interval
`checkpoint_interval(C, M)` must return Young's approximation of the optimal time between checkpoints, √(2·C·M), for checkpoint cost C and mean time between failures M (same units). The starter forgets the factor 2. Fix it.
```c starter
#include <math.h>
double checkpoint_interval(double C, double M) {
    return sqrt(C * M);
}
```
```c solution
#include <math.h>
double checkpoint_interval(double C, double M) {
    return sqrt(2 * C * M);       /* minimises (time writing + expected time recomputing) per unit of work */
}
```
```c tests
int main(void) {
    CHECK_DBL(checkpoint_interval(120, 86400), sqrt(2.0 * 120 * 86400), 1e-9);   /* 2 min, 1 day: ~76 min */
    CHECK_DBL(checkpoint_interval(4, 8), 8.0, 1e-12);
    CHECK_DBL(checkpoint_interval(0, 1000), 0.0, 0);
    return CM_DONE();
}
```
- **L3** Over an interval τ, the overhead of writing is C/τ per unit time. A failure strikes on average halfway through an interval, so it costs about τ/2 of lost work, and failures occur at rate 1/M: the expected loss is τ/(2M) per unit time. Minimising C/τ + τ/(2M) gives τ = √(2CM). Daly's refinement adds terms for restart time and for C not being small compared with M.
- With C = 2 minutes and M = 24 hours, τ ≈ 76 minutes. Without the factor 2, the starter would checkpoint every 54 minutes: about 40 % more checkpoints than optimal. Since the total cost is flat near its minimum, that is a modest loss here. The formula matters more as M shrinks.
:::

Beyond simple checkpointing:

- **Multi-level checkpointing** (SCR, VeloC) writes frequent, cheap checkpoints to node-local storage or a partner node's memory, and occasional ones to the parallel file system. Most failures affect only one node, so the cheap level usually suffices.
- **System-level checkpointing** (DMTCP) needs no code changes but saves the whole process image, which is large.
- **Application-level resilience.** **ULFM** (User-Level Failure Mitigation, an MPI extension being standardised) lets surviving processes detect a failure, revoke the communicator (`MPIX_Comm_revoke`), agree (`MPIX_Comm_agree`), shrink it (`MPIX_Comm_shrink`) and continue: for example, with a diskless checkpoint held in partners' memory. **Algorithm-based fault tolerance** (ABFT) adds checksums to the data structures of linear algebra, so a lost or corrupted block can be reconstructed.
- **Silent data corruption.** Bit flips that ECC doesn't catch, or faulty cores ("silent errors"), produce wrong numbers without crashing. Sanity checks on conserved quantities (energy, mass, particle count) are the practical defence, along with occasional comparison against a reference.

## 31.3 Reproducibility

Floating-point addition is **not associative**: (a + b) + c can differ from a + (b + c) in the last bits, or by much more when magnitudes differ. Anything that changes the order of operations changes the result:

- **the number of processes or threads**, which changes how sums are split;
- **the reduction algorithm**: MPI implementations choose different trees for `MPI_Allreduce` depending on the message size, the process count and even the network topology, and the standard doesn't fix the order;
- **dynamic scheduling, atomics and task scheduling** in OpenMP, and atomic additions on GPUs, whose order changes from run to run;
- **compiler flags**: `-ffast-math` allows reassociation, vectorised reductions add in a different order, and FMA contraction changes rounding;
- **libraries**: different BLAS versions or code paths per CPU model. Intel MKL offers "conditional numerical reproducibility" (`MKL_CBWR`) to pin them.

For chaotic systems (turbulence, MD, weather), a last-bit difference grows exponentially, until two runs that differ only in reduction order produce visibly different trajectories. Both are equally valid samples of the physics, but they can't be compared bit for bit.

**Strategies**, from cheap to strict:

1. **Accept differences and test with tolerances.** Compare against references with a combined tolerance |a − b| ≤ atol + rtol·|b| (exercise below), and compare statistics rather than trajectories for chaotic systems.
2. **Make the order deterministic for a given P.** Use a fixed reduction order (gather the partial sums and add them in rank order, as in the exercise below), static schedules, and no atomics in floating-point accumulations. The results are then reproducible for a fixed configuration, but still depend on P.
3. **Improve accuracy.** Compensated (Kahan) or pairwise summation, or double-double arithmetic, make the differences much smaller but don't eliminate them.
4. **Exact (and therefore order-independent) summation.** Convert to fixed point or use a "superaccumulator" (ReproBLAS, ExBLAS, the binned summation of Demmel and Nguyen). Integer addition is associative, so the result is bitwise identical for any P and any reduction order. This module's project does exactly this.

Separately from bitwise reproducibility, **scientific reproducibility** means that someone else can get the same scientific result. That requires recording the code version (git commit), the input, the software environment (compilers, libraries and versions: Spack lockfiles, containers, Module 30), the job configuration and the random seeds, and archiving them with the results.

:::exercise Kahan summation
`kahan_sum(x, n)` must add the n values with compensated summation: keep a running correction c of the low-order bits lost in each addition, and feed it into the next one. The starter adds naively. Fix it.
```c starter
double kahan_sum(const double *x, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i];
    return s;
}
```
```c solution
double kahan_sum(const double *x, int n) {
    double s = 0, c = 0;                 /* c: the part of earlier additions that was lost */
    for (int i = 0; i < n; i++) {
        double y = x[i] - c;             /* the new term, corrected */
        double t = s + y;                /* big + small: low-order bits of y are lost here */
        c = (t - s) - y;                 /* recover them (algebraically 0, numerically the error) */
        s = t;
    }
    return s;
}
```
```c tests
int main(void) {
    static double x[1002];
    x[0] = 1e16;
    for (int i = 1; i <= 1000; i++) x[i] = 1.0;     /* each 1 alone is lost next to 1e16 */
    x[1001] = -1e16;
    CHECK_DBL(kahan_sum(x, 1002), 1000.0, 0);
    double y[3] = {0.1, 0.2, 0.3};
    CHECK_DBL(kahan_sum(y, 3), 0.6, 1e-15);
    return CM_DONE();
}
```
- **L4–L7** The heart of the algorithm. `t = s + y` rounds. Because s is much larger than y, the rounding discards y's low-order bits. `(t − s)` is exactly the part of y that made it into t (Sterbenz's lemma makes this subtraction exact), so subtracting y leaves the negated lost part in c. The next iteration subtracts c from its term, re-injecting the lost bits.
- In the test, naive summation gives 0: the spacing of doubles near 10¹⁶ is 2, so 10¹⁶ + 1 rounds back to 10¹⁶ every time, all 1000 ones vanish, and the final −10¹⁶ cancels everything. Kahan recovers exactly 1000.
- The compiler must not "simplify" `(t − s) − y` to 0. That is exactly what `-ffast-math` (reassociation) does, silently turning Kahan back into naive summation. Compile summation code without it, or protect it with `#pragma GCC optimize("no-fast-math")` or `volatile`. The error bound becomes independent of n (about 2ε·Σ|xᵢ|), but the result still depends on the order: Kahan improves accuracy, not reproducibility.
:::

:::exercise A reduction in a fixed order
`ordered_sum(x, comm)` receives one partial sum per process and must return, on every process, the result of adding the partial sums **in rank order**: ((x₀ + x₁) + x₂) + … — the same order for every run with the same number of processes, whatever MPI's reduction algorithm does. The starter uses `MPI_Allreduce`, whose order is implementation-defined. Fix it by gathering the partial sums to rank 0, adding them there in order, and broadcasting the result.
```c starter
#include <stdlib.h>
#include <mpi.h>
double ordered_sum(double x, MPI_Comm comm) {
    double g;
    MPI_Allreduce(&x, &g, 1, MPI_DOUBLE, MPI_SUM, comm);
    return g;
}
```
```c solution
#include <stdlib.h>
#include <mpi.h>
double ordered_sum(double x, MPI_Comm comm) {
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    double *all = rank == 0 ? malloc(P * sizeof(double)) : NULL, g = 0;
    MPI_Gather(&x, 1, MPI_DOUBLE, all, 1, MPI_DOUBLE, 0, comm);    /* all[r] = rank r's value */
    if (rank == 0) {
        for (int r = 0; r < P; r++) g += all[r];                    /* left to right, always */
        free(all);
    }
    MPI_Bcast(&g, 1, MPI_DOUBLE, 0, comm);
    return g;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double part[4] = {1e16, 1, -1e16, 1};
    double g = ordered_sum(part[rank], MPI_COMM_WORLD);
    CM_RANK(rank);
    CHECK_DBL(g, 1.0, 0);          /* ((1e16 + 1) - 1e16) + 1 = 0 + 1 in rank order */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L8** Every partial sum goes to rank 0, which stores it in rank order.
- **L9–L12** Rank 0 adds them strictly left to right. Here 10¹⁶ + 1 rounds to 10¹⁶ (ties go to the even neighbour), −10¹⁶ gives 0, and + 1 gives 1. A tree reduction pairs (x₀ + x₁) with (x₂ + x₃) instead: 10¹⁶ + (−10¹⁶) = 0. Both the course's MPI and Open MPI produce 0 here, but the standard allows either.
- **L13** Everyone gets the same value. Every process must take the same decisions (e.g. whether to stop iterating), so a reduction result must be bitwise identical on all ranks. `MPI_Allreduce` guarantees that for the built-in operations in practice, but a hand-made reduction must ensure it, which is why rank 0 computes and broadcasts.
- The cost: a gather and a broadcast, about 2 log P latency steps, like an allreduce, plus O(P) additions on rank 0. That's fine for scalars, but too slow for long vectors at large P. The result is reproducible for a given P, but not across different P, because the partial sums themselves change. For that, use exact summation (the project).
:::

:::exercise Compare with a tolerance
Regression tests compare results with references using a combined tolerance: `is_close(a, b, rtol, atol)` must return 1 if |a − b| ≤ atol + rtol·|b|, else 0. The starter uses only a relative tolerance, which fails for references that are zero (or nearly so). Fix it.
```c starter
#include <math.h>
int is_close(double a, double b, double rtol, double atol) {
    (void)atol;
    return fabs(a - b) <= rtol * fabs(b);
}
```
```c solution
#include <math.h>
int is_close(double a, double b, double rtol, double atol) {
    if (isnan(a) || isnan(b)) return 0;                 /* NaN is never close to anything */
    return fabs(a - b) <= atol + rtol * fabs(b);
}
```
```c tests
int main(void) {
    CHECK_INT(is_close(1.0 + 1e-12, 1.0, 1e-9, 0), 1);
    CHECK_INT(is_close(1e-17, 0.0, 1e-9, 1e-14), 1);        /* reference 0: only atol can accept it */
    CHECK_INT(is_close(1e-3, 0.0, 1e-9, 1e-14), 0);
    CHECK_INT(is_close(NAN, NAN, 1e-9, 1e-14), 0);
    CHECK_INT(is_close(1e6 + 0.5, 1e6, 1e-6, 0), 1);         /* relative error 5e-7 */
    return CM_DONE();
}
```
- **L3** NaN compares false with everything, including itself. The explicit check documents that a NaN result always fails a test, even against a NaN reference.
- **L4** The absolute part `atol` handles values near zero, where relative errors are meaningless: a residual of 10⁻¹⁷ against a reference of 0 has an infinite relative error but is perfectly fine. The relative part `rtol` handles large values. This is the rule of NumPy's `isclose` and of most test frameworks.
- Choose the tolerances from the numerics: a few hundred ulps for results that differ only in summation order, the solver tolerance for iterative solvers (Module 26), and statistical error bars for Monte Carlo (Module 28). A tolerance chosen by trial and error, just to make the test pass, hides real regressions.
:::

## 31.4 Testing and debugging parallel programs

**Testing.**

- **Unit tests run with several process counts** (1, 2, 3, 4 and a non-power of two). Many bugs only appear when P doesn't divide N, when a process owns nothing, or when P = 1 makes neighbours coincide with yourself. Every module's exercises in this course are tested this way.
- **Regression tests** compare whole runs against stored references with tolerances, plus conserved quantities.
- **Continuous integration.** Run a small MPI test suite on every commit: GitHub Actions and GitLab CI can install Open MPI or MPICH in a container, and many centres offer CI runners on their clusters for larger tests. Test both compilers and MPI implementations you support; MPICH in particular catches non-portable assumptions that Open MPI tolerates, and vice versa.
- **Method of manufactured solutions** for PDE codes (Module 26): pick an exact solution, derive the source term, and check the convergence order.

**Debugging.**

- **Print debugging, done right.** Prefix every line with the rank, and `fflush` after each print. Output from different ranks interleaves arbitrarily, so don't trust the apparent order. Write per-rank log files for anything long.
- **Attach a debugger.** Insert a wait loop at start-up (`volatile int wait = 1; while (wait) sleep(1);` on the rank of interest, printing its host and PID), then `gdb -p <pid>`, `set var wait = 0`, `continue`. For a few ranks, `mpirun -np 4 xterm -e gdb ./app` opens one debugger per rank. Build with `-g -O0` (or `-Og`) for clear stepping.
- **Parallel debuggers.** Linaro DDT (formerly Arm Forge) and TotalView control thousands of ranks, with array views across processes and message-queue inspection.
- **Hangs.** Collect stack traces of all processes: STAT, or `gdb -batch -ex bt -p <pid>` on each node, or the debugger's "pause all". The traces group into a few classes, such as "999 ranks in MPI_Allreduce, 1 rank in MPI_Recv", which point straight at the bug. Typical causes (Module 22) are mismatched collectives, a missing message, and a deadlock from blocking sends.
- **Crashes.** Enable core dumps (`ulimit -c unlimited`) and analyse them with `gdb ./app core.<pid>`. AddressSanitizer (`-fsanitize=address`) finds memory errors at about 2 times the cost, and works with MPI.
- **Correctness tools** (Modules 13 and 22). MUST checks MPI usage: type mismatches, deadlocks, leaked requests. Archer, or ThreadSanitizer with OpenMP support, finds data races. Valgrind (memcheck) needs MPI suppression files.

## 31.5 Energy, cost and allocations

A large supercomputer draws 10–30 MW, so energy is a first-class cost. Power grows steeply with clock frequency (roughly with f·V², and voltage rises with frequency).

- For **memory-bound** codes, lowering the CPU frequency barely slows them down but saves substantial energy.
- For **compute-bound** codes, "race to idle" (run fast, then let the node sleep) is often best.

Measure energy rather than guessing: RAPL counters (`perf stat -e power/energy-pkg/`), LIKWID's energy groups, `nvidia-smi` or DCGM for GPUs, or Slurm's `sacct --format=ConsumedEnergy` where it is configured. Report **energy to solution** next to time to solution.

Efficiency also determines how much science fits into an allocation. Running at 50 % parallel efficiency doubles the core-hours used per result. The right node count is usually not the one that gives the shortest time: it is the one beyond which efficiency drops sharply (Module 24).

**Allocation proposals** ask for evidence: strong- and weak-scaling plots on the target machine, a justification of the job sizes and their number, I/O volumes, and a plan for checkpointing and data management.

**Reporting performance honestly** (following Hoefler and Belli's "Scientific benchmarking of parallel computing systems"):

- state the hardware, software versions, flags and configuration;
- report variability (repetitions, medians, confidence intervals), not single best runs;
- use a meaningful baseline, such as the best serial implementation rather than the parallel code on one process;
- show absolute numbers along with speedups;
- don't hide the configurations where things go badly.

## Review quiz

:::quiz single
In a Slurm job with `--ntasks-per-node=8` and `--cpus-per-task=16`, what should OMP_NUM_THREADS be, and how many cores per node are used?
- [ ] 8; 16
- [x] 16; 128
- [ ] 128; 128
- [ ] 1; 8
> Each of the 8 ranks gets 16 cores for its 16 threads.
:::

:::quiz multi
Why can a job with an accurate, short time limit start earlier than one asking for the maximum?
- [x] The scheduler backfills gaps in the schedule with jobs that fit into them
- [x] Shorter jobs fit into more gaps
- [ ] Short jobs get a higher priority by definition
- [ ] Long jobs are always rejected
> Backfilling is why accurate limits pay off; check past jobs with sacct.
:::

:::quiz single
A checkpoint takes 5 minutes and the system MTBF for your job size is 10 hours. Roughly how often should you checkpoint (Young)?
- [ ] Every 5 minutes
- [x] About every 77 minutes (√(2 · 5 · 600) ≈ 77)
- [ ] Every 10 hours
- [ ] Once at the end
> τ = √(2CM) = √(2 · 5 · 600) min ≈ 77 min.
:::

:::quiz multi
Which can change a floating-point result from one run to the next, even with the same input?
- [x] A different number of MPI processes or OpenMP threads
- [x] Dynamic loop scheduling or atomic floating-point additions
- [x] A different MPI implementation or library version
- [x] Compiling with -ffast-math
- [ ] Printing more digits
> Anything that changes the order of floating-point operations.
:::

:::quiz single
Why is an exact fixed-point (integer) reduction reproducible regardless of the number of processes?
- [ ] Integers are faster
- [x] Integer addition is associative, so every order and grouping gives the same exact result; the only rounding happens once, when converting back
- [ ] MPI reduces integers in a fixed order
- [ ] It uses Kahan summation internally
> The project shows bitwise identical results for 1, 2 and 4 processes.
:::

:::quiz single
What does Kahan (compensated) summation achieve?
- [ ] Bitwise reproducibility for any order
- [x] An error bound essentially independent of the number of terms, by carrying the rounding error of each addition into the next
- [ ] Exact results always
- [ ] Faster summation
> It improves accuracy, not order-independence, and -ffast-math can silently remove it.
:::

:::quiz multi
Which practices make tests of parallel code effective?
- [x] Running unit tests with several process counts, including non-powers of two and P = 1
- [x] Comparing with tolerances chosen from the numerics (atol + rtol·|b|)
- [x] Checking conserved quantities
- [x] Running a small MPI test suite in continuous integration
- [ ] Testing only on the largest machine
> Most bugs show up at small scale with the right process counts.
:::

:::quiz single
A job hangs on 2048 ranks. What is the most efficient first step?
- [ ] Add print statements everywhere and rerun
- [x] Collect stack traces from all processes (STAT, a parallel debugger, or gdb on each node) and group them: the odd group out usually reveals the bug
- [ ] Rerun with more nodes
- [ ] Increase the time limit
> For example, "all ranks in MPI_Allreduce except rank 17 in MPI_Recv".
:::

:::quiz single
How do you debug a specific MPI rank with gdb in a batch job?
- [ ] It's impossible
- [x] Make that rank print its host and PID and spin in a loop on a volatile variable, attach with gdb -p, clear the variable, continue
- [ ] Run gdb mpirun
- [ ] Use valgrind instead
> Or launch each rank under the debugger for small runs.
:::

:::quiz multi
Which statements about energy are true?
- [x] Lowering the CPU frequency can save energy for memory-bound codes with little slowdown
- [x] Energy to solution is a meaningful metric alongside time to solution
- [ ] Running on more nodes always saves energy
- [x] Poor parallel efficiency wastes energy and allocation
> More nodes at low efficiency use more node-hours for the same result.
:::

:::quiz single
What does ULFM add to MPI?
- [ ] Automatic checkpointing
- [x] Interfaces to detect process failures, revoke communicators, agree among survivors and shrink communicators, so applications can recover without restarting
- [ ] Faster collectives
- [ ] GPU support
> It's the basis for MPI's future fault-tolerance standard.
:::

:::quiz multi
Which belong in a reproducible record of a simulation result?
- [x] The code version (commit hash)
- [x] Input files and random seeds
- [x] Compiler, MPI and library versions and flags
- [x] The job configuration (nodes, ranks, threads)
- [ ] The user's password
> Spack environments and containers help capture the software stack.
:::

## Challenge questions

1. **How often will it fail?** A job uses 5000 nodes for 48 hours. Each node's MTBF is 20 years. What is the job's expected MTBF, the probability that it runs to completion without a failure, and the optimal checkpoint interval if a checkpoint takes 3 minutes?

:::answer Answer
Assuming independent, exponentially distributed failures:

- **Job MTBF.** The node MTBF is 20 × 8766 h = 175 320 h, so the job's MTBF is M = 175 320 / 5000 = 35 h.
- **Probability of no failure in 48 h.** exp(−48/35) = exp(−1.37) ≈ 0.25. Without checkpoints, the job has only a 25 % chance of finishing.
- **Young's interval.** τ = √(2 · 0.05 h · 35 h) = √3.5 ≈ 1.87 h, so about 26 checkpoints over the run, costing 1.3 h.
- **Expected loss.** About 48/35 ≈ 1.4 failures, each losing on average τ/2 ≈ 0.9 h plus the restart time.

Total expected overhead: about 2.6 h plus restarts, or 5–6 %, instead of a 75 % chance of losing up to 48 hours.
:::

2. **Different answers on Tuesday.** A colleague's CFD code gives a drag coefficient of 0.31274 on 64 processes and 0.31281 on 128. Is this a bug? How would you find out?

:::answer Answer
Not necessarily. The relative difference is 2·10⁻⁴. Changing P changes the summation order in every reduction, and in some solvers also the preconditioner: block Jacobi or additive Schwarz preconditioners depend on the decomposition (Module 26). With an iterative solver converged to a tolerance of 10⁻⁴, differences of that size are expected. For turbulent (chaotic) flows, instantaneous values diverge completely between runs, and only time-averaged quantities with error bars are comparable.

To decide:

1. Tighten the solver tolerance. The difference should shrink with it if it comes from the solver, and stay at rounding level if it comes from summation order.
2. Run the same P twice. With deterministic settings the results should be bitwise identical; if they aren't, there's nondeterminism, such as atomics or dynamic schedules.
3. Check conservation and the convergence history.
4. Test a third P. A bug at process boundaries usually produces differences that don't shrink with the tolerance, and often grow with P.
:::

3. **Fast math.** Turning on `-ffast-math` makes a code 15 % faster, and the results change in the 6th digit. Should you use it?

:::answer Answer
It depends on what changed, and why:

- `-ffast-math` allows reassociation (it can break Kahan summation and change reduction orders), assumes no NaNs or infinities (so `isnan` checks may be optimised away), flushes denormals to zero, and may use less accurate math functions.
- Find the part of the speedup you need. Often it is vectorised reductions, which `-fassociative-math` or `#pragma omp simd reduction` enable alone. The other parts of fast-math can stay off.
- Then validate: run the regression suite with tolerances derived from the physics. Check conserved quantities and whether the 6th-digit change exceeds the model's real uncertainty. For a weather model, it doesn't. For a code that subtracts large, nearly equal numbers, it may signal real trouble.
- Never apply it to code that relies on exact IEEE behaviour: compensated summation, interval arithmetic, NaN-based error handling.

A common compromise is to compile the hot kernels with selected fast-math flags, and everything else without.
:::

## Plan your project: reproducible summation

Sum 10⁶ values with random signs and magnitudes spread over 16 orders of magnitude (10⁻⁸ to 10⁸), distributed in blocks over 1, 2 and 4 processes (subcommunicators of the first k ranks, made with `MPI_Comm_split`). Compare two methods:

1. **Plain**: a local double sum, then `MPI_Allreduce` with `MPI_SUM`.
2. **Exact**: convert each value to a 128-bit integer number of units of 2⁻⁶⁰, add the integers locally, then reduce with a user-defined `MPI_Op` that adds 128-bit integers. Convert back to double once at the end.

Print both sums with all 17 significant digits for each process count, and the sum of the same data in reverse order on one process.

**Design decisions**

- Generate value i from i alone, with a counter-based generator (Module 28), so the data are identical for every process count.
- Fixed point with 2⁻⁶⁰ units:
    - the largest values (about 10⁸ ≈ 2²⁷) become about 2⁸⁷, and the sum of 10⁶ of them stays below 2¹⁰⁷, far from overflowing a signed 128-bit integer;
    - the smallest (about 10⁻⁸) keep about 33 significant bits;
    - `ldexp(x, 60)` scales by a power of two exactly, and the conversion to an integer truncates deterministically.
- The 128-bit type isn't an MPI type. Describe it as two `MPI_INT64_T` (`MPI_Type_contiguous`), and create a commutative operation that adds the values as `__int128` (`MPI_Op_create`). The operation is exact, so the reduction's order and tree don't matter.
- The plain sums are deterministic for a given process count and MPI implementation, but may differ between implementations, because their reduction trees differ.

**Milestones**

1. Data generation and the plain sum on 1 process, forwards and backwards.
2. The plain sum on 1, 2 and 4 processes with sub-communicators.
3. The fixed-point conversion and the local exact sum.
4. The user-defined type and operation, and the exact reduction.
5. Verify that the exact sums are bitwise identical in every configuration, and with both MPI implementations if available.

**Extensions**

- Add Kahan summation (this module's exercise) as a third method, and show that it is much closer to the exact sum but still P-dependent.
- Implement a superaccumulator that covers the whole double range with several 64-bit bins.
- Measure the cost of exact summation against the plain sum.
- Use the exact reduction for the dot products of a CG solver (Module 26), and check that the iteration counts become independent of P.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define N 1000000L
#define SCALE 60                       /* fixed point: units of 2^-60 */

static double u01(uint64_t i) {        /* counter-based uniform number in [0,1) */
    i += 0x9E3779B97F4A7C15ull;
    i = (i ^ (i >> 30)) * 0xBF58476D1CE4E5B9ull;
    i = (i ^ (i >> 27)) * 0x94D049BB133111EBull;
    return ((i ^ (i >> 31)) >> 11) * 0x1.0p-53;
}
/* value i: random sign and magnitude between 1e-8 and 1e8 */
static double val(long i) {
    int k = (int)(u01(i + N) * 17) - 8;
    return (u01(i) - 0.5) * pow(10.0, k);
}

/* user-defined reduction: add 128-bit integers (exact, so associative and commutative) */
static void add128(void *in, void *inout, int *len, MPI_Datatype *dt) {
    (void)dt;
    __int128 *a = in, *b = inout;
    for (int i = 0; i < *len; i++) b[i] += a[i];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Datatype t128;
    MPI_Type_contiguous(2, MPI_INT64_T, &t128);
    MPI_Type_commit(&t128);
    MPI_Op op128;
    MPI_Op_create(add128, 1, &op128);

    if (rank == 0) {
        printf("sum of %ld values with magnitudes from 1e-8 to 1e8\n\n", N);
        printf("%9s  %-24s %-24s %s\n", "processes", "plain double sum", "exact fixed-point sum", "plain - exact");
    }
    for (int k = 1; k <= P; k *= 2) {          /* use the first k processes: 1, 2, 4, ... */
        MPI_Comm sub;
        MPI_Comm_split(MPI_COMM_WORLD, rank < k ? 0 : MPI_UNDEFINED, rank, &sub);
        if (sub != MPI_COMM_NULL) {
            long lo = N * rank / k, hi = N * (rank + 1) / k;
            double s = 0, gs;
            __int128 q = 0, gq;
            for (long i = lo; i < hi; i++) {
                double x = val(i);
                s += x;                                        /* plain: rounding depends on the order */
                q += (__int128)ldexp(x, SCALE);                /* exact integer: x * 2^60, truncated */
            }
            MPI_Allreduce(&s, &gs, 1, MPI_DOUBLE, MPI_SUM, sub);
            MPI_Allreduce(&q, &gq, 1, t128, op128, sub);
            double exact = ldexp((double)gq, -SCALE);          /* one final rounding */
            if (rank == 0) printf("%9d  %-24.17g %-24.17g %.3g\n", k, gs, exact, gs - exact);
            MPI_Comm_free(&sub);
        }
    }
    /* the same data summed backwards on one process: plain summation depends on the order too */
    if (rank == 0) {
        double s = 0;
        for (long i = N - 1; i >= 0; i--) s += val(i);
        printf("%9s  %-24.17g (one process, summed in reverse order)\n", "1", s);
    }
    MPI_Op_free(&op128);
    MPI_Type_free(&t128);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L9–L10** The number of values, and the fixed-point scale: integers count units of 2⁻⁶⁰.
- **L12–L22** The data. Value i combines a random number in [−0.5, 0.5) with a random power of ten from 10⁻⁸ to 10⁸, each from the counter-based generator with its own counter (i and i + N). The data depend only on i, so every process count sums exactly the same numbers.
- **L25–L29** The user-defined reduction. MPI calls it with an input vector and an in-out vector of `*len` elements, and it must combine them elementwise into `inout`. Here each element is a 128-bit integer, and the operation is exact integer addition.
- **L36–L40** The MPI side of the 128-bit type: a contiguous type of two 64-bit integers, which has the right size and alignment for the `__int128` buffers. The operation is created as commutative (the second argument is 1), which allows MPI to use any reduction order. That freedom is harmless, because the operation is exact.
- **L46–L48** For k = 1, 2, 4, …, the first k processes form a sub-communicator. The others get `MPI_COMM_NULL` (from `MPI_UNDEFINED`) and skip this round.
- **L50–L57** Each member of the sub-communicator sums its block of the global index range in two ways:
    - **L55**: the plain sum. Each addition rounds, so the result depends on the order and grouping.
    - **L56**: the fixed-point sum. `ldexp(x, 60)` multiplies by 2⁶⁰ exactly, being only a change of exponent. The cast to `__int128` truncates towards zero, the same way every time for a given x. Integer addition is exact: the magnitudes stay far below 2¹²⁷.
- **L58–L59** The two reductions over the sub-communicator: the built-in `MPI_SUM` for the doubles, and the custom type and operation for the integers.
- **L60** The only rounding of the exact method: one conversion of the 128-bit total to double, which rounds to nearest, and an exact rescaling by 2⁻⁶⁰.
- **L61–L62** Report both sums with 17 significant digits, which is enough to distinguish any two doubles, and their difference. Then free the sub-communicator.
- **L66–L70** The same million values added in reverse order on one process, to show that the order alone changes the plain sum, even without any parallelism.
- **L71–L72** Free the operation and the type.

**Output on the course runner**

```text
sum of 1000000 values with magnitudes from 1e-8 to 1e8

processes  plain double sum         exact fixed-point sum    plain - exact
        1  -466213149.20605135      -466213149.2060287       -2.26e-05
        2  -466213149.2059145       -466213149.2060287       0.000114
        4  -466213149.20588338      -466213149.2060287       0.000145
        1  -466213149.20611072      (one process, summed in reverse order)
```

**Reading the results.**

- **The plain sum changes with the process count.** −466213149.20605135 on one process, …9145 on two, …88338 on four, and …611072 on one process summed backwards. These are four different answers from the same million numbers. The differences, up to 1.5·10⁻⁴, are about 3·10⁻¹³ relative to the sum. That is about what rounding errors of 1.1·10⁻¹⁶ per addition, applied to partial sums of up to 10⁸–10⁹, accumulate over 10⁶ additions. None of the four values is wrong by the standards of floating point, but none is bitwise reproducible across configurations.
- **The exact sum is identical in every configuration**, to all 17 digits and therefore to the last bit. Integer addition doesn't care how the work was divided or in which order MPI combined the parts.
- **Implementations differ too.** With Open MPI, the plain sum on 4 processes was −466213149.20588303 instead of …88338: a different reduction tree in the library gives a different last digit. The exact sums agree under both implementations, and also on 8 processes.
- **How exact is "exact"?** The fixed-point method is exact for the values truncated to multiples of 2⁻⁶⁰ ≈ 8.7·10⁻¹⁹. Over 10⁶ values, that truncation could shift the true sum by at most about 10⁻¹², far below the plain sum's error, and it is the same in every run. The single conversion to double at the end then rounds correctly. So the exact result is also the most accurate one. With only 53 bits for 9 integer digits, a double can represent the sum only to about 6·10⁻⁸, which is why the printed exact value ends where it does.
- **Cost.** The 128-bit additions and conversions make the local loop slightly slower, and generating the data dominates here anyway. The reduction moves 16 bytes instead of 8. For a scalar this is negligible. Libraries like ReproBLAS make the same guarantee for full-range doubles at about 2–4 times the cost of a plain sum.
- **When it matters.** It matters for debugging (comparing runs bit for bit across process counts), regression testing without tolerances, and legal or certification requirements. It also matters for algorithms whose control flow depends on a reduction, such as iteration counts or adaptive decisions, because different decisions on different runs make results diverge entirely. For everything else, tolerance-based testing (this module's exercise) is the practical standard.
:::
