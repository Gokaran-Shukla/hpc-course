---
title: "The HPC Toolchain: Compilers, Builds, Clusters and Batch Jobs"
part: Part I · Foundations of Parallel Computing
focus: ★★ Practical
time: 10 h
summary: Everything between your source code and a correctly placed parallel run on a supercomputer. Compilers for HPC (GCC, Clang, Intel, NVIDIA, Cray, AMD) and their OpenMP and optimisation flags; MPI compiler wrappers; vectorisation reports, sanitizers and debug builds; separate compilation, static and shared libraries, rpath; Make and CMake with OpenMP and MPI; the anatomy of a cluster (login and compute nodes, sockets, NUMA, interconnect, file systems); environment modules and Spack; SLURM in depth (sbatch, srun, salloc, job arrays, dependencies, accounting, the SLURM_* variables) and its PBS equivalents; process and thread placement and binding; reproducibility. Project - a launch planner that validates hybrid layouts, prints the placement map and writes the batch script.
---

The parallel programming models of this course are only half the story: on a real machine you also have to compile the code with the right flags, link the right libraries, ask the batch system for the right resources, and make sure every process and thread lands on its own core. Getting this wrong is the most common reason a correct parallel program runs slowly on a cluster. This module is your field guide.

## 4.1 Compilers for HPC

| Compiler | C command | OpenMP flag | Notes |
|---|---|---|---|
| GNU (GCC) | `gcc` | `-fopenmp` | everywhere; good OpenMP 4.5/5.x support; offload to NVIDIA/AMD GPUs if built for it |
| LLVM Clang | `clang` | `-fopenmp` | needs `libomp`; base of most vendor compilers |
| Intel oneAPI | `icx` (LLVM-based; old `icc` retired) | `-qopenmp` (or `-fiopenmp`) | strong vectoriser on Intel CPUs |
| NVIDIA HPC SDK | `nvc` | `-mp` (`-mp=gpu` for offload) | formerly PGI; OpenACC and GPU offload |
| HPE Cray CCE | `cc` (wrapper) | `-fopenmp` (on by default in some versions) | on Cray systems, `cc`/`CC`/`ftn` wrap the selected compiler and link MPI automatically |
| AMD AOCC / ROCm | `clang` | `-fopenmp` | AMD CPUs; `amdclang` with `--offload-arch` for GPUs |

**Optimisation flags** (GCC/Clang spelling):

| Flag | Effect |
|---|---|
| `-O0` | no optimisation; for debugging only |
| `-O2` | the standard optimised build: safe, includes most optimisations and vectorisation (GCC 12+) |
| `-O3` | more aggressive: more vectorisation, inlining, loop transformations; usually a little faster, occasionally slower |
| `-Ofast` | `-O3` + `-ffast-math`: allows reassociation and ignores NaN/Inf/signed zeros; results can change |
| `-march=native` | use every instruction of the build machine's CPU (AVX2, AVX-512): build on the compute node type you'll run on, or name it (`-march=znver4`, `-march=sapphirerapids`) |
| `-flto` | link-time optimisation across files |
| `-fprofile-generate` / `-fprofile-use` | profile-guided optimisation |
| `-g` | debug information (combine with `-O2` for profiling optimised code) |
| `-fopt-info-vec`, `-fopt-info-vec-missed` | report which loops were (not) vectorised (Clang: `-Rpass=loop-vectorize`) |
| `-fsanitize=address,undefined` / `thread` | run-time detection of memory errors / data races (Module 13) |
| `-Wall -Wextra` | warnings: keep them on and clean |

`-ffast-math` deserves a warning. It lets the compiler treat floating-point arithmetic as if it were associative, which enables vectorised reductions and other speedups, but it changes results, assumes no NaNs and infinities (so `isnan` checks can be removed!), and can flush tiny numbers to zero. Use it deliberately, and test.

**MPI compiler wrappers.** An MPI library provides `mpicc` (C), `mpicxx`/`mpic++` (C++) and `mpifort` (Fortran), which call the underlying compiler with the MPI include and library flags added. `mpicc --showme` (Open MPI) or `mpicc -show` (MPICH, Intel MPI) prints the real command. To combine MPI and OpenMP: `mpicc -O2 -fopenmp prog.c -o prog`. The wrapper uses the compiler it was built with; with Intel MPI, `mpiicx` selects the Intel compiler, and `OMPI_CC=clang mpicc` overrides Open MPI's choice.

:::quiz single
You compile `mpicc -O2 solver.c` but your code uses `#pragma omp parallel for`. What happens?
- [ ] The compiler errors out
- [x] The pragmas are ignored (perhaps with a warning under `-Wall`) and the program runs with one thread per process
- [ ] OpenMP is enabled automatically by mpicc
- [ ] Each MPI process uses all cores of the node
> Without `-fopenmp`, gcc ignores OpenMP pragmas (`-Wall` reports "ignoring #pragma omp"). The code is still correct, just not threaded.
:::

:::quiz multi
Which statements about `-ffast-math` are true?
- [x] It can change the numerical result of a sum
- [x] It allows the compiler to assume there are no NaN or infinity values
- [x] It can enable vectorisation of floating-point reductions that is otherwise forbidden
- [ ] It only affects speed, never results
> Reordering a sum changes the rounding. Assuming no NaNs can remove explicit `isnan` checks.
:::

## 4.2 Building: compiling, linking, libraries, Make and CMake

A program of several files is compiled file by file (`-c` produces an object file) and then linked:

```bash norun
gcc -O2 -fopenmp -c grid.c   -o grid.o
gcc -O2 -fopenmp -c solver.c -o solver.o
gcc -O2 -fopenmp grid.o solver.o -o solver -lm
```

The OpenMP flag must be given **both** when compiling (to translate the pragmas) and when linking (to link the OpenMP runtime, `libgomp` for GCC). Libraries:

- **Static** (`libfoo.a`): copied into the executable at link time.
- **Shared** (`libfoo.so`): loaded at run time. The loader searches the `rpath` recorded in the executable (`-Wl,-rpath,/path`), then `LD_LIBRARY_PATH`, then system directories. `ldd ./solver` shows which shared libraries will be used, the first thing to check when a job fails with "cannot open shared object file" or mixes two MPI installations.
- Link options: `-I/path/include` (headers), `-L/path/lib -lfoo` (library); **order matters** for static libraries: a library must come after the objects that use it.

A minimal **Makefile** for a hybrid code:

```make norun
CC      = mpicc
CFLAGS  = -O2 -march=native -fopenmp -Wall
LDLIBS  = -lm
OBJS    = main.o grid.o solver.o io.o

solver: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ $(LDLIBS)

%.o: %.c grid.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) solver
```

`make -j 8` compiles 8 files in parallel. For portable projects, **CMake** finds compilers and libraries for you:

```cmake norun
cmake_minimum_required(VERSION 3.20)
project(solver C)
find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
add_executable(solver main.c grid.c solver.c io.c)
target_link_libraries(solver PRIVATE MPI::MPI_C OpenMP::OpenMP_C m)
target_compile_options(solver PRIVATE -O2 -Wall)
```

Build out of the source tree: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.

:::quiz single
A program links fine, but at run time on a compute node it fails: "error while loading shared libraries: libmpi.so.40: cannot open shared object file". What is the most likely fix?
- [ ] Recompile with `-O0`
- [x] Load the same MPI module in the job script as at build time (or set the rpath/LD_LIBRARY_PATH to that MPI's lib directory)
- [ ] Add `-fopenmp`
- [ ] Use `mpirun -np 1`
> The executable needs the MPI shared library at run time; the batch job's environment didn't have it on its search path.
:::

## 4.3 The anatomy of a cluster

:::figure A cluster: users log in to login nodes; jobs run on compute nodes connected by a fast network to each other and to a parallel file system.
<svg viewBox="0 0 640 230" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12">
<rect x="10" y="20" width="120" height="50" rx="6" fill="#4c8bf5" opacity=".85"/><text x="22" y="50" fill="#fff">login node(s)</text>
<rect x="10" y="150" width="120" height="50" rx="6" fill="#7a5af5" opacity=".85"/><text x="20" y="172" fill="#fff">scheduler</text><text x="20" y="188" fill="#fff">(SLURM)</text>
<line x1="70" y1="70" x2="70" y2="150" stroke="currentColor" opacity=".5"/>
<rect x="170" y="95" width="300" height="18" rx="4" fill="#f2a93b" opacity=".85"/><text x="250" y="108" fill="#fff">high-speed interconnect</text>
<g fill="none" stroke="currentColor" opacity=".7"><rect x="175" y="20" width="62" height="60" rx="4"/><rect x="247" y="20" width="62" height="60" rx="4"/><rect x="319" y="20" width="62" height="60" rx="4"/><rect x="391" y="20" width="62" height="60" rx="4"/><rect x="175" y="130" width="62" height="60" rx="4"/><rect x="247" y="130" width="62" height="60" rx="4"/><rect x="319" y="130" width="62" height="60" rx="4"/><rect x="391" y="130" width="62" height="60" rx="4"/></g>
<text x="230" y="215" fill="currentColor">compute nodes (each: 2 sockets × many cores)</text>
<rect x="510" y="70" width="120" height="70" rx="6" fill="#2e9e6b" opacity=".85"/><text x="522" y="98" fill="#fff">parallel file</text><text x="522" y="116" fill="#fff">system ($SCRATCH)</text>
<line x1="470" y1="104" x2="510" y2="104" stroke="currentColor" opacity=".5"/>
<line x1="130" y1="45" x2="170" y2="104" stroke="currentColor" opacity=".5"/>
</svg>
:::

- **Login nodes**: where you edit, compile and submit. Shared by everyone: never run heavy computations there.
- **Compute nodes**: where jobs run, allocated by the scheduler. A typical CPU node has **2 sockets**, each a multi-core processor (32–96 cores) with its own memory controllers: a **NUMA** node (Non-Uniform Memory Access: memory attached to the other socket is slower to reach). Some nodes have GPUs. Cores may run 2 **hardware threads** (SMT/hyper-threading); HPC codes usually use one thread per physical core.
- **Interconnect**: a low-latency network (InfiniBand, HPE Slingshot, Omni-Path) with latencies of 1–2 µs and 25–50 GB/s per link, used by MPI.
- **File systems**: `$HOME` (small, backed up, slow: source code), a parallel file system such as Lustre or GPFS (`$SCRATCH` or `/work`: large, fast for big files, often purged and not backed up), and sometimes node-local SSDs (`$TMPDIR`). Millions of small files are a parallel file system's worst case.

**Software environment.** Clusters provide many versions of compilers and libraries through **environment modules** (Lmod or Environment Modules):

```bash norun
module avail                  # what is installed
module spider openmpi         # search (Lmod), including versions hidden behind compilers
module load gcc/13.2 openmpi/4.1.6
module list                   # what is loaded now
module purge                  # unload everything (start job scripts with this)
```

Loading a module sets `PATH`, `LD_LIBRARY_PATH` and friends. Compile and run with the **same** modules. **Spack** and **EasyBuild** are package managers that build HPC software stacks with consistent compilers and MPI; containers (**Apptainer**, formerly Singularity) package a whole environment, but must use the host's MPI and network drivers to run fast across nodes.

:::quiz multi
Which of these are good practice on a cluster?
- [x] Compiling on a login node
- [ ] Running a 2-hour simulation on a login node
- [x] Writing large output files to the parallel scratch file system
- [ ] Creating ten million tiny files in one directory on Lustre
- [x] Starting job scripts with `module purge` and loading exactly the modules used to build the code
> Metadata operations (creating, opening files) are the parallel file system's bottleneck; write fewer, larger files (Module 21).
:::

## 4.4 Batch jobs with SLURM

Compute nodes are allocated by a **batch scheduler**. SLURM is the most widespread; PBS Pro, Torque, LSF and Flux follow the same principles. You write a **job script** whose `#SBATCH` lines describe the resources, submit it with `sbatch`, and the scheduler runs it when the resources become free.

```bash norun
#!/bin/bash
#SBATCH --job-name=heat
#SBATCH --partition=compute         # queue / node type
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8         # MPI ranks per node
#SBATCH --cpus-per-task=8           # cores per rank (OpenMP threads)
#SBATCH --mem=200G                  # memory per node
#SBATCH --time=01:30:00             # wall-time limit: the job is killed after this
#SBATCH --output=heat-%j.out        # %j = job id
#SBATCH --account=myproject         # who pays

module purge
module load gcc/13.2 openmpi/4.1.6

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores OMP_PROC_BIND=close
srun ./heat input.cfg               # launches 2 x 8 = 16 ranks, each pinned to 8 cores
```

Key concepts and options:

| Option | Meaning |
|---|---|
| `--nodes=N` (`-N`) | number of nodes |
| `--ntasks=n` (`-n`) | total number of tasks (MPI ranks) |
| `--ntasks-per-node=k` | ranks per node |
| `--cpus-per-task=c` (`-c`) | cores reserved per rank; set `OMP_NUM_THREADS` from it |
| `--mem=X` / `--mem-per-cpu=X` | memory per node / per allocated core |
| `--time=T` (`-t`) | wall-time limit (`minutes`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM:SS`) |
| `--exclusive` | don't share the nodes with other jobs (important for performance measurements) |
| `--gres=gpu:4` / `--gpus-per-node=4` | generic resources such as GPUs |
| `--array=0-99%10` | a job array of 100 independent tasks, at most 10 at once (`$SLURM_ARRAY_TASK_ID`) |
| `--dependency=afterok:JOBID` | start only after another job finished successfully |
| `--constraint=feature` | node features (CPU type, memory size) |

Commands:

| Command | Purpose |
|---|---|
| `sbatch job.sh` | submit a script; prints the job id |
| `squeue -u $USER` | your pending (PD) and running (R) jobs, with the reason for waiting |
| `scancel JOBID` | cancel |
| `salloc -N 1 -t 30` | interactive allocation; then `srun` inside it |
| `srun` | launch a parallel job step inside an allocation (preferred over `mpirun` on SLURM systems: it knows the allocation and binds processes) |
| `sinfo` | partitions and node states |
| `sacct -j JOBID --format=JobID,Elapsed,MaxRSS,State` | accounting after the job: elapsed time, peak memory |
| `scontrol show job JOBID` | full details |

Inside the job, SLURM sets variables such as `SLURM_JOB_ID`, `SLURM_NNODES`, `SLURM_NTASKS`, `SLURM_CPUS_PER_TASK`, `SLURM_JOB_NODELIST` (compressed, like `node[012-015,020]`), `SLURM_PROCID` (the global rank of a task) and `SLURM_LOCALID` (its rank within the node).

**How the queue works.** The scheduler orders pending jobs by **priority** (fair share: how much your project used recently; job age; size), and uses **backfilling**: a small, short job can jump ahead if it fits into a gap without delaying the top job. Hence: request a realistic `--time`; shorter jobs start sooner. Jobs are charged in **core-hours** (or node-hours): with `--exclusive` you pay for the whole node, whatever you use.

PBS equivalents: `qsub` / `qstat` / `qdel`; `#PBS -l select=2:ncpus=64:mpiprocs=8:ompthreads=8`, `#PBS -l walltime=01:30:00`; `$PBS_NODEFILE`.

:::quiz single
A job script has `--nodes=2 --ntasks-per-node=4 --cpus-per-task=16` but no `OMP_NUM_THREADS`. Each node has 64 cores. What is a likely problem?
- [ ] SLURM refuses the job
- [x] Each of the 8 ranks may start as many OpenMP threads as it sees cores, oversubscribing the node, or only one thread if the runtime respects the binding mask; either way, not the intended 16
- [ ] Each rank automatically gets 16 threads
- [ ] The job runs only one rank per node
> Always set `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` explicitly.
:::

:::quiz multi
Which changes are likely to make a job start sooner in a busy queue?
- [x] Requesting a wall time close to what the job actually needs instead of the maximum
- [x] Requesting fewer nodes if the code doesn't scale well anyway
- [ ] Submitting the same job 20 times
- [x] Using a job array for many small independent runs instead of one huge job that waits for all nodes at once
> Backfilling favours short, small jobs. Duplicate submissions waste your fair-share allocation (and annoy administrators).
:::

:::exercise Parse a SLURM time limit
Write `long slurm_seconds(const char *s)` converting SLURM time formats to seconds: `"M"` (minutes), `"M:S"`, `"H:M:S"`, `"D-H"`, `"D-H:M"`, `"D-H:M:S"`. Return -1 for an empty string.
```c starter
#include <stdio.h>
#include <string.h>
long slurm_seconds(const char *s) {
    long h = 0, m = 0, sec = 0;
    sscanf(s, "%ld:%ld:%ld", &h, &m, &sec);
    return h * 3600 + m * 60 + sec;
}
```
```c solution
#include <stdio.h>
#include <string.h>
long slurm_seconds(const char *s) {
    if (!s || !*s) return -1;
    long days = 0, f[3] = {0, 0, 0};
    const char *dash = strchr(s, '-');
    if (dash) { sscanf(s, "%ld", &days); s = dash + 1; }       /* the days part, if present */
    int n = sscanf(s, "%ld:%ld:%ld", &f[0], &f[1], &f[2]);     /* 1, 2 or 3 numbers */
    long t;
    if (dash) {                                                /* after a day: H, H:M or H:M:S */
        t = f[0] * 3600 + (n > 1 ? f[1] * 60 : 0) + (n > 2 ? f[2] : 0);
    } else if (n == 1) t = f[0] * 60;                          /* M */
    else if (n == 2) t = f[0] * 60 + f[1];                     /* M:S */
    else t = f[0] * 3600 + f[1] * 60 + f[2];                   /* H:M:S */
    return days * 86400 + t;
}
```
```c tests
int main(void) {
    CHECK_INT(slurm_seconds("30"), 1800);
    CHECK_INT(slurm_seconds("90:30"), 5430);
    CHECK_INT(slurm_seconds("01:30:00"), 5400);
    CHECK_INT(slurm_seconds("2-12"), 2 * 86400 + 12 * 3600);
    CHECK_INT(slurm_seconds("1-02:30"), 86400 + 2 * 3600 + 30 * 60);
    CHECK_INT(slurm_seconds("14-00:00:00"), 14 * 86400);
    CHECK_INT(slurm_seconds(""), -1);
    return CM_DONE();
}
```
- **L4** An empty string is not a valid time.
- **L6–L7** A dash means the string starts with days: read them, then continue after the dash.
- **L8** `sscanf` returns how many numbers it converted, which tells us which format we have. The starter assumed every string was `H:M:S`, so `"30"` (30 minutes) became 30 hours and `"90:30"` became 90 hours 30 minutes.
- **L10–L11** After a day count, the fields are hours, then optional minutes and seconds.
- **L12–L14** Without days, one number is minutes, two are minutes and seconds, three are hours, minutes and seconds: SLURM's rules, which are not the same as "read from the right".
- **L15** Add the days.
:::

:::exercise Expand a node list
SLURM writes node lists in compressed form, like `node[01-03,07]`. Write `int expand_nodelist(const char *s, char out[][32], int max)` that writes the individual host names to `out` and returns how many there are. Support one prefix followed either by nothing (a single host) or by a bracket list of numbers and ranges; keep the zero padding of the numbers (`01-03` gives `01 02 03`).
```c starter
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int expand_nodelist(const char *s, char out[][32], int max) {
    const char *br = strchr(s, '[');
    if (!br) { snprintf(out[0], 32, "%s", s); return 1; }
    int count = 0;
    char prefix[32];
    snprintf(prefix, sizeof prefix, "%.*s", (int)(br - s), s);
    const char *p = br + 1;
    while (*p && *p != ']' && count < max) {
        long a = strtol(p, (char **)&p, 10);
        snprintf(out[count++], 32, "%s%ld", prefix, a);
        if (*p == ',') p++;
        else if (*p == '-') { p++; strtol(p, (char **)&p, 10); if (*p == ',') p++; }
    }
    return count;
}
```
```c solution
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int expand_nodelist(const char *s, char out[][32], int max) {
    const char *br = strchr(s, '[');
    if (!br) { snprintf(out[0], 32, "%s", s); return 1; }       /* a single host */
    int count = 0;
    char prefix[32];
    snprintf(prefix, sizeof prefix, "%.*s", (int)(br - s), s);  /* text before '[' */
    const char *p = br + 1;
    while (*p && *p != ']' && count < max) {
        const char *start = p;
        long a = strtol(p, (char **)&p, 10);
        int width = (int)(p - start);                           /* digits written: keeps zero padding */
        long b = a;
        if (*p == '-') { p++; b = strtol(p, (char **)&p, 10); } /* a range a-b */
        for (long k = a; k <= b && count < max; k++)
            if (snprintf(out[count++], 32, "%s%0*ld", prefix, width, k) >= 32) return -1;   /* name too long */
        if (*p == ',') p++;
    }
    return count;
}
```
```c tests
int main(void) {
    char h[16][32];
    int n = expand_nodelist("node[01-03,07]", h, 16);
    CHECK_INT(n, 4);
    CHECK(strcmp(h[0], "node01") == 0);
    CHECK(strcmp(h[2], "node03") == 0);
    CHECK(strcmp(h[3], "node07") == 0);
    n = expand_nodelist("cn[098-101]", h, 16);
    CHECK_INT(n, 4);
    CHECK(strcmp(h[0], "cn098") == 0);
    CHECK(strcmp(h[3], "cn101") == 0);
    n = expand_nodelist("gpu7", h, 16);
    CHECK_INT(n, 1);
    CHECK(strcmp(h[0], "gpu7") == 0);
    return CM_DONE();
}
```
- **L6** No bracket: the string is one host name.
- **L8–L9** The prefix is everything before `[`.
- **L11–L14** Read a number and remember how many characters it used: `01` has width 2, so we can print `02`, `03` with the same padding. The starter printed `node1` instead of `node01`.
- **L15–L16** A dash introduces a range end; otherwise the "range" is the single number.
- **L17–L18** Emit every host of the range with the original width (`%0*ld` takes the width as an argument); `snprintf` returns the length it *wanted* to write, so a result of 32 or more means the name didn't fit. The starter skipped the inner numbers of ranges, giving 2 hosts instead of 4.
- **L19** Move past the comma to the next item.
:::

## 4.5 Placement and binding: where do processes and threads run?

Getting the right number of cores is not enough: each process and thread should be **bound** to its own core, close to its memory. Unbound threads migrate between cores (losing their cache contents), and two threads may end up time-sharing one core while another core idles.

**MPI processes.** `srun --cpu-bind=cores` (SLURM) or `mpirun --map-by ppr:4:socket:pe=8 --bind-to core` (Open MPI: 4 ranks per socket, 8 cores each) set each rank's CPU mask. `--cpu-bind=verbose` / `--report-bindings` print it.

**OpenMP threads** run within their rank's mask, placed by:

| Variable | Meaning |
|---|---|
| `OMP_NUM_THREADS=8` | threads per team |
| `OMP_PLACES=cores` (or `threads`, `sockets`, `ll_caches`, `numa_domains`, or an explicit list `{0:4},{4:4}`) | the units threads are bound to |
| `OMP_PROC_BIND=close` | threads on consecutive places, near the master (good for cache sharing) |
| `OMP_PROC_BIND=spread` | threads spread over the places (more memory bandwidth from several NUMA domains) |
| `OMP_DISPLAY_AFFINITY=true` | print where each thread runs |
| `OMP_DISPLAY_ENV=true` | print all OpenMP settings at start-up |

Tools: `lstopo` (hwloc) draws the node's topology; `numactl --hardware` shows NUMA domains; `taskset -cp PID` shows a process's mask; `hwloc-bind` and `numactl --cpunodebind --membind` bind manually.

**Choosing a hybrid layout.** On a 2 × 32-core node, options include 64 ranks × 1 thread (pure MPI), 2 ranks × 32 threads (one rank per socket), 8 × 8 or 16 × 4. Good layouts keep each rank's threads within one socket (or one NUMA domain) and use every core. Which is fastest depends on the code (Module 23); the project builds a tool to check layouts. Never put more threads on a node than the cores you were allocated: the threads take turns on the cores, and with Linux control groups (which SLURM uses) the job may even be throttled, making it slower than with fewer threads. The project of Module 3 showed exactly that effect on the shared runner.

:::quiz single
Each node has 2 sockets × 24 cores. Which layout keeps every rank's threads inside one socket and uses all cores?
- [ ] 5 ranks × 9 threads per node
- [x] 4 ranks × 12 threads per node
- [ ] 3 ranks × 16 threads per node
- [ ] 2 ranks × 32 threads per node
> 4 × 12 = 48 and 12 divides 24. 3 × 16 = 48 uses all cores but a 16-thread rank can't fit inside 24-core sockets twice: the second rank would straddle both sockets. 5 × 9 leaves 3 cores idle and also straddles. 2 × 32 oversubscribes.
:::

:::quiz multi
What do `OMP_PLACES=cores` and `OMP_PROC_BIND=close` do for a rank with 8 threads bound to cores 16–23?
- [x] Each thread is pinned to one of the rank's cores
- [x] Thread 0 runs on core 16, thread 1 on core 17, and so on
- [ ] The threads can move freely to cores 0–15 if those are idle
- [ ] It sets the number of threads to 8
> Places restrict threads to the rank's CPU mask; `close` assigns consecutive places. The thread count comes from `OMP_NUM_THREADS`.
:::

:::exercise Threads per rank
For a node with `sockets` sockets of `cps` cores each and a requested number of ranks per node, compute the OpenMP threads per rank so that all cores are used and no rank spans two sockets. Write `int threads_per_rank(int sockets, int cps, int ranks)` returning that number, or -1 if no such layout exists (the cores don't divide evenly among the ranks, or a rank would have to span sockets).
```c starter
int threads_per_rank(int sockets, int cps, int ranks) {
    return sockets * cps / ranks;
}
```
```c solution
int threads_per_rank(int sockets, int cps, int ranks) {
    int cores = sockets * cps;
    if (ranks <= 0 || cores % ranks) return -1;        /* must use every core, evenly */
    int t = cores / ranks;
    if (t > cps) return -1;                            /* larger than a socket: spans sockets */
    if (cps % t) return -1;                            /* ranks would straddle a socket boundary */
    return t;
}
```
```c tests
int main(void) {
    CHECK_INT(threads_per_rank(2, 32, 8), 8);
    CHECK_INT(threads_per_rank(2, 32, 2), 32);
    CHECK_INT(threads_per_rank(2, 32, 64), 1);
    CHECK_INT(threads_per_rank(2, 24, 4), 12);
    CHECK_INT(threads_per_rank(2, 24, 3), -1);     /* 16 threads: the second rank straddles */
    CHECK_INT(threads_per_rank(2, 32, 6), -1);     /* 64 cores don't divide by 6 */
    CHECK_INT(threads_per_rank(2, 32, 1), -1);     /* one rank of 64 threads spans both sockets */
    return CM_DONE();
}
```
- **L2–L3** All cores must be used evenly, so the ranks must divide the node's cores; the starter's integer division silently dropped the remainder (6 ranks would get 10 threads each, leaving 4 cores idle).
- **L4** The candidate thread count.
- **L5** A rank larger than a socket necessarily spans two sockets: reject it. (Some codes deliberately run one rank per node across both sockets; this rule is the stricter "one socket per rank" policy of the exercise.)
- **L6** With block placement, ranks fill the cores in order, so a rank stays inside a socket only if its thread count divides the socket's cores: 16 threads on 24-core sockets would put the second rank on cores 16–31, across the socket boundary at 24.
:::

## 4.6 Reproducibility and good habits

A performance or correctness result is only useful if you can reproduce it. For every run, record:

- the **code version** (git commit hash; print it from the program: `-DGIT_HASH=\"$(git rev-parse --short HEAD)\"`);
- the **environment**: `module list`, compiler and MPI versions (`mpicc --version`, `ompi_info`), relevant environment variables (`OMP_*`, `SLURM_*`);
- the **resources and layout**: nodes, ranks, threads, binding (`OMP_DISPLAY_AFFINITY=true` output);
- **inputs and parameters**, and the output (keep the job's `.out` file).

Also: test on small problems in an interactive allocation before submitting big jobs; check results against a serial reference; use job arrays for parameter studies; and checkpoint long runs so a crash or the wall-time limit doesn't lose everything (Module 31).

:::quiz multi
A colleague reports "the code got 30% slower since last month" on the cluster. Which records would help find out why?
- [x] The git commit used in each run
- [x] The modules (compiler, MPI) loaded in each run
- [x] The node type and the number of ranks and threads in each run
- [x] Whether the nodes were exclusive or shared
> Any of these can explain a 30% change: code, toolchain, hardware, layout, or interference from other jobs.
:::

## Review quiz

:::quiz single
What does `mpicc --showme` (Open MPI) display?
- [ ] The MPI processes currently running
- [x] The full underlying compiler command, with MPI's include and library flags
- [ ] The MPI version only
- [ ] The nodes in the allocation
> Wrapper compilers just add flags; `--showme` (MPICH: `-show`) reveals them, useful for debugging build problems.
:::

:::quiz multi
Which SLURM commands give information about a job that has already finished?
- [x] `sacct -j JOBID`
- [ ] `squeue -j JOBID`
- [x] The job's output file written via `--output`
- [ ] `sinfo`
> `squeue` shows only pending and running jobs; `sinfo` shows partitions and nodes.
:::

:::quiz single
A job array is submitted with `#SBATCH --array=1-50%5`. What happens?
- [ ] 50 nodes are allocated to one job
- [x] 50 independent tasks are created, of which at most 5 run at the same time; each sees its index in `SLURM_ARRAY_TASK_ID`
- [ ] The job runs 5 times with 50 ranks
- [ ] Tasks 1 to 5 run, the rest are discarded
> Job arrays are the standard way to run parameter studies of independent runs.
:::

:::quiz multi
Why should HPC jobs normally bind processes and threads to cores?
- [x] Threads that migrate between cores lose their cached data
- [x] Without binding, two threads may share a core while another core idles
- [x] Binding keeps a thread near the NUMA memory it first touched
- [ ] Binding increases the clock frequency
> Placement is a recurring theme: Module 9 measures its effect.
:::

:::quiz single
Your hybrid job starts 16 ranks per node with `mpirun` but **without** binding the ranks, then uses 4 threads per rank with `OMP_PROC_BIND=spread`. It is much slower than expected. A likely reason?
- [ ] spread is always slower than close
- [x] Every rank sees the whole node as its places, so each rank spreads its 4 threads over the same few cores of the node, and threads of different ranks pile up on those cores while others idle
- [ ] spread disables vectorisation
- [ ] spread changes the number of threads
> OpenMP places threads within the CPU set the process was given. Without per-rank binding that set is the whole node for every rank, so all ranks choose the same cores. Bind ranks first (`srun --cpu-bind=cores`, `--map-by … --bind-to core`), then spread or close works within each rank's own cores.
:::

## Challenge questions

1. **The mysterious slow cluster run.** A hybrid code runs in 100 s on your workstation (1 rank × 16 threads). On the cluster, with `#SBATCH --nodes=1 --ntasks=1` and `OMP_NUM_THREADS=16`, it takes 900 s. Diagnose.

:::answer Answer
`--ntasks=1` without `--cpus-per-task` gives the task **one** CPU by default. SLURM confines the job to that CPU with a control group, so all 16 threads share one core (and may be throttled): roughly 16× slower than on 16 cores, minus whatever the workstation's cores were worth. Fix: `#SBATCH --cpus-per-task=16`, `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`, and launch with `srun`. Checks to confirm: `OMP_DISPLAY_AFFINITY=true` (all threads report the same core), `taskset -cp` on the process, or `sacct` showing CPU time ≈ elapsed time (one core busy) instead of 16× elapsed.
:::

2. **Which layout to try first?** Your 2-D stencil code (MPI + OpenMP) must run on 8 nodes of 2 × 64 cores with 4 NUMA domains per socket. Propose three layouts worth comparing and write the SLURM lines for one of them.

:::answer Answer
Each node has 128 cores in 8 NUMA domains of 16 cores. Sensible candidates:

- **Pure MPI**: 128 ranks per node × 1 thread (1024 ranks): no NUMA problems, but the most messages and memory for halos/buffers.
- **One rank per NUMA domain**: 8 ranks × 16 threads per node (64 ranks): threads share a NUMA domain's memory and L3 cache; usually a sweet spot for stencils.
- **One rank per socket**: 2 ranks × 64 threads (16 ranks): fewest messages, but each rank's threads span 4 NUMA domains, so first-touch placement must be right (Module 9).

For the second: `#SBATCH --nodes=8`, `#SBATCH --ntasks-per-node=8`, `#SBATCH --cpus-per-task=16`, `#SBATCH --exclusive`, then `export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close` and `srun --cpu-bind=cores ./stencil`. Compare the time per step of all three on the real problem size; the best layout often depends on the problem size per node.
:::

3. **Compile once, run anywhere?** You compiled with `-O3 -march=native` on the login node (an Intel Sapphire Rapids CPU), and the job crashes with "Illegal instruction" on the AMD nodes of another partition. Why, and what are the options?

:::answer Answer
`-march=native` generated instructions available on the login node (e.g. AVX-512 variants or AMX) that the compute nodes' CPU doesn't support; the first such instruction raises SIGILL. Options: compile on (or for) the target nodes (`srun -p amd make`, or `-march=znver4`); target a common baseline that all nodes support (`-march=x86-64-v3` for AVX2-era CPUs); or build function multi-versioning (`__attribute__((target_clones("avx512f","avx2","default")))`) for the hot kernels so one binary picks the best path at run time.
:::

## Plan your project: a hybrid launch planner

Write `planner.c`, a tool that takes a node description (sockets, cores per socket, memory) and a list of candidate hybrid layouts (nodes, ranks per node, threads per rank, time, memory), and for each layout:

1. **validates** it: rejects oversubscription and memory requests above the node's memory; notes idle cores, ranks that don't divide over sockets, and ranks that straddle a socket boundary;
2. **draws the placement map** of one node: which rank runs on each core (block placement with consecutive cores per rank, as `--cpu-bind=cores` with `OMP_PROC_BIND=close` gives);
3. **writes the SLURM script** for a chosen layout.

**Design decisions**

- Represent the node and the layout as two small structs; keep checking, drawing and script generation in separate functions so each can be tested.
- Decide which problems are errors (the job can't run as intended: more threads than cores, more memory than the node has) and which are warnings (it runs, but inefficiently: idle cores, a rank spanning two sockets).
- For the map, assign rank *r*'s thread *t* to core *r·T + t*, and print one line per socket, using one character per rank.

**Milestones**: (1) structs and the oversubscription check; (2) all checks; (3) placement map; (4) script output; (5) a table of five layouts including bad ones.

**Extensions**: read the node description from `lscpu` output or hwloc; support `spread` binding and hardware threads; compute the core-hours each layout costs for a given run time; add NUMA domains (several per socket) and warn when a rank straddles one.

:::answer Full solution with line-by-line explanation
```c
#include <stdio.h>
#include <string.h>

/* A cluster node: sockets x cores per socket (hardware threads ignored: one thread per core) */
typedef struct { const char *name; int sockets, cores_per_socket; long mem_gb; } Node;
/* A hybrid MPI + OpenMP job layout */
typedef struct { int nodes, ranks_per_node, threads_per_rank; const char *time; long mem_gb; } Layout;

/* Check a layout against the node; print problems; return the number of errors */
static int check(const Node *n, const Layout *l) {
    int cores = n->sockets * n->cores_per_socket, used = l->ranks_per_node * l->threads_per_rank, err = 0;
    if (used > cores) { printf("  ERROR: %d threads per node on %d cores: oversubscribed\n", used, cores); err++; }
    else if (used < cores) printf("  note: %d of %d cores per node idle\n", cores - used, cores);
    if (l->ranks_per_node % n->sockets)
        printf("  note: %d ranks per node don't divide evenly over %d sockets\n", l->ranks_per_node, n->sockets);
    if (n->cores_per_socket % l->threads_per_rank)
        printf("  warning: %d threads per rank don't divide %d cores per socket: some ranks span two sockets\n",
               l->threads_per_rank, n->cores_per_socket);
    if (l->mem_gb > n->mem_gb) { printf("  ERROR: %ld GB requested per node, node has %ld GB\n", l->mem_gb, n->mem_gb); err++; }
    return err;
}

/* Print the batch script for the layout */
static void script(const Layout *l, const char *exe) {
    printf("#!/bin/bash\n");
    printf("#SBATCH --job-name=hybrid\n");
    printf("#SBATCH --nodes=%d\n", l->nodes);
    printf("#SBATCH --ntasks-per-node=%d\n", l->ranks_per_node);
    printf("#SBATCH --cpus-per-task=%d\n", l->threads_per_rank);
    printf("#SBATCH --mem=%ldG\n", l->mem_gb);
    printf("#SBATCH --time=%s\n", l->time);
    printf("#SBATCH --exclusive\n\n");
    printf("module purge\nmodule load gcc openmpi\n\n");
    printf("export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK\n");
    printf("export OMP_PLACES=cores\nexport OMP_PROC_BIND=close\n\n");
    printf("srun --cpu-bind=cores %s\n", exe);
}

/* Show which core every rank and thread of node 0 runs on (block placement, close binding) */
static void placement(const Node *n, const Layout *l) {
    const char *label = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@#";
    int cores = n->sockets * n->cores_per_socket;
    char map[256];
    memset(map, '.', sizeof map);
    for (int r = 0; r < l->ranks_per_node; r++)
        for (int t = 0; t < l->threads_per_rank; t++) {
            int core = r * l->threads_per_rank + t;            /* consecutive cores for one rank */
            if (core < cores) map[core] = label[r % 64];
        }
    for (int s = 0; s < n->sockets; s++) {
        printf("  socket %d: ", s);
        for (int c = 0; c < n->cores_per_socket; c++) putchar(map[s * n->cores_per_socket + c]);
        putchar('\n');
    }
}

int main(void) {
    Node node = {"2 x 32-core CPUs, 256 GB", 2, 32, 256};
    Layout layouts[] = {
        {4, 64, 1, "02:00:00", 200},     /* pure MPI */
        {4, 2, 32, "02:00:00", 200},     /* one rank per socket */
        {4, 8, 8, "02:00:00", 200},      /* 8 ranks x 8 threads */
        {4, 6, 10, "02:00:00", 200},     /* threads don't fit the sockets */
        {4, 16, 8, "02:00:00", 300},     /* too many threads and too much memory */
    };
    for (int i = 0; i < 5; i++) {
        const Layout *l = &layouts[i];
        printf("=== layout %d: %d nodes x %d ranks x %d threads = %d ranks, %d threads in total ===\n", i + 1,
               l->nodes, l->ranks_per_node, l->threads_per_rank, l->nodes * l->ranks_per_node,
               l->nodes * l->ranks_per_node * l->threads_per_rank);
        int err = check(&node, l);
        if (err) { printf("  -> rejected\n\n"); continue; }
        placement(&node, l);
        if (i == 2) { printf("\n"); script(l, "./solver"); }
        printf("\n");
    }
    return 0;
}
```
- **L5–L7** The two data types: a node (sockets, cores per socket, memory) and a layout (nodes, ranks per node, threads per rank, wall time, memory per node).
- **L10–L21** `check`: count the cores used per node. More than available is an error (L12); fewer is worth a note (L13). Ranks not divisible by sockets (L14) means one socket gets more ranks. If the thread count doesn't divide the cores of a socket (L16), consecutive placement will put some rank across the socket boundary, with half its threads using the other socket's memory. A memory request above the node's memory can never be satisfied (L19).
- **L24–L37** The script: the resource lines follow directly from the layout; `--exclusive` so measurements aren't disturbed; modules loaded explicitly; threads per rank taken from SLURM's own variable, so the script stays correct if someone edits `--cpus-per-task`; places and binding as recommended in section 4.5; `srun` binding each rank to its cores.
- **L40–L55** `placement`: a character per core, `.` for idle. Rank *r*'s threads occupy cores *r·T … r·T + T − 1* (L47), the block placement produced by `--cpu-bind=cores` with `close` binding. Then print each socket's cores on one line.
- **L58–L65** A 2 × 32-core node with 256 GB, and five candidate layouts, two of them deliberately flawed.
- **L66–L76** For each layout: summary, checks, and, if it passes, the placement map; the script for layout 3.

Output (on the course's runner; the program is deterministic, so you get the same):

```text
=== layout 1: 4 nodes x 64 ranks x 1 threads = 256 ranks, 256 threads in total ===
  socket 0: 0123456789abcdefghijklmnopqrstuv
  socket 1: wxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@#

=== layout 2: 4 nodes x 2 ranks x 32 threads = 8 ranks, 256 threads in total ===
  socket 0: 00000000000000000000000000000000
  socket 1: 11111111111111111111111111111111

=== layout 3: 4 nodes x 8 ranks x 8 threads = 32 ranks, 256 threads in total ===
  socket 0: 00000000111111112222222233333333
  socket 1: 44444444555555556666666677777777

#!/bin/bash
#SBATCH --job-name=hybrid
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --exclusive

module purge
module load gcc openmpi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=close

srun --cpu-bind=cores ./solver

=== layout 4: 4 nodes x 6 ranks x 10 threads = 24 ranks, 240 threads in total ===
  note: 4 of 64 cores per node idle
  warning: 10 threads per rank don't divide 32 cores per socket: some ranks span two sockets
  socket 0: 00000000001111111111222222222233
  socket 1: 3333333344444444445555555555....

=== layout 5: 4 nodes x 16 ranks x 8 threads = 64 ranks, 512 threads in total ===
  ERROR: 128 threads per node on 64 cores: oversubscribed
  ERROR: 300 GB requested per node, node has 256 GB
  -> rejected
```

What the output shows: layouts 1–3 use all 64 cores cleanly; the maps show that each rank of layouts 2 and 3 lives inside one socket. Layout 4 passes the hard checks but wastes 4 cores per node and its rank 3 is split across the two sockets: half of its threads would access memory through the inter-socket link. Layout 5 is rejected twice: 128 threads on 64 cores, and more memory than the node has. These are the checks to do in your head (or with this tool) before every hybrid job.
:::
