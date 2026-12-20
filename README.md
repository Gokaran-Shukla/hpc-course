# HPC Mastery: OpenMP and MPI, from your first thread to a hybrid solver at scale

An exhaustive, interactive, open course on parallel programming for high-performance computing, in **32 modules (~356 hours)**. It starts with why every computer is parallel and works up through:

- **foundations**: hardware from cores and caches to clusters, performance models (Amdahl, Gustafson, α–β, roofline), concurrency (races, memory models, dependences) and the HPC toolchain;
- **OpenMP in depth**: parallel regions and data-sharing, work sharing and schedules, synchronisation and reductions, tasks and dependences, NUMA and affinity, SIMD, advanced features, GPU offload, and correctness and tuning tools;
- **MPI in depth**: the SPMD model, point-to-point communication and deadlocks, nonblocking and persistent communication, collectives, derived datatypes, communicators and topologies, one-sided communication and shared-memory windows, MPI-IO, threads, errors and tools;
- **hybrid programming and performance at scale**: MPI + OpenMP (and GPUs), scaling studies and performance analysis, domain decomposition and load balancing;
- **parallel algorithms**: stencils and PDE solvers (Jacobi, red–black SOR, CG, multigrid), dense and sparse linear algebra (SUMMA, block-cyclic, SpMV), sorting, graphs, FFTs and Monte Carlo, particles and molecular dynamics, and the library ecosystem (PETSc, Trilinos, hypre, HDF5, Kokkos);
- **practice**: Slurm, fault tolerance, reproducibility, testing and debugging at scale, energy, and a capstone hybrid solver built end to end.

**▶ Open the course website: https://gokaran-shukla.github.io/hpc-course/**

## What makes it different

- **Run OpenMP and MPI in your browser.** Examples compile with gcc 14 (`-fopenmp`) and run on Compiler Explorer:
  - OpenMP programs run on real cores.
  - MPI programs run as real processes exchanging real messages, through **bmpi**, a single-header MPI implementation written for this course. It covers point-to-point, nonblocking and persistent communication, collectives, derived datatypes, communicators and topologies, one-sided communication, MPI-IO and threads, and it has a **deadlock detector** that explains which ranks wait for what.
  - Put `// mpirun -np 4` in a program to choose the number of processes.
- **Real measurements, honestly labelled.** Every module project ran on the course's shared runner, and its real output is in the solution, next to numbers measured on a dedicated machine. Where the shared runner misleads — oversubscribed cores, throttling, noise — the text says so and explains why.
- **Interactive widgets** for:
  - loop schedules;
  - false sharing and cache lines;
  - MPI collectives step by step;
  - domain decomposition and halos;
  - α–β message costs;
  - Amdahl versus Gustafson scaling;
  - the roofline model.
- **Quizzes after every concept**: 414 questions, single-answer and multiple-answer (159), each with an explanation.
- **128 auto-graded coding exercises**, OpenMP and MPI alike. Every starter contains a classic bug: a race, a deadlock, a wrong datatype, a lost remainder, a reduction in the wrong order. Every exercise is followed by a **full line-by-line explanation** of the solution. MPI exercises run with several processes and are checked on every rank.
- **A project after every module**, with a planning guide (design decisions, milestones, extensions) and a complete solution explained line by line. Some examples:
  - a machine benchmark;
  - parallel Mandelbrot and histograms;
  - a task-parallel quicksort and a NUMA-aware stream benchmark;
  - a GPU-offloaded stencil;
  - MPI ping-pong α–β measurement, a diffusion solver with overlap, distributed k-means, 2-D Jacobi with datatypes;
  - power iteration on a process grid, a one-sided Mandelbrot work queue, checkpoint/restart with MPI-IO, an MPI profiling layer;
  - hybrid Jacobi, a performance laboratory with roofline, and dynamic load balancing with migration;
  - a Poisson solver comparing Jacobi, SOR and CG, SUMMA matrix multiplication, and a distributed sample sort;
  - a parallel N-body code, a well-behaved MPI library, and exact reproducible reductions;
  - **the capstone**: a verified hybrid MPI + OpenMP heat solver with overlap, datatypes, topologies, MPI-IO and a performance breakdown.
- **Practice Arena**: random exams drawn from the whole course, plus a personal review deck of the questions you got wrong.
- **Usability**: progress tracking (stored locally), full-text search, dark mode, keyboard shortcuts (`/` to search, `n`/`p` for the next or previous module), a cheat sheet, a study plan and print-friendly pages.
- **Everything is verified.** `tools/check.py` checks the whole course:
  - every runnable example compiles warning-free and runs both with bmpi and with Open MPI, with identical output;
  - examples marked `deadlock`, `error`, `warn` or `exit` must fail exactly as labelled;
  - every exercise's solution must pass its tests with both MPI implementations, and every starter must **fail** them;
  - every line reference in the explanations must point to a real, non-blank line of the solution.

## Syllabus

| # | Module | Part |
|---|---|---|
| 01 | Why Parallel Computing: From One Core to a Supercomputer | Part I · Foundations of Parallel Computing |
| 02 | Measuring and Modelling Parallel Performance | Part I |
| 03 | Concurrency Fundamentals: Threads, Races, Memory Models and Dependences | Part I |
| 04 | The HPC Toolchain: Compilers, Builds, Clusters and Batch Jobs | Part I |
| 05 | ★ OpenMP I: Parallel Regions and the Data Environment | Part II · Shared-Memory Programming with OpenMP ★ |
| 06 | ★ OpenMP II: Work-Sharing Constructs and Loop Scheduling | Part II |
| 07 | ★ OpenMP III: Synchronisation, Reductions and the Memory Model | Part II |
| 08 | ★ OpenMP IV: Tasks, Dependences and Taskloops | Part II |
| 09 | ★ OpenMP V: Memory, Caches, NUMA and Thread Affinity | Part II |
| 10 | ★ OpenMP VI: SIMD Vectorisation | Part II |
| 11 | OpenMP VII: Advanced Features, Libraries and Portability | Part II |
| 12 | OpenMP VIII: Offloading to GPUs and Accelerators | Part II |
| 13 | ★ OpenMP IX: Debugging, Correctness Tools and Performance Tuning | Part II |
| 14 | ★ MPI I: Fundamentals and the SPMD Model | Part III · Distributed-Memory Programming with MPI ★ |
| 15 | ★ MPI II: Point-to-Point Communication in Depth | Part III |
| 16 | ★ MPI III: Nonblocking and Persistent Communication | Part III |
| 17 | ★ MPI IV: Collective Communication | Part III |
| 18 | MPI V: Derived Datatypes | Part III |
| 19 | ★ MPI VI: Communicators, Groups and Topologies | Part III |
| 20 | MPI VII: One-Sided Communication and Shared-Memory Windows | Part III |
| 21 | MPI VIII: Parallel I/O with MPI-IO | Part III |
| 22 | MPI IX: Threads, Errors, Tools and the Rest of the Standard | Part III |
| 23 | Hybrid Programming: MPI + OpenMP (and GPUs) | Part IV · Hybrid Programming and Performance at Scale |
| 24 | Performance Analysis and Scalability at Scale | Part IV |
| 25 | Domain Decomposition and Load Balancing | Part IV |
| 26 | Stencils and PDE Solvers | Part V · Parallel Algorithms and Applications |
| 27 | Dense and Sparse Linear Algebra | Part V |
| 28 | Sorting, Graphs, FFTs and Monte Carlo | Part V |
| 29 | Particles, N-Body Methods and Molecular Dynamics | Part V |
| 30 | Libraries and the HPC Software Ecosystem | Part V |
| 31 | HPC in Practice: Running, Testing, Reproducing and Surviving at Scale | Part VI · HPC in Practice and Capstone |
| 32 | Capstone: A Hybrid MPI + OpenMP Heat Solver, End to End | Part VI |

★ marks the core modules of the two programming models (Parts II and III make up almost 60 % of the hours). See the study plan on the website for the weighting, paces, shorter routes and the method.

## Repository layout

```text
content/          course source: one Markdown file per module (+ study plan, cheat sheet)
assets/           front-end: app.js (runner, quizzes, exercises), widgets.js, harness.h, style.css
assets/bmpi/mpi.h the single-header MPI used in the browser (generated, do not edit)
bmpi_src/         bmpi sources; ./build_bmpi.sh concatenates them into assets/bmpi/mpi.h
tests/bmpi/       bmpi conformance tests, compared against Open MPI (run_compare.sh)
tools/build.py    static-site generator  ->  docs/  (served by GitHub Pages)
tools/check.py    compiles and runs every example and exercise with bmpi and with Open MPI
tools/refs.py     prints each line reference next to the code line it points at
docs/             the generated website (do not edit by hand)
```

### Authoring syntax

````text
```c                  compiled warning-free, run with bmpi and Open MPI: outputs must match
```c perf             run, output not compared (timings, nondeterministic output)
```c deadlock         must deadlock (bmpi's detector reports it)
```c exit             must exit with a non-zero status
```c error            must fail to compile
```c warn             must compile with a warning
```c norun            display only

// mpirun -np 4                           number of MPI processes (examples, projects and exercise tests)
// gcc-flags: -O3 -march=native            extra (whitelisted) flags

:::quiz single | multi            :::answer Optional title         :::note / warn / deep / tip
Question                          markdown (hidden until clicked)  callout box
- [ ] wrong                       :::                              :::
- [x] right
> explanation
:::

:::exercise Title
prompt
```c starter       ```c solution       ```c tests
...                ...                 int main(void) { CHECK_INT(f(2), 4); return CM_DONE(); }
```                ```                 ```
- **L3–L5** line-by-line explanation (references into the solution)
:::

:::widget schedule | falseshare | collective | halo | alphabeta | scaling | amdahl | roofline
:::figure Caption
````

Exercise tests use the harness in `assets/harness.h`: `CHECK(cond)`, `CHECK_INT(a, b)` and `CHECK_DBL(a, b, tol)`, finishing with `return CM_DONE();`. In MPI tests, call `CM_RANK(rank)` so failures name the rank, and put `// mpirun -np N` in the tests block.

### Build locally

```bash
python3 -m pip install markdown pygments
./build_bmpi.sh                 # after changing bmpi_src/
python3 tools/build.py          # generate docs/ (also copies assets/bmpi/mpi.h into docs/)
python3 tools/check.py          # check every example and exercise (needs gcc and Open MPI)
python3 tools/check.py "17-*"   # just one module
```

## Licence

Course text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: MIT. See `LICENSE`.

## Author

**Gokaran Shukla** — computational condensed matter physicist

[GitHub](https://github.com/Gokaran-Shukla) · [Website](https://gokaran-shukla.github.io) · [Google Scholar](https://scholar.google.com/citations?user=ChR9ktYAAAAJ) · [ORCID](https://orcid.org/0000-0001-9332-3332)
