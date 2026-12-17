---
title: "OpenMP I: Parallel Regions and the Data Environment"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 12 h
summary: The foundation of OpenMP. What OpenMP is (directives, runtime library, environment variables, versions); the fork–join model; the parallel construct, teams and the primary thread; controlling the number of threads (num_threads, if, omp_set_num_threads, OMP_NUM_THREADS, dynamic adjustment) and the internal control variables; the runtime library routines; SPMD programming with thread numbers; the data environment in full - shared and private variables, the implicit rules, default(none), private, firstprivate, lastprivate, threadprivate and copyin; the classic data-environment bugs; orphaned directives; nested parallelism; the cost of a parallel region. Project - Monte Carlo estimation with per-thread random generators, compared with a shared generator.
---

OpenMP is the standard way to program shared-memory parallel computers in C, C++ and Fortran. You add **directives** (`#pragma omp …`) to ordinary serial code, and the compiler turns the marked regions into multithreaded code; without OpenMP enabled, the same source compiles as a serial program. This module covers the core of every OpenMP program: creating threads with the `parallel` construct, and deciding which variables the threads **share** and which each thread gets its **own copy** of. Almost every OpenMP bug is a data-environment bug, so this module is worth mastering completely.

## 5.1 What OpenMP is

OpenMP (Open Multi-Processing) is specified by the OpenMP Architecture Review Board, a consortium of vendors and research institutions. It has three parts:

1. **Compiler directives**: `#pragma omp parallel`, `#pragma omp for`, … in C/C++ (`!$omp` comments in Fortran).
2. **Runtime library routines**: `omp_get_thread_num()`, `omp_get_wtime()`, … declared in `<omp.h>`.
3. **Environment variables**: `OMP_NUM_THREADS`, `OMP_PLACES`, `OMP_SCHEDULE`, …

| Version | Year | Main additions |
|---|---|---|
| 1.0 | 1997 (Fortran), 1998 (C/C++) | parallel regions, work-sharing loops |
| 2.5 | 2005 | one specification for C, C++ and Fortran |
| 3.0 / 3.1 | 2008 / 2011 | **tasks**, `collapse`, min/max reductions |
| 4.0 | 2013 | **SIMD**, **device offloading** (`target`), task dependences, cancellation, affinity (`OMP_PLACES`) |
| 4.5 | 2015 | `taskloop`, more offloading, array-section reductions |
| 5.0 | 2018 | `loop`, memory allocators, task reductions, `mutexinoutset`, the memory model refined, `requires` |
| 5.1 / 5.2 | 2020 / 2021 | `masked` (replacing `master`), `error`, `scope`, `interop`; 5.2 cleaned up syntax |
| 6.0 | 2024 | free-agent threads, task graphs, more device features |

Compilers implement versions at different paces; the macro `_OPENMP` is defined to the supported version's date (`201511` for 4.5, `201811` for 5.0, `202111` for 5.2). GCC 14 still advertises 4.5 (201511) while implementing most of 5.x. Use it for conditional compilation:

```c
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(void) {
#ifdef _OPENMP
    printf("compiled with OpenMP, _OPENMP = %d, up to %d threads\n", _OPENMP, omp_get_max_threads());
#else
    printf("compiled without OpenMP: a serial program\n");
#endif
    return 0;
}
```

## 5.2 The fork–join model and the parallel construct

An OpenMP program starts with one thread, the **initial thread**. When it reaches a `parallel` construct, it **forks** a **team** of threads that all execute the structured block that follows; at the end of the block there is an implicit **barrier**, after which the team **joins** and only the original thread (the **primary thread**, called the *master* thread before OpenMP 5.1) continues.

:::figure Fork–join: the primary thread forks a team at each parallel region; the team joins at the implicit barrier at its end.
<svg viewBox="0 0 640 150" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12">
<line x1="20" y1="75" x2="120" y2="75" stroke="#4c8bf5" stroke-width="4"/>
<g stroke="#4c8bf5" stroke-width="3"><line x1="120" y1="75" x2="160" y2="30"/><line x1="120" y1="75" x2="160" y2="60"/><line x1="120" y1="75" x2="160" y2="90"/><line x1="120" y1="75" x2="160" y2="120"/><line x1="160" y1="30" x2="300" y2="30"/><line x1="160" y1="60" x2="300" y2="60"/><line x1="160" y1="90" x2="300" y2="90"/><line x1="160" y1="120" x2="300" y2="120"/><line x1="300" y1="30" x2="340" y2="75"/><line x1="300" y1="60" x2="340" y2="75"/><line x1="300" y1="90" x2="340" y2="75"/><line x1="300" y1="120" x2="340" y2="75"/></g>
<line x1="340" y1="75" x2="420" y2="75" stroke="#4c8bf5" stroke-width="4"/>
<g stroke="#f2a93b" stroke-width="3"><line x1="420" y1="75" x2="450" y2="45"/><line x1="420" y1="75" x2="450" y2="105"/><line x1="450" y1="45" x2="560" y2="45"/><line x1="450" y1="105" x2="560" y2="105"/><line x1="560" y1="45" x2="590" y2="75"/><line x1="560" y1="105" x2="590" y2="75"/></g>
<line x1="590" y1="75" x2="630" y2="75" stroke="#4c8bf5" stroke-width="4"/>
<text x="18" y="62" fill="currentColor">serial</text><text x="180" y="146" fill="currentColor">parallel region (4 threads)</text><text x="352" y="62" fill="currentColor">serial</text><text x="455" y="146" fill="currentColor">region (2 threads)</text>
<line x1="300" y1="20" x2="300" y2="130" stroke="currentColor" stroke-dasharray="3 3" opacity=".6"/><text x="270" y="15" fill="currentColor" font-size="10">barrier</text>
</svg>
:::

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    printf("before: %d thread(s)\n", omp_get_num_threads());
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num();            /* 0 .. team size - 1; 0 is the primary thread */
        int n = omp_get_num_threads();            /* the team size */
        printf("hello from thread %d of %d\n", id, n);
    }                                             /* implicit barrier: all threads finish here */
    printf("after: %d thread(s)\n", omp_get_num_threads());
    return 0;
}
```

The lines from the threads come out in an unpredictable order: the threads run concurrently. Rules for a parallel region:

- The block must be a **structured block**: one entry at the top, one exit at the bottom. You may not `goto` or `return` out of it, or jump into it (`exit()` is allowed).
- Threads in the team are numbered 0 to n − 1. Thread 0 is the thread that encountered the construct.
- The team's threads are normally **kept alive in a pool** between regions, so the next region does not pay for creating threads again.

The clauses of `parallel` (we'll meet all of them):

| Clause | Purpose |
|---|---|
| `num_threads(n)` | team size for this region |
| `if(expr)` | run in parallel only if `expr` is true (otherwise a team of one) |
| `default(shared \| none \| private \| firstprivate)` | default data-sharing (`private`/`firstprivate` for C/C++ since 5.1) |
| `shared(list)`, `private(list)`, `firstprivate(list)` | data-sharing of the listed variables |
| `reduction(op: list)` | combine per-thread values at the end (Module 7) |
| `copyin(list)` | initialise threadprivate variables from the primary thread |
| `proc_bind(primary \| close \| spread)` | thread placement (Module 9) |
| `allocate(...)` | memory allocator for private variables |

:::quiz single
What does the following print, and in what order? `#pragma omp parallel num_threads(3)` followed by `printf("A\n");` and then, after the region, `printf("B\n");`
- [ ] A B A B A B
- [x] Three A lines (all of them) followed by one B
- [ ] One A and one B
- [ ] A and B lines in an unpredictable mixture
> Each of the 3 threads prints A; the implicit barrier at the end of the region means all A's are printed before the primary thread continues to print B.
:::

## 5.3 How many threads?

The team size of a parallel region is decided in this order of precedence:

1. If an `if` clause evaluates to false: **1 thread**.
2. The `num_threads` clause, if present.
3. The value set by the last `omp_set_num_threads(n)` call.
4. The `OMP_NUM_THREADS` environment variable (a list such as `8,4` sets the value for successive nesting levels).
5. An implementation default, usually the number of cores (or hardware threads) available to the process.

With **dynamic adjustment** enabled (`OMP_DYNAMIC=true` or `omp_set_dynamic(1)`), the runtime may give you fewer threads than requested; it is off by default in most implementations, and HPC codes keep it off. `OMP_THREAD_LIMIT` caps the total number of threads.

These settings are **internal control variables** (ICVs): `nthreads-var`, `dyn-var`, `max-active-levels-var`, `run-sched-var`, `bind-var`, `place-partition-var`, … Each is initialised from an environment variable, can be changed by a runtime routine, and can be overridden by a clause. `OMP_DISPLAY_ENV=true` prints them all at start-up.

The most useful runtime routines:

| Routine | Returns |
|---|---|
| `omp_get_thread_num()` | the calling thread's number in its team |
| `omp_get_num_threads()` | the size of the current team (1 outside parallel regions) |
| `omp_get_max_threads()` | the team size the next parallel region would get without a `num_threads` clause |
| `omp_get_num_procs()` | processors available to the program |
| `omp_in_parallel()` | nonzero inside an active parallel region |
| `omp_set_num_threads(n)` | sets `nthreads-var` |
| `omp_get_wtime()`, `omp_get_wtick()` | wall-clock time in seconds, and its resolution |
| `omp_get_level()`, `omp_get_active_level()` | nesting depth of parallel regions (all / active ones) |

:::quiz single
A program calls `omp_set_num_threads(6)`, is run with `OMP_NUM_THREADS=8`, and contains `#pragma omp parallel num_threads(3) if(n > 1000)` with `n = 500`. How many threads run that region?
- [x] 1
- [ ] 3
- [ ] 6
- [ ] 8
> The `if` clause is false, so the region runs with one thread, whatever the other settings.
:::

:::quiz multi
Which statements are true outside of any parallel region?
- [x] `omp_get_num_threads()` returns 1
- [x] `omp_get_thread_num()` returns 0
- [ ] `omp_get_max_threads()` always returns 1
- [x] `omp_in_parallel()` returns 0
> `omp_get_max_threads()` tells you how many threads the *next* region would use, typically the core count.
:::

:::exercise Inside or outside?
`team_size(n)` must return the size of the team that runs a parallel region with `num_threads(n)`. The starter asks for the team size in the wrong place. Fix it so the value is recorded inside the region (by one thread; any thread may write it, all write the same value).
```c starter
#include <omp.h>
int team_size(int n) {
    int size = 0;
    #pragma omp parallel num_threads(n)
    {
        /* work */
    }
    size = omp_get_num_threads();
    return size;
}
```
```c solution
#include <omp.h>
int team_size(int n) {
    int size = 0;
    #pragma omp parallel num_threads(n)
    {
        if (omp_get_thread_num() == 0)       /* only one thread writes the shared variable */
            size = omp_get_num_threads();    /* the team size, valid inside the region */
    }
    return size;                             /* the barrier at the end makes the write visible */
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    CHECK_INT(team_size(4), 4);
    CHECK_INT(team_size(3), 3);
    CHECK_INT(team_size(1), 1);
    CHECK_INT(omp_get_num_threads(), 1);
    return CM_DONE();
}
```
- **L3** `size` is declared outside the region, so it is **shared**: the value written inside is visible after the region.
- **L4** The region gets `n` threads (dynamic adjustment is off in the tests).
- **L6–L7** Inside the region, `omp_get_num_threads()` returns the team size. Letting only thread 0 write avoids several threads writing the same shared variable (harmless here because they'd write the same value, but formally a data race). The starter called it after the region, where the team has joined and the answer is always 1.
- **L9** The implicit barrier at the end of the region guarantees that the write is complete and visible to the primary thread.
:::

## 5.4 SPMD programming with thread numbers

With just `parallel` and the thread number you can divide work yourself, in the **SPMD** style (single program, multiple data) that MPI also uses: every thread runs the same code on its own part of the data, selected by its number. The classic example integrates 4/(1 + x²) over [0, 1], which equals π:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    const long n = 100000000;
    const double h = 1.0 / n;
    double sum = 0.0;
    #pragma omp parallel
    {
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        long lo = n * id / nt, hi = n * (id + 1) / nt;      /* this thread's block of intervals */
        double my = 0.0;                                    /* private partial sum */
        for (long i = lo; i < hi; i++) {
            double x = (i + 0.5) * h;
            my += 4.0 / (1.0 + x * x);
        }
        #pragma omp atomic
        sum += my;                                          /* one protected update per thread */
    }
    printf("pi = %.12f\n", sum * h);
    return 0;
}
```

Each thread computes a private partial sum over its block and adds it to the shared total once, with an atomic update (Module 7). Note two subtle points:

- `nt` must be read **inside** the region: you may get fewer threads than you asked for.
- The result can differ in the last digits from the serial sum (and between thread counts), because floating-point addition is not associative and the partial sums are added in a different order.

Next module, `#pragma omp for` will do the division for us. The manual SPMD style remains useful when each thread needs to know its block (for example to allocate private buffers, or for first-touch placement).

:::exercise SPMD integration
`integrate(n)` computes the midpoint rule for ∫₀¹ 4/(1 + x²) dx with `n` intervals, in a parallel region of 4 threads that each handle a contiguous block of intervals. The starter has three bugs. Fix them.
```c starter
#include <omp.h>
double integrate(long n) {
    double h = 1.0 / n, sum = 0.0;
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num(), nt = 4;
        long lo = n / nt * id, hi = lo + n / nt;
        double my = 0.0;
        for (long i = lo; i < hi; i++) {
            double x = i * h;
            my += 4.0 / (1.0 + x * x);
        }
        #pragma omp atomic
        sum += my;
    }
    return sum;
}
```
```c solution
#include <omp.h>
double integrate(long n) {
    double h = 1.0 / n, sum = 0.0;
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num(), nt = omp_get_num_threads();   /* the team we actually got */
        long lo = n * id / nt, hi = n * (id + 1) / nt;              /* blocks cover all n intervals */
        double my = 0.0;
        for (long i = lo; i < hi; i++) {
            double x = (i + 0.5) * h;                               /* the interval's midpoint */
            my += 4.0 / (1.0 + x * x);
        }
        #pragma omp atomic
        sum += my;
    }
    return sum * h;                                                 /* times the interval width */
}
```
```c tests
#include <math.h>
int main(void) {
    CHECK_DBL(integrate(1000000), M_PI, 1e-10);
    CHECK_DBL(integrate(10), 3.142425985001, 1e-9);     /* n not divisible by 4 */
    CHECK_DBL(integrate(7), 3.143293317033, 1e-9);
    return CM_DONE();
}
```
- **L6** Use the real team size. Hard-coding 4 breaks if the runtime gives fewer threads (with dynamic adjustment, or an `OMP_THREAD_LIMIT`); then some blocks would never be computed.
- **L7** `n * id / nt` and `n * (id + 1) / nt` give contiguous blocks that cover all `n` intervals exactly. The starter's `n / nt` blocks drop the remainder: with n = 10, intervals 8 and 9 were never added.
- **L10** The midpoint rule evaluates at the centre of each interval, `(i + 0.5) * h`; using the left end `i * h` is a less accurate rule (error O(h) instead of O(h²)).
- **L16** The sum of function values must be multiplied by the interval width to give the integral.
:::

## 5.5 The data environment: shared and private

Every variable used inside a parallel region is either **shared** (one copy, seen by all threads) or **private** (each thread has its own copy). The rules, for a `parallel` construct in C/C++:

**Predetermined** (you can't change them):

- Variables **declared inside** the region (including inside functions called from it) are private: each thread has its own stack.
- The loop variable of an `omp for` loop is private.
- Variables with **static storage duration** (globals, `static` locals) are shared, unless declared `threadprivate`.
- Objects on the heap are wherever their pointer points: if two threads have pointers to the same `malloc`ed block, they share it, even if the pointer variables are private.

**Implicit** (when nothing is said): variables declared **outside** the region and referenced inside are **shared** (the default is `default(shared)`).

**Explicit** clauses override the implicit rule:

| Clause | Each thread gets | Value at the start | Value after the region |
|---|---|---|---|
| `shared(x)` | the original `x` | – | whatever was last written |
| `private(x)` | a new `x` | **uninitialised** | the original `x`, unchanged |
| `firstprivate(x)` | a new `x` | a copy of the original's value | the original, unchanged |
| `lastprivate(x)` (on `for`, `sections`) | a new `x` | uninitialised | the value from the sequentially last iteration |
| `reduction(op: x)` | a new `x` | the operator's identity (0 for +) | original combined with all copies |

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int a = 10, b = 20, c = 30;
    #pragma omp parallel num_threads(2) private(a) firstprivate(b) shared(c)
    {
        int id = omp_get_thread_num();
        a = id;                 /* a private, uninitialised copy: we must assign before use */
        b += id;                /* a private copy that started at 20 */
        #pragma omp critical
        printf("thread %d: a = %d, b = %d, c = %d\n", id, a, b, c);
    }
    printf("after: a = %d, b = %d, c = %d\n", a, b, c);   /* the originals: 10, 20, 30 */
    return 0;
}
```

**`default(none)`** turns off the implicit rule: every variable from outside used in the region must be listed in a clause, or the compiler reports an error. It is the single best defence against data-environment bugs; use it in all non-trivial regions:

```c error
#include <stdio.h>

int main(void) {
    int n = 100;
    double sum = 0.0, tmp;
    #pragma omp parallel default(none) shared(sum)
    {
        tmp = n * 2.0;          /* error: 'tmp' and 'n' not specified in enclosing 'parallel' */
        sum += tmp;
    }
    printf("%f\n", sum);
    return 0;
}
```

The compiler forces you to think about `tmp` (should be private) and `n` (shared, read-only, or firstprivate) and, then, about the race on `sum`.

:::quiz single
After `int x = 5;` and `#pragma omp parallel private(x) { x++; }`, what is the value of `x` inside each thread right after `x++`, and after the region?
- [ ] 6 in every thread; 6 after the region
- [x] Undefined in every thread (the private copy was never initialised); 5 after the region
- [ ] 6 in every thread; 5 after the region
- [ ] 5 + number of threads after the region
> `private` creates uninitialised copies; the original is untouched. `firstprivate(x)` would give 6 in every thread.
:::

:::quiz multi
In `double *v = malloc(n * sizeof(double)); #pragma omp parallel private(v) { … }`, which statements are true?
- [x] Each thread's private `v` is an uninitialised pointer
- [ ] Each thread gets its own copy of the array
- [x] With `firstprivate(v)` instead, each thread's pointer points to the same, shared array
- [x] `private` and `firstprivate` copy only the variable itself (here, a pointer), never what it points to
> Privatising a pointer doesn't privatise the data. For per-thread arrays, allocate inside the region.
:::

:::quiz multi
Which variables are private in the following region? `int g; static int s; void f(void) { int t; … }` with `#pragma omp parallel { int k; f(); … }` that uses `g`, `s`, `k`, and `f`'s `t`.
- [ ] `g`
- [ ] `s`
- [x] `k`
- [x] `t` (inside `f`, called from the region)
> Globals and statics are shared; automatic variables declared inside the region, including in called functions, are private.
:::

:::exercise lastprivate
`last_square(n)` runs a parallel loop computing `x = i * i` for every `i` in `0 … n-1` and must return the value of `x` from the last iteration, `(n-1)²`. The starter returns the unchanged original. Fix the data-sharing clause.
```c starter
int last_square(int n) {
    int x = -1;
    #pragma omp parallel for private(x) num_threads(4)
    for (int i = 0; i < n; i++)
        x = i * i;
    return x;
}
```
```c solution
int last_square(int n) {
    int x = -1;
    #pragma omp parallel for lastprivate(x) num_threads(4)
    for (int i = 0; i < n; i++)
        x = i * i;           /* each thread writes its own copy */
    return x;                /* the copy from the sequentially last iteration, i = n-1 */
}
```
```c tests
int main(void) {
    CHECK_INT(last_square(10), 81);
    CHECK_INT(last_square(1001), 1000000);
    CHECK_INT(last_square(3), 4);
    return CM_DONE();
}
```
- **L3** `lastprivate(x)` gives each thread a private `x` (so the loop has no race) and, when the loop ends, copies the value from the iteration that would be **last in sequential order** (i = n − 1) back to the original. It doesn't matter which thread executed that iteration or when. With `private(x)` the copies are discarded and the original keeps −1; with `shared(x)` there would be a data race, and the result would be whichever thread wrote last in time.
:::

## 5.6 threadprivate and copyin

`threadprivate` gives **global or static** variables a separate copy per thread that **persists across parallel regions**, like thread-local storage (`_Thread_local` in C11):

```c
#include <stdio.h>
#include <omp.h>

static int calls = 0;                 /* one counter per thread */
#pragma omp threadprivate(calls)

static void work(void) { calls++; }

int main(void) {
    omp_set_dynamic(0);               /* persistence requires the same team size */
    #pragma omp parallel num_threads(2)
    for (int k = 0; k < 3 + omp_get_thread_num(); k++) work();
    #pragma omp parallel num_threads(2)
    {
        #pragma omp critical
        printf("thread %d made %d calls\n", omp_get_thread_num(), calls);   /* the values persisted */
    }
    calls = 100;                      /* the primary thread's copy */
    #pragma omp parallel num_threads(2) copyin(calls)
    {
        #pragma omp critical
        printf("after copyin, thread %d sees %d\n", omp_get_thread_num(), calls);
    }
    return 0;
}
```

Values persist between regions only if both regions have the same number of threads, dynamic adjustment is off, and no nested region intervenes. `copyin(list)` copies the primary thread's values into every thread's copy at the start of a region. Typical uses: per-thread scratch buffers, random-generator states, and legacy code with global variables (common blocks in Fortran).

## 5.7 Orphaned directives and nested parallelism

OpenMP directives don't have to appear lexically inside the parallel construct. A work-sharing or synchronisation directive in a function **binds** to the innermost enclosing parallel region **at run time**: these are **orphaned** directives. If the function is called outside any parallel region, the directive just executes with a team of one.

```c
#include <stdio.h>
#include <omp.h>

void scale(double *v, int n, double f) {
    #pragma omp for                       /* orphaned: shares the loop among the calling team */
    for (int i = 0; i < n; i++) v[i] *= f;
}

int main(void) {
    double v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    #pragma omp parallel num_threads(4)
    scale(v, 8, 10.0);                    /* the team of 4 divides the 8 iterations */
    scale(v, 8, 0.5);                     /* outside a region: the primary thread does all of them */
    for (int i = 0; i < 8; i++) printf("%g ", v[i]);
    printf("\n");
    return 0;
}
```

**Nested parallelism**: a parallel construct inside another creates a new team for each thread of the outer team, but only if nesting is enabled. The ICV `max-active-levels-var` (set with `OMP_MAX_ACTIVE_LEVELS` or `omp_set_max_active_levels`) limits how many nested levels can be **active** (have more than one thread); beyond it, inner regions run with one thread. Its default is implementation-defined; in GCC it is 1 unless `OMP_NUM_THREADS` or `OMP_PROC_BIND` lists several levels (`OMP_NUM_THREADS=4,2`). `OMP_NESTED` is deprecated since 5.0.

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    omp_set_max_active_levels(2);
    #pragma omp parallel num_threads(2)
    {
        int outer = omp_get_thread_num();
        #pragma omp parallel num_threads(3)
        {
            #pragma omp critical
            printf("level %d: outer thread %d, inner thread %d of %d (ancestor at level 1: %d)\n",
                   omp_get_level(), outer, omp_get_thread_num(), omp_get_num_threads(),
                   omp_get_ancestor_thread_num(1));
        }
    }
    return 0;
}
```

Nesting is rarely the best tool: it multiplies threads, makes placement hard, and tasks (Module 8) usually express nested parallelism more efficiently.

:::exercise Enable nesting
`count_inner(outer, inner)` must return the total number of threads executing the inner region of a two-level nest (`outer × inner` when nesting works). The counting is already correct; enable two active levels so that the inner regions really get `inner` threads.
```c starter
#include <omp.h>
int count_inner(int outer, int inner) {
    int count = 0;
    #pragma omp parallel num_threads(outer)
    {
        #pragma omp parallel num_threads(inner)
        {
            #pragma omp atomic
            count++;
        }
    }
    return count;
}
```
```c solution
#include <omp.h>
int count_inner(int outer, int inner) {
    int count = 0;
    omp_set_max_active_levels(2);              /* allow two levels of active parallel regions */
    #pragma omp parallel num_threads(outer)
    {
        #pragma omp parallel num_threads(inner)
        {
            #pragma omp atomic
            count++;                           /* every thread of every inner team counts once */
        }
    }
    return count;
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    CHECK_INT(count_inner(2, 3), 6);
    CHECK_INT(count_inner(3, 2), 6);
    CHECK_INT(count_inner(1, 4), 4);
    return CM_DONE();
}
```
- **L4** With GCC's default of one active level, each inner `parallel` runs with a team of one, so the starter counted only `outer` threads (2 instead of 6 in the first test). Allowing two active levels gives every outer thread its own inner team.
- **L5–L12** Every thread of every inner team increments the shared counter once; the atomic update (Module 7) prevents lost increments. The third test shows that an outer team of one doesn't count as an active level, so the inner region gets its 4 threads even without the call.
:::

## 5.8 What a parallel region costs

Starting and ending a parallel region takes time: waking the pooled threads, passing them the work, and the barrier at the end. Typical costs are around 1 µs for a few threads and several µs for a full many-core node:

```c perf
#include <stdio.h>
#include <omp.h>

volatile int sink[64];

int main(void) {
    const int reps = 20000;
    for (int t = 1; t <= 2; t++) {
        double t0 = omp_get_wtime();
        for (int r = 0; r < reps; r++) {
            #pragma omp parallel num_threads(t)
            sink[omp_get_thread_num()] = r;            /* a tiny body the compiler can't remove */
        }
        double dt = (omp_get_wtime() - t0) / reps;
        printf("%d thread(s): %.2f microseconds per parallel region\n", t, dt * 1e6);
    }
    double t0 = omp_get_wtime();
    for (int r = 0; r < reps; r++) sink[0] = r;
    printf("the same body without a parallel region: %.4f microseconds\n", (omp_get_wtime() - t0) / reps * 1e6);
    return 0;
}
```

On a dedicated 2-core machine this prints about 0.2 µs for 1 thread and 2 µs for 2 threads, versus 0.0002 µs for the body alone. Consequences:

- Don't open a parallel region around a loop of a few hundred cheap iterations: the overhead dominates. Use an `if` clause (`if(n > 10000)`) for loops whose size varies.
- Prefer **one large region containing several work-sharing loops** to many small regions (Module 6), so the team is created once.
- Idle threads between regions spin for a while before sleeping (`OMP_WAIT_POLICY=active|passive`, `GOMP_SPINCOUNT` in GCC): spinning makes the next region start faster but burns CPU, which matters when MPI processes or other programs share the cores.

:::quiz multi
Which changes reduce OpenMP overhead in a time-stepping code that runs 10⁶ time steps, each with three small loops of 500 iterations?
- [x] Putting the whole time loop inside one parallel region with the three loops as `omp for` work-sharing loops
- [x] Using `if(n > threshold)` so tiny loops run serially
- [ ] Creating a new parallel region for each loop with more threads
- [x] Merging (fusing) the three loops into one when dependences allow
> Each region costs microseconds; with 3 × 10⁶ regions that's seconds of pure overhead, possibly more than the work.
:::

## Review quiz

:::quiz single
What happens at the end of a `#pragma omp parallel` block?
- [ ] Nothing: threads continue independently
- [x] An implicit barrier: every thread of the team waits until all have arrived, then only the primary thread continues
- [ ] All threads are destroyed and must be re-created next time
- [ ] The primary thread continues immediately, without waiting
> The barrier can't be removed with `nowait` on a parallel construct (only on work-sharing constructs).
:::

:::quiz multi
Which variables are shared by default in a parallel region?
- [x] A local variable of `main` declared before the region and used inside it
- [x] A global variable
- [ ] A variable declared inside the region's block
- [x] A `static` variable declared inside the region's block
> Static storage duration means one copy for the whole program, even if declared inside the block.
:::

:::quiz single
Which clause makes each thread start with a private copy of `x` holding the value `x` had before the region?
- [ ] `private(x)`
- [x] `firstprivate(x)`
- [ ] `lastprivate(x)`
- [ ] `shared(x)`
> `private` copies are uninitialised; `lastprivate` concerns the value after a work-sharing loop.
:::

:::quiz multi
What does `default(none)` do?
- [x] Requires every variable from outside the region that is used inside to appear in a data-sharing clause
- [x] Turns forgotten data-sharing decisions into compile-time errors
- [ ] Makes all variables private
- [ ] Prevents the use of global variables
> Globals used inside also need a clause under default(none) (or a threadprivate declaration).
:::

:::quiz single
With `OMP_NUM_THREADS=4,2` and nested parallel regions without num_threads clauses, how many threads run the inner regions in total (with nesting enabled)?
- [ ] 4
- [ ] 6
- [x] 8
- [ ] 2
> The outer region gets 4 threads; each of them starts an inner team of 2: 4 × 2 = 8.
:::

:::quiz single
A function contains `#pragma omp for` and is called from inside a parallel region with 4 threads. What happens?
- [x] The loop iterations are divided among the 4 threads of the calling team (an orphaned work-sharing directive)
- [ ] Each of the 4 threads executes all iterations
- [ ] A compile error: `omp for` must be lexically inside `parallel`
- [ ] A new team of 4 threads is created
> Orphaned directives bind to the innermost enclosing parallel region at run time.
:::

## Challenge questions

1. **The disappearing update.** A student writes `double total = 0; #pragma omp parallel firstprivate(total) { total += compute(omp_get_thread_num()); } printf("%f", total);` and always gets 0. Explain and fix, in two ways.

:::answer Answer
`firstprivate(total)` gives each thread a private copy initialised to 0; each thread adds its own result to its own copy, and the copies are discarded at the end of the region. The original `total` is never modified, so 0 is printed. Fixes: (a) keep `total` shared and protect the update: `double r = compute(id); #pragma omp atomic total += r;` (compute outside the atomic so threads work in parallel); (b) use a reduction: `#pragma omp parallel reduction(+:total) { total += compute(omp_get_thread_num()); }` which gives each thread a private copy initialised to 0 and adds all copies into the original at the end (Module 7).
:::

2. **What does this print?** `int i = 0; #pragma omp parallel num_threads(4) shared(i) { i = omp_get_thread_num(); } printf("%d\n", i);`

:::answer Answer
Any value from 0 to 3: all four threads write the shared `i` concurrently, and whichever write happens last in time remains. It's a data race, so formally the behaviour is undefined (in practice, one of 0–3). The program is incorrect; if the intention is "any thread's number", use `#pragma omp single` or `#pragma omp masked` so only one thread writes, or `lastprivate` on a loop if "the last one" in sequential order is meant.
:::

3. **Private arrays.** Each thread needs a scratch array of 10⁶ doubles. Compare (a) `double scratch[1000000]` declared inside the region, (b) `private(scratch)` on a global array, and (c) `malloc` inside the region. Which do you choose and why?

:::answer Answer
(a) Puts 8 MB on each thread's **stack**. Thread stacks other than the main thread's are small by default (often 2–8 MB, set by `OMP_STACKSIZE`), so this likely crashes with a segmentation fault unless `OMP_STACKSIZE=16M` is set. (b) Same problem: private copies of arrays are also allocated on the thread's stack; moreover each region pays to create them. (c) `malloc` (or better, an aligned allocation) inside the region allocates from the heap, has no stack limit, and with first touch the memory is placed near the thread that will use it (Module 9). Choose (c), allocating once in a long-lived region (or using `threadprivate` pointers) rather than in every short region; free it before the region ends.
:::

4. **Reproducibility.** A Monte Carlo code gives slightly different answers on every run with the same thread count. List the possible causes.

:::answer Answer
(1) A shared random-number generator (like `rand()`), whose sequence is consumed by threads in a timing-dependent order: the draws assigned to each sample differ from run to run. (2) Dynamic scheduling of loop iterations (Module 6), so the sample-to-thread assignment changes (matters if generators are per thread). (3) Partial results combined in a timing-dependent order (atomic updates or `critical` sections adding floating-point values): different rounding. (4) Seeding from the time or the thread's address. (5) An actual data race. Fixes: per-thread generators seeded deterministically from a base seed and the thread number (or better, counter-based generators such as Philox, seeded by sample index, which make the result independent even of the thread count); static scheduling; combining partial results in a fixed order (store per-thread results in an array and sum it serially).
:::

## Plan your project: Monte Carlo with private generators

Estimate π by throwing random points into the unit square and counting how many fall inside the quarter circle (probability π/4). Compare two designs:

- **A**: every thread calls the C library's `rand()`: one hidden generator shared by all threads.
- **B**: every thread owns a private generator (xorshift64*), seeded from a base seed and its thread number.

Report for 1 and 2 threads: the estimate, its error, and the time; then check that design B is reproducible (two runs, same answer) and compare the error with the statistical expectation 4·√(p(1 − p)/n) with p = π/4.

**Design decisions**

- *Data environment.* What must be shared (the sample count, the total number of hits), and what must be private (each thread's generator state, its hit counter, the coordinates)? Write the region with `default(none)` so the compiler checks you listed everything.
- *Seeding.* Seeds 2024, 2025, … for neighbouring threads produce correlated streams in simple generators. Pass `seed + id` through a mixing function (splitmix64) first.
- *Combining.* Count hits in a private `long`, then one atomic add per thread; integer addition is exact, so the result doesn't depend on the order.
- *Work division.* Use manual SPMD blocks (`lo = n·id/nt`), so each thread's samples are fixed: with a fixed thread count, B is fully reproducible.

**Milestones**: (1) serial version with one generator; (2) design A; (3) design B with `default(none)`; (4) timing and the reproducibility check; (5) the error comparison.

**What to expect, and why**: `rand()` in glibc protects its state with a lock, so A is correct in the sense of not crashing, but every call by every thread goes through that lock: with two threads it gets *slower*, and the sequence each thread sees depends on timing, so the estimate changes from run to run. B has no sharing at all.

**Extensions**: compute a 2-D integral the same way; use a counter-based generator so the estimate is identical for **any** thread count; estimate the error from per-thread batches (batch means); try `rand_r` with a private seed and compare its statistical quality and speed.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

/* splitmix64: turns any integer into a well-mixed 64-bit value (used to seed each thread) */
static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
/* xorshift64*: a small, fast generator whose whole state is one 64-bit word */
static inline double next_unit(uint64_t *s) {
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return ((*s * 0x2545F4914F6CDD1Dull) >> 11) * 0x1.0p-53;      /* 53 random bits -> [0, 1) */
}

/* A: the C library's rand(): one hidden generator shared by all threads */
static double pi_rand(long n, int threads, double *secs) {
    long hits = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        long my = 0;                                   /* private: declared inside the region */
        #pragma omp for
        for (long i = 0; i < n; i++) {
            double x = rand() / (RAND_MAX + 1.0), y = rand() / (RAND_MAX + 1.0);
            my += x * x + y * y < 1.0;
        }
        #pragma omp atomic
        hits += my;
    }
    *secs = omp_get_wtime() - t0;
    return 4.0 * hits / n;
}

/* B: one private generator per thread, seeded from the thread number */
static double pi_private(long n, int threads, uint64_t seed, double *secs) {
    long hits = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads) default(none) shared(n, seed, hits)
    {
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        uint64_t s = splitmix64(seed + (uint64_t)id);   /* a different stream for every thread */
        long lo = n * id / nt, hi = n * (id + 1) / nt, my = 0;
        for (long i = lo; i < hi; i++) {
            double x = next_unit(&s), y = next_unit(&s);
            my += x * x + y * y < 1.0;
        }
        #pragma omp atomic
        hits += my;
    }
    *secs = omp_get_wtime() - t0;
    return 4.0 * hits / n;
}

int main(void) {
    const long n = 20000000;
    double t;
    printf("%-34s %7s %12s %10s %9s\n", "method", "threads", "pi estimate", "error", "time (s)");
    for (int th = 1; th <= 2; th++) {
        double p = pi_rand(n / 4, th, &t);
        printf("%-34s %7d %12.6f %10.2e %9.3f\n", "A: shared rand()  (n/4 samples)", th, p, p - M_PI, t);
    }
    for (int th = 1; th <= 2; th++) {
        double p = pi_private(n, th, 2024, &t);
        printf("%-34s %7d %12.6f %10.2e %9.3f\n", "B: private xorshift per thread", th, p, p - M_PI, t);
    }
    double p1 = pi_private(n, 2, 2024, &t), p2 = pi_private(n, 2, 2024, &t);
    printf("\nB is reproducible for a fixed thread count: %s (%.9f vs %.9f)\n", p1 == p2 ? "yes" : "NO", p1, p2);
    printf("expected statistical error for n = %ld: about %.1e\n", n, 4 * sqrt(M_PI / 4 * (1 - M_PI / 4) / n));
    return 0;
}
```
- **L8–L13** splitmix64 scrambles an integer so that seeds 2024 and 2025 give unrelated starting states.
- **L15–L18** xorshift64*: three shifts and XORs update the 64-bit state, a multiplication scrambles the output, and the top 53 bits become a double in [0, 1). The generator's entire state is the `uint64_t` passed by pointer, so a private variable is a private generator.
- **L21–L37** Design A. `my` (L26) and `x`, `y` (L29) are declared inside the region, hence private. `#pragma omp for` (L27) divides the loop among the team (Module 6). Each thread adds its count to the shared `hits` once (L32–L33); the barrier at the end of the region makes it visible before L36 reads it.
- **L40–L57** Design B. `default(none)` (L43) forces every outside variable to be listed: `n` and `seed` are read-only and `hits` is updated atomically, so all three are shared. L45 reads the real team size; L46 seeds this thread's private generator from the base seed and its number; L47 picks this thread's contiguous block of samples. The loop (L48–L51) uses only private data.
- **L59–L75** Run A with a quarter of the samples (it's slow), and B with all of them, for 1 and 2 threads; then run B twice with the same seed and thread count to check reproducibility (L71–L72); finally the expected standard deviation of the estimate (L73).

Output on the course's runner:

```text
method                             threads  pi estimate      error  time (s)
A: shared rand()  (n/4 samples)          1     3.140898  -6.94e-04     0.169
A: shared rand()  (n/4 samples)          2     3.141204  -3.89e-04     2.117
B: private xorshift per thread           1     3.142244   6.52e-04     0.113
B: private xorshift per thread           2     3.141867   2.74e-04     0.114

B is reproducible for a fixed thread count: yes (3.141866800 vs 3.141866800)
expected statistical error for n = 20000000: about 3.7e-04
```

**Accuracy.** All errors are of the size the statistics predict (a few times 10⁻⁴), so both designs are *statistically* fine. B gives exactly the same estimate on every run with the same seed and thread count, as the reproducibility line shows; it changes when the thread count changes (1 vs 2 threads above), because the samples are then drawn from different streams. A's 2-thread estimate changes from run to run (here 3.141204; on another run 3.141414), because which thread gets which random numbers depends on timing.

**Speed.** With two threads, A took **12 times longer** than with one: each `rand()` call takes glibc's internal lock, and the two threads spend their time handing the lock and its cache line back and forth (Module 3's contention). B has nothing shared in its loop. On this shared runner B shows no speedup because the sandbox limits the program's CPU time (see Module 3's project); on a dedicated 2-core machine the same run gives:

```text
A: shared rand()  (n/4 samples)          1     3.140898  -6.94e-04     0.191
A: shared rand()  (n/4 samples)          2     3.141414  -1.78e-04     0.651
B: private xorshift per thread           1     3.142244   6.52e-04     0.101
B: private xorshift per thread           2     3.141867   2.74e-04     0.052
```

B doubles its speed with two threads; A gets 3.4 times slower. Note also that B at one thread is already 7.6 times faster per sample than A (0.101 s for 20 M samples versus 0.191 s for 5 M): `rand()` has a function call, a lock and a weak generator inside; xorshift is a few inlined instructions.

**The lesson**: anything a thread modifies in its inner loop must be private. Hidden shared state (library functions with internal state such as `rand`, `strtok`, or a global counter in a helper function) is just as harmful as a visible shared variable: it serialises the threads at best and races at worst.
:::
