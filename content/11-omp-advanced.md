---
title: "OpenMP VII: Advanced Features, Libraries and Portability"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★ Important
time: 9 h
summary: The rest of OpenMP that real codes need. Writing library routines that behave correctly when called from serial or parallel code (omp_in_parallel, if clauses, orphaned collective routines, nested parallelism and oversubscription); the newer directives - scope, masked with filter, error, nothing, assume, loop with bind, requires; context-sensitive code with declare variant and metadirective; OpenMP with C++ (iterators, range-for, lambdas, exceptions, class members); thread safety of the C library and I/O; the complete set of environment variables and internal control variables; tool interfaces (OMPT, OMPD) and runtime control (omp_pause_resource, omp_control_tool); writing portable code with and without OpenMP. Project - three designs of a parallel library routine, compared from serial and parallel callers.
---

The previous modules covered the constructs you use in every OpenMP program. This one gathers what you need for larger codes: parallel code inside **libraries** that are called from code you don't control, the **newer directives** of OpenMP 5.x, selecting code by context, **C++** specifics, and the **environment** that controls everything at run time.

## 11.1 OpenMP inside libraries

A routine in a library cannot know how it will be called. If it opens a parallel region and the caller already runs it from inside a parallel region, one of two things happens:

- with nesting disabled (GCC's default of one active level), the inner region gets **one thread**: correct, but each caller's thread does the whole job alone;
- with nesting enabled (an application set `OMP_MAX_ACTIVE_LEVELS`, or the routine is called from code that set it), every outer thread starts its own inner team: **T × T threads** on T cores, a classic oversubscription disaster.

Three sound designs:

1. **Parallel only when called from serial code**: `#pragma omp parallel for if(!omp_in_parallel())`. Inside a parallel region it runs serially in the calling thread, so outer threads each do their own call efficiently. Add a size threshold too: `if(!omp_in_parallel() && n > 10000)`.
2. **Collective routines**: the routine contains only orphaned work-sharing constructs (`#pragma omp for`, no `parallel`), and every thread of the calling team must call it together with the same arguments; the team shares the work. Outside a parallel region, an orphaned `for` simply runs serially (or the routine opens its own region).
3. **Let the caller decide**: take a "number of threads" parameter, or document that the routine is not thread-parallel and leave parallelism to the caller.

Threaded math libraries face the same choice: OpenBLAS, Intel MKL and others detect when they are called from inside a parallel region (and offer settings such as `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `MKL_DYNAMIC`); a hybrid code that calls BLAS from many OpenMP threads should usually make BLAS single-threaded.

:::exercise A library routine that doesn't oversubscribe
`lib_scale` multiplies an array by a factor and is called both from serial code and from inside parallel regions with nesting enabled. Called from serial code it should use a team of threads; called from inside a parallel region it must not start a nested team. The `probe` helper records the largest team size seen in the loop. Fix the directive.
```c starter
#include <omp.h>
int max_team = 0;
static void probe(void) {
    int t = omp_get_num_threads();
    #pragma omp critical
    if (t > max_team) max_team = t;
}
void lib_scale(double *a, int n, double f) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) { a[i] *= f; probe(); }
}
```
```c solution
#include <omp.h>
int max_team = 0;
static void probe(void) {
    int t = omp_get_num_threads();
    #pragma omp critical
    if (t > max_team) max_team = t;
}
void lib_scale(double *a, int n, double f) {
    #pragma omp parallel for if(!omp_in_parallel())     /* a team only when called from serial code */
    for (int i = 0; i < n; i++) { a[i] *= f; probe(); }
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    omp_set_max_active_levels(2);                  /* the application enabled nesting */
    double a[1000];
    for (int i = 0; i < 1000; i++) a[i] = 1;
    lib_scale(a, 1000, 2.0);                        /* serial caller */
    CHECK_INT(max_team, 4);
    CHECK_DBL(a[999], 2.0, 0);
    max_team = 0;
    #pragma omp parallel num_threads(4)
    {
        double b[100];
        for (int i = 0; i < 100; i++) b[i] = 1;
        lib_scale(b, 100, 3.0);                     /* every outer thread calls the library */
    }
    CHECK_INT(max_team, 1);                         /* no nested teams were created */
    return CM_DONE();
}
```
- **L3–L7** The probe records how many threads the current team has.
- **L9** `if(!omp_in_parallel())`: when the caller is serial, `omp_in_parallel()` is 0 and the region gets a full team (4 threads in the test). Called from inside an active parallel region, the `if` is false and the region runs with a team of **one**, in the calling thread. With the starter, each of the 4 outer threads created a nested team of 4 threads (16 threads on the machine), because the application had enabled two active levels.
- **L10** The loop itself is unchanged.
:::

## 11.2 Newer directives

**`scope`** (OpenMP 5.1) is a work-sharing construct whose block is executed by **all** threads of the team, with data-sharing clauses: it lets you do a reduction (or `private`, `firstprivate`, `allocate`) in the middle of a parallel region without a loop:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    double total = 0;
    #pragma omp parallel num_threads(4)
    {
        double mine = 0;
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        for (int i = id; i < 1000; i += nt) mine += i;      /* any per-thread work */
        #pragma omp scope reduction(+:total)
        total += mine;                                       /* combined at the scope's end */
    }
    printf("total = %.0f\n", total);
    return 0;
}
```

| Directive (version) | Purpose |
|---|---|
| `masked [filter(id)]` (5.1) | executed by the thread with number `id` (default 0, the primary); replaces `master` |
| `scope` (5.1) | all threads execute the block, with reductions/privatisation and a barrier at the end (unless `nowait`) |
| `error at(compilation\|execution) severity(fatal\|warning) message("…")` (5.1) | emit an error or warning, at compile time or run time |
| `nothing` (5.1) | does nothing: useful as a default in metadirectives |
| `assume` / `assumes` (5.1) | promise facts to the compiler: `holds(expr)`, `absent(directive)`, `contains(…)`, `no_openmp`, `no_parallelism` |
| `loop [bind(thread\|parallel\|teams)]` (5.0) | iterations may run concurrently; the implementation chooses how (outside a parallel region it needs `bind`, or use `parallel loop`) |
| `requires` (5.0) | the program needs features: `unified_shared_memory`, `atomic_default_mem_order(...)`, `reverse_offload`, … |
| `allocate` (5.0) | allocate variables with a given allocator |

:::exercise A reduction without a loop
Inside a parallel region, each thread computes a partial sum of its own elements (cyclic distribution). The partial sums must be combined into `s` without a work-sharing loop. The starter's clause throws the combination away. Use the `scope` construct correctly.
```c starter
#include <omp.h>
double sum_inside(const double *a, int n) {
    double s = 0;
    #pragma omp parallel num_threads(4)
    {
        double mine = 0;
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        for (int i = id; i < n; i += nt) mine += a[i];
        #pragma omp scope private(s)
        { s = mine; }
    }
    return s;
}
```
```c solution
#include <omp.h>
double sum_inside(const double *a, int n) {
    double s = 0;
    #pragma omp parallel num_threads(4)
    {
        double mine = 0;
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        for (int i = id; i < n; i += nt) mine += a[i];     /* this thread's elements */
        #pragma omp scope reduction(+:s)                  /* every thread participates */
        { s += mine; }                                     /* private copies summed into s */
    }
    return s;
}
```
```c tests
int main(void) {
    double a[1000];
    for (int i = 0; i < 1000; i++) a[i] = i + 1;
    CHECK_DBL(sum_inside(a, 1000), 500500, 1e-9);
    CHECK_DBL(sum_inside(a, 3), 6, 1e-12);
    return CM_DONE();
}
```
- **L8** Each thread sums the elements i ≡ id (mod nt).
- **L9–L10** `scope` is executed by all threads of the team; `reduction(+:s)` gives each a private `s` initialised to 0, and at the end of the scope (which has a barrier) all private copies are added into the shared `s`. With `private(s)`, every thread wrote its own discarded copy and the shared `s` stayed 0.
:::

## 11.3 Choosing code by context: declare variant and metadirective

**`declare variant`** (5.0) declares that a specialised function should replace a base function when a **context selector** matches:

| Selector set | Examples |
|---|---|
| `construct={…}` | `parallel`, `for`, `simd`, `teams`, `target`, `dispatch`: the call is lexically inside these constructs |
| `device={…}` | `kind(cpu\|gpu\|host\|nohost)`, `isa("avx512f")`, `arch("x86_64")` |
| `implementation={…}` | `vendor(gnu\|llvm\|amd\|nvidia\|intel)`, `extension(...)` |
| `user={condition(expr)}` | a compile-time (or, in 5.1, run-time) condition |

```c
#include <stdio.h>
#include <omp.h>

void axpy_generic(int n, double a, const double *x, double *y) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
    printf("generic version\n");
}
void axpy_avx512(int n, double a, const double *x, double *y) {
    #pragma omp simd simdlen(8)
    for (int i = 0; i < n; i++) y[i] += a * x[i];
    printf("AVX-512 version\n");
}
#pragma omp declare variant(axpy_avx512) match(device={isa("avx512f")})
void axpy(int n, double a, const double *x, double *y);
void axpy(int n, double a, const double *x, double *y) { axpy_generic(n, a, x, y); }

int main(void) {
    double x[8] = {1, 1, 1, 1, 1, 1, 1, 1}, y[8] = {0};
    axpy(8, 2.0, x, y);        /* compiled with -march supporting AVX-512 -> the variant */
    printf("y[7] = %g\n", y[7]);
    return 0;
}
```

The choice is made at **compile time** for the target being compiled (here: add `// gcc-flags: -march=native` and, on an AVX-512 machine, the variant is called). **`metadirective`** (5.0) does the same for directives: `#pragma omp metadirective when(device={kind(gpu)}: target teams distribute parallel for) default(parallel for)` picks the directive to apply. Compiler support varies: GCC supports `declare variant` since GCC 10, and full metadirective support (including run-time `user={condition(…)}`) arrived in GCC 15.

:::exercise A variant for parallel contexts
`total` sums an array. When it is called lexically inside a `parallel` construct, a variant `total_in_team` must be used instead (it returns the sum plus 1000, so the tests can tell which version ran). The starter's context selector names the wrong construct. Fix it.
```c starter
#include <omp.h>
double total_in_team(const double *a, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s + 1000;
}
#pragma omp declare variant(total_in_team) match(construct={teams})
double total(const double *a, int n);
double total(const double *a, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
```
```c solution
#include <omp.h>
double total_in_team(const double *a, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s + 1000;                        /* marks that this variant ran */
}
#pragma omp declare variant(total_in_team) match(construct={parallel})
double total(const double *a, int n);       /* calls inside a parallel construct use the variant */
double total(const double *a, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
```
```c tests
int main(void) {
    double a[4] = {1, 2, 3, 4};
    CHECK_DBL(total(a, 4), 10, 0);                 /* serial context: the base function */
    double inside = 0;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp masked
        inside = total(a, 4);                       /* parallel context: the variant */
    }
    CHECK_DBL(inside, 1010, 0);
    return CM_DONE();
}
```
- **L7** `match(construct={parallel})` selects the variant for calls that appear lexically inside a `parallel` construct. With `teams`, the selector never matched in this program, so the base version ran everywhere. The selection happens at compile time, per call site: a call inside a function that is *called* from a parallel region (not lexically inside it) uses the base function.
- **L8** The base function's declaration, to which the variant directive is attached.
:::

## 11.4 OpenMP and C++

Most of OpenMP works the same in C++, with a few points to know:

- **Loops**: `omp for` accepts random-access iterators (`std::vector<T>::iterator`), and OpenMP 5.0 allows range-based `for (auto &x : v)` loops over random-access ranges.
- **Data-sharing of class members**: in a member function, `this->member` is accessed through the shared `this` pointer, so members are shared; since 4.5 you can list a member in `private(member)` within member functions.
- **Lambdas** capture as usual; a lambda called inside a region refers to whatever its captures refer to (by-reference captures of shared variables are shared).
- **Exceptions must not escape** a parallel region, a work-shared loop iteration or a task: catch them inside, record the error, and rethrow after the region.
- **Constructors and destructors** run for private copies: `private(obj)` default-constructs a copy per thread; `firstprivate(obj)` copy-constructs; `lastprivate` copy-assigns.
- **User-defined reductions** work with operators on classes; `std::complex<double>` works with `+` directly.
- C++17 parallel algorithms (`std::for_each(std::execution::par, …)`) are an alternative; GCC implements them with TBB, NVIDIA's `nvc++` maps them to GPUs.

## 11.5 Thread safety of library calls and I/O

- The C standard library is thread-safe in glibc for most functions, with exceptions that keep hidden state: `rand`, `strtok`, `asctime`, `localtime`, `gmtime`, `getenv` (reading is safe, setenv is not), `ctime`, `strerror` (use `rand_r`, `strtok_r`, `localtime_r`, …). "Thread-safe" can also mean "serialised by an internal lock", as Module 5's `rand()` showed.
- `printf` from several threads is safe (each call is atomic per call), but lines from different threads interleave unpredictably; put multi-call output under a named critical section or build each line in a buffer.
- Writing a file from several threads with one `FILE*` is safe but serialised; for performance, have each thread write its own part to its own buffer and write once (or use MPI-IO in Module 21).

## 11.6 The environment: ICVs and environment variables

| Variable | Sets | Example |
|---|---|---|
| `OMP_NUM_THREADS` | threads per team, per nesting level | `16` or `8,4` |
| `OMP_SCHEDULE` | schedule for `schedule(runtime)` | `"dynamic,4"`, `"nonmonotonic:guided"` |
| `OMP_DYNAMIC` | dynamic adjustment of team sizes | `false` |
| `OMP_PROC_BIND` | binding policy per level | `close`, `spread,close` |
| `OMP_PLACES` | the places | `cores`, `{0:8},{8:8}` |
| `OMP_STACKSIZE` | stack size of the threads OpenMP creates | `64M` |
| `OMP_WAIT_POLICY` | spin or sleep while waiting | `passive` |
| `OMP_MAX_ACTIVE_LEVELS` | maximum nested active levels | `2` |
| `OMP_THREAD_LIMIT` | total number of threads | `64` |
| `OMP_CANCELLATION` | enables `cancel` | `true` |
| `OMP_MAX_TASK_PRIORITY` | largest task priority honoured | `10` |
| `OMP_DISPLAY_ENV` | print the ICVs at start-up | `true`, `verbose` |
| `OMP_DISPLAY_AFFINITY`, `OMP_AFFINITY_FORMAT` | print thread placement | `true`, `"%n on %A"` |
| `OMP_DEFAULT_DEVICE`, `OMP_TARGET_OFFLOAD` | offloading (Module 12) | `0`, `MANDATORY` |
| `OMP_ALLOCATOR` | default allocator | `omp_high_bw_mem_alloc` |
| `OMP_NUM_TEAMS`, `OMP_TEAMS_THREAD_LIMIT` (5.1) | teams construct | `4` |
| `OMP_TOOL`, `OMP_TOOL_LIBRARIES`, `OMP_DEBUG` | tool interfaces | `enabled` |

Implementations add their own (GCC: `GOMP_SPINCOUNT`, `GOMP_CPU_AFFINITY`; LLVM/Intel: `KMP_AFFINITY`, `KMP_BLOCKTIME`). Always run production jobs with `OMP_DISPLAY_ENV=true` once, to see what the runtime actually uses.

:::exercise Parse an OMP_PLACES list
Write `int parse_places(const char *s, int cpus[][16], int count[])` for place lists made of places in braces separated by commas. A place is either an explicit list `{0,1,5}` or an interval `{start:length}` / `{start:length:stride}`. Fill each place's CPUs in `cpus[p]`, their number in `count[p]`, and return the number of places.
```c starter
#include <stdlib.h>
int parse_places(const char *s, int cpus[][16], int count[]) {
    int np = 0;
    while (*s) {
        if (*s != '{') { s++; continue; }
        s++;
        int start = (int)strtol(s, (char **)&s, 10), len = 1;
        if (*s == ':') { s++; len = (int)strtol(s, (char **)&s, 10); }
        for (int k = 0; k < len; k++) cpus[np][k] = start + k;
        count[np++] = len;
        while (*s && *s != '}') s++;
    }
    return np;
}
```
```c solution
#include <stdlib.h>
int parse_places(const char *s, int cpus[][16], int count[]) {
    int np = 0;
    while (*s) {
        if (*s != '{') { s++; continue; }                     /* skip commas between places */
        s++;
        int n = 0;
        long start = strtol(s, (char **)&s, 10);
        if (*s == ':') {                                       /* interval {start:len[:stride]} */
            s++;
            long len = strtol(s, (char **)&s, 10), stride = 1;
            if (*s == ':') { s++; stride = strtol(s, (char **)&s, 10); }
            for (long k = 0; k < len && n < 16; k++) cpus[np][n++] = (int)(start + k * stride);
        } else {                                               /* explicit list {a,b,c} */
            cpus[np][n++] = (int)start;
            while (*s == ',' && n < 16) { s++; cpus[np][n++] = (int)strtol(s, (char **)&s, 10); }
        }
        count[np++] = n;
        while (*s && *s != '}') s++;                           /* move past the closing brace */
        if (*s) s++;
    }
    return np;
}
```
```c tests
int main(void) {
    int c[8][16], n[8];
    CHECK_INT(parse_places("{0:4},{4:4}", c, n), 2);
    CHECK_INT(n[0], 4); CHECK_INT(c[1][0], 4); CHECK_INT(c[1][3], 7);
    CHECK_INT(parse_places("{0:4:2}", c, n), 1);
    CHECK_INT(c[0][3], 6);
    CHECK_INT(parse_places("{0,1,5},{8}", c, n), 2);
    CHECK_INT(n[0], 3); CHECK_INT(c[0][2], 5); CHECK_INT(n[1], 1); CHECK_INT(c[1][0], 8);
    return CM_DONE();
}
```
- **L5** Anything outside braces (the separating commas) is skipped.
- **L8** Every place starts with a number.
- **L9–L13** A colon means an interval: a length and an optional stride (default 1); the place contains start, start + stride, …. The starter ignored strides: `{0:4:2}` gave 0, 1, 2, 3 instead of 0, 2, 4, 6.
- **L14–L17** Otherwise the place is an explicit list of numbers separated by commas. The starter treated `{0,1,5}` as the single CPU 0.
- **L18–L20** Record the count, skip to the closing brace and past it.
:::

## 11.7 Tools and runtime control

- **OMPT** (OpenMP Tools interface, 5.0): a callback API that lets performance and correctness tools (Score-P, TAU, HPCToolkit, Intel VTune, ROCm and NVIDIA tools, Archer for data races) observe parallel regions, tasks, synchronisation and offloading events without recompiling the program. Enabled via `OMP_TOOL=enabled` and `OMP_TOOL_LIBRARIES=…`.
- **OMPD** (5.0): an interface for **debuggers** to inspect OpenMP state (threads, tasks, ICVs) in a running or crashed program.
- **`omp_control_tool`**: lets the program start, pause or flush a tool's recording around regions of interest.
- **`omp_pause_resource(kind, device)` / `omp_pause_resource_all`** (5.0): release the runtime's resources (threads, memory) when OpenMP won't be used for a while, e.g. before calling into a library with its own threads.
- **`omp_get_supported_active_levels()`**, **`omp_get_max_task_priority()`**, **`omp_get_device_num()`**: query capabilities.

## 11.8 Portable OpenMP code

- Guard runtime calls with `#ifdef _OPENMP`, or provide stubs: `#ifndef _OPENMP static inline int omp_get_thread_num(void) { return 0; } … #endif`, so the code compiles serially without `-fopenmp` (an essential test: the serial build should give the same results).
- `-fopenmp-simd` enables only `simd` directives, for serial builds that still vectorise.
- Don't depend on unspecified behaviour: the default schedule, the order of output, the exact floating-point result of reductions, the default `max-active-levels`, or thread numbering in nested regions.
- Check what your compiler supports: `_OPENMP` gives the version it claims; feature-specific tests in the build system (CMake `try_compile`) are more reliable for newer features.

## Review quiz

:::quiz single
A library function contains `#pragma omp parallel for`. An application calls it from inside its own parallel region of 16 threads, with `OMP_MAX_ACTIVE_LEVELS=2` and `OMP_NUM_THREADS=16`. How many threads run inside the library calls in total?
- [ ] 16
- [x] 256
- [ ] 1
- [ ] 32
> Each of the 16 outer threads starts a nested team of 16. On 16 cores this oversubscribes 16-fold.
:::

:::quiz multi
Which are sound ways to write a parallel library routine?
- [x] Use `if(!omp_in_parallel())` so it runs serially when called from a parallel region
- [x] Make it a collective routine with orphaned `omp for` that all threads of the team call together
- [ ] Always open a parallel region with `omp_get_num_procs()` threads
- [x] Document it as single-threaded and let the caller parallelise around it
> The third design oversubscribes whenever the caller is already parallel.
:::

:::quiz single
What does `#pragma omp scope reduction(+:s)` do inside a parallel region?
- [ ] Only the primary thread executes the block
- [x] Every thread executes the block with a private `s` initialised to 0; at the end the private copies are added into the shared `s`
- [ ] It divides a loop among the threads
- [ ] It creates a new team
> scope is a work-sharing construct executed by all threads, useful for reductions outside loops.
:::

:::quiz single
When is the variant in `#pragma omp declare variant(f_gpu) match(device={kind(gpu)})` selected?
- [ ] At run time, if a GPU is present in the machine
- [x] At compile time, for code being compiled for a GPU device (e.g. inside a target region)
- [ ] Whenever the function is called from a parallel region
- [ ] Never: kind is not a valid selector
> Context selectors are resolved for the compilation context of each call site.
:::

:::quiz multi
Which C library functions should not be called concurrently from several threads without care?
- [x] `strtok`
- [x] `rand`
- [ ] `strtok_r` with a separate state pointer per thread
- [x] `localtime`
> The `_r` variants take the state as an argument and are safe.
:::

:::quiz single
A C++ exception is thrown inside an iteration of a `#pragma omp parallel for` loop and not caught inside it. What happens?
- [ ] It propagates to the code after the loop
- [x] The behaviour is undefined (typically the program terminates); exceptions must be caught inside the iteration
- [ ] The loop restarts
- [ ] Only the throwing thread stops
> Record the error inside, and rethrow after the region.
:::

:::quiz single
Which environment variable prints the values of all OpenMP internal control variables at program start?
- [ ] OMP_DEBUG
- [x] OMP_DISPLAY_ENV
- [ ] OMP_TOOL
- [ ] OMP_DISPLAY_AFFINITY
> `OMP_DISPLAY_ENV=verbose` also prints implementation-specific settings.
:::

:::quiz multi
Which statements about `masked` (OpenMP 5.1) are true?
- [x] It replaces the deprecated `master` construct
- [x] `filter(2)` makes thread 2 execute the block
- [x] It has no implied barrier
- [ ] All threads wait at its end
> masked differs from single in both who executes (a chosen thread, not the first to arrive) and synchronisation (none).
:::

:::quiz single
What is OMPT?
- [ ] An OpenMP compiler
- [x] A tools interface through which profilers and checkers receive callbacks about parallel regions, tasks and synchronisation
- [ ] A GPU offloading library
- [ ] An environment variable
> Tools such as Score-P, TAU and Archer use OMPT.
:::

:::quiz multi
What makes a program portable between builds with and without OpenMP?
- [x] Guarding `omp_*` calls with `#ifdef _OPENMP` or providing stub functions
- [x] Testing that the serial build gives the same results
- [ ] Relying on the default schedule being static
- [ ] Relying on `omp_get_max_active_levels()` returning 1
> The default schedule and the default nesting level are implementation-defined.
:::

:::quiz single
`#pragma omp loop` written outside any parallel region in GCC requires:
- [ ] Nothing
- [x] A `bind` clause (or use the combined `parallel loop`)
- [ ] A `schedule` clause
- [ ] `collapse`
> `loop` binds to an enclosing region; with no enclosing region you must say what to bind to.
:::

:::quiz single
Why might a hybrid MPI + OpenMP code call `omp_pause_resource_all(omp_pause_soft)` before a phase that uses a different threading library?
- [ ] To speed up OpenMP
- [x] To release OpenMP's idle (possibly spinning) threads, so they don't compete with the other library's threads for cores
- [ ] To flush all variables
- [ ] To cancel all tasks
> Spinning idle threads (OMP_WAIT_POLICY=active) can steal CPU time from other runtimes.
:::

## Challenge questions

1. **Thread-safe statistics.** A simulation calls `record(value)` from many threads to accumulate the count, mean and variance of a quantity. Design the implementation.

:::answer Answer
Updating three shared variables (count, mean, M2) consistently needs them to change together, so atomics alone don't work; a critical section works but serialises every call. Better: per-thread accumulators (count, mean, M2) updated with Welford's algorithm (`n++; d = x - mean; mean += d/n; M2 += d*(x - mean)`), stored in a padded per-thread array (or threadprivate) so there is no sharing. When results are needed, merge the per-thread statistics pairwise with Chan's parallel formula: n = nA + nB; δ = meanB − meanA; mean = meanA + δ·nB/n; M2 = M2A + M2B + δ²·nA·nB/n. This combination is associative, so it can be a user-defined reduction too (`declare reduction` on the struct).
:::

2. **Collective versus independent.** In design C of the project, all threads must call `dot_c` together. What goes wrong if only some threads call it, or they call it with different vectors?

:::answer Answer
The orphaned `single` and `for` constructs inside are work-sharing constructs that every thread of the team must encounter, in the same order. If only some threads call the routine, the others never reach the `single`'s or the `for`'s barrier: the callers wait forever (a deadlock) or, if other threads reach a *different* barrier, the program's behaviour is undefined. If threads pass different arguments, each thread executes its iterations of the `for` with its own `n`, `x`, `y`: the loop bounds differ between threads (undefined), and the reduction mixes products of different vectors. Collective routines therefore need a documented contract, like MPI collectives: all threads, same order, same arguments.
:::

3. **Exceptions across a parallel region.** Write the pattern for propagating the first exception thrown inside a `parallel for` in C++.

:::answer Answer
```cpp
std::exception_ptr error = nullptr;
#pragma omp parallel for
for (int i = 0; i < n; i++) {
    try { work(i); }
    catch (...) {
        #pragma omp critical(record_error)
        if (!error) error = std::current_exception();   // keep the first one
    }
}
if (error) std::rethrow_exception(error);
```
Every iteration catches everything, so no exception escapes; the first one is stored in a shared `std::exception_ptr` under a named critical section, and rethrown after the region's barrier. To stop work early, combine with a shared atomic flag checked at the start of each iteration (or OpenMP cancellation).
:::

## Plan your project: three designs of a library routine

Write three versions of a dot-product library routine and test them from three kinds of callers:

- **A**: always `#pragma omp parallel for reduction(+:s)`;
- **B**: the same with `if(!omp_in_parallel() && n > THRESHOLD)`;
- **C**: a collective routine: from serial code it behaves like B; inside a parallel region, all threads call it together and share one dot product with an orphaned `omp for` reduction.

Callers: (1) 2000 calls on vectors of 1000 elements from serial code; (2) one call on 2 million elements from serial code; (3) a call from every thread of a parallel region (with nesting enabled, as in a large application).

**Design decisions**

- Choose vectors whose dot product is known exactly (x[i] = 1/(i+1), y[i] = i+1: each product is 1), so every result can be checked.
- For design C, the reduction variable must be **shared** in the calling team: use a static variable, reset by one thread (`single`) before the loop; the `single`'s barrier makes the reset visible, and the loop's barrier makes the sum complete.
- Enable two active levels before the tests, to show what design A does inside parallel regions.
- Predict: in which caller is A worse than B, and why? What does C compute differently from A and B inside a parallel region (one dot product or one per thread)?

**Milestones**: (1) the three routines; (2) the three callers with exact results; (3) timings; (4) the explanation.

**Extensions**: measure the threshold where B should switch to parallel (time A and serial for n = 10³ … 10⁶); add an `axpy` and a `norm` with the same designs; time with `OMP_WAIT_POLICY=passive` and `active`; add a check that refuses to run C when not all threads arrive (e.g. with a team-size argument).

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define THRESHOLD 20000                      /* below this, a parallel region costs more than it saves */

/* Design A: always opens a parallel region */
static double dot_a(const double *x, const double *y, long n) {
    double s = 0;
    #pragma omp parallel for reduction(+:s)
    for (long i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}
/* Design B: parallel only when called from serial code and when n is large enough */
static double dot_b(const double *x, const double *y, long n) {
    double s = 0;
    #pragma omp parallel for reduction(+:s) if(!omp_in_parallel() && n > THRESHOLD)
    for (long i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}
/* Design C: a collective routine; inside a parallel region all threads must call it together,
   and they share the loop of the calling team (an orphaned work-sharing loop) */
static double dot_c_result;
static double dot_c(const double *x, const double *y, long n) {
    if (!omp_in_parallel()) return dot_b(x, y, n);
    #pragma omp single
    dot_c_result = 0;                        /* implicit barrier: everyone sees the reset */
    #pragma omp for reduction(+:dot_c_result)
    for (long i = 0; i < n; i++) dot_c_result += x[i] * y[i];
    return dot_c_result;                     /* the for's barrier made the sum complete and visible */
}

int main(void) {
    const long big = 2000000, small = 1000;
    double *x = malloc(big * sizeof(double)), *y = malloc(big * sizeof(double));
    for (long i = 0; i < big; i++) { x[i] = 1.0 / (i + 1); y[i] = i + 1; }   /* each product is 1 */
    omp_set_max_active_levels(2);            /* allow nesting, as a big application might */
    int T = omp_get_max_threads();
    printf("%d threads available\n\n", T);

    /* 1. many calls on small vectors from serial code */
    double t0 = omp_get_wtime(), s = 0;
    for (int k = 0; k < 2000; k++) s += dot_a(x, y, small);
    double ta = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    for (int k = 0; k < 2000; k++) s += dot_b(x, y, small);
    double tb = omp_get_wtime() - t0;
    printf("2000 calls, n = %ld, from serial code:   A %.2f ms   B %.2f ms   (results %.0f)\n",
           small, ta * 1e3, tb * 1e3, s / 2);

    /* 2. one call on a big vector from serial code */
    t0 = omp_get_wtime(); double ra = dot_a(x, y, big); ta = omp_get_wtime() - t0;
    t0 = omp_get_wtime(); double rb = dot_b(x, y, big); tb = omp_get_wtime() - t0;
    printf("1 call, n = %ld, from serial code:     A %.2f ms   B %.2f ms   (results %.0f %.0f)\n",
           big, ta * 1e3, tb * 1e3, ra, rb);

    /* 3. called by every thread of a parallel region */
    double ra3 = 0, rb3 = 0, rc3 = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel reduction(+:ra3)
    ra3 += dot_a(x, y, big);                 /* each thread opens a nested team: T x T threads */
    ta = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    #pragma omp parallel reduction(+:rb3)
    rb3 += dot_b(x, y, big);                 /* each thread computes the whole dot product alone */
    tb = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    #pragma omp parallel
    {
        double r = dot_c(x, y, big);         /* the team computes ONE dot product together */
        #pragma omp masked
        rc3 = r;
    }
    double tc = omp_get_wtime() - t0;
    printf("inside a parallel region of %d threads: A %.2f ms (%d dot products, nested teams)\n", T, ta * 1e3, T);
    printf("                                        B %.2f ms (%d dot products, one per thread)\n", tb * 1e3, T);
    printf("                                        C %.2f ms (1 dot product shared by the team)\n", tc * 1e3);
    printf("results: A %.0f  B %.0f  C %.0f\n", ra3, rb3, rc3);
    free(x); free(y);
    return 0;
}
```
- **L5** The size below which a parallel region costs more than it saves (a few microseconds of work).
- **L8–L13** Design A: always a parallel region.
- **L15–L20** Design B: a team only when called from serial code and for large n; otherwise the calling thread does the work.
- **L21–L31** Design C: from serial code it defers to B (L25). Inside a team, one thread resets the shared result (L26–L27; the `single`'s implicit barrier makes the reset visible to all), then the team shares the loop with a reduction into the shared static variable (L28–L29); the loop's barrier makes the sum complete before every thread returns it (L30).
- **L34–L38** Vectors with exactly known products; nesting enabled for test 3.
- **L41–L49** Test 1: 2000 small calls from serial code, timed for A and B.
- **L51–L55** Test 2: one big call from serial code.
- **L57–L78** Test 3: inside a parallel region. With A, each thread opens a nested team (L61); with B each thread computes a full dot product serially (L65); with C the team computes one dot product together (L70); the results show T, T and 1 dot products.

Output on the course's runner:

```text
2 threads available

2000 calls, n = 1000, from serial code:   A 4.04 ms   B 4.57 ms   (results 2000000)
1 call, n = 2000000, from serial code:     A 2.69 ms   B 2.39 ms   (results 2000000 2000000)
inside a parallel region of 2 threads: A 5.24 ms (2 dot products, nested teams)
                                        B 2.74 ms (2 dot products, one per thread)
                                        C 2.30 ms (1 dot product shared by the team)
results: A 4000000  B 4000000  C 2000000
```

**The results show the semantics**, and they are the important part: called from every thread of a 2-thread region, A and B both compute **one dot product per thread** (total 4 000 000 = 2 × 2 000 000), while the collective C computes **one** dot product with the whole team (2 000 000). Neither is "right"; they are different contracts, and a library must document which one it offers.

**The times** on a dedicated 2-core machine:

```text
2000 calls, n = 1000, from serial code:   A 4.00 ms   B 1.90 ms   (results 2000000)
1 call, n = 2000000, from serial code:     A 1.51 ms   B 1.50 ms   (results 2000000 2000000)
inside a parallel region of 2 threads: A 2.41 ms (2 dot products, nested teams)
                                        B 2.25 ms (2 dot products, one per thread)
                                        C 1.05 ms (1 dot product shared by the team)
```

- **Small vectors from serial code**: A pays for a parallel region on every call: 2 µs per call against 0.95 µs for B, which runs the 1000-element loop serially below its threshold. On a 64-core node the region overhead is several microseconds, and the difference grows accordingly. (On the shared runner this effect was hidden by noise.)
- **A big vector from serial code**: both designs use the full team; no difference.
- **Inside a parallel region**: A creates nested teams. With 2 threads that's only 4 threads on 2 cores and costs about 7% here; with 64 threads it would be 4096 threads on 64 cores, and the slowdown would be dramatic. B does the same work without nesting. C does half the work (one dot product instead of two) with the whole team, so it takes about half the time.

**Design advice**: library routines should default to B's behaviour (never nest, parallelise only when it pays), and offer a collective variant like C when the application wants a team to cooperate on one call.
:::
