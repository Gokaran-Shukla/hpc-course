---
title: "OpenMP II: Work-Sharing Constructs and Loop Scheduling"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 12 h
summary: How OpenMP divides work among the threads of a team. The loop construct (omp for, parallel for) and the canonical loop form; implicit barriers and nowait; every schedule (static with and without chunk, dynamic, guided, auto, runtime, the monotonic modifiers) with their costs and when to use each; collapse for nested loops; the ordered clause and doacross loops; sections, single (with copyprivate) and masked; the loop construct of OpenMP 5; several loops in one parallel region; load imbalance and chunk-size trade-offs. Project - a Mandelbrot renderer that measures the load balance of six schedules.
---

In Module 5 we divided work by hand with thread numbers. OpenMP's **work-sharing constructs** do this for you: they appear inside a parallel region and distribute the work among the threads of the team. The most important one is the **loop construct** (`#pragma omp for`), and the most important decision you make with it is the **schedule**: which iterations each thread executes. A good schedule keeps every thread busy until the end; a bad one leaves most threads waiting for the slowest.

## 6.1 The loop construct

`#pragma omp for` inside a parallel region divides the iterations of the immediately following `for` loop among the threads of the team. `#pragma omp parallel for` is the common shorthand for a parallel region containing just one such loop.

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int owner[12];
    #pragma omp parallel num_threads(4)
    {
        #pragma omp for                       /* the 12 iterations are shared among the 4 threads */
        for (int i = 0; i < 12; i++)
            owner[i] = omp_get_thread_num();
    }                                         /* (the loop ends with an implicit barrier, then the region ends) */
    for (int i = 0; i < 12; i++) printf("iteration %2d ran on thread %d\n", i, owner[i]);
    return 0;
}
```

Rules:

- The loop must be in **canonical form**, so that the number of iterations is known when the loop starts: `for (init; test; increment)` where the loop variable is an integer (or pointer, or random-access iterator in C++), the test compares it with `<`, `<=`, `>` or `>=` (OpenMP 5.0 also allows `!=`) against a loop-invariant bound, and the increment is `++`, `--`, `+= c` or `-= c` with loop-invariant `c`. The loop variable must not be modified in the body, and you may not `break` out of the loop (`continue` is fine).
- The loop variable is **private** automatically.
- At the end of the loop there is an **implicit barrier**: no thread continues past the loop until all iterations are done. Adding **`nowait`** removes it, when the code after the loop does not need the loop's results.
- All threads of the team must encounter the same work-sharing constructs in the same order (otherwise the program deadlocks or behaves wrongly).
- Clauses: `private`, `firstprivate`, `lastprivate`, `reduction`, `schedule`, `collapse`, `ordered`, `nowait`, `allocate`, `order(concurrent)`.

:::quiz multi
Which loops can be used with `#pragma omp for` as written?
- [x] `for (int i = 0; i < n; i += 2)`
- [ ] `for (int i = 0; i < n; i++) { if (a[i] < 0) break; … }`
- [x] `for (long i = n - 1; i >= 0; i--)`
- [ ] `while (p != NULL) { … p = p->next; }`
- [ ] `for (int i = 1; i < n; i *= 2)`
> The trip count must be computable before the loop starts: no break, no while loops, and the increment must add or subtract a loop-invariant amount (`i *= 2` doesn't). Linked lists need tasks (Module 8).
:::

## 6.2 Schedules

The `schedule(kind[, chunk])` clause controls how iterations are assigned to threads:

| Schedule | Assignment | Overhead | Best for |
|---|---|---|---|
| `static` | iterations split into **one contiguous block per thread** of nearly equal size | none at run time | equal-cost iterations; first-touch data placement |
| `static, c` | chunks of `c` iterations dealt to threads **round-robin** (cyclic) | none | cost varying smoothly with *i* (e.g. triangular loops) |
| `dynamic, c` | each thread **grabs the next chunk** of `c` iterations when it finishes its current one (default c = 1) | one atomic operation per chunk | unpredictable or very irregular costs |
| `guided, c` | like dynamic, but chunks start large (≈ remaining / threads) and **shrink** to `c` | per chunk, fewer chunks than dynamic | irregular costs with less overhead than dynamic |
| `auto` | the compiler and runtime decide | – | rarely used |
| `runtime` | taken from `OMP_SCHEDULE` (e.g. `OMP_SCHEDULE="dynamic,4"`) or `omp_set_schedule` | – | experimenting without recompiling |

Without a `schedule` clause, the schedule is implementation-defined; GCC and most compilers use `static`. With `schedule(runtime)` and nothing set, GCC uses `dynamic, 1`.

Details worth knowing:

- With plain `static`, GCC gives the first *n mod T* threads one extra iteration: 10 iterations on 4 threads become blocks of 3, 3, 2, 2. The assignment is **deterministic**: the same thread always gets the same iterations if the loop bounds and thread count are the same. That matters for **first-touch placement** (Module 9): initialise data with the same static schedule as the loops that use it.
- `dynamic` and `guided` assign chunks in a timing-dependent order. Since OpenMP 5.0, they default to the **`nonmonotonic`** modifier, which lets the runtime use work stealing; `schedule(monotonic: dynamic)` guarantees that each thread receives chunks in increasing iteration order.
- Overhead: a dynamic chunk costs an atomic operation on a shared counter, tens to hundreds of nanoseconds under contention. With `dynamic, 1` and cheap iterations, this overhead can exceed the work itself; choose a chunk that is at least a few microseconds of work.
- `guided` takes `chunk` as the *minimum* size.

:::widget schedule
:::

Try the widget: with "grows with i (triangle)", `static` leaves the last thread with far more work; `static,1` or `dynamic` balance it.

:::quiz single
A loop has 1000 iterations whose cost grows linearly with i. With 4 threads and `schedule(static)`, roughly what fraction of the total work does the last thread get?
- [ ] 25%
- [x] about 44%
- [ ] about 6%
- [ ] 100%
> The work of block k (iterations 250k to 250k+249) is proportional to the area under a line: the last block gets (1 − 0.75²) = 43.75% of the total, the first 6.25%. The loop takes about 1.75 times longer than with perfect balance.
:::

:::quiz multi
When is `schedule(static)` a better choice than `schedule(dynamic)`?
- [x] All iterations cost the same
- [x] The same data must be accessed by the same thread in several loops (cache reuse, first-touch NUMA placement)
- [ ] Iteration costs are unpredictable
- [x] Iterations are very cheap, so per-chunk scheduling overhead would dominate
> Dynamic balances unpredictable costs, at the price of overhead and of losing the fixed iteration-to-thread mapping.
:::

:::exercise Predict a static schedule
Write `int static_owner(int i, int n, int T, int chunk)` that returns the thread executing iteration `i` (0 ≤ i < n) of a loop with `schedule(static)` (`chunk == 0`) or `schedule(static, chunk)` on `T` threads, using GCC's rule for plain static: blocks of ⌊n/T⌋ iterations, with the first n mod T threads getting one extra. The tests compare your function with what libgomp really does.
```c starter
int static_owner(int i, int n, int T, int chunk) {
    if (chunk == 0) return i / (n / T);
    return i % T;
}
```
```c solution
int static_owner(int i, int n, int T, int chunk) {
    if (chunk > 0) return (i / chunk) % T;            /* chunks dealt round-robin */
    int q = n / T, r = n % T;                          /* block sizes q+1 (first r threads) and q */
    if (i < r * (q + 1)) return i / (q + 1);           /* inside one of the larger blocks */
    return r + (i - r * (q + 1)) / q;                  /* inside one of the smaller blocks */
}
```
```c tests
#include <omp.h>
static int check(int n, int T, int chunk) {
    int owner[1000], ok = 1;
    if (chunk == 0) {
        #pragma omp parallel for num_threads(T) schedule(static)
        for (int i = 0; i < n; i++) owner[i] = omp_get_thread_num();
    } else {
        #pragma omp parallel for num_threads(T) schedule(static, chunk)
        for (int i = 0; i < n; i++) owner[i] = omp_get_thread_num();
    }
    for (int i = 0; i < n; i++) if (static_owner(i, n, T, chunk) != owner[i]) ok = 0;
    return ok;
}
int main(void) {
    omp_set_dynamic(0);
    CHECK(check(10, 4, 0));
    CHECK(check(12, 4, 0));
    CHECK(check(997, 3, 0));
    CHECK(check(100, 4, 1));
    CHECK(check(100, 3, 7));
    CHECK(check(5, 4, 0));
    return CM_DONE();
}
```
- **L2** With a chunk size, chunk number `i / chunk` goes to thread `(i / chunk) mod T`: a round-robin deal. The starter's `i % T` is only right for chunk 1.
- **L3** Plain static: n = qT + r. The first `r` threads get blocks of q + 1, the others q.
- **L4** The first `r(q + 1)` iterations lie in the larger blocks: divide by the block size.
- **L5** Past them, count blocks of size q, offset by the `r` threads already used. The starter's `i / (n / T)` ignores the remainder: with n = 10 and T = 4 it maps iteration 9 to thread 4, which doesn't exist. And when n < T (the last test, n = 5 with 4 threads gives q = 1, r = 1), it must still work: iterations 0–1 go to thread 0 and 2, 3, 4 to threads 1, 2, 3.
:::

:::exercise A triangular loop
`coprime_pairs(n)` counts the pairs 1 ≤ i < j ≤ n with gcd(i, j) = 1. The inner loop length grows with `i`, so the work is triangular. The starter's clauses lose the count and balance the work badly. Give the loop a correct reduction and a cyclic schedule.
```c starter
static int gcd(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }
long coprime_pairs(int n) {
    long count = 0;
    #pragma omp parallel for private(count) schedule(static) num_threads(4)
    for (int j = 2; j <= n; j++)
        for (int i = 1; i < j; i++)
            if (gcd(i, j) == 1) count++;
    return count;
}
```
```c solution
static int gcd(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }
long coprime_pairs(int n) {
    long count = 0;
    #pragma omp parallel for reduction(+:count) schedule(static, 1) num_threads(4)
    for (int j = 2; j <= n; j++)            /* iteration j does j-1 gcd computations */
        for (int i = 1; i < j; i++)
            if (gcd(i, j) == 1) count++;    /* each thread counts in its own private copy */
    return count;                           /* the copies were added into count at the end */
}
```
```c tests
int main(void) {
    CHECK_INT(coprime_pairs(10), 31);
    CHECK_INT(coprime_pairs(1000), 304191);
    CHECK_INT(coprime_pairs(1), 0);
    return CM_DONE();
}
```
- **L4** `reduction(+:count)` gives every thread a private `count` starting at 0 and adds all of them into the original when the loop ends (Module 7 covers reductions in depth). With `private(count)` the per-thread counts were thrown away and the function returned 0; with a plain shared `count`, the increments would race.
- **L4** `schedule(static, 1)` deals the values of `j` round-robin, so every thread gets short and long inner loops alike. With plain `static`, the last thread would get the largest `j` values and almost half of the work (section 6.2).
- **L5–L7** The loop body is unchanged: for each `j`, count the `i < j` coprime with it. The counts are integers, so the result is exact whatever the order of combination.
:::

## 6.3 Several loops in one region, and nowait

Opening one parallel region and putting several work-sharing loops inside it creates the team once:

```c
#include <stdio.h>
#include <math.h>

#define N 1000000
static double a[N], b[N], c[N];

int main(void) {
    double total = 0.0;
    #pragma omp parallel
    {
        #pragma omp for
        for (int i = 0; i < N; i++) a[i] = sin(i * 1e-6);

        #pragma omp for nowait                  /* the next loop doesn't read b: no need to wait */
        for (int i = 0; i < N; i++) b[i] = cos(i * 1e-6);

        #pragma omp for reduction(+:total)      /* reads a, written before the barrier of the first loop */
        for (int i = 0; i < N; i++) c[i] = a[i] * a[i];
        /* implicit barrier here: now b and c are complete */

        #pragma omp for reduction(+:total)
        for (int i = 0; i < N; i++) total += b[i] * b[i] + c[i];
    }
    printf("sum of sin^2 + cos^2 = %.6f (expected %d)\n", total, N);
    return 0;
}
```

`nowait` on the second loop is safe because the third loop reads only `a`, which was completed before the first loop's barrier. The fourth loop reads `b`, so it needs a barrier between the second loop and itself: the third loop's barrier provides it. When in doubt, keep the barrier; a missing barrier is a data race.

A special case is safe even without that reasoning: two consecutive `static` loops **with the same number of iterations and the same chunk** assign the same iterations to the same threads, so with `nowait` on the first, a thread may read in the second loop what *it* wrote in the first (the OpenMP specification guarantees this for `schedule(static)`).

:::quiz single
Two loops follow each other in a parallel region: loop 1 writes `a[i]` for all i, loop 2 reads `a[n-1-i]`. Both use `schedule(static)`. Can loop 1 have `nowait`?
- [ ] Yes: both loops are static with the same bounds
- [x] No: iteration i of loop 2 reads an element written by a different iteration, probably executed by another thread, which may not have finished
- [ ] Yes, if the number of threads is even
- [ ] Only with `schedule(dynamic)`
> The same-static-schedule guarantee only covers reading what the same iteration number wrote.
:::

## 6.4 collapse: parallelising nested loops

When the outer loop has few iterations, there is not enough parallelism: a loop over 3 colour channels can't use 16 threads. `collapse(n)` fuses `n` perfectly nested loops into one iteration space:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int used[8] = {0};
    #pragma omp parallel for collapse(2) num_threads(8)
    for (int ch = 0; ch < 3; ch++)                  /* only 3 outer iterations */
        for (int x = 0; x < 1000; x++) {            /* collapsed: 3000 iterations to share */
            used[omp_get_thread_num()] = 1;
        }
    int n = 0;
    for (int t = 0; t < 8; t++) n += used[t];
    printf("threads that got work: %d of 8\n", n);
    return 0;
}
```

The loops must be **perfectly nested** (no code between the loop headers) and, before OpenMP 5.0, **rectangular** (inner bounds independent of the outer variable); 5.0 allows inner bounds that are linear in outer variables (triangular loops). The fused loop variable is computed from the combined index, which costs a few integer operations per iteration; for very cheap bodies that can matter.

:::exercise Not enough outer iterations
`fill(m)` initialises a 3 × 1000 array with 8 threads and records which threads worked. Because the outer loop has only 3 iterations, only 3 of the 8 threads get work. Make all 8 threads share the work, without changing the loop bodies.
```c starter
#include <omp.h>
int fill(double m[3][1000]) {
    int used[8] = {0};
    #pragma omp parallel for num_threads(8)
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 1000; c++) {
            m[r][c] = r * 1000 + c;
            used[omp_get_thread_num()] = 1;
        }
    int n = 0;
    for (int t = 0; t < 8; t++) n += used[t];
    return n;
}
```
```c solution
#include <omp.h>
int fill(double m[3][1000]) {
    int used[8] = {0};
    #pragma omp parallel for collapse(2) num_threads(8)   /* 3000 iterations instead of 3 */
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 1000; c++) {
            m[r][c] = r * 1000 + c;
            used[omp_get_thread_num()] = 1;
        }
    int n = 0;
    for (int t = 0; t < 8; t++) n += used[t];
    return n;
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    static double m[3][1000];
    CHECK_INT(fill(m), 8);
    CHECK_DBL(m[2][999], 2999, 0);
    CHECK_DBL(m[1][500], 1500, 0);
    return CM_DONE();
}
```
- **L4** `collapse(2)` turns the two loops into one loop of 3 × 1000 iterations, which the static schedule divides into 8 blocks of 375. Each thread writes only its own element of `used`, so there is no race. Without `collapse`, the static schedule hands the 3 outer iterations to threads 0, 1 and 2 and the other five threads idle; the starter reported 3.
:::

## 6.5 ordered: sequential sections inside a parallel loop

Sometimes most of an iteration can run in parallel, but one part must happen in loop order, typically output. The `ordered` clause on the loop together with an `ordered` region inside it does that:

```c
#include <stdio.h>
#include <math.h>

int main(void) {
    #pragma omp parallel for ordered schedule(dynamic) num_threads(4)
    for (int i = 0; i < 8; i++) {
        double v = sqrt((double)i) * 100;      /* computed in parallel, in any order */
        #pragma omp ordered
        printf("i = %d: %.3f\n", i, v);        /* executed in the order i = 0, 1, 2, … */
    }
    return 0;
}
```

The ordered region of iteration *i* waits until the ordered region of iteration *i − 1* has completed. If the ordered part is a large fraction of the iteration, the loop becomes nearly serial. With `schedule(static)` and no chunk, threads own contiguous blocks, so thread 1 waits for thread 0 to finish its entire block before its first ordered region runs: use a small chunk or `dynamic` with `ordered`.

OpenMP 4.5 extended this to **doacross loops** for loop-carried dependences with a known distance (written `ordered(n)` plus `depend(sink: i-1)` and `depend(source)`, renamed in 5.2 to `doacross(sink: …)` / `doacross(source:)`): each iteration waits only for the specific earlier iterations it depends on. They allow pipelined wavefront algorithms (Module 26).

## 6.6 sections, single and masked

**sections** runs a fixed set of different code blocks in parallel, each by one thread:

```c
#include <stdio.h>
#include <omp.h>

static double sum_range(int lo, int hi) { double s = 0; for (int i = lo; i < hi; i++) s += 1.0 / i; return s; }

int main(void) {
    double a = 0, b = 0, c = 0;
    #pragma omp parallel sections num_threads(3)
    {
        #pragma omp section
        a = sum_range(1, 1000000);
        #pragma omp section
        b = sum_range(1000000, 2000000);
        #pragma omp section
        c = sum_range(2000000, 3000000);
    }                                       /* implicit barrier */
    printf("H(2999999) = %.10f\n", a + b + c);
    return 0;
}
```

Sections are limited: the number of blocks is fixed in the source, and an unequal amount of work per section causes imbalance. Tasks (Module 8) are more flexible.

**single**: the block is executed by exactly **one** thread of the team (whichever arrives first); the others wait at the implicit barrier at its end (unless `nowait`). Use it for I/O, allocation, or anything done once inside a parallel region. **`copyprivate(list)`** broadcasts the executing thread's values of private variables to all other threads' copies at the end:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    #pragma omp parallel num_threads(4)
    {
        int n;                                  /* private: declared inside the region */
        #pragma omp single copyprivate(n)
        n = 42;                                 /* e.g. read from a file by one thread */
        #pragma omp critical
        printf("thread %d has n = %d\n", omp_get_thread_num(), n);
    }
    return 0;
}
```

**masked** (OpenMP 5.1; previously `master`): the block is executed by the primary thread only (or the thread chosen by `filter(id)`), and there is **no barrier** at all, neither before nor after. Other threads skip it immediately. Use a barrier explicitly if the others need its results.

| Construct | Who executes | Barrier at the end |
|---|---|---|
| `single` | any one thread | yes (unless `nowait`) |
| `masked` / `master` | the primary thread (or `filter(id)`) | no |
| `sections` | each section by one thread | yes (unless `nowait`) |

:::quiz multi
Which statements about `single` and `masked` are true?
- [x] `single` has an implicit barrier at its end; `masked` has none
- [x] With `masked`, other threads may run ahead and read data the primary thread hasn't written yet
- [ ] `single` is always executed by thread 0
- [x] `copyprivate` can only be used with `single`
> `single` is executed by whichever thread arrives first, not necessarily thread 0.
:::

:::exercise Broadcast with copyprivate
Inside a parallel region of 4 threads, one thread must "read" a configuration value (here simply `value`), and then every thread must have it in its private variable `cfg`. The starter lets only one thread set its own `cfg`. Fix it so every thread's `cfg` holds the value.
```c starter
#include <omp.h>
void spread(int value, int out[4]) {
    #pragma omp parallel num_threads(4)
    {
        int cfg = 0;
        #pragma omp single
        cfg = value;
        out[omp_get_thread_num()] = cfg;
    }
}
```
```c solution
#include <omp.h>
void spread(int value, int out[4]) {
    #pragma omp parallel num_threads(4)
    {
        int cfg = 0;                          /* private: one per thread */
        #pragma omp single copyprivate(cfg)
        cfg = value;                          /* one thread reads the value ... */
        out[omp_get_thread_num()] = cfg;      /* ... and every thread now has it */
    }
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    int out[4] = {-1, -1, -1, -1};
    spread(17, out);
    for (int t = 0; t < 4; t++) CHECK_INT(out[t], 17);
    return CM_DONE();
}
```
- **L5** `cfg` is declared inside the region, so each thread has its own copy, initialised to 0.
- **L6–L7** One thread executes the single block. `copyprivate(cfg)` copies that thread's value into the `cfg` of every other thread of the team as part of the barrier at the end of `single`. Without it, the other three threads keep 0, which is what the starter produced.
- **L8** After the single construct, every thread's private copy holds 17.
:::

## 6.7 The loop construct and other newer forms

OpenMP 5.0 added **`#pragma omp loop`**: it asserts that the iterations may execute concurrently in any order and leaves it to the compiler how (threads, SIMD, or both); it allows fewer clauses (`bind`, `collapse`, `order(concurrent)`, `private`, `lastprivate`, `reduction`). `order(concurrent)` can also be added to `for` and `simd` to promise the same. Combined constructs nest these: `#pragma omp parallel for simd` (threads, then vectorisation within each thread's chunk, Module 10), and for GPUs `#pragma omp target teams distribute parallel for` (Module 12). In Fortran, `!$omp workshare` parallelises array syntax; C has no equivalent.

## 6.8 Load balance and chunk size

With *T* threads and per-thread busy times *t₀ … t_{T−1}*, the loop takes max *tᵢ*, and the **load imbalance** max/mean − 1 (Module 2) measures the waste. Sources of imbalance in loops:

- iteration costs depend on *i* (triangular loops, adaptive refinement, convergence-dependent kernels like the Mandelbrot set);
- iteration costs depend on data (sparse rows of very different lengths, particles in cells);
- external disturbances (other processes, frequency changes, NUMA effects).

The chunk size trades balance against overhead and locality. Large chunks: little scheduling overhead, good cache locality, but coarse balance (the last chunk may keep one thread busy long after the others finish). Small chunks: fine balance, but one scheduling operation per chunk and consecutive iterations on different threads (bad for cache lines shared between neighbouring iterations: false sharing when iterations write adjacent elements). A rule of thumb for `dynamic`: aim for at least 10–100 chunks per thread, each taking at least several microseconds.

:::quiz single
A loop of 10⁶ iterations, each taking about 10 ns, uses `schedule(dynamic, 1)` with 8 threads. What is the most likely result?
- [ ] Perfect balance and the best performance
- [x] Slower than `static`, possibly slower than serial: one shared-counter atomic operation (~50–100 ns under contention) per 10 ns iteration
- [ ] A compile error
- [ ] The same as static
> Use a chunk of thousands of iterations, or static, for cheap uniform iterations.
:::

:::quiz multi
Which loops benefit from `dynamic` or `guided` rather than `static`?
- [x] A loop over particles, where each particle's cost depends on how many neighbours it has
- [ ] A vector addition `c[i] = a[i] + b[i]`
- [x] A loop over pixels of a fractal, where each pixel needs a different number of iterations
- [x] A loop over the rows of a sparse matrix with very different row lengths
> The vector addition is uniform and memory-bound; static is best (and keeps first-touch placement).
:::

## Review quiz

:::quiz single
What is the default schedule of `#pragma omp for` without a schedule clause in GCC?
- [x] static
- [ ] dynamic, 1
- [ ] guided
- [ ] runtime
> The default is implementation-defined; GCC (and most compilers) use static. `schedule(runtime)` with no OMP_SCHEDULE set is different: GCC then uses dynamic, 1.
:::

:::quiz single
In `#pragma omp parallel for collapse(2)` over `for (i = 0; i < 4; i++) for (j = 0; j < 250; j++)`, how many iterations are scheduled?
- [ ] 4
- [ ] 250
- [x] 1000
- [ ] 254
> The two loops are combined into one iteration space of 4 × 250.
:::

:::quiz multi
Which work-sharing constructs have an implicit barrier at their end (when `nowait` is not given)?
- [x] `for`
- [x] `sections`
- [x] `single`
- [ ] `masked`
> `masked` isn't a work-sharing construct and has no barrier.
:::

:::quiz single
A loop uses `schedule(guided, 4)` with 1000 iterations and 4 threads. Which describes the chunks?
- [ ] All chunks have 4 iterations
- [x] The first chunks are large (about remaining/threads, e.g. 250), later ones shrink, but never below 4 (except the last)
- [ ] Chunks grow from 4 up to 250
- [ ] Each thread gets exactly 250 iterations
> Guided starts with large chunks to reduce overhead and ends with small ones to balance the tail.
:::

:::quiz multi
Which statements about the `ordered` construct are true?
- [x] Ordered regions of a loop execute in the sequential order of the iterations
- [x] The loop needs the `ordered` clause
- [ ] Code outside the ordered region also runs in order
- [x] If most of each iteration is inside the ordered region, the loop is effectively serial
> Only the ordered region is serialised, in iteration order; the rest of each iteration still runs in parallel.
:::

:::quiz single
Why does `#pragma omp parallel for` on a loop that calls `rand()` give a correct but slow program, while a loop that writes `a[i] = i` scales?
- [x] `rand()` hides shared state protected by a lock, serialising the threads; `a[i] = i` writes a different element in every iteration
- [ ] `rand()` is not allowed in parallel loops
- [ ] The second loop is vectorised and the first is not
- [ ] Parallel loops can't call functions
> Hidden shared state in library calls is a common source of poor scaling (Module 5's project).
:::

## Challenge questions

1. **Triangular matrix–vector product.** `for (i = 0; i < n; i++) { y[i] = 0; for (j = 0; j <= i; j++) y[i] += L[i][j] * x[j]; }` with n = 10 000 and 8 threads. Compare static, static with chunk 16, dynamic with chunk 16 and guided, and predict the efficiency of plain static.

:::answer Answer
Row i costs i + 1 multiply-adds, so the cost grows linearly. With plain static, thread k gets rows from kn/8 to (k+1)n/8; its work is proportional to ((k+1)² − k²)/64 = (2k+1)/64 of the total. The last thread does 15/64 ≈ 23% of the total instead of 12.5%: the loop takes 15/8 ≈ 1.9 times the ideal time, an efficiency of about 53%. `static, 16` deals row blocks round-robin, so every thread gets rows spread over the whole range: near-perfect balance with no run-time overhead, and rows remain on fixed threads (good if `L` was first-touched the same way). `dynamic, 16` balances well too, with ≈ 625 chunk grabs (negligible here, each chunk is thousands of multiply-adds). `guided` starts with big chunks of early cheap rows and small ones at the end: also good. Best: `static, 16` (or a small chunk), or simply `dynamic` with a chunk of 16–64.
:::

2. **A nowait bug.** Explain what can go wrong: `#pragma omp parallel { #pragma omp for nowait for (i…) a[i] = f(i); #pragma omp single printf("%f\n", a[n-1]); }`

:::answer Answer
`nowait` lets threads leave the loop as soon as their own iterations are done. The thread that executes the `single` block is whichever arrives first, and it reads `a[n-1]`, which belongs to the last thread's block; that thread may still be computing it. The print can show a stale value (and it's a data race). Fix: remove `nowait` (the loop's barrier guarantees all of `a` is written), or put an explicit `#pragma omp barrier` before the single construct.
:::

3. **Two schedules, one array.** A code initialises `x` with `#pragma omp parallel for schedule(dynamic)` and then runs 1000 time steps of `#pragma omp parallel for schedule(static)` over `x` on a 2-socket node. Why might it be slow, and how should it be fixed?

:::answer Answer
Memory pages are placed on the NUMA node of the thread that first touches them. With a dynamic schedule for the initialisation, pages end up on unpredictable sockets: roughly half of each thread's static block during the time steps is on the other socket, so half of the memory traffic crosses the inter-socket link, which has lower bandwidth and higher latency. Fix: initialise with the **same static schedule** as the compute loops (and the same thread count and binding), so each thread first-touches exactly the pages it later uses (Module 9).
:::

## Plan your project: Mandelbrot load balancing

The Mandelbrot set is the classic irregular workload: computing a pixel takes anything from one iteration (far outside the set) to the maximum (inside the set). Render a 640 × 400 image of the upper part of the set, with the rows of the image as the parallel loop, and compare six schedules: `static`, `static,1`, `static,50`, `dynamic,1`, `dynamic,20` and `guided`.

For each schedule, report:

- the time (best of 2);
- the **work done by each thread**, measured as the number of Mandelbrot iterations it computed (a deterministic measure of load that doesn't depend on timing noise);
- the **imbalance** max/mean − 1 of those work counts.

Finally, print the total number of iterations (identical for all schedules, a correctness check) and a small ASCII picture.

**Design decisions**

- Use `schedule(runtime)` in the loop and set the schedule with `omp_set_schedule(kind, chunk)` from `main`, so one loop serves all six experiments.
- Count each thread's work in a private variable and store it in `work[thread]` once at the end (no shared updates in the loop).
- Choose the window so that the costly region (the set itself) is not symmetric between the top and bottom halves of the rows; otherwise a 2-thread static schedule would be balanced by coincidence.
- Predict before running: which schedules will be balanced, and how much faster than static will they be?

**Milestones**: (1) serial renderer and the total iteration count; (2) parallel with `schedule(runtime)`; (3) per-thread work and imbalance; (4) the comparison table; (5) interpretation.

**Extensions**: plot time against chunk size for dynamic (1, 4, 16, 64, 256 rows); parallelise over pixels with `collapse(2)` and compare; use `schedule(nonmonotonic: dynamic)`; render a deep zoom where imbalance is far more extreme; write the image as a PGM file.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <string.h>
#include <omp.h>

#define W 640
#define H 400
#define MAXIT 500
static unsigned short img[H][W];

/* iterations of z -> z^2 + c before |z| > 2 (or MAXIT): the cost of one pixel */
static int mandel(double cr, double ci) {
    double zr = 0, zi = 0;
    int k = 0;
    while (k < MAXIT && zr * zr + zi * zi <= 4.0) {
        double t = zr * zr - zi * zi + cr;
        zi = 2 * zr * zi + ci;
        zr = t;
        k++;
    }
    return k;
}

/* compute the image with the schedule set by omp_set_schedule; record the work of every thread */
static double render(int threads, long work[]) {
    memset(work, 0, 16 * sizeof(long));
    double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        long my = 0;
        #pragma omp for schedule(runtime)
        for (int y = 0; y < H; y++) {
            double ci = 1.25 - 1.8 * y / H;          /* the upper part of the set: rows differ in cost */
            for (int x = 0; x < W; x++) {
                int k = mandel(-2.2 + 2.9 * x / W, ci);
                img[y][x] = (unsigned short)k;
                my += k;                          /* iterations = work done by this thread */
            }
        }
        work[omp_get_thread_num()] = my;          /* each thread writes its own element */
    }
    return omp_get_wtime() - t0;
}

int main(void) {
    const int T = omp_get_num_procs() < 4 ? omp_get_num_procs() : 4;
    struct { const char *name; omp_sched_t kind; int chunk; } s[] = {
        {"static", omp_sched_static, 0}, {"static,1", omp_sched_static, 1},
        {"static,50", omp_sched_static, 50}, {"dynamic,1", omp_sched_dynamic, 1},
        {"dynamic,20", omp_sched_dynamic, 20}, {"guided", omp_sched_guided, 0},
    };
    long work[16];
    printf("%d threads\n%-11s %9s  %-40s %10s\n", T, "schedule", "time (s)", "work per thread (millions of iterations)", "imbalance");
    for (int i = 0; i < 6; i++) {
        omp_set_schedule(s[i].kind, s[i].chunk);
        double best = 1e30;
        for (int r = 0; r < 2; r++) { double t = render(T, work); if (t < best) best = t; }   /* best of 2 */
        long total = 0, mx = 0;
        char buf[64] = "";
        for (int t = 0; t < T; t++) {
            total += work[t]; if (work[t] > mx) mx = work[t];
            char w[16]; snprintf(w, sizeof w, "%7.1f", work[t] / 1e6); strcat(buf, w);
        }
        printf("%-11s %9.3f  %-40s %9.0f%%\n", s[i].name, best, buf, 100.0 * (mx / ((double)total / T) - 1));
    }
    long total = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) total += img[y][x];
    printf("\ntotal iterations %ld (the same for every schedule)\n\n", total);
    for (int y = 0; y < H; y += 32) {                  /* a small picture: one character per 16 x 32 pixels */
        for (int x = 0; x < W; x += 16) putchar(img[y][x] == MAXIT ? '#' : img[y][x] > 20 ? '+' : '.');
        putchar('\n');
    }
    return 0;
}
```
- **L5–L8** Image size, iteration cap, and the image array (each pixel stores its iteration count).
- **L11–L21** The Mandelbrot iteration for one point c = cr + i·ci: iterate z ← z² + c until |z| > 2 or the cap is reached; the count is the pixel's cost and its value.
- **L24–L42** `render`: reset the work counters; one parallel region; `long my` (L29) is private; the rows are shared out with `schedule(runtime)` (L30), i.e. whatever `omp_set_schedule` selected. Each row maps to an imaginary coordinate (L32; the window 1.25 to −0.55 covers the upper part of the set, so the cost is distributed asymmetrically over the rows), each pixel to a real coordinate (L34). The thread adds the cost of each pixel to its private counter (L36) and stores the total in its own element of `work` after the loop (L39).
- **L45–L50** The thread count (the cores available, at most 4, L45) and the six schedules to compare, as `omp_sched_t` kinds and chunk sizes (0 means the default chunk).
- **L53–L64** For each schedule: set it, render twice and keep the faster time, then compute the total and maximum work and print the per-thread work and the imbalance max/mean − 1.
- **L65–L67** The total iterations over the image: the same for every schedule, since every schedule computes the same pixels.
- **L68–L71** A small picture of the image: `#` for points that reached the cap (inside the set), `+` for slow escapes, `.` for fast ones.

Output on the course's runner:

```text
2 threads
schedule     time (s)  work per thread (millions of iterations)  imbalance
static          0.155      7.1   29.2                                  61%
static,1        0.102     18.1   18.2                                   0%
static,50       0.109     16.6   19.7                                   8%
dynamic,1       0.103     15.1   21.2                                  17%
dynamic,20      0.216     21.9   14.4                                  21%
guided          0.208     18.7   17.6                                   3%

total iterations 36294051 (the same for every schedule)

........................................
........................................
........................................
............................##+.........
.......................+.+..##..........
.......................+###########+....
.............+........#############+....
..............+###+..###############....
..............######+###############....
............#+######+##############+....
..............+####+.###############....
................+....###############+...
.......................############.....
```

**The static schedules are deterministic**, so their work columns are exact and identical on any machine. Plain `static` gives thread 0 the top half of the rows, which is mostly outside the set (7.1 M iterations), and thread 1 the bottom half, which contains most of the set (29.2 M): an imbalance of 61%. The loop then lasts as long as thread 1 needs for 29.2 M iterations, while thread 0 idles most of the time. `static,1` deals rows alternately, and since neighbouring rows cost nearly the same, both threads get 18.1 M: perfect balance with no run-time cost. `static,50` deals blocks of 50 rows: 8% imbalance, because 400 rows make only 8 blocks.

**The dynamic schedules adapt to speed, not to work**: a thread that runs faster takes more chunks. On this shared, CPU-limited runner the two threads did not run at the same speed, so `dynamic,1` gave one thread 21.2 M iterations and the other 15.1 M, and that was the *right* decision: both finished at about the same time. Their timings (0.10–0.22 s) are dominated by the runner's noise; on a dedicated 2-core machine the same program gives:

```text
static          0.086      7.1   29.2                                  61%
static,1        0.055     18.1   18.2                                   0%
static,50       0.058     16.6   19.7                                   8%
dynamic,1       0.053     19.2   17.1                                   6%
dynamic,20      0.055     19.6   16.7                                   8%
guided          0.052     18.3   18.0                                   1%
```

Every balanced schedule is about 1.6 times faster than plain `static`, exactly what the imbalance predicts: static's time is set by thread 1's 29.2 M iterations, the others by about 18.2 M (29.2 / 18.2 = 1.6).

**Lessons**: measure the load (here, iterations per thread) as well as the time; it reveals the cause and is immune to timing noise. For loops whose cost varies smoothly, a cyclic static schedule (`static,1` or a small chunk) is as good as dynamic and costs nothing at run time; for unpredictable costs, use `dynamic` or `guided` with a chunk large enough to amortise the scheduling.
:::
