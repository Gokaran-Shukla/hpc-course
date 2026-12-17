---
title: "OpenMP III: Synchronisation, Reductions and the Memory Model"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 12 h
summary: Coordinating threads correctly and cheaply. Barriers and where they are allowed; critical sections, named critical sections and hints; every form of atomic (read, write, update, capture, compare) and the memory-order clauses; OpenMP locks and nested locks, lock arrays; reductions in depth - operators and identities, array and array-section reductions, how reductions are implemented, floating-point reproducibility, user-defined reductions (declare reduction) such as MINLOC, and scans with reduction(inscan); the OpenMP memory model, flush and the implicit flush points; cancellation. Project - six ways to compute a histogram in parallel, from critical sections to array reductions, compared for speed and correctness.
---

Threads that share data must sometimes coordinate: wait for each other, take turns updating something, or combine their partial results. OpenMP provides a construct for each situation. They differ enormously in cost: the same histogram can be computed in half a millisecond or a tenth of a second depending on which one you choose. This module covers them all, then the memory model that defines what "visible to another thread" means, and the reduction, the most important pattern of all.

## 7.1 Barriers

`#pragma omp barrier` makes every thread of the team wait until all of them have arrived. Every thread is then guaranteed to see the memory writes the others made before the barrier.

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int a[4] = {0}, out[4];
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num();
        a[id] = (id + 1) * 10;              /* phase 1: every thread publishes a value */
        #pragma omp barrier                 /* nobody reads before everyone has written */
        out[id] = a[(id + 1) % 4];          /* phase 2: read a neighbour's value */
    }
    for (int i = 0; i < 4; i++) printf("thread %d read %d\n", i, out[i]);
    return 0;
}
```

Implicit barriers exist at the end of `parallel`, `for`, `sections` and `single` (unless `nowait`). Rules:

- **Every thread of the team must reach the same barrier**, or none. A barrier inside `if (id == 0)`, or inside a work-shared loop iteration, is invalid and typically deadlocks.
- A barrier costs roughly 0.1–1 µs for a few threads and several µs on a large node. In a loop of millions of short steps, barriers add up; remove those that aren't needed.

:::exercise Two phases need a barrier
Each of 4 threads does some work of different length (`slow_work`), publishes a value in `a[id]`, then reads its neighbour's value. The starter reads too early: the slower neighbours haven't written yet. Add the missing synchronisation.
```c starter
#include <omp.h>
#include <unistd.h>
static void slow_work(int id) { usleep(20000 * id); }    /* thread id needs 20·id ms */

void rotate(int out[4]) {
    int a[4] = {0, 0, 0, 0};
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num();
        slow_work(id);
        a[id] = (id + 1) * 10;
        out[id] = a[(id + 1) % 4];
    }
}
```
```c solution
#include <omp.h>
#include <unistd.h>
static void slow_work(int id) { usleep(20000 * id); }    /* thread id needs 20·id ms */

void rotate(int out[4]) {
    int a[4] = {0, 0, 0, 0};
    #pragma omp parallel num_threads(4)
    {
        int id = omp_get_thread_num();
        slow_work(id);
        a[id] = (id + 1) * 10;              /* phase 1: publish */
        #pragma omp barrier                 /* wait until every thread has published */
        out[id] = a[(id + 1) % 4];          /* phase 2: now a[] is complete */
    }
}
```
```c tests
int main(void) {
    omp_set_dynamic(0);
    int out[4];
    rotate(out);
    CHECK_INT(out[0], 20);
    CHECK_INT(out[1], 30);
    CHECK_INT(out[2], 40);
    CHECK_INT(out[3], 10);
    return CM_DONE();
}
```
- **L11** Each thread writes its own element: no conflict among the writes.
- **L12** The barrier separates the phases: a thread passes it only when all four have written their element, and the barrier also makes those writes visible. In the starter, thread 0 read `a[1]` right away, while thread 1 was still in its 20 ms of work: it read 0. (Formally, reading an element another thread may be writing is a data race, whatever value comes out.)
- **L13** Reading a neighbour's element is now safe.
:::

## 7.2 Critical sections

`#pragma omp critical` makes a block **mutually exclusive**: at most one thread executes it at a time.

```c
#include <stdio.h>
#include <math.h>

int main(void) {
    double best = -1;
    int best_i = -1;
    #pragma omp parallel for
    for (int i = 0; i < 100000; i++) {
        double v = sin(i * 0.001) * cos(i * 0.0007);
        if (v > best) {                       /* cheap test first (may read a stale best) */
            #pragma omp critical
            if (v > best) { best = v; best_i = i; }   /* re-check inside: update both together */
        }
    }
    printf("maximum %.6f at i = %d\n", best, best_i);
    return 0;
}
```

Things to know:

- All **unnamed** critical sections in the program share **one** lock. Give unrelated sections different names, `#pragma omp critical(io)` and `#pragma omp critical(update)`, so they don't block each other.
- A critical section can protect any code (several variables, a function call, I/O), which `atomic` cannot.
- It is expensive under contention: each entry is a lock acquisition (~50–200 ns contended). A critical section executed in every iteration of a hot loop serialises the loop.
- The pre-check outside the critical section above reads `best` without synchronisation; strictly that's a data race, which is why many codes use a reduction (section 7.5) or an atomic read instead. The pattern "test outside, re-test inside" is common but must be used knowingly.
- OpenMP 5.0 adds `hint(omp_sync_hint_contended / uncontended / speculative / nonspeculative)` to guide the implementation.

## 7.3 Atomic operations

`#pragma omp atomic` makes a single update of a single memory location indivisible, usually with one hardware instruction. Forms:

| Form | Statement shapes |
|---|---|
| `atomic update` (the default) | `x++`, `x--`, `++x`, `--x`, `x op= expr`, `x = x op expr` (op: `+ * - / & ^ \| << >>`) |
| `atomic read` | `v = x;` |
| `atomic write` | `x = expr;` |
| `atomic capture` | `v = x++;`, `v = ++x;`, `v = x op= expr;`, or a block `{ v = x; x op= expr; }` |
| `atomic compare` (5.1) | `x = expr < x ? expr : x;` (atomic min/max), `if (x == e) { x = d; }` (compare-and-swap) |

Only the update of `x` is atomic; `expr` is evaluated beforehand, non-atomically, and must not reference `x`. Atomic is far cheaper than critical (one instruction versus a lock), but still forces the cache line to move between cores: thousands of threads hammering one counter remain slow.

`atomic capture` is the tool for handing out unique numbers (tickets, slots in an output array):

```c
#include <stdio.h>

int main(void) {
    int next = 0, slot[8];
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < 8; i++) {
        int mine;
        #pragma omp atomic capture
        mine = next++;                      /* read the old value and increment, as one step */
        slot[mine] = i;                     /* every iteration gets a different slot */
    }
    int sum = 0;
    for (int k = 0; k < 8; k++) sum += slot[k];
    printf("slots filled: %d, sum of iterations stored: %d (expected 28)\n", next, sum);
    return 0;
}
```

**Memory order.** Since OpenMP 5.0, an atomic construct accepts a memory-order clause, `seq_cst`, `acq_rel`, `release`, `acquire` or `relaxed`, with the same meaning as in C11 (Module 3). The default is `relaxed` (unless changed with `#pragma omp requires atomic_default_mem_order(...)`): it makes the operation atomic but doesn't order other memory accesses. To publish data through a flag, write the flag with `atomic write release` (or `seq_cst`) and read it with `atomic read acquire`.

:::quiz multi
Which statements can follow `#pragma omp atomic` (the update form)?
- [x] `count += 2;`
- [x] `x = x * factor;`
- [ ] `x = y + z;`
- [ ] `x = 2 * x + 1;`
- [x] `hist[k]++;`
> The update form accepts `x++`, `x--`, `x op= expr`, `x = x op expr` and `x = expr op x`, where `expr` does not reference `x`. `x = y + z` has the shape of an atomic **write**; `x = 2 * x + 1` is not a single operation on `x`.
:::

:::quiz single
When should you use `critical` instead of `atomic`?
- [ ] Whenever possible, because it is faster
- [x] When the protected operation involves several statements or variables that must change together
- [ ] For a single `counter++`
- [ ] Never: they are equivalent
> `atomic` only protects one update of one location; anything more needs `critical` or a lock.
:::

:::exercise Unique tickets with atomic capture
Every iteration of the loop must get a distinct ticket number in `0 … n-1` and store it in `ticket[i]`. The starter increments atomically, but reads the counter in a separate step, so two iterations can get the same ticket. Use an atomic capture.
```c starter
void take_tickets(int n, int *ticket) {
    int next = 0;
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < n; i++) {
        int mine;
        #pragma omp atomic
        next++;
        mine = next - 1;
        ticket[i] = mine;
    }
}
```
```c solution
void take_tickets(int n, int *ticket) {
    int next = 0;
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < n; i++) {
        int mine;
        #pragma omp atomic capture
        mine = next++;              /* the value before the increment, taken in the same atomic step */
        ticket[i] = mine;
    }
}
```
```c tests
#include <stdlib.h>
int main(void) {
    int n = 400000;
    int *t = malloc(n * sizeof(int)), *seen = calloc(n, sizeof(int));
    take_tickets(n, t);
    int ok = 1;
    for (int i = 0; i < n; i++) {
        if (t[i] < 0 || t[i] >= n || seen[t[i]]) { ok = 0; break; }
        seen[t[i]] = 1;
    }
    CHECK(ok);                       /* every ticket 0..n-1 handed out exactly once */
    free(t); free(seen);
    return CM_DONE();
}
```
- **L6–L7** `atomic capture` with `mine = next++` reads the old value of `next` and increments it as **one** indivisible operation (on x86 a single `lock xadd`), so no two iterations can obtain the same old value. In the starter, between one thread's atomic increment and its separate read of `next`, another thread could increment too; both then computed the same `next - 1`, and some ticket was never handed out. The test checks that the tickets are exactly a permutation of 0 … n−1.
:::

## 7.4 Locks

For mutual exclusion that critical sections can't express, such as one lock per element of a data structure, OpenMP has locks:

| Routine | Purpose |
|---|---|
| `omp_init_lock(&l)` / `omp_destroy_lock(&l)` | create / destroy an `omp_lock_t` |
| `omp_set_lock(&l)` | acquire (wait until available) |
| `omp_unset_lock(&l)` | release |
| `omp_test_lock(&l)` | try to acquire without waiting; returns nonzero on success |
| `omp_init_nest_lock` etc. | **nested** locks (`omp_nest_lock_t`), which the owning thread may acquire repeatedly |
| `omp_init_lock_with_hint(&l, hint)` | with a contention hint (5.0) |

A **lock array** protects many independent items with fine granularity: one lock per bucket of a hash table, per cell of a particle grid, per bin of a histogram. Threads updating different items don't wait for each other. Locks are slower than atomics for a single counter, and as for any locks, acquire multiple locks in a fixed order (Module 3).

```c
#include <stdio.h>
#include <omp.h>

typedef struct { double sum; long count; omp_lock_t lock; } Bucket;

int main(void) {
    Bucket b[8];
    for (int k = 0; k < 8; k++) { b[k].sum = 0; b[k].count = 0; omp_init_lock(&b[k].lock); }
    #pragma omp parallel for
    for (int i = 0; i < 80000; i++) {
        int k = i % 8;
        omp_set_lock(&b[k].lock);          /* the two fields must change together */
        b[k].sum += i;
        b[k].count++;
        omp_unset_lock(&b[k].lock);
    }
    for (int k = 0; k < 8; k++) {
        printf("bucket %d: count %ld, mean %.1f\n", k, b[k].count, b[k].sum / b[k].count);
        omp_destroy_lock(&b[k].lock);
    }
    return 0;
}
```

## 7.5 Reductions in depth

A **reduction** combines values from all iterations with an associative operator, like a sum. `reduction(op: list)` gives every thread a **private copy** of each listed variable, initialised to the operator's **identity**; each thread accumulates into its copy without any synchronisation; at the end, the copies are combined with the original value:

| Operator | Identity | Notes |
|---|---|---|
| `+` | 0 | `-` is also accepted (deprecated in 5.2; it behaves like `+`) |
| `*` | 1 | |
| `&`, `\|`, `^` | ~0, 0, 0 | bitwise |
| `&&`, `\|\|` | 1, 0 | logical |
| `max`, `min` | smallest / largest representable value | since OpenMP 3.1 |

Reductions work on `parallel`, `for`, `sections`, `simd`, `taskloop`, `teams` and more. You can reduce several variables, with different operators: `reduction(+:sum) reduction(max:peak)`.

**Arrays.** Arrays and array sections can be reduced element-wise (OpenMP 4.5): `reduction(+:hist[:nbins])` gives each thread a private histogram, initialised to zeros, and adds them up at the end. Watch the memory: each thread allocates a private copy of the section (on its stack for fixed-size arrays; large ones need `OMP_STACKSIZE` or a heap-allocated approach).

**How it's implemented.** Typically: each thread computes its partial result; at the end, the partial results are combined, either one after another (under a lock or with atomics) or along a tree (log₂ T steps). The combination order is not specified, which leads to the most important caveat:

**Floating-point reductions are not reproducible bit for bit.** `(a + b) + c` and `a + (b + c)` can round differently. A parallel sum gives slightly different results with different thread counts, and possibly from run to run with dynamic schedules or tree combinations. The differences are at the level of rounding errors (relative 10⁻¹⁶ times the condition of the sum), but they break bitwise comparisons in regression tests. Remedies when reproducibility matters: fix the thread count and use static schedules (most implementations then combine in a deterministic order); compute per-thread partial results into an array and sum it in a fixed order; or use compensated (Kahan) or exact summation.

```c perf
#include <stdio.h>
#include <omp.h>

int main(void) {
    const int n = 10000000;
    for (int t = 1; t <= 4; t++) {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) num_threads(t)
        for (int i = 1; i <= n; i++) s += 1.0 / ((double)i * i);   /* sum of 1/i^2 = pi^2/6 */
        printf("%d thread(s): %.17f\n", t, s);
    }
    return 0;
}
```

The sums differ in the last two or three digits: each thread count adds the terms in a different grouping.

:::quiz single
What is the initial value of each thread's private copy in `reduction(max: m)` for an `int m`?
- [ ] 0
- [ ] The value of `m` before the loop
- [x] `INT_MIN`, the smallest representable int
- [ ] Undefined
> The identity of max is the smallest value, so it never wins against real data. The original value of `m` is combined with the private copies at the end.
:::

:::quiz multi
Which statements about `reduction(+: sum)` on a `double` are true?
- [x] Each thread accumulates into a private copy that starts at 0.0
- [x] The original value of `sum` before the loop is included in the final result
- [ ] The result is bit-identical for any number of threads
- [x] No atomic operation or lock is used inside the loop body
> Only the final combination of the partial results needs synchronisation.
:::

:::exercise An array reduction
`histogram` counts how many of the values `x[0..n-1]` (each in 0 … 15) fall into each bin. The starter gives each thread an uninitialised private histogram and throws it away. Use an array-section reduction so that the threads' histograms are summed into `h`.
```c starter
#define NB 16
void histogram(const int *x, long n, long hist[NB]) {
    long h[NB] = {0};
    #pragma omp parallel for private(h) num_threads(4)
    for (long i = 0; i < n; i++) h[x[i]]++;
    for (int b = 0; b < NB; b++) hist[b] = h[b];
}
```
```c solution
#define NB 16
void histogram(const int *x, long n, long hist[NB]) {
    long h[NB] = {0};
    #pragma omp parallel for reduction(+:h[:NB]) num_threads(4)
    for (long i = 0; i < n; i++) h[x[i]]++;       /* each thread counts into its own zeroed copy */
    for (int b = 0; b < NB; b++) hist[b] = h[b];  /* after the loop: the sum of all copies */
}
```
```c tests
int main(void) {
    enum { N = 100000 };
    static int x[N];
    long expect[NB] = {0}, got[NB];
    for (long i = 0; i < N; i++) { x[i] = (int)((i * 7 + i / 3) % NB); expect[x[i]]++; }
    histogram(x, N, got);
    for (int b = 0; b < NB; b++) CHECK_INT(got[b], expect[b]);
    return CM_DONE();
}
```
- **L4** `reduction(+:h[:NB])` reduces the array section `h[0]` … `h[NB-1]` element by element: each thread gets a private array of 16 counters initialised to 0 (the identity of +), counts into it without any synchronisation, and at the end of the loop all private arrays are added into the original `h`. With `private(h)` each thread's copy was uninitialised and discarded: the original stayed all zeros.
- **L5** The loop body is unchanged and race-free, since `h` inside the loop refers to the thread's private copy.
- **L6** After the loop, `h` holds the combined histogram.
:::

### User-defined reductions

For types or operations that the built-in operators don't cover, **`declare reduction`** defines your own: a name, the types it applies to, a **combiner** (how to merge `omp_in` into `omp_out`) and an **initializer** (the identity for each private copy, `omp_priv`, possibly computed from the original, `omp_orig`):

```c
#include <stdio.h>
#include <math.h>

typedef struct { double val; int idx; } MaxLoc;

#pragma omp declare reduction(maxloc : MaxLoc : \
        omp_out = (omp_in.val > omp_out.val || (omp_in.val == omp_out.val && omp_in.idx < omp_out.idx)) \
                  ? omp_in : omp_out) \
        initializer(omp_priv = (MaxLoc){-INFINITY, -1})

int main(void) {
    MaxLoc best = {-INFINITY, -1};
    #pragma omp parallel for reduction(maxloc:best)
    for (int i = 0; i < 1000000; i++) {
        double v = sin(i * 1e-4) * exp(-i * 1e-6);
        if (v > best.val) { best.val = v; best.idx = i; }
    }
    printf("max %.9f at i = %d\n", best.val, best.idx);
    return 0;
}
```

The tie-break on the index makes the result independent of how the work was divided. Other typical user-defined reductions: complex numbers in C++ (`std::complex` has `+`), vectors and matrices, merging sorted lists, compensated sums (Kahan pairs), statistics (count, mean and variance in one pass, using Welford's or Chan's update).

:::exercise MINLOC with a user-defined reduction
`find_min` must return the minimum value of `x[0..n-1]` and the smallest index where it occurs, using the user-defined reduction `minloc`. The starter's reduction has the wrong identity: every private copy starts at value 0, so for positive data the result is wrong. Fix the initializer.
```c starter
typedef struct { double val; int idx; } MinLoc;
#pragma omp declare reduction(minloc : MinLoc : \
        omp_out = (omp_in.val < omp_out.val || (omp_in.val == omp_out.val && omp_in.idx < omp_out.idx)) \
                  ? omp_in : omp_out) \
        initializer(omp_priv = (MinLoc){0.0, -1})

MinLoc find_min(const double *x, int n) {
    MinLoc best = {1e300, -1};
    #pragma omp parallel for reduction(minloc:best) num_threads(4)
    for (int i = 0; i < n; i++)
        if (x[i] < best.val) { best.val = x[i]; best.idx = i; }
    return best;
}
```
```c solution
typedef struct { double val; int idx; } MinLoc;
#pragma omp declare reduction(minloc : MinLoc : \
        omp_out = (omp_in.val < omp_out.val || (omp_in.val == omp_out.val && omp_in.idx < omp_out.idx)) \
                  ? omp_in : omp_out) \
        initializer(omp_priv = (MinLoc){1e300, -1})

MinLoc find_min(const double *x, int n) {
    MinLoc best = {1e300, -1};                 /* the identity: larger than any value */
    #pragma omp parallel for reduction(minloc:best) num_threads(4)
    for (int i = 0; i < n; i++)
        if (x[i] < best.val) { best.val = x[i]; best.idx = i; }   /* first occurrence in this thread's part */
    return best;
}
```
```c tests
int main(void) {
    double x[1000];
    for (int i = 0; i < 1000; i++) x[i] = 5.0 + ((i * 37) % 101);
    x[613] = 2.5; x[900] = 2.5;                     /* the minimum occurs twice */
    MinLoc m = find_min(x, 1000);
    CHECK_DBL(m.val, 2.5, 0);
    CHECK_INT(m.idx, 613);
    double y[3] = {-1.0, -7.0, -7.0};
    m = find_min(y, 3);
    CHECK_DBL(m.val, -7.0, 0);
    CHECK_INT(m.idx, 1);
    return CM_DONE();
}
```
- **L2–L4** The combiner keeps the smaller value, and on equal values the smaller index, so the result doesn't depend on which thread found which candidate.
- **L5** The initializer must be the **identity** of the operation: a value that loses against every real value. For a minimum, that's a huge value (or `INFINITY`). The starter's 0.0 beat every positive element, so the reported minimum was 0 at index −1.
- **L8** The original variable also starts at the identity; it takes part in the final combination.
- **L9–L11** Each thread scans its block, keeping the first occurrence of its smallest value; the reduction then merges the four candidates.
:::

### Scans (prefix sums)

OpenMP 5.0 added parallel **scans**: `reduction(inscan, op: x)` on a loop, plus a `scan` directive that splits each iteration into an input phase and a scan phase. With `inclusive(x)`, the scan phase sees the reduction of all iterations up to and including the current one; with `exclusive(x)`, up to the previous one:

```c
#include <stdio.h>

int main(void) {
    enum { N = 16 };
    int a[N], prefix[N], s = 0;
    for (int i = 0; i < N; i++) a[i] = i + 1;
    #pragma omp parallel for reduction(inscan, +:s) num_threads(4)
    for (int i = 0; i < N; i++) {
        s += a[i];                         /* input phase: contribute a[i] */
        #pragma omp scan inclusive(s)
        prefix[i] = s;                     /* scan phase: s is the sum of a[0..i] */
    }
    for (int i = 0; i < N; i++) printf("%d ", prefix[i]);
    printf("\n");
    return 0;
}
```

The implementation uses the classic two-pass algorithm: each thread sums its block, the block totals are scanned, and each thread rescans its block with its offset (work ≈ 2n, span ≈ n/T + T). Prefix sums are building blocks for stream compaction, radix sort and load balancing (Module 28).

## 7.6 The OpenMP memory model and flush

OpenMP uses a **relaxed-consistency** model: each thread may keep a **temporary view** of memory (registers, store buffers, compiler-held values), which is made consistent with memory only at **flush** operations. A flush of thread A followed by a flush of thread B (in that order) guarantees that B sees A's writes from before A's flush. Since OpenMP 5.0 flushes have release/acquire semantics like C11 atomics.

You rarely write `#pragma omp flush` yourself, because the constructs imply it. **Implicit flushes** happen:

- at every barrier (explicit or implicit), and at entry to and exit from `parallel` regions;
- at entry to and exit from `critical` and `ordered` regions;
- in `omp_set_lock`, `omp_unset_lock`, and a successful `omp_test_lock`;
- at `taskwait`, `taskgroup` ends, and task scheduling points (Module 8);
- in atomic operations with a release, acquire, acq_rel or seq_cst memory order.

There is **no** implied flush at the entry to work-sharing constructs, at `masked`/`master`, or at the end of a work-sharing construct with `nowait`. A `relaxed` atomic does not flush other variables.

The correct way to signal from one thread to another with a flag in OpenMP 5:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int data = 0, flag = 0;
    #pragma omp parallel num_threads(2)
    {
        if (omp_get_thread_num() == 0) {
            data = 42;
            #pragma omp atomic write release           /* publishes data along with the flag */
            flag = 1;
        } else {
            int f = 0;
            while (!f) {
                #pragma omp atomic read acquire        /* when it sees 1, it also sees data */
                f = flag;
            }
            printf("consumer read data = %d\n", data);
        }
    }
    return 0;
}
```

In older code you will see `#pragma omp flush` around plain reads and writes of the flag. That pattern is fragile (the flag accesses themselves race); prefer atomics with memory orders, or higher-level constructs (barriers, tasks with dependences).

:::quiz multi
At which points does OpenMP guarantee an implicit flush?
- [x] At an explicit `#pragma omp barrier`
- [x] At entry to and exit from a `critical` region
- [ ] At the end of an `omp for` loop with `nowait`
- [ ] At entry to a `masked` region
- [x] In `omp_set_lock` and `omp_unset_lock`
> Constructs without synchronisation (nowait loops, masked) imply no flush.
:::

## 7.7 Cancellation

A parallel search can stop early once a result is found. OpenMP 4.0 added **cancellation**: `#pragma omp cancel for` (or `parallel`, `sections`, `taskgroup`) requests cancellation of the innermost construct of that type; other threads notice it at **cancellation points**, `#pragma omp cancellation point for`, and at barriers, and skip the rest of their work.

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int found = -1;
    #pragma omp parallel
    {
        #pragma omp for                               /* a separate for: cancel needs its barrier */
        for (int i = 0; i < 100000000; i++) {
            if ((long)i * i % 1000003 == 999999) {    /* the "target" */
                #pragma omp critical
                if (found < 0 || i < found) found = i;
                #pragma omp cancel for                /* ask everyone to stop */
            }
            #pragma omp cancellation point for        /* where others check for the request */
        }
    }
    printf("found i = %d (cancellation is %s)\n", found, omp_get_cancellation() ? "on" : "off");
    return 0;
}
```

Cancellation is **disabled by default**: the program must run with `OMP_CANCELLATION=true`, otherwise `cancel` does nothing (and the loop runs to completion, still correctly). The found index may not be the smallest one in the whole range: threads stop wherever they are, so "the first match found" is not "the first match in order", unless you continue searching the lower ranges. Use cancellation for searches where any answer will do.

## 7.8 Choosing a synchronisation mechanism

| Need | Use | Cost |
|---|---|---|
| combine values from all iterations (sum, max, histogram) | `reduction` | ≈ none in the loop |
| a counter or flag updated now and then | `atomic` | one atomic instruction |
| a unique ticket / slot | `atomic capture` | one atomic instruction |
| several variables updated together, rarely | `critical` (named) | a lock |
| many independent items, each updated with several statements | lock array | a lock per update, little contention |
| phases that must not overlap | `barrier` | a team-wide synchronisation |
| a result one thread computes and all need | `single` + `copyprivate`, or a shared variable + barrier | a barrier |

The guiding principle: **synchronise as rarely as possible**. Restructure so that threads work on private data and combine once.

:::quiz single
A loop does `#pragma omp critical` around `sum += a[i]` in every iteration, for 10⁸ iterations on 16 threads. What happens?
- [ ] It's fast because critical sections are cheap
- [x] It's correct but far slower than serial: every iteration takes a contended lock, and the threads execute the loop body one at a time
- [ ] It gives a wrong result
- [ ] It deadlocks
> Use `reduction(+:sum)`.
:::

## Review quiz

:::quiz multi
Which of the following are mistakes?
- [x] `#pragma omp barrier` inside `if (omp_get_thread_num() == 0) { … }`
- [x] Using the same unnamed `critical` for two unrelated, frequently executed updates
- [ ] Using `reduction(+:x)` with `x` initialised to 5 before the loop, expecting 5 + the sum
- [x] Relying on an implicit flush at the end of a `for nowait` loop
> The third is correct usage: the original value is included in the result.
:::

:::quiz single
What does `#pragma omp atomic capture` with `v = x += 2;` do?
- [ ] Reads x into v, then adds 2 to v
- [x] Adds 2 to x and stores the new value of x in v, as one atomic operation
- [ ] Adds 2 to v
- [ ] Is not valid syntax
> The captured value is the result of the update (`v = x op= expr` captures the new value; `v = x++` captures the old one).
:::

:::quiz single
Two threads repeatedly call `omp_set_lock(&A); omp_set_lock(&B); …` and `omp_set_lock(&B); omp_set_lock(&A); …` respectively. What can happen?
- [ ] Nothing: OpenMP locks can't deadlock
- [x] A deadlock: each thread may hold one lock while waiting for the other
- [ ] The runtime reorders the calls automatically
- [ ] A compile error
> Lock-ordering rules (Module 3) apply to OpenMP locks just as to pthreads mutexes.
:::

:::quiz single
How many locks do the critical sections `#pragma omp critical(a)`, `#pragma omp critical(b)` and two unnamed `#pragma omp critical` use?
- [ ] 4
- [x] 3
- [ ] 2
- [ ] 1
> Each name has its own lock; all unnamed critical sections share one.
:::

:::quiz multi
Which loops can use `reduction`?
- [x] `for (i…) s += a[i] * b[i];` with `reduction(+:s)`
- [x] `for (i…) if (a[i] > m) m = a[i];` with `reduction(max:m)`
- [x] `for (i…) ok = ok && check(a[i]);` with `reduction(&&:ok)`
- [ ] `for (i…) a[i] = a[i-1] + b[i];` with `reduction(+:a)`
> The last is a prefix sum (a flow dependence across elements), not a reduction into one value; it needs a scan.
:::

:::quiz single
What is printed by `int s = 10; #pragma omp parallel num_threads(4) reduction(+:s) { s += 1; } printf("%d", s);`?
- [ ] 11
- [x] 14
- [ ] 50
- [ ] 4
> Each of the 4 private copies starts at 0 and becomes 1; they are added to the original 10.
:::

:::quiz single
In OpenMP 5.x, what memory ordering does `#pragma omp atomic` (with no memory-order clause) have by default?
- [ ] seq_cst
- [x] relaxed
- [ ] acquire
- [ ] release
> Since 5.0 the default is relaxed, unless `#pragma omp requires atomic_default_mem_order(...)` says otherwise. Use explicit release/acquire when the atomic publishes other data.
:::

## Challenge questions

1. **Why did the atomic histogram get slower with fewer bins?** In the project, the atomic version is slower with 4 bins than with 256. Explain.

:::answer Answer
With 4 bins all counters lie in one cache line (4 × 8 bytes), and every update by any thread needs exclusive ownership of that line, so the line ping-pongs between the cores on nearly every iteration: true contention on the same counters plus the coherence traffic. With 256 bins (2 KiB, 32 lines), consecutive updates by different threads usually hit different lines, so cores contend less often. The same applies to the per-bin locks, even more so: 4 locks means heavy contention for each lock. Privatisation (the reduction) avoids sharing entirely and is fast for both.
:::

2. **A reduction you can't write as a reduction?** A loop computes `best = fmin(best, f(x[i]))` and also needs to know *how many* iterations reached the minimum. Design a correct parallel version.

:::answer Answer
Use a user-defined reduction on a struct `{double min; long count;}`: the identity is `{+∞, 0}`; each thread updates its private struct: if `v < s.min` then `s = {v, 1}`, else if `v == s.min` then `s.count++`; the combiner merges two structs the same way: if `in.min < out.min` take `in`; if equal, add the counts; otherwise keep `out`. This is associative and commutative, so any combination order gives the same result (exactly, since only comparisons and integer additions are involved). Alternative without a user-defined reduction: two passes, first `reduction(min:best)`, then `reduction(+:count)` over `f(x[i]) == best`, at the cost of evaluating `f` twice.
:::

3. **Reproducible sum.** A climate code must produce bit-identical results whatever the thread count. Its key loop sums 10⁸ doubles with `reduction(+:s)`. Propose a design.

:::answer Answer
Make the summation order independent of the thread count: split the index range into a **fixed** number of blocks (say 1024, independent of T), compute each block's partial sum serially in index order (blocks can be processed by any thread, e.g. with a static or dynamic schedule over blocks, writing `part[b]`), then sum the 1024 partial results in a fixed order (serially, or with a fixed pairwise tree). The result depends only on the block structure, not on T or on scheduling. For extra robustness against cancellation errors, use Kahan or pairwise summation within blocks, or exact methods (superaccumulators, or integer fixed-point accumulation of scaled values) when strict reproducibility across machines is required.
:::

4. **Barrier in a loop.** `#pragma omp for` over `i`, and inside the body `if (i % 100 == 0) { #pragma omp barrier }`. Why is this wrong, and what was the programmer trying to do?

:::answer Answer
A barrier must be encountered by all threads of the team, the same number of times. Inside a work-shared loop each thread executes a different subset of iterations, so threads reach the barrier different numbers of times (or not at all): the program deadlocks or behaves unpredictably, and the OpenMP specification forbids barriers inside work-sharing regions. The programmer probably wanted synchronised stages (e.g. 100 iterations per stage). Correct structure: an outer serial loop over stages inside the parallel region, each stage a work-shared `omp for` over its iterations; the implicit barrier at the end of each `for` separates stages.
:::

## Plan your project: six ways to count

Compute the histogram of 1 Mi random bytes into **4 bins** and into **256 bins** with six methods, and compare their speed and correctness:

1. **serial**: the reference;
2. **critical**: a critical section around every update;
3. **atomic**: an atomic increment of the bin;
4. **lock per bin**: an array of 256 OpenMP locks;
5. **array reduction**: `reduction(+:h[:bins])`;
6. **private + merge**: each thread allocates its own histogram, counts, then merges it once inside a critical section.

**Design decisions**

- Generate the data once, with a fixed-seed generator, so every method sees the same input and the 256-bin result can be compared with the serial reference exactly.
- Pass the number of bins as a parameter (a power of two, so the bin is `value & (bins - 1)`), and use a table of function pointers to run all methods with one timing loop.
- Time each method as the best of 2 runs, clearing the histogram before each.
- Before running, predict the ranking and the effect of the number of bins: what changes with 4 bins for each method?

**Milestones**: (1) data generation and serial histogram; (2) the critical and atomic versions; (3) locks; (4) the reduction and the manual private histograms; (5) the timing table with correctness column; (6) explanation.

**Extensions**: 65 536 bins (the private-histogram methods now pay for allocating, zeroing and merging large arrays: when does atomic win?); a skewed distribution where most values fall into one bin; padding each bin to its own cache line for the atomic version; a `parallel for` over the merge step for large histograms.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>

#define N (1 << 20)                       /* 1 Mi values */
static unsigned char *data;               /* values whose histogram we want */

typedef void (*Method)(int bins, long *h);  /* bins: a power of two, at most 256 */

static void serial(int bins, long *h) {
    for (long i = 0; i < N; i++) h[data[i] & (bins - 1)]++;
}
static void with_critical(int bins, long *h) {
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        #pragma omp critical                      /* one lock for every update: serialised */
        h[data[i] & (bins - 1)]++;
    }
}
static void with_atomic(int bins, long *h) {
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        #pragma omp atomic                        /* a hardware atomic add on one counter */
        h[data[i] & (bins - 1)]++;
    }
}
static omp_lock_t locks[256];
static void with_locks(int bins, long *h) {
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        int b = data[i] & (bins - 1);
        omp_set_lock(&locks[b]);                  /* one lock per bin */
        h[b]++;
        omp_unset_lock(&locks[b]);
    }
}
static void with_reduction(int bins, long *h) {
    #pragma omp parallel for reduction(+:h[:bins])   /* a private histogram per thread, summed at the end */
    for (long i = 0; i < N; i++) h[data[i] & (bins - 1)]++;
}
static void private_merge(int bins, long *h) {
    #pragma omp parallel
    {
        long *mine = calloc(bins, sizeof(long));  /* the same idea, written by hand */
        #pragma omp for nowait
        for (long i = 0; i < N; i++) mine[data[i] & (bins - 1)]++;
        #pragma omp critical                      /* one merge per thread */
        for (int b = 0; b < bins; b++) h[b] += mine[b];
        free(mine);
    }
}

int main(void) {
    data = malloc(N);
    uint64_t s = 88172645463325252ull;
    for (long i = 0; i < N; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; data[i] = (unsigned char)(s >> 56); }
    for (int b = 0; b < 256; b++) omp_init_lock(&locks[b]);

    const char *names[] = {"serial", "critical", "atomic", "lock per bin", "array reduction", "private + merge"};
    Method m[] = {serial, with_critical, with_atomic, with_locks, with_reduction, private_merge};
    long ref[256], h[256];
    printf("%d threads, %d values\n%-16s %12s %12s   %s\n", omp_get_max_threads(), N,
           "method", "4 bins (ms)", "256 bins (ms)", "correct");
    for (int k = 0; k < 6; k++) {
        double ms[2]; int ok = 1;
        for (int v = 0; v < 2; v++) {
            int bins = v == 0 ? 4 : 256;
            double best = 1e30;
            for (int rep = 0; rep < 2; rep++) {
                memset(h, 0, sizeof h);
                double t0 = omp_get_wtime();
                m[k](bins, h);
                double t = omp_get_wtime() - t0;
                if (t < best) best = t;
            }
            ms[v] = best * 1e3;
            if (k == 0) memcpy(ref, h, sizeof h);           /* serial result for 256 bins kept as reference */
            if (v == 1 && memcmp(h, ref, sizeof h) != 0) ok = 0;
            if (v == 0) { long tot = 0; for (int b = 0; b < 4; b++) tot += h[b]; if (tot != N) ok = 0; }
        }
        printf("%-16s %12.1f %12.1f   %s\n", names[k], ms[0], ms[1], ok ? "yes" : "NO");
    }
    for (int b = 0; b < 256; b++) omp_destroy_lock(&locks[b]);
    free(data);
    return 0;
}
```
- **L7–L8** The data: 1 Mi bytes.
- **L10** All methods have the same signature, so they can be stored in a table (L62).
- **L12–L14** The serial reference.
- **L15–L21** critical: correct, but every iteration acquires the same global lock: the loop runs one update at a time plus the lock traffic.
- **L22–L28** atomic: each update is a single atomic instruction on the counter's cache line.
- **L29–L38** One lock per bin (initialised in `main`, L59): threads only wait for each other when they hit the same bin at the same time.
- **L39–L42** The array-section reduction: each thread counts into a private, zeroed histogram of `bins` counters; OpenMP adds them into `h` at the end.
- **L43–L53** The same idea by hand: a private heap-allocated histogram per thread (L46), a work-shared loop without the final barrier (L47; nothing after it in this thread depends on other threads), one critical merge per thread (L49–L50).
- **L56–L59** Fill the data with a xorshift generator (top byte of each output) and initialise the locks.
- **L61–L65** Method names and functions, the reference and working histograms, the header.
- **L66–L84** For each method and both bin counts: best of two timed runs (L71–L77); keep the serial 256-bin result as the reference (L79), compare every method's 256-bin result with it exactly (L80), and for 4 bins check that the counts add up to N (L81).
- **L85–L86** Clean up.

Output on the course's runner:

```text
2 threads, 1048576 values
method            4 bins (ms) 256 bins (ms)   correct
serial                    1.2          1.1   yes
critical                 29.8         24.7   yes
atomic                    8.0          8.0   yes
lock per bin             29.4         26.8   yes
array reduction           4.0          4.0   yes
private + merge           4.0          4.0   yes
```

**Correctness**: every method produces exactly the serial histogram. Correct synchronisation is not the problem; cost is.

**Cost on a dedicated 2-core machine**, where the two threads really run at the same time:

```text
method            4 bins (ms) 256 bins (ms)   correct
serial                    0.7          0.5   yes
critical                105.1         98.8   yes
atomic                   14.5         20.8   yes
lock per bin            175.9         50.1   yes
array reduction           0.5          0.4   yes
private + merge           0.5          0.5   yes
```

- **critical** is 150–200 times slower than serial: a million lock acquisitions, nearly all contended, each moving the lock's cache line between the cores.
- **atomic** is 20–40 times slower than serial: cheaper than a lock, but every increment still needs exclusive ownership of the counter's cache line. With 4 bins (all in one line) the cores fight over the same line on every update.
- **lock per bin** with 4 bins is the worst of all (4 locks, constantly contended); with 256 bins contention drops 3.5-fold, but each update still costs two atomic operations (lock and unlock).
- **array reduction** and **private + merge** match or beat the serial time: the loop body touches only private memory, and the only synchronisation is one merge per thread. These are the methods to use.

**On the shared runner** the picture is compressed (critical "only" 25 times slower than serial, the reduction no faster than serial) because the runner currently lets the program use about one core's worth of CPU time: the two threads mostly take turns instead of running at once, so locks are rarely contended, and the reduction's parallelism can't pay off. The ranking is the same: the privatised methods win, critical sections and per-update locks lose badly.

**The general lesson**: on shared-memory machines, sharing costs time even when it is correct. Turn shared updates into private work plus one combination step; a reduction clause does it for you.
:::
