---
title: "OpenMP VI: SIMD Vectorisation"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 10 h
summary: The second level of parallelism inside every core. SIMD hardware (SSE, AVX2, AVX-512, NEON, SVE) and what it means for peak performance; how compilers auto-vectorise and what stops them (dependences, aliasing, function calls, control flow, non-contiguous access); reading vectorisation reports and assembly; restrict; the omp simd construct and its clauses (safelen, simdlen, linear, aligned, reduction, private, lastprivate, collapse, nontemporal, if); declare simd functions with uniform, linear and inbranch, and vector math libraries; parallel for simd and simd chunk schedules; alignment, peeling and remainder loops; data layout for SIMD; GCC vector extensions and intrinsics. Project - five kernels compiled scalar and vectorised, with measured speedups.
---

Every modern core can apply one instruction to several values at once: **SIMD** (single instruction, multiple data). An AVX-512 instruction adds or multiplies 8 doubles, and with fused multiply-add (FMA) units a core can complete 16 or 32 double-precision operations per cycle; scalar code uses one lane, a small fraction of that. Module 1's peak-performance formula already contained the vector width; this module is about getting your loops to use it. OpenMP's `simd` construct is the portable, explicit way to do so, alongside the compiler's automatic vectorisation.

## 10.1 SIMD hardware

| Instruction set | Register width | doubles per register | floats per register | Notes |
|---|---|---|---|---|
| SSE2 (x86-64 baseline) | 128 bits | 2 | 4 | every x86-64 CPU; GCC's default target |
| AVX / AVX2 + FMA | 256 bits | 4 | 8 | Intel since 2013 (Haswell), AMD since 2015 |
| AVX-512 | 512 bits | 8 | 16 | Intel Xeon (Skylake-SP onwards), AMD Zen 4/5; mask registers |
| ARM NEON (ASIMD) | 128 bits | 2 | 4 | every 64-bit ARM core |
| ARM SVE / SVE2 | 128–2048 bits (scalable) | 2–32 | 4–64 | Fujitsu A64FX (512), NVIDIA Grace and AWS Graviton (128–256) |

A **vector instruction** operates on all lanes of a register; vectorised code processes, say, 4 iterations of a loop at once. Beyond arithmetic, vector units provide **masked** operations (compute only some lanes; AVX-512 and SVE have dedicated mask registers), **blends** (select per lane from two vectors, used for `if`/`?:`), **gathers and scatters** (load or store lanes from arbitrary addresses, much slower than contiguous access), shuffles and permutes, and horizontal operations.

Compilers target the baseline unless told otherwise. GCC needs `-march=native` (or a named architecture like `-march=x86-64-v3` for AVX2, `-march=sapphirerapids`, `-march=znver4`) to use wider vectors; note that even with AVX-512 available, GCC prefers 256-bit vectors by default (`-mprefer-vector-width=512` changes that), because 512-bit instructions can lower the clock frequency on some Intel CPUs.

:::quiz single
A core runs at 3 GHz with two AVX-512 FMA units. What is its double-precision peak?
- [ ] 6 GFLOP/s
- [ ] 48 GFLOP/s
- [x] 96 GFLOP/s
- [ ] 192 GFLOP/s
> 3·10⁹ cycles/s × 2 units × 8 lanes × 2 FLOP per FMA = 96 GFLOP/s. Scalar code without FMA reaches at most 2 × 3 = 6 GFLOP/s.
:::

## 10.2 Auto-vectorisation and its obstacles

At `-O2` (GCC 12 and later, with a cheap cost model) and `-O3` (more aggressive), compilers vectorise loops automatically when they can prove it is safe and estimate it profitable. To see what happened, ask for a report: GCC `-fopt-info-vec` (vectorised loops) and `-fopt-info-vec-missed` (and why not), Clang `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize`, Intel `-qopt-report`. Or look at the assembly (the course's **Assembly** button): packed instructions on vector registers (`vmulpd ymm…`, `vfmadd231pd ymm…`) mean vectorised; scalar ones (`vmulsd xmm…`, `sd` = scalar double) mean not.

What prevents vectorisation:

1. **Loop-carried dependences**: `a[i] = a[i-1] + b[i]` (a recurrence) cannot be computed lane by lane.
2. **Possible aliasing**: in `void f(double *a, double *b, int n) { for (…) a[i] = b[i] * 2; }` the compiler doesn't know whether `a` and `b` overlap; it either gives up or generates a run-time overlap check with two versions. **`restrict`** (`double *restrict a`) promises no overlap.
3. **Reductions in floating point**: `s += a[i]` vectorised computes partial sums per lane and adds them at the end, a different order than the scalar loop, so without `-ffast-math` (or `-fassociative-math`) or an explicit `omp simd reduction`, GCC won't vectorise it.
4. **Function calls**, unless the function is inlined or has a vector version (`declare simd`, vector math libraries).
5. **Non-contiguous access**: strided or indirect (`a[idx[i]]`) accesses need gathers, often unprofitable; AoS layouts (Module 9) make every field access strided.
6. **Complex control flow**: `break`, early `return`, or loops whose trip count isn't known at entry (`while`).
7. **Mixed types** and conversions (int ↔ double) reduce or complicate the vector width.

```c
#include <stdio.h>

void scale(double *restrict out, const double *restrict in, double f, int n) {
    for (int i = 0; i < n; i++) out[i] = f * in[i];        /* restrict: the compiler knows they don't overlap */
}

int main(void) {
    double a[1000], b[1000];
    for (int i = 0; i < 1000; i++) a[i] = i;
    scale(b, a, 0.5, 1000);
    printf("b[999] = %g\n", b[999]);
    return 0;
}
```

Press **Assembly** on this example (add `// gcc-flags: -O3 -march=native` at the top to allow wider vectors) and look for packed multiplications.

:::quiz multi
Which of these loops can a compiler vectorise automatically (with suitable flags)?
- [x] `for (i…) c[i] = a[i] + b[i];` with `restrict` pointers
- [ ] `for (i = 1; i < n; i++) a[i] = a[i-1] * 0.5;`
- [x] `for (i…) y[i] = x[i] > 0 ? x[i] : -x[i];`
- [x] `for (i…) s += a[i];` with `-ffast-math`
- [ ] `while (p) { sum += p->v; p = p->next; }`
> A recurrence and a pointer-chasing loop are inherently sequential. Conditional assignments become compare-and-blend; FP reductions need permission to reorder.
:::

## 10.3 The omp simd construct

`#pragma omp simd` tells the compiler that the loop **may be executed with SIMD instructions**: concurrent execution of iterations in chunks of the vector length is **safe**. It is a promise from you, not a request the compiler checks: the compiler stops worrying about possible dependences and aliasing and vectorises if it can. If the promise is false, the results are wrong.

```c
#include <stdio.h>

void axpy(int n, double a, const double *x, double *y) {
    #pragma omp simd                       /* we assert: no overlap between x and y, iterations independent */
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

int main(void) {
    double x[16], y[16];
    for (int i = 0; i < 16; i++) { x[i] = i; y[i] = 1; }
    axpy(16, 2.0, x, y);
    printf("y[15] = %g\n", y[15]);
    return 0;
}
```

`-fopenmp-simd` (GCC, Clang) enables only the `simd` directives, without the OpenMP runtime, so you can use them in otherwise serial code.

Clauses:

| Clause | Meaning |
|---|---|
| `reduction(op: x)` | each lane keeps its own partial value; combined at the end (the order changes: FP results may differ slightly) |
| `private(x)`, `lastprivate(x)` | per-lane private copies; lastprivate keeps the value of the last iteration |
| `linear(x: step)` | `x` increases by `step` per iteration (an induction variable): lane k sees `x₀ + k·step` |
| `aligned(p: 64)` | the data `p` points to is aligned to 64 bytes (enables aligned loads) |
| `safelen(k)` | iterations closer than k apart may be executed concurrently; farther ones may not: use for dependences of distance ≥ k |
| `simdlen(k)` | preferred vector length (a hint) |
| `collapse(n)` | vectorise the combined iteration space of n nested loops |
| `nontemporal(list)` (5.0) | stores to these arrays won't be reused soon: use streaming stores |
| `if(simd: expr)` (5.0) | vectorise only if expr is true |
| `order(concurrent)` (5.0) | iterations may run in any order |

**`safelen`** handles loops with a dependence of known minimum distance: `for (i = 8; i < n; i++) a[i] = a[i-8] * 0.5 + b[i];` has distance 8, so `#pragma omp simd safelen(8)` is correct: any 8 consecutive iterations are independent.

**A broken promise**: the following function is called with overlapping arrays (an in-place shift), so its `simd` assertion is false and the vectorised code reads values before the previous iterations have written them:

```c perf
#include <stdio.h>

__attribute__((noinline)) void add_into(double *out, const double *in, const double *b, int n) {
    #pragma omp simd                       /* asserts that out and in don't overlap: wrong for the call below */
    for (int i = 0; i < n; i++) out[i] = in[i] + b[i];
}

int main(void) {
    double a[9] = {1, 0, 0, 0, 0, 0, 0, 0, 0}, b[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    add_into(a + 1, a, b, 8);              /* meant as a running sum: a[i+1] = a[i] + b[i] */
    for (int i = 0; i < 9; i++) printf("%g ", a[i]);
    printf("  (a serial loop gives 1 2 3 4 5 6 7 8 9)\n");
    return 0;
}
```

Without the pragma, the compiler either refuses to vectorise or adds a run-time overlap check, and the result is correct.

:::quiz single
What does `#pragma omp simd` guarantee?
- [ ] The compiler will check that the loop has no dependences
- [x] Nothing is checked: the programmer asserts that iterations can be executed concurrently in SIMD chunks, and the compiler may vectorise relying on that
- [ ] The loop runs on multiple threads
- [ ] The loop runs exactly vector-length times faster
> `simd` is about SIMD lanes within one thread; `parallel for` is about threads. Combine them with `parallel for simd`.
:::

:::quiz single
A loop is `for (i = 4; i < n; i++) a[i] = a[i-4] + 1.0;`. Which pragma is correct?
- [ ] `#pragma omp simd`
- [x] `#pragma omp simd safelen(4)`
- [ ] `#pragma omp simd safelen(8)`
- [ ] No simd pragma can be correct
> Iterations up to 4 apart are independent, so vectors of up to 4 lanes give the same result as serial execution.
:::

## 10.4 declare simd: vector functions

A function called inside a vectorised loop must either be inlined or have a **vector variant** that processes several arguments at once. `#pragma omp declare simd` asks the compiler to generate such variants:

```c
#include <stdio.h>
#include <math.h>

#pragma omp declare simd uniform(scale) linear(i:1) notinbranch
double weight(const double *scale, int i, double x) {   /* scale is the same for all lanes, i increases by 1 */
    return scale[0] * x * x + i;
}

int main(void) {
    double s = 0.5, out[64];
    #pragma omp simd
    for (int i = 0; i < 64; i++) out[i] = weight(&s, i, i * 0.1);
    printf("out[63] = %.3f\n", out[63]);
    return 0;
}
```

Clauses: `uniform(list)` (the argument is the same for all lanes), `linear(list: step)` (consecutive lanes get consecutive values, like a loop index), `simdlen(k)`, `aligned`, `inbranch` / `notinbranch` (whether a masked version for calls under `if` conditions is needed). A declaration in a header lets other files call the vector variants.

**Vector math libraries**: `exp`, `sin`, `log`, `pow` and friends are functions too. glibc's **libmvec** provides vector versions, which GCC uses when the loop is vectorised and `-ffast-math` (or at least `-fno-math-errno` with OpenMP simd) is enabled; Intel's SVML, AMD's AOCL-LibM and ARM's optimised routines play the same role for other compilers. They are typically 3–8 times faster than calling the scalar function per element, with slightly different rounding (usually within 1–4 ulp).

## 10.5 Combining threads and SIMD

`#pragma omp parallel for simd` divides the iterations among threads and vectorises each thread's chunk. With `schedule(simd: static, c)` (OpenMP 4.5), chunk sizes are rounded to a multiple of the vector length, so no thread's chunk ends with a partial vector. Remember that SIMD and threads multiply: 16 cores × 8 lanes = 128 operations in flight per cycle, but only if the data comes fast enough (Module 9: most loops are memory-bound before they are compute-bound).

## 10.6 Alignment, peeling and remainders

When vectorising `for (i = 0; i < n; i++)` with vectors of V lanes, the compiler generates:

- possibly a **peel loop**: a few scalar iterations at the start until the data address is aligned to the vector size (aligned loads and stores can be faster, and splitting a vector across two cache lines costs extra);
- the **main vector loop**, V iterations per step (often unrolled further);
- a **remainder** (epilogue) loop for the last n mod V iterations, scalar or with a masked vector operation (AVX-512, SVE).

You help by allocating aligned memory (`aligned_alloc(64, …)`, `omp_alloc` with an alignment trait), telling the compiler (`aligned(p: 64)` clause, or `__builtin_assume_aligned`), and choosing array sizes and leading dimensions that are multiples of the vector length.

:::exercise How many scalar iterations to align?
A vectorised loop over elements of `elem` bytes starts at address `addr`. Before the main loop, the compiler peels scalar iterations until the current address is a multiple of `align` bytes. Write `int peel_count(unsigned long addr, int align, int elem)` returning the number of iterations to peel, or −1 if the address can never become aligned (it isn't a multiple of the element size relative to the alignment).
```c starter
int peel_count(unsigned long addr, int align, int elem) {
    return (int)((align - addr % align) / elem);
}
```
```c solution
int peel_count(unsigned long addr, int align, int elem) {
    int mis = (int)(addr % align);            /* bytes past the previous aligned boundary */
    if (mis == 0) return 0;                   /* already aligned: no peeling */
    int gap = align - mis;                    /* bytes up to the next aligned boundary */
    if (gap % elem) return -1;                /* stepping by elem bytes never lands on it */
    return gap / elem;
}
```
```c tests
int main(void) {
    CHECK_INT(peel_count(0x1000, 32, 8), 0);
    CHECK_INT(peel_count(0x1008, 32, 8), 3);
    CHECK_INT(peel_count(0x1018, 32, 8), 1);
    CHECK_INT(peel_count(0x1004, 64, 4), 15);
    CHECK_INT(peel_count(0x1003, 32, 8), -1);
    return CM_DONE();
}
```
- **L2** How far the start address is past the last aligned boundary.
- **L3** An aligned start needs no peeling. The starter computed `(align − 0) / elem` here: 4 iterations for a perfectly aligned array.
- **L4–L5** The bytes to the next boundary must be a whole number of elements; an array of doubles starting at an odd address can never be aligned, and the compiler then uses unaligned vector accesses throughout.
- **L6** The number of scalar iterations before the vector loop. For doubles starting 8 bytes past a 32-byte boundary, 3 scalar iterations bring the address to the boundary.
:::

:::exercise Explicit SIMD with a remainder
GCC's **vector extensions** let you write SIMD code portably: a `v4d` is a vector of 4 doubles, and `+`, `*` work lane by lane. `dot4` computes a dot product 4 elements at a time. The starter forgets two things: it combines only half of the lanes at the end, and it ignores the last `n mod 4` elements. Fix both.
```c starter
#include <string.h>
typedef double v4d __attribute__((vector_size(32)));
double dot4(const double *a, const double *b, int n) {
    v4d acc = {0, 0, 0, 0};
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        v4d va, vb;
        memcpy(&va, a + i, sizeof va);
        memcpy(&vb, b + i, sizeof vb);
        acc += va * vb;
    }
    double s = acc[0] + acc[1];
    return s;
}
```
```c solution
#include <string.h>
typedef double v4d __attribute__((vector_size(32)));
double dot4(const double *a, const double *b, int n) {
    v4d acc = {0, 0, 0, 0};                   /* four partial sums, one per lane */
    int i = 0;
    for (; i + 4 <= n; i += 4) {              /* main loop: 4 elements per step */
        v4d va, vb;
        memcpy(&va, a + i, sizeof va);        /* unaligned-safe vector loads */
        memcpy(&vb, b + i, sizeof vb);
        acc += va * vb;                       /* lane-wise multiply and add */
    }
    double s = acc[0] + acc[1] + acc[2] + acc[3];   /* horizontal sum of all lanes */
    for (; i < n; i++) s += a[i] * b[i];      /* remainder: the last n mod 4 elements */
    return s;
}
```
```c tests
int main(void) {
    double a[11], b[11];
    for (int i = 0; i < 11; i++) { a[i] = i + 1; b[i] = 2; }
    CHECK_DBL(dot4(a, b, 8), 72, 1e-12);       /* 2 * (1 + ... + 8) */
    CHECK_DBL(dot4(a, b, 11), 132, 1e-12);     /* 2 * (1 + ... + 11) */
    CHECK_DBL(dot4(a, b, 3), 12, 1e-12);       /* shorter than one vector */
    return CM_DONE();
}
```
- **L4** The accumulator holds 4 independent partial sums. This is what `omp simd reduction(+:s)` does internally, and also why the result can differ in the last bits from a scalar loop: the additions are grouped differently.
- **L6–L11** The main loop consumes 4 elements per step. `memcpy` into a vector variable is the portable way to load possibly unaligned data; the compiler turns it into a single vector load.
- **L12** The horizontal reduction must add **all four** lanes; the starter dropped lanes 2 and 3, losing half of the products.
- **L13** The remainder loop handles the last `n mod 4` elements. Without it, the starter ignored elements 9–11 for n = 11, and returned 0 for n = 3.
:::

## 10.7 Data layout for SIMD

Vector loads read **consecutive** memory. Structure-of-arrays layouts (Module 9) give each field contiguous storage, so `x[i..i+3]` is one load. In an array of structures `{x, y, z}`, the four `x` values are 24 bytes apart: the compiler must use gathers or shuffle several loads, which costs most of the SIMD benefit. For SIMD-friendly code:

- prefer SoA (or AoSoA with blocks of the vector length) in hot loops;
- avoid indirection (`a[idx[i]]`) in the innermost loop if you can reorder data so it becomes contiguous;
- keep inner loops long enough (many vector iterations) and the trip count known;
- move conditions out of the loop or make them branch-free (`fmin`, `fmax`, `?:` on values, which become blends);
- use `float` instead of `double` where accuracy allows: twice the lanes per vector.

:::exercise From AoS to SoA
`to_soa` copies the bodies of an array of structures into four separate arrays (structure of arrays), and `total_mass` adds up the masses with a SIMD reduction. The starter's conversion reads the wrong memory: it treats the array of structs as if it were a plain array of doubles. Fix it.
```c starter
typedef struct { double x, y, z, m; } Body;
void to_soa(const Body *b, int n, double *x, double *y, double *z, double *m) {
    const double *raw = (const double *)b;
    for (int i = 0; i < n; i++) {
        x[i] = raw[i]; y[i] = raw[i + 1]; z[i] = raw[i + 2]; m[i] = raw[i + 3];
    }
}
double total_mass(const double *m, int n) {
    double s = 0;
    #pragma omp simd reduction(+:s)
    for (int i = 0; i < n; i++) s += m[i];
    return s;
}
```
```c solution
typedef struct { double x, y, z, m; } Body;
void to_soa(const Body *b, int n, double *x, double *y, double *z, double *m) {
    for (int i = 0; i < n; i++) {
        x[i] = b[i].x; y[i] = b[i].y; z[i] = b[i].z; m[i] = b[i].m;   /* body i's fields */
    }
}
double total_mass(const double *m, int n) {
    double s = 0;
    #pragma omp simd reduction(+:s)          /* contiguous masses: one vector load per 4 or 8 bodies */
    for (int i = 0; i < n; i++) s += m[i];
    return s;
}
```
```c tests
int main(void) {
    Body b[5];
    double x[5], y[5], z[5], m[5];
    for (int i = 0; i < 5; i++) b[i] = (Body){i, 10 + i, 20 + i, 1.5 * (i + 1)};
    to_soa(b, 5, x, y, z, m);
    CHECK_DBL(x[4], 4, 0);
    CHECK_DBL(y[2], 12, 0);
    CHECK_DBL(z[1], 21, 0);
    CHECK_DBL(m[3], 6, 0);
    CHECK_DBL(total_mass(m, 5), 22.5, 1e-12);
    return CM_DONE();
}
```
- **L3–L5** Body i's fields are `b[i].x`, `b[i].y`, …: in memory they sit at doubles 4i, 4i+1, 4i+2 and 4i+3 of the raw array. The starter indexed the raw array with `i`, not `4i`, so it read a sliding window of the first few doubles instead of the fields of body i.
- **L7–L11** With the masses contiguous, the reduction loop vectorises with plain vector loads; over the AoS array it would have to fetch every fourth double.
:::

## 10.8 Intrinsics

When the compiler won't produce the code you need, **intrinsics** give direct access to vector instructions: `_mm256_loadu_pd`, `_mm256_fmadd_pd`, `_mm512_mask_add_pd`, … (`<immintrin.h>` on x86; `<arm_neon.h>`, `<arm_sve.h>` on ARM). They are fast but not portable, tie the code to one instruction set, and are hard to maintain. Prefer, in order: clean loops the compiler vectorises; `omp simd` and `declare simd`; GCC/Clang vector extensions (as in the exercise above, portable across instruction sets); libraries (BLAS, FFTW, vector math); and only then intrinsics for the hottest kernels.

## Review quiz

:::quiz multi
Which compiler flags or code changes can make GCC vectorise `for (i…) s += a[i] * b[i];` (doubles)?
- [x] `#pragma omp simd reduction(+:s)` (with `-fopenmp` or `-fopenmp-simd`)
- [x] `-O3 -ffast-math`
- [ ] Declaring `s` as `volatile`
- [ ] Adding `#pragma omp parallel for` only
> The reduction must be allowed to reorder the additions; `volatile` forces every access through memory and prevents vectorisation.
:::

:::quiz single
What does `restrict` on a pointer parameter promise?
- [ ] The pointer is never NULL
- [x] During the function, the object it points to is accessed only through that pointer (no other pointer aliases it)
- [ ] The pointed-to data is aligned
- [ ] The data is read-only
> With that promise the compiler can reorder loads and stores freely, which is what vectorisation needs.
:::

:::quiz multi
Which of the following are true about `#pragma omp declare simd`?
- [x] It makes the compiler generate vector variants of a function
- [x] `uniform(p)` means the argument p has the same value in all lanes
- [x] `linear(i:1)` means consecutive lanes receive i, i+1, i+2, …
- [ ] It runs the function on several threads
> Vector variants let a vectorised loop call the function on a whole vector of arguments at once.
:::

:::quiz single
In the assembly of a loop, you see `vaddsd` and `vmulsd` instructions on `xmm` registers. What does it mean?
- [ ] The loop is vectorised with AVX-512
- [x] The loop is not vectorised: `sd` means scalar double
- [ ] The loop is vectorised with SSE
- [ ] The loop uses FMA
> Packed instructions end in `pd` (packed double) or `ps` (packed single): `vaddpd ymm0, …`.
:::

:::quiz single
Why can a vectorised sum of doubles differ in the last digits from the scalar sum?
- [ ] Vector units use lower precision
- [x] The lanes accumulate separate partial sums, which are added at the end: a different order of additions, hence different rounding
- [ ] Vector loads lose precision
- [ ] It can't: the results are always identical
> The same reason as for parallel reductions (Module 7).
:::

:::quiz multi
Which changes typically help a loop vectorise efficiently?
- [x] Converting an array of structures to a structure of arrays
- [x] Replacing `if (x < lo) x = lo;` with `x = fmax(x, lo);`
- [ ] Adding a `break` when a condition is met
- [x] Using `float` instead of `double` where the accuracy is sufficient
> An early exit makes the trip count unknown and usually prevents vectorisation.
:::

:::quiz single
How many doubles does one ARM SVE register hold on an implementation with 512-bit vectors (such as Fujitsu A64FX)?
- [ ] 2
- [ ] 4
- [x] 8
- [ ] It depends on the program
> 512 / 64 = 8. SVE code is written vector-length agnostic: the same binary runs on 128-bit and 512-bit implementations.
:::

:::quiz multi
`#pragma omp parallel for simd schedule(simd: static, 10)` with 8-lane vectors: which statements are true?
- [x] Iterations are divided among threads and each thread's chunk is vectorised
- [x] Chunk sizes are rounded up to a multiple of the vector length (here 16)
- [ ] Each thread executes exactly 10 iterations
- [ ] The loop is vectorised but not parallelised
> The simd modifier makes chunks a multiple of the SIMD width, so no chunk ends in a partial vector.
:::

:::quiz single
Why does GCC need `-ffast-math` (or a similar flag) to vectorise `r[i] = exp(x[i])` using glibc's libmvec?
- [ ] Vector exp is only available in single precision
- [x] The vector math functions don't set `errno` and may differ slightly in rounding; GCC only declares them usable when the strict IEEE/errno semantics are relaxed
- [ ] exp can't be vectorised by any method
- [ ] -ffast-math enables AVX-512
> glibc's math headers declare the vector variants only under fast-math.
:::

## Challenge questions

1. **Why only 2.5×?** In the project, `saxpy` gains 2.5× from 4-wide vectors while the dot product gains 3.5×. Explain both numbers.

:::answer Answer
saxpy reads two arrays and writes one: per element 2 loads and 1 store, and one FMA. With 4096 elements (96 KiB for three arrays) the data mostly lives in L1/L2, and the scalar loop is already limited by load/store throughput, not by arithmetic: a core can do 2 loads and 1 store per cycle. Vector code moves 4 doubles per load/store instruction, so it should approach 4×, but L2 bandwidth (the data doesn't all fit in a 48 KiB L1) and loop overhead cap it near 2.5×. The scalar dot product, on the other hand, is limited by the **latency** of the floating-point addition chain: each `s += …` waits for the previous one (4 cycles per add). The vectorised version with a reduction keeps 4 (or more, after unrolling) independent partial sums, breaking the dependence chain, so it gains both from the vector width and from the extra independent chains: 3.5×.
:::

2. **The vectorisation report says "not vectorized: complicated access pattern".** The loop is `for (i…) out[i] = in[idx[i]] * w[i];`. What are your options?

:::answer Answer
The indirect load `in[idx[i]]` needs a **gather**. Options: (1) accept it and let the compiler use gather instructions (AVX2/AVX-512 have them; `#pragma omp simd` may convince the compiler to try); gathers are slower than contiguous loads but still vectorise the multiply and the stores. (2) Reorder the data so that `idx` becomes sequential, e.g. sort the work by index, or permute `in` once into the order it is used (`tmp[i] = in[idx[i]]` is itself a gather, but if the same `idx` is used many times, the permuted copy pays off). (3) If `idx` has structure (blocks of consecutive indices, as in sparse matrices with dense sub-blocks), exploit it with a blocked format. (4) Accept scalar code if the loop is memory-bound anyway: random access to `in` costs cache misses that dwarf the arithmetic.
:::

3. **safelen in practice.** A wave-propagation code updates `u[i] = 2*u[i] - u_old[i] + c*(u[i-1] - 2*u[i] + u[i+1])` in place over `i`. Can it be vectorised with `omp simd`? With `safelen`?

:::answer Answer
No, not as written: iteration i reads `u[i-1]`, which iteration i−1 has just overwritten (a flow dependence of distance 1), and `u[i+1]`, which iteration i+1 will overwrite (an anti dependence). `safelen(1)` would be the only correct value, which means no vectorisation. The standard fix is to stop updating in place: write the new values to a separate array (`u_new[i] = …` from `u` and `u_old`), then rotate the three arrays (pointer swap). Then all iterations are independent and the loop vectorises (and parallelises) perfectly. This "double buffering" is the standard design for stencil codes (Module 26).
:::

## Plan your project: measuring SIMD

Write `simdlab.c` comparing scalar and vectorised versions of five kernels on arrays of 4096 doubles (small enough to stay in cache, so you measure the arithmetic and not the memory):

1. `saxpy`: `y[i] = a*x[i] + y[i]`;
2. a dot product (a reduction);
3. a clamp with branches: `r[i] = x < 0.2 ? 0.2 : (x > 0.8 ? 0.8 : x)`;
4. a math-heavy kernel: `exp(-x[i]) * sin(z[i])`;
5. the length of 3-D vectors, stored as AoS (scalar) versus SoA (vectorised).

**Design decisions**

- Compile the whole file with `-O3 -march=native -ffast-math -lmvec` (the first line `// gcc-flags: …` does this on the course's runner) and produce the scalar versions with the function attribute `optimize("no-tree-vectorize")`, so both versions are compiled by the same compiler with the same flags except vectorisation.
- Mark all kernels `noinline`, so the compiler can't merge them into the timing loop.
- Make the arrays global (not `static`), or the compiler may notice that some results are never read and delete the work.
- Repeat each kernel 20 000 times, take the best of 3, and report nanoseconds per element.
- Verify that the two dot products agree to rounding error.

**Milestones**: (1) kernels and timing harness; (2) scalar versions; (3) vectorised versions with `omp simd`; (4) the table; (5) look at the assembly of one kernel with the Assembly button.

**Extensions**: the same with `float`; compile without `-march=native` (SSE2 only) and without `-ffast-math` and see which kernels lose their vectorisation; vary N from 1000 to 10 million and watch the speedup collapse when the data leaves the caches (memory-bound); write the dot product with vector extensions and compare.

:::answer Full solution with line-by-line explanation
```c perf
// gcc-flags: -O3 -march=native -ffast-math -lmvec
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 4096                    /* small arrays: they stay in L1/L2, so we measure arithmetic, not memory */
#define REPS 20000
#define NOVEC __attribute__((noinline, optimize("no-tree-vectorize")))
#define VEC   __attribute__((noinline))

double x[N], y[N], z[N], r[N];   /* global (not static): the compiler must keep every store */
typedef struct { double x, y, z; } P3;
static P3 pts[N];

NOVEC static void saxpy_s(double a) { for (int i = 0; i < N; i++) y[i] = a * x[i] + y[i]; }
VEC   static void saxpy_v(double a) {
    #pragma omp simd
    for (int i = 0; i < N; i++) y[i] = a * x[i] + y[i];
}
NOVEC static double dot_s(void) { double s = 0; for (int i = 0; i < N; i++) s += x[i] * z[i]; return s; }
VEC   static double dot_v(void) {
    double s = 0;
    #pragma omp simd reduction(+:s)               /* several partial sums, one per lane */
    for (int i = 0; i < N; i++) s += x[i] * z[i];
    return s;
}
NOVEC static void clamp_s(void) { for (int i = 0; i < N; i++) r[i] = x[i] < 0.2 ? 0.2 : (x[i] > 0.8 ? 0.8 : x[i]); }
VEC   static void clamp_v(void) {
    #pragma omp simd                              /* the branches become compare + blend */
    for (int i = 0; i < N; i++) r[i] = x[i] < 0.2 ? 0.2 : (x[i] > 0.8 ? 0.8 : x[i]);
}
NOVEC static void exp_s(void) { for (int i = 0; i < N; i++) r[i] = exp(-x[i]) * sin(z[i]); }
VEC   static void exp_v(void) {
    #pragma omp simd                              /* calls glibc's vector exp and sin (libmvec) */
    for (int i = 0; i < N; i++) r[i] = exp(-x[i]) * sin(z[i]);
}
NOVEC static void dist_aos(void) { for (int i = 0; i < N; i++) r[i] = sqrt(pts[i].x * pts[i].x + pts[i].y * pts[i].y + pts[i].z * pts[i].z); }
VEC   static void dist_soa(void) {
    #pragma omp simd
    for (int i = 0; i < N; i++) r[i] = sqrt(x[i] * x[i] + y[i] * y[i] + z[i] * z[i]);
}

static double sink;
static double timeit(void (*f)(void), double (*g)(void), void (*h)(double)) {
    double best = 1e30;
    for (int k = 0; k < 3; k++) {
        double t0 = omp_get_wtime();
        for (int rep = 0; rep < REPS; rep++) { if (f) f(); else if (g) sink += g(); else h(1e-9); }
        double t = omp_get_wtime() - t0;
        if (t < best) best = t;
    }
    return best / REPS * 1e9 / N;                 /* nanoseconds per element */
}

int main(void) {
    for (int i = 0; i < N; i++) {
        x[i] = (i % 97) / 97.0; y[i] = (i % 89) / 89.0; z[i] = (i % 83) / 83.0;
        pts[i] = (P3){x[i], y[i], z[i]};
    }
    printf("%-26s %14s %14s %8s\n", "kernel", "scalar (ns/el)", "simd (ns/el)", "speedup");
    struct { const char *name; void (*fs)(void), (*fv)(void); double (*gs)(void), (*gv)(void); void (*hs)(double), (*hv)(double); } k[] = {
        {"saxpy y = a*x + y",     NULL, NULL, NULL, NULL, saxpy_s, saxpy_v},
        {"dot product (reduction)", NULL, NULL, dot_s, dot_v, NULL, NULL},
        {"clamp (branches)",      clamp_s, clamp_v, NULL, NULL, NULL, NULL},
        {"exp(-x) * sin(z)",      exp_s, exp_v, NULL, NULL, NULL, NULL},
        {"|p|: AoS scalar vs SoA simd", dist_aos, dist_soa, NULL, NULL, NULL, NULL},
    };
    for (int i = 0; i < 5; i++) {
        double ts = timeit(k[i].fs, k[i].gs, k[i].hs), tv = timeit(k[i].fv, k[i].gv, k[i].hv);
        printf("%-26s %14.3f %14.3f %7.1fx\n", k[i].name, ts, tv, ts / tv);
    }
    double d1 = dot_s(), d2 = dot_v();
    printf("\ndot products agree to %.1e (relative): different summation order\n", fabs(d1 - d2) / fabs(d1));
    return sink == 42.0;
}
```
- **L1** On the course's runner, this comment adds compiler flags: `-O3`, the host CPU's full instruction set, fast-math (needed to use vector versions of `exp` and `sin`, and to reassociate reductions), and `-lmvec`, glibc's vector math library (on most Linux systems `-lm` pulls it in automatically).
- **L7–L10** Small arrays (32 KiB each), many repetitions, and two attributes: `NOVEC` disables the vectoriser for one function, `VEC` only prevents inlining.
- **L12–L14** The data: four global arrays (global so the compiler must keep all stores), and an array of 3-D points as AoS.
- **L16–L20** saxpy, scalar and with `omp simd`.
- **L21–L27** The dot product: the vector version keeps a partial sum per lane (`reduction`).
- **L28–L32** The clamp: in the vector version, the comparisons produce lane masks and the `?:` become blends.
- **L33–L37** exp·sin: the vector version calls glibc's vector math functions (libmvec).
- **L38–L42** Vector length: scalar over AoS points, vectorised over SoA arrays.
- **L44–L54** `timeit` calls whichever kind of function it receives (void, returning a double, or taking a double) `REPS` times, keeps the best of 3, and returns nanoseconds per element.
- **L56–L60** Initialise the arrays with values in [0, 1) and the AoS copy of the points.
- **L61–L72** A table of the five kernels (name, scalar and vector functions), timed and printed with the speedup.
- **L73–L74** The two dot products differ only by rounding, because the vector version sums in a different order.
- **L75** Uses `sink`, so the dot products can't be removed; returns 0.

Output on the course's runner:

```text
kernel                     scalar (ns/el)   simd (ns/el)  speedup
saxpy y = a*x + y                   0.638          0.177     3.6x
dot product (reduction)             0.852          0.207     4.1x
clamp (branches)                    0.308          0.421     0.7x
exp(-x) * sin(z)                   17.818          2.273     7.8x
|p|: AoS scalar vs SoA simd          2.540          0.638     4.0x

dot products agree to 3.9e-15 (relative): different summation order
```

This program runs on one thread, so the shared runner's CPU limit matters less here; still, compare with a dedicated machine (Intel Xeon, AVX-512, GCC choosing 256-bit vectors, i.e. 4 doubles):

```text
saxpy y = a*x + y                   0.364          0.148     2.5x
dot product (reduction)             0.575          0.163     3.5x
clamp (branches)                    0.447          0.178     2.5x
exp(-x) * sin(z)                    9.325          1.924     4.8x
|p|: AoS scalar vs SoA simd          1.769          0.879     2.0x
```

- **saxpy and dot**: 2.5–4× from 4-wide vectors. The dot product gains more than saxpy because its scalar version is limited by the latency of one long chain of additions, which the per-lane partial sums break (challenge question 1).
- **clamp**: on the dedicated machine 2.5×. On the runner the vector version was *slower* in this run. The scalar code is already branch-free (with fast-math GCC compiles the comparisons to `minsd`/`maxsd`), so the vector version only gains the width, and a single run on a shared machine can easily be disturbed by a few milliseconds. When one result contradicts all the others, repeat it before drawing conclusions.
- **exp·sin**: the largest gain, 5–8×. The scalar loop calls the scalar library functions once per element; the vector loop calls glibc's vector versions (`_ZGVdN4v_exp`, `_ZGVdN4v_sin` in the assembly: "d" = AVX2, "N4" = 4 lanes), which compute 4 results with one call using branch-free polynomial approximations.
- **AoS vs SoA**: 2–4×: the SoA version loads 4 contiguous x, y and z values per vector, while the AoS version reads one point at a time with 24-byte strides.
- **The dot products** differ by 4·10⁻¹⁵ relative: the same rounding-order effect as with thread reductions.

Without `-march=native` and `-ffast-math` (plain `-O2`), the same program shows much smaller gains: saxpy 1.8×, dot 2.0× (both with 2-wide SSE2 vectors), clamp 1.1×, and exp·sin 1.0× (not vectorised at all, since the vector math functions are only used under fast-math). Compiler flags decide how much of the hardware you use.
:::
