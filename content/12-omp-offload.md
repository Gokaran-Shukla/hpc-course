---
title: "OpenMP VIII: Offloading to GPUs and Accelerators"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★ Important
time: 11 h
summary: Running OpenMP code on GPUs. Accelerator architecture in brief (streaming multiprocessors, warps, high-bandwidth memory, the host-device link); the device model, the target construct and host fallback; the data environment in full - implicit mapping rules, map types (to, from, tofrom, alloc, release, delete), array sections, the present table and reference counts, target data, target enter/exit data and target update, declare target; the parallelism hierarchy (teams, distribute, parallel for, simd) and the combined constructs; reductions and atomics on devices; device memory routines and pointers (omp_target_alloc, omp_target_memcpy, is_device_ptr, use_device_ptr/addr), unified shared memory; asynchronous offload with nowait and depend; performance rules (transfers, coalescing, occupancy); compilers and OMP_TARGET_OFFLOAD; comparison with OpenACC, CUDA and HIP. Project - a Jacobi solver offloaded with and without a persistent device data region.
---

Most of the world's fastest supercomputers get most of their FLOP/s from GPUs: El Capitan and Frontier (AMD MI300A / MI250X), Aurora (Intel Data Center GPU Max), JUPITER and Alps (NVIDIA GH200). Since OpenMP 4.0, the same directive-based approach you have learned can **offload** code regions to such devices: the `target` construct moves execution (and data) to an accelerator. This module teaches the offloading model completely. The course's runner has no GPU, so target regions there run on the host (**host fallback**): every program in this module is correct and runs, and the module explains what changes on a real device.

## 12.1 Accelerators in brief

A GPU consists of many **streaming multiprocessors** (SMs; AMD: compute units), each executing groups of 32 (NVIDIA "warps") or 64 (AMD "wavefronts") threads in lockstep, SIMD-style. A modern GPU has 100+ SMs and runs hundreds of thousands of threads concurrently, switching between groups to hide memory latency. It has its own **high-bandwidth memory** (HBM, 2–8 TB/s), connected to the host through a link that is much slower: PCIe 4.0 x16 gives about 25 GB/s per direction, PCIe 5.0 about 50, NVLink-C2C on GH200 about 450, and on the AMD MI300A (an APU) CPU and GPU share the same HBM.

| | CPU socket (2024) | GPU (H100 SXM) |
|---|---|---|
| FP64 peak | ~3–5 TFLOP/s | ~34 (vector) / 67 (tensor core) TFLOP/s |
| Memory bandwidth | ~0.3–0.6 TB/s | ~3.3 TB/s |
| Threads in flight | ~100s | ~100 000s |
| Link to the other | — | PCIe/NVLink: 25–450 GB/s |

The consequences shape everything below: a kernel must expose **a lot of parallelism** (at least 10⁵–10⁶ independent iterations) and the data must **stay on the device**; copying arrays across the link for every kernel can cost more than the kernel itself.

## 12.2 The device model and the target construct

OpenMP sees a **host device** (where the program starts) and zero or more **target devices**, numbered 0 … `omp_get_num_devices()` − 1. `#pragma omp target` executes the following structured block on the default device (`device(n)` chooses another):

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int on_host = -1;
    printf("target devices: %d (default device %d)\n", omp_get_num_devices(), omp_get_default_device());
    #pragma omp target map(from: on_host)
    on_host = omp_is_initial_device();          /* executed on the device, if there is one */
    printf("the target region ran on the %s\n", on_host ? "host (fallback)" : "device");
    return 0;
}
```

A target region is executed by **one thread of one team** unless it contains (or is combined with) parallel constructs, a common beginner's surprise: `#pragma omp target` alone over a loop runs the loop serially on the GPU.

If there is no device, or the code wasn't compiled for one, target regions execute on the host. `OMP_TARGET_OFFLOAD=MANDATORY` turns that fallback into an error (use it in production to catch silent fallback), `DISABLED` forces host execution, `DEFAULT` allows either.

## 12.3 Mapping data

Host and device memory are separate (unless unified memory is used, section 12.8). The **map** clause says which host variables are made available on the device and how:

| Map type | On entry to the region | On exit |
|---|---|---|
| `to` | allocate on the device, copy host → device | free |
| `from` | allocate (uninitialised) | copy device → host, free |
| `tofrom` (the default for mapped arrays) | allocate and copy in | copy out and free |
| `alloc` | allocate, no copy | free, no copy |
| `release` (exit only) | — | decrement the reference count; no copy |
| `delete` (exit only) | — | force removal, no copy |

Arrays are mapped with **array sections** `a[start:length]` (for a pointer, `p[0:n]` maps n elements; mapping just `p` would map only the pointer).

**Implicit rules** when a variable is used in a target region but not listed:

- **scalars** are **firstprivate**: copied in, not copied back. A scalar result computed inside a target region is lost unless mapped `from`/`tofrom` (or used in a `reduction` on a combined construct, which implies `tofrom`).
- **arrays** with a known size (`double a[100]`) are mapped `tofrom`.
- **pointers** are treated as zero-length array sections: if the pointed-to data is already present on the device, the pointer is translated to its device address; otherwise it is... not useful. Always map the data a pointer points to explicitly.
- `defaultmap(tofrom: scalar)` (and other `defaultmap` variants) changes these rules; `defaultmap(none)` forces explicit maps, like `default(none)`.

**The present table and reference counts.** The runtime keeps a table of host objects currently mapped on each device, each with a **reference count**. Entering a mapping of an object that is already present only increments the count: **no copy is made, even for `to`**. Exiting decrements it, and the copy back (for `from`) and deallocation happen only when the count reaches 0. This is what makes nested data regions efficient, and it is also a classic source of confusion: inside a `target data map(tofrom: a)` region, a nested `target map(to: a)` does **not** refresh the device copy. Use `target update to(a)` / `target update from(a)` to copy explicitly while data stays mapped, or the `always` modifier (`map(always, to: a)`).

**Structured and unstructured data regions:**

```c norun
#pragma omp target data map(to: a[0:n]) map(tofrom: b[0:n])   /* structured: for the block */
{
    #pragma omp target teams distribute parallel for            /* a, b present: no copies */
    for (int i = 0; i < n; i++) b[i] += a[i];
    #pragma omp target update from(b[0:n])                       /* copy b to the host now */
    print_checkpoint(b);
    #pragma omp target teams distribute parallel for
    for (int i = 0; i < n; i++) b[i] *= 2;
}                                                                /* b copied back, both freed */

#pragma omp target enter data map(to: a[0:n])                    /* unstructured: until exit */
/* ... any number of target regions, in any functions ... */
#pragma omp target exit data map(delete: a[0:n])
```

Unstructured mapping (`enter data` / `exit data`) suits data whose lifetime doesn't follow program blocks, such as arrays allocated in a constructor and freed in a destructor.

:::exercise The present table
Model OpenMP's mapping rules. `map_enter(d, p, bytes, to)` maps the object `p`: if it is already present, only its reference count increases; otherwise it is created with count 1, and if `to` is set, `bytes` are copied host → device. `map_exit(d, p, from)` decrements the count; when it reaches 0 the object is removed, and if `from` is set, its bytes are copied device → host first. Track the bytes copied in each direction in `h2d` and `d2h`. The starter copies on every enter and exit. Fix it.
```c starter
typedef struct { const void *host; long bytes; int refs; } Entry;
typedef struct { Entry e[16]; int n; long h2d, d2h; } Device;

static Entry *find(Device *d, const void *p) {
    for (int k = 0; k < d->n; k++) if (d->e[k].host == p) return &d->e[k];
    return 0;
}
void map_enter(Device *d, const void *p, long bytes, int to) {
    Entry *e = find(d, p);
    if (!e) { e = &d->e[d->n++]; e->host = p; e->bytes = bytes; e->refs = 0; }
    e->refs++;
    if (to) d->h2d += bytes;
}
void map_exit(Device *d, const void *p, int from) {
    Entry *e = find(d, p);
    if (!e) return;
    e->refs--;
    if (from) d->d2h += e->bytes;
    if (e->refs == 0) *e = d->e[--d->n];
}
```
```c solution
typedef struct { const void *host; long bytes; int refs; } Entry;
typedef struct { Entry e[16]; int n; long h2d, d2h; } Device;

static Entry *find(Device *d, const void *p) {
    for (int k = 0; k < d->n; k++) if (d->e[k].host == p) return &d->e[k];
    return 0;
}
void map_enter(Device *d, const void *p, long bytes, int to) {
    Entry *e = find(d, p);
    if (e) { e->refs++; return; }                     /* already present: no copy, even with to */
    e = &d->e[d->n++];
    e->host = p; e->bytes = bytes; e->refs = 1;       /* new mapping */
    if (to) d->h2d += bytes;                          /* copy in only when created */
}
void map_exit(Device *d, const void *p, int from) {
    Entry *e = find(d, p);
    if (!e) return;
    if (--e->refs > 0) return;                        /* still referenced: nothing happens */
    if (from) d->d2h += e->bytes;                     /* last reference: copy out ... */
    *e = d->e[--d->n];                                /* ... and remove the entry */
}
```
```c tests
int main(void) {
    static double a[1000], b[1000];
    Device d = {.n = 0, .h2d = 0, .d2h = 0};
    /* target data map(tofrom: a) { two target regions with map(tofrom: a) } */
    map_enter(&d, a, 8000, 1);
    for (int r = 0; r < 2; r++) { map_enter(&d, a, 8000, 1); map_exit(&d, a, 1); }
    map_exit(&d, a, 1);
    CHECK_INT(d.h2d, 8000);
    CHECK_INT(d.d2h, 8000);
    CHECK_INT(d.n, 0);
    /* enter data map(alloc: b); target map(from: b); exit data map(from: b) */
    map_enter(&d, b, 8000, 0);
    map_enter(&d, b, 8000, 0); map_exit(&d, b, 1);
    CHECK_INT(d.d2h, 8000);                           /* the inner exit didn't copy */
    map_exit(&d, b, 1);
    CHECK_INT(d.d2h, 16000);
    CHECK_INT(d.h2d, 8000);                           /* alloc never copies in */
    return CM_DONE();
}
```
- **L10** If the object is already present (an enclosing data region mapped it), entering only increments the reference count. No data moves, even if the map type is `to`: the device copy is assumed current. The starter copied 8000 bytes on every enter, as if each target region moved the array again.
- **L11–L13** A new entry starts with one reference; only then does `to` copy the host data in.
- **L18** Exiting with more references left does nothing at all: no copy back, no deallocation.
- **L19–L20** When the last reference goes, `from` copies the data back, and the entry is removed. With nested regions, data therefore moves once in each direction, at the outermost level; that's why a `target data` region around a loop of kernels saves all the intermediate transfers.
:::

## 12.4 Parallelism on the device

A GPU needs two levels of parallelism, which OpenMP expresses as:

| Construct | Creates / does | GPU mapping (typical) |
|---|---|---|
| `teams` | a **league** of teams that don't synchronise with each other | one team per thread block / workgroup |
| `distribute` | divides loop iterations among the **teams** | blocks of iterations per thread block |
| `parallel` | threads within each team | threads of a block |
| `for` | divides a team's iterations among its threads | |
| `simd` | SIMD lanes | often merged with threads (warps are SIMD) |

They combine into the standard idiom:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    const int n = 1 << 20;
    static float x[1 << 20], y[1 << 20];
    for (int i = 0; i < n; i++) { x[i] = 1.0f; y[i] = 2.0f; }
    #pragma omp target teams distribute parallel for simd map(to: x[0:n]) map(tofrom: y[0:n])
    for (int i = 0; i < n; i++)
        y[i] = 2.0f * x[i] + y[i];                       /* saxpy on the device */
    printf("y[0] = %g, y[n-1] = %g\n", y[0], y[n - 1]);
    return 0;
}
```

Clauses: `num_teams(k)` and `thread_limit(t)` on `teams`; `dist_schedule(static, chunk)` on `distribute`; `collapse(n)` to expose more iterations from nested loops; `reduction` works across teams and threads. OpenMP 5.0's `#pragma omp target teams loop` leaves the mapping of iterations to the compiler and is often the simplest and fastest choice on GPUs (it's what NVIDIA's compiler maps most directly to CUDA-like kernels).

Inside a target region, **synchronisation is limited**: threads of a team can use barriers, atomics and critical sections, but teams cannot synchronise with each other (except via atomics, carefully). Write kernels as independent iterations.

:::exercise Which team gets iteration i?
`#pragma omp distribute dist_schedule(static, chunk)` deals chunks of `chunk` iterations to the teams round-robin; with `chunk == 0` (no chunk) each team gets one contiguous block of nearly equal size (as the `static` loop schedule, GCC gives the first n mod T teams one extra iteration). Write `int team_of(int i, int n, int teams, int chunk)`. The tests compare it with what the runtime does (on the host fallback, with host teams).
```c starter
int team_of(int i, int n, int teams, int chunk) {
    if (chunk == 0) return i * teams / n;
    return i / chunk;
}
```
```c solution
int team_of(int i, int n, int teams, int chunk) {
    if (chunk > 0) return (i / chunk) % teams;        /* chunks dealt round-robin to the teams */
    int q = n / teams, r = n % teams;                 /* blocks of q+1 (first r teams) and q */
    if (i < r * (q + 1)) return i / (q + 1);
    return r + (i - r * (q + 1)) / q;
}
```
```c tests
#include <omp.h>
static int check(int n, int T, int chunk) {
    int owner[200], ok = 1;
    if (chunk == 0) {
        #pragma omp target teams num_teams(T) map(from: owner[0:n])
        #pragma omp distribute
        for (int i = 0; i < n; i++) owner[i] = omp_get_team_num();
    } else {
        #pragma omp target teams num_teams(T) map(from: owner[0:n])
        #pragma omp distribute dist_schedule(static, chunk)
        for (int i = 0; i < n; i++) owner[i] = omp_get_team_num();
    }
    int got = 0;
    #pragma omp target teams num_teams(T) map(tofrom: got)
    if (omp_get_team_num() == 0) got = omp_get_num_teams();
    if (got != T) return 1;                           /* runtime used fewer teams: skip the comparison */
    for (int i = 0; i < n; i++) if (team_of(i, n, T, chunk) != owner[i]) ok = 0;
    return ok;
}
int main(void) {
    CHECK(check(20, 4, 3));
    CHECK(check(100, 3, 7));
    CHECK(check(10, 4, 0));
    CHECK(check(103, 4, 0));
    CHECK_INT(team_of(19, 20, 4, 3), 2);
    CHECK_INT(team_of(9, 10, 4, 0), 3);
    return CM_DONE();
}
```
- **L2** With a chunk size, chunk number `i / chunk` goes to team `(i / chunk) mod teams`. The starter forgot the modulo and returned team numbers beyond the league.
- **L3–L5** Without a chunk, the iterations are split into one contiguous block per team; with GCC's rule the first `n mod teams` teams get ⌊n/teams⌋ + 1 iterations. The starter's `i * teams / n` gives the right block structure only when n is a multiple of the number of teams.
:::

:::exercise The lost result
`device_sum` adds up an array inside a target region. The starter maps the array but not the result: as a scalar, `s` is **firstprivate** in the target region, so the sum computed on the device is never copied back. Fix the clauses.
```c starter
double device_sum(const double *a, int n) {
    double s = 0;
    #pragma omp target map(to: a[0:n])
    #pragma omp parallel for reduction(+:s)
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
```
```c solution
double device_sum(const double *a, int n) {
    double s = 0;
    #pragma omp target map(to: a[0:n]) map(tofrom: s)     /* the result must come back */
    #pragma omp parallel for reduction(+:s)
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
```
```c tests
int main(void) {
    double a[1000];
    for (int i = 0; i < 1000; i++) a[i] = i + 1;
    CHECK_DBL(device_sum(a, 1000), 500500, 1e-9);
    CHECK_DBL(device_sum(a, 10), 55, 1e-12);
    return CM_DONE();
}
```
- **L3** Scalars used in a target region are firstprivate by default: the device gets a copy of `s` (0), the reduction accumulates into that copy, and nothing is copied back, so the function returned 0. `map(tofrom: s)` maps the scalar both ways. (On the combined construct `target teams distribute parallel for reduction(+:s)`, OpenMP 5.0 maps the reduction variable `tofrom` automatically; on a separate `target` around a `parallel for` it doesn't.)
:::

## 12.5 Functions and global variables on the device

Functions called inside target regions must be compiled for the device: `#pragma omp declare target` … `#pragma omp end declare target` around their definitions (or `declare target(func)`, or `declare target enter(func)` in 5.2). Compilers often do this automatically for functions defined in the same file, but explicit declarations are needed across files. Global variables used on the device need the same declaration; they then exist in both host and device memory, and `target update` synchronises them. `device_type(nohost|host|any)` controls where a function is compiled.

```c
#include <stdio.h>

#pragma omp declare target
static double weight[4] = {0.1, 0.2, 0.3, 0.4};         /* exists on host and device */
static double apply(double x, int k) { return weight[k % 4] * x; }
#pragma omp end declare target

int main(void) {
    double out[8];
    #pragma omp target teams distribute parallel for map(from: out)
    for (int i = 0; i < 8; i++) out[i] = apply(10.0, i);
    for (int i = 0; i < 8; i++) printf("%g ", out[i]);
    printf("\n");
    return 0;
}
```

## 12.6 Device memory and pointers

For full control, allocate device memory directly:

| Routine | Purpose |
|---|---|
| `omp_target_alloc(bytes, dev)` / `omp_target_free(p, dev)` | allocate device memory; returns a **device pointer** |
| `omp_target_memcpy(dst, src, bytes, dst_off, src_off, dst_dev, src_dev)` | copy between host and device or between devices (also `_rect` for sub-arrays, `_async` in 5.1) |
| `omp_target_is_present(p, dev)` | is host object `p` mapped? |
| `omp_target_associate_ptr` / `disassociate_ptr` | register a device buffer as the mapping of a host object |
| `omp_get_mapped_ptr(p, dev)` (5.1) | the device address of a mapped host object |

Device pointers are passed into target regions with **`is_device_ptr(p)`**. Conversely, **`use_device_ptr(p)`** / **`use_device_addr(a)`** on a `target data` region give the host code the device address of mapped data, which is how you pass OpenMP-managed arrays to CUDA/HIP libraries (cuBLAS, rocFFT, …) or to GPU-aware MPI (Module 23).

## 12.7 Asynchronous offloading

Target constructs (and `target enter/exit data`, `target update`) accept `nowait` and `depend`: they become **tasks** that run asynchronously, ordered by their dependences. This lets the host continue working and overlaps transfers with computation:

```c norun
#pragma omp parallel
#pragma omp single
for (int b = 0; b < nblocks; b++) {
    #pragma omp target enter data map(to: x[b*bs:bs]) depend(out: x[b*bs]) nowait
    #pragma omp target teams distribute parallel for depend(inout: x[b*bs]) nowait
    for (int i = b*bs; i < (b+1)*bs; i++) x[i] = f(x[i]);
    #pragma omp target exit data map(from: x[b*bs:bs]) depend(in: x[b*bs]) nowait
}   /* block b+1 is copied in while block b is computed: a pipeline */
```

On real hardware these map onto CUDA/HIP **streams**; the copies need page-locked host memory to be truly asynchronous (`omp_alloc` with the `omp_atk_pinned` trait).

## 12.8 Unified shared memory

`#pragma omp requires unified_shared_memory` declares that the program needs host and device to share one address space: pointers are valid on both sides and maps become optional (they still help performance by prefetching). Hardware with coherent shared memory (AMD MI300A, NVIDIA Grace Hopper, or managed memory on other GPUs with page migration) supports it; elsewhere the program refuses to run. It simplifies porting codes with complex pointer-based data structures enormously, at the price of performance surprises when pages migrate on demand.

## 12.9 Performance on GPUs

1. **Minimise host-device transfers.** Keep data resident in `target data` regions or with `enter/exit data` for the whole computation; copy back only what the host needs, when it needs it (`target update`).
2. **Expose enough parallelism.** Use `collapse` on nested loops; 10⁵–10⁷ iterations per kernel keep a big GPU busy.
3. **Coalesced access**: consecutive threads should access consecutive addresses (the innermost, distributed index should be the contiguous one). Structure-of-arrays layouts help, exactly as for SIMD.
4. **Avoid kernel-launch overheads**: each target region costs ~5–20 µs to launch; fuse small kernels, and don't launch one per tiny loop.
5. **Avoid host-device synchronisation** inside time loops: a reduction result that the host reads (`diff` in the project) forces a round trip each iteration; check convergence every k iterations instead.
6. **Profile**: `nsys` and `ncu` (NVIDIA), `rocprof`/Omniperf (AMD), `unitrace`/VTune (Intel), with `LIBOMPTARGET_INFO=-1` (LLVM-based compilers) printing every mapping and kernel launch.

**Compilers**: GCC (`-fopenmp -foffload=nvptx-none` or `amdgcn-amdhsa`, if built with offload support), Clang (`-fopenmp --offload-arch=sm_90` or `gfx90a`), NVIDIA `nvc -mp=gpu -gpu=cc90`, AMD `amdclang -fopenmp --offload-arch=gfx942`, Intel `icx -fiopenmp -fopenmp-targets=spir64`, HPE Cray `cc -fopenmp` with the accelerator module loaded. Performance of the same OpenMP code varies noticeably between compilers; try more than one.

**Alternatives**: **OpenACC** (directive-based, GPU-first, mature in NVIDIA's and HPE's compilers: `#pragma acc parallel loop`, `#pragma acc data copyin(…)`), **CUDA** and **HIP** (explicit kernels and memory management; the most control and the most code), **SYCL** and Kokkos (C++ abstractions over all backends), and standard-language parallelism (C++ `std::execution::par`, Fortran `do concurrent`) with GPU-enabled compilers. OpenMP's `interop` construct (5.1) lets OpenMP code share streams and contexts with CUDA, HIP or SYCL.

## Review quiz

:::quiz single
A program offloads a loop with `#pragma omp target` followed by a plain `for` loop (no other directives). On a GPU, what happens?
- [ ] The loop runs in parallel over all GPU threads
- [x] The loop runs serially on a single GPU thread
- [ ] It doesn't compile
- [ ] It runs on the host
> `target` only moves execution to the device; `teams distribute parallel for` (or `loop`) is needed to use its parallelism.
:::

:::quiz multi
Which are the default (implicit) data-mapping behaviours in a target region?
- [x] A scalar variable is firstprivate
- [x] A fixed-size array is mapped tofrom
- [ ] A pointer's pointed-to array is copied automatically with its full length
- [x] A variable in a reduction on a combined target construct is mapped tofrom (OpenMP 5.0)
> Pointers are treated as zero-length array sections: map the data explicitly with `p[0:n]`.
:::

:::quiz single
Inside `#pragma omp target data map(tofrom: a[0:n])`, the host changes `a` and then runs `#pragma omp target map(to: a[0:n])`. Does the device see the host's change?
- [ ] Yes, `to` always copies
- [x] No: `a` is already present, so the nested map only increments its reference count; use `target update to(a[0:n])` or `map(always, to: …)`
- [ ] Yes, the runtime detects the change
- [ ] The program fails
> The reference-counting rule: copies happen only when an object enters or leaves the device data environment.
:::

:::quiz single
Why can mapping arrays inside a loop that launches a kernel per iteration make a GPU code slower than the CPU version?
- [ ] GPUs can't access arrays
- [x] Every iteration copies the arrays across the host-device link (tens of GB/s), which can take far longer than the kernel (TB/s memory)
- [ ] Mapping disables parallelism
- [ ] It doesn't: mapping is free
> Keep data resident with target data or enter/exit data.
:::

:::quiz multi
Which statements about `teams` are true?
- [x] Teams in a league can't synchronise with each other through barriers
- [x] `distribute` divides iterations among the teams
- [x] `num_teams` and `thread_limit` hint at the league size and threads per team
- [ ] All threads of all teams can share one barrier
> On GPUs, teams typically map to independent thread blocks.
:::

:::quiz single
What does `OMP_TARGET_OFFLOAD=MANDATORY` do?
- [ ] Makes every loop run on the GPU
- [x] Makes the program fail instead of silently running target regions on the host when no device is usable
- [ ] Disables host fallback for parallel regions
- [ ] Forces unified memory
> A silently falling-back production run can be 100 times slower than expected; MANDATORY turns that into an error.
:::

:::quiz single
Which clause passes a pointer obtained from `omp_target_alloc` into a target region?
- [ ] `map(to: p)`
- [x] `is_device_ptr(p)`
- [ ] `use_device_ptr(p)`
- [ ] `firstprivate(p)` is not allowed
> `use_device_ptr` goes the other way: it gives host code the device address of mapped data.
:::

:::quiz multi
Which practices help GPU performance with OpenMP offloading?
- [x] `collapse(2)` on a doubly nested loop of 1000 × 1000 iterations
- [x] Making consecutive threads access consecutive array elements
- [ ] Launching a separate target region for every 100-element loop
- [x] Checking a convergence criterion every 10 iterations instead of every iteration
> Small kernels pay launch overhead; reading results on the host forces synchronisation.
:::

:::quiz single
What is the main use of `use_device_addr` / `use_device_ptr` on `target data`?
- [ ] Allocating device memory
- [x] Obtaining device addresses of mapped data, e.g. to pass them to a CUDA/HIP library or GPU-aware MPI
- [ ] Mapping pointers inside a target region
- [ ] Freeing device memory
> They bridge OpenMP-managed data and other GPU software.
:::

:::quiz multi
`#pragma omp target ... nowait depend(...)` makes the target region:
- [x] a deferrable task that the host doesn't wait for
- [x] ordered with respect to other tasks by its dependences
- [ ] run on the host
- [x] able to overlap with transfers or other kernels
> Asynchronous offload is task-based.
:::

:::quiz single
On which system does `#pragma omp requires unified_shared_memory` work naturally, without page migration tricks?
- [ ] A PCIe GPU without managed memory support
- [x] An APU such as AMD MI300A where CPU and GPU share the same physical memory
- [ ] Any CPU-only node
- [ ] None
> Coherent shared memory makes host pointers valid on the device.
:::

:::quiz single
A team's threads on a GPU are usually executed in groups of 32 or 64 in lockstep. What does that imply for branches in a kernel?
- [ ] Nothing
- [x] If threads of the same group take different branches, both paths are executed one after the other with some lanes masked: divergence costs performance
- [ ] Branches are not allowed
- [ ] Each thread gets its own instruction stream with no cost
> Like SIMD lanes on a CPU, GPU warps prefer uniform control flow.
:::

## Challenge questions

1. **How much faster can it be?** A kernel reads two arrays and writes one, each 1 GB, and does 2 FLOP per element (double precision). Compare the time on an H100 (3.3 TB/s) including PCIe 4.0 transfers (25 GB/s) with a CPU socket (0.4 TB/s).

:::answer Answer
The kernel moves 3 GB: on the H100, 3 GB / 3.3 TB/s ≈ 0.9 ms (memory-bound: 2 FLOP per 24 bytes). Transfers: 2 GB in and 1 GB out over PCIe at 25 GB/s ≈ 120 ms. On the CPU: 3 GB / 0.4 TB/s = 7.5 ms. So with transfers, the GPU version takes ≈ 121 ms, 16 times **slower** than the CPU; without transfers (data resident on the GPU, as part of a longer computation) it's 8 times faster than the CPU. Offloading pays only when data stays on the device across many kernels, or when each transfer is followed by a lot of computation.
:::

2. **Porting a time loop.** A CPU code runs `for (step…) { compute_flux(u, f); update(u, f); if (step % 100 == 0) write_output(u); }`. Describe how to offload it efficiently.

:::answer Answer
Map `u` and `f` once before the time loop: `#pragma omp target enter data map(to: u[0:n]) map(alloc: f[0:n])` (f is only a temporary: no need to copy it). Offload both kernels with `target teams distribute parallel for` (or `teams loop`) using the present data (no map clauses needed, or `map(present: …)` in 5.1 to assert presence). Every 100 steps, `#pragma omp target update from(u[0:n])` and write the output on the host (or, better, overlap: update asynchronously with `nowait` into a separate host buffer while computation continues). After the loop: `#pragma omp target exit data map(from: u[0:n]) map(delete: f[0:n])`. Check with `OMP_TARGET_OFFLOAD=MANDATORY` and a profiler that no other transfers happen.
:::

3. **Reductions on GPUs.** Why can a `reduction(+:s)` on a target loop give slightly different results from the CPU version, and from run to run?

:::answer Answer
On the GPU, the reduction is computed hierarchically: partial sums per thread, per warp (with shuffle instructions), per team, then across teams (often with atomics or a second kernel). The order of additions differs from the CPU's, so the rounding differs; when the final combination across teams uses atomic additions, the order depends on which team finishes first, so the result can even vary between runs. Reproducible results require a deterministic reduction tree (e.g. writing per-team partial sums to an array and summing them in a fixed order).
:::

## Plan your project: a Jacobi solver on the device

Solve Laplace's equation on a 512 × 512 grid (top edge held at 1, the others at 0) with 200 Jacobi sweeps, each a target kernel `target teams distribute parallel for collapse(2) reduction(max:diff)`. Compare two data strategies:

- **Version 1**: map both arrays to and from the device around every sweep (`target enter data map(to:…)` / `target exit data map(from:…)`), as a naive port does;
- **Version 2**: one `target data map(tofrom:…)` region around the whole iteration loop.

Report whether target regions really ran on a device, the time of each version, the volume of host-device traffic each implies, and a check value of the solution (identical for both).

**Design decisions**

- The kernel writes `unew` from `u`; after each sweep swap the two **host** pointers. Because both arrays are mapped, the swapped pointers still find their device copies (the present table is keyed by host address).
- `diff` is a reduction on the combined construct, mapped `tofrom` implicitly, so the host gets the maximum change of each sweep. (On a real GPU this read is a synchronisation point each sweep; the extensions remove it.)
- Compute the transfer volume from the mapping rules: version 1 moves both arrays in both directions every sweep; version 2 once each way.

**Milestones**: (1) a CPU Jacobi with the reduction; (2) the device check (`omp_is_initial_device` inside a target region); (3) version 1; (4) version 2; (5) the comparison and the transfer estimate.

**Extensions**: run on a real GPU (any cluster with an OpenMP-offload compiler) and compare with the CPU; check convergence every 10 sweeps; replace the kernel with `target teams loop`; overlap the boundary update with the interior computation using `nowait` and `depend`.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 512                                     /* grid of N x N points */
#define ITERS 200

/* one Jacobi sweep on the device: unew = average of the four neighbours of u */
static double sweep(const double *u, double *unew) {
    double diff = 0;
    #pragma omp target teams distribute parallel for collapse(2) reduction(max:diff)
    for (int i = 1; i < N - 1; i++)
        for (int j = 1; j < N - 1; j++) {
            double v = 0.25 * (u[(i - 1) * N + j] + u[(i + 1) * N + j] + u[i * N + j - 1] + u[i * N + j + 1]);
            diff = fmax(diff, fabs(v - u[i * N + j]));
            unew[i * N + j] = v;
        }
    return diff;
}

static void init(double *u, double *unew) {
    for (int k = 0; k < N * N; k++) u[k] = unew[k] = 0;
    for (int j = 0; j < N; j++) u[j] = unew[j] = 1.0;            /* top edge held at 1, others at 0 */
}

int main(void) {
    double *u = malloc(N * N * sizeof(double)), *unew = malloc(N * N * sizeof(double));
    int on_host = 1;
    #pragma omp target map(from: on_host)
    on_host = omp_is_initial_device();
    printf("devices available: %d; target regions run on the %s\n\n", omp_get_num_devices(), on_host ? "HOST (fallback)" : "DEVICE");

    /* version 1: both arrays copied to the device and back around every sweep */
    init(u, unew);
    double t0 = omp_get_wtime(), diff = 0;
    for (int it = 0; it < ITERS; it++) {
        #pragma omp target enter data map(to: u[0:N*N], unew[0:N*N])
        diff = sweep(u, unew);
        #pragma omp target exit data map(from: u[0:N*N], unew[0:N*N])
        double *t = u; u = unew; unew = t;
    }
    double t1 = omp_get_wtime() - t0;
    double centre1 = u[8 * N + N / 2];

    /* version 2: data stays on the device for all iterations */
    init(u, unew);
    t0 = omp_get_wtime();
    #pragma omp target data map(tofrom: u[0:N*N], unew[0:N*N])
    {
        for (int it = 0; it < ITERS; it++) {
            diff = sweep(u, unew);                  /* u and unew are already present: no copies */
            double *t = u; u = unew; unew = t;      /* swapping host pointers: both arrays are mapped */
        }
    }
    double t2 = omp_get_wtime() - t0;
    double centre2 = u[8 * N + N / 2];

    double mb = 2.0 * N * N * sizeof(double) / 1e6;  /* both arrays, one direction */
    printf("version 1 (map every iteration): %.3f s, %7.1f MB host<->device, u(8, N/2) = %.6f\n", t1, 2 * mb * ITERS, centre1);
    printf("version 2 (target data region):  %.3f s, %7.1f MB host<->device, u(8, N/2) = %.6f\n", t2, 2 * mb, centre2);
    printf("last max change %.2e\n", diff);
    printf("\nat 25 GB/s (PCIe 4.0 x16) the transfers alone would take %.3f s vs %.4f s\n",
           2 * mb * ITERS / 25e3, 2 * mb / 25e3);
    free(u); free(unew);
    return 0;
}
```
- **L6–L7** Grid size and the number of sweeps.
- **L10–L20** One sweep as a target kernel. `teams distribute parallel for collapse(2)` spreads all (N−2)² interior points over teams and threads; the `max` reduction finds the largest change. The arrays are used through pointers, so they must be present on the device (mapped by the caller).
- **L22–L25** Initial state: zero everywhere, 1 on the top row of both arrays (the boundary is never updated).
- **L29–L32** Where do target regions run? `omp_is_initial_device()` returns 1 on the host.
- **L34–L44** Version 1: around each sweep, map both arrays to the device and back. With no enclosing data region, every `enter data` copies in and every `exit data` copies out: the naive port.
- **L46–L57** Version 2: the arrays enter the device once; inside, the sweeps find them present (no copies), and the pointer swap is fine because both host arrays are mapped. At the end of the region they are copied back once.
- **L59–L64** The transfer volume implied by each version and the time those transfers alone would take over a 25 GB/s PCIe link.

Output on the course's runner:

```text
devices available: 0; target regions run on the HOST (fallback)

version 1 (map every iteration): 0.226 s,  1677.7 MB host<->device, u(8, N/2) = 0.424324
version 2 (target data region):  0.793 s,     8.4 MB host<->device, u(8, N/2) = 0.424324
last max change 1.21e-03

at 25 GB/s (PCIe 4.0 x16) the transfers alone would take 0.067 s vs 0.0003 s
```

**What ran where**: the runner has no GPU, so every target region ran on the host. Both versions computed exactly the same solution (u = 0.424324 at the check point), which confirms that the mapping logic is correct: version 2's pointer swaps inside the data region work because both arrays are mapped.

**The times mean nothing here**: on the host there is no separate memory, so maps copy nothing, and the two versions differ only by the runner's noise (0.23 s vs 0.79 s on this run; on another dedicated 2-core machine 0.37 s vs 0.35 s). That is exactly why `OMP_TARGET_OFFLOAD=MANDATORY` matters in practice: a code that silently falls back to the host still produces correct results.

**The traffic is the real result.** Version 1 moves 1678 MB across the host-device link (both 2 MiB arrays, in and out, 200 times); version 2 moves 8.4 MB (once in, once out). Over PCIe 4.0 that is 67 ms against 0.3 ms. On an H100, one sweep of this 512 × 512 grid reads and writes about 4 MB and takes a few microseconds, so 200 sweeps take about 1 ms of kernel time: version 1 would spend **98% of its time copying**, version 2 almost none. For a bigger grid the ratio stays the same: per sweep, version 1 copies 4× the data the kernel itself touches, at 1/100 of the device's memory bandwidth.

**Next steps on a real system**: compile with an offloading compiler (for example `nvc -mp=gpu` or `clang -fopenmp --offload-arch=…`), run with `OMP_TARGET_OFFLOAD=MANDATORY`, and profile (`nsys profile ./jacobi`) to see the memcpy and kernel timeline of both versions.
:::
