---
title: "Why Parallel Computing: From One Core to a Supercomputer"
part: Part I · Foundations of Parallel Computing
focus: ★★★ Core
time: 10 h
summary: Why every fast computer is a parallel computer, and what the hardware looks like at each level. The end of single-core speed-ups (the power wall); what happens inside one core (pipelines, superscalar and out-of-order execution, latency versus throughput, FMA and SIMD units, peak FLOP/s); the memory hierarchy (registers, caches, cache lines, DRAM, the memory wall, locality); multicore and NUMA nodes and cache coherence; clusters, interconnects and supercomputers; and the programming models (OpenMP, MPI, hybrid, accelerators) that the rest of the course teaches. Project: a benchmark that measures your machine's arithmetic throughput, cache hierarchy, memory latency and bandwidth.
---

This course teaches you to write programs that use many processors at once: the cores of one machine with **OpenMP**, and many machines with **MPI**. Before writing any parallel code, you need a picture of the hardware, because parallel performance is almost always explained by it: how many operations a core can do per cycle, how fast data arrives from memory, and how expensive it is to move data between cores and between machines. This module builds that picture, measures it, and introduces the programming models.

Everything in this course runs in your browser. OpenMP programs compile with gcc and run on a shared cloud machine with **2 cores** (always correct, but its timings are noisy and parallel speedups there are unreliable: for performance studies, rerun the course's programs on your own machine or cluster). MPI programs run as several real processes that exchange real messages. Press **▶ Run** on any example; edit it with **✎ Edit**.

## 1.1 The end of free speed

From the 1970s to about 2004, programs got faster every year without anyone changing them: each processor generation ran at a higher clock frequency. Two trends made this possible:

- **Moore's law**: the number of transistors that fit on a chip doubles roughly every two years.
- **Dennard scaling**: as transistors shrink, their voltage and current shrink with them, so the **power per unit area stays constant**. Smaller transistors could switch faster at the same power density.

Dennard scaling stopped working around 2005. Leakage current no longer falls with size, so higher frequencies make chips too hot to cool: dynamic power grows roughly as *P ∝ C·V²·f*, and since the voltage *V* can no longer be lowered, power grows in proportion to the frequency (and frequency increases also need higher voltages, making it worse). This is the **power wall**. Clock frequencies have stayed around 2–5 GHz ever since.

Moore's law, however, continued (more slowly), so chip makers spent the extra transistors on **more cores** and **wider vector units** instead of faster ones. A 2025 server processor has 64–192 cores, each able to do 16–32 double-precision operations per cycle. The consequence:

> A single-threaded, scalar program uses well under 1% of a modern server's arithmetic capability.

The extra performance exists only for programs written to use it, which means programs that are **parallel**. That's the subject of this course.

:::figure Clock frequency stopped rising around 2005; the core count took over.
<svg viewBox="0 0 640 230" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="11">
<line x1="50" y1="200" x2="620" y2="200" stroke="currentColor" opacity=".4"/><line x1="50" y1="20" x2="50" y2="200" stroke="currentColor" opacity=".4"/>
<text x="50" y="216" text-anchor="middle" fill="currentColor">1985</text><text x="192" y="216" text-anchor="middle" fill="currentColor">1995</text><text x="335" y="216" text-anchor="middle" fill="currentColor">2005</text><text x="477" y="216" text-anchor="middle" fill="currentColor">2015</text><text x="620" y="216" text-anchor="middle" fill="currentColor">2025</text>
<path d="M50,192 L120,182 L192,150 L263,90 L310,55 L335,48 L400,46 L477,44 L550,40 L620,38" fill="none" stroke="#d9534f" stroke-width="3"/>
<text x="300" y="40" fill="#d9534f" font-weight="bold">clock frequency (MHz, log scale: 16 → 5000)</text>
<path d="M50,195 L300,195 L335,190 L400,175 L477,140 L550,105 L620,70" fill="none" stroke="#4c8bf5" stroke-width="3"/>
<text x="470" y="95" fill="#4c8bf5" font-weight="bold">cores per chip (1 → 192)</text>
<line x1="335" y1="20" x2="335" y2="200" stroke="currentColor" stroke-dasharray="4 4" opacity=".5"/><text x="340" y="190" fill="currentColor" opacity=".8">end of Dennard scaling</text>
</svg>
:::

:::quiz single
Why did processor clock frequencies stop increasing around 2005?
- [ ] Transistors stopped getting smaller
- [x] Power density: without voltage reductions, higher frequencies make chips too hot to cool
- [ ] Software could not use faster clocks
- [ ] Memory became faster than processors
> Moore's law (more transistors) continued; Dennard scaling (constant power density) ended. Heat, not transistor count, limits frequency.
:::

:::quiz multi
How did chip makers use the extra transistors after the power wall?
- [x] More cores per chip
- [x] Wider SIMD (vector) units
- [x] Larger caches
- [ ] Much higher clock frequencies
> All three increase throughput at a moderate frequency. None of them helps a program that isn't written to use them (caches partly excepted).
:::

## 1.2 Inside one core: latency, throughput and SIMD

A modern core is itself highly parallel, even when it runs one thread:

- **Pipelining**: an instruction passes through many stages (fetch, decode, execute, write back). A floating-point multiply-add takes about **4 cycles of latency**, but a new one can **start every cycle**.
- **Superscalar execution**: there are several execution units, typically **2 FMA units** for floating point, plus integer, load and store units, so several instructions start per cycle.
- **Out-of-order execution**: the core looks ahead through a window of a few hundred instructions and runs any whose inputs are ready, hiding latencies.
- **SIMD** (single instruction, multiple data): one vector instruction operates on several numbers at once. Register widths: SSE 128 bits (2 doubles), AVX/AVX2 256 bits (4 doubles), AVX-512 512 bits (8 doubles), Arm SVE 128–2048 bits.
- **FMA** (fused multiply-add): *a·b + c* in one instruction, counted as 2 floating-point operations (FLOP).

So the **peak** floating-point rate of a core is

*peak FLOP/s = frequency × FMA units × 2 (multiply + add) × SIMD width (numbers per vector)*

For example, a 3 GHz core with two 256-bit FMA units: 3·10⁹ × 2 × 2 × 4 = **48 GFLOP/s** in double precision. A 64-core chip: 3 TFLOP/s.

Reaching this peak requires **independent** work. If every operation needs the result of the previous one, the core waits out the full latency each time. The next program measures this: one chain of dependent multiply-adds, then 16 independent chains (which the compiler also vectorises).

```c perf
#include <stdio.h>
#include <omp.h>

int main(void) {
    const long n = 100000000;
    double x = 1.0;
    double t0 = omp_get_wtime();
    for (long i = 0; i < n; i++) x = x * 0.999999 + 1e-7;   /* each step waits for the previous one */
    double t1 = omp_get_wtime() - t0;

    double y[16];
    for (int k = 0; k < 16; k++) y[k] = 1.0 + k;
    t0 = omp_get_wtime();
    for (long i = 0; i < n / 16; i++)
        for (int k = 0; k < 16; k++) y[k] = y[k] * 0.999999 + 1e-7;   /* 16 independent chains */
    double t2 = omp_get_wtime() - t0;

    double s = x;
    for (int k = 0; k < 16; k++) s += y[k];
    printf("dependent chain : %.2f ns per operation\n", t1 / n * 1e9);
    printf("independent     : %.2f ns per operation (%.1fx faster)\n", t2 / n * 1e9, t1 / t2);
    printf("(checksum %.3f)\n", s);
    return 0;
}
```

The same number of operations runs several times faster when they are independent. This is the first lesson of performance: **latency is hidden by having enough independent work in flight**, both inside a core (instruction-level parallelism) and across cores (thread-level parallelism) and machines.

:::quiz single
A 2.5 GHz core has two FMA units, each operating on 512-bit vectors (8 doubles). What is its peak double-precision rate?
- [ ] 20 GFLOP/s
- [ ] 40 GFLOP/s
- [x] 80 GFLOP/s
- [ ] 160 GFLOP/s
> 2.5·10⁹ × 2 units × 2 FLOP per FMA × 8 doubles = 80 GFLOP/s.
:::

:::quiz multi
Why does a loop like `x = x * a + b` (repeated n times) run far below peak?
- [x] Each iteration needs the previous result, so the core waits out the FMA latency every time
- [x] It cannot be vectorised: there is only one value to work on at each step
- [ ] Multiplication is slower than addition
- [ ] The loop counter takes most of the time
> A single dependency chain runs at one result per latency (about 4 cycles), using one lane of one unit: a small fraction of peak.
:::

:::exercise Peak floating-point performance
Write `double peak_gflops(int cores, double ghz, int fma_units, int vector_bits, int precision_bits)` returning the theoretical peak in GFLOP/s: cores × frequency × FMA units × 2 × (numbers per vector), where numbers per vector = `vector_bits / precision_bits` (64 for double, 32 for single).
```c starter
double peak_gflops(int cores, double ghz, int fma_units, int vector_bits, int precision_bits) {
    return cores * ghz * fma_units * (vector_bits / precision_bits);
}
```
```c solution
double peak_gflops(int cores, double ghz, int fma_units, int vector_bits, int precision_bits) {
    int lanes = vector_bits / precision_bits;   /* numbers in one vector register */
    return cores * ghz * fma_units * 2.0 * lanes;   /* an FMA counts as 2 operations */
}
```
```c tests
int main(void) {
    CHECK_DBL(peak_gflops(1, 3.0, 2, 256, 64), 48.0, 1e-9);        /* one AVX2 core, double */
    CHECK_DBL(peak_gflops(1, 3.0, 2, 256, 32), 96.0, 1e-9);        /* single precision: twice the lanes */
    CHECK_DBL(peak_gflops(64, 2.5, 2, 512, 64), 5120.0, 1e-9);     /* a 64-core AVX-512 chip */
    CHECK_DBL(peak_gflops(1, 2.0, 1, 64, 64), 4.0, 1e-9);          /* scalar FMA: still 2 FLOP/cycle */
    return CM_DONE();
}
```
- **L2** A vector register holds `vector_bits / precision_bits` numbers: 4 doubles in a 256-bit AVX register, 8 floats.
- **L3** Each FMA unit completes one fused multiply-add per cycle per lane, and an FMA counts as **2** floating-point operations (one multiply, one add). The starter forgot this factor of 2, so it computed the rate of fused instructions, not of FLOP. Vendor data sheets always count an FMA as 2, so you must too when comparing with them.
:::

## 1.3 The memory hierarchy

Arithmetic is cheap; **moving data is expensive**. A core can do dozens of operations in the time one number arrives from main memory, so processors have a hierarchy of ever larger, ever slower memories:

| Level | Typical size | Latency | Bandwidth (one core) |
|---|---|---|---|
| registers | ~200 values | 0 cycles | — |
| L1 cache | 32–48 KiB per core | ~4 cycles (1 ns) | ~100–200 GB/s |
| L2 cache | 0.5–2 MiB per core | ~12–15 cycles (4 ns) | ~50–100 GB/s |
| L3 cache | 16–512 MiB per chip, shared | ~40–60 cycles (15 ns) | ~20–40 GB/s |
| DRAM (main memory) | 16 GiB – 2 TiB per node | ~250 cycles (80–120 ns) | ~10–20 GB/s per core, 100–500 GB/s per socket |

Caches work in units of **cache lines**: 64 consecutive bytes (on almost all CPUs). Reading one byte brings its whole line into the cache. Two kinds of locality make caches effective:

- **Spatial locality**: after using an element you soon use its neighbours (same line, already loaded). Walking through an array with stride 1 uses every byte of every line; with a stride of 8 doubles it uses one double per line and wastes 7/8 of the memory traffic.
- **Temporal locality**: data used once is soon used again, while it's still in the cache.

Hardware **prefetchers** detect regular access patterns and fetch lines before they are requested, so streaming through an array runs at full bandwidth while random accesses pay the full latency.

The gap between processor speed and memory speed is called the **memory wall**: it keeps growing because the number of cores grows faster than memory bandwidth. A useful number for a machine is its **machine balance**: peak FLOP/s divided by memory bandwidth in bytes/s. For a typical server node it is around 10–20 FLOP per byte. A loop that does less arithmetic than that per byte it moves (and most loops do: adding two arrays is 1 FLOP per 24 bytes) is limited by memory bandwidth, not by arithmetic. Module 2 turns this into the **roofline model**.

:::figure The memory hierarchy: each level is larger and slower than the one above.
<svg viewBox="0 0 640 220" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12">
<polygon points="320,10 360,50 280,50" fill="#d9534f"/><text x="370" y="38" fill="currentColor">registers · 0 cycles</text>
<polygon points="280,52 360,52 400,92 240,92" fill="#f2a93b"/><text x="410" y="78" fill="currentColor">L1 · 32–48 KiB · ~4 cycles</text>
<polygon points="240,94 400,94 440,134 200,134" fill="#3fb57a"/><text x="450" y="120" fill="currentColor">L2 · ~1 MiB · ~14 cycles</text>
<polygon points="200,136 440,136 480,176 160,176" fill="#4c8bf5"/><text x="490" y="162" fill="currentColor">L3 · tens of MiB · ~50 cycles</text>
<polygon points="160,178 480,178 520,214 120,214" fill="#9b6fd6"/><text x="530" y="202" fill="currentColor">DRAM · GiB–TiB · ~300 cycles</text>
<text x="20" y="30" fill="currentColor" opacity=".7">fast, small</text><text x="20" y="205" fill="currentColor" opacity=".7">slow, large</text>
</svg>
:::

:::quiz single
A loop reads `a[i * 8]` for i = 0, 1, 2, … where `a` is an array of `double`. What fraction of the bytes brought from memory does it use?
- [ ] All of them
- [ ] 1/2
- [x] 1/8
- [ ] 1/64
> Each 64-byte line holds 8 doubles; a stride of 8 doubles touches one double per line and uses 8 of every 64 bytes loaded.
:::

:::quiz multi
Which statements about caches are true?
- [x] Data moves between memory and caches in whole cache lines (typically 64 bytes)
- [x] Hardware prefetchers make regular (streaming) access patterns fast
- [x] Random accesses to a large array pay roughly the full DRAM latency each time
- [ ] The programmer must explicitly copy data into the L1 cache
> CPU caches are managed by hardware (unlike GPU shared memory). The programmer controls only the access pattern, which decides whether the caches help.
:::

:::exercise Counting cache lines
A program reads `n` elements of `elem_bytes` bytes each, starting at byte address 0, with a distance of `stride` elements between consecutive reads (so element *k* is at byte `k * stride * elem_bytes`). Write `long lines_touched(long n, long stride, int elem_bytes)` returning the number of **distinct** 64-byte cache lines touched. Assume each element lies entirely inside one line (element sizes divide 64).
```c starter
long lines_touched(long n, long stride, int elem_bytes) {
    return n * elem_bytes / 64;
}
```
```c solution
long lines_touched(long n, long stride, int elem_bytes) {
    if (n <= 0) return 0;
    long step = stride * elem_bytes;              /* bytes between consecutive reads */
    if (step >= 64) return n;                     /* every read is in a new line */
    long last = (n - 1) * step;                   /* address of the last element read */
    return last / 64 + 1;                         /* lines 0 .. last/64, all touched */
}
```
```c tests
int main(void) {
    CHECK_INT(lines_touched(8, 1, 8), 1);           /* 8 doubles fill exactly one line */
    CHECK_INT(lines_touched(9, 1, 8), 2);
    CHECK_INT(lines_touched(1000, 1, 8), 125);
    CHECK_INT(lines_touched(1000, 8, 8), 1000);     /* stride 8 doubles: one line per element */
    CHECK_INT(lines_touched(1000, 2, 8), 250);      /* stride 2: four elements per line */
    CHECK_INT(lines_touched(100, 16, 4), 100);      /* stride 64 bytes */
    CHECK_INT(lines_touched(1, 1, 4), 1);
    CHECK_INT(lines_touched(0, 1, 8), 0);
    return CM_DONE();
}
```
- **L2** No reads, no lines.
- **L3** The distance in bytes between consecutive reads.
- **L4** If the step is at least a line, no two reads share a line: one line per element, so a large stride costs `n` full lines of traffic for `n` elements. The starter computed the bytes *used*, divided by 64, which is the answer only for stride 1 and silently ignores the wasted bytes of strided access.
- **L5–L6** Otherwise the reads cover the addresses 0 … `last` with no gaps larger than a line, so every line from 0 to `last / 64` is touched.
:::

:::exercise Little's law: how much must be in flight?
To sustain a bandwidth *B* when each request takes latency *L* to complete, a processor must keep *B × L* bytes of requests in flight at once (Little's law). Write `double bytes_in_flight(double latency_ns, double bandwidth_gbs)` returning that number of bytes (bandwidth in GB/s = 10⁹ bytes per second, latency in nanoseconds), and `double lines_in_flight(double latency_ns, double bandwidth_gbs)` returning it in 64-byte cache lines.
```c starter
double bytes_in_flight(double latency_ns, double bandwidth_gbs) {
    return latency_ns * bandwidth_gbs * 1e9;
}
double lines_in_flight(double latency_ns, double bandwidth_gbs) {
    return bytes_in_flight(latency_ns, bandwidth_gbs) / 64;
}
```
```c solution
double bytes_in_flight(double latency_ns, double bandwidth_gbs) {
    /* (bytes per second) x (seconds) = (bandwidth_gbs * 1e9) x (latency_ns * 1e-9) */
    return latency_ns * bandwidth_gbs;
}
double lines_in_flight(double latency_ns, double bandwidth_gbs) {
    return bytes_in_flight(latency_ns, bandwidth_gbs) / 64;
}
```
```c tests
int main(void) {
    CHECK_DBL(bytes_in_flight(100, 20), 2000, 1e-9);        /* one core: 100 ns, 20 GB/s */
    CHECK_DBL(lines_in_flight(100, 20), 31.25, 1e-9);
    CHECK_DBL(bytes_in_flight(90, 400), 36000, 1e-9);       /* a whole socket */
    CHECK_DBL(lines_in_flight(90, 400), 562.5, 1e-9);
    return CM_DONE();
}
```
- **L3** The units cancel neatly: GB/s × ns = 10⁹ bytes/s × 10⁻⁹ s = bytes. The starter multiplied by 10⁹ without the matching 10⁻⁹ for nanoseconds and was off by a factor of a billion.
- **L6** One core needs about 30 outstanding cache-line requests to reach 20 GB/s at 100 ns latency, close to the hardware limit of a core (about 10–20 line-fill buffers, plus prefetchers). That is why **one core cannot saturate a socket's memory bandwidth**, and why memory-bound codes need several threads: a whole socket needs over 500 lines in flight.
:::

## 1.4 Multicore and NUMA nodes

A **node** (one computer in a cluster) typically has one or two **sockets** (processor chips), each with many cores. The cores of a socket share the L3 cache and the memory controllers; each socket has its own memory, so a node is a **NUMA** (non-uniform memory access) machine: every core can read all the node's memory, but memory attached to the other socket is slower (about 1.5–2× the latency and lower bandwidth). Even within one large chip, groups of cores (AMD's CCDs, Intel's sub-NUMA clusters) form separate NUMA domains.

:::figure A two-socket NUMA node.
<svg viewBox="0 0 640 210" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="11">
<rect x="20" y="20" width="270" height="130" rx="10" fill="none" stroke="currentColor" opacity=".5"/><text x="30" y="38" fill="currentColor" font-weight="bold">socket 0</text>
<rect x="350" y="20" width="270" height="130" rx="10" fill="none" stroke="currentColor" opacity=".5"/><text x="360" y="38" fill="currentColor" font-weight="bold">socket 1</text>
<g fill="#4c8bf5"><rect x="35" y="48" width="38" height="30" rx="4"/><rect x="80" y="48" width="38" height="30" rx="4"/><rect x="125" y="48" width="38" height="30" rx="4"/><rect x="170" y="48" width="38" height="30" rx="4"/><rect x="215" y="48" width="38" height="30" rx="4"/></g>
<g fill="#4c8bf5"><rect x="365" y="48" width="38" height="30" rx="4"/><rect x="410" y="48" width="38" height="30" rx="4"/><rect x="455" y="48" width="38" height="30" rx="4"/><rect x="500" y="48" width="38" height="30" rx="4"/><rect x="545" y="48" width="38" height="30" rx="4"/></g>
<text x="145" y="68" fill="#fff" text-anchor="middle">cores + L1/L2</text><text x="475" y="68" fill="#fff" text-anchor="middle">cores + L1/L2</text>
<rect x="35" y="88" width="240" height="22" rx="4" fill="#3fb57a"/><text x="155" y="103" fill="#fff" text-anchor="middle">shared L3</text>
<rect x="365" y="88" width="240" height="22" rx="4" fill="#3fb57a"/><text x="485" y="103" fill="#fff" text-anchor="middle">shared L3</text>
<rect x="35" y="118" width="240" height="22" rx="4" fill="#f2a93b"/><text x="155" y="133" fill="#fff" text-anchor="middle">memory controllers</text>
<rect x="365" y="118" width="240" height="22" rx="4" fill="#f2a93b"/><text x="485" y="133" fill="#fff" text-anchor="middle">memory controllers</text>
<line x1="290" y1="100" x2="350" y2="100" stroke="#d9534f" stroke-width="4"/><text x="320" y="92" text-anchor="middle" fill="#d9534f">link</text>
<rect x="60" y="165" width="190" height="34" rx="6" fill="#9b6fd6"/><text x="155" y="186" fill="#fff" text-anchor="middle">DRAM (local to socket 0)</text>
<rect x="390" y="165" width="190" height="34" rx="6" fill="#9b6fd6"/><text x="485" y="186" fill="#fff" text-anchor="middle">DRAM (local to socket 1)</text>
<line x1="155" y1="140" x2="155" y2="165" stroke="currentColor"/><line x1="485" y1="140" x2="485" y2="165" stroke="currentColor"/>
</svg>
:::

Each core has private caches, so the hardware must keep copies of the same line consistent. A **cache-coherence protocol** (MESI and variants) does this: before a core writes to a line, every other copy is invalidated. Coherence makes shared memory easy to program (all threads see one memory), but it has costs that show up again in Module 9: when threads write to the same line, even to different variables in it (**false sharing**), the line bounces between cores.

Many processors also run two hardware threads per core (**SMT**, called Hyper-Threading by Intel). They share the core's execution units, so they help when one thread stalls on memory, but they don't double peak FLOP/s.

:::quiz single
On a two-socket NUMA node, a thread on socket 0 reads an array that was allocated and initialised by a thread on socket 1. What happens?
- [ ] The program crashes
- [ ] The data is automatically migrated to socket 0 before every read
- [x] It works, but every cache miss is served from socket 1's memory over the inter-socket link, with higher latency and lower bandwidth
- [ ] The read returns stale data
> Shared memory remains correct and coherent everywhere; NUMA only changes the cost. Where data is first touched decides where it lives (Module 9).
:::

:::quiz multi
Which statements about cache coherence are true?
- [x] It keeps the private caches of different cores consistent, so all threads see a single shared memory
- [x] Writing to a line invalidates copies of that line in other cores' caches
- [x] Two threads writing different variables in the same cache line slow each other down
- [ ] It makes concurrent updates to shared variables atomic, so data races are impossible
> Coherence is about one line's copies; it does not make `x++` (read, add, write) atomic. Races are the subject of Module 3.
:::

## 1.5 Clusters and supercomputers

A **cluster** is many nodes connected by a fast network (the **interconnect**). Each node has its own memory and runs its own operating system; nodes cannot read each other's memory, they can only exchange messages. Supercomputers are large clusters: thousands to tens of thousands of nodes, often with GPUs, and a parallel file system shared by all nodes.

| Interconnect | Typical latency | Bandwidth per link |
|---|---|---|
| InfiniBand (HDR/NDR) | ~1 µs | 25–50 GB/s (200–400 Gb/s) |
| HPE Slingshot | ~1–2 µs | 25 GB/s (200 Gb/s) |
| Ethernet with TCP | 10–50 µs | 1–40 GB/s |
| Shared memory inside a node | ~0.2–0.5 µs | ~10 GB/s per copy |

Compare these with the core: in 1 µs a core can do tens of thousands of floating-point operations. **Communication between nodes is expensive, latency even more than bandwidth**, so parallel programs are designed to communicate rarely and in large messages. Networks connect nodes through switches in **topologies** (fat trees, dragonfly, tori); the number of switch hops between two nodes adds latency and links are shared, which is why where your processes are placed can matter.

The **TOP500** list ranks supercomputers by their measured performance on the HPL benchmark (solving a dense linear system). The first systems to exceed 10¹⁸ FLOP/s (an **exaflop**), such as Frontier (2022), Aurora and El Capitan in the USA and JUPITER in Europe, combine thousands of nodes, each with CPUs and several GPUs. Real applications usually reach a much smaller fraction of peak than HPL, because they are limited by memory bandwidth and communication, which is exactly what this course teaches you to manage.

:::quiz single
A message between two nodes takes about 1 µs of latency. Roughly how many floating-point operations could one 50 GFLOP/s core perform in that time?
- [ ] 50
- [ ] 500
- [x] 50 000
- [ ] 50 000 000
> 50·10⁹ FLOP/s × 10⁻⁶ s = 5·10⁴. Every message costs the equivalent of tens of thousands of operations, before counting bandwidth.
:::

:::quiz multi
Which are true of a cluster?
- [x] Each node has its own memory that other nodes cannot read directly
- [x] Processes on different nodes cooperate by exchanging messages over the network
- [ ] All cores of all nodes share one address space
- [x] The network has much higher latency than the memory inside a node
> Distributed memory is what makes clusters scalable and what makes MPI necessary.
:::

## 1.6 Parallel programming models

How do programs use all this parallelism? **Flynn's taxonomy** classifies machines by instruction and data streams: SISD (a classical serial computer), **SIMD** (one instruction on many data: vector units, GPUs) and **MIMD** (many independent instruction streams: multicore chips and clusters). Almost all parallel programs today are written in the **SPMD** style (single program, multiple data): every thread or process runs the same program on a different part of the data, branching on its own number (its *rank* or *thread id*).

The main programming models:

| Model | Memory | Typical tool | Taught in |
|---|---|---|---|
| Threads with shared memory | one address space, inside a node | **OpenMP** (also pthreads, C++ threads, TBB) | Part II |
| Message passing | separate address spaces, across nodes | **MPI** | Part III |
| Hybrid | MPI between nodes, threads within | MPI + OpenMP | Part IV |
| Accelerators | separate GPU memory | CUDA, HIP, SYCL, **OpenMP target**, OpenACC, Kokkos | Module 12 |
| PGAS (partitioned global address space) | global view, local affinity | UPC++, Coarray Fortran, Chapel, OpenSHMEM, MPI one-sided | Module 20 |

**OpenMP** adds *directives* to C, C++ and Fortran: `#pragma omp parallel for` in front of a loop divides its iterations among threads that share the program's memory. It's incremental (you parallelise one loop at a time) and limited to one node.

**MPI** (Message Passing Interface) is a library standard: you start many processes (usually one per core, on many nodes); each has its own memory, and they cooperate by explicitly sending and receiving messages and calling collective operations such as sums over all processes. It scales to millions of cores but requires you to distribute the data yourself.

Here is the same computation, the sum of 1/i² for i = 1 … n (which converges to π²/6), with both. First OpenMP:

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    const long n = 100000000;
    double sum = 0;
    #pragma omp parallel for reduction(+:sum)       /* threads share the loop and add their partial sums */
    for (long i = 1; i <= n; i++) sum += 1.0 / ((double)i * i);
    printf("sum = %.12f using up to %d threads\n", sum, omp_get_max_threads());
    return 0;
}
```

And MPI, with 4 processes that each take every 4th term:

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);           /* my number: 0 .. size-1 */
    MPI_Comm_size(MPI_COMM_WORLD, &size);           /* how many processes */
    const long n = 100000000;
    double local = 0, sum = 0;
    for (long i = 1 + rank; i <= n; i += size) local += 1.0 / ((double)i * i);
    MPI_Reduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);   /* add up at rank 0 */
    if (rank == 0) printf("sum = %.12f computed by %d processes\n", sum, size);
    MPI_Finalize();
    return 0;
}
```

The two programs print slightly different last digits, because floating-point addition is not associative and the partial sums are added in a different order. Expect this whenever a reduction is parallelised (Module 7 discusses how to control it).

:::quiz single
In the SPMD style, how do different processes end up doing different work?
- [ ] Each process runs a different program
- [x] They run the same program and use their own rank (or thread number) to choose their part of the data
- [ ] The operating system splits the loop automatically
- [ ] The compiler generates one program per core
> One program, many data: every process executes the same code, and `rank` makes the difference.
:::

:::quiz multi
Which statements compare OpenMP and MPI correctly?
- [x] OpenMP threads share memory; MPI processes have separate memories
- [x] MPI programs can run across many nodes of a cluster; plain OpenMP is limited to one node
- [x] OpenMP can parallelise an existing loop with one directive; MPI requires distributing the data explicitly
- [ ] MPI cannot be used on a single multicore machine
> MPI works perfectly well inside one node (processes communicate through shared memory), and many codes use MPI everywhere.
:::

:::exercise Dividing work evenly
Nearly every parallel program splits `n` items among `P` workers. Write `void block_range(long n, int P, int r, long *lo, long *hi)` giving worker `r` (0 ≤ r < P) the half-open range [`*lo`, `*hi`) of a **balanced block distribution**: the ranges are contiguous, in order, cover 0 … n−1 exactly, and their sizes differ by at most one (the first `n % P` workers get one extra item).
```c starter
void block_range(long n, int P, int r, long *lo, long *hi) {
    long chunk = n / P;
    *lo = r * chunk;
    *hi = *lo + chunk;
}
```
```c solution
void block_range(long n, int P, int r, long *lo, long *hi) {
    long q = n / P, rem = n % P;                 /* everyone gets q; the first rem get one more */
    *lo = r * q + (r < rem ? r : rem);           /* items given to workers 0..r-1 */
    *hi = *lo + q + (r < rem ? 1 : 0);
}
```
```c tests
int main(void) {
    long lo, hi;
    block_range(10, 3, 0, &lo, &hi); CHECK_INT(lo, 0); CHECK_INT(hi, 4);
    block_range(10, 3, 1, &lo, &hi); CHECK_INT(lo, 4); CHECK_INT(hi, 7);
    block_range(10, 3, 2, &lo, &hi); CHECK_INT(lo, 7); CHECK_INT(hi, 10);
    block_range(12, 4, 3, &lo, &hi); CHECK_INT(lo, 9); CHECK_INT(hi, 12);
    block_range(2, 4, 3, &lo, &hi); CHECK_INT(hi - lo, 0);          /* more workers than items */
    long covered = 0;
    for (int r = 0; r < 7; r++) { block_range(1000003, 7, r, &lo, &hi); covered += hi - lo; }
    CHECK_INT(covered, 1000003);
    return CM_DONE();
}
```
- **L2** Integer division gives everyone `q` items and leaves `rem` < P over; giving one extra item to each of the first `rem` workers balances the sizes to within one.
- **L3** Worker `r` starts after the items of workers 0 … r−1: `r·q` plus one extra for each of them that is among the first `rem`, i.e. `min(r, rem)`.
- **L4** Its own size is `q`, plus one if `r < rem`. The starter gave everyone `n / P` and silently dropped the last `n % P` items, a classic bug that only shows when `n` is not a multiple of `P`: with n = 10, P = 3 the item 9 was never processed. OpenMP's `schedule(static)` divides a loop exactly like this.
:::

## 1.7 How fast is this machine? A first look

The project of this module measures the machine you're running on. Before it, two things to keep in mind whenever you measure performance (Module 2 goes into detail):

- **Time only what you mean to measure**, with a wall-clock timer (`omp_get_wtime()` or `MPI_Wtime()`), and repeat measurements: the first run pays for page faults and cold caches.
- **Prevent the compiler from optimising the work away**: use the result (print a checksum), otherwise an optimising compiler can delete a loop whose result is never used.

The course's runner is a shared cloud machine with 2 cores and no `-march=native` (so gcc uses only the 128-bit SSE2 vector instructions every x86-64 CPU has). The numbers it shows are real but modest; on your own machine compile with `-O3 -march=native` and expect several times more.

:::quiz single
Why do benchmark programs print a checksum of their results?
- [ ] To verify the hardware
- [x] So that the compiler cannot remove computations whose results are never used
- [ ] Because `omp_get_wtime` requires it
- [ ] To warm up the caches
> Dead-code elimination is a legal optimisation. If nothing depends on a loop's result, the "measured" time can be zero.
:::

## Challenge questions

1. **The machine balance.** A node has two 48-core sockets at 2.4 GHz with two AVX-512 FMA units per core, and 8 DDR5 channels per socket at 38.4 GB/s each. Compute its peak double-precision FLOP/s, its memory bandwidth and its machine balance. How many FLOP must a loop perform per byte loaded from memory to be limited by arithmetic rather than by bandwidth?

:::answer Answer
- Peak: 96 cores × 2.4·10⁹ × 2 FMA units × 2 FLOP × 8 doubles = 7.37·10¹² FLOP/s ≈ **7.4 TFLOP/s**.
- Bandwidth: 2 sockets × 8 channels × 38.4 GB/s = **614 GB/s**.
- Balance: 7.37·10¹² / 6.14·10¹¹ ≈ **12 FLOP per byte**.

A loop must do at least about 12 FLOP for every byte it reads or writes from memory to be compute-bound. Adding two `double` arrays into a third does 1 FLOP per 24 bytes (0.04 FLOP/byte), 300 times too little: it will run at memory speed, about 614/24 ≈ 25 G elements per second, using about 0.3% of the arithmetic peak. Only operations with a lot of data reuse, such as dense matrix multiplication, approach peak.
:::

2. **Two threads on one dependency chain.** A program spends all its time in `for (i…) x = x * a[i] + b[i];`. A colleague parallelises it with two threads, each doing half of the iterations. Explain why the result is wrong, and suggest what could be done.

:::answer Answer
Each iteration needs the `x` produced by the previous one: the loop is a **recurrence** (a dependency chain through all n iterations). The second thread cannot start its half without the value of `x` at the midpoint, which only exists after the first half has run, so splitting the iterations gives a wrong result (and a data race on `x` if it's shared).

What can be done: this particular recurrence is **linear**, x_{i+1} = a_i·x_i + b_i, and composing two linear maps gives another linear map. So each thread can compute, for its half, the combined map x ↦ A·x + B (with A = product of its a_i and B the accumulated offsets), and then the two maps are composed in order. This is a **parallel prefix (scan)** with an associative operator, which has O(n/P + log P) parallel time. Non-linear recurrences usually cannot be parallelised this way; then parallelism must come from elsewhere (for example, many independent recurrences).
:::

3. **Why NUMA matters even for "shared" memory.** A program allocates a 16 GiB array with `malloc` and initialises it to zero in a serial loop, then processes it with 96 threads on two sockets. It reaches only about half the memory bandwidth expected. Why?

:::answer Answer
On Linux, `malloc` only reserves virtual addresses; physical pages are allocated when they are **first written** (first touch), on the NUMA node of the thread that writes them. The serial initialisation ran on one core of one socket, so all 16 GiB live in that socket's memory. During the parallel phase, all 96 threads fetch data through one socket's memory controllers, and the 48 threads on the other socket also cross the inter-socket link. The node's second memory system sits idle, so about half the bandwidth is lost.

Fix: initialise the array **in parallel, with the same distribution of iterations as the computation** (for example the same `#pragma omp parallel for schedule(static)`), so each page lands on the socket of the thread that will use it, and pin the threads (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`). Module 9 covers this in detail.
:::

4. **Latency or bandwidth?** An MPI program sends 1 000 000 messages of 8 bytes each between two nodes over a network with 1.5 µs latency and 25 GB/s bandwidth. Estimate the communication time, then the time if the same data were sent as one message.

:::answer Answer
With the model *T(n) = α + n/β*:

- Many small messages: 10⁶ × (1.5 µs + 8 B / 25 GB/s) = 10⁶ × (1.5 µs + 0.00032 µs) ≈ **1.5 s**, almost all of it latency.
- One message of 8 MB: 1.5 µs + 8·10⁶ / 25·10⁹ s = 1.5 µs + 320 µs ≈ **0.32 ms**.

Aggregating the data into one message is about **4700 times faster**. Real systems have some optimisations for small messages, but the lesson holds: avoid many small messages; batch them. The `alphabeta` widget in the playground and Module 15 explore this model.
:::

:::widget alphabeta
:::

## Plan your project: know your machine

Every performance question in this course is answered relative to the machine's capabilities, so the first project is to **measure them**. You will write one C program, `machine.c`, that reports:

1. **Arithmetic**: the time per floating-point multiply-add for a single dependent chain, and for many independent chains; the ratio tells you how much instruction-level parallelism the core has.
2. **The cache hierarchy**: the read bandwidth of one thread when it repeatedly sums an array of size 16 KiB, 64 KiB, … 64 MiB. Where the bandwidth drops, the array no longer fits in a cache level.
3. **Latency**: the time per load when following a random chain of pointers through arrays of increasing size, which defeats prefetching and exposes the latency of each level.
4. **Memory bandwidth with threads**: summing a 64 MiB array with 1, 2, … P threads, keeping the best of three runs.

**Design decisions to think through before writing code**

- *Making the measurement honest.* Each test must use its result (print a checksum) and must run long enough (tens of milliseconds at least) for the timer resolution not to matter. Use `omp_get_wtime()` around the measured part only.
- *Separating cache levels.* For a fixed total amount of work (say 400 million doubles read), repeat the sum `total / n` times over an array of `n` elements: small arrays are re-read from cache, large ones from memory.
- *Defeating the prefetcher for latency.* A random **single cycle** through all elements (a shuffled permutation, then `next[perm[i]] = perm[i+1]`) makes every load depend on the previous one and go to an unpredictable address. Why must it be one cycle and not a random array of indices?
- *Comparing with theory.* Before running, predict: what latency do you expect for an L1-sized array (about 1 ns) and a 64 MiB one (about 80–150 ns)? Which bandwidth should one thread reach for a 64 MiB array compared with two threads?

**Milestones**

1. The arithmetic test, with a checksum. Check that the independent version is faster.
2. The bandwidth sweep: print a table and look for the steps.
3. The pointer chase: verify the chain visits every element (count the steps until you return to 0 for a small n).
4. The threaded bandwidth test.
5. Interpret: write down your machine's L1, L2 and L3 sizes as suggested by the curves, and its single-core and all-core memory bandwidth.

**Pitfalls**: the compiler may vectorise or even remove loops whose result is unused; `malloc` doesn't touch pages, so the first pass over a fresh array includes page-fault time (initialise first); running a single repetition of a short test gives noisy numbers.

**Extensions**: add a write-bandwidth test (`a[i] = s`), a copy test (`a[i] = b[i]`) and the STREAM triad (`a[i] = b[i] + s * c[i]`); test stride 1, 2, 4, 8 and 16 doubles; compile with `-O3 -march=native` on your own machine and compare.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

/* 1. arithmetic: one dependent chain vs many independent ones */
static double chain1(long n) {
    double x = 1.0;
    for (long i = 0; i < n; i++) x = x * 0.999999 + 1e-7;      /* each step needs the previous result */
    return x;
}
static double chain16(long n) {
    double x[16];
    for (int k = 0; k < 16; k++) x[k] = 1.0 + k;
    for (long i = 0; i < n; i++)
        for (int k = 0; k < 16; k++) x[k] = x[k] * 0.999999 + 1e-7;   /* 16 independent chains */
    double s = 0;
    for (int k = 0; k < 16; k++) s += x[k];
    return s;
}

/* 2. bandwidth: read an array of a given size many times */
static double sum_bytes_per_s(const double *a, long n, long total) {
    long reps = total / n;
    double s = 0, start = omp_get_wtime();
    for (long r = 0; r < reps; r++) {
        double t0 = 0, t1 = 0, t2 = 0, t3 = 0;                  /* 4 independent sums (section 1.2) */
        #pragma omp simd reduction(+:t0, t1, t2, t3)
        for (long i = 0; i < n; i += 4) { t0 += a[i]; t1 += a[i + 1]; t2 += a[i + 2]; t3 += a[i + 3]; }
        s += t0 + t1 + t2 + t3;
    }
    double dt = omp_get_wtime() - start;
    if (s == 42) printf("!");                                   /* keep the compiler honest */
    return (double)reps * n * sizeof(double) / dt;
}

/* 3. latency: follow a random cycle of pointers */
static double chase_ns(long n, long steps) {
    long *next = malloc(n * sizeof(long)), *perm = malloc(n * sizeof(long));
    for (long i = 0; i < n; i++) perm[i] = i;
    uint64_t s = 88172645463325252ull;
    for (long i = n - 1; i > 0; i--) {                          /* Fisher-Yates shuffle */
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        long j = s % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (long i = 0; i < n; i++) next[perm[i]] = perm[(i + 1) % n];  /* one cycle through all elements */
    long p = 0;
    double t0 = omp_get_wtime();
    for (long k = 0; k < steps; k++) p = next[p];
    double dt = omp_get_wtime() - t0;
    if (p == -1) printf("!");
    free(next); free(perm);
    return dt / steps * 1e9;
}

int main(void) {
    int P = omp_get_num_procs();
    printf("logical cores: %d, OpenMP max threads: %d\n\n", P, omp_get_max_threads());

    long n = 100000000;
    double t0 = omp_get_wtime(); double r1 = chain1(n); double t1 = omp_get_wtime() - t0;
    t0 = omp_get_wtime(); double r16 = chain16(n / 16); double t16 = omp_get_wtime() - t0;
    printf("1 dependent chain   : %.2f ns per multiply-add  -> %.2f GFLOP/s\n", t1 / n * 1e9, 2.0 * n / t1 / 1e9);
    printf("16 independent      : %.2f ns per multiply-add  -> %.2f GFLOP/s  (%.1fx)\n", t16 / n * 1e9, 2.0 * n / t16 / 1e9, t1 / t16);
    if (r1 + r16 == 0) printf("!");

    printf("\nread bandwidth vs array size (1 thread):\n");
    long N = (64L << 20) / 8;                                    /* 64 MiB of doubles */
    double *a = malloc(sizeof(double) * N);
    for (long i = 0; i < N; i++) a[i] = 1.0;
    for (long kb = 16; kb <= 64 * 1024; kb *= 4) {
        double best = 0;                                         /* best of 3: the machine is shared */
        for (int rep = 0; rep < 3; rep++) { double b = sum_bytes_per_s(a, kb * 1024 / 8, 100000000L); if (b > best) best = b; }
        printf("  %7ld KiB: %6.1f GB/s\n", kb, best / 1e9);
    }

    printf("\nlatency of dependent loads (random pointer chase):\n");
    for (long kb = 16; kb <= 64 * 1024; kb *= 8)
        printf("  %7ld KiB: %6.1f ns per load\n", kb, fmin(chase_ns(kb * 1024 / 8, 2000000), chase_ns(kb * 1024 / 8, 2000000)));

    printf("\nmemory bandwidth with threads (64 MiB array):\n");
    for (int t = 1; t <= P; t++) {
        double best = 0;
        for (int rep = 0; rep < 3; rep++) {
            double s = 0, tt = omp_get_wtime();
            #pragma omp parallel for reduction(+:s) num_threads(t)
            for (long i = 0; i < N; i++) s += a[i];
            tt = omp_get_wtime() - tt;
            if (s != (double)N) printf("!");
            if (N * 8.0 / tt > best) best = N * 8.0 / tt;
        }
        printf("  %d thread(s): %6.1f GB/s\n", t, best / 1e9);
    }
    free(a);
    return 0;
}
```
- **L1–L5** Standard headers; `math.h` for `fmin`, `omp.h` for the timer `omp_get_wtime()` and the thread functions.
- **L8–L12** One dependency chain: each multiply-add needs the previous `x`, so it runs at one operation per FMA latency.
- **L13–L21** Sixteen independent chains in an array: the core overlaps them in its pipelines, and the compiler can vectorise the inner loop (several `x[k]` per instruction). The result is summed and returned so nothing is optimised away.
- **L24–L36** Bandwidth for an array of `n` doubles. The sum is repeated `reps = total / n` times so that every array size reads the same total amount. Inside, **four independent partial sums** (L28–L30): with a single accumulator, every addition would wait for the previous one (the dependency chain of section 1.2) and the loop would be limited by the adder's latency, not by the caches. `#pragma omp simd reduction(...)` lets the compiler vectorise the sums even though floating-point addition isn't associative (Module 10). The test `s == 42` can never be true but makes the result "used".
- **L39–L55** Latency: build a random permutation with a Fisher–Yates shuffle (L43–L46, using a xorshift random generator, L44), then link the elements in permutation order into **one** cycle (L47): from any element, following `next` visits all n elements before returning. With random indices instead, the chain could fall into a short cycle that fits in L1 and measure the wrong thing. L49–L51 time `steps` dependent loads, each of which can only start when the previous one has delivered its address.
- **L58–L59** `omp_get_num_procs()` is the number of cores available to the program.
- **L61–L66** The arithmetic test and its report: time per operation, GFLOP/s (2 FLOP per multiply-add) and the speed-up of independent chains.
- **L68–L76** Allocate 64 MiB, touch every page by initialising it (so page faults aren't measured later), then sweep array sizes from 16 KiB to 64 MiB in factors of 4, keeping the best of three measurements of 100 million doubles each: other programs share the runner, and the best run is the one least disturbed by them.
- **L78–L80** Latency sweep from 16 KiB (fits in L1) to 64 MiB (in DRAM), in factors of 8, keeping the better of two runs.
- **L82–L94** Bandwidth with 1 … P threads: `parallel for reduction(+:s) num_threads(t)` splits the loop over `t` threads, each summing a part, and adds the partial sums. The best of 3 repetitions is kept. The check `s != N` verifies the result.

Output (on the course's runner):

```text
logical cores: 2, OpenMP max threads: 2

1 dependent chain   : 2.31 ns per multiply-add  -> 0.86 GFLOP/s
16 independent      : 0.29 ns per multiply-add  -> 6.91 GFLOP/s  (8.0x)

read bandwidth vs array size (1 thread):
       16 KiB:   54.0 GB/s
       64 KiB:   30.5 GB/s
      256 KiB:   30.6 GB/s
     1024 KiB:   30.6 GB/s
     4096 KiB:   25.9 GB/s
    16384 KiB:   20.3 GB/s
    65536 KiB:    8.5 GB/s

latency of dependent loads (random pointer chase):
       16 KiB:    1.5 ns per load
      128 KiB:    3.8 ns per load
     1024 KiB:   12.3 ns per load
     8192 KiB:   87.6 ns per load
    65536 KiB:  369.1 ns per load

memory bandwidth with threads (64 MiB array):
  1 thread(s):    6.2 GB/s
  2 thread(s):   11.7 GB/s
```

How to read it:

- **Arithmetic.** 16 independent chains run **8 times faster** than one dependent chain (0.29 against 2.31 ns per operation): with one chain the pipelines and vector lanes were idle most of the time. 2.31 ns is the latency of one multiply plus one add, about 7 cycles; 6.9 GFLOP/s is still far below the core's peak, because without `-march=native` gcc uses only 2-wide SSE2 vectors and no FMA instructions.
- **Cache levels.** 54 GB/s while the array fits in the 32 KiB or 48 KiB L1 cache (16 KiB); about 30 GB/s from 64 KiB to 1 MiB (the L2 cache); 20–26 GB/s for 4–16 MiB (the L3 cache, shared with other jobs on this machine); and **8.5 GB/s** from DRAM, more than six times slower than L1.
- **Latency.** A dependent load costs 1.5 ns in L1, 3.8 ns in L2, 12 ns at 1 MiB and, for 64 MiB, 369 ns: the DRAM latency plus a miss in the address-translation cache (TLB) on almost every access, because random accesses jump between 4 KiB pages. This is what pointer-chasing data structures (linked lists, trees, hash tables, sparse matrices) pay.
- **Threads and bandwidth.** One thread reads 6.2 GB/s from DRAM, two threads 11.7 GB/s: one core cannot keep enough requests in flight to saturate the memory system (Little's law, section 1.3). On a large server the bandwidth keeps rising up to roughly a quarter to a half of the cores and then flattens: a memory-bound program stops scaling when the memory system is saturated, however many cores remain.

The runner is shared with other users, so your numbers will vary from run to run, sometimes a lot; that's why the program keeps the best of several measurements. Run it a few times, and then on your own computer.
:::
