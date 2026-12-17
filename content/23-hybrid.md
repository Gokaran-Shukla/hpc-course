---
title: "Hybrid Programming: MPI + OpenMP (and GPUs)"
part: Part IV · Hybrid Programming and Performance at Scale
focus: ★★★ Core
time: 12 h
summary: Combining processes and threads. Why hybrid programs exist (memory per core, fewer and larger messages, less replicated data, node architecture, GPUs) and what they cost; the programming models (pure MPI, MPI + OpenMP with master-only/funneled communication, overlap with a communication thread or tasks, fully multithreaded MPI, MPI + MPI shared memory, MPI + GPU); thread levels in practice and the FUNNELED patterns inside and outside parallel regions; hybrid domain decomposition (process blocks, thread sub-blocks); NUMA and first touch per process; process and thread placement and binding with Slurm, Open MPI, MPICH and OpenMP (ranks per node, threads per rank, OMP_PLACES, OMP_PROC_BIND, --map-by, --bind-to, --cpus-per-task) and how to check it; oversubscription and OMP_WAIT_POLICY; one process per GPU, device selection by node-local rank, GPU-aware MPI and NCCL; choosing the ranks × threads configuration. Project - a hybrid Jacobi solver that detects the node layout, chooses threads per process automatically, reports where every thread runs, and measures the effect of oversubscription.
---

Today's supercomputers are clusters of **nodes**, each with tens to hundreds of cores in one or more sockets (often several NUMA domains per socket), and frequently several GPUs. Part II programmed the inside of a node with threads, Part III the whole machine with processes. **Hybrid programming** uses both: MPI between nodes (or between sockets or GPUs), and OpenMP threads (or GPU kernels) inside each MPI process. It's the standard model of large production codes.

## 23.1 Why hybrid?

Running one MPI process per core ("pure MPI" or "flat MPI") works, and on one node MPI uses shared memory for transfers. Hybrid MPI + OpenMP can still be better, for several reasons:

- **Memory**: every process has its own copy of replicated data (tables, a coarse mesh, ghost layers, MPI's internal buffers: some implementations need tens of MB per process for connections to many peers). With 128 cores per node and 2 GB per core, saving duplicated data matters.
- **Fewer, larger messages**: with t threads per process there are t times fewer processes, each with a t-times larger subdomain: fewer messages, a smaller total halo (surface-to-volume improves), and less load on the network's message-rate limits.
- **Collectives over fewer processes**: an allreduce over 10 000 processes instead of 1 280 000.
- **Load balancing within a node**: threads can share work dynamically (OpenMP `schedule(dynamic)`, tasks) without moving data between processes.
- **Accelerators**: GPUs are naturally used by one process per GPU, with many CPU threads per process for the host-side work.

The costs: two programming models in one code, and **threads can't be faster than processes for free**: everything outside parallel regions (including MPI calls in the master-only model) runs on one thread (Amdahl!), OpenMP overheads (fork/join, barriers) appear, NUMA placement needs care, and false sharing and races return. Pure MPI is often competitive on a single node; the hybrid advantage tends to grow with the number of nodes. As always: measure.

## 23.2 Programming models

| Model | Who communicates | Thread level needed | Comment |
|---|---|---|---|
| pure MPI | every process (one per core) | SINGLE | simplest; maximal duplication and message count |
| MPI + OpenMP, **master-only** | main thread, **outside** parallel regions | FUNNELED (SINGLE often works in practice, but isn't correct by the standard) | the most common hybrid style; communication time not overlapped |
| MPI + OpenMP, **funneled inside regions** | main thread inside a parallel region (`omp masked`) while others compute | FUNNELED | overlap: one thread communicates while the others work; work must be split by hand |
| MPI + OpenMP, **multiple** | any thread | MULTIPLE | most flexible (e.g. each thread exchanges its own halo part); MULTIPLE can be slower; careful with matching |
| MPI + OpenMP **tasks** | a task containing the MPI call | FUNNELED/SERIALIZED/MULTIPLE depending on where tasks run | communication and computation as tasks with dependences (Module 8) |
| MPI + MPI | processes, using shared-memory windows on the node (Module 20.7) | SINGLE | no threads at all; shared data structures without duplication |
| MPI + GPU | one process per GPU; GPU-aware MPI or NCCL for GPU buffers | usually FUNNELED | the model of GPU supercomputers |

## 23.3 The master-only and funneled patterns

**Master-only**: all MPI calls between parallel regions, i.e. in serial code executed by the main thread:

```c norun
for (int step = 0; step < nsteps; step++) {
    exchange_halos(u);                  /* main thread only: outside any parallel region */
    #pragma omp parallel for
    for (int i = 1; i <= ny; i++)       /* all threads */
        update_row(u, v, i);
    swap(&u, &v);
}
```

It's simple and correct with FUNNELED, but during the exchange the other threads are idle, and every step pays the fork/join of the parallel region.

**Funneled inside a parallel region**: one long parallel region; the main thread communicates while the other threads compute work that doesn't need the halos, and barriers separate the phases:

```c norun
#pragma omp parallel
{
    for (int step = 0; step < nsteps; step++) {
        #pragma omp masked
        start_halo_exchange(u, req);    /* main thread: post Irecv/Isend */
        #pragma omp for nowait          /* everyone: interior rows (no halos needed) */
        for (int i = 2; i < ny; i++) update_row(u, v, i);
        #pragma omp masked
        MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
        #pragma omp barrier             /* halos have arrived: everyone may read them */
        #pragma omp for                 /* the boundary rows */
        for (int i = 1; i <= ny; i += ny - 1) update_row(u, v, i);
        #pragma omp single
        swap(&u, &v);                   /* implied barrier after single */
    }
}
```

Note that `omp masked` (formerly `master`) has **no** implied barrier and the work is unevenly split (the main thread also has to communicate, so it should get less loop work: `schedule(dynamic)` or a hand-made split helps).

**A collective inside a parallel region**, e.g. a global sum needed by all threads, needs barriers on both sides of the masked call:

:::exercise A global sum from inside a parallel region
`global_sum_in_region(part)` is called by **every thread** of every process inside an OpenMP parallel region, with that thread's partial value. It must return the sum over all threads of all processes, to every thread, with MPI called only by the main thread (`MPI_THREAD_FUNNELED`). The shared variables `node_part` and `global` are already provided. The starter returns wrong values on some threads. Fix the synchronisation.
```c starter
#include <omp.h>
#include <mpi.h>
static double node_part, global;
double global_sum_in_region(double part) {
    #pragma omp single
    node_part = 0;
    #pragma omp atomic
    node_part += part;
    #pragma omp barrier
    #pragma omp masked
    MPI_Allreduce(&node_part, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global;
}
```
```c solution
#include <omp.h>
#include <mpi.h>
static double node_part, global;
double global_sum_in_region(double part) {
    #pragma omp single
    node_part = 0;                                  /* implied barrier: reset before anyone adds */
    #pragma omp atomic
    node_part += part;                              /* this process's threads combine */
    #pragma omp barrier                             /* all parts are in node_part */
    #pragma omp masked
    MPI_Allreduce(&node_part, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    #pragma omp barrier                             /* wait for the main thread's result */
    double g = global;                              /* every thread reads it ... */
    #pragma omp barrier                             /* ... before anyone can reuse the variables */
    return g;
}
```
```c tests
// mpirun -np 2
#include <unistd.h>
int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    int bad = 0;
    #pragma omp parallel num_threads(3) reduction(+:bad)
    {
        for (int round = 1; round <= 3; round++) {
            double g = global_sum_in_region(round * (omp_get_thread_num() + 1.0));
            if (g != round * 6.0 * size) bad++;       /* (1 + 2 + 3) per process */
        }
    }
    CHECK_INT(bad, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5–L6** `single` resets the process-wide partial sum; its implied barrier makes sure nobody adds before the reset.
- **L7–L9** Each thread adds its part atomically; the barrier guarantees all parts are in `node_part` before it is sent.
- **L10–L11** Only the main thread calls MPI (FUNNELED). `masked` has **no implied barrier**.
- **L12** The missing barrier in the starter: without it, the other threads read `global` immediately, before (or while) the main thread's allreduce writes it, and return the previous round's value or 0.
- **L13–L14** Copy the result into a private variable, then a second barrier, so that no thread can enter the **next** call and reset or overwrite `node_part`/`global` while another is still reading this round's value. Three rounds in the test catch this.
:::

## 23.4 Hybrid domain decomposition

The usual structure: MPI decomposes the domain into one block per process (as in Part III), and OpenMP divides each process's block among its threads, typically by `#pragma omp for` over the outer loop (rows, planes, or cells). The thread decomposition is then implicit and changes with the number of threads; for NUMA locality and cache reuse it pays to keep it **static** (`schedule(static)`), so that each thread touches the same part of the block in every loop, including the initialisation (first touch, Module 9).

Some codes make the thread decomposition explicit (each thread owns a sub-block, computes its global index range, and may even exchange its own part of the halo with MULTIPLE). Either way, every thread must know the global indices of its points:

:::exercise Global index range of a thread
Global indices 0 … N − 1 are divided in blocks over the P processes, and each process's block is divided in blocks over its T threads (the first `remainder` parts get one extra element at both levels). `thread_range(N, rank, P, tid, T, &lo, &hi)` must return the global range [lo, hi) of thread `tid` of process `rank`. The starter returns ranges relative to the process's block. Fix it.
```c starter
void thread_range(long N, int rank, int P, int tid, int T, long *lo, long *hi) {
    long plo = rank * (N / P) + (rank < N % P ? rank : N % P);
    long pn = N / P + (rank < N % P);
    long tlo = tid * (pn / T) + (tid < pn % T ? tid : pn % T);
    long tn = pn / T + (tid < pn % T);
    (void)plo;
    *lo = tlo;
    *hi = tlo + tn;
}
```
```c solution
void thread_range(long N, int rank, int P, int tid, int T, long *lo, long *hi) {
    long plo = rank * (N / P) + (rank < N % P ? rank : N % P);      /* process block start ... */
    long pn = N / P + (rank < N % P);                               /* ... and length          */
    long tlo = tid * (pn / T) + (tid < pn % T ? tid : pn % T);     /* thread block within it  */
    long tn = pn / T + (tid < pn % T);
    *lo = plo + tlo;                                                /* back to global indices  */
    *hi = plo + tlo + tn;
}
```
```c tests
// mpirun -np 1
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    CM_RANK(0);
    long N = 103, covered = 0, prev_hi = 0;
    int P = 3, T = 4, ok = 1;
    for (int r = 0; r < P; r++)
        for (int t = 0; t < T; t++) {
            long lo, hi;
            thread_range(N, r, P, t, T, &lo, &hi);
            if (lo != prev_hi) ok = 0;                 /* consecutive, no gaps or overlaps */
            covered += hi - lo;
            prev_hi = hi;
        }
    CHECK(ok);
    CHECK(covered == N && prev_hi == N);
    long lo, hi;
    thread_range(N, 1, P, 2, T, &lo, &hi);             /* process 1 owns [35, 69): 34 elements */
    CHECK(lo == 35 + 18 && hi == 35 + 26);             /* thread 2 of 4 owns 8 of them */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L2–L3** The process's block: start `plo` and length `pn`, with the first N mod P processes one longer (Module 14's block distribution).
- **L4–L5** The same formula one level down: the thread's block **within** the process's block, relative to its start.
- **L6–L7** Add the process's start to get global indices. The starter returned the local offsets, so every process's thread 0 started at 0: the ranges overlapped across processes and didn't cover the global range. With N = 103, P = 3, T = 4: process 1 owns [35, 69), 34 elements, split 9, 9, 8, 8 among its threads, so thread 2 owns [53, 61).
:::

## 23.5 Placement and binding

Performance of hybrid codes depends heavily on **where** processes and threads run. A typical node: 2 sockets × 64 cores, each socket with 4 NUMA domains of 16 cores sharing an L3 cache; maybe 4 GPUs attached to specific sockets. Rules of thumb:

- **Don't let a process's threads span NUMA domains** if avoidable: one process per NUMA domain (or per socket, or per L3 cache region) with threads filling it is a good starting point. Common configurations on a 128-core node: 128 × 1, 32 × 4, 16 × 8, 8 × 16, 2 × 64.
- **Bind** processes to their set of cores and threads to individual cores, so the operating system doesn't migrate them (which destroys cache and NUMA locality).
- **ranks per node × threads per rank = cores per node** (or hardware threads, if hyperthreading helps the code). More threads than cores (**oversubscription**) is a disaster for codes with barriers or spin-waits: the project measures it.

How to express it:

```bash norun
# Slurm: 8 processes per node, 16 cores (and threads) each
#SBATCH --nodes=4 --ntasks-per-node=8 --cpus-per-task=16
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores          # one place per core
export OMP_PROC_BIND=close       # threads on consecutive cores of the process's set
srun --cpu-bind=cores ./app      # each process bound to its 16 cores

# Open MPI: 2 processes per socket, 8 cores each
mpirun -np 16 --map-by ppr:2:socket:pe=8 --bind-to core --report-bindings ./app

# MPICH / Intel MPI (Hydra)
mpiexec -n 16 -ppn 4 -bind-to core:8 ./app         # Intel MPI: I_MPI_PIN_DOMAIN=omp
```

**Check** the placement every time on a new system: `--report-bindings` (Open MPI), `srun --cpu-bind=verbose`, `OMP_DISPLAY_AFFINITY=true` (OpenMP 5.0: prints each thread's binding), or a small program that prints `sched_getcpu()` for every thread of every process (the project does). `lstopo` (hwloc) draws the node's topology; `numactl --hardware` lists NUMA domains.

**Waiting threads.** OpenMP threads that wait at a barrier or for work usually **spin** for a while before sleeping (`OMP_WAIT_POLICY=active` / `passive`, `GOMP_SPINCOUNT` in GCC). Spinning is fastest when each thread has its own core, but when threads share cores (oversubscription, or MPI processes busy-polling on the same cores), spinning threads steal the CPU from the threads that have work. If you must oversubscribe, set `OMP_WAIT_POLICY=passive`.

**First touch per process**: each process allocates and initialises its own data, so with processes bound to NUMA domains, their data is local automatically. Within a process, initialise in parallel with the same static schedule as the computation (Module 9.4).

:::exercise Threads per process from the node layout
A process should use as many threads as it can without oversubscribing the node: the node's `cores` are divided as evenly as possible among the processes **on the same node**, and the first `cores mod n` of them (by node-local rank) get one extra. `threads_for_me(cores)` must compute this with `MPI_Comm_split_type`; always at least 1. The starter ignores the remainder. Fix it.
```c starter
#include <mpi.h>
int threads_for_me(int cores) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int lsize;
    MPI_Comm_size(node, &lsize);
    MPI_Comm_free(&node);
    int t = cores / lsize;
    return t > 0 ? t : 1;
}
```
```c solution
#include <mpi.h>
int threads_for_me(int cores) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int lrank, lsize;
    MPI_Comm_rank(node, &lrank);                      /* my position on this node */
    MPI_Comm_size(node, &lsize);                      /* processes sharing this node */
    MPI_Comm_free(&node);
    int t = cores / lsize + (lrank < cores % lsize);  /* the first (cores mod n) get one more */
    return t > 0 ? t : 1;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    int t = threads_for_me(10), total;                 /* 10 cores, 4 processes: 3 3 2 2 */
    MPI_Allreduce(&t, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    CHECK_INT(total, 10);                              /* exactly fills the node */
    CHECK_INT(t, rank < 2 ? 3 : 2);
    CHECK_INT(threads_for_me(2), 1);                   /* fewer cores than processes: at least 1 */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** Split by shared memory: the new communicator contains exactly the processes on this node (Module 19.2); key 0 keeps the original order.
- **L5–L7** Node-local rank and size; the temporary communicator can be freed at once.
- **L8** Distribute the cores like any block distribution: base share plus one for the first `cores mod lsize` processes. The starter gave everyone 10 / 4 = 2 threads, leaving 2 of the 10 cores idle.
- **L9** With more processes than cores, every process still needs one thread (the node is then oversubscribed by the process count itself, a configuration to avoid).
- In real programs the core count comes from the batch system (`SLURM_CPUS_ON_NODE`) or `omp_get_num_procs()`, which reports the cores the process may run on. Once processes are bound, each process sees only its own cores, and then `omp_get_num_procs()` is directly the right thread count.
:::

## 23.6 GPUs: one process per GPU

On GPU nodes the usual layout is **one MPI process per GPU** (sometimes several per GPU, via NVIDIA MPS or AMD equivalent), with the process bound to the CPU cores closest to its GPU. Each process selects its device by its **node-local rank**:

```c norun
MPI_Comm node;
MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
int lrank; MPI_Comm_rank(node, &lrank);
int ndev = omp_get_num_devices();            /* or cudaGetDeviceCount */
omp_set_default_device(lrank % ndev);        /* or cudaSetDevice(lrank % ndev) */
```

(Batch systems can also restrict each process to one GPU, e.g. Slurm's `--gpus-per-task=1` with `CUDA_VISIBLE_DEVICES` set per task; then every process uses device 0.)

**GPU-aware MPI** (CUDA-aware Open MPI, MVAPICH2-GDR, Cray MPICH with `MPICH_GPU_SUPPORT_ENABLED=1`, Intel MPI with GPU support) accepts **device pointers** in MPI calls: a halo can be sent from GPU memory directly, using GPUDirect RDMA (the network card reads GPU memory) or peer-to-peer copies within the node, instead of staging through host memory. With OpenMP offloading, `#pragma omp target data use_device_ptr(u)` (or `use_device_addr`) gives the device address of a mapped array to pass to MPI. Without GPU-aware MPI, copy to the host first (`target update from`), send, and copy back.

**NCCL/RCCL** (NVIDIA/AMD collective communication libraries) provide GPU-optimised allreduce, broadcast and so on, used heavily in machine learning; they're launched from GPU streams and complement MPI (which still handles process management and CPU-side communication).

## 23.7 Choosing the configuration

There is no universal best ratio of processes to threads. Factors:

- **Code**: the fraction of work in threaded regions (serial parts between regions limit threads, Amdahl), thread-level load balance, false sharing, and how much the code benefits from shared data.
- **Machine**: NUMA domains per node, cache sizes, GPUs, the network's message rate and the MPI library's per-process memory.
- **Problem size**: strong scaling to many nodes favours more threads per process (larger subdomains per process, fewer messages).

The practical approach: run a small **parameter sweep** of processes × threads for a fixed node count (e.g. 128×1, 64×2, 32×4, 16×8, 8×16 on a 128-core node), with proper binding, and plot the time. The best configuration often shifts as the node count grows; Module 24 discusses how to set up such scaling studies.

## Review quiz

:::quiz multi
Which are genuine advantages of MPI + OpenMP over pure MPI?
- [x] Less replicated data and MPI buffer memory per node
- [x] Fewer and larger messages, smaller total halo per node
- [x] Collectives over fewer processes
- [ ] Code outside parallel regions also runs in parallel automatically
- [ ] It's always faster on a single node
> Serial parts between parallel regions run on one thread per process, which is a cost, not an advantage. On one node pure MPI is often as fast.
:::

:::quiz single
In the master-only model, what is the minimum thread level that the standard requires?
- [ ] `MPI_THREAD_SINGLE`
- [x] `MPI_THREAD_FUNNELED`
- [ ] `MPI_THREAD_SERIALIZED`
- [ ] `MPI_THREAD_MULTIPLE`
> Other threads exist (even if idle during MPI calls), so SINGLE isn't formally correct; FUNNELED is: only the main thread calls MPI.
:::

:::quiz single
Inside an OpenMP parallel region, the main thread calls `MPI_Allreduce` in a `#pragma omp masked` block and all threads then use the result. What is needed after the masked block?
- [ ] Nothing: masked has an implied barrier
- [x] An explicit `#pragma omp barrier`
- [ ] A `#pragma omp flush` only
- [ ] `#pragma omp single`
> masked has no implied barrier; the barrier also makes the main thread's write visible to the others.
:::

:::quiz multi
A 64-core node with 4 NUMA domains of 16 cores. Which configurations avoid processes spanning NUMA domains?
- [x] 64 processes × 1 thread
- [x] 4 processes × 16 threads, each process bound to one NUMA domain
- [x] 8 processes × 8 threads, two per NUMA domain
- [ ] 2 processes × 32 threads
- [ ] 3 processes × 21 threads
> 32 threads span two domains; 3 × 21 doesn't fit the domain boundaries.
:::

:::quiz single
What do `OMP_PLACES=cores` and `OMP_PROC_BIND=close` do together?
- [ ] Bind each MPI process to one core
- [x] Define one place per core and bind consecutive threads to consecutive cores within the process's allowed set
- [ ] Spread the threads over all sockets of the node
- [ ] Disable thread binding
> spread would distribute threads as far apart as possible; close keeps them together (good for shared caches).
:::

:::quiz single
A hybrid run uses 2 processes × 2 threads on a 2-core node and is 10 times slower than 2 × 1. What is the most likely cause, and a mitigation?
- [ ] MPI doesn't support threads; use pure MPI
- [x] Oversubscription with spinning threads: waiting threads burn CPU time needed by working ones; use one thread per core or `OMP_WAIT_POLICY=passive`
- [ ] False sharing; pad the arrays
- [ ] NUMA effects; use first touch
> 4 threads on 2 cores, with OpenMP barriers spinning, is the classic oversubscription failure. The project measures it.
:::

:::quiz multi
How should a process on a 4-GPU node choose its GPU?
- [x] By its node-local rank (from `MPI_Comm_split_type`) modulo the number of devices
- [ ] By its rank in `MPI_COMM_WORLD` modulo 4, which is always the same thing
- [x] Or the batch system restricts each process to one GPU, which it then sees as device 0
- [ ] Randomly
> World ranks are node-local ranks only if processes are placed in a particular way; the node-local rank is always right.
:::

:::quiz single
What does a GPU-aware MPI library allow?
- [ ] Running MPI processes on the GPU
- [x] Passing GPU device pointers directly to MPI calls, avoiding explicit copies through host memory
- [ ] Automatic offloading of collectives to the GPU in every case
- [ ] Using OpenMP inside CUDA kernels
> With GPUDirect RDMA or peer-to-peer copies, data moves between GPUs without host staging.
:::

:::quiz multi
Which tools or settings show where processes and threads run?
- [x] `mpirun --report-bindings` (Open MPI)
- [x] `OMP_DISPLAY_AFFINITY=true`
- [x] Printing `sched_getcpu()` from every thread of every process
- [ ] `MPI_Get_processor_name` alone
> processor_name gives the node, not the cores.
:::

:::quiz single
A code is 95 % parallel inside OpenMP regions and 5 % serial between them (including master-only MPI calls). With 16 threads per process, what is the best possible speedup of a process over 1 thread?
- [ ] 16
- [x] About 9.1
- [ ] About 15.2
- [ ] 20
> Amdahl: 1 / (0.05 + 0.95/16) ≈ 9.1. That's why the serial parts of hybrid codes, including communication, matter so much.
:::

## Challenge questions

1. **Surface-to-volume.** A 3-D domain of 1024³ points on 64 nodes with 64 cores each. Compare the total halo data per node per step (1 ghost layer, 8 bytes per point) for pure MPI (4096 cubic subdomains) and for 1 process per node with 64 threads (64 cubic subdomains).

:::answer Answer
Pure MPI: 4096 subdomains of 64³ points (1024/16 = 64 per side). Each exchanges 6 faces of 64² points: 6 × 4096 × 8 B ≈ 197 kB per process, 64 processes per node: ≈ 12.6 MB per node per step (part of it stays inside the node, via shared memory, but it is still copied), in 64 × 6 = 384 messages per node. Hybrid: 64 subdomains of 256³ (1024/4 per side); each exchanges 6 × 256² × 8 B ≈ 3.1 MB per node, in 6 messages. So the hybrid version moves 4 times less data per node and 64 times fewer messages, in exchange for having to thread the whole computation efficiently. The factor 4 is the ratio of subdomain edges (256/64), since halo volume per node scales like surface per process × processes = (n²) × (N³/n³) ∝ 1/n.
:::

2. **Overlap with a communication thread.** Design a hybrid stencil step in which one thread performs the halo exchange while the other T − 1 threads update the interior, using `MPI_THREAD_FUNNELED`. How do you divide the interior work, and what limits the gain?

:::answer Answer
One parallel region; the main thread (`masked`) posts the halo receives/sends and waits for them; meanwhile the other threads update interior rows: use `#pragma omp for schedule(dynamic, chunk) nowait` over the interior, so that the main thread, when it finishes communicating, can join and take the remaining chunks (static scheduling would give the main thread a full share it can only start late). After an explicit barrier (the halos have arrived), all threads update the boundary rows. The gain is bounded by min(T_comm, T_interior) per step; it's limited by (a) the progress problem (Module 16.5): the main thread must keep calling MPI (e.g. `MPI_Waitall` or `MPI_Testall` in a loop) for the rendezvous to advance, so it is a good thing that it's dedicated; (b) one fewer computing thread during communication, i.e. (T − 1)/T of the compute rate; (c) the extra barrier. It pays when T_comm is a sizable fraction of the step (small subdomains, many nodes).
:::

3. **Why not MPI_THREAD_MULTIPLE everywhere?** A colleague proposes that every thread exchanges the halo of its own sub-block directly with its counterpart thread in the neighbour process. What has to be designed carefully, and what are the possible costs?

:::answer Answer
Matching: messages from different threads must be distinguishable: use tags (e.g. tag = thread id, or the sub-block index) or a duplicated communicator per thread (separate contexts also allow the MPI library to use separate internal queues, which some implementations exploit for concurrency); never `MPI_ANY_TAG`/`MPI_ANY_SOURCE` across threads. The pairing of threads must be the same in both processes (same thread counts and sub-block layout). Costs: MULTIPLE adds locking inside the MPI library, which can serialise concurrent calls and slow every call; many small messages (one per thread pair) instead of one per process, i.e. more latency and message-rate pressure; and the code becomes harder to reason about. Benefits: no serial communication phase, and each thread can overlap its own exchange with its own work. Newer MPI implementations (with per-communicator or per-thread "virtual communication interfaces") and MPI-4 partitioned communication (Module 16.7) aim to give the benefits with fewer of these costs; measure on the target system.
:::

## Plan your project: a hybrid Jacobi solver and its configuration

Write a hybrid MPI + OpenMP Jacobi solver for a 1024 × 1024 grid (top boundary 1, others 0), 100 iterations, distributed by rows over the processes, with OpenMP threads inside each process:

1. Initialise with `MPI_Init_thread(…, MPI_THREAD_FUNNELED, …)` and check the level.
2. Find the node layout with `MPI_Comm_split_type`: node-local rank and number of processes on the node; with `omp_get_num_procs()` choose the number of threads per process so that processes × threads = cores.
3. Print, for every process and thread, the CPU it runs on (`sched_getcpu()`), gathered to rank 0.
4. The solver: master-only halo exchange (`MPI_Sendrecv` of whole rows, outside parallel regions), the sweep in a `parallel for` with a static schedule, and initialisation in parallel with the same schedule (first touch).
5. Run it three times: 1 thread per process (pure MPI), the automatic thread count, and twice the automatic count (oversubscribed); print the times and checksums (which must agree).

**Design decisions**

- Pass the thread count explicitly with `num_threads(nt)` on each parallel directive, so one program can test several configurations.
- All MPI calls happen outside parallel regions (in serial code, on the main thread): master-only, which is FUNNELED-correct.
- The checksum is computed with an OpenMP reduction inside each process and an `MPI_Allreduce` across processes, weighted by global position.
- Report the slowest process's time.

**Milestones**: (1) the MPI-only solver (1 thread) and its checksum; (2) the OpenMP loops; (3) the node layout and the thread count; (4) the placement report; (5) the three configurations; (6) runs with `// mpirun -np 1` and `-np 2`.

**Extensions**: the funneled-overlap version of section 23.3; on a real node, a sweep of processes × threads with proper binding (`--map-by`/`--bind-to`, `OMP_PLACES`/`OMP_PROC_BIND`), and the same with `OMP_WAIT_POLICY=passive` for the oversubscribed case; a 2-D decomposition over processes (Module 18's project) with threads inside.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 2
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <omp.h>
#include <mpi.h>

#define NX 1024            /* columns */
#define NY 1024            /* rows, distributed over the processes */
#define ITERS 100

/* one Jacobi run with `nt` threads per process: halo exchange by the main thread
   (MPI_THREAD_FUNNELED), sweeps by all threads; returns the time, sets the checksum */
static double run(int nt, int rank, int size, double *checksum) {
    int y0 = (int)((long)rank * NY / size), ny = (int)((long)(rank + 1) * NY / size) - y0;
    int up = rank > 0 ? rank - 1 : MPI_PROC_NULL, down = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    size_t cells = (size_t)(ny + 2) * NX;
    double *u = malloc(cells * sizeof(double)), *v = malloc(cells * sizeof(double));
    #pragma omp parallel for num_threads(nt) schedule(static)   /* first touch by the threads */
    for (int i = 0; i < ny + 2; i++)
        for (int j = 0; j < NX; j++) {
            double b = (i == 0 && up == MPI_PROC_NULL) ? 1.0 : 0.0;   /* top boundary = 1 */
            u[(size_t)i * NX + j] = v[(size_t)i * NX + j] = b;
        }
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int it = 0; it < ITERS; it++) {
        /* communication: outside the parallel region, by the main thread only */
        MPI_Sendrecv(&u[1 * NX], NX, MPI_DOUBLE, up, 0, &u[(size_t)(ny + 1) * NX], NX, MPI_DOUBLE, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&u[(size_t)ny * NX], NX, MPI_DOUBLE, down, 1, &u[0], NX, MPI_DOUBLE, up, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        /* computation: all threads */
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 1; i <= ny; i++)
            for (int j = 1; j < NX - 1; j++)              /* columns 0 and NX-1: fixed at 0 */
                v[(size_t)i * NX + j] = 0.25 * (u[(size_t)(i - 1) * NX + j] + u[(size_t)(i + 1) * NX + j] +
                                                u[(size_t)i * NX + j - 1] + u[(size_t)i * NX + j + 1]);
        double *t = u; u = v; v = t;
    }
    double t = MPI_Wtime() - t0, s = 0, tmax;
    #pragma omp parallel for num_threads(nt) reduction(+:s)
    for (int i = 1; i <= ny; i++)
        for (int j = 0; j < NX; j++) s += u[(size_t)i * NX + j] * (1 + (y0 + i + j) % 3);
    MPI_Allreduce(&s, checksum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    free(u); free(v);
    return tmax;
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);

    /* where does each thread of each process run? */
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int lrank, lsize;
    MPI_Comm_rank(node, &lrank);
    MPI_Comm_size(node, &lsize);
    char where[256];
    int len = snprintf(where, sizeof where, "rank %d (node-local %d of %d):", rank, lrank, lsize);
    #pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num(), cpu = sched_getcpu();
        #pragma omp critical
        len += snprintf(where + len, sizeof where - len, " thread %d on cpu %d", tid, cpu);
    }
    char all[64][256];
    MPI_Gather(where, 256, MPI_CHAR, all, 256, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("thread level provided: %d (FUNNELED = %d), %d processes\n", provided, MPI_THREAD_FUNNELED, size);
        for (int r = 0; r < size; r++) printf("  %s\n", all[r]);
    }

    /* threads per process so that processes x threads = cores of the node */
    int cores = omp_get_num_procs();
    int nt = cores / lsize + (lrank < cores % lsize);
    if (nt < 1) nt = 1;
    double c1, c2, c0;
    double t0 = run(1, rank, size, &c0);              /* MPI only */
    double t1 = run(nt, rank, size, &c1);             /* hybrid, filling the node */
    double t2 = run(2 * nt, rank, size, &c2);         /* hybrid, oversubscribed 2x */
    if (rank == 0) {
        printf("%d cores on the node, %d processes on it -> %d thread(s) per process\n", cores, lsize, nt);
        printf("%d x %d thread(s): %.3f s, checksum %.10f\n", size, 1, t0, c0);
        printf("%d x %d thread(s): %.3f s, checksum %.10f\n", size, nt, t1, c1);
        printf("%d x %d thread(s): %.3f s, checksum %.10f  (oversubscribed)\n", size, 2 * nt, t2, c2);
    }
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L2** `_GNU_SOURCE` makes `sched_getcpu()` (a GNU extension in `<sched.h>`) available.
- **L15–L17** Each process owns `ny` consecutive rows starting at global row `y0`; its neighbours above and below, or `MPI_PROC_NULL` at the domain's top and bottom.
- **L18–L19** The local array with one ghost row above and below.
- **L20–L25** Parallel initialisation with the same `static` schedule as the sweep: each thread first touches (and thereby places, on a NUMA system) the rows it will later update. The top ghost row of the top process holds the boundary value 1.
- **L30–L33** The halo exchange, master-only: this code runs between parallel regions, on the main thread, which is all that `MPI_THREAD_FUNNELED` allows. Whole rows are contiguous, so no datatypes are needed.
- **L35–L39** The Jacobi sweep, divided over `nt` threads by rows. The two outer columns stay 0 (boundary).
- **L40** Swap the arrays (on the main thread, after the implied barrier at the end of the parallel loop).
- **L43–L46** The checksum: an OpenMP reduction over the process's rows, then an MPI reduction over the processes, weighted by the global position.
- **L47** The slowest process's time.
- **L54–L58** Ask for FUNNELED and check what was provided.
- **L61–L65** The processes on this node and this process's position among them.
- **L66–L79** Every process runs a 2-thread parallel region in which each thread appends "thread t on cpu c" to a string (`critical`, because they write the same string); the strings are gathered to rank 0 and printed. On a real cluster, with binding, this immediately shows whether processes and threads land where intended.
- **L82–L84** The node's cores divided among its processes (with remainder), at least one thread each: the rule of the third exercise.
- **L86–L88** Three runs of the same solver: pure MPI, hybrid filling the node exactly, and hybrid with twice as many threads as cores.
- **L89–L94** The times and checksums.

**Output on the course runner**

```text
thread level provided: 1 (FUNNELED = 1), 2 processes
  rank 0 (node-local 0 of 2): thread 1 on cpu 1 thread 0 on cpu 1
  rank 1 (node-local 1 of 2): thread 1 on cpu 1 thread 0 on cpu 1
2 cores on the node, 2 processes on it -> 1 thread(s) per process
2 x 1 thread(s): 0.251 s, checksum 10499.9409268332
2 x 1 thread(s): 0.756 s, checksum 10499.9409268332
2 x 2 thread(s): 1.006 s, checksum 10499.9409268332  (oversubscribed)
```

**Correctness.** All three runs give the same checksum, to the last digit, and so do runs with 1 process: the threads divide the rows of each process, but every point is computed from the same four values in the same order, whatever the configuration.

**Placement.** The runner reports 2 cores, so with 2 processes each gets 1 thread. The placement report is revealing: at the moment it was taken, **all four threads of both processes ran on CPU 1**. Nothing binds them, so the operating system is free to put them anywhere, and on this shared sandbox it sometimes gives the whole job a single CPU. That also explains the timings: the two identical "2 × 1" runs took 0.25 s and 0.76 s. On a real system, this is exactly what `--bind-to` / `OMP_PROC_BIND` prevent, and what the placement printout lets you check.

**Oversubscription.** On the dedicated 2-core test machine, the same program gives:

```text
2 cores on the node, 2 processes on it -> 1 thread(s) per process
2 x 1 thread(s): 0.062 s, checksum 10499.9409268332
2 x 1 thread(s): 0.058 s, checksum 10499.9409268332
2 x 2 thread(s): 0.753 s, checksum 10499.9409268332  (oversubscribed)
```

Running 2 threads per process, i.e. 4 threads on 2 cores, is **13 times slower**. The reason is waiting: an OpenMP thread that reaches the barrier at the end of a parallel loop spins, burning its core, while the thread it waits for may be descheduled on the same core, and the MPI process waiting in `MPI_Sendrecv` spins too. With `OMP_WAIT_POLICY=passive` (waiting threads sleep), the oversubscribed run takes 0.08–0.09 s, about the same as 2 × 1: the extra threads no longer hurt, but they don't help either, because there are no free cores. With one process, the automatic choice gives 1 × 2 threads: 0.049 s against 0.122 s with 1 thread, a speedup of 2.5 (super-linear, because each thread's half of the grid fits better in the cache). The rules that follow: processes × threads = cores, bind them, and check the placement.
:::
