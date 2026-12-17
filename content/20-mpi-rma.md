---
title: "MPI VII: One-Sided Communication and Shared-Memory Windows"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★☆ Important
time: 12 h
summary: Remote memory access (RMA): one process reads, writes or updates another's memory without the target's participation in each transfer. Windows (MPI_Win_create, MPI_Win_allocate, MPI_Win_create_dynamic with MPI_Win_attach) and displacement units; the communication calls MPI_Put, MPI_Get and MPI_Accumulate with all reduction operations, and the atomic MPI_Get_accumulate, MPI_Fetch_and_op and MPI_Compare_and_swap; request-based MPI_Rput, MPI_Rget, MPI_Raccumulate; the memory model and the three synchronisation modes - active target with MPI_Win_fence and with post-start-complete-wait (PSCW), and passive target with MPI_Win_lock, MPI_Win_lock_all, MPI_Win_flush and MPI_Win_sync; assertions; what is and isn't allowed inside an epoch; MPI-3 shared-memory windows (MPI_Win_allocate_shared, MPI_Win_shared_query) for direct load/store between processes on one node; when RMA beats message passing; common errors. Project - a load-balanced Mandelbrot computation with a global work counter (MPI_Fetch_and_op) and results gathered in a node-wide shared-memory window.
---

In message passing, every transfer needs both sides: a send and a matching receive. That's natural for regular exchanges, but awkward when only one side knows that a transfer is needed: a process that wants to read a value owned by another process at an unpredictable time, a global counter that any process may increment, a distributed hash table, a sparse update to a remote array. **One-sided communication** (remote memory access, RMA) lets a process (the **origin**) directly access a region of another process's memory (the **target**) that the target has exposed as a **window**. The target doesn't post matching calls; it only takes part in synchronisation, and with passive synchronisation not even that. On networks with RDMA hardware (InfiniBand, Slingshot and others), these operations can be executed by the network card without involving the target's CPU at all.

## 20.1 Windows

A window is a memory region that a process exposes for RMA; creating one is **collective** over a communicator, and every process can expose a region of a different size (or none, size 0).

- **`MPI_Win_create(base, size, disp_unit, info, comm, &win)`**: expose existing memory (`size` bytes at `base`).
- **`MPI_Win_allocate(size, disp_unit, info, comm, &baseptr, &win)`**: let MPI allocate the memory (it can choose memory that is registered with the network or otherwise faster for RMA). Prefer this.
- **`MPI_Win_allocate_shared`**: memory that other processes on the same node can access with ordinary loads and stores (section 20.7).
- **`MPI_Win_create_dynamic(info, comm, &win)`** + **`MPI_Win_attach(win, base, size)`** / `MPI_Win_detach`: a window to which memory can be attached and detached later; targets are addressed by absolute addresses (obtained with `MPI_Get_address` and communicated to the origin). Used for dynamic data structures.
- **`MPI_Win_free(&win)`**: collective; after all RMA on the window has completed.

**Displacements.** RMA calls address target memory as (target rank, displacement): the byte address accessed is `base + target_disp × disp_unit`, where `base` and `disp_unit` are the **target's** values from window creation. With `disp_unit = sizeof(double)`, displacement k means "element k of the target's array of doubles"; with `disp_unit = 1`, displacements are byte offsets. Each process passes its own `disp_unit`, and the origin uses the target's.

```c norun
double *data;
MPI_Win win;
MPI_Win_allocate(n * sizeof(double), sizeof(double), MPI_INFO_NULL, comm, &data, &win);
/* ... element k of process r's array is (r, k) for RMA ... */
MPI_Win_free(&win);           /* also frees `data` (it was allocated by MPI) */
```

:::quiz single
Rank 1 created its window with `disp_unit = 4` and base address B. Rank 0 calls `MPI_Put(…, 1, 10, …)` (target rank 1, displacement 10). Where is the data written?
- [ ] At B + 10 in rank 0's memory
- [x] At B + 40 in rank 1's memory
- [ ] At B + 10 in rank 1's memory
- [ ] At B + 80 in rank 1's memory
> The target's disp_unit scales the displacement: B + 10 × 4.
:::

## 20.2 Communication calls

**`MPI_Put(origin_addr, origin_count, origin_type, target_rank, target_disp, target_count, target_type, win)`**: copy data from the origin's buffer to the target's window. **`MPI_Get(…)`**: the reverse. Both may use derived datatypes on either side (strided gets and puts in one call).

**`MPI_Accumulate(…, op, win)`**: combine the origin's data into the target's location with a predefined reduction operation (`MPI_SUM`, `MPI_MAX`, …, or `MPI_REPLACE`, which makes it an atomic put). Unlike puts, concurrent accumulates to the same location are **well defined**: each is applied **atomically** per basic element, in some order. User-defined operations aren't allowed.

**`MPI_Get_accumulate(origin, …, result, …, op, win)`**: fetch the old value and apply the operation atomically (`MPI_NO_OP` makes it an atomic read). **`MPI_Fetch_and_op(origin, result, type, target, disp, op, win)`**: the same for a single element, often implemented with network atomics. **`MPI_Compare_and_swap(origin, compare, result, type, target, disp, win)`**: if the target value equals `compare`, replace it with `origin`; in any case return the old value. These are the building blocks of lock-free distributed data structures: counters, queues, locks, hash tables.

**Request-based versions**: `MPI_Rput`, `MPI_Rget`, `MPI_Raccumulate`, `MPI_Rget_accumulate` return a request that completes when the operation is locally complete (for a put, the origin buffer can be reused; for a get, the data has arrived). Only within passive-target epochs.

**All RMA calls are nonblocking**: they **start** an operation. The data is guaranteed to have arrived (put/accumulate) or to be available (get) only after **synchronisation** (next sections). Until then, don't modify the origin buffer of a put or read the result buffer of a get.

## 20.3 Active target synchronisation: MPI_Win_fence

The simplest model: **`MPI_Win_fence(assert, win)`**, called **collectively** by all processes of the window, separates **epochs**. RMA operations issued between two fences complete at the second fence: after it, every put has arrived in its target's window and every get has delivered its data, everywhere. It's like a barrier for RMA (but cheaper in good implementations).

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double *ghost;                                         /* each process exposes 2 doubles: */
    MPI_Win win;                                           /* ghost[0] from left, ghost[1] from right */
    MPI_Win_allocate(2 * sizeof(double), sizeof(double), MPI_INFO_NULL, MPI_COMM_WORLD, &ghost, &win);
    ghost[0] = ghost[1] = -1;
    double mine = 10.0 * rank;
    int left = (rank - 1 + size) % size, right = (rank + 1) % size;

    MPI_Win_fence(0, win);                                 /* start an epoch */
    MPI_Put(&mine, 1, MPI_DOUBLE, right, 0, 1, MPI_DOUBLE, win);   /* into right's ghost[0] */
    MPI_Put(&mine, 1, MPI_DOUBLE, left,  1, 1, MPI_DOUBLE, win);   /* into left's ghost[1]  */
    MPI_Win_fence(0, win);                                 /* all puts have arrived */

    printf("rank %d: ghost from left %g, from right %g\n", rank, ghost[0], ghost[1]);
    MPI_Win_free(&win);
    MPI_Finalize();
    return 0;
}
```

The targets never call anything specific to the data; they just take part in the fences. Compared with a send/receive halo exchange, there is no matching, no tags and no unexpected messages.

**Assertions** let the implementation skip work: `MPI_MODE_NOPRECEDE` (no RMA calls before this fence: nothing to complete; use on the first fence), `MPI_MODE_NOSUCCEED` (no RMA calls after it; use on the last), `MPI_MODE_NOSTORE` (the local window wasn't updated by local stores since the last sync), `MPI_MODE_NOPUT` (the local window won't be the target of puts or accumulates until the next sync). Combine them with `|`. Wrong assertions make the program erroneous.

:::quiz multi
Which statements about `MPI_Win_fence` are true?
- [x] It is collective over the window's communicator
- [x] After the closing fence, puts issued in the epoch are complete at their targets
- [ ] It's needed only on the origin processes
- [x] The value received by an `MPI_Get` may be read only after the next fence
- [ ] RMA calls issued before the first fence are allowed
> A fence opens and closes epochs on all processes; RMA calls need an open epoch, and their results are guaranteed only after it closes.
:::

## 20.4 Generalised active target: post–start–complete–wait

Fences synchronise **all** processes. When each process only interacts with a few others (halo exchanges, pipelines), **PSCW** synchronises only those:

- The **target** exposes its window to a group of origins: `MPI_Win_post(origin_group, assert, win)` … then `MPI_Win_wait(win)` (blocks until all those origins have completed).
- The **origin** opens an access epoch to a group of targets: `MPI_Win_start(target_group, assert, win)`, issues RMA calls, then `MPI_Win_complete(win)` (all its operations are complete at the origin; the target learns of it in `MPI_Win_wait`).

```c norun
MPI_Win_post(neighbours, 0, win);      /* I may be accessed by my neighbours ...       */
MPI_Win_start(neighbours, 0, win);     /* ... and I will access them                   */
MPI_Put(edge_l, n, MPI_DOUBLE, left,  disp_r, n, MPI_DOUBLE, win);
MPI_Put(edge_r, n, MPI_DOUBLE, right, disp_l, n, MPI_DOUBLE, win);
MPI_Win_complete(win);                 /* my puts are done                             */
MPI_Win_wait(win);                     /* my neighbours' puts into my window are done  */
```

The groups are `MPI_Group`s (Module 19), e.g. built with `MPI_Group_incl` from the communicator's group. `MPI_Win_test` is a nonblocking `MPI_Win_wait`.

## 20.5 Passive target synchronisation: locks and flushes

In passive mode, the **target does nothing at all**: the origin alone delimits its access epoch.

- **`MPI_Win_lock(lock_type, target, assert, win)`** … **`MPI_Win_unlock(target, win)`**: an access epoch to one target. `MPI_LOCK_EXCLUSIVE` serialises with all other lockers of that target (a critical section on the target's window); `MPI_LOCK_SHARED` allows concurrent shared lockers (use it with accumulates, which are atomic anyway, and for reads). When `MPI_Win_unlock` returns, all operations of the epoch are complete at the origin **and** at the target.
- **`MPI_Win_lock_all(assert, win)`** … **`MPI_Win_unlock_all(win)`**: a shared-lock epoch to **all** targets at once; the usual choice in modern codes, which open one long epoch and use flushes inside it.
- **`MPI_Win_flush(target, win)`**: complete all operations to `target` issued so far (at origin and target), without ending the epoch; `MPI_Win_flush_all`; `MPI_Win_flush_local(target, win)` / `_local_all`: complete them **locally** only (origin buffers reusable, gets delivered).
- **`MPI_Win_sync(win)`**: synchronise the private and public copies of the local window (memory barrier semantics); needed when mixing RMA with direct loads/stores to the window memory, in particular with shared-memory windows.

Note that "lock" here means an **access epoch**, not a mutex in the usual sense: an exclusive lock only excludes other RMA lock epochs on that target, and a shared lock doesn't stop concurrent conflicting puts (those are erroneous anyway, see section 20.6).

**A global counter** is the classic use of passive target with atomics:

```c perf
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    long *counter;
    MPI_Win win;
    MPI_Win_allocate(rank == 0 ? sizeof(long) : 0, sizeof(long), MPI_INFO_NULL, MPI_COMM_WORLD,
                     &counter, &win);
    if (rank == 0) *counter = 0;
    MPI_Barrier(MPI_COMM_WORLD);                                /* the counter is initialised */

    MPI_Win_lock_all(0, win);                                   /* one long passive epoch */
    long got[3];
    for (int k = 0; k < 3; k++) {
        long one = 1;
        MPI_Fetch_and_op(&one, &got[k], MPI_LONG, 0, 0, MPI_SUM, win);   /* old value, then +1 */
        MPI_Win_flush(0, win);                                  /* now got[k] is valid */
    }
    MPI_Win_unlock_all(win);

    printf("rank %d got tickets %ld %ld %ld\n", rank, got[0], got[1], got[2]);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("final counter: %ld\n", *counter);   /* 12 = 4 ranks x 3 */
    MPI_Win_free(&win);
    MPI_Finalize();
    return 0;
}
```

Every ticket from 0 to 11 is handed out exactly once, in an order that depends on timing. Rank 0 doesn't participate in the increments at all (beyond taking tickets itself). The project uses exactly this to hand out work dynamically.

:::quiz single
Why does the counter example call `MPI_Win_flush` before reading `got[k]`?
- [ ] To release the lock
- [x] Because `MPI_Fetch_and_op` only starts the operation; the fetched value is valid only after the operation completes
- [ ] To make the increment visible to rank 0
- [ ] It's not necessary: `MPI_Fetch_and_op` is blocking
> All RMA calls are nonblocking; flush (or unlock) completes them.
:::

:::exercise A ticket dispenser
Rank 0's window holds one `long` counter, initialised to 0. `take_ticket(win)` must atomically fetch the current value and increment the counter by one, and return the fetched value, so that no two calls anywhere ever get the same ticket. The starter reads the counter but never changes it. Fix it.
```c starter
#include <mpi.h>
long take_ticket(MPI_Win win) {
    long one = 1, old = -1;
    MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
    MPI_Fetch_and_op(&one, &old, MPI_LONG, 0, 0, MPI_NO_OP, win);
    MPI_Win_unlock(0, win);
    return old;
}
```
```c solution
#include <mpi.h>
long take_ticket(MPI_Win win) {
    long one = 1, old = -1;
    MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);              /* atomics need no exclusive lock */
    MPI_Fetch_and_op(&one, &old, MPI_LONG, 0, 0, MPI_SUM, win);   /* old = counter; counter += 1 */
    MPI_Win_unlock(0, win);                                /* completes the operation */
    return old;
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
    long *c;
    MPI_Win win;
    MPI_Win_allocate(rank == 0 ? sizeof(long) : 0, sizeof(long), MPI_INFO_NULL, MPI_COMM_WORLD, &c, &win);
    if (rank == 0) *c = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    long t[2];
    t[0] = take_ticket(win);
    t[1] = take_ticket(win);
    long all[32];
    MPI_Allgather(t, 2, MPI_LONG, all, 2, MPI_LONG, MPI_COMM_WORLD);
    int seen[32] = {0};
    for (int k = 0; k < 2 * size; k++) { CHECK(all[k] >= 0 && all[k] < 2 * size); if (all[k] >= 0 && all[k] < 32) seen[all[k]]++; }
    for (int k = 0; k < 2 * size; k++) CHECK_INT(seen[k], 1);       /* each ticket exactly once */
    CHECK(t[1] > t[0]);
    MPI_Win_free(&win);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** A shared lock is enough: `MPI_Fetch_and_op` is atomic per element, so concurrent tickets from different processes can't interfere, and shared locks don't serialise the processes against each other.
- **L5** `MPI_SUM` with operand 1 increments the counter and returns the value **before** the increment in `old`. The starter's `MPI_NO_OP` is an atomic **read**: every caller got 0 and the counter never moved.
- **L6** The unlock completes the operation at the target and at the origin, so `old` is valid after it. (Inside a long `MPI_Win_lock_all` epoch, `MPI_Win_flush(0, win)` would do the same.)
- The test checks that the 8 tickets of 4 processes are exactly 0 … 7, each once, and that each process's second ticket is larger than its first: tickets from one process are ordered because its calls happen one after the other.
:::

## 20.6 The rules: conflicts, ordering and the memory model

RMA is fast because it gives few guarantees. What is **erroneous** (the outcome is undefined):

- **conflicting accesses within an epoch**: two puts to the same target location, or a put and a get of the same location, from different origins (or the same origin) in the same epoch; a local store to a window location while a remote put/get to it may be in progress;
- accessing (reading or writing) the origin buffer of a pending put/get before completion;
- issuing RMA calls outside an epoch.

What is **well defined**:

- concurrent **accumulates** to the same location with the same operation (or `MPI_REPLACE`/`MPI_NO_OP`): atomic per basic element. Accumulate is the tool whenever several processes may update the same element;
- **ordering of accumulates** from one origin to one target location: by default in program order (this can be relaxed with the info key `accumulate_ordering = none` for speed). Puts and gets are **not** ordered with each other: a get after a put to the same location in the same epoch may return the old value;
- operations to **different** locations proceed independently.

**Memory model.** MPI-3 defines the **unified** model (public and private copies of the window are eventually identical, as on cache-coherent machines; the normal case today, check with the window attribute `MPI_WIN_MODEL`) and the **separate** model (copies synchronised only at synchronisation calls). In the unified model, a local store becomes visible to remote gets eventually; to make it visible at a defined point, use `MPI_Win_sync` (or the synchronisation calls).

:::exercise Sum into one location: Put or Accumulate?
Every process contributes `value` to a sum held in element 0 of rank 0's window (rank 0 initialises it to 0 and everyone calls `add_to_root` once inside a fence epoch). The starter uses `MPI_Put`, and the result isn't the sum. Fix it.
```c starter
#include <mpi.h>
void add_to_root(double value, MPI_Win win) {
    MPI_Put(&value, 1, MPI_DOUBLE, 0, 0, 1, MPI_DOUBLE, win);
}
```
```c solution
#include <mpi.h>
void add_to_root(double value, MPI_Win win) {
    MPI_Accumulate(&value, 1, MPI_DOUBLE, 0, 0, 1, MPI_DOUBLE, MPI_SUM, win);   /* atomic += */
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
    double *sum;
    MPI_Win win;
    MPI_Win_allocate(rank == 0 ? sizeof(double) : 0, sizeof(double), MPI_INFO_NULL, MPI_COMM_WORLD, &sum, &win);
    if (rank == 0) *sum = 0;
    MPI_Win_fence(0, win);
    add_to_root(rank + 1.0, win);                      /* 1 + 2 + 3 + 4 */
    MPI_Win_fence(0, win);
    if (rank == 0) CHECK_DBL(*sum, size * (size + 1) / 2.0, 0);
    MPI_Win_free(&win);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** `MPI_Accumulate` with `MPI_SUM` adds the origin's value to the target element atomically; concurrent accumulates from all processes to the same element are allowed and all of them take effect, in some order (for integers the result is exact; for floating point, the order can affect the last bits).
- The starter's puts from four processes to the same location in the same epoch were **conflicting** accesses: the outcome is undefined. In practice the element ends up holding one of the values (whichever was applied last), never the sum: a put **replaces**, it doesn't add.
:::

:::exercise Displacement units
Rank 0 exposes an array of `n` doubles. `put_element(v, k, win)` must write `v` into element `k` of rank 0's array. `create_window(base, n, &win)` creates the window. The starter's two functions don't agree about displacements. Fix `create_window` so that displacements count **elements**, without changing `put_element`.
```c starter
#include <mpi.h>
void create_window(double *base, int n, MPI_Win *win) {
    MPI_Win_create(base, n * sizeof(double), 1, MPI_INFO_NULL, MPI_COMM_WORLD, win);
}
void put_element(double v, int k, MPI_Win win) {
    MPI_Put(&v, 1, MPI_DOUBLE, 0, k, 1, MPI_DOUBLE, win);
}
```
```c solution
#include <mpi.h>
void create_window(double *base, int n, MPI_Win *win) {
    MPI_Win_create(base, n * sizeof(double), sizeof(double), MPI_INFO_NULL, MPI_COMM_WORLD, win);
}
void put_element(double v, int k, MPI_Win win) {
    MPI_Put(&v, 1, MPI_DOUBLE, 0, k, 1, MPI_DOUBLE, win);     /* byte address base + k * 8 */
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
    double a[8] = {0};
    MPI_Win win;
    create_window(a, rank == 0 ? 8 : 0, &win);
    MPI_Win_fence(0, win);
    put_element(100.0 + rank, 2 * rank, win);          /* rank r writes element 2r */
    MPI_Win_fence(0, win);
    if (rank == 0)
        for (int r = 0; r < size; r++) { CHECK_DBL(a[2 * r], 100.0 + r, 0); CHECK_DBL(a[2 * r + 1], 0, 0); }
    MPI_Win_free(&win);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** The third argument of `MPI_Win_create` is the **displacement unit**: target displacements are multiplied by it. With `sizeof(double)`, displacement k addresses element k. The starter used 1, so displacement k meant **byte** k: rank 1's value was written at byte 2, overlapping elements 0 and 1, and the doubles came out as garbage.
- **L4** The window size is in **bytes** regardless of the displacement unit. Ranks other than 0 expose nothing (size 0), which is allowed.
- **L6** `MPI_Put` to (rank 0, displacement k) now writes 8 bytes at `base + 8k`. The displacement unit belongs to the **target's** window: different processes may use different units, and an origin always uses the target's.
:::

## 20.7 Shared-memory windows

Processes on the same node share physical memory. **`MPI_Win_allocate_shared(size, disp_unit, info, comm, &baseptr, &win)`** (on a communicator whose processes are all on one node, typically from `MPI_Comm_split_type(…, MPI_COMM_TYPE_SHARED, …)`) allocates a window that **every process of the communicator can access directly with loads and stores**, like memory shared between threads. **`MPI_Win_shared_query(win, rank, &size, &disp_unit, &baseptr)`** returns the address, in the calling process's address space, of another process's segment.

By default the segments are allocated **contiguously** in rank order (so rank 1's segment starts right after rank 0's), which allows one process to allocate everything and the others to allocate 0 bytes and query rank 0's segment: a single shared array. The info key `alloc_shared_noncontig = true` lets the implementation place each segment separately (e.g. in its owner's NUMA domain), which can be faster; then always use `MPI_Win_shared_query`.

Uses: avoid duplicating large read-only data (tables, a mesh, a neural network's weights) in every process of a node; replace intra-node messages by direct access (the hybrid "MPI + MPI" model, an alternative to MPI + OpenMP, Module 23); and node-level gathers and reductions without copies.

**Synchronisation** is now your responsibility, as with threads: loads and stores are not MPI operations, so MPI can't order them. The usual pattern is a passive epoch held for the whole time (`MPI_Win_lock_all`) plus `MPI_Win_sync` (a memory barrier) and a process synchronisation (`MPI_Barrier`, or a message) between writing and reading:

```c norun
MPI_Win_lock_all(MPI_MODE_NOCHECK, win);
shared[my_part] = compute();          /* plain stores into the shared segment */
MPI_Win_sync(win);                    /* make my stores visible ...           */
MPI_Barrier(nodecomm);                /* ... and wait until everyone's are    */
MPI_Win_sync(win);                    /* ... and see theirs                   */
use(shared[other_part]);              /* plain loads                          */
MPI_Win_unlock_all(win);
```

Data races are as real as with threads (Module 3): two processes storing to the same location without synchronisation is a race; atomics need `MPI_Accumulate`/`MPI_Fetch_and_op` on the window or C11 atomics on the shared memory.

:::exercise Reading other processes' shared segments
On one node, every process allocates its own segment of a shared window: rank r stores `r + 1` doubles, all equal to r. `shared_total(win)` (called by rank 0 after the segments are filled and synchronised) must return the sum of all elements of all segments, reading them directly from shared memory. The starter assumes all segments have the length of rank 0's. Fix it with `MPI_Win_shared_query`.
```c starter
#include <mpi.h>
double shared_total(MPI_Win win, MPI_Comm node) {
    int size;
    MPI_Comm_size(node, &size);
    MPI_Aint seg;
    int du;
    double *base;
    MPI_Win_shared_query(win, 0, &seg, &du, &base);
    long n0 = seg / (long)sizeof(double);
    double s = 0;
    for (int r = 0; r < size; r++)
        for (long i = 0; i < n0; i++) s += base[r * n0 + i];
    return s;
}
```
```c solution
#include <mpi.h>
double shared_total(MPI_Win win, MPI_Comm node) {
    int size;
    MPI_Comm_size(node, &size);
    double s = 0;
    for (int r = 0; r < size; r++) {
        MPI_Aint seg;
        int du;
        double *p;
        MPI_Win_shared_query(win, r, &seg, &du, &p);        /* rank r's segment, in MY address space */
        for (long i = 0; i < seg / (long)sizeof(double); i++) s += p[i];
    }
    return s;
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int nr, ns;
    MPI_Comm_rank(node, &nr);
    MPI_Comm_size(node, &ns);
    double *mine;
    MPI_Win win;
    MPI_Win_allocate_shared((nr + 1) * sizeof(double), sizeof(double), MPI_INFO_NULL, node, &mine, &win);
    MPI_Win_lock_all(0, win);
    for (int i = 0; i <= nr; i++) mine[i] = nr;
    MPI_Win_sync(win);
    MPI_Barrier(node);
    MPI_Win_sync(win);
    if (nr == 0) {
        double expect = 0;
        for (int r = 0; r < ns; r++) expect += (double)r * (r + 1);    /* 0 + 2 + 6 + 12 = 20 */
        CHECK_DBL(shared_total(win, node), expect, 0);
    }
    MPI_Win_unlock_all(win);
    MPI_Win_free(&win);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6–L10** For each rank r, `MPI_Win_shared_query` returns the size (in bytes) of r's segment and a pointer to it that is valid **in the calling process**. Segment sizes can differ between processes, and the segments needn't be adjacent at all (with `alloc_shared_noncontig`).
- **L11** Sum r's elements through the pointer: plain loads from shared memory, no MPI communication.
- The starter computed every segment's position as if all had rank 0's length (1 element), so it read rank 1's segment at element 1 (correct only by accident), rank 2's at element 2 (actually inside rank 1's segment), and never reached the end. The result was 0 + 1 + 1 + 2 = 4 instead of 20.
- The test shows the synchronisation pattern of section 20.7: stores, `MPI_Win_sync`, a barrier, `MPI_Win_sync`, then loads, all inside a `lock_all` epoch.
:::

## 20.8 When to use RMA

RMA is the right tool when:

- the **target doesn't know** when or by whom it will be accessed (global counters, work queues, distributed hash tables, irregular remote updates, graph algorithms);
- many small, independent remote updates would otherwise need many matched messages (accumulates to random locations);
- you want to exploit **RDMA hardware** and avoid the target's CPU (and its matching overhead);
- processes on a node should **share data structures** (shared-memory windows).

Message passing is usually simpler and as fast for regular, bulk-synchronous exchanges like halo exchanges, where both sides know exactly what is exchanged (a fence-based put halo can be competitive, but needs care with epochs). Performance of RMA varies more between implementations and networks than that of point-to-point; benchmark before committing a design to it. PGAS languages and libraries (OpenSHMEM, UPC++, Coarray Fortran, Module 30) offer the one-sided model with a simpler API, and often run on top of the same network primitives as MPI RMA.

## Review quiz

:::quiz single
What does the target process have to do in a passive-target epoch?
- [ ] Call `MPI_Win_fence`
- [ ] Call `MPI_Win_post` and `MPI_Win_wait`
- [x] Nothing: the origin's lock/unlock (or flush) alone delimit the access
- [ ] Call `MPI_Recv`
> That's what "passive" means. The target only had to create the window.
:::

:::quiz multi
Which operations from several origins to the same target location in the same epoch are well defined?
- [x] `MPI_Accumulate` with `MPI_SUM` from all of them
- [ ] `MPI_Put` from all of them
- [x] `MPI_Fetch_and_op` with `MPI_SUM`
- [ ] An `MPI_Put` from one and an `MPI_Get` from another
- [x] `MPI_Accumulate` with `MPI_REPLACE` from all of them
> Accumulate-family operations are atomic per element; puts and gets to the same location conflict.
:::

:::quiz single
`MPI_Get(buf, …)` has been called inside a lock_all epoch. When may `buf` be read?
- [ ] Immediately
- [x] After `MPI_Win_flush_local` (or `MPI_Win_flush`, or `MPI_Win_unlock_all`) for that target
- [ ] After the target calls `MPI_Win_sync`
- [ ] Only after `MPI_Win_free`
> Gets complete locally at a flush or at the end of the epoch.
:::

:::quiz single
What does `MPI_Compare_and_swap(&new, &expected, &old, MPI_INT, t, d, win)` do?
- [ ] Always writes `new`, returns `expected`
- [x] Atomically: if the target value equals `expected`, replaces it with `new`; returns the previous value in `old` in either case
- [ ] Compares `new` and `expected` locally
- [ ] Swaps the origin and target buffers
> CAS is the primitive for distributed locks and lock-free structures; check `old == expected` to know whether the swap happened.
:::

:::quiz multi
Which statements about `MPI_Win_allocate_shared` are true?
- [x] All processes of its communicator must be able to share memory (normally: be on the same node)
- [x] Processes access each other's segments with ordinary loads and stores
- [x] `MPI_Win_shared_query` gives a pointer to another process's segment
- [ ] MPI automatically prevents data races between the processes
- [ ] The segments are always contiguous
> Shared windows behave like thread-shared memory: synchronisation and races are the programmer's job. Non-contiguous allocation can be requested.
:::

:::quiz single
In a PSCW epoch, what does `MPI_Win_wait` do on the target?
- [ ] Waits until the target's own RMA calls complete
- [x] Blocks until all origins in the posted group have called `MPI_Win_complete`, so their RMA accesses to this window are finished
- [ ] Waits for a message from the origin
- [ ] Same as `MPI_Barrier`
> The exposure epoch ends when all origins that were granted access have completed.
:::

:::quiz single
Which assertion may be passed to the **first** `MPI_Win_fence` of a program, before any RMA call has been made?
- [x] `MPI_MODE_NOPRECEDE`
- [ ] `MPI_MODE_NOSUCCEED`
- [ ] `MPI_MODE_NOCHECK`
- [ ] `MPI_LOCK_SHARED`
> NOPRECEDE: no RMA operations precede this fence, so it doesn't have to complete anything. NOSUCCEED belongs on the last fence.
:::

:::quiz multi
Why are `MPI_Win_lock_all` + `MPI_Win_flush` popular in modern RMA codes?
- [x] One long epoch avoids repeated lock/unlock overhead
- [x] Flushes complete operations to a target exactly when the result is needed
- [ ] They make puts to the same location well defined
- [x] Shared locks let all processes access all targets concurrently
> Conflicting puts remain erroneous whatever the synchronisation mode.
:::

:::quiz single
A code uses a shared-memory window: process 1 stores a value, then process 0 loads it. Which is the minimal correct synchronisation between the store and the load?
- [ ] None: shared memory is coherent
- [ ] `MPI_Win_sync` on process 1 only
- [x] `MPI_Win_sync` on process 1, a process synchronisation (e.g. barrier or message), `MPI_Win_sync` on process 0
- [ ] `MPI_Win_fence` on process 0 only
> Memory barriers on both sides plus an actual ordering of the two processes, exactly as with threads.
:::

:::quiz single
For which task is one-sided communication most clearly better suited than two-sided?
- [ ] A regular halo exchange with fixed neighbours
- [ ] Broadcasting input parameters
- [x] Processes incrementing counters in a large distributed table at random locations that the owners can't predict
- [ ] Gathering results to rank 0 at the end
> Unpredictable, fine-grained remote updates are where avoiding the target's participation pays off.
:::

## Challenge questions

1. **A distributed lock.** Implement a simple mutual-exclusion lock with RMA: an `int` on rank 0 is 0 when free and 1 when taken. Give `acquire` and `release`, and discuss fairness and network traffic.

:::answer Answer
`acquire`: inside a `lock_all` epoch, loop `{ int one = 1, zero = 0, old; MPI_Compare_and_swap(&one, &zero, &old, MPI_INT, 0, 0, win); MPI_Win_flush(0, win); if (old == 0) break; }`: the CAS succeeds only if the lock was free. `release`: `int zero = 0, old; MPI_Fetch_and_op(&zero, &old, MPI_INT, 0, 0, MPI_REPLACE, win); MPI_Win_flush(0, win);` (an atomic write; a plain put could conflict with concurrent CAS operations, which is erroneous). Before releasing, flush any RMA done under the lock so it's complete before others enter. Problems: no **fairness** (any spinning process may win; one can starve), and **contention**: all waiting processes hammer the same location on rank 0 over the network. Better designs: back off between attempts (exponential delays), or an MCS-style queue lock where each waiter spins on a flag in **its own** window and the releaser hands the lock to the next in a queue (one remote operation per hand-over, FIFO fairness). For a lock on one target's data, `MPI_Win_lock(MPI_LOCK_EXCLUSIVE, …)` already provides mutual exclusion of RMA epochs.
:::

2. **Fence halo versus message halo.** Compare a halo exchange done with `MPI_Put` between two fences with one done with `MPI_Irecv`/`MPI_Isend`/`MPI_Waitall`. When could each be faster?

:::answer Answer
Puts avoid message matching, unexpected-message buffering and tag handling, and on RDMA networks they write directly into the target's ghost cells, possibly without any CPU involvement at the target. But a fence is a collective synchronisation of **all** processes of the window (some implementations use a barrier-like algorithm, O(log P) latency, or worse), whereas the message version only synchronises neighbours. So: on many processes with few neighbours each, nonblocking point-to-point (or PSCW with only the neighbour groups, or passive target with notification) usually wins; for small process counts, or with hardware RMA and an efficient fence, puts can win by eliminating matching overhead. Modern variants: put + `MPI_Win_flush` + a notification (e.g. an accumulate to a flag or a zero-byte message) to signal arrival, which avoids global synchronisation. As always, measure on the target system.
:::

3. **Why `MPI_Accumulate` with `MPI_REPLACE` and not `MPI_Put`?** Two processes may write the same element of a window concurrently, and it doesn't matter which value wins. Why use `MPI_Accumulate(…, MPI_REPLACE, …)` instead of `MPI_Put`?

:::answer Answer
Concurrent puts to the same location are erroneous: the standard allows any outcome, including a **torn** value (bytes from both writes) for multi-byte elements, especially when the network splits transfers. Accumulate operations are atomic per basic element, so with `MPI_REPLACE` the location always ends up holding one of the two complete values. The cost is usually small (often the same hardware path for 8-byte elements). The same applies to reads that may race with writes: use `MPI_Get_accumulate` with `MPI_NO_OP` (or `MPI_Fetch_and_op` with `MPI_NO_OP`) for an atomic read instead of `MPI_Get`.
:::

## Plan your project: a load-balanced Mandelbrot with RMA

Compute the Mandelbrot set on a 600 × 400 grid with up to 2000 iterations per point, and record the total number of iterations of each image row. The cost of a row varies strongly (rows through the middle of the set are much more expensive), so the distribution of rows matters. Implement three distributions and compare:

1. **Static blocks**: each process gets a contiguous range of rows.
2. **Static cyclic**: process r gets rows r, r + P, r + 2P, ….
3. **Dynamic**: a global row counter in rank 0's window; each process repeatedly takes the next row with `MPI_Fetch_and_op` until none are left.

Store the per-row results directly into a **shared-memory window** (one array of 400 `long`s for the node, allocated by node rank 0); rank 0 sums them. For each version print the total (must be identical), the load imbalance (maximum / mean, of the work and of the time per process), the time, and the number of rows each process computed.

**Design decisions**

- The shared window needs all processes on one node: check with `MPI_Comm_split_type` and stop otherwise (on a cluster, use one window per node and combine the per-node results with a reduction).
- All processes allocate 0 bytes except node rank 0, and everyone uses `MPI_Win_shared_query(win, 0, …)` to find the shared array.
- Use passive epochs: `MPI_Win_lock_all` around the stores into the shared array, with `MPI_Win_sync` before the epoch ends, and around the counter operations, with `MPI_Win_flush` after each fetch (the value is needed immediately).
- Reset the counter and the result array before each version, and make sure nobody resets while rank 0 is still reading: `MPI_Gather` doesn't synchronise (non-root processes may return before the root has received everything), so add a barrier at the end of each version.
- Report imbalance of both work (iterations) and time: with dynamic scheduling, faster processes do more work, so the work can differ while the times are balanced.

**Milestones**: (1) `mandel_row` and a serial total; (2) static blocks with the shared result array; (3) cyclic; (4) the counter; (5) compare totals and imbalance with 2 and 4 processes.

**Extensions**: hand out chunks of several rows per `MPI_Fetch_and_op` (fewer remote operations) and find the best chunk size; guided self-scheduling (chunk size proportional to the remaining rows / P); replace the counter by a two-sided master–worker scheme and compare.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define W 600
#define H 400
#define MAXIT 2000

/* iterations of z = z^2 + c summed over one image row: the "work" of row y */
static long mandel_row(int y) {
    long total = 0;
    double ci = -1.2 + 2.4 * y / H;
    for (int x = 0; x < W; x++) {
        double cr = -2.1 + 3.0 * x / W, zr = 0, zi = 0;
        int k = 0;
        while (k < MAXIT && zr * zr + zi * zi <= 4.0) {
            double t = zr * zr - zi * zi + cr;
            zi = 2 * zr * zi + ci;
            zr = t;
            k++;
        }
        total += k;
    }
    return total;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* 1. a shared-memory window on the node holding one result per row (all on node rank 0) */
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int nrank, nsize;
    MPI_Comm_rank(node, &nrank);
    MPI_Comm_size(node, &nsize);
    if (nsize != size) {
        if (rank == 0) fprintf(stderr, "this demo needs all processes on one node\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    long *rows;                                       /* will point into node rank 0's segment */
    MPI_Win shwin;
    MPI_Win_allocate_shared(nrank == 0 ? H * sizeof(long) : 0, sizeof(long), MPI_INFO_NULL,
                            node, &rows, &shwin);
    MPI_Aint segsize;
    int du;
    MPI_Win_shared_query(shwin, 0, &segsize, &du, &rows);   /* every process: rank 0's segment */

    /* 2. a window with one counter on rank 0, for dynamic self-scheduling */
    long *counter;
    MPI_Win cwin;
    MPI_Win_allocate(rank == 0 ? sizeof(long) : 0, sizeof(long), MPI_INFO_NULL, MPI_COMM_WORLD,
                     &counter, &cwin);

    const char *name[3] = {"static blocks", "static cyclic", "dynamic counter"};
    for (int mode = 0; mode < 3; mode++) {
        if (rank == 0) *counter = 0;                  /* reset (local store into own window) */
        MPI_Win_lock_all(0, shwin);
        for (int y = rank; y < H; y += size) rows[y] = -1;
        MPI_Win_sync(shwin);
        MPI_Win_unlock_all(shwin);
        MPI_Barrier(MPI_COMM_WORLD);

        double t0 = MPI_Wtime();
        long mywork = 0;
        int myrows = 0;
        MPI_Win_lock_all(0, shwin);                   /* passive epoch for the stores into rows */
        if (mode == 0) {                              /* contiguous blocks of rows */
            int lo = (int)((long)rank * H / size), hi = (int)((long)(rank + 1) * H / size);
            for (int y = lo; y < hi; y++) { rows[y] = mandel_row(y); mywork += rows[y]; myrows++; }
        } else if (mode == 1) {                       /* round robin */
            for (int y = rank; y < H; y += size) { rows[y] = mandel_row(y); mywork += rows[y]; myrows++; }
        } else {                                      /* take the next row from the shared counter */
            MPI_Win_lock_all(0, cwin);
            for (;;) {
                long one = 1, y;
                MPI_Fetch_and_op(&one, &y, MPI_LONG, 0, 0, MPI_SUM, cwin);
                MPI_Win_flush(0, cwin);               /* y is valid only after the flush */
                if (y >= H) break;
                rows[y] = mandel_row((int)y); mywork += rows[y]; myrows++;
            }
            MPI_Win_unlock_all(cwin);
        }
        MPI_Win_sync(shwin);                          /* make my stores visible to the node */
        MPI_Win_unlock_all(shwin);
        double t = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);                  /* everyone's rows are written */
        long info[3] = {mywork, myrows, (long)(t * 1e6)}, all[3 * 64];
        MPI_Gather(info, 3, MPI_LONG, all, 3, MPI_LONG, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            long total = 0, maxw = 0, sumw = 0, tmax = 0, sumt = 0;
            MPI_Win_lock_all(0, shwin);
            MPI_Win_sync(shwin);                      /* see the other processes' stores */
            for (int y = 0; y < H; y++) total += rows[y];
            MPI_Win_unlock_all(shwin);
            for (int r = 0; r < size; r++) {
                if (all[3 * r] > maxw) maxw = all[3 * r];
                sumw += all[3 * r];
                if (all[3 * r + 2] > tmax) tmax = all[3 * r + 2];
                sumt += all[3 * r + 2];
            }
            printf("%-16s total %ld, imbalance work %.2f time %.2f, %.3f s  [rows:",
                   name[mode], total, (double)maxw * size / sumw, (double)tmax * size / sumt, tmax / 1e6);
            for (int r = 0; r < size; r++) printf(" %ld", all[3 * r + 1]);
            printf("]\n");
        }
        MPI_Barrier(MPI_COMM_WORLD);                  /* rank 0 has read rows: safe to reset */
    }
    MPI_Win_free(&cwin);
    MPI_Win_free(&shwin);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L11–L26** The work unit: all 600 points of one image row, returning the total number of iterations. Rows through the set cost up to 600 × 2000 iterations, rows far from it a few thousand: an extreme imbalance between rows.
- **L35–L43** A communicator of the processes on this node. The shared result array needs all processes on one node; otherwise the program stops with a message.
- **L46–L47** A shared-memory window: node rank 0 allocates 400 `long`s, everyone else 0 bytes.
- **L50** Every process asks for rank 0's segment and gets a pointer to it that is valid in its own address space: after this, `rows[y]` is the same memory location in all processes.
- **L53–L56** A second, ordinary window holding one `long` on rank 0: the row counter for dynamic scheduling.
- **L60** Rank 0 resets the counter with a plain store into its own window memory. This is safe because no RMA operation can target it at this moment: the barrier at L111 of the previous version and the barrier at L65 separate it from all `MPI_Fetch_and_op` calls. (In the separate memory model, a strict program would also call `MPI_Win_sync` here.)
- **L61–L65** Mark every row as "not computed" (−1), cyclically shared among the processes, inside a passive epoch, with `MPI_Win_sync` so the stores are visible; then a barrier so that nobody starts computing before all resets are done.
- **L70** One passive epoch around all the stores of this version into the shared array.
- **L71–L73** Static blocks: rows ⌊rP/H⌋… of contiguous rows.
- **L74–L75** Static cyclic: every P-th row, which spreads the expensive middle rows evenly.
- **L77–L85** Dynamic: inside a `lock_all` epoch on the counter window, take tickets with `MPI_Fetch_and_op` (+1, returning the old value) until the ticket is beyond the last row. The flush is needed before `y` is used, because RMA calls only start operations. Every row is taken exactly once, by whichever process asks next, so fast processes automatically take more rows.
- **L87–L88** `MPI_Win_sync` makes this process's stores into the shared array visible, then the epoch ends.
- **L89** The computing time of this process.
- **L91** After this barrier, all processes have finished their stores (each made them visible before reaching the barrier).
- **L92–L93** Gather each process's work, row count and time (in microseconds) on rank 0.
- **L96–L99** Rank 0 reads the whole shared array with plain loads, after `MPI_Win_sync` to see the other processes' stores, and sums it: the total must be the same in all three versions.
- **L100–L107** Imbalance = maximum / mean, for the work (iterations) and for the time; the reported time is the slowest process's.
- **L111** The barrier that the first draft of this program lacked: `MPI_Gather` lets non-root processes return before the root has finished, so without it a fast process could start the next version and reset `rows[]` to −1 while rank 0 was still summing it, and rank 0 printed a quarter of the true total. Shared memory brings back all the race conditions of threads.
- **L113–L115** Free the windows (which also frees their memory) and the communicator.

**Output on the course runner**

```text
static blocks    total 102100521, imbalance work 1.87 time 1.79, 0.162 s  [rows: 100 100 100 100]
static cyclic    total 102100521, imbalance work 1.01 time 1.00, 0.459 s  [rows: 100 100 100 100]
dynamic counter  total 102100521, imbalance work 1.01 time 1.00, 0.156 s  [rows: 132 69 126 73]
```

**Correctness.** All three versions find the same total, 102 100 521 iterations, which is also what one process computes alone: every row was computed exactly once and its result reached rank 0 through the shared array.

**Load balance.** With contiguous blocks, the process that gets the middle of the image does 1.87 times the average work: the expensive rows are concentrated there. The cyclic distribution spreads them out (1.01), because neighbouring rows have similar costs. The dynamic counter also reaches 1.01 without knowing anything about the costs: each process simply takes another row whenever it's free.

**Time.** On a machine with one core per process, the time of the static-block version would be about 1.87 times that of the balanced versions. Here it isn't: the runner's 4 processes share fewer than 4 cores, so processes that finish early give their CPU time to the overloaded one, which partly hides the imbalance. The 0.459 s of the cyclic run is runner noise (another job took the CPU for a moment; rerun it and it changes). The dynamic version's row counts per process (132, 69, 126, 73) show what self-scheduling does on unequal processors: the processes that happened to get more CPU time took more rows, so the **times** stayed balanced (1.00) although the processes were not equally fast. On the dedicated test machine (4 processes, 2 cores), the three versions took 0.146, 0.138 and 0.143 s, with the same imbalance figures; with 2 processes, 0.140, 0.142 and 0.138 s; with 1 process, 0.29 s.

**Cost of the counter.** The dynamic version performs 400 + P `MPI_Fetch_and_op` calls, each a round trip to rank 0 (a few microseconds, or around one microsecond with network atomics): negligible next to rows that take tens to hundreds of microseconds. For much finer work units, take chunks of several rows per fetch (an extension), trading a little balance for fewer remote operations.
:::
