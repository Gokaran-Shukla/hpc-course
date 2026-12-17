---
title: "MPI III: Nonblocking and Persistent Communication"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★★ Core
time: 12 h
summary: Communication that doesn't stop the program. Nonblocking sends and receives (MPI_Isend, MPI_Irecv and the other modes) and request objects; the buffer rules while an operation is pending; completion with MPI_Wait, MPI_Test and their -all, -any and -some forms; statuses and arrays of statuses; MPI_REQUEST_NULL, inactive requests, MPI_Request_free, MPI_Cancel and MPI_Request_get_status; deadlock-free exchange patterns and the halo exchange; overlapping communication with computation, what really makes progress, and asynchronous progress; persistent requests (MPI_Send_init, MPI_Recv_init, MPI_Start, MPI_Startall); MPI-4 partitioned communication; the NBX algorithm for sparse data exchange with MPI_Issend and MPI_Ibarrier; common errors. Project - a 1-D diffusion solver with blocking, nonblocking-overlapped and persistent halo exchanges.
---

The blocking calls of Module 15 do one thing at a time: a process that sends or receives stops until that operation is complete from its point of view. Nonblocking communication separates **starting** an operation from **finishing** it. In between, the program can start more operations (many messages in flight at once, with no deadlock), or compute (overlapping communication with computation). Nonblocking point-to-point is the workhorse of real MPI codes: practically every halo exchange, particle migration and irregular communication pattern in production software uses it.

## 16.1 Starting an operation: MPI_Isend and MPI_Irecv

```c norun
int MPI_Isend(const void *buf, int count, MPI_Datatype type, int dest, int tag,
              MPI_Comm comm, MPI_Request *request);
int MPI_Irecv(void *buf, int count, MPI_Datatype type, int source, int tag,
              MPI_Comm comm, MPI_Request *request);
```

The arguments are those of `MPI_Send` and `MPI_Recv`, except that the receive has no status (it comes at completion) and both return a **request**: an opaque handle to the pending operation. The call returns **immediately** (it is local), whether or not anything has been transferred. The operation is complete only when a completion call (`MPI_Wait`, `MPI_Test` and their variants) says so.

The other send modes have nonblocking forms too: `MPI_Issend` (completes when the matching receive has started), `MPI_Ibsend` (buffered) and `MPI_Irsend` (ready). Matching rules are exactly as before: a nonblocking send can be received by a blocking receive and vice versa, and the non-overtaking order is the order in which the operations were **started**.

**The buffer rules.** While an operation is pending:

- **Send buffer**: don't **modify** it. The message might be sent from it at any time until completion; modifying it means the receiver may get the old values, the new values or a mix. (Reading it is allowed since MPI-3.)
- **Receive buffer**: don't **read or modify** it. Its contents are undefined until completion, even if the data has in fact arrived.
- The buffer must stay **allocated** (and in scope: a local array in a function that returns before completion is a classic bug).

```c norun
MPI_Request r;
double x[1000];
MPI_Isend(x, 1000, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD, &r);
x[0] = 42.0;                      /* WRONG: the message may or may not contain 42 */
MPI_Wait(&r, MPI_STATUS_IGNORE);
x[0] = 42.0;                      /* fine: the send is complete */
```

:::quiz multi
`MPI_Irecv(buf, n, MPI_INT, 0, 5, comm, &req)` has returned. Which statements are true?
- [x] The call returned without waiting for a message
- [ ] `buf` now holds the message if it had already arrived
- [x] Reading `buf` before the request completes is erroneous
- [x] The request must eventually be completed (or freed)
- [ ] The receive can only match a message sent with `MPI_Isend`
> Nonblocking calls are local. The receive buffer is undefined until completion, and any send mode matches any receive.
:::

## 16.2 Completing operations

**One request.**

- `MPI_Wait(&req, &status)` blocks until the operation is complete, fills the status (for a receive: source, tag, count) and sets `req` to `MPI_REQUEST_NULL`.
- `MPI_Test(&req, &flag, &status)` checks without blocking: if complete, `flag` is true and it behaves like `MPI_Wait`; otherwise `flag` is false and nothing changes.

**Many requests.** With an array of requests:

| Call | Completes | Returns |
|---|---|---|
| `MPI_Waitall(n, reqs, statuses)` | **all** of them (blocks) | an array of n statuses |
| `MPI_Testall(n, reqs, &flag, statuses)` | all of them, if all are complete; otherwise none | flag |
| `MPI_Waitany(n, reqs, &index, &status)` | **one** (blocks until at least one is complete) | its index |
| `MPI_Testany(n, reqs, &index, &flag, &status)` | one, if any is complete | flag, index |
| `MPI_Waitsome(n, reqs, &outcount, indices, statuses)` | **all that are complete now** (blocks until at least one) | how many, which |
| `MPI_Testsome(n, reqs, &outcount, indices, statuses)` | all that are complete now (possibly none) | how many, which |

`MPI_STATUS_IGNORE` and `MPI_STATUSES_IGNORE` skip the statuses. Completed requests in the array are set to `MPI_REQUEST_NULL`, and **null requests are ignored** by all these calls, so the same array can be passed again; when all are null, `MPI_Waitany` returns `index = MPI_UNDEFINED`.

`MPI_Waitany` and `MPI_Waitsome` let a program **process data in the order it arrives**, which is the order that minimises waiting when partners are uneven:

```c
// mpirun -np 4
#include <stdio.h>
#include <unistd.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        usleep(30000 * (size - rank));                          /* rank 3 finishes first, rank 1 last */
        double result = 100.0 * rank;
        MPI_Send(&result, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    } else {
        double res[16];
        MPI_Request req[16];
        for (int r = 1; r < size; r++)                         /* post all receives at once */
            MPI_Irecv(&res[r], 1, MPI_DOUBLE, r, 0, MPI_COMM_WORLD, &req[r - 1]);
        for (int k = 0; k < size - 1; k++) {
            int idx;
            MPI_Status st;
            MPI_Waitany(size - 1, req, &idx, &st);              /* whichever finishes next */
            printf("result %g from rank %d (request %d)\n", res[idx + 1], st.MPI_SOURCE, idx);
        }
    }
    MPI_Finalize();
    return 0;
}
```

:::quiz single
After `MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE)` returns, what are the values in `reqs`?
- [ ] Unchanged: the same handles can be waited on again
- [x] All `MPI_REQUEST_NULL`
- [ ] Undefined
- [ ] The handles of four new requests
> Completion of a nonblocking (non-persistent) request deallocates it and sets the handle to MPI_REQUEST_NULL; waiting on null requests returns at once.
:::

:::quiz multi
A master has posted 100 receives and wants to handle results as soon as they arrive, possibly several at a time. Which calls fit?
- [x] `MPI_Waitany` in a loop
- [x] `MPI_Waitsome` in a loop
- [ ] `MPI_Waitall` once
- [x] `MPI_Testsome` in a loop that also does other work
> Waitall gives everything only at the end. Waitsome/Testsome are often the most efficient, because they return everything that's ready in one call.
:::

:::exercise Who finished first?
On rank 0, `first_to_finish()` posts one receive from every other rank (each sends one `int`, its rank, with tag 0) and returns the rank whose message arrived **first**. Before returning, it must complete all the other receives too, so that no request is left pending. The starter waits for the requests in rank order. Fix it.
```c starter
#include <mpi.h>
int first_to_finish(void) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int val[64];
    MPI_Request req[64];
    for (int r = 1; r < size; r++)
        MPI_Irecv(&val[r], 1, MPI_INT, r, 0, MPI_COMM_WORLD, &req[r - 1]);
    MPI_Wait(&req[0], MPI_STATUS_IGNORE);
    int first = val[1];
    MPI_Waitall(size - 1, req, MPI_STATUSES_IGNORE);
    return first;
}
```
```c solution
#include <mpi.h>
int first_to_finish(void) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int val[64];
    MPI_Request req[64];
    for (int r = 1; r < size; r++)
        MPI_Irecv(&val[r], 1, MPI_INT, r, 0, MPI_COMM_WORLD, &req[r - 1]);
    int idx;
    MPI_Waitany(size - 1, req, &idx, MPI_STATUS_IGNORE);   /* the earliest arrival */
    int first = val[idx + 1];                              /* request idx belongs to rank idx + 1 */
    MPI_Waitall(size - 1, req, MPI_STATUSES_IGNORE);       /* the rest; req[idx] is already NULL */
    return first;
}
```
```c tests
// mpirun -np 4
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    if (rank == 0) {
        CHECK_INT(first_to_finish(), size - 1);
    } else {
        usleep(60000 * (size - rank));                 /* the highest rank sends first */
        MPI_Send(&rank, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L7–L8** All receives are posted before any waiting, one request per source; request `r − 1` belongs to rank `r`.
- **L9–L10** `MPI_Waitany` blocks until **some** request completes and returns its index. The starter's `MPI_Wait(&req[0])` waited specifically for rank 1, which in the test sends last, so it returned 1 instead of 3.
- **L11** The value is the rank, but even if the message carried other data, the index identifies the sender (so would `status.MPI_SOURCE`).
- **L12** Complete the remaining two receives. The request that `MPI_Waitany` completed is now `MPI_REQUEST_NULL`, and `MPI_Waitall` ignores null requests, so passing the whole array is correct. Returning without this would leave receives pending into `val`, a local array that is about to go out of scope: the incoming messages would then be written into dead stack memory.
:::

## 16.3 Request housekeeping

**`MPI_REQUEST_NULL` and inactive requests.** A null request is a valid argument to every completion call (it completes immediately with an empty status). Initialising request arrays to `MPI_REQUEST_NULL` lets you wait on "all requests that exist" without bookkeeping.

**`MPI_Request_free(&req)`** marks a request for deallocation **without waiting**; the operation still completes in the background, but you can no longer find out when. For a receive it's almost always a mistake (you don't know when the buffer is valid). For a send, it's legal but risky: you only know the buffer may be reused if you learn it some other way (e.g. a reply message). Its main legitimate use is with persistent requests (section 16.6).

**`MPI_Cancel(&req)`** asks MPI to cancel a pending operation; you must still complete the request with `MPI_Wait`/`MPI_Test`, and then `MPI_Test_cancelled(&status, &flag)` says whether it was really cancelled (the operation either completed normally or was cancelled, never half). Cancelling **receives** is supported and useful (e.g. a pre-posted receive for a message that will never come, at shutdown). Cancelling **sends** is deprecated since MPI-4 and should not be used.

**`MPI_Request_get_status(req, &flag, &status)`** is like `MPI_Test` but doesn't free the request; useful when a library wants to look without taking ownership.

**Leaks and checks.** Every request must be completed or freed before `MPI_Finalize`. Pending requests at finalisation are an error that many implementations report only as a hang or a warning; MPI correctness tools (MUST, Module 24) detect them.

:::quiz single
A program posts a receive for a "stop" message that may never be sent. At the end of the run, what is the correct way to clean up?
- [ ] Call `MPI_Request_free` on it
- [x] `MPI_Cancel` it, then `MPI_Wait` on it (and optionally check `MPI_Test_cancelled`)
- [ ] Just call `MPI_Finalize`; MPI cleans up pending receives
- [ ] Send the message to yourself from the same process
> A cancelled request must still be completed. Freeing a pending receive leaves it able to match a message later; finalising with it pending is erroneous. (Sending yourself the message also works, but is a workaround.)
:::

## 16.4 Deadlock-free exchanges and the halo pattern

Posting all receives before blocking anywhere eliminates the waits-for cycles of Module 15: no process can wait for a receive that hasn't been posted, because all receives are posted first. The standard pattern for exchanging with several neighbours:

```c norun
MPI_Request req[2 * MAXNB];
int nr = 0;
for (int k = 0; k < nnb; k++)                                  /* 1. post all receives      */
    MPI_Irecv(recvbuf[k], cnt[k], MPI_DOUBLE, nb[k], TAG, comm, &req[nr++]);
for (int k = 0; k < nnb; k++)                                  /* 2. start all sends        */
    MPI_Isend(sendbuf[k], cnt[k], MPI_DOUBLE, nb[k], TAG, comm, &req[nr++]);
MPI_Waitall(nr, req, MPI_STATUSES_IGNORE);                     /* 3. wait for everything    */
```

Why receives first, even though `MPI_Isend` doesn't block either? Because a receive posted **before** the message arrives lets the data go straight into the user buffer (an expected message), avoiding the copy through the unexpected-message queue (Module 15.3), and lets rendezvous transfers start as soon as the sender is ready.

Each send needs its **own** buffer while pending: if a process sends different slices of an array to different neighbours, the slices must not be modified until completion, and if it packs data into a temporary buffer, that buffer must live until the wait.

In a 1-D decomposition the neighbours are `rank ± 1` (or `MPI_PROC_NULL` at the ends); in 2-D and 3-D there are 4/6 face neighbours (and 8/26 with edges and corners), and the same three steps apply. Module 18 shows how derived datatypes send non-contiguous faces without packing, Module 19 how Cartesian topologies compute the neighbours, and Module 26 the full multi-dimensional stencil.

:::exercise Post the receive first
`ring_shift_nb(out, in, n)` sends `n` doubles to the next rank in a ring and receives `n` doubles from the previous one, using a nonblocking receive. The starter starts the receive too late and deadlocks for large `n`. Fix it by reordering, keeping the blocking `MPI_Send`.
```c starter
#include <mpi.h>
void ring_shift_nb(const double *out, double *in, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    MPI_Request r;
    MPI_Send(out, n, MPI_DOUBLE, next, 0, MPI_COMM_WORLD);
    MPI_Irecv(in, n, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &r);
    MPI_Wait(&r, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void ring_shift_nb(const double *out, double *in, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    MPI_Request r;
    MPI_Irecv(in, n, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &r);   /* posted before anyone blocks */
    MPI_Send(out, n, MPI_DOUBLE, next, 0, MPI_COMM_WORLD);       /* meets next's posted receive */
    MPI_Wait(&r, MPI_STATUS_IGNORE);                             /* now `in` is valid           */
}
```
```c tests
// mpirun -np 4
#include <stdlib.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    const int n = 50000;
    double *out = malloc(n * sizeof(double)), *in = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) { out[i] = rank * 10.0 + i % 3; in[i] = -1; }
    ring_shift_nb(out, in, n);
    int prev = (rank - 1 + size) % size;
    CHECK_DBL(in[0], prev * 10.0, 0);
    CHECK_DBL(in[n - 1], prev * 10.0 + (n - 1) % 3, 0);
    free(out); free(in);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L8** The receive is **posted** first. It returns immediately, so every rank reaches its send having already posted the receive its predecessor's send needs.
- **L9** The blocking send can now complete: its matching receive (posted by `next` in its own L8) exists, so the rendezvous goes ahead. In the starter, each rank was stuck in `MPI_Send` before posting its receive: the same cycle as in Module 15, with 400 kB messages.
- **L10** Only after `MPI_Wait` may `in` be read. Using `MPI_Isend` for the send and `MPI_Waitall` for both would be equally correct.
:::

## 16.5 Overlapping communication and computation

The second reason for nonblocking calls is **overlap**: start the communication, do work that doesn't need its result, then complete it. For a stencil code:

1. post the halo receives and sends;
2. update the **interior** points (which don't need halo data);
3. wait for the halo exchange;
4. update the **boundary** points.

If the interior update takes longer than the communication, the communication time is (ideally) hidden completely: the step costs max(T_comp, T_comm) instead of T_comp + T_comm.

**Does the data really move while you compute?** Only if something drives the transfer. MPI guarantees that the operations **eventually** complete if you keep calling MPI (the progress rule), but not that they advance while your code is computing. In practice:

- **Eager messages** are usually sent completely inside `MPI_Isend` (the data is pushed out at once), so they do overlap.
- **Rendezvous messages** need the handshake: the receiver's "clear to send" must be noticed and answered by the sender. With RDMA-capable networks and good implementations, much of this happens in hardware once started. Otherwise, the handshake waits until the sender's next MPI call: if that's the `MPI_Waitall` after the computation, there was **no overlap** at all.

Ways to get real progress:

- **Call `MPI_Test` (or `MPI_Testall`) occasionally during the computation**, e.g. every few hundred iterations of the interior loop. Cheap, portable, but it pollutes the compute loop.
- **Asynchronous progress threads** in the MPI library: e.g. MPICH's `MPIR_CVAR_ASYNC_PROGRESS=1` (with `MPI_THREAD_MULTIPLE`), Intel MPI's `I_MPI_ASYNC_PROGRESS=1`, and progress threads in some Open MPI transports. They cost a core or contention, so measure.
- **A dedicated communication thread** in your own code (with `MPI_THREAD_FUNNELED`/`SERIALIZED`, Module 23), or an OpenMP task that drives MPI.
- **Hardware offload** (e.g. networks with tag-matching offload) makes progress without the CPU.

**Measuring overlap.** Time three things: communication alone, computation alone, and both together with overlap; the overlap fraction is (T_comp + T_comm − T_both) / min(T_comp, T_comm). The project does a simple version.

```c perf
// mpirun -np 2
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int n = 1 << 20;                                     /* 8 MB: rendezvous */
    double *buf = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) buf[i] = rank;
    MPI_Request req;
    if (rank == 0) MPI_Isend(buf, n, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD, &req);
    else           MPI_Irecv(buf, n, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, &req);
    long work = 0;
    int done = 0, polls = 0;
    while (!done) {                                            /* compute, poll now and then */
        for (int k = 0; k < 100000; k++) work += k % 7;
        MPI_Test(&req, &done, MPI_STATUS_IGNORE);
        polls++;
    }
    printf("rank %d: transfer complete after %d polls (work %ld), buf[0] = %g\n",
           rank, polls, work, buf[0]);
    free(buf);
    MPI_Finalize();
    return 0;
}
```

Each `MPI_Test` both checks and **advances** the transfer; the number of polls it takes varies from run to run.

:::quiz single
A code posts `MPI_Irecv`/`MPI_Isend` for 10 MB halos, computes the interior for 50 ms without calling MPI, then calls `MPI_Waitall`, which takes another 8 ms. What is the most likely explanation?
- [ ] The network is slower than expected
- [x] The rendezvous handshake could not proceed during the computation, so the transfer only happened inside `MPI_Waitall`
- [ ] `MPI_Waitall` is slower than `MPI_Wait`
- [ ] The interior computation overwrote the send buffer
> Large messages need the protocol to advance; without MPI calls (or async progress / RDMA offload) nothing happened during the 50 ms. Calling MPI_Testall periodically, or enabling asynchronous progress, would hide the 8 ms.
:::

:::quiz multi
Which statements about overlap are correct?
- [x] With perfect overlap, a step costs max(T_comp, T_comm) instead of their sum
- [x] Only work that doesn't depend on the incoming data can overlap with receiving it
- [ ] Nonblocking calls guarantee that data moves while the program computes
- [x] Calling `MPI_Test` periodically during computation can help the transfer progress
- [ ] Overlap reduces the amount of data that must be sent
> Nonblocking calls make overlap possible, not automatic. The bytes sent are the same.
:::

:::exercise Wait before you read
`neighbour_sum(mine)` sends `mine` to both neighbours in a non-periodic chain (`MPI_PROC_NULL` beyond the ends) and returns the sum of the values received from the left and right neighbours (a missing neighbour contributes 0). It uses nonblocking calls. The starter returns wrong sums on some ranks. Fix it.
```c starter
#include <mpi.h>
double neighbour_sum(double mine) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int left = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int right = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    double from_left = 0, from_right = 0;
    MPI_Request r[4];
    MPI_Irecv(&from_left, 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &r[0]);
    MPI_Irecv(&from_right, 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &r[1]);
    MPI_Isend(&mine, 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &r[2]);
    MPI_Isend(&mine, 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &r[3]);
    double s = from_left + from_right;
    MPI_Waitall(4, r, MPI_STATUSES_IGNORE);
    return s;
}
```
```c solution
#include <mpi.h>
double neighbour_sum(double mine) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int left = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int right = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    double from_left = 0, from_right = 0;                 /* stay 0 for a missing neighbour */
    MPI_Request r[4];
    MPI_Irecv(&from_left, 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &r[0]);
    MPI_Irecv(&from_right, 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &r[1]);
    MPI_Isend(&mine, 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &r[2]);   /* one buffer, two sends: */
    MPI_Isend(&mine, 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &r[3]);  /* allowed, both only read */
    MPI_Waitall(4, r, MPI_STATUSES_IGNORE);               /* the receive buffers are now valid */
    return from_left + from_right;
}
```
```c tests
// mpirun -np 4
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    usleep(50000 * rank);                              /* higher ranks arrive later */
    double s = neighbour_sum(10.0 * (rank + 1));       /* values 10, 20, 30, 40 */
    double expect = (rank > 0 ? 10.0 * rank : 0) + (rank < size - 1 ? 10.0 * (rank + 2) : 0);
    CHECK_DBL(s, expect, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6–L7** Neighbours in a chain; at the ends `MPI_PROC_NULL`, so the corresponding receive completes at once and leaves its variable at 0.
- **L10–L13** Two receives and two sends, all started without waiting. Both sends read the same variable `mine`: several pending sends may share a buffer, because none of them modifies it.
- **L14** Only after `MPI_Waitall` do `from_left` and `from_right` hold the received values. The starter added them **before** the wait. In the test, rank 0 starts 50 ms before rank 1 has sent anything, so its `from_right` was still 0 when it was read, and it returned 0 instead of 20; in general, reading a pending receive buffer gives the old value, the new one or, for larger messages, a mixture, depending on timing.
- **L15** The sum of the completed receives. Note that `mine`, a function parameter, is also a send buffer: returning before the sends complete would leave them reading a dead stack variable, which `MPI_Waitall` prevents.
:::

## 16.6 Persistent requests

A time-stepping code sends the same messages, with the same buffers, partners, tags and sizes, every step. **Persistent requests** let it set up such an operation **once** and restart it every step, saving the argument checking and setup inside the MPI library (and, in some implementations and networks, enabling optimisations such as pre-registered memory and pre-matched transfers).

```c norun
MPI_Request req[4];
MPI_Recv_init(left_ghost,  n, MPI_DOUBLE, left,  TAG, comm, &req[0]);   /* create: nothing starts */
MPI_Recv_init(right_ghost, n, MPI_DOUBLE, right, TAG, comm, &req[1]);
MPI_Send_init(left_edge,   n, MPI_DOUBLE, left,  TAG, comm, &req[2]);
MPI_Send_init(right_edge,  n, MPI_DOUBLE, right, TAG, comm, &req[3]);
for (int step = 0; step < nsteps; step++) {
    MPI_Startall(4, req);                        /* start all four (MPI_Start for one) */
    /* ... interior work ... */
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);    /* complete: requests become INACTIVE, not NULL */
    /* ... boundary work, update the edge buffers' contents ... */
}
for (int k = 0; k < 4; k++) MPI_Request_free(&req[k]);   /* destroy when done */
```

The rules:

- The **buffer address**, count, type, partner, tag and communicator are fixed at creation; the **contents** of the buffer are read when the send is **started**. So update the data in place, but don't switch to a different array (in a code that swaps two arrays every step, create one set of requests per array; the project does this).
- After completion, a persistent request is **inactive**, not null: waiting on an inactive request returns immediately with an empty status. Every step must call `MPI_Start`/`MPI_Startall` again; forgetting it is a silent bug (the "communication" does nothing and the old data stays).
- Free persistent requests with `MPI_Request_free` when they are inactive.
- Persistent operations match ordinary ones: a persistent send can be received by `MPI_Recv`, and so on. Synchronous, buffered and ready variants exist (`MPI_Ssend_init`, `MPI_Bsend_init`, `MPI_Rsend_init`). MPI-4 adds **persistent collectives** (`MPI_Allreduce_init` and others, Module 17).

:::quiz single
A code creates its persistent requests before the time loop, and calls `MPI_Waitall` on them every step, but calls `MPI_Startall` only once, before the loop. What happens?
- [ ] An error is raised at the second `MPI_Waitall`
- [x] Only the first step communicates; later `MPI_Waitall` calls return immediately and the ghost values never change again
- [ ] Every step communicates, because persistent requests restart automatically
- [ ] The program deadlocks
> Completed persistent requests are inactive; waiting on an inactive request returns at once. The bug is silent: wrong results, no error.
:::

:::exercise Restart persistent requests every iteration
`ring_accumulate(mine, iters)` passes a value around the ring `iters` times: in each iteration every rank sends its current value `out` to the next rank, receives the previous rank's value into `in`, adds `in` to an accumulator and passes it on next time (`out = in`). It uses persistent requests. With 4 ranks and `iters = 3`, each rank should end with the sum of the **other three** ranks' values. The starter's result is wrong. Fix it.
```c starter
#include <mpi.h>
double ring_accumulate(double mine, int iters) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    double out = mine, in = 0, acc = 0;
    MPI_Request r[2];
    MPI_Recv_init(&in, 1, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &r[0]);
    MPI_Send_init(&out, 1, MPI_DOUBLE, next, 0, MPI_COMM_WORLD, &r[1]);
    MPI_Startall(2, r);
    for (int k = 0; k < iters; k++) {
        MPI_Waitall(2, r, MPI_STATUSES_IGNORE);
        acc += in;
        out = in;
    }
    MPI_Request_free(&r[0]);
    MPI_Request_free(&r[1]);
    return acc;
}
```
```c solution
#include <mpi.h>
double ring_accumulate(double mine, int iters) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    double out = mine, in = 0, acc = 0;
    MPI_Request r[2];
    MPI_Recv_init(&in, 1, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &r[0]);   /* set up once */
    MPI_Send_init(&out, 1, MPI_DOUBLE, next, 0, MPI_COMM_WORLD, &r[1]);
    for (int k = 0; k < iters; k++) {
        MPI_Startall(2, r);                           /* restart both every iteration */
        MPI_Waitall(2, r, MPI_STATUSES_IGNORE);       /* now inactive again           */
        acc += in;
        out = in;                                     /* safe: the send has completed */
    }
    MPI_Request_free(&r[0]);
    MPI_Request_free(&r[1]);
    return acc;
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
    double mine = 1 << rank;                           /* 1, 2, 4, 8: every subset sum is unique */
    double total = (1 << size) - 1;
    CHECK_DBL(ring_accumulate(mine, size - 1), total - mine, 0);
    CHECK_DBL(ring_accumulate(mine, 1), 1 << ((rank - 1 + size) % size), 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L9–L10** The two persistent requests are created once. The send request is bound to the **address** of `out`, so the value sent is whatever `out` holds when the request is started.
- **L11–L12** `MPI_Startall` must be called in **every** iteration. In the starter it was called once: the first `MPI_Waitall` completed the first exchange, and in the next iterations the requests were inactive, so `MPI_Waitall` returned at once and `in` kept the first received value. The result was 3 × (the predecessor's value) instead of the sum of the three others.
- **L13** After this, both requests are inactive and both buffers may be used.
- **L14–L15** Accumulate, and pass the received value on in the next iteration. Writing `out` is allowed because the send has completed; doing it while the send is active would break the send-buffer rule of section 16.1.
- **L17–L18** Persistent requests must be freed explicitly (completion doesn't free them).
:::

## 16.7 Partitioned communication (MPI-4)

When many threads (or GPU kernels) each produce part of one outgoing message, the traditional choice is between one message per thread (many small messages) and a synchronisation of all threads followed by one message. MPI-4's **partitioned communication** lets each part be marked ready individually while the transfer is set up as one persistent operation:

```c norun
MPI_Psend_init(buf, partitions, count_per_partition, MPI_DOUBLE, dest, tag, comm, MPI_INFO_NULL, &req);
MPI_Precv_init(buf, partitions, count_per_partition, MPI_DOUBLE, src,  tag, comm, MPI_INFO_NULL, &req);
MPI_Start(&req);
#pragma omp parallel for
for (int p = 0; p < partitions; p++) {
    fill_part(buf, p);
    MPI_Pready(p, req);                 /* sender: partition p may be transferred now */
}
MPI_Wait(&req, MPI_STATUS_IGNORE);
/* receiver side: MPI_Parrived(req, p, &flag) tells whether partition p has arrived */
```

The implementation may send each partition as soon as it's ready, or aggregate them. It's mainly aimed at hybrid MPI + threads and GPU codes (Module 23); support and performance vary between implementations.

## 16.8 Sparse data exchange: the NBX algorithm

A common irregular problem: each process has data for **some** other processes (for example particles that moved into other subdomains), but **receivers don't know who will send to them**. Two classic solutions:

- **Counts first**: an `MPI_Alltoall` of message counts (Module 17), so everyone knows what to expect, then the exchange. Simple, but the all-to-all costs O(P) per process even if each process has only a few partners.
- **NBX** (Hoefler, Siebert and Lumsdaine, 2010): each process sends its messages with **synchronous** nonblocking sends (`MPI_Issend`) and then loops: probe for incoming messages and receive them; once all its own sends have **completed** (which, for synchronous sends, means they've been matched by receives), it starts a **nonblocking barrier** (`MPI_Ibarrier`); when the barrier completes, every process has passed that point, so every message in the system has been received, and the exchange is finished. Cost: roughly O(log P) plus the actual messages.

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    /* a sparse pattern: rank r sends to (r*r + 1) % size and to (3*r + 2) % size, if not itself */
    int dests[2] = {(rank * rank + 1) % size, (3 * rank + 2) % size}, nsend = 0;
    MPI_Request sreq[2];
    int payload = 100 + rank;
    for (int k = 0; k < 2; k++)
        if (dests[k] != rank && (k == 0 || dests[1] != dests[0]))
            MPI_Issend(&payload, 1, MPI_INT, dests[k], 7, MPI_COMM_WORLD, &sreq[nsend++]);

    MPI_Request barrier = MPI_REQUEST_NULL;
    int barrier_started = 0, done = 0, got = 0, from[16];
    while (!done) {
        int flag;
        MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, 7, MPI_COMM_WORLD, &flag, &st);    /* anything for me? */
        if (flag) {
            int v;
            MPI_Recv(&v, 1, MPI_INT, st.MPI_SOURCE, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            from[got++] = v - 100;
        }
        if (!barrier_started) {
            int sent;
            MPI_Testall(nsend, sreq, &sent, MPI_STATUSES_IGNORE);   /* all my sends matched? */
            if (sent) { MPI_Ibarrier(MPI_COMM_WORLD, &barrier); barrier_started = 1; }
        } else {
            MPI_Test(&barrier, &done, MPI_STATUS_IGNORE);          /* everyone done sending? */
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);                                    /* only to tidy the output */
    for (int r = 0; r < size; r++) {
        if (r == rank) {
            printf("rank %d received from:", rank);
            for (int k = 0; k < got; k++) printf(" %d", from[k]);
            printf("\n");
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}
```

Why synchronous sends? With `MPI_Isend`, a send could complete (buffered eagerly) before the receiver has even seen it; the sender would join the barrier, the barrier could complete, and the receiver would stop looking while a message is still unreceived. `MPI_Issend` completes only when the receive has started, so "all my sends complete" really means "all my messages are being received". (The output lines may not appear in rank order on every system, despite the barriers: output from different processes is forwarded separately, Module 14.)

:::quiz single
In NBX, why must the sends be **synchronous** (`MPI_Issend`)?
- [ ] Because `MPI_Isend` cannot be used together with `MPI_Ibarrier`
- [x] So that a completed send proves the message has been matched by a receive; otherwise the barrier could finish while messages are still unreceived
- [ ] For performance: synchronous sends are faster
- [ ] Because the messages are small
> Termination detection relies on "all my sends are complete" implying "all my messages have been received (matched)".
:::

## 16.9 Common errors with nonblocking communication

| Error | Symptom | Fix |
|---|---|---|
| modifying a send buffer before completion | receiver sometimes gets new or mixed data (often only for large messages) | wait first, or use separate buffers |
| reading a receive buffer before completion | old values, intermittently | wait first |
| buffer goes out of scope (local array, freed memory) | corrupted stack or heap, crashes far away | keep buffers alive until completion |
| never completing or freeing a request | resource leak, hang in `MPI_Finalize`, eventually failure | every request ends in a wait/test or `MPI_Request_free` |
| reusing a request variable for a new operation before completing the old one | the first operation is lost (can never be completed) | one request variable per pending operation |
| waiting on an uninitialised request | crash or undefined behaviour | initialise unused entries to `MPI_REQUEST_NULL` |
| forgetting `MPI_Start` on persistent requests | silent stale data | start every iteration |
| assuming overlap happens by itself | no speedup from nonblocking calls | progress (tests, async progress), measure |
| `MPI_Request_free` on a pending receive | buffer filled at an unknown time | wait for receives |

Compiler optimisation adds one more, mainly in Fortran: because the compiler doesn't know that MPI can write to a buffer after `MPI_Irecv` returns, it may keep buffer values in registers across the wait. In C this doesn't happen for buffers whose address has been passed to MPI, since the compiler must assume the opaque `MPI_Wait` call may access them; in Fortran, use the `ASYNCHRONOUS` attribute and `MPI_F_SYNC_REG`.

## Review quiz

:::quiz single
What does `MPI_Isend` guarantee when it returns?
- [ ] The data has been copied out of the send buffer
- [ ] The receiver has posted the matching receive
- [x] Only that the send has been started; nothing about the data's progress
- [ ] The message has arrived
> Nonblocking calls are local and return at once. Completion calls tell you more.
:::

:::quiz multi
Which statements about `MPI_Waitany` are true?
- [x] It blocks until at least one of the requests is complete
- [x] It completes exactly one request and returns its index
- [x] Null requests in the array are ignored
- [ ] It returns the requests in the order they were started
- [x] If all requests are null, it returns immediately with index `MPI_UNDEFINED`
> Waitany is the tool for "process whichever is ready first".
:::

:::quiz single
Two requests are in an array; `MPI_Testall` returns `flag = false`. What is the state of the two operations?
- [ ] Both are still pending
- [ ] Any that had completed have been completed and set to `MPI_REQUEST_NULL`
- [x] Possibly one of them has finished internally, but neither request has been completed or modified by the call
- [ ] Both have been cancelled
> Testall completes all or nothing; with flag false, the requests are unchanged (a later Testall/Waitall will complete them).
:::

:::quiz multi
A halo exchange posts `MPI_Irecv` and `MPI_Isend` to both neighbours and then calls `MPI_Waitall`. Which statements are true?
- [x] It cannot deadlock however large the messages are
- [x] The order of the four calls before the wait doesn't affect correctness
- [x] Posting the receives first can avoid copies through the unexpected-message queue
- [ ] The sends can use the same buffer as the receives
> Nothing blocks before Waitall, so there is no cycle. Send and receive buffers of pending operations must not overlap.
:::

:::quiz single
Which is the difference between a completed persistent request and a completed ordinary request?
- [ ] There is none
- [x] The persistent request becomes inactive and can be restarted with `MPI_Start`; the ordinary one becomes `MPI_REQUEST_NULL`
- [ ] The persistent request is freed automatically
- [ ] The ordinary request can be restarted with `MPI_Start`
> Persistent requests survive completion and must be freed with MPI_Request_free.
:::

:::quiz multi
What may a program do with the buffer of a pending `MPI_Isend`?
- [x] Read it (MPI-3 and later)
- [ ] Write new data into it for the next message
- [ ] Free it, as long as it waits before `MPI_Finalize`
- [x] Pass it as the send buffer of another pending send
> Reading is allowed since MPI-3, including sending the same buffer twice. Modifying or freeing it is not.
:::

:::quiz single
A stencil step has T_comp = 4 ms of interior work, 0.5 ms of boundary work and T_comm = 1 ms of halo exchange. With perfect overlap of the exchange and the interior work, the step takes about:
- [ ] 5.5 ms
- [x] 4.5 ms
- [ ] 4 ms
- [ ] 1.5 ms
> The exchange (1 ms) hides behind the interior work (4 ms); the boundary work (0.5 ms) needs the halos and comes after. Without overlap: 5.5 ms.
:::

:::quiz single
Why can `MPI_Isend` followed by long computation and then `MPI_Wait` show no overlap for a large message?
- [ ] `MPI_Isend` always sends the whole message before returning
- [x] Without progress (MPI calls, async progress threads or offload), the rendezvous handshake isn't answered until `MPI_Wait`
- [ ] The computation used too much memory bandwidth
- [ ] Large messages are always sent with `MPI_Ssend`
> Progress, not the API, decides whether the transfer runs during the computation.
:::

:::quiz multi
Which are valid uses of `MPI_Cancel` in current MPI?
- [x] Cancelling a pre-posted receive that won't be matched, at shutdown
- [ ] Cancelling a send that has been delivered, to recall the message
- [x] Following the cancel with `MPI_Wait` and checking `MPI_Test_cancelled`
- [ ] Skipping the completion call after cancelling
> Cancelling sends is deprecated in MPI-4; a cancelled request must still be completed.
:::

:::quiz single
In the NBX algorithm, when does a process start its nonblocking barrier?
- [ ] At the beginning, before sending
- [x] When all its own synchronous sends have completed
- [ ] When it has received at least one message
- [ ] When its probe finds no message
> Completion of all Issends means all its messages have been matched; the barrier then detects when this is true everywhere.
:::

## Challenge questions

1. **Why receives first?** In a halo exchange with `MPI_Isend` and `MPI_Irecv` followed by `MPI_Waitall`, the order of posting can't cause a deadlock. Give two reasons why posting the receives first can still be faster.

:::answer Answer
(1) **Expected versus unexpected messages**: if the receive is posted when the data arrives, an eager message is written straight into the user buffer; if not, it lands in the unexpected-message buffer and must be copied again later (and searched for in the unexpected queue). (2) **Earlier rendezvous**: for large messages, the receiver can reply "clear to send" as soon as the sender's request arrives only if the receive is posted; with RDMA, the transfer may then start immediately, even before the receiver's next MPI call. A third, minor reason: matching a message against a short list of posted receives is cheaper than queuing it and searching later. In general: post receives as early as possible, sends when the data is ready.
:::

2. **Overlap budget.** A 3-D stencil code runs on 64³ points per process. Each step does 30 flops per point at 5 Gflop/s per core and exchanges six faces of 64² doubles each, with α = 2 µs and β = 10 GB/s, using nonblocking calls. Estimate T_comp and T_comm, the gain from perfect overlap, and what happens if each process has 32³ points instead.

:::answer Answer
64³ = 262 144 points × 30 flops / 5·10⁹ flop/s ≈ 1.57 ms. Each face is 64² × 8 B = 32 KiB; six faces: 6 × (2 µs + 32 768 B / 10 GB/s) ≈ 6 × (2 + 3.3) µs ≈ 32 µs if they go one after another (less if they proceed in parallel). So T_comm is about 2 % of T_comp: perfect overlap saves at most 2 %, hardly worth complicating the code. With 32³ points (strong scaling to 8× more processes): T_comp ≈ 0.197 ms, faces of 8 KiB: 6 × (2 + 0.8) µs ≈ 17 µs, now about 9 %: overlap starts to matter, and it matters more the further you strong-scale, because computation falls with the volume (n³) and communication only with the surface (n²), while the latency term doesn't fall at all. That is the general rule: overlap pays when you scale out to small subdomains.
:::

3. **The NBX barrier.** In NBX, a process that has started its `MPI_Ibarrier` keeps probing and receiving until the barrier completes. Why must it keep receiving, and what goes wrong if it stops receiving as soon as it starts the barrier?

:::answer Answer
Starting the barrier only means **this** process's messages have all been matched; other processes may still be sending to it. Their `MPI_Issend`s complete only when this process receives them, and they can't start their own barrier calls until then. If this process stopped receiving, those senders would never complete their sends, never join the barrier, and the barrier would never complete: a deadlock. By continuing to probe and receive until the barrier completes, it guarantees that every message sent to it is received, and the barrier completes exactly when all processes have all their sends matched, which is when no message remains anywhere.
:::

## Plan your project: a 1-D diffusion solver with three halo exchanges

Solve the 1-D diffusion equation with the explicit scheme u⁽ⁿ⁺¹⁾ᵢ = uᵢ + ν(uᵢ₋₁ − 2uᵢ + uᵢ₊₁), ν = 0.25, on N = 10⁶ points with fixed zero values at both ends, for 300 steps, distributed in blocks over the processes. Implement the halo exchange three ways and check that all three give **identical** results:

1. **Blocking**: two `MPI_Sendrecv` calls per step (send left/receive from right, then send right/receive from left), then update all points.
2. **Nonblocking with overlap**: post two `MPI_Irecv` and two `MPI_Isend`, update the interior points, `MPI_Waitall`, then update the two edge points.
3. **Persistent with overlap**: the same as 2 with requests created once by `MPI_Recv_init`/`MPI_Send_init` and restarted with `MPI_Startall`.

Print a checksum and the time for each version.

**Design decisions**

- Store each process's points in `u[1..nloc]` with **ghost cells** `u[0]` and `u[nloc+1]`; the neighbours' edge values are received into the ghosts.
- Use `MPI_PROC_NULL` as the left neighbour of rank 0 and the right neighbour of the last rank: their ghosts keep the boundary value 0 and no special code is needed.
- Use two arrays `u` and `v` and **swap the pointers** after every step. For persistent requests, which are bound to buffer addresses, create **one set of requests per array** and use the set that belongs to the current `u`.
- Use **different tags** for left-going and right-going messages, so that with only two processes (where left and right neighbour can be the same rank in a periodic version) messages can't be confused.
- Make the checksum independent of the number of processes: weight each point by its **global** index, then reduce. Run with different `// mpirun -np` values; the checksum must not change.

**Milestones**: (1) serial version (one process) and its checksum; (2) the blocking version; (3) the overlap version, checked against (2); (4) the persistent version; (5) timings, then think about how the ratio of communication to computation changes with N and P.

**Extensions**: insert `MPI_Testall` calls inside the interior loop and see whether it changes anything; make the halo **wider** (k ghost cells, exchanging every k steps) to cut the number of messages by k; put the three versions in a strong-scaling study on a real cluster.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define N 1000000          /* global number of points */
#define STEPS 300
#define NU 0.25            /* diffusion number: u += NU * (left - 2u + right) */

static int rank, size, nloc, left, right;
static long lo;                    /* global index of this rank's first point */

/* initial condition and boundary values: a box of 1s in the middle, 0 elsewhere */
static void init(double *u) {
    for (int i = 1; i <= nloc; i++) {
        long g = lo + i - 1;
        u[i] = (g > N / 3 && g < 2 * N / 3) ? 1.0 : 0.0;
    }
    u[0] = u[nloc + 1] = 0.0;                         /* ghosts; fixed 0 at the physical ends */
}
static void update(const double *u, double *v, int from, int to) {
    for (int i = from; i <= to; i++) v[i] = u[i] + NU * (u[i - 1] - 2 * u[i] + u[i + 1]);
}
static double checksum(const double *u) {
    double s = 0, total;
    for (int i = 1; i <= nloc; i++) s += u[i] * (1 + (lo + i - 1) % 7);   /* weights by global index */
    MPI_Reduce(&s, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return total;
}

/* version 1: blocking exchange with MPI_Sendrecv, then update everything */
static double run_blocking(double *u, double *v) {
    for (int s = 0; s < STEPS; s++) {
        MPI_Sendrecv(&u[1], 1, MPI_DOUBLE, left, 0, &u[nloc + 1], 1, MPI_DOUBLE, right, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&u[nloc], 1, MPI_DOUBLE, right, 1, &u[0], 1, MPI_DOUBLE, left, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        update(u, v, 1, nloc);
        double *t = u; u = v; v = t;
    }
    return checksum(u);
}

/* version 2: nonblocking exchange overlapped with the interior update */
static double run_overlap(double *u, double *v) {
    MPI_Request req[4];
    for (int s = 0; s < STEPS; s++) {
        MPI_Irecv(&u[0], 1, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, &req[0]);
        MPI_Irecv(&u[nloc + 1], 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[1]);
        MPI_Isend(&u[1], 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &req[2]);
        MPI_Isend(&u[nloc], 1, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &req[3]);
        update(u, v, 2, nloc - 1);                    /* interior: needs no ghost */
        MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
        update(u, v, 1, 1);                           /* the two edge points need the ghosts */
        update(u, v, nloc, nloc);
        double *t = u; u = v; v = t;
    }
    return checksum(u);
}

/* version 3: the same with persistent requests, created once and restarted every step */
static double run_persistent(double *u, double *v) {
    MPI_Request ru[4], rv[4];                         /* one set per buffer: u and v swap roles */
    double *bufs[2] = {u, v};
    MPI_Request *sets[2] = {ru, rv};
    for (int b = 0; b < 2; b++) {
        double *w = bufs[b];
        MPI_Recv_init(&w[0], 1, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, &sets[b][0]);
        MPI_Recv_init(&w[nloc + 1], 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &sets[b][1]);
        MPI_Send_init(&w[1], 1, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &sets[b][2]);
        MPI_Send_init(&w[nloc], 1, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &sets[b][3]);
    }
    for (int s = 0; s < STEPS; s++) {
        MPI_Request *r = sets[s % 2];                 /* the set bound to the current u */
        MPI_Startall(4, r);
        update(u, v, 2, nloc - 1);
        MPI_Waitall(4, r, MPI_STATUSES_IGNORE);
        update(u, v, 1, 1);
        update(u, v, nloc, nloc);
        double *t = u; u = v; v = t;
    }
    for (int b = 0; b < 2; b++)
        for (int k = 0; k < 4; k++) MPI_Request_free(&sets[b][k]);
    return checksum(u);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    lo = (long)rank * N / size;
    nloc = (int)((long)(rank + 1) * N / size - lo);
    left = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    right = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    double *u = malloc((nloc + 2) * sizeof(double)), *v = malloc((nloc + 2) * sizeof(double));

    const char *name[3] = {"blocking Sendrecv", "nonblocking + overlap", "persistent + overlap"};
    double (*run[3])(double *, double *) = {run_blocking, run_overlap, run_persistent};
    for (int k = 0; k < 3; k++) {
        init(u); init(v);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        double c = run[k](u, v);
        double t = MPI_Wtime() - t0, tmax;
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) printf("%-22s checksum %.9f   %.3f s  (%.2f ns per point-update)\n",
                              name[k], c, tmax, tmax / ((double)N * STEPS) * 1e9 * size);
    }
    free(u); free(v);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L7–L9** Problem size, number of steps and the diffusion number ν. The explicit scheme is stable for ν ≤ 0.5.
- **L11–L12** Values every function needs: rank, size, the number of local points, the two neighbours and the global index of the first local point.
- **L15–L21** The initial condition: 1 on the middle third of the global domain, 0 elsewhere, computed from the **global** index `g`, so it doesn't depend on the decomposition. The ghosts start at 0; at the physical ends they stay 0 for the whole run (the neighbour there is `MPI_PROC_NULL`, so nothing is ever received into them): that is the fixed boundary condition.
- **L22–L24** One explicit step for points `from..to`, reading `u` (including ghosts) and writing `v`.
- **L25–L30** A weighted sum with weights from the global index, reduced onto rank 0 with `MPI_Reduce` (Module 17; here it simply adds the per-process values at rank 0). Weighting makes the checksum sensitive to the position of every value, not only to their total.
- **L35–L36** Exchange 1: send my first point to the left, receive the right neighbour's first point into my right ghost. Tag 0 for leftward messages.
- **L37–L38** Exchange 2: send my last point to the right, receive into my left ghost. Tag 1 for rightward messages. `MPI_Sendrecv` makes each exchange deadlock-free; at the ends, `MPI_PROC_NULL` turns one half of each call into a no-op.
- **L39–L40** Update all points, then swap the roles of the arrays (only the local pointers; nothing is copied).
- **L49–L52** The same four transfers as nonblocking operations. The receives are posted first. Each operation touches a different element (`u[0]`, `u[nloc+1]` are written; `u[1]`, `u[nloc]` are read), so no buffer is used by two pending operations.
- **L53** The interior points 2 … nloc − 1 need only local values, so they are updated while the halo values travel. Writing into `v` is safe: no pending operation uses `v`.
- **L54** Wait for all four. After this, both ghosts hold the neighbours' values and the send buffers may change.
- **L55–L56** The two edge points need the ghosts, so they come last.
- **L64–L73** Persistent requests are bound to buffer addresses, and the code swaps `u` and `v` every step. So two sets are created: `ru` communicates through array `u`'s ghosts and edges, `rv` through `v`'s. Nothing is sent yet.
- **L75** In even steps the current solution is in the first array, in odd steps in the second, so the set is chosen by the parity of the step (inside the function, `u` and `v` swap at L81 just like the pointers the sets were built from).
- **L76–L80** Start the four transfers, update the interior, wait, update the edges: exactly version 2, without re-creating the operations every step.
- **L83–L84** Free all eight persistent requests; they are inactive at this point, as required.
- **L92–L93** The block distribution: rank r owns global points [r·N/P, (r+1)·N/P).
- **L94–L95** Neighbours, with `MPI_PROC_NULL` at the physical ends.
- **L96** Local arrays with two extra elements for the ghosts.
- **L98–L109** Run each version from the same initial state, timing it between a barrier and the end; the time reported is that of the slowest process (`MPI_MAX`), because a parallel step is as slow as its slowest participant. The last number is the time per point-update per process: comparable between runs with different process counts.

**Output on the course runner**

```text
blocking Sendrecv      checksum 1333328.000000000   0.235 s  (3.13 ns per point-update)
nonblocking + overlap  checksum 1333328.000000000   0.301 s  (4.01 ns per point-update)
persistent + overlap   checksum 1333328.000000000   0.973 s  (12.97 ns per point-update)
```

**Correctness.** The three checksums are identical to the last digit, and they stay the same with `// mpirun -np 1`, `2` or `3` (try it): all three exchanges deliver exactly the same ghost values at every step, and the decomposition doesn't change the arithmetic of any point. Because the update of each point reads the same three values in the same order in every version, the results agree **bit for bit**, not just approximately.

**Timing: why there is no gain here, and why the runner's numbers jump around.** Each process updates 250 000 points per step, about 0.2–0.5 ms of work, and exchanges two 8-byte messages, a few microseconds even in the slowest MPI. Communication is around 1 % of a step, so overlap can save at most 1 %: far below the noise. The runner's numbers (the third version appearing four times slower) are noise of a different kind: the runner gives the 4 processes much less than 4 cores, so the operating system time-slices them, and a process that's waiting in `MPI_Waitall` busy-polls and takes CPU time from the processes that are computing. Whichever version happens to run during a busy period looks slow.

On the dedicated 2-core test machine (still 4 processes on 2 cores, so also oversubscribed), the three versions take 0.275, 0.211 and 0.170 s with the course's MPI, and 0.149, 0.141 and 0.153 s with Open MPI: the same within the run-to-run variation. With 2 processes on 2 cores, Open MPI gives 0.141 / 0.139 / 0.128 s, i.e. 0.85–0.94 ns per point-update per core: each process's two arrays (8 MB in total) fit in this machine's large L3 cache, so the loop runs at cache rather than main-memory speed.

**When would the versions differ?** When communication is a significant part of a step: small subdomains (strong scaling to many processes), multi-dimensional decompositions with large faces, or a slow network. Then overlap can hide up to min(T_comp, T_comm), and persistent requests save the per-message setup cost, which matters when a step sends many small messages. The second challenge question works through such an estimate. The lesson of this project is the method: three versions that must agree exactly, a checksum that is independent of the decomposition, and timings interpreted against an estimate of T_comp and T_comm, not taken at face value.
:::
