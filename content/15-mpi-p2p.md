---
title: "MPI II: Point-to-Point Communication in Depth"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★★ Core
time: 12 h
summary: Everything about blocking point-to-point messages. What "blocking" really guarantees (local and non-local completion); the four send modes (standard, synchronous, buffered, ready) and when each is right; how implementations really send messages (eager and rendezvous protocols, the eager limit, unexpected-message queues); safe and unsafe programs and why a program that works for small messages hangs for large ones; detecting unsafe programs with MPI_Ssend; five ways to fix an exchange deadlock (ordering, MPI_Sendrecv, MPI_Sendrecv_replace, buffered sends, nonblocking calls); MPI_PROC_NULL for boundaries; probing for messages of unknown size (MPI_Probe, MPI_Iprobe, MPI_Get_count, matched probe MPI_Mprobe and MPI_Mrecv); the ordering, fairness and progress rules; the cost of a message (the α–β model, latency, bandwidth, n½, LogP). Project - a ping-pong benchmark that measures latency and bandwidth and fits the α–β model.
---

Module 14 sent its first messages with `MPI_Send` and `MPI_Recv`. That is enough to write correct programs, but not enough to write programs that are **guaranteed** to be correct on every MPI implementation, every network and every message size, or to understand why a program that ran for months suddenly hangs when the problem size grows. This module covers exactly that: what the blocking calls promise and what they don't, the send modes, the protocols underneath, the classic deadlocks and their fixes, receiving messages whose size you don't know, and what a message costs.

## 15.1 What "blocking" really means

A blocking MPI call returns when the operation is **complete from the caller's point of view**, i.e. when the caller may reuse the buffer it passed:

- `MPI_Recv` returns when the message has arrived **in your receive buffer**. You can read it immediately.
- `MPI_Send` returns when the **send buffer may be reused**: you may overwrite it, and the message will still arrive with the old contents. It does **not** mean the message has arrived, nor that the receiver has called `MPI_Recv`.

How can `MPI_Send` return before the receiver has received anything? The implementation may **copy** the message, into a system buffer on the sender or straight into a buffer on the receiver's side, and return. Whether it does that depends on the implementation, the message size, the network and the amount of free buffer space. The standard calls this kind of operation **non-local**: its completion **may depend on another process** (the receiver posting a matching receive). An operation whose completion depends only on the calling process is **local**.

| Call | Returns when | Local? |
|---|---|---|
| `MPI_Send` (standard) | the send buffer can be reused: either the message was buffered, or the receiver has started receiving | **non-local** (may wait for the receiver) |
| `MPI_Ssend` (synchronous) | the receiver has **started** to receive the message (a matching receive was posted) | non-local |
| `MPI_Bsend` (buffered) | the message has been copied into the user-attached buffer | **local** |
| `MPI_Rsend` (ready) | the send buffer can be reused; **erroneous** unless the matching receive is already posted | non-local in general |
| `MPI_Recv` | the message is in the receive buffer | non-local |

The key rule: **a correct MPI program must not depend on `MPI_Send` buffering**. The standard explicitly allows an implementation to make every `MPI_Send` behave like `MPI_Ssend`. A program that is correct only if `MPI_Send` buffers is called **unsafe**: it may work on your laptop and deadlock on the cluster, or work at 1000 elements and deadlock at 100 000.

:::quiz single
`MPI_Send(buf, n, MPI_DOUBLE, 1, 0, comm)` has just returned on rank 0. What do you know for certain?
- [ ] Rank 1 has received the message
- [ ] Rank 1 has posted the matching receive
- [x] Rank 0 may overwrite `buf` without affecting the message
- [ ] The message is in a system buffer on rank 0
> Return from a standard send only means the send buffer may be reused. The message might be in a system buffer, in flight, or already being received; MPI doesn't say which.
:::

## 15.2 The four send modes

MPI has one receive, `MPI_Recv`, which matches messages sent in any mode, and four blocking sends with the same arguments (`buf, count, datatype, dest, tag, comm`):

**Standard mode, `MPI_Send`.** MPI decides whether to buffer. In practice: small messages are buffered (sent "eagerly"), large ones wait for the receiver. Use it by default, but write the program so it would also be correct if it never buffered.

**Synchronous mode, `MPI_Ssend`.** Completes only when the matching receive has **started**. It never buffers, so it behaves the same everywhere: a program that is deadlock-free with `MPI_Ssend` is deadlock-free with `MPI_Send` on every implementation. That makes it the best **testing tool** for safety (section 15.4). It is also a cheap way to know the receiver has reached a certain point.

**Buffered mode, `MPI_Bsend`.** Copies the message into a buffer **you** provided with `MPI_Buffer_attach` and returns immediately: it is local and never waits for the receiver. If the buffer is too small, it is an error (`MPI_ERR_BUFFER`), not a wait. Size the buffer with `MPI_Pack_size` for each message plus `MPI_BSEND_OVERHEAD` per message. `MPI_Buffer_detach` waits until all buffered messages have been delivered out of the buffer, then gives it back to you. Costs: an extra copy of every message and memory you must manage. Useful for small, irregular messages where restructuring the program is hard, and for debugging; rarely the best choice for performance.

**Ready mode, `MPI_Rsend`.** The program **promises** that the matching receive is already posted; the implementation may then skip a handshake. If the promise is false, the program is **erroneous** and the behaviour undefined (the message may be lost, or an error raised, or it may happen to work). Modern implementations rarely gain anything from it; you'll seldom see it outside special codes, and you should only use it with a clear guarantee, typically an earlier message from the receiver saying "my receive is posted".

The following program uses all four. Rank 1 tells rank 0 when its receive for the ready-mode send is posted, using a nonblocking receive (`MPI_Irecv`, Module 16) that is posted before the "go" message is sent:

```c
// mpirun -np 2
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int x[4] = {1, 2, 3, 4};
    if (rank == 0) {
        MPI_Send(x, 4, MPI_INT, 1, 0, MPI_COMM_WORLD);         /* standard */
        MPI_Ssend(x, 4, MPI_INT, 1, 1, MPI_COMM_WORLD);        /* synchronous: rank 1 has started receiving */

        int need, bsize;                                        /* buffered: attach a buffer first */
        MPI_Pack_size(4, MPI_INT, MPI_COMM_WORLD, &need);
        bsize = need + MPI_BSEND_OVERHEAD;
        char *bbuf = malloc(bsize);
        MPI_Buffer_attach(bbuf, bsize);
        MPI_Bsend(x, 4, MPI_INT, 1, 2, MPI_COMM_WORLD);        /* returns at once: copied into bbuf */
        x[0] = 100;                                             /* safe: the message holds the old value */
        MPI_Buffer_detach(&bbuf, &bsize);                       /* waits until the buffered message has left */
        free(bbuf);

        int go;
        MPI_Recv(&go, 1, MPI_INT, 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Rsend(x, 4, MPI_INT, 1, 3, MPI_COMM_WORLD);        /* ready: legal, the receive is posted */
    } else if (rank == 1) {
        int y[4];
        const char *mode[] = {"standard", "synchronous", "buffered"};
        for (int tag = 0; tag < 3; tag++) {
            MPI_Recv(y, 4, MPI_INT, 0, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            printf("%-11s: %d %d %d %d\n", mode[tag], y[0], y[1], y[2], y[3]);
        }
        MPI_Request req;
        MPI_Irecv(y, 4, MPI_INT, 0, 3, MPI_COMM_WORLD, &req);   /* post the receive first ... */
        int go = 1;
        MPI_Send(&go, 1, MPI_INT, 0, 9, MPI_COMM_WORLD);       /* ... then tell rank 0 */
        MPI_Wait(&req, MPI_STATUS_IGNORE);
        printf("%-11s: %d %d %d %d\n", "ready", y[0], y[1], y[2], y[3]);
    }
    MPI_Finalize();
    return 0;
}
```

The receiver can't tell which mode was used; the modes only change **when the sender may continue** and what the sender must guarantee. All modes have nonblocking versions (`MPI_Isend`, `MPI_Issend`, `MPI_Ibsend`, `MPI_Irsend`) and persistent versions (Module 16).

:::quiz multi
Which statements about the send modes are true?
- [x] `MPI_Bsend` is local: it never waits for the receiver
- [x] A program that is deadlock-free with every `MPI_Send` replaced by `MPI_Ssend` is safe
- [ ] `MPI_Rsend` waits until the receiver has posted the receive
- [x] `MPI_Recv` can receive a message sent in any of the four modes
- [ ] `MPI_Ssend` is faster than `MPI_Send` because it skips buffering
> Rsend doesn't wait: it assumes the receive is posted, and the program is erroneous otherwise. Ssend is usually slower for small messages (a handshake instead of an eager send); for large messages both use the same protocol.
:::

:::quiz single
A program attaches a buffer of exactly `4 * sizeof(double)` bytes and calls `MPI_Bsend` for 4 doubles. What is wrong?
- [ ] Nothing: the buffer holds 4 doubles
- [x] Each buffered message also needs `MPI_BSEND_OVERHEAD` bytes, so the buffer is too small and the send fails
- [ ] `MPI_Bsend` cannot send doubles
- [ ] The buffer must be allocated with `MPI_Alloc_mem`
> Size the attached buffer as the sum over all simultaneously pending messages of (MPI_Pack_size + MPI_BSEND_OVERHEAD). A too-small buffer gives MPI_ERR_BUFFER, not a wait.
:::

## 15.3 Under the hood: eager and rendezvous protocols

Every MPI implementation sends messages with (at least) two protocols, and the choice explains most of the behaviour you'll observe.

**Eager protocol (small messages).** The sender transmits the envelope (source, tag, communicator, size) **and the data** immediately, without asking the receiver. On the receiving side:

- if a matching receive is already posted, the data goes into the user's buffer (an **expected** message);
- otherwise, the data is stored in an internal buffer and the envelope in the **unexpected-message queue**; when the receive is posted later, MPI finds it there and copies the data out.

The sender's `MPI_Send` returns as soon as the data is sent (or copied into a local buffer): it does not wait for the receiver. Advantages: one-way latency, no handshake. Costs: an extra copy for unexpected messages, and receiver memory, which is why it's used only up to a size limit.

**Rendezvous protocol (large messages).** The sender transmits only the envelope (a "request to send"). When the receiver posts the matching receive, it replies "clear to send" (often with the address of the receive buffer, so the network can write directly into it with RDMA, with no copy at all). Only then is the data transferred, and only then can the sender's `MPI_Send` return. Advantages: no large internal buffers, zero-copy transfers. Cost: at least one extra round trip, and the sender **waits for the receiver**.

**The eager limit** is the message size at which an implementation switches from eager to rendezvous. It depends on the implementation and the transport: typically 4 KiB to 64 KiB for shared memory within a node, and around 8 KiB to 64 KiB for networks such as InfiniBand (some implementations have a third, intermediate protocol). You can usually change it, e.g. with Open MPI's MCA parameters (`--mca btl_sm_eager_limit 8192`, older versions `btl_vader_eager_limit`; for the TCP transport `btl_tcp_eager_limit`) or MPICH's `MPIR_CVAR_CH3_EAGER_MAX_MSG_SIZE` (in its ch3 device) environment variable, and `ompi_info --param btl all --level 9` lists the current values. **The course's MPI (bmpi) uses an eager limit of 4 KiB**: messages up to 4096 bytes are buffered, larger ones wait for the matching receive.

:::figure
```text
eager (n <= eager limit)               rendezvous (n > eager limit)

sender            receiver             sender               receiver
  |  envelope+data   |                   |  request to send   |
  |----------------->| stored as         |------------------->|
  | Send returns     | "unexpected"      |   (waits)          | Recv posted
  |                  | until Recv        |  clear to send     |
  |                  | is posted         |<-------------------|
  |                  |                   |  data (often RDMA) |
  |                  |                   |------------------->|
  |                  |                   | Send returns       | Recv returns
```
Eager sends don't wait for the receiver; rendezvous sends do.
:::

Consequences that every MPI programmer meets sooner or later:

1. **A program can work for small messages and deadlock for large ones** (section 15.4): below the eager limit, sends complete without the receiver.
2. **Many unexpected messages consume memory.** If one rank receives eager messages from thousands of ranks before posting receives, the unexpected-message buffers can exhaust memory or slow matching (the queues are searched linearly in many implementations). Posting receives **before** the messages arrive (nonblocking receives, Module 16) avoids this.
3. **Performance has a step at the eager limit**: just above it, every message pays an extra round trip.
4. **`MPI_Ssend` costs a handshake even for small messages**: small synchronous sends are slower than small standard sends (the project measures this).

:::quiz single
A message of 1 MiB is sent with `MPI_Send` to a process that won't post the matching receive for another 2 seconds. With typical settings, what happens to the sender?
- [ ] `MPI_Send` returns immediately; the message waits in the receiver's unexpected queue
- [x] `MPI_Send` waits about 2 seconds, until the receive is posted and the data transferred (rendezvous)
- [ ] `MPI_Send` fails with an error
- [ ] The message is dropped
> 1 MiB is far above any eager limit, so the rendezvous protocol is used: the sender waits for the receiver.
:::

## 15.4 Safe and unsafe programs: the exchange deadlock

The most common MPI bug: two processes each want to send data to the other. The natural program is

```text
rank 0: MPI_Send(to 1);  MPI_Recv(from 1);
rank 1: MPI_Send(to 0);  MPI_Recv(from 0);
```

If both sends buffer (eager), both return, both receives find the messages, and everything works. If the messages are above the eager limit, each `MPI_Send` waits for a matching receive, but each process's receive comes **after** its send: neither ever posts its receive. **Deadlock.** Here it is with 100 000 doubles (800 kB); the course's MPI detects the deadlock and reports which call each process is stuck in:

```c deadlock
// mpirun -np 2
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int n = 100000;
    double *out = malloc(n * sizeof(double)), *in = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) out[i] = rank;
    int other = 1 - rank;
    MPI_Send(out, n, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);    /* both send first ... */
    MPI_Recv(in, n, MPI_DOUBLE, other, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    printf("rank %d received %g\n", rank, in[0]);
    free(out); free(in);
    MPI_Finalize();
    return 0;
}
```

Change `n` to 100 (800 bytes, below the 4 KiB eager limit) and run it again: it completes. The program is **unsafe** at every size; the small run only got lucky. On a real system there is no deadlock detector: the job simply hangs until the batch system kills it at the end of its wall-time.

The same applies to rings (each rank sends to rank + 1 and receives from rank − 1: a **cycle** of waiting sends), and to any pattern where the "waits-for" graph of blocked sends contains a cycle.

:::tip
**Test for safety with `MPI_Ssend`.** Temporarily replace every `MPI_Send` with `MPI_Ssend` (e.g. `#define MPI_Send MPI_Ssend` after `#include <mpi.h>` in a debug build) and run your tests. Any deadlock that appears is a latent bug that larger messages, another network or another MPI would have triggered. Some implementations can also do this for you (e.g. setting the eager limit to 0), and MPI correctness tools such as MUST report unsafe patterns directly (Module 24).
:::

:::quiz multi
Which of these programs (P ≥ 2, messages of 1 MB) can deadlock?
- [x] Every rank: `MPI_Send` to (rank + 1) % P, then `MPI_Recv` from (rank − 1 + P) % P
- [ ] Every rank: `MPI_Sendrecv` sending to (rank + 1) % P and receiving from (rank − 1 + P) % P
- [x] Rank 0: `MPI_Recv` from 1 then `MPI_Send` to 1; rank 1: `MPI_Recv` from 0 then `MPI_Send` to 0
- [ ] Even ranks: send to rank + 1 then receive from it; odd ranks: receive from rank − 1 then send to it
> The ring of sends has a cycle of waiting. Two receives first wait for each other forever, at any message size (receives never "buffer"). Sendrecv and the odd/even ordering are safe.
:::

:::quiz single
A colleague's code passed all tests with `MPI_Send` but hangs with every `MPI_Send` replaced by `MPI_Ssend`. What does this tell you?
- [ ] `MPI_Ssend` is broken in that MPI implementation
- [x] The code relies on standard-mode buffering: it is unsafe and can hang with larger messages or another MPI
- [ ] The code is correct; `MPI_Ssend` should never be used
- [ ] The code has a race condition on shared memory
> Synchronous mode is a legal implementation of standard mode. A deadlock with Ssend proves the program depends on buffering.
:::

## 15.5 Five ways to fix an exchange

**1. Order the calls so that every send meets a posted receive.** For a pair: one partner sends first, the other receives first. For a ring or a chain, use **parity**: even ranks send then receive, odd ranks receive then send. With an even number of processes in a ring this takes two phases; with an odd number, the last even rank and rank 0 (both even) are neighbours, and the pattern still completes because the chain of waits ends at an odd rank (it needs up to three phases, but it never deadlocks). Ordering works everywhere, but it's easy to get wrong in complicated patterns.

**2. `MPI_Sendrecv`.** One call that sends one message and receives another, with the guarantee that it **won't deadlock** because of its own send and receive: the implementation handles the order (internally it typically uses nonblocking operations).

```c norun
int MPI_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype, int dest,   int sendtag,
                 void *recvbuf,       int recvcount, MPI_Datatype recvtype, int source, int recvtag,
                 MPI_Comm comm, MPI_Status *status);
```

The send and receive are independent: different partners, counts, types and tags are allowed, and a message sent with `MPI_Sendrecv` can be received with a plain `MPI_Recv` (and vice versa). The send and receive buffers **must not overlap**. This is the standard tool for shifts and halo exchanges.

**3. `MPI_Sendrecv_replace`.** The same, with one buffer: the outgoing data is sent from it and the incoming data overwrites it (MPI uses an internal buffer). Convenient for rotating data around a ring:

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    int token = 10 * rank;                                     /* each rank starts with its own value */
    int sum = token;
    for (int step = 1; step < size; step++) {                  /* P - 1 rotations: see every value once */
        MPI_Sendrecv_replace(&token, 1, MPI_INT, next, 0, prev, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        sum += token;
    }
    printf("rank %d: sum of all tokens = %d\n", rank, sum);    /* 0 + 10 + 20 + 30 = 60 */
    MPI_Finalize();
    return 0;
}
```

This ring "allreduce" takes P − 1 steps; Module 17 shows `MPI_Allreduce`, which does it in about log₂ P steps.

**4. Buffered sends.** `MPI_Bsend` never waits, so "Bsend then Recv" on both sides is safe, provided enough buffer is attached. It costs a copy and memory; prefer the other fixes for large data.

**5. Nonblocking communication.** Post the receive with `MPI_Irecv`, then send (with `MPI_Send` or `MPI_Isend`), then wait (`MPI_Wait`/`MPI_Waitall`). Because the receive is posted before any process blocks, there is no cycle. This is the most flexible fix, and it also allows overlapping communication with computation; it's the subject of Module 16.

:::quiz single
Which call is **erroneous**?
- [ ] `MPI_Sendrecv(a, 10, MPI_INT, 1, 0, b, 20, MPI_INT, 2, 5, comm, &st)`
- [x] `MPI_Sendrecv(a, 10, MPI_INT, 1, 0, a, 10, MPI_INT, 1, 0, comm, &st)`
- [ ] `MPI_Sendrecv_replace(a, 10, MPI_INT, 1, 0, 1, 0, comm, &st)`
- [ ] `MPI_Sendrecv(a, 10, MPI_INT, MPI_PROC_NULL, 0, b, 10, MPI_INT, 3, 0, comm, &st)`
> The send and receive buffers of MPI_Sendrecv must not overlap; use MPI_Sendrecv_replace for in-place exchange. Different partners, counts and tags are fine, and MPI_PROC_NULL is allowed.
:::

:::exercise Rotate data around a ring without deadlock
`ring_shift(out, in, n)` is called by every process: it sends its `n` doubles in `out` to the next rank (`rank + 1`, wrapping round to 0) and receives the previous rank's `n` doubles into `in`. The starter works for small `n` but deadlocks for large messages. Make it safe for every `n`.
```c starter
#include <mpi.h>
void ring_shift(const double *out, double *in, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    MPI_Send(out, n, MPI_DOUBLE, next, 0, MPI_COMM_WORLD);
    MPI_Recv(in, n, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void ring_shift(const double *out, double *in, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;
    MPI_Sendrecv(out, n, MPI_DOUBLE, next, 0,          /* send to the successor ...    */
                 in,  n, MPI_DOUBLE, prev, 0,          /* ... receive from the predecessor */
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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
    int sizes[2] = {10, 50000};                        /* 80 bytes (eager) and 400 kB (rendezvous) */
    for (int t = 0; t < 2; t++) {
        int n = sizes[t];
        double *out = malloc(n * sizeof(double)), *in = malloc(n * sizeof(double));
        for (int i = 0; i < n; i++) { out[i] = 1000.0 * rank + i; in[i] = -1; }
        ring_shift(out, in, n);
        int prev = (rank - 1 + size) % size;
        CHECK_DBL(in[0], 1000.0 * prev, 0);
        CHECK_DBL(in[n - 1], 1000.0 * prev + n - 1, 0);
        free(out); free(in);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** The neighbours: `next` wraps from P − 1 to 0 and `prev` from 0 to P − 1 (adding `size` before `%` keeps the operand non-negative; in C, `-1 % 4` is −1).
- **L7–L9** One `MPI_Sendrecv` replaces the send and the receive. The starter's ring of `MPI_Send` calls was a cycle: every rank waited in its send for its successor's receive, which came after the successor's own send. With 10 doubles (80 bytes, eager) every send returned and the starter passed; with 50 000 doubles (400 kB, rendezvous) all four ranks waited forever, which the course's MPI reports as a deadlock. `MPI_Sendrecv` posts the receive and the send so that neither blocks the other.
- The tags must match between the send part of one rank's call and the receive part of its neighbour's call: both are 0 here.
:::

## 15.6 Boundaries with MPI_PROC_NULL

In a non-periodic chain (a 1-D domain decomposition with physical boundaries), rank 0 has no left neighbour and rank P − 1 no right neighbour. Writing `if (rank > 0) … else …` around every call works but multiplies the code paths. MPI provides a **null process**: `MPI_PROC_NULL` can be used as the destination or source of any point-to-point call, and the operation **completes immediately and does nothing**. A receive from `MPI_PROC_NULL` doesn't touch the buffer and returns a status with source `MPI_PROC_NULL`, tag `MPI_ANY_TAG` and count 0.

So a shift is written once for all ranks:

```c norun
int left  = rank > 0        ? rank - 1 : MPI_PROC_NULL;
int right = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
MPI_Sendrecv(&mine, 1, MPI_DOUBLE, right, 0,     /* rank P-1 sends nowhere   */
             &ghost, 1, MPI_DOUBLE, left, 0,     /* rank 0 receives nothing  */
             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
```

Cartesian topologies (`MPI_Cart_shift`, Module 19) return `MPI_PROC_NULL` automatically at non-periodic boundaries.

:::exercise A non-periodic shift with MPI_PROC_NULL
`shift_right(out, in)`: rank r sends `out` to rank r + 1 and receives rank r − 1's value into `*in`. There is **no wrap-around**: the last rank sends nothing and rank 0 receives nothing (its `*in` must stay unchanged, because it holds a boundary value). The starter wraps round. Fix it without any `if` around the communication call.
```c starter
#include <mpi.h>
void shift_right(double out, double *in) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    MPI_Sendrecv(&out, 1, MPI_DOUBLE, next, 0, in, 1, MPI_DOUBLE, prev, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void shift_right(double out, double *in) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;   /* the last rank sends nowhere */
    int prev = rank > 0 ? rank - 1 : MPI_PROC_NULL;          /* rank 0 receives nothing     */
    MPI_Sendrecv(&out, 1, MPI_DOUBLE, next, 0, in, 1, MPI_DOUBLE, prev, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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
    double ghost = -1.0;                               /* boundary value: must survive on rank 0 */
    shift_right(10.0 * rank + 5, &ghost);
    if (rank == 0) CHECK_DBL(ghost, -1.0, 0);
    else           CHECK_DBL(ghost, 10.0 * (rank - 1) + 5, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** The last rank's destination is `MPI_PROC_NULL`, so its send part does nothing. The starter's `% size` sent the last rank's value round to rank 0.
- **L7** Rank 0's source is `MPI_PROC_NULL`, so its receive part completes at once and leaves `*in` untouched: the test's boundary value −1 survives. In the starter, rank 0 received 35 (rank 3's value) and overwrote it.
- **L8–L9** The same single call on every rank: no special cases in the communication code, which is the point of `MPI_PROC_NULL`. Both ends still call `MPI_Sendrecv`; one half of their call is simply a no-op.
:::

## 15.7 Messages of unknown size: probing

`MPI_Recv` needs a buffer large enough for the message. When the receiver doesn't know the size in advance (a list of particles leaving a subdomain, a variable-length record), there are three approaches:

1. **Send the size first** in a separate small message, then the data. Simple, but two messages (two latencies).
2. **Use an upper bound** for the buffer and read the real count from the status with `MPI_Get_count`. Wastes memory and fails if the bound is wrong.
3. **Probe**: `MPI_Probe(source, tag, comm, &status)` blocks until a matching message is available **without receiving it**, and fills the status: `status.MPI_SOURCE`, `status.MPI_TAG`, and the size via `MPI_Get_count(&status, datatype, &count)`. Then allocate exactly the right buffer and receive it.

```c norun
MPI_Status st;
MPI_Probe(MPI_ANY_SOURCE, TAG, comm, &st);               /* wait for a message, don't receive it */
int n;
MPI_Get_count(&st, MPI_INT, &n);                         /* its length in MPI_INT elements      */
int *buf = malloc((n > 0 ? n : 1) * sizeof(int));
MPI_Recv(buf, n, MPI_INT, st.MPI_SOURCE, st.MPI_TAG, comm, MPI_STATUS_IGNORE);  /* exactly that one */
```

Note the receive uses `st.MPI_SOURCE` and `st.MPI_TAG`, **not** the wildcards: with wildcards, another message could be received in between, possibly a larger one.

`MPI_Iprobe(source, tag, comm, &flag, &status)` is the nonblocking version: it sets `flag` to true if a matching message is available now. It's used for polling ("process any message that has arrived, otherwise keep computing"), for example in a master-worker or a work-stealing scheme.

**The thread-safety problem and matched probes.** With several threads calling MPI (Module 23), probe-then-receive has a race: thread A probes message m, then thread B's receive takes m, then A's receive gets a different message, or blocks. MPI-3 added **matched probe**: `MPI_Mprobe` (and nonblocking `MPI_Improbe`) **removes** the message from the matching queue and returns a **message handle**; only `MPI_Mrecv` (or `MPI_Imrecv`) with that handle can receive it. Use matched probes in all new code; they are never worse.

```c
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        int n = 1000 * rank * rank;                            /* 1000, 4000 and 9000 ints */
        int *data = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) data[i] = rank;
        MPI_Send(data, n, MPI_INT, 0, 7, MPI_COMM_WORLD);
        free(data);
    } else {
        for (int k = 1; k < size; k++) {
            MPI_Message msg;
            MPI_Status st;
            MPI_Mprobe(MPI_ANY_SOURCE, 7, MPI_COMM_WORLD, &msg, &st);   /* claim one message */
            int n;
            MPI_Get_count(&st, MPI_INT, &n);
            int *buf = malloc((n > 0 ? n : 1) * sizeof(int));
            MPI_Mrecv(buf, n, MPI_INT, &msg, MPI_STATUS_IGNORE);         /* receive exactly it */
            long sum = 0;
            for (int i = 0; i < n; i++) sum += buf[i];
            printf("from rank %d: %5d ints, sum %ld\n", st.MPI_SOURCE, n, sum);
            free(buf);
        }
    }
    MPI_Finalize();
    return 0;
}
```

The arrival order of the three messages varies between runs; each line is consistent because the status of the probe tells which rank sent it.

**`MPI_Get_count` and `MPI_Get_elements`.** `MPI_Get_count` returns the number of complete elements of the given datatype; if the message size isn't a multiple of the type's size, it returns `MPI_UNDEFINED`. `MPI_Get_elements` counts **basic** elements, which matters for derived datatypes (Module 18). For large messages, MPI-4 adds `MPI_Get_count_c` with an `MPI_Count` result.

:::quiz single
After `MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, comm, &st)` the program calls `MPI_Recv(buf, n, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, comm, &st2)` with `n` from `MPI_Get_count(&st, …)`. What can go wrong?
- [ ] Nothing: the probe guarantees the next receive gets the probed message
- [x] A different message (from another source or with another tag) may be received, possibly longer than `n`, giving a truncation error
- [ ] `MPI_Recv` will block forever because the probe consumed the message
- [ ] `MPI_Get_count` cannot be used after a probe
> A probe doesn't reserve the message. Receive with st.MPI_SOURCE and st.MPI_TAG (and in multithreaded code, use MPI_Mprobe/MPI_Mrecv).
:::

:::exercise Receive a message of unknown length
`recv_unknown(src, tag, &n)` must receive a message of `MPI_INT`s of **any** length from `src` with tag `tag`, return it in a newly `malloc`ed array, and store its length in `*n`. The starter assumes at most 16 ints and fails with a truncation error for longer messages. Use probing (the tests also send an empty message, so don't call `malloc(0)` and assume non-NULL).
```c starter
#include <stdlib.h>
#include <mpi.h>
int *recv_unknown(int src, int tag, int *n) {
    int *buf = malloc(16 * sizeof(int));
    MPI_Status st;
    MPI_Recv(buf, 16, MPI_INT, src, tag, MPI_COMM_WORLD, &st);
    MPI_Get_count(&st, MPI_INT, n);
    return buf;
}
```
```c solution
#include <stdlib.h>
#include <mpi.h>
int *recv_unknown(int src, int tag, int *n) {
    MPI_Message msg;
    MPI_Status st;
    MPI_Mprobe(src, tag, MPI_COMM_WORLD, &msg, &st);        /* wait for it and claim it */
    MPI_Get_count(&st, MPI_INT, n);                         /* its exact length         */
    int *buf = malloc((*n > 0 ? *n : 1) * sizeof(int));     /* never malloc(0)           */
    MPI_Mrecv(buf, *n, MPI_INT, &msg, MPI_STATUS_IGNORE);   /* receive exactly that message */
    return buf;
}
```
```c tests
// mpirun -np 2
#include <stdlib.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    int lens[3] = {5, 3000, 0};
    if (rank == 1) {
        int *d = malloc(3000 * sizeof(int));
        for (int i = 0; i < 3000; i++) d[i] = 7 * i;
        for (int k = 0; k < 3; k++) MPI_Send(d, lens[k], MPI_INT, 0, 40 + k, MPI_COMM_WORLD);
        free(d);
    } else if (rank == 0) {
        for (int k = 0; k < 3; k++) {
            int n = -1;
            int *b = recv_unknown(1, 40 + k, &n);
            CHECK_INT(n, lens[k]);
            CHECK(b != NULL);
            if (n > 0) CHECK_INT(b[n - 1], 7 * (n - 1));
            free(b);
        }
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4–L6** `MPI_Mprobe` blocks until a message from `src` with tag `tag` is available and removes it from the matching queue, so no other receive (in another thread, say) can take it; `msg` is the handle that refers to it. Plain `MPI_Probe` followed by `MPI_Recv(…, src, tag, …)` would also be correct here, because the source and tag are fixed and there is one thread.
- **L7** `MPI_Get_count` turns the probed message's byte size into a count of `MPI_INT`s: 5, 3000 and 0 in the tests.
- **L8** Allocate exactly what's needed. `malloc(0)` may legally return `NULL`, which the caller could mistake for an allocation failure, so allocate at least one element.
- **L9** `MPI_Mrecv` receives the claimed message into the buffer. The starter's fixed 16-int buffer worked for 5 ints but the 3000-int message failed with `MPI_ERR_TRUNCATE`, which aborts the program under the default error handler.
:::

## 15.8 Ordering, fairness and progress

**Ordering (non-overtaking).** If a sender sends two messages to the same receiver, in the same communicator, and both match the same receive, the first one sent is received first. This holds per **pair of processes** (and per thread in multithreaded code): there is **no** ordering between messages from different senders, and none between messages that don't match the same receive (e.g. different tags, if the receive asks for a specific tag). This rule lets you send a sequence of messages with the same tag and receive them in order.

**No fairness.** If rank 0 repeatedly receives with `MPI_ANY_SOURCE` and many ranks keep sending, MPI doesn't promise that every sender is served: one fast sender may be matched every time while another **starves**. Programs that need fairness must enforce it (e.g. receive from specific sources in turn, or keep a queue).

**Progress.** If a matching send and receive have both been posted, at least one of them will complete (unless one is satisfied by another matching operation). In practice, many implementations make progress on communication only while the process is **inside** an MPI call: a large nonblocking transfer may advance only when you call `MPI_Test`, `MPI_Wait` or another MPI function. Module 16 discusses what this means for overlapping communication and computation.

**Errors in the envelope.** A receive with a count smaller than the incoming message is an error (`MPI_ERR_TRUNCATE`). A message whose datatype doesn't match the receive's type (e.g. sent as `MPI_DOUBLE`, received as `MPI_INT`) is erroneous but usually **not detected**: the bytes simply arrive and are misinterpreted. A rank number outside the communicator raises `MPI_ERR_RANK`, a negative tag or one above `MPI_TAG_UB` (at least 32767) raises `MPI_ERR_TAG`.

:::quiz multi
Rank 0 sends A (tag 1) then B (tag 2) to rank 1. Which receive sequences on rank 1 are correct and get A in the first receive's buffer?
- [x] `MPI_Recv(…, 0, 1, …)` then `MPI_Recv(…, 0, 2, …)`
- [x] `MPI_Recv(…, 0, MPI_ANY_TAG, …)` then `MPI_Recv(…, 0, MPI_ANY_TAG, …)`
- [ ] `MPI_Recv(…, 0, 2, …)` then `MPI_Recv(…, 0, 1, …)`
- [x] `MPI_Recv(…, MPI_ANY_SOURCE, 1, …)` then `MPI_Recv(…, MPI_ANY_SOURCE, 2, …)`
> With ANY_TAG both messages match the first receive, so non-overtaking gives A first. Receiving tag 2 first puts B in the first buffer (B may overtake A because they don't match the same receive), and if A is too large to be sent eagerly, rank 0 waits in its send of A while rank 1 waits for B: a deadlock.
:::

:::exercise Pairwise swap by ordering
Ranks are paired (0, 1), (2, 3), … : `swap_with_partner(mine, theirs, n)` exchanges `n` doubles with the partner (`rank ^ 1`). With an odd number of processes, the last rank has no partner and does nothing. Fix the starter's deadlock for large `n` **without** `MPI_Sendrecv`, `MPI_Bsend` or nonblocking calls: only by ordering the `MPI_Send` and `MPI_Recv` calls.
```c starter
#include <mpi.h>
void swap_with_partner(const double *mine, double *theirs, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int partner = rank ^ 1;
    if (partner >= size) return;
    MPI_Send(mine, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD);
    MPI_Recv(theirs, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void swap_with_partner(const double *mine, double *theirs, int n) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int partner = rank ^ 1;                       /* flips the last bit: 0<->1, 2<->3, ... */
    if (partner >= size) return;                  /* odd process count: the last rank sits out */
    if (rank % 2 == 0) {                          /* even ranks: send, then receive */
        MPI_Send(mine, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD);
        MPI_Recv(theirs, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {                                      /* odd ranks: receive, then send */
        MPI_Recv(theirs, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(mine, n, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD);
    }
}
```
```c tests
// mpirun -np 5
#include <stdlib.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    const int n = 40000;                              /* 320 kB: far above the eager limit */
    double *mine = malloc(n * sizeof(double)), *theirs = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) { mine[i] = rank + 0.5; theirs[i] = -1; }
    swap_with_partner(mine, theirs, n);
    int partner = rank ^ 1;
    if (partner < size) { CHECK_DBL(theirs[0], partner + 0.5, 0); CHECK_DBL(theirs[n - 1], partner + 0.5, 0); }
    else                CHECK_DBL(theirs[0], -1, 0);  /* rank 4 has no partner: untouched */
    free(mine); free(theirs);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** `rank ^ 1` (XOR with 1) pairs each even rank with the next odd one; the pairing is symmetric, so both partners compute each other.
- **L7** With 5 processes, rank 4's partner would be 5, which doesn't exist: it returns without communicating (the test checks its buffer is untouched).
- **L8–L10** The even partner sends first. Its send can complete because the odd partner's **first** call is the matching receive.
- **L11–L13** The odd partner receives first, then sends; by then the even partner has reached its receive. The starter had both partners in `MPI_Send` waiting for receives that came later: deadlock above the eager limit (40 000 doubles here).
- In a pair, any asymmetric order works (e.g. lower rank sends first); parity generalises to rings and chains, where every rank has two partners.
:::

## 15.9 What a message costs

The simplest useful model, the **α–β** (latency–bandwidth, or Hockney) model, says that sending n bytes takes

  **t(n) = α + n / β**

- **α, the latency**: the time for an empty message: software overhead on both sides plus the network's hardware latency. Typical values: 0.2–1 µs between cores of one node via shared memory, 1–2 µs across a modern InfiniBand or Slingshot network, 10–50 µs over Ethernet with TCP.
- **β, the bandwidth**: bytes per second for long messages. Typical: 5–20 GB/s within a node (memory copies), 12–50 GB/s per network link (100–400 Gb/s).
- **n½ = α·β**, the **half-performance message length**: messages of this size achieve half the peak bandwidth. Messages much smaller than n½ are **latency-bound** (their size barely matters); much larger ones are **bandwidth-bound**.

:::widget alphabeta
:::

Three consequences for program design:

1. **Aggregate small messages.** Sending 1000 messages of 8 bytes costs ≈ 1000 α; one message of 8000 bytes costs ≈ α + 8000/β. With α = 1 µs and β = 10 GB/s: 1000 µs versus 1.8 µs.
2. **Count messages, not just bytes**, when estimating the communication time of an algorithm (Module 17's collectives are analysed exactly this way: tree algorithms minimise α terms, others minimise β terms).
3. **Surface-to-volume.** In a domain decomposition, computation scales with the volume of a subdomain and communication with its surface; the α–β model plus a flop rate predicts where strong scaling stops (Module 24).

**Measuring α and β: the ping-pong benchmark.** Rank 0 sends n bytes to rank 1, which sends them straight back; the one-way time is half the round-trip time, averaged over many repetitions. Standard tools: the OSU Micro-Benchmarks (`osu_latency`, `osu_bw`) and the Intel MPI Benchmarks (`IMB-MPI1 PingPong`). This module's project writes one.

**Beyond α–β.** Real behaviour deviates from the straight line: steps at the eager limit and other protocol switches, cache effects (copies of data that no longer fit in cache are slower), contention when many processes share a link or a network card, and the difference between **injection** overhead (the CPU time the sender spends) and **latency** (when the data arrives). The **LogP** model (and LogGP for long messages) separates these: L latency, o the CPU overhead per message on each side, g the gap (minimum interval between messages, the inverse of the message rate) and P processes. LogP explains, for example, why a process can't send messages faster than one every g seconds however small they are.

:::quiz single
With α = 2 µs and β = 10 GB/s, what is n½, and how long does a 1 MB message take?
- [ ] n½ = 5 kB; 2 µs
- [x] n½ = 20 kB; about 102 µs
- [ ] n½ = 200 kB; about 100 ms
- [ ] n½ = 20 kB; about 1 ms
> n½ = αβ = 2·10⁻⁶ s × 10¹⁰ B/s = 20 000 B. t(10⁶) = 2 µs + 10⁶/10¹⁰ s = 2 µs + 100 µs.
:::

:::quiz multi
A code sends each of its 10 000 particles to a neighbour rank as a separate 48-byte message. Which changes reduce the communication time substantially, assuming α = 1 µs and β = 10 GB/s?
- [x] Pack all particles for the same neighbour into one message
- [ ] Switch from `MPI_Send` to `MPI_Ssend`
- [x] Send the particles in a few large batches instead of one at a time
- [ ] Use `MPI_ANY_TAG` on the receiving side
> 10 000 messages cost about 10 000 α = 10 ms; one 480 kB message costs about 1 + 48 µs. Synchronous sends add a handshake; tags don't change the cost.
:::

## 15.10 Summary of the blocking point-to-point API

| Function | Purpose |
|---|---|
| `MPI_Send`, `MPI_Ssend`, `MPI_Bsend`, `MPI_Rsend` | send in standard, synchronous, buffered, ready mode |
| `MPI_Recv` | receive (matches all modes) |
| `MPI_Sendrecv`, `MPI_Sendrecv_replace` | send and receive in one deadlock-free call |
| `MPI_Buffer_attach`, `MPI_Buffer_detach` | provide and reclaim the buffer for `MPI_Bsend` |
| `MPI_Pack_size`, `MPI_BSEND_OVERHEAD` | size the buffered-send buffer |
| `MPI_Probe`, `MPI_Iprobe` | wait for / check for a message without receiving it |
| `MPI_Mprobe`, `MPI_Improbe`, `MPI_Mrecv`, `MPI_Imrecv` | matched probe: claim a message, then receive exactly that one |
| `MPI_Get_count`, `MPI_Get_elements` | the size of a received or probed message |
| `MPI_PROC_NULL` | a rank for which communication is a no-op |
| `MPI_ANY_SOURCE`, `MPI_ANY_TAG` | receive wildcards |
| `MPI_STATUS_IGNORE` | don't return a status |

## Review quiz

:::quiz single
Which send mode is **local**, i.e. its completion never depends on the receiver?
- [ ] `MPI_Send`
- [ ] `MPI_Ssend`
- [x] `MPI_Bsend`
- [ ] `MPI_Rsend`
> Bsend copies into the attached buffer and returns (or fails if the buffer is too small); all others may wait for the receiver.
:::

:::quiz multi
Which statements about the eager protocol are true?
- [x] The data is sent together with the envelope, without waiting for the receiver
- [x] If no receive is posted yet, the data is stored by the receiving MPI library as an unexpected message
- [ ] It is used for the largest messages because it avoids a handshake
- [x] It is why many unsafe programs work for small messages
> Eager is for small messages (up to the eager limit); large messages use rendezvous so that the receiver doesn't need huge internal buffers.
:::

:::quiz single
A program exchanges 1 KiB between ranks with `MPI_Send` then `MPI_Recv` on both sides. It has run correctly for years. What is the most accurate statement?
- [ ] It is correct because 1 KiB is always below the eager limit
- [x] It is unsafe: it relies on buffering that the MPI standard doesn't guarantee, even if every current implementation provides it at that size
- [ ] It is erroneous and will be rejected by MPI
- [ ] It is correct because both ranks call `MPI_Recv` eventually
> Correctness must not depend on the eager limit. It's very likely to keep working at 1 KiB, but a debug build with Ssend would expose it, and so would growing the message.
:::

:::quiz single
On a ring of 6 processes, which ordering makes "send to the right, receive from the left" deadlock-free with blocking `MPI_Send`/`MPI_Recv`?
- [ ] All ranks receive first, then send
- [x] Even ranks send then receive; odd ranks receive then send
- [ ] Rank 0 sends first, all others send first too
- [ ] There is no ordering that works; `MPI_Sendrecv` is required
> All-receive-first deadlocks at any size. Parity breaks the cycle. Sendrecv is easier, but not required.
:::

:::quiz multi
What happens when `MPI_PROC_NULL` is the source of an `MPI_Recv`?
- [x] The call returns immediately
- [x] The receive buffer is not modified
- [ ] The call blocks until any process sends a message
- [x] The status reports source `MPI_PROC_NULL` and a count of 0
- [ ] It is an error (`MPI_ERR_RANK`)
> Communication with the null process completes at once and transfers nothing.
:::

:::quiz single
Why was matched probe (`MPI_Mprobe` / `MPI_Mrecv`) added in MPI-3?
- [ ] To probe messages faster
- [x] Because with several threads, another thread's receive can take a message between one thread's `MPI_Probe` and its `MPI_Recv`
- [ ] To receive messages of unknown datatype
- [ ] Because `MPI_Probe` cannot report the message size
> Mprobe removes the message from matching and returns a handle, so only the Mrecv with that handle can receive it.
:::

:::quiz single
A message of 10 `MPI_DOUBLE`s is received with `MPI_Recv(buf, 100, MPI_INT, …)`. What is the result?
- [ ] An error, because the datatypes differ
- [ ] A truncation error, because 100 ints are expected
- [x] Erroneous program, usually undetected: 80 bytes arrive and are interpreted as 20 ints
- [ ] MPI converts the doubles to ints
> Type matching is the programmer's responsibility; most implementations don't check it. A larger count than needed is fine in itself; only a smaller one is a truncation error.
:::

:::quiz multi
Which statements about message ordering and fairness are guaranteed by MPI?
- [x] Two messages from rank 1 to rank 0 in the same communicator, both matching a receive, arrive in the order sent
- [ ] Messages from different senders are received in the order they were sent in real time
- [ ] A receive with `MPI_ANY_SOURCE` serves all senders in turn
- [x] Messages from the same sender in different communicators are not ordered with respect to each other
> Ordering is per sender, per communicator, for messages that match the same receive. There is no fairness guarantee.
:::

:::quiz single
In a ping-pong measurement, a 1-byte message takes 1.5 µs one way and a 4 MiB message takes 420 µs. Using the α–β model, what is β approximately?
- [ ] 1 GB/s
- [x] 10 GB/s
- [ ] 100 GB/s
- [ ] 2.8 GB/s
> β ≈ n / (t − α) = 4 194 304 B / (418.5 µs) ≈ 10 GB/s.
:::

:::quiz multi
`MPI_Send` of a large message never returns, and the rank's partner is busy in a long computation before its `MPI_Recv`. Which statements are correct?
- [x] With the rendezvous protocol, the sender waits until the receive is posted: this is not a deadlock, just a wait
- [x] Posting the receive earlier with `MPI_Irecv` on the partner would let the transfer proceed during the computation (given progress)
- [ ] Increasing the tag value would let the send complete
- [ ] `MPI_Send` has failed and should be retried
> A blocking send may legitimately wait for the receiver. Nonblocking receives (Module 16) are the tool for posting receives early.
:::

:::quiz single
Which tool is the quickest way to find out whether your existing MPI program is unsafe?
- [ ] Run it with more processes
- [x] Rebuild it with every `MPI_Send` replaced by `MPI_Ssend` and run the tests
- [ ] Replace every `MPI_Recv` with `MPI_Probe`
- [ ] Compile with `-O0`
> Synchronous sends never buffer, so any reliance on buffering shows up as a deadlock in testing rather than in production.
:::

## Challenge questions

1. **The odd ring.** On a ring with an odd number of processes P, even ranks send then receive and odd ranks receive then send. Ranks P − 1 and 0 are both even and neighbours. Show that the exchange still completes with unbuffered (synchronous) sends, and how many "phases" it takes.

:::answer Answer
Take P = 5: ranks 0, 2, 4 send first (to 1, 3, 0 respectively), ranks 1, 3 receive first (from 0, 2). Phase 1: rank 0's send to 1 matches rank 1's receive; rank 2's send to 3 matches rank 3's receive. Rank 4's send to 0 can't complete, because rank 0 is busy in its send, but that send just completed. Phase 2: rank 0 now posts its receive from 4, which matches rank 4's waiting send; rank 1 sends to 2, and rank 2 (whose send finished) is now in its receive from 1: match; rank 3 sends to 4, but 4 is still in its send … which completes in this phase. Phase 3: rank 4 posts its receive from 3: match. Everything completes in 3 phases. In general, the chain of waiting starts at rank P − 1 and ends at rank 0, which isn't waiting on anything else; there is no cycle in the waits-for graph, so no deadlock, and the critical path has 3 phases instead of 2 for even P. With `MPI_Sendrecv`, the question doesn't arise.
:::

2. **Is Bsend a free fix?** A code has 512 ranks, each exchanging 50 MB with each of its 6 neighbours per step using "Bsend then Recv". What does this cost, and what would you do instead?

:::answer Answer
Each rank needs an attached buffer for all simultaneously pending messages: 6 × (50 MB + MPI_BSEND_OVERHEAD) ≈ 300 MB per rank, on top of the data itself (and a node with 64 ranks would need 19 GB just for buffers). Every message is also copied once more (50 MB × 6 per step: at 10 GB/s memory bandwidth that's 30 ms per step of pure copying), and the buffered data can only leave the buffer when the receiver is ready, so there's no time saved either. Better: post all six receives with `MPI_Irecv`, send with `MPI_Isend`, and `MPI_Waitall` (Module 16), or use `MPI_Neighbor_alltoall` on a Cartesian topology (Module 19). Both are deadlock-free with no extra copies and allow the transfers to proceed in parallel.
:::

3. **Probe or size message?** A particle code sends each neighbour the particles that left the subdomain, between 0 and a few thousand per step. Compare "send the count first, then the data" with "probe, then receive". Which is better, and when?

:::answer Answer
Count first: two messages per neighbour per step, so 2α instead of α, but the receiver can allocate and post its receive early (even nonblocking), and both messages are simple. Probe: one message (one latency), but the receive can only be posted after the message has arrived, which means the data arrives as an unexpected message (an extra copy for eager-sized messages, and a rendezvous handshake for large ones), and the receiver must handle messages in arrival order. For small counts (latency-bound, the common case), probing saves the extra latency and is usually faster; for large counts, the extra latency is negligible and the count-first scheme allows receives to be posted in advance. A third option avoids both: a fixed upper bound with `MPI_Get_count`, if the maximum is known and memory is plentiful. In multithreaded code, use `MPI_Mprobe`/`MPI_Mrecv`. And if all ranks need to know the counts anyway, one `MPI_Alltoall` of counts followed by `MPI_Alltoallv` of data (Module 17) is often the cleanest.
:::

## Plan your project: a ping-pong benchmark and the α–β model

Write a benchmark that measures the cost of a message between two processes and fits the α–β model:

1. **Ping-pong**: rank 0 sends n bytes to rank 1, which sends them back; repeat many times and report the **one-way time** (half the round trip), for n = 1, 4, 16, … , 4 MiB (powers of 4).
2. Measure each size with both **`MPI_Send`** and **`MPI_Ssend`**, to see the cost of the synchronous handshake.
3. Print the **bandwidth** n / t for each size.
4. **Fit the model**: α from the smallest message, 1/β from a least-squares line through the large messages; print α, β, n½ and a table of measured versus model time.

**Design decisions**

- Use a **barrier** before each timing trial so both processes start together, and report the **best of several trials** (the minimum is the least disturbed by noise; mention which statistic you use).
- Use **many repetitions** for small messages (each takes microseconds; `MPI_Wtime` resolution and the timer call itself must be negligible) and fewer for large ones (so the run stays short).
- Reuse **one buffer** for all sizes, allocated and touched once before timing, so page faults aren't measured.
- Check that there are at least 2 processes; if more are started, the extra ranks only take part in the barriers.
- Fit β only from messages well above n½, where the model is a straight line; α from a tiny message.

**Milestones**: (1) a ping-pong for one size, checking the time against your expectation; (2) the loop over sizes and both modes; (3) the fit and the table; (4) run it twice and see how much the numbers change; (5) if you have access to a cluster, run with the two ranks on the same node and on two nodes (e.g. `mpirun -np 2 --map-by node`) and compare α and β.

**Extensions**: a bandwidth test with a **window** of many nonblocking sends in flight (like `osu_bw`, after Module 16); a bidirectional test (both ranks send at once with `MPI_Sendrecv`); find the eager limit by measuring sizes between 1 KiB and 64 KiB in small steps and looking for a step in `MPI_Send`'s time; measure the message **rate** for 8-byte messages.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 2
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

/* one-way time for n bytes between ranks 0 and 1: best of 3 trials of `reps` round trips */
static double pingpong(char *buf, int n, int reps, int sync) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double best = 1e30;
    for (int trial = 0; trial < 3; trial++) {
        MPI_Barrier(MPI_COMM_WORLD);                   /* both ranks start each trial together */
        double t0 = MPI_Wtime();
        for (int r = 0; r < reps; r++) {
            if (rank == 0) {                           /* ping ... */
                if (sync) MPI_Ssend(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                else      MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == 1) {                    /* ... pong */
                MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (sync) MPI_Ssend(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
                else      MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }
        double t = (MPI_Wtime() - t0) / reps;
        if (t < best) best = t;
    }
    return best / 2;                                   /* one way = half a round trip */
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        if (rank == 0) fprintf(stderr, "run with at least 2 processes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int maxn = 1 << 22;                          /* 4 MiB */
    char *buf = malloc(maxn);
    memset(buf, 1, maxn);
    int ns[16], m = 0;
    double ts[16];
    if (rank == 0) printf("%9s %10s %10s %11s\n", "bytes", "Send us", "Ssend us", "MB/s (Send)");
    for (int n = 1; n <= maxn; n *= 4) {
        int reps = n <= 65536 ? 1000 : 40;
        double t = pingpong(buf, n, reps, 0), tsync = pingpong(buf, n, reps, 1);
        if (rank == 0) {
            printf("%9d %10.2f %10.2f %11.1f\n", n, t * 1e6, tsync * 1e6, n / t / 1e6);
            ns[m] = n; ts[m] = t; m++;
        }
    }
    if (rank == 0) {
        /* alpha-beta model t(n) = alpha + n / beta: alpha from the 1-byte time,
           1/beta from a least-squares fit of the large messages (n >= 64 KiB) */
        double alpha = ts[0], sx = 0, sy = 0, sxx = 0, sxy = 0;
        int k0 = 0, cnt = 0;
        while (ns[k0] < 65536) k0++;
        for (int k = k0; k < m; k++, cnt++) {
            sx += ns[k]; sy += ts[k]; sxx += (double)ns[k] * ns[k]; sxy += ns[k] * ts[k];
        }
        double slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
        printf("\nmodel: alpha = %.2f us, beta = %.0f MB/s, n_1/2 = alpha * beta = %.0f bytes\n",
               alpha * 1e6, 1 / slope / 1e6, alpha / slope);
        printf("%9s %10s %10s %8s\n", "bytes", "measured", "model", "ratio");
        for (int k = 0; k < m; k++) {
            double model = alpha + ns[k] * slope;
            printf("%9d %10.2f %10.2f %8.2f\n", ns[k], ts[k] * 1e6, model * 1e6, ts[k] / model);
        }
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L1** The runner reads this comment and starts two processes.
- **L8** `pingpong` returns the one-way time for `n` bytes; `sync` selects `MPI_Ssend` instead of `MPI_Send`.
- **L12–L14** Three trials; each starts with a barrier so that rank 0 doesn't start timing while rank 1 is still finishing the previous trial (that would add rank 1's delay to the first round trip).
- **L15–L25** `reps` round trips. Rank 0 sends first and then receives the echo; rank 1 receives first and then echoes. This order is safe at every size: each send meets a receive that is posted or about to be (ranks ≥ 2, if any, skip the loop).
- **L26–L27** The average time per round trip in this trial; keep the best trial. The minimum filters out interruptions by the operating system or other jobs, which only ever make a trial slower; the median is a reasonable alternative when you want typical rather than best-case behaviour.
- **L29** Half the round trip is the one-way time, by the symmetry of the two directions.
- **L32–L40** Standard setup; the program refuses to run with one process instead of deadlocking (rank 0 would wait for a rank 1 that doesn't exist; in fact `MPI_Send` to rank 1 would fail with `MPI_ERR_RANK`).
- **L41–L43** One 4 MiB buffer for all sizes, touched with `memset` before any timing so page faults happen now, not in the first large transfer.
- **L44–L46** Arrays for the sizes and times used by the fit, and the table header.
- **L47–L48** Sizes 1, 4, 16, … 4 194 304 bytes: 12 sizes, 6 per factor of 1000. Small messages get 1000 repetitions (a total of a few milliseconds each), large ones 40 (4 MiB × 80 transfers = 320 MB per trial).
- **L49** Both modes, measured by both ranks (only rank 0 prints).
- **L50–L53** The time in microseconds, and the bandwidth n / t in MB/s (10⁶ bytes per second).
- **L55–L58** The fit. α is the 1-byte time (a 1-byte message's transfer time is negligible).
- **L59–L64** A least-squares straight line t = a + n·s through the sizes ≥ 64 KiB; the slope s is 1/β. Fitting only large messages keeps the protocol and latency effects of small messages out of the bandwidth.
- **L65–L67** α, β in MB/s, and n½ = α·β = α / s in bytes.
- **L67–L71** The comparison table: the measured time, the model time α + n/β and their ratio. A ratio close to 1 means the model describes the size well.
- **L73–L75** Clean up.

**Output on the course runner (bmpi, shared-memory transport)**

```text
    bytes    Send us   Ssend us MB/s (Send)
        1       7.39       7.47         0.1
        4       7.47       7.22         0.5
       16       7.41       7.09         2.2
       64       6.94       7.05         9.2
      256       6.92       7.21        37.0
     1024       7.05       7.24       145.3
     4096       7.18       7.37       570.2
    16384       7.53       7.58      2174.8
    65536       9.88       9.18      6631.5
   262144      19.14      17.80     13698.1
  1048576     129.68     131.97      8086.1
  4194304     540.50     537.92      7760.0

model: alpha = 7.39 us, beta = 7671 MB/s, n_1/2 = alpha * beta = 56668 bytes
    bytes   measured      model    ratio
        1       7.39       7.39     1.00
        4       7.47       7.39     1.01
       16       7.41       7.39     1.00
       64       6.94       7.40     0.94
      256       6.92       7.42     0.93
     1024       7.05       7.52     0.94
     4096       7.18       7.92     0.91
    16384       7.53       9.52     0.79
    65536       9.88      15.93     0.62
   262144      19.14      41.56     0.46
  1048576     129.68     144.09     0.90
  4194304     540.50     554.19     0.98
```

**Latency.** Up to about 16 KiB the time hardly changes: about 7 µs, whatever the size. These messages are **latency-bound**, as the model predicts for n ≪ n½. The course's MPI is a teaching implementation whose processes exchange messages through shared memory with a simple handshake, so its α is high; production MPI libraries reach 0.2–0.5 µs within a node.

**Bandwidth.** From 64 KiB the time grows with the size. Bandwidth rises to 13.7 GB/s at 256 KiB and then falls to about 8 GB/s at 1–4 MiB. This isn't an MPI effect but a **cache** effect: a 256 KiB message (and its copy) still fits in the processor's caches, so it is copied at cache speed, while 4 MiB messages have to come from main memory. That is why the model, a single straight line, is accurate at both ends (ratio about 1.0 at 1 byte and at 4 MiB) but overestimates the middle sizes by up to a factor of 2. A real network shows the same kind of curve, with the steps caused by protocol switches rather than caches.

**Send versus Ssend.** In this implementation the two modes cost the same, because even eager messages travel through the same handshake. Here is the same program built with **Open MPI 4.1** on the dedicated 2-core test machine (both ranks on one node, shared-memory transport):

```text
    bytes    Send us   Ssend us MB/s (Send)
        1       0.39       1.34         2.6
       64       0.48       1.41       133.3
     1024       1.11       1.36       918.5
     4096       3.23       3.18      1268.2
    65536      13.98      12.49      4687.7
  1048576     150.23     148.41      6979.7
  4194304     515.80     491.77      8131.6

model: alpha = 0.39 us, beta = 8304 MB/s, n_1/2 = alpha * beta = 3214 bytes
```

Here the protocols are clearly visible. Small standard sends are eager and take 0.4 µs, while small synchronous sends need the receiver's acknowledgement and take about 1.3 µs, **three times as long**. From 4 KiB (Open MPI's shared-memory eager limit) both modes use the rendezvous protocol and cost the same. With α 20 times smaller, n½ drops to about 3 kB: on a real MPI, messages of a few kilobytes are already half bandwidth-bound. The large-message bandwidth (about 8 GB/s, limited by memory copies) is similar in both libraries.
:::
