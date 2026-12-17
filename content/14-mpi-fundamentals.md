---
title: "MPI I: Fundamentals and the SPMD Model"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★★ Core
time: 12 h
summary: The foundation of distributed-memory programming. What MPI is (a library standard, its versions and implementations); processes, distributed memory and the SPMD model; initialising and finalising MPI, communicators, ranks and sizes; compiling and launching MPI programs; the first point-to-point operations (MPI_Send, MPI_Recv), message envelopes, datatypes, tags, wildcards, MPI_Status and MPI_Get_count, the matching and ordering rules; timing with MPI_Wtime; error handling and MPI_Abort; output from many processes; block decomposition of data with local and global indices; combining results with point-to-point messages. Project - a distributed integration and array-statistics program using only sends and receives.
---

OpenMP's threads share one address space on one node. To use more than one node, and the largest machines have tens of thousands, programs must run as many **processes** with **separate memories** that cooperate by sending **messages**. MPI, the **Message Passing Interface**, is the standard way to do this: practically every large-scale simulation code in science and engineering uses it. This part of the course covers MPI completely, from the first send and receive to one-sided communication, parallel I/O and MPI-4. All MPI programs in the course run in your browser: the course's MPI implementation (bmpi) starts several real processes on the runner and passes real messages between them, and every example has also been verified with Open MPI.

## 14.1 What MPI is

MPI is a **library specification**: it defines functions (C and Fortran bindings), constants and semantics, not a language or a compiler extension. It is maintained by the **MPI Forum**, a group of vendors, laboratories and universities.

| Version | Year | Main additions |
|---|---|---|
| MPI-1.0 / 1.1 | 1994 / 1995 | point-to-point, collectives, datatypes, communicators, topologies |
| MPI-2.0 | 1997 | one-sided communication (RMA), parallel I/O (MPI-IO), dynamic processes, thread support |
| MPI-2.2 | 2009 | consolidation, distributed graph topologies |
| MPI-3.0 | 2012 | nonblocking collectives, neighbourhood collectives, new RMA (shared-memory windows), MPI_T tool interface, matched probe |
| MPI-3.1 | 2015 | nonblocking collective I/O, clarifications |
| MPI-4.0 | 2021 | persistent collectives, partitioned communication, **sessions**, large-count (`_c`) functions, better error handling |
| MPI-4.1 | 2023 | clarifications, memory allocation kinds |
| MPI-5.0 | 2025 | a standard **ABI** (one `mpi.h` binary interface across implementations) |

Implementations: **MPICH** and its derivatives (Intel MPI, MVAPICH, HPE Cray MPICH), and **Open MPI**, plus vendor versions tuned for specific networks. Any correct MPI program runs on all of them; performance and support for the newest features differ.

The **programming model**: you start *P* processes (often one per core, or one per socket or GPU with threads inside, Module 23). Each process has its own memory; no process can read another's variables. Data moves only when one process **sends** it and another **receives** it (or, in one-sided communication, when one process explicitly accesses a window of another's memory). The processes are numbered 0 … P − 1: their **ranks**.

## 14.2 The first program

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);                       /* start MPI: must come before any other MPI call */
    int rank, size, len;
    char name[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);         /* my number: 0 .. size-1 */
    MPI_Comm_size(MPI_COMM_WORLD, &size);         /* how many processes */
    MPI_Get_processor_name(name, &len);           /* the node I run on */
    printf("hello from rank %d of %d on %s\n", rank, size, name);
    MPI_Finalize();                               /* clean up: no MPI calls after this */
    return 0;
}
```

On a cluster: compile with `mpicc -O2 hello.c -o hello` and run with `mpirun -np 4 ./hello` (or `srun -n 4 ./hello` under SLURM). In this course, the comment `// mpirun -np 4` at the top of a program selects the number of processes (1–16). Every process runs the **whole** program: the lines come from four different processes, in an unpredictable order.

Essentials:

- `MPI_Init` must be called before other MPI functions (except a few queries) and `MPI_Finalize` before exiting; every process must call `MPI_Finalize`. (OpenMP threads will need `MPI_Init_thread`, Module 23.)
- `MPI_COMM_WORLD` is the **communicator** containing all processes started together. A communicator is a group of processes plus a communication context; messages sent in one communicator can never be received in another. `MPI_COMM_SELF` contains just the calling process. Module 19 creates new communicators.
- Almost all MPI functions return an error code (`MPI_SUCCESS` on success); by default, errors abort the program (section 14.7), so the codes are often not checked.
- Output: every process's `stdout` is forwarded to the terminal where `mpirun` runs. Lines from different processes interleave unpredictably (and with `printf` buffering, partial lines may even mix). For orderly output, send data to rank 0 and print there, or pass a token (exercise 2).

**The SPMD model.** Single Program, Multiple Data: one program, run by all processes, each working on its own part of the data and branching on its rank where roles differ (`if (rank == 0) { … }`). It is how nearly all MPI codes are written.

:::quiz single
A program is started with `mpirun -np 8`. Each process executes `int x = 5; x += rank;`. What is the value of `x` on rank 3 after this line, and how many copies of `x` exist?
- [ ] 5 + 0+1+…+7, one copy
- [x] 8, and there are 8 independent copies of `x`
- [ ] 8, one copy shared by all processes
- [ ] Undefined: a data race
> Each process has its own memory; there is no sharing and therefore no race.
:::

## 14.3 Sending and receiving

```c norun
int MPI_Send(const void *buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm);
int MPI_Recv(void *buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Status *status);
```

A message is `count` elements of type `type` starting at `buf`, plus an **envelope**: source, destination, **tag** (a non-negative integer you choose to distinguish kinds of messages; at least 0 … 32767 is guaranteed, `MPI_TAG_UB` gives the maximum) and communicator.

```c
// mpirun -np 2
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        double data[3] = {1.5, 2.5, 3.5};
        MPI_Send(data, 3, MPI_DOUBLE, 1, 42, MPI_COMM_WORLD);       /* to rank 1, tag 42 */
        printf("rank 0 sent 3 doubles\n");
    } else if (rank == 1) {
        double got[3];
        MPI_Status st;
        MPI_Recv(got, 3, MPI_DOUBLE, 0, 42, MPI_COMM_WORLD, &st);   /* from rank 0, tag 42 */
        printf("rank 1 received %g %g %g\n", got[0], got[1], got[2]);
    }
    MPI_Finalize();
    return 0;
}
```

**Datatypes** describe the elements so MPI can convert between machines and lay out the bytes: `MPI_CHAR`, `MPI_SIGNED_CHAR`, `MPI_UNSIGNED_CHAR`, `MPI_SHORT`, `MPI_INT`, `MPI_LONG`, `MPI_LONG_LONG`, `MPI_UNSIGNED`, `MPI_UNSIGNED_LONG`, `MPI_FLOAT`, `MPI_DOUBLE`, `MPI_LONG_DOUBLE`, `MPI_C_BOOL`, `MPI_INT8_T` … `MPI_UINT64_T`, `MPI_C_DOUBLE_COMPLEX`, `MPI_BYTE` (raw bytes), and the pair types `MPI_DOUBLE_INT`, `MPI_2INT` (for MINLOC/MAXLOC). The type on the send side must match the type on the receive side. Module 18 builds derived types for structures and strided data.

**The receive** names the source and tag it expects, or wildcards:

- `MPI_ANY_SOURCE`: accept a message from any process;
- `MPI_ANY_TAG`: accept any tag;
- the receive buffer can be **larger** than the message (count is a maximum); a message larger than the buffer is an error (`MPI_ERR_TRUNCATE`).

**The status** tells you what actually arrived: `st.MPI_SOURCE`, `st.MPI_TAG`, `st.MPI_ERROR`, and with `MPI_Get_count(&st, type, &n)` the number of elements received. Pass `MPI_STATUS_IGNORE` when you don't need it.

**Matching and ordering rules**:

1. A receive matches a message if the communicator is the same and the source and tag match (or are wildcards).
2. **Non-overtaking**: two messages from the same sender to the same receiver in the same communicator that both match a receive are received in the order they were sent. There is **no** ordering between messages from different senders.
3. Progress: if a matching send and receive are both posted, the communication will eventually complete (subject to resource limits, Module 15).

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        int msg[8];
        for (int i = 0; i < rank; i++) msg[i] = rank * 100 + i;    /* rank r sends r numbers */
        MPI_Send(msg, rank, MPI_INT, 0, 7, MPI_COMM_WORLD);
    } else {
        for (int k = 1; k < size; k++) {
            int buf[8], n;
            MPI_Status st;
            MPI_Recv(buf, 8, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
            MPI_Get_count(&st, MPI_INT, &n);                        /* how many actually came */
            printf("got %d ints from rank %d (tag %d), first %d\n", n, st.MPI_SOURCE, st.MPI_TAG, buf[0]);
        }
    }
    MPI_Finalize();
    return 0;
}
```

Run it a few times: the order of the senders varies, but each line is consistent, because the status tells rank 0 who sent what.

:::quiz multi
Which receives can match a message sent with `MPI_Send(buf, 10, MPI_INT, 2, 5, MPI_COMM_WORLD)` from rank 0?
- [x] `MPI_Recv(b, 10, MPI_INT, 0, 5, MPI_COMM_WORLD, &st)` on rank 2
- [x] `MPI_Recv(b, 100, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st)` on rank 2
- [ ] `MPI_Recv(b, 5, MPI_INT, 0, 5, MPI_COMM_WORLD, &st)` on rank 2
- [ ] `MPI_Recv(b, 10, MPI_INT, 0, 5, MPI_COMM_SELF, &st)` on rank 2
- [ ] `MPI_Recv(b, 10, MPI_INT, 0, 6, MPI_COMM_WORLD, &st)` on rank 2
> A larger buffer is fine (the status gives the real count); a smaller one matches but then fails with MPI_ERR_TRUNCATE. Different communicator or tag: no match.
:::

:::quiz single
Rank 0 sends message A then message B to rank 1, both with tag 3. Rank 2 sends message C to rank 1 with tag 3. Rank 1 posts three receives with `MPI_ANY_SOURCE`, tag 3. Which orders are possible?
- [ ] Only A, B, C
- [x] A, B, C or A, C, B or C, A, B, but never B before A
- [ ] Any order at all
- [ ] Only C, A, B
> Non-overtaking orders messages from the same sender; different senders are not ordered with respect to each other.
:::

:::exercise A global sum with point-to-point messages
`global_sum(mine)` is called by every process with its partial value. Every rank except 0 sends its value to rank 0, which adds them all and returns the total (other ranks return 0). The starter's rank 0 forgets something. Fix it.
```c starter
#include <mpi.h>
double global_sum(double mine) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        MPI_Send(&mine, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        return 0;
    }
    double total = 0;
    for (int src = 1; src < size; src++) {
        double v;
        MPI_Recv(&v, 1, MPI_DOUBLE, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        total += v;
    }
    return total;
}
```
```c solution
#include <mpi.h>
double global_sum(double mine) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        MPI_Send(&mine, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);   /* contribute to the root */
        return 0;
    }
    double total = mine;                                        /* the root's own share first */
    for (int src = 1; src < size; src++) {
        double v;
        MPI_Recv(&v, 1, MPI_DOUBLE, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        total += v;                                             /* in rank order: deterministic */
    }
    return total;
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
    double s = global_sum(rank + 1.0);                 /* 1 + 2 + 3 + 4 */
    if (rank == 0) CHECK_DBL(s, size * (size + 1) / 2.0, 1e-12);
    s = global_sum(rank == 0 ? 100.0 : 0.0);
    if (rank == 0) CHECK_DBL(s, 100.0, 1e-12);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6–L9** Every non-root process sends its single double to rank 0 with tag 0 and is done.
- **L10** The root must include **its own** value: the starter started from 0 and lost rank 0's contribution (1 instead of 10 missing from the first test, the whole 100 in the second).
- **L11–L15** One receive per other rank, from that specific source, in rank order. Receiving from explicit sources (rather than `MPI_ANY_SOURCE`) makes the addition order, and therefore the floating-point result, the same on every run. Module 17's `MPI_Reduce` does all of this in one call, and faster.
:::

## 14.4 Blocking semantics in brief

`MPI_Send` and `MPI_Recv` are **blocking**: `MPI_Recv` returns when the message has arrived in the buffer; `MPI_Send` returns when the send buffer may be reused, which may happen **before** the matching receive is posted (the message was copied into a system buffer: typical for small messages, "eager" protocol) or only **after** the receive has started (large messages, "rendezvous" protocol). A program must not depend on either: if two processes both send large messages to each other before receiving, each send waits for a receive that is never posted: a **deadlock**. Module 15 covers this in depth (send modes, safe exchange patterns, `MPI_Sendrecv`). Try the deadlock example in the playground: the course's MPI detects it and reports it.

## 14.5 Timing

`MPI_Wtime()` returns the wall-clock time in seconds (a `double`) since an arbitrary point in the past; `MPI_Wtick()` gives its resolution. Clocks of different processes are not synchronised unless the attribute `MPI_WTIME_IS_GLOBAL` says so, so time **differences** on each process, and to time a parallel phase, synchronise first and report the slowest process:

```c norun
MPI_Barrier(MPI_COMM_WORLD);              /* everybody starts together */
double t0 = MPI_Wtime();
work();
double mine = MPI_Wtime() - t0, slowest;
MPI_Reduce(&mine, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);   /* the phase ends with the slowest */
```

## 14.6 Distributing data: global and local indices

Each process stores only **its part** of a large array. With the **block distribution** of n elements over P processes (as in Module 1): q = ⌊n/P⌋, r = n mod P; ranks below r get q + 1 elements, the others q; rank p owns global indices lo(p) … hi(p) − 1. A process stores them in a local array indexed 0 … nloc − 1, and translates: **global = lo + local**. Two more translations are often needed: which process **owns** a given global index, and the local index of a global index on its owner.

:::exercise Who owns global index g?
For the block distribution of `n` elements over `p` processes (the first `n mod p` processes get one extra element), write `int owner_of(long g, long n, int p)` and `long local_index(long g, long n, int p)` (the position of g in its owner's local array).
```c starter
int owner_of(long g, long n, int p) {
    return (int)(g / (n / p));
}
long local_index(long g, long n, int p) {
    return g % (n / p);
}
```
```c solution
int owner_of(long g, long n, int p) {
    long q = n / p, r = n % p;
    if (g < r * (q + 1)) return (int)(g / (q + 1));      /* inside the first r blocks of q+1 */
    return (int)(r + (g - r * (q + 1)) / q);             /* inside the remaining blocks of q */
}
long local_index(long g, long n, int p) {
    long q = n / p, r = n % p;
    int o = owner_of(g, n, p);
    long lo = o * q + (o < r ? o : r);                   /* first global index of the owner */
    return g - lo;
}
```
```c tests
// mpirun -np 2
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    if (rank == 0) {
        CHECK_INT(owner_of(0, 10, 4), 0);
        CHECK_INT(owner_of(2, 10, 4), 0);          /* blocks: 3, 3, 2, 2 */
        CHECK_INT(owner_of(3, 10, 4), 1);
        CHECK_INT(owner_of(6, 10, 4), 2);
        CHECK_INT(owner_of(9, 10, 4), 3);
        CHECK_INT(local_index(9, 10, 4), 1);
        CHECK_INT(local_index(4, 10, 4), 1);
        CHECK_INT(owner_of(1000002, 1000003, 4), 3);
        CHECK_INT(local_index(250000, 1000003, 4), 250000);   /* rank 0 owns 250001 elements */
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L2–L3** The first r blocks have q + 1 elements and cover global indices 0 … r(q+1) − 1: divide by the block size. The starter's `g / (n / p)` ignores the remainder: for n = 10, p = 4 it maps index 9 to process 4, which doesn't exist.
- **L4** Past the larger blocks, count blocks of size q and add the r processes already used.
- **L8–L10** The owner's first global index is `o·q + min(o, r)`; the local index is the distance from it.
:::

## 14.7 Errors and MPI_Abort

By default, errors in MPI calls on `MPI_COMM_WORLD` are **fatal**: the error handler `MPI_ERRORS_ARE_FATAL` prints a message and aborts all processes. You can switch a communicator to `MPI_ERRORS_RETURN` (`MPI_Comm_set_errhandler`) to get error codes back and handle them; MPI-4 adds `MPI_ERRORS_ABORT` (abort only the processes in that communicator's group). `MPI_Error_string(code, buf, &len)` turns a code into text. To stop everything deliberately, e.g. when an input file is missing, call **`MPI_Abort(comm, errorcode)`**: it terminates all processes of the communicator (in practice, the whole job) and returns `errorcode` to the environment. Don't just `exit()` from one process: the others will wait forever for its messages.

```c exit
// mpirun -np 3
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    FILE *f = fopen("input.cfg", "r");                  /* doesn't exist here */
    if (rank == 0 && f == NULL) {
        fprintf(stderr, "rank 0: cannot open input.cfg, aborting\n");
        MPI_Abort(MPI_COMM_WORLD, 2);                   /* stops every process; exit status 2 */
    }
    MPI_Barrier(MPI_COMM_WORLD);                        /* the others would wait here for rank 0 */
    printf("rank %d: never reached\n", rank);
    MPI_Finalize();
    return 0;
}
```

## 14.8 Pipelines: receive, then send

Many MPI algorithms pass data along a chain or ring of processes: each process receives from its predecessor, does its part, and sends to its successor. The order "receive first, then send" in each process creates a pipeline; reversing it breaks the logic (or, with large messages, deadlocks).

:::exercise Pass a token along the chain
Rank 0 starts a string containing its rank digit; every other rank receives the string from rank − 1, appends its own digit, and sends it on to rank + 1; the last rank keeps the result (`"0123"` for 4 processes) and returns it via `out`. The starter sends before it has received, so each process forwards only its own digit. Fix the order.
```c starter
#include <mpi.h>
#include <string.h>
void chain(char out[32]) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    char buf[32] = "";
    int len = (int)strlen(buf);
    buf[len] = (char)('0' + rank); buf[len + 1] = '\0';
    if (rank < size - 1) MPI_Send(buf, 32, MPI_CHAR, rank + 1, 0, MPI_COMM_WORLD);
    if (rank > 0) MPI_Recv(buf, 32, MPI_CHAR, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    strcpy(out, buf);
}
```
```c solution
#include <mpi.h>
#include <string.h>
void chain(char out[32]) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    char buf[32] = "";
    if (rank > 0)                                        /* first wait for the predecessor's string */
        MPI_Recv(buf, 32, MPI_CHAR, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    int len = (int)strlen(buf);
    buf[len] = (char)('0' + rank); buf[len + 1] = '\0';  /* then append my digit */
    if (rank < size - 1)                                 /* and pass the longer string on */
        MPI_Send(buf, 32, MPI_CHAR, rank + 1, 0, MPI_COMM_WORLD);
    strcpy(out, buf);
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
    char out[32];
    chain(out);
    if (rank == size - 1) CHECK(strcmp(out, "0123") == 0);
    if (rank == 1) CHECK(strcmp(out, "01") == 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L8–L9** Every rank except the first blocks until its predecessor's string arrives. That's what serialises the chain: rank 2 can't append before rank 1 has.
- **L10–L11** Append this rank's digit.
- **L12–L13** Forward the extended string to the next rank (the last rank keeps it). In the starter, each rank sent a string containing only its own digit before receiving anything; the received string then overwrote it, so the last rank ended with "2" plus nothing of its own. With large messages the starter's order wouldn't even be wrong data but a potential stall, since every send would wait for a receive posted only after it.
:::

:::exercise Who sent it?
Rank 0 receives one message from each other rank, **in whatever order they arrive** (`MPI_ANY_SOURCE`), and must store each rank's value in `vals[that rank]`. Here the ranks send in reverse order (the higher ranks first). The starter stores values in arrival order. Use the status.
```c starter
#include <mpi.h>
#include <unistd.h>
void collect(double *vals) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        usleep(20000 * (size - rank));                /* higher ranks send first */
        double v = rank * 10.0;
        MPI_Send(&v, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        return;
    }
    for (int k = 1; k < size; k++) {
        double v;
        MPI_Recv(&v, 1, MPI_DOUBLE, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        vals[k] = v;
    }
}
```
```c solution
#include <mpi.h>
#include <unistd.h>
void collect(double *vals) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) {
        usleep(20000 * (size - rank));                /* higher ranks send first */
        double v = rank * 10.0;
        MPI_Send(&v, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        return;
    }
    for (int k = 1; k < size; k++) {
        double v;
        MPI_Status st;
        MPI_Recv(&v, 1, MPI_DOUBLE, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &st);
        vals[st.MPI_SOURCE] = v;                      /* file the value under its sender */
    }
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
    double vals[16] = {0};
    collect(vals);
    if (rank == 0)
        for (int r = 1; r < size; r++) CHECK_DBL(vals[r], r * 10.0, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L7–L11** The senders: rank r waits 20·(size − r) ms, so rank 3 sends first and rank 1 last.
- **L15–L17** With `MPI_ANY_SOURCE`, the k-th message to arrive can come from any rank. The status records the actual sender in `st.MPI_SOURCE`; the value must be stored under that rank. The starter stored the first arrival (from rank 3) in `vals[1]`, and so on: every entry was wrong except the middle one.
:::

## 14.9 A few more basics

- `MPI_Initialized(&flag)` and `MPI_Finalized(&flag)` tell whether MPI has been initialised or finalised (useful in libraries).
- `MPI_Get_version(&ver, &subver)` and `MPI_Get_library_version(str, &len)` report the standard version supported and the implementation.
- `MPI_Wtime` and `MPI_Wtick` may be called at any time after `MPI_Init`.
- Large counts: `count` is an `int`, so a single message is limited to 2³¹ − 1 elements; MPI-4 adds `_c` variants (`MPI_Send_c` with `MPI_Count`), or use a derived datatype that groups elements (Module 18).
- **Language bindings**: C (this course), Fortran (`use mpi_f08`), and the C bindings used from C++; mpi4py for Python wraps the C library with the same concepts.

## Review quiz

:::quiz multi
Which statements about MPI processes are true?
- [x] Each process has its own address space
- [x] Processes can run on different nodes
- [ ] Processes share global variables
- [x] All processes in MPI_COMM_WORLD execute the same program in the SPMD model
> Sharing data requires messages (or one-sided windows).
:::

:::quiz single
What is `MPI_COMM_WORLD`?
- [ ] The list of nodes in the cluster
- [x] The communicator containing all processes started together by mpirun/srun
- [ ] A function that starts MPI
- [ ] A shared memory region
> It is created by MPI_Init and is available until MPI_Finalize.
:::

:::quiz single
Rank 3 calls `MPI_Recv(buf, 100, MPI_DOUBLE, MPI_ANY_SOURCE, 7, MPI_COMM_WORLD, &st)` and a message of 40 doubles arrives. How does rank 3 find out how many arrived?
- [ ] It can't
- [x] `MPI_Get_count(&st, MPI_DOUBLE, &n)` gives n = 40
- [ ] `st.MPI_TAG` holds the count
- [ ] The rest of the buffer is filled with zeros
> The status records the actual size; the rest of the buffer is untouched.
:::

:::quiz multi
Which are correct ways to stop all processes when rank 0 detects a fatal input error?
- [x] `MPI_Abort(MPI_COMM_WORLD, 1)`
- [ ] `exit(1)` on rank 0 only
- [ ] `return 1` from main on rank 0 only
- [x] Broadcasting an error flag so that all ranks call `MPI_Finalize` and exit cleanly
> If only rank 0 leaves, the others wait forever for its messages (or the launcher eventually kills the job with an error).
:::

:::quiz single
How should you time a parallel phase that all processes execute?
- [ ] Rank 0 measures its own time
- [x] Barrier, then each process measures the phase with MPI_Wtime, then take the maximum over processes
- [ ] Sum the times of all processes
- [ ] Use `clock()`
> The phase ends when the slowest process ends.
:::

:::quiz single
What does `MPI_Send` guarantee when it returns?
- [ ] The message has been received
- [x] The send buffer can be reused; the message may or may not have been received yet
- [ ] The receiver has posted a receive
- [ ] Nothing at all
> Depending on size and implementation, the data may be buffered (eager) or delivered (rendezvous).
:::

:::quiz multi
Which of these must match between a send and the receive that receives it?
- [x] The communicator
- [x] The tag (unless the receive uses MPI_ANY_TAG)
- [x] The datatype of the elements (type signature)
- [ ] The count (the receive's count may be larger)
> The receive count is an upper bound.
:::

:::quiz single
Two processes print one line each with printf. What determines the order the lines appear in?
- [ ] Rank order
- [x] Nothing reliable: timing and output forwarding decide
- [ ] Alphabetical order of the text
- [ ] The order of MPI_Init calls
> For ordered output, gather the data at one rank or pass a token.
:::

:::quiz single
Which MPI version introduced nonblocking collectives and neighbourhood collectives?
- [ ] MPI-1
- [ ] MPI-2
- [x] MPI-3.0
- [ ] MPI-4.0
> MPI-4.0 added persistent collectives, partitioned communication and sessions.
:::

:::quiz multi
For the block distribution of n = 10 elements over 4 processes (first n mod p get one extra), which statements are true?
- [x] Ranks 0 and 1 own 3 elements each; ranks 2 and 3 own 2
- [x] Global index 6 is owned by rank 2, at local index 0
- [ ] Global index 9 is owned by rank 2
- [x] Rank 1 owns global indices 3, 4, 5
> Blocks: {0,1,2}, {3,4,5}, {6,7}, {8,9}.
:::

## Challenge questions

1. **A broadcast with point-to-point.** Rank 0 has a value that all P processes need. Sending it to each rank in turn takes P − 1 sequential messages. Design a scheme that takes only ⌈log₂ P⌉ rounds.

:::answer Answer
Use a binomial tree: in round k (k = 0, 1, …), every process that already has the value, i.e. ranks r < 2ᵏ, sends it to rank r + 2ᵏ (if that rank exists). After round 0, ranks {0, 1} have it; after round 1, {0, 1, 2, 3}; after round k, 2ᵏ⁺¹ ranks. In code: `for (int step = 1; step < size; step *= 2) { if (rank < step && rank + step < size) MPI_Send(…, rank + step, …); else if (rank >= step && rank < 2*step) MPI_Recv(…, rank - step, …); }`. With latency α per message, the broadcast takes ⌈log₂ P⌉·α instead of (P − 1)·α: 10 rounds instead of 1023 messages for 1024 processes. This is (roughly) how `MPI_Bcast` works for small messages (Module 17).
:::

2. **Why not shared memory?** On one node, threads can share memory. Why do many codes still run one MPI process per core even on a single node?

:::answer Answer
(1) Scalability: the same code then runs on one node or thousands without change. (2) No data races: each process has private memory, so the only interactions are explicit messages. (3) Locality: each process's data is automatically in its own memory (first touch by its own process), which suits NUMA nodes. (4) Many codes were written before multicore nodes existed. The costs are duplicated data (ghost cells, replicated tables), more messages than necessary within a node (although MPI implementations use fast shared-memory transport within a node), and more memory per core; hybrid MPI + OpenMP (Module 23) and MPI shared-memory windows (Module 20) address these.
:::

3. **Deterministic or not?** Rank 0 sums values received with `MPI_ANY_SOURCE`. Why can the result differ from run to run, and how do you make it deterministic without losing the benefit of receiving whichever message arrives first?

:::answer Answer
With `MPI_ANY_SOURCE`, the values are added in arrival order, which varies, and floating-point addition depends on the order. To keep the flexibility (process messages as they arrive, e.g. to overlap work) yet get a deterministic result: store each received value in an array indexed by `st.MPI_SOURCE`, and add the array in rank order after all have arrived; or use `MPI_Reduce`, which most implementations perform in a fixed order for a fixed number of processes (and some offer a reproducible mode).
:::

## Plan your project: integration and statistics with sends and receives

Write a program that uses only `MPI_Send`, `MPI_Recv`, `MPI_Barrier` and `MPI_Wtime` (no collectives yet) to:

1. **Integrate** 4/(1 + x²) over [0, 1] with the midpoint rule and n = 5·10⁷ intervals, block-distributed over the processes; each process sends its partial result, its interval count and its compute time to rank 0, which prints each rank's line, π, the error and the slowest time.
2. **Distribute an array** of m = 1 000 003 elements (not a multiple of the process count) with the block distribution; each process fills its part using the **global** index of each element, computes its local minimum, maximum and sum, and sends them to rank 0, which prints the global minimum, maximum and mean.

**Design decisions**

- One function computes the block bounds; use it everywhere so all processes agree on the distribution.
- Pack the three values each process sends into one array of doubles, so it is one message, not three.
- Receive at rank 0 from each source in rank order, so the floating-point sums are identical on every run.
- Initialise the local minimum and maximum with ±∞, so a process with no elements (possible when m < P) doesn't break the result.
- Use different tags for the two phases, so a message from phase 2 can never be mistaken for one of phase 1.

**Milestones**: (1) the block function and its test on paper; (2) the integration with the gathering at rank 0; (3) timing; (4) the distributed array; (5) run with different process counts (change the `// mpirun -np` line) and check that the results don't change.

**Extensions**: replace the gathering loops with `MPI_Reduce` once you've read Module 17 and compare; use a cyclic distribution for the integration and compare the error; find the global index of the maximum (a MAXLOC by hand).

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

/* the block of [0, n) owned by `rank` (the first n % size ranks get one extra element) */
static void block(long n, int rank, int size, long *lo, long *hi) {
    long q = n / size, r = n % size;
    *lo = rank * q + (rank < r ? rank : r);
    *hi = *lo + q + (rank < r ? 1 : 0);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ---- part 1: pi = integral of 4/(1+x^2) over [0,1], midpoint rule, n intervals ---- */
    const long n = 50000000;
    long lo, hi;
    block(n, rank, size, &lo, &hi);
    MPI_Barrier(MPI_COMM_WORLD);                     /* start the clocks together */
    double t0 = MPI_Wtime(), h = 1.0 / n, part = 0;
    for (long i = lo; i < hi; i++) {
        double x = (i + 0.5) * h;
        part += 4.0 / (1.0 + x * x);
    }
    part *= h;
    double mytime = MPI_Wtime() - t0;

    /* every rank sends {its partial sum, its interval count, its time} to rank 0 */
    double info[3] = {part, (double)(hi - lo), mytime};
    if (rank != 0) {
        MPI_Send(info, 3, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
    } else {
        double pi = part, tmax = mytime;
        printf("rank  0: %9.0f intervals in %.3f s\n", info[1], info[2]);
        for (int src = 1; src < size; src++) {
            double other[3];
            MPI_Recv(other, 3, MPI_DOUBLE, src, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            pi += other[0];                           /* always added in rank order: deterministic */
            if (other[2] > tmax) tmax = other[2];
            printf("rank %2d: %9.0f intervals in %.3f s\n", src, other[1], other[2]);
        }
        printf("pi = %.15f  error %.2e  (slowest rank %.3f s)\n\n", pi, pi - M_PI, tmax);
    }

    /* ---- part 2: a distributed array; global min, max and mean with point-to-point only ---- */
    const long m = 1000003;                          /* not a multiple of the process count */
    block(m, rank, size, &lo, &hi);
    long nloc = hi - lo;
    double *a = malloc(nloc * sizeof(double));
    for (long k = 0; k < nloc; k++) {                /* element with GLOBAL index g = lo + k */
        long g = lo + k;
        a[k] = sin(0.001 * g) * exp(-1e-6 * g);
    }
    double stats[3] = {INFINITY, -INFINITY, 0};      /* local min, max, sum (correct even if nloc = 0) */
    for (long k = 0; k < nloc; k++) {
        if (a[k] < stats[0]) stats[0] = a[k];
        if (a[k] > stats[1]) stats[1] = a[k];
        stats[2] += a[k];
    }
    if (rank != 0) {
        MPI_Send(stats, 3, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    } else {
        for (int src = 1; src < size; src++) {
            double s[3];
            MPI_Recv(s, 3, MPI_DOUBLE, src, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (s[0] < stats[0]) stats[0] = s[0];
            if (s[1] > stats[1]) stats[1] = s[1];
            stats[2] += s[2];
        }
        printf("array of %ld elements on %d processes (%ld to %ld per process)\n", m, size, m / size, m / size + 1);
        printf("min %.9f  max %.9f  mean %.9f\n", stats[0], stats[1], stats[2] / m);
    }
    free(a);
    MPI_Finalize();
    return 0;
}
```
- **L1** Run with 4 processes.
- **L8–L12** The block distribution: rank p gets q or q + 1 elements; its first global index is p·q + min(p, r).
- **L15–L18** Initialise MPI and get this process's rank and the number of processes.
- **L21–L23** Each process's share of the n intervals.
- **L24–L31** Synchronise, then integrate this process's intervals with the midpoint rule and time the work.
- **L34–L36** Non-root processes send their three numbers in one message with tag 1.
- **L37–L48** Rank 0 starts from its own partial result, receives from each other rank in rank order, adds the partial sums, tracks the slowest time and prints a line per rank, then the result.
- **L51–L58** Phase 2: block-distribute m elements; each process allocates only its own part and fills it from the global index `g = lo + k`, so the array's contents don't depend on the number of processes.
- **L59–L64** Local minimum, maximum and sum (±∞ as starting values).
- **L65–L77** The same gathering pattern with tag 2, combining minima, maxima and sums; rank 0 prints the global results.
- **L78–L80** Free and finalise.

Output on the course's runner (4 processes):

```text
rank  0:  12500000 intervals in 0.062 s
rank  1:  12500000 intervals in 0.063 s
rank  2:  12500000 intervals in 0.062 s
rank  3:  12500000 intervals in 0.064 s
pi = 3.141592653589738  error -5.51e-14  (slowest rank 0.064 s)

array of 1000003 elements on 4 processes (250000 to 250001 per process)
min -0.995299119  max 0.998430915  mean 0.000793566
```

**Results**: π is correct to 5·10⁻¹⁴, at the level of rounding errors in summing 5·10⁷ terms. The array statistics are identical to those computed by Open MPI and by any other number of processes (try `-np 1`, `-np 3` or `-np 7`): each element is generated from its global index, and the results are combined in a fixed order, so the decomposition changes only who computes what, not the answer. (The mean, a floating-point sum, can differ in its last digits for different process counts; the printed 9 digits don't change.)

**Load balance**: 5·10⁷ is divisible by 4, so every process got exactly 12.5 million intervals and they all took about the same time; with m = 1 000 003 array elements, three processes get 250 001 elements and one gets 250 000, which is as even as possible.

**Timing**: each process needed about 0.06 s for its quarter of the integral. Note what this measures: four processes sharing the runner's limited CPU allowance. On a real cluster, with one core per process, each would take about a quarter of the serial time, here roughly 0.02 s, and the total would scale with the process count until the final gathering of the results becomes significant (Module 2's models).
:::
