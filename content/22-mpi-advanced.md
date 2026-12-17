---
title: "MPI IX: Threads, Errors, Tools and the Rest of the Standard"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★☆ Important
time: 10 h
summary: The parts of MPI that make programs robust, debuggable and portable. Thread support levels (MPI_Init_thread, SINGLE, FUNNELED, SERIALIZED, MULTIPLE), what each allows, MPI_Query_thread and the rules for multithreaded MPI (matched probe, per-thread communicators); error handling (MPI_ERRORS_ARE_FATAL, MPI_ERRORS_RETURN, MPI_ERRORS_ABORT, custom handlers, error codes and classes, user-defined error classes and strings) and fault tolerance; the PMPI profiling interface and how profilers wrap MPI; the MPI_T tool interface (control and performance variables); info objects and MPI-4 assertions; versions, MPI_Get_library_version and feature tests; dynamic processes (spawn, connect/accept); language bindings (mpi_f08, mpi4py, C++); large counts; launching, debugging and correctness checking of MPI programs (debuggers, MUST, valgrind, sanitizers); a checklist of common MPI bugs. Project - a self-made MPI profiler that wraps MPI calls, measures calls, bytes and time per function, and reports per-rank MPI time for an application with a load imbalance.
---

The previous modules covered how MPI processes communicate. This one covers what makes real MPI programs work in practice: using MPI from several threads, handling errors instead of crashing, measuring where the time goes, tuning with hints and tool interfaces, writing code that works across implementations and versions, and finding the bugs that every MPI program has at some point.

## 22.1 MPI and threads

When a process runs several threads (OpenMP, pthreads; Module 23), MPI must know whether, and how, the threads will call it. **`MPI_Init_thread(&argc, &argv, required, &provided)`** replaces `MPI_Init`: you request a level, and MPI returns the level it actually provides (which may be lower or higher). The four levels, in increasing order:

| Level | Meaning |
|---|---|
| `MPI_THREAD_SINGLE` | only one thread exists |
| `MPI_THREAD_FUNNELED` | many threads, but only the **main thread** (the one that called `MPI_Init_thread`) makes MPI calls |
| `MPI_THREAD_SERIALIZED` | any thread may call MPI, but **never two at the same time** (the program guarantees it, e.g. with critical sections) |
| `MPI_THREAD_MULTIPLE` | any thread may call MPI at any time, concurrently |

The constants are ordered (`MPI_THREAD_SINGLE < MPI_THREAD_FUNNELED < MPI_THREAD_SERIALIZED < MPI_THREAD_MULTIPLE`), so `provided >= required` tests whether the request was met. Always check it: a program that needs `MULTIPLE` and silently runs with less has races inside the MPI library. `MPI_Query_thread(&provided)` returns the level later; `MPI_Is_thread_main(&flag)` tells whether the caller is the main thread.

```c
// mpirun -np 2
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <mpi.h>

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI does not provide FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double local = 0;
    #pragma omp parallel num_threads(2) reduction(+:local)
    {
        local += omp_get_thread_num() + 1;            /* threads compute ... */
    }
    double total;                                     /* ... the main thread communicates */
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    int flag;
    MPI_Is_thread_main(&flag);
    if (rank == 0) printf("total %g (requested FUNNELED, provided level %d, main thread: %d)\n",
                          total, provided, flag);
    MPI_Finalize();
    return 0;
}
```

Rules for multithreaded MPI:

- With `FUNNELED`, an MPI call inside an OpenMP parallel region must come from the main thread (`#pragma omp masked`/`master`), usually followed by a barrier so other threads see the result.
- With `MULTIPLE`, concurrent receives with wildcards can match messages in any order between threads; **probe–receive races** need matched probes (`MPI_Mprobe`/`MPI_Mrecv`, Module 15.7).
- Collective calls on the **same communicator** must not be issued concurrently by different threads (their order would be undefined); give each thread its own communicator (`MPI_Comm_dup`) if threads do collectives independently.
- `MULTIPLE` has a cost: internal locking can slow every MPI call, so request it only when needed. MPI-4 adds tools for scalable multithreaded communication (partitioned communication, Module 16.7; "MPI continuations" and endpoint proposals are under discussion).

:::exercise Is the thread level good enough?
`level_ok(required)` must return 1 if the thread support level that MPI actually provides is **at least** `required`, and 0 otherwise. The starter fails when MPI provides more than was asked for. Fix it.
```c starter
#include <mpi.h>
int level_ok(int required) {
    int provided;
    MPI_Query_thread(&provided);
    return provided == required;
}
```
```c solution
#include <mpi.h>
int level_ok(int required) {
    int provided;
    MPI_Query_thread(&provided);                 /* the level MPI_Init_thread returned */
    return provided >= required;                 /* levels are ordered: more is fine */
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    CHECK(level_ok(MPI_THREAD_SINGLE));
    CHECK(level_ok(MPI_THREAD_FUNNELED));
    CHECK_INT(level_ok(MPI_THREAD_MULTIPLE), provided >= MPI_THREAD_MULTIPLE);
    CHECK_INT(level_ok(MPI_THREAD_SERIALIZED), provided >= MPI_THREAD_SERIALIZED);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** `MPI_Query_thread` returns the level provided by `MPI_Init_thread` (`MPI_THREAD_SINGLE` after a plain `MPI_Init`, in most implementations).
- **L5** The standard defines the four constants so that `SINGLE < FUNNELED < SERIALIZED < MULTIPLE`; a program that needs FUNNELED works equally well with SERIALIZED or MULTIPLE. The starter's equality test rejected a higher level: after requesting MULTIPLE (as the test does), `level_ok(MPI_THREAD_FUNNELED)` returned 0, and a program using it would have refused to run on a perfectly capable MPI.
:::

## 22.2 Error handling

Every MPI function returns an error code (`MPI_SUCCESS` = 0 on success). What happens on an error is decided by the **error handler** attached to the communicator (or window, or file) involved:

- **`MPI_ERRORS_ARE_FATAL`** (the default for communicators and windows): the error is reported and the job aborts.
- **`MPI_ERRORS_ABORT`** (MPI-4): abort only the processes of the communicator involved.
- **`MPI_ERRORS_RETURN`**: the function returns the error code and the program decides. (The default for files, Module 21.)
- **custom handlers**: `MPI_Comm_create_errhandler(fn, &eh)` with a function `void fn(MPI_Comm *comm, int *code, ...)`, attached with `MPI_Comm_set_errhandler`. Typical uses: print context (which rank, which phase), write an emergency checkpoint, clean up temporary files, then abort.

**Codes and classes.** Error codes may be implementation-specific; each maps to a standard **error class** (`MPI_ERR_RANK`, `MPI_ERR_TRUNCATE`, `MPI_ERR_COMM`, …) via `MPI_Error_class(code, &class)`. Compare classes, not codes. `MPI_Error_string(code, buf, &len)` gives a readable message (buffer of `MPI_MAX_ERROR_STRING` chars). Libraries can define their own classes and codes: `MPI_Add_error_class`, `MPI_Add_error_code`, `MPI_Add_error_string`, then report them through `MPI_Comm_call_errhandler`, so that the application's handler sees library errors like MPI errors.

**After an error, what can you do?** Before MPI-4, the standard said the state of MPI after an error was undefined, so `ERRORS_RETURN` was mostly useful for reporting. MPI-4 clarified that many errors (invalid arguments, truncation, …) leave MPI usable. Recovery from **process failures** (a node dies) is the subject of **ULFM** (User-Level Failure Mitigation: `MPIX_Comm_revoke`, `MPIX_Comm_shrink`, `MPIX_Comm_agree`), available as an extension in Open MPI and MPICH and proposed for a future standard; most production codes instead rely on checkpoint/restart (Module 21.7).

:::exercise Return an error instead of aborting
`try_send(value, dest)` sends one `int` to `dest` on `MPI_COMM_WORLD` and returns the **error class** of the result (`MPI_SUCCESS` if it worked). For an invalid `dest`, it must return `MPI_ERR_RANK` instead of aborting the program, and it must not change the error handling of `MPI_COMM_WORLD` for the rest of the program. The starter aborts on an invalid rank. Fix it.
```c starter
#include <mpi.h>
int try_send(int value, int dest) {
    int code = MPI_Send(&value, 1, MPI_INT, dest, 0, MPI_COMM_WORLD);
    int cls;
    MPI_Error_class(code, &cls);
    return cls;
}
```
```c solution
#include <mpi.h>
int try_send(int value, int dest) {
    MPI_Errhandler old;
    MPI_Comm_get_errhandler(MPI_COMM_WORLD, &old);                 /* remember the current one */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);    /* errors come back as codes */
    int code = MPI_Send(&value, 1, MPI_INT, dest, 0, MPI_COMM_WORLD);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, old);                  /* restore */
    MPI_Errhandler_free(&old);                                     /* release our reference */
    int cls;
    MPI_Error_class(code, &cls);                                   /* compare classes, not codes */
    return cls;
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    if (rank == 0) {
        CHECK_INT(try_send(42, size + 3), MPI_ERR_RANK);   /* no such process */
        CHECK_INT(try_send(7, 1), MPI_SUCCESS);
    } else if (rank == 1) {
        int v = 0;
        MPI_Recv(&v, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        CHECK_INT(v, 7);
    }
    MPI_Errhandler eh;
    MPI_Comm_get_errhandler(MPI_COMM_WORLD, &eh);
    CHECK(eh == MPI_ERRORS_ARE_FATAL);                     /* the default is back */
    MPI_Errhandler_free(&eh);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4–L5** Save the communicator's current handler, then switch to `MPI_ERRORS_RETURN` so that an error makes `MPI_Send` return a code instead of calling the fatal handler. With the starter's default handler, the send to a non-existent rank aborted the whole job before `MPI_Error_class` was ever reached.
- **L6** For an invalid destination, the send fails immediately with an error code of class `MPI_ERR_RANK`; for a valid one it succeeds as usual.
- **L7–L8** Restore the previous handler: other code (and the test) relies on the default. `MPI_Comm_get_errhandler` returned a new reference to the handler, which must be freed (freeing a predefined handler is allowed and harmless).
- **L10** Error codes can carry implementation-specific detail; the **class** is the portable part, so compare classes.
- In real code, a cleaner approach is a duplicate communicator with its own handler (`MPI_Comm_dup` + `MPI_Comm_set_errhandler`) for the operations that should return errors, which leaves `MPI_COMM_WORLD` untouched and is safe if other threads use it at the same time.
:::

:::exercise Your own error class and message
A library wants its own error class, with one error code meaning "solver diverged" whose `MPI_Error_string` is exactly `"solver diverged"`. `make_diverged_code()` must create the class and the code, attach the string, and return the code. The starter's code has no message. Fix it.
```c starter
#include <mpi.h>
int make_diverged_code(void) {
    int cls, code;
    MPI_Add_error_class(&cls);
    MPI_Add_error_code(cls, &code);
    return code;
}
```
```c solution
#include <mpi.h>
int make_diverged_code(void) {
    int cls, code;
    MPI_Add_error_class(&cls);                         /* a new class for this library ... */
    MPI_Add_error_code(cls, &code);                    /* ... and a code in it */
    MPI_Add_error_string(code, "solver diverged");     /* what MPI_Error_string will report */
    return code;
}
```
```c tests
// mpirun -np 2
#include <string.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    int code = make_diverged_code();
    char msg[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(code, msg, &len);
    CHECK(strcmp(msg, "solver diverged") == 0);
    CHECK_INT(len, 15);
    int cls;
    MPI_Error_class(code, &cls);
    CHECK(cls != MPI_SUCCESS && cls != code);          /* its own class, distinct from the code */
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** `MPI_Add_error_class` creates a new error class (an integer beyond `MPI_ERR_LASTCODE`).
- **L5** `MPI_Add_error_code` creates an error code belonging to that class; a library can create several codes per class for more specific errors.
- **L6** `MPI_Add_error_string` associates the text that `MPI_Error_string` returns for the code; without it the message is empty or generic, as in the starter. Codes and strings are local to the process; libraries call these functions on every process (typically at initialisation) so that all processes agree.
- A library then reports the error through the communicator's error handler with `MPI_Comm_call_errhandler(comm, code)`, so the application handles library errors and MPI errors in the same way.
:::

## 22.3 The profiling interface (PMPI)

Every MPI function `MPI_Xxx` is also available as **`PMPI_Xxx`**, with identical behaviour. This name shift lets a tool **intercept** MPI calls without changing the application: the tool defines its own `MPI_Send`, which records whatever it wants and calls `PMPI_Send` to do the real work. Linked before the MPI library (or preloaded with `LD_PRELOAD` for shared libraries), the tool's version is the one the application calls:

```c norun
/* libmyprof.so: count bytes sent by MPI_Send */
static long long bytes_sent;
int MPI_Send(const void *buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm) {
    int size;
    PMPI_Type_size(type, &size);
    bytes_sent += (long long)count * size;
    return PMPI_Send(buf, count, type, dest, tag, comm);        /* the real send */
}
int MPI_Finalize(void) {
    printf("this process sent %lld bytes\n", bytes_sent);
    return PMPI_Finalize();
}
```

```bash norun
mpicc -shared -fPIC -o libmyprof.so myprof.c
LD_PRELOAD=./libmyprof.so mpirun -np 64 ./app        # no recompilation of the app
```

All MPI profilers and tracers are built this way: **mpiP** (lightweight statistics: time per call site), **IPM**, **Score-P** (profiles and traces for Scalasca, Vampir, Cube), **TAU**, **HPCToolkit**, Intel Trace Analyzer, Darshan (for I/O, Module 21). Since MPI-4 there is also a **QMPI** proposal for stacking several tools. The project of this module builds a small profiler with the same structure. (The course's in-browser MPI provides only the `MPI_` names, so the project wraps the calls with C macros instead of PMPI symbols; on a real system the same code becomes a PMPI library by renaming.)

`MPI_Pcontrol(level, …)` is a no-op in MPI itself; profilers interpret it, e.g. to switch profiling off and on around phases (`MPI_Pcontrol(0)` / `MPI_Pcontrol(1)`).

## 22.4 The tool information interface (MPI_T)

**MPI_T** (MPI-3) lets tools and applications look inside the implementation:

- **Control variables** (cvars): the implementation's tunable parameters (eager limits, algorithm selection for collectives, buffer sizes…), which can be listed, read and sometimes set at run time: `MPI_T_init_thread`, `MPI_T_cvar_get_num`, `MPI_T_cvar_get_info`, `MPI_T_cvar_handle_alloc`, `MPI_T_cvar_read`/`write`.
- **Performance variables** (pvars): internal counters and timers (unexpected-message queue length, bytes sent per protocol, time waiting in matching…), read in sessions: `MPI_T_pvar_session_create`, `MPI_T_pvar_start`, `MPI_T_pvar_read`.
- **Events** (MPI-4): callbacks for internal events.

Names and meanings of the variables are implementation-specific (`ompi_info --all` and MPICH's `mpivars` list them). The usual way to set cvars remains environment variables (`OMPI_MCA_…`, `MPIR_CVAR_…`); MPI_T matters for tools and autotuners.

## 22.5 Info objects and assertions

`MPI_Info` objects carry string key–value hints to many MPI calls: window and file creation (Modules 20–21), `MPI_Comm_dup_with_info`, `MPI_Comm_set_info`, spawn. `MPI_Info_create`, `MPI_Info_set(info, key, value)`, `MPI_Info_get_string` (MPI-4; `MPI_Info_get` is deprecated), `MPI_Info_free`. Implementations ignore keys they don't understand.

MPI-4 standardised **assertions** on communicators, promises that let the implementation optimise message matching:

| Key (value `"true"`) | Promise |
|---|---|
| `mpi_assert_no_any_tag` | no receive on this communicator uses `MPI_ANY_TAG` |
| `mpi_assert_no_any_source` | no receive uses `MPI_ANY_SOURCE` |
| `mpi_assert_exact_length` | receive buffers always match the message length exactly |
| `mpi_assert_allow_overtaking` | messages need not be received in order (non-overtaking is not required) |

`MPI_Info_env` holds information about how the program was started (command, number of processes requested, host, …).

## 22.6 Versions and portability

- Compile-time: `MPI_VERSION` and `MPI_SUBVERSION` macros (e.g. 3 and 1 for MPI-3.1); test with `#if MPI_VERSION >= 3` before using newer functions.
- Run-time: `MPI_Get_version(&version, &subversion)`; `MPI_Get_library_version(buf, &len)` returns the implementation and version string (log it at startup; it saves hours when results differ between systems).
- Implementation extensions are prefixed `MPIX_` (e.g. `MPIX_Query_cuda_support` in Open MPI and MPICH for GPU-aware MPI, Module 23).
- MPI-5.0 (2025) defines a standard **ABI**: compiled programs will be able to switch MPI implementations without recompiling, once implementations ship it.

:::exercise Compare versions correctly
`version_at_least(major, minor)` must return 1 if the MPI library's standard version (from `MPI_Get_version`) is at least major.minor. The starter compares the two components separately, which is wrong. Fix it.
```c starter
#include <mpi.h>
int version_at_least(int major, int minor) {
    int v, s;
    MPI_Get_version(&v, &s);
    return v >= major && s >= minor;
}
```
```c solution
#include <mpi.h>
int version_at_least(int major, int minor) {
    int v, s;
    MPI_Get_version(&v, &s);
    return v > major || (v == major && s >= minor);     /* lexicographic: major first */
}
```
```c tests
// mpirun -np 1
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    CM_RANK(0);
    int v, s;
    MPI_Get_version(&v, &s);
    CHECK(version_at_least(v, s));                     /* the exact version */
    CHECK(version_at_least(v, 0));
    CHECK(version_at_least(1, 9));                     /* every MPI >= 2.0 is at least 1.9 */
    CHECK(version_at_least(3, 1) == (v > 3 || (v == 3 && s >= 1)));
    CHECK(!version_at_least(v + 1, 0));
    CHECK(!version_at_least(v, s + 1));
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** `MPI_Get_version` returns the version of the MPI **standard** the library implements (e.g. 3 and 1, or 4 and 0), which, unlike the `MPI_VERSION` macro, reflects the library actually linked at run time.
- **L5** Versions compare lexicographically: a higher major version wins regardless of the minor; only for equal major versions does the minor decide. The starter required both components to be large enough, so for a 4.0 library it answered "no" to "at least 3.1" and "at least 1.9".
:::

## 22.7 Dynamic processes

MPI-2 added the ability to start processes at run time: **`MPI_Comm_spawn(command, argv, maxprocs, info, root, comm, &intercomm, errcodes)`** starts new processes running `command`, and returns an intercommunicator (Module 19.7) connecting the parents with the children; the children find it with `MPI_Comm_get_parent`. `MPI_Comm_spawn_multiple` starts several different programs. **`MPI_Open_port` / `MPI_Comm_accept` / `MPI_Comm_connect`** (with `MPI_Publish_name`/`MPI_Lookup_name`) connect two independently started MPI jobs, client–server style. Uses: coupling codes, master–worker with a varying number of workers, malleable jobs. Support on batch systems varies (the spawned processes need resources from the allocation), so check before designing around it. MPI-4 sessions (Module 19.8) are a related step towards dynamic resource management.

## 22.8 Other languages

- **Fortran**: the `mpi_f08` module (since MPI-3) gives type-safe bindings with derived types (`type(MPI_Comm)`), optional `ierror` arguments and correct handling of nonblocking buffers (`ASYNCHRONOUS`). Use it in new Fortran code (the old `include 'mpif.h'` is deprecated).
- **C++**: the C++ bindings were removed in MPI-3; C++ programs call the C API (or use wrappers such as Boost.MPI or MPL).
- **Python**: **mpi4py** wraps almost all of MPI, with fast paths for buffer objects (NumPy arrays): `comm.Send(array, dest=1)` (upper case, buffer-based, near-C speed) and `comm.send(obj, dest=1)` (lower case, pickles any Python object, convenient but slower). It's widely used for workflow orchestration, data analysis and prototyping; launched with `mpirun -n 4 python script.py`.
- **Julia** (MPI.jl), **Rust** (rsmpi), **R** (Rmpi, pbdMPI) and Java bindings also exist.

```python norun
from mpi4py import MPI
import numpy as np
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
local = np.full(1000, rank, dtype='d')
total = np.empty_like(local)
comm.Allreduce(local, total, op=MPI.SUM)       # buffer-based: no pickling
if rank == 0:
    print(total[0])
```

## 22.9 Large counts

Classic MPI counts are `int`, so one call can move at most 2³¹ − 1 elements. With 8-byte elements that's 16 GiB, increasingly reachable on nodes with hundreds of GB. Solutions: **MPI-4 large-count functions** with the `_c` suffix and `MPI_Count` arguments (`MPI_Send_c`, `MPI_Allreduce_c`, `MPI_Type_contiguous_c`, `MPI_Get_count_c`, …); or a derived datatype as the unit (send 4 elements of a 2³⁰-double contiguous type); or splitting the transfer into chunks. Displacements in files and windows are already 64-bit (`MPI_Offset`, `MPI_Aint`).

## 22.10 Launching, debugging and checking MPI programs

**Launching**: `mpirun`/`mpiexec -n P ./app` (the standard specifies `mpiexec`), or the batch system's launcher (`srun` under Slurm). Placement options matter for performance: `--map-by`, `--bind-to` (Open MPI), `-ppn` (MPICH/Intel MPI), `--cpu-bind` (Slurm); Module 23 covers them for hybrid runs. `--report-bindings` (Open MPI) shows where each process landed.

**Output**: prefix every line with the rank (`mpirun --tag-output`, or `printf("[%d] …")`), and remember that output from different processes is interleaved arbitrarily (Module 14).

**Debuggers**:

- **gdb per process**: `mpirun -np 2 xterm -e gdb ./app` (a window per process); or let processes wait at startup in a loop until you attach (`gdb -p PID`) and change a variable; for a hang, attach to the stuck processes (`gdb -p`, then `bt` in each) to see which call each rank is in.
- Parallel debuggers: **Linaro DDT** (formerly Arm Forge) and **TotalView** show all processes at once, with per-rank stacks and message queues; **STAT** (Stack Trace Analysis Tool) merges stack traces of thousands of hung processes into a tree, so the odd one out stands out.

**Correctness tools**:

- **MUST** (RWTH Aachen) checks MPI usage at run time: type mismatches, deadlocks (including potential ones that didn't happen in this run because of buffering), leaked requests and communicators, collective argument mismatches, buffer overlaps.
- **Sanitizers** (`-fsanitize=address,undefined`) and **valgrind** (with the MPI wrappers of `libmpiwrap`) find memory errors in buffers passed to MPI.
- **ThreadSanitizer** with `MPI_THREAD_MULTIPLE` programs (needs an instrumented MPI or tolerates false positives).
- The `MPI_Send` → `MPI_Ssend` trick (Module 15.4) for unsafe buffering assumptions.

**A checklist of common MPI bugs** (most covered in earlier modules):

| Symptom | Usual causes |
|---|---|
| hang | unmatched send/receive (tag, source, communicator), exchange deadlock beyond the eager limit, collective missing on some ranks or in a different order, waiting on a request that was never started |
| wrong results | reading a receive buffer before completion, modifying a send buffer before completion, type signature mismatch (`MPI_INT` vs `MPI_FLOAT`), wrong displacements in derived types (padding), reduction order differences, `MPI_IN_PLACE` misuse |
| crash in MPI | buffer too small (truncation), out-of-range rank, freed or uninitialised handles, stack buffers out of scope with pending requests |
| slow | many small messages (latency), load imbalance (shows up as waiting time in MPI), unexpected-message overload, no overlap without progress, independent instead of collective I/O, poor process placement |
| works with N processes, fails with M | hard-coded sizes, divisibility assumptions, rank 0 doing different work, integer overflow of offsets |

## Review quiz

:::quiz single
A program requests `MPI_THREAD_MULTIPLE` and gets `provided = MPI_THREAD_SERIALIZED`. What may it do?
- [ ] Call MPI concurrently from several threads anyway
- [x] Call MPI from any thread, as long as no two calls happen at the same time
- [ ] Only call MPI from the main thread
- [ ] Nothing: it must abort
> SERIALIZED allows any thread to call, one at a time. Whether that's enough depends on the program; if it needs MULTIPLE, it must abort or add its own locking.
:::

:::quiz multi
Which statements about MPI error handlers are true?
- [x] The default for communicators is `MPI_ERRORS_ARE_FATAL`
- [x] The default for files is `MPI_ERRORS_RETURN`
- [x] Error classes, not error codes, should be compared for portability
- [ ] With `MPI_ERRORS_RETURN`, MPI guarantees full recovery after any error
- [x] A custom handler can print context or write an emergency checkpoint before aborting
> Recovery after errors is limited; process failures need ULFM-style extensions.
:::

:::quiz single
How does a PMPI-based profiler intercept `MPI_Send` without changing the application's source?
- [ ] By patching the MPI library binary
- [x] By defining its own `MPI_Send` that records data and calls `PMPI_Send`, linked or preloaded before the MPI library
- [ ] By running the application in a debugger
- [ ] Through the MPI_T interface
> Every MPI function exists under both names; the tool takes the MPI_ name and forwards to the PMPI_ one.
:::

:::quiz multi
What can the MPI_T interface provide?
- [x] A list of the implementation's tunable parameters (control variables)
- [x] Internal performance counters such as unexpected-queue lengths (performance variables)
- [ ] Portable names for all eager limits across implementations
- [x] Callbacks for internal events (MPI-4)
> Variable names and meanings are implementation-specific; the interface for discovering them is standard.
:::

:::quiz single
What does the info key `mpi_assert_no_any_source = true` on a communicator promise?
- [ ] That no process will send to `MPI_ANY_SOURCE`
- [x] That no receive on this communicator will use `MPI_ANY_SOURCE`, which lets the implementation simplify matching
- [ ] That messages arrive in order
- [ ] That the communicator has only one process
> Assertions are promises from the program; breaking them makes it erroneous.
:::

:::quiz multi
In mpi4py, what is the difference between `comm.Send(buf, …)` and `comm.send(obj, …)`?
- [x] `Send` transfers a buffer (e.g. a NumPy array) directly, at near-C speed
- [x] `send` pickles an arbitrary Python object, which is convenient but slower
- [ ] `send` is nonblocking
- [ ] They are identical aliases
> The upper-case methods are the buffer interface, the lower-case ones the object interface.
:::

:::quiz single
A 4096-process job hangs. Which tool is designed to show quickly which processes are in which call?
- [ ] Valgrind
- [x] STAT (or a parallel debugger showing merged stack traces)
- [ ] Darshan
- [ ] mpiP
> STAT merges thousands of stack traces into equivalence classes; the processes stuck somewhere unusual stand out.
:::

:::quiz multi
Which bugs can MUST detect that a normal run may not reveal?
- [x] A potential deadlock that didn't happen because messages were buffered
- [x] A type signature mismatch between send and receive
- [x] Requests that are never completed
- [ ] A slow algorithm
> MUST checks the semantics of MPI usage at run time, independent of whether this run happened to work.
:::

:::quiz single
A program needs to send 3 × 10⁹ doubles in one message. Which is a correct approach?
- [ ] `MPI_Send(buf, 3000000000, MPI_DOUBLE, …)`
- [x] `MPI_Send_c(buf, 3000000000, MPI_DOUBLE, …)` (MPI-4), or a contiguous derived type of 10⁹ doubles sent with count 3
- [ ] Split it into 3 × 10⁹ messages of one double
- [ ] It's impossible in MPI
> The classic count is an int; large-count functions or a larger unit type solve it.
:::

:::quiz single
Why should a program log the output of `MPI_Get_library_version` at startup?
- [ ] It's required by the standard
- [x] So that results, performance differences and bugs can later be tied to the exact MPI implementation and version used
- [ ] It initialises the library
- [ ] It enables profiling
> When results or performance differ between systems, the MPI library is one of the first things to compare.
:::

## Challenge questions

1. **FUNNELED inside a parallel region.** In a hybrid code with `MPI_THREAD_FUNNELED`, the threads of each process compute partial sums in an OpenMP parallel region, and the global sum is needed by all threads afterwards, inside the same region. Write the pattern and explain each synchronisation.

:::answer Answer
```c norun
#pragma omp parallel
{
    double mine = compute_part();
    #pragma omp atomic
    local += mine;                       /* combine the threads' parts (or use a reduction) */
    #pragma omp barrier                  /* 1. all contributions are in `local` */
    #pragma omp masked                   /* 2. only the main thread calls MPI (FUNNELED) */
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    #pragma omp barrier                  /* 3. everyone waits for the result */
    use(global);                         /* all threads read the global value */
}
```
Barrier 1 ensures that `local` is complete before the main thread sends it. `masked` (`master` in older OpenMP) restricts the call to the main thread (thread 0), as FUNNELED requires; `single` would be wrong because it may pick another thread. `masked` has no implied barrier, so barrier 3 is needed to make the other threads wait for `global` (and makes its value visible to them). With `MPI_THREAD_SERIALIZED`, `single` would be acceptable (any one thread), and its implied barrier would replace barrier 3.
:::

2. **Interpreting a profile.** A profile of a 512-process run shows 35 % of the time in `MPI_Allreduce` on average, with a minimum of 5 % and a maximum of 60 % over the ranks, and the reductions are of 8 bytes. What is the most likely problem, and how do you confirm it?

:::answer Answer
An 8-byte allreduce on 512 processes costs a few tens of microseconds; 35 % of the run is far more than its latency. The huge spread (5 % to 60 %) indicates **load imbalance**: the allreduce is where processes that finished their computation early **wait** for the slow ones (the slowest show the least time in MPI, 5 %). The time is attributed to MPI but caused by the computation. Confirm by timing the compute phase per rank (or inserting a barrier before the allreduce and timing it separately: the waiting moves into the barrier and the allreduce itself becomes cheap), or with a trace (Vampir, Score-P) that shows the late arrivals. The fix is in the decomposition or load balancing (Module 25), not in MPI. This module's project shows the same effect with a deliberate imbalance.
:::

3. **A PMPI wrapper that measures waiting.** How could a PMPI tool estimate how much of the time spent in `MPI_Allreduce` is waiting for other processes rather than communication?

:::answer Answer
In the wrapper, call `PMPI_Barrier(comm)` before `PMPI_Allreduce` and time the two separately: the barrier time is (mostly) waiting for the slowest process to arrive, the allreduce time after it is the actual collective cost. (This changes the program's timing slightly, so it's an analysis mode, not a production setting.) Alternatively, record a timestamp when each process enters the collective and compare entry times across processes (with synchronised clocks, `MPI_WTIME_IS_GLOBAL`, or offline clock correction as tracers do): the difference between a process's entry and the last process's entry is its waiting time. Scalasca automates exactly this "wait state" analysis on traces ("wait at N×N", "late sender", "late broadcast").
:::

## Plan your project: an MPI profiler

Build a small profiler that measures, for each of `MPI_Send`, `MPI_Recv`, `MPI_Sendrecv`, `MPI_Allreduce`, `MPI_Bcast` and `MPI_Barrier`: the number of calls, the bytes sent and the time spent, on every process; and at the end prints a table with totals and the minimum, average and maximum time per function over the processes, and the fraction of time each process spent in MPI. Apply it, without changing the application's code, to a 1-D diffusion program in which rank 0 has 50 % more points than the others.

**Design decisions**

- For each wrapped function, write a function with the same signature that reads `MPI_Wtime`, calls the real function, and adds the elapsed time, call count and bytes (`count × MPI_Type_size`) to per-function counters.
- Make the application call the wrappers through `#define MPI_Send prof_Send` etc., placed **after** the wrappers (which must call the real functions) and **before** the application. With a real MPI library you would instead name the wrappers `MPI_Send` and call `PMPI_Send`, compile them into a library and link or preload it: the application wouldn't even be recompiled.
- The report is collective: reduce the per-function times with `MPI_MIN`, `MPI_MAX` and `MPI_SUM`, sum calls and bytes, and gather each process's MPI-time fraction; it uses the real (unwrapped) MPI functions.
- Count bytes only for operations that actually send (an `MPI_Sendrecv` to `MPI_PROC_NULL` sends nothing).

**Milestones**: (1) one wrapper and a counter; (2) all six wrappers and the macros; (3) the report; (4) the application with balanced work, then with the imbalance; (5) interpret the per-rank MPI fractions.

**Extensions**: per-call-site statistics (pass `__FILE__` and `__LINE__` through the macros, as mpiP does with call stacks); a histogram of message sizes; measure waiting time separately by timing a barrier before each collective (Challenge question 3); turn it into a real PMPI library on a system with MPI and try it on another program with `LD_PRELOAD`.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

/* ===== a small MPI profiler: the same idea as a PMPI tool, done with wrappers and macros ===== */
enum { P_SEND, P_RECV, P_SENDRECV, P_ALLREDUCE, P_BCAST, P_BARRIER, P_N };
static const char *pname[P_N] = {"MPI_Send", "MPI_Recv", "MPI_Sendrecv", "MPI_Allreduce", "MPI_Bcast",
                                 "MPI_Barrier"};
static long pcalls[P_N];
static double ptime[P_N];
static double pbytes[P_N];
static double prof_t0;

static void rec(int id, double t0, double bytes) {
    ptime[id] += MPI_Wtime() - t0;
    pcalls[id]++;
    pbytes[id] += bytes;
}
static double nbytes(int count, MPI_Datatype t) {
    int s;
    MPI_Type_size(t, &s);
    return (double)count * s;
}
static int prof_Send(const void *b, int n, MPI_Datatype t, int d, int tag, MPI_Comm c) {
    double t0 = MPI_Wtime();
    int r = MPI_Send(b, n, t, d, tag, c);
    rec(P_SEND, t0, nbytes(n, t));
    return r;
}
static int prof_Recv(void *b, int n, MPI_Datatype t, int s, int tag, MPI_Comm c, MPI_Status *st) {
    double t0 = MPI_Wtime();
    int r = MPI_Recv(b, n, t, s, tag, c, st);
    rec(P_RECV, t0, 0);
    return r;
}
static int prof_Sendrecv(const void *sb, int sn, MPI_Datatype st, int d, int stag, void *rb, int rn,
                         MPI_Datatype rt, int s, int rtag, MPI_Comm c, MPI_Status *status) {
    double t0 = MPI_Wtime();
    int r = MPI_Sendrecv(sb, sn, st, d, stag, rb, rn, rt, s, rtag, c, status);
    rec(P_SENDRECV, t0, d == MPI_PROC_NULL ? 0 : nbytes(sn, st));
    return r;
}
static int prof_Allreduce(const void *sb, void *rb, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    double t0 = MPI_Wtime();
    int r = MPI_Allreduce(sb, rb, n, t, op, c);
    rec(P_ALLREDUCE, t0, nbytes(n, t));
    return r;
}
static int prof_Bcast(void *b, int n, MPI_Datatype t, int root, MPI_Comm c) {
    double t0 = MPI_Wtime();
    int r = MPI_Bcast(b, n, t, root, c);
    rec(P_BCAST, t0, nbytes(n, t));
    return r;
}
static int prof_Barrier(MPI_Comm c) {
    double t0 = MPI_Wtime();
    int r = MPI_Barrier(c);
    rec(P_BARRIER, t0, 0);
    return r;
}
static void prof_start(void) { prof_t0 = MPI_Wtime(); }
static void prof_report(void) {                       /* collective: every process calls it */
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double total = MPI_Wtime() - prof_t0, tmin[P_N], tmax[P_N], tsum[P_N], bsum[P_N], mpi = 0;
    long csum[P_N];
    for (int k = 0; k < P_N; k++) mpi += ptime[k];
    double frac = mpi / total;
    MPI_Reduce(ptime, tmin, P_N, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(ptime, tmax, P_N, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(ptime, tsum, P_N, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(pbytes, bsum, P_N, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(pcalls, csum, P_N, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double *all = malloc(size * sizeof(double));
    MPI_Gather(&frac, 1, MPI_DOUBLE, all, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("\n%-14s %8s %10s %9s %9s %9s\n", "call", "calls", "MB sent", "min s", "avg s", "max s");
        for (int k = 0; k < P_N; k++)
            if (csum[k])
                printf("%-14s %8ld %10.2f %9.4f %9.4f %9.4f\n", pname[k], csum[k], bsum[k] / 1e6,
                       tmin[k], tsum[k] / size, tmax[k]);
        printf("time in MPI per rank:");
        for (int r = 0; r < size; r++) printf(" %.0f%%", 100 * all[r]);
        printf("  (wall time %.3f s on rank 0)\n", total);
    }
    free(all);
}
#define MPI_Send      prof_Send
#define MPI_Recv      prof_Recv
#define MPI_Sendrecv  prof_Sendrecv
#define MPI_Allreduce prof_Allreduce
#define MPI_Bcast     prof_Bcast
#define MPI_Barrier   prof_Barrier
/* ===== end of the profiler; the application below is unchanged by it ===== */

/* application: explicit 1-D diffusion with a residual check every 10 steps;
   rank 0 has 50% more points than the others (a deliberate load imbalance) */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    prof_start();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int params[2] = {0, 0};                           /* {points per rank, steps} */
    if (rank == 0) { params[0] = 200000; params[1] = 400; }
    MPI_Bcast(params, 2, MPI_INT, 0, MPI_COMM_WORLD);
    int n = rank == 0 ? params[0] * 3 / 2 : params[0];
    double *u = calloc(n + 2, sizeof(double)), *v = calloc(n + 2, sizeof(double));
    for (int i = 1; i <= n; i++) u[i] = sin(0.001 * (i + rank * params[0]));
    int left = rank > 0 ? rank - 1 : MPI_PROC_NULL, right = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    double res = 0;
    for (int s = 0; s < params[1]; s++) {
        MPI_Sendrecv(&u[1], 1, MPI_DOUBLE, left, 0, &u[n + 1], 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&u[n], 1, MPI_DOUBLE, right, 1, &u[0], 1, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double loc = 0;
        for (int i = 1; i <= n; i++) {
            v[i] = u[i] + 0.25 * (u[i - 1] - 2 * u[i] + u[i + 1]);
            loc += fabs(v[i] - u[i]);
        }
        double *t = u; u = v; v = t;
        if (s % 10 == 9) MPI_Allreduce(&loc, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    /* send each rank's final first value to rank 0, point to point */
    if (rank == 0) {
        double first[64];
        first[0] = u[1];
        for (int r = 1; r < size; r++) MPI_Recv(&first[r], 1, MPI_DOUBLE, r, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("residual after %d steps: %.6e; first values:", params[1], res);
        for (int r = 0; r < size; r++) printf(" %.6f", first[r]);
        printf("\n");
    } else {
        MPI_Send(&u[1], 1, MPI_DOUBLE, 0, 9, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    prof_report();
    free(u); free(v);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L8–L14** One counter slot per wrapped function: calls, accumulated time, bytes sent; and the start time of the profile.
- **L16–L20** Record one call: elapsed time since `t0`, one more call, the bytes.
- **L21–L25** The size of a message in bytes: element count × `MPI_Type_size` (the data size of the datatype, without holes).
- **L26–L31** The wrapper pattern: same signature as `MPI_Send`, read the clock, call the real function (at this point `MPI_Send` still means the library function: the macros come later), record, return the real return code unchanged. A PMPI tool looks exactly like this, with `MPI_Send` as its name and `PMPI_Send` inside.
- **L32–L62** The same for the other five functions. Receives count no bytes sent; a `MPI_Sendrecv` whose destination is `MPI_PROC_NULL` sends nothing.
- **L64–L78** The report, collective over `MPI_COMM_WORLD`. The fraction of wall time this process spent inside the wrapped calls; per-function minimum, maximum and sum of times over processes; total calls and bytes; and every process's MPI fraction gathered to rank 0. These calls aren't wrapped (the macros are defined after this function), so the report doesn't profile itself.
- **L79–L88** Rank 0 prints one line per function that was used, and the per-rank MPI fractions.
- **L91–L96** From here on, the application's calls to these six functions go to the wrappers. Nothing below this line knows it is being profiled.
- **L102–L103** Start the profile right after `MPI_Init`.
- **L107–L110** Rank 0 sets the parameters and broadcasts them; then rank 0 takes 300 000 points and every other rank 200 000: rank 0 has 1.5 times the work of the others. (The values don't form one consistent global domain; this is a stand-in for an application with a load imbalance.)
- **L115–L125** The time loop: two halo exchanges with `MPI_Sendrecv`, the update of the local points (with a local residual), and every 10 steps an allreduce of the residual: 800 `MPI_Sendrecv` and 40 `MPI_Allreduce` calls per process.
- **L127–L136** Each rank sends its first value to rank 0 with a plain send/receive, so that point-to-point calls show up in the profile too.
- **L137–L138** A barrier, then the report.

**Output on the course runner**

```text
residual after 400 steps: 1.575845e-01; first values: 0.001000 -0.931538 -0.851359 0.043179

call              calls    MB sent     min s     avg s     max s
MPI_Send              3       0.00    0.0000    0.0000    0.0000
MPI_Recv              3       0.00    0.0000    0.0000    0.0001
MPI_Sendrecv       3200       0.02    0.9454    1.0963    1.1994
MPI_Allreduce       160       0.00    0.0173    0.0495    0.0899
MPI_Bcast             4       0.00    0.0000    0.0002    0.0009
MPI_Barrier           4       0.00    0.0000    0.0004    0.0011
time in MPI per rank: 65% 82% 81% 80%  (wall time 1.492 s on rank 0)
```

**Reading the table.** The application made exactly the calls we expect: 4 processes × 800 `MPI_Sendrecv` = 3200, 4 × 40 `MPI_Allreduce` = 160, one broadcast and one barrier per process, and 3 sends and 3 receives for the final values. The bytes are tiny (16 kB of halo data in total): this program is not limited by bandwidth. Yet the processes spend most of their time in MPI.

**Waiting, not communicating.** The halo messages are 8 bytes each; transferring them takes microseconds. The time attributed to `MPI_Sendrecv` is time spent **waiting** for a neighbour that hasn't reached its matching call yet. Rank 0, with 50 % more points, is the slowest process and spends the **least** time in MPI (65 %): it is the one the others wait for. With one core per process, the other ranks would spend about a third of their time waiting (1 − 1/1.5), and that is what a run with 2 processes on the dedicated 2-core machine shows: rank 0 spends 2 % of its time in MPI and rank 1 28 %. On the runner (and with 4 processes on 2 cores on the test machine: 35 %, 68 %, 66 %, 62 %), oversubscription adds more waiting on top, because a process that is descheduled also delays its neighbours.

**The lesson.** A profile that shows a lot of time in MPI does not mean the communication is slow. Look at the spread between ranks: a large min–max spread in the time per call, with the most-loaded rank showing the least MPI time, is the signature of load imbalance. The cure is to balance the work (Module 25), not to tune MPI. Tools like mpiP report this spread by default for exactly this reason, and Scalasca identifies the waiting explicitly ("late sender", "wait at collective").
:::
