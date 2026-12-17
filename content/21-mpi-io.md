---
title: "MPI VIII: Parallel I/O with MPI-IO"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★☆ Important
time: 10 h
summary: Reading and writing one shared file from many processes. Why I/O becomes a bottleneck and the classic approaches (one file per process, funnelling through rank 0, true parallel I/O); parallel file systems (Lustre, GPFS, striping); opening and closing files, access modes, MPI_File_set_size and deleting; explicit offsets (MPI_File_read_at/write_at), individual file pointers (seek) and the shared file pointer (write_shared, write_ordered); file views - displacement, etype and filetype - for non-contiguous access with derived datatypes (subarrays of a global array); independent versus collective I/O (the _all calls), two-phase I/O and data sieving, and why collective I/O is usually much faster; nonblocking and split collective I/O; consistency semantics, MPI_File_sync and atomic mode; data representations (native, internal, external32); hints (striping, collective buffering); higher-level libraries (HDF5, NetCDF, ADIOS2). Project - checkpoint and restart of a 2-D block-distributed array in a single file, restart with a different decomposition, plus an ordered log file.
---

A simulation running on thousands of processes has to write results (checkpoints for restarting, snapshots for analysis) and read inputs (meshes, initial conditions, previous checkpoints). Done naively, I/O can easily take longer than the computation. **MPI-IO**, part of MPI since MPI-2, lets all processes read and write a **single shared file** in parallel, describing which parts each process accesses with the same derived datatypes used for communication, and letting the library optimise the access pattern as a whole.

## 21.1 Three ways to do parallel I/O

1. **Funnel through one process**: gather everything to rank 0, which writes a normal file. Simple and portable, but rank 0's memory and its single stream to the file system limit size and speed: O(P) time, and impossible once the data doesn't fit in one node's memory.
2. **One file per process** ("N-N"): each process writes its own file with ordinary C I/O. Fast at moderate scale, but the result is P files tied to the decomposition: restarting on a different number of processes or analysing the data needs a conversion step, and with 100 000 processes the file system's metadata servers (creating, opening and stat-ing 100 000 files at once) become the bottleneck.
3. **One shared file, written in parallel** ("N-1"): every process writes its part of a single file, whose layout is independent of the number of processes. This is what MPI-IO (and HDF5/NetCDF on top of it) provide.

**Parallel file systems** such as Lustre, IBM Storage Scale (GPFS) and BeeGFS make option 3 fast: a file is **striped** over many storage servers (in Lustre: object storage targets, OSTs) in blocks of the **stripe size** (typically 1 MiB), so that different parts of the file can be read and written concurrently. Performance depends on access patterns: large, contiguous, stripe-aligned accesses are fast; many small, scattered ones, or many processes writing within the same stripe (lock contention), are slow. Much of MPI-IO's value lies in turning the latter into the former.

## 21.2 Opening, closing and basic access

```c norun
MPI_File fh;
MPI_File_open(comm, "out.dat", MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);   /* collective */
...
MPI_File_close(&fh);                                                                      /* collective */
```

`MPI_File_open` is **collective** over `comm`; all processes pass the same file name and mode. Access modes (combined with `|`): `MPI_MODE_RDONLY`, `MPI_MODE_WRONLY`, `MPI_MODE_RDWR` (exactly one of these), `MPI_MODE_CREATE`, `MPI_MODE_EXCL` (fail if it exists), `MPI_MODE_APPEND`, `MPI_MODE_DELETE_ON_CLOSE`, `MPI_MODE_UNIQUE_OPEN`, `MPI_MODE_SEQUENTIAL`. Note that there is **no truncate flag**: opening an existing file with `MPI_MODE_CREATE` keeps its old contents and size; call `MPI_File_set_size(fh, 0)` (collective) to truncate it. `MPI_File_delete(name, info)` removes a file; `MPI_File_get_size`, `MPI_File_preallocate` and `MPI_File_set_size` query and change the size.

By default, I/O errors **return** error codes (the default error handler for files is `MPI_ERRORS_RETURN`, unlike communicators): check the return value of `MPI_File_open`, or set `MPI_File_set_errhandler(MPI_FILE_NULL, MPI_ERRORS_ARE_FATAL)` before opening.

**Three ways to say where to read or write**:

| Positioning | Independent | Collective |
|---|---|---|
| explicit offset | `MPI_File_read_at`, `MPI_File_write_at` | `…_at_all` |
| individual file pointer | `MPI_File_read`, `MPI_File_write` (+ `MPI_File_seek`) | `…_all` |
| shared file pointer | `MPI_File_read_shared`, `MPI_File_write_shared` | `MPI_File_read_ordered`, `MPI_File_write_ordered` |

- **Explicit offsets**: the offset (type `MPI_Offset`, 64-bit) is given in each call; no state. Thread-safe and the most common choice.
- **Individual file pointers**: each process has its own pointer, advanced by its reads and writes; `MPI_File_seek(fh, offset, MPI_SEEK_SET|CUR|END)` moves it.
- **Shared file pointer**: one pointer shared by all processes; each `write_shared` appends at the current position in some order (useful for logs, but serialised and slow); `write_ordered` (collective) writes in **rank order**, like `MPI_Exscan` of the sizes followed by `write_at_all`.

Offsets are in **bytes** when no view is set (and in units of the view's etype otherwise, section 21.3). A typical first program: each process writes its block of a 1-D array at its own offset:

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

#define N 5

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int mine[N];
    for (int i = 0; i < N; i++) mine[i] = 10 * rank + i;

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "array.dat", MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);                                          /* truncate */
    MPI_Offset off = (MPI_Offset)rank * N * sizeof(int);                /* bytes */
    MPI_File_write_at_all(fh, off, mine, N, MPI_INT, MPI_STATUS_IGNORE);   /* collective write */

    int back[4 * N];                                                    /* now read it all back */
    MPI_File_read_at_all(fh, 0, back, size * N, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
    if (rank == size - 1) {
        printf("file contents read by rank %d:", rank);
        for (int i = 0; i < size * N; i++) printf(" %d", back[i]);
        printf("\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) MPI_File_delete("array.dat", MPI_INFO_NULL);
    MPI_Finalize();
    return 0;
}
```

Reading what you have just written works here because both accesses are **collective** calls (which order them, section 21.6). The file is a plain binary file of 20 `int`s in the processes' native format, readable by any program, with no trace of the 4 processes that wrote it.

:::quiz single
Four processes each write 1000 doubles with `MPI_File_write_at(fh, off, buf, 1000, MPI_DOUBLE, …)` and no file view. What should `off` be on rank r so that the blocks are consecutive?
- [ ] r × 1000
- [x] r × 1000 × 8
- [ ] r × 8
- [ ] r
> Without a view, offsets count bytes.
:::

:::exercise Offsets are in bytes
Every process must write its `n` ints into a shared file so that rank r's data follows rank r − 1's: `write_my_block(fh, data, n)` (all processes have the same `n`, the file has no view). The starter's offset is wrong. Fix it.
```c starter
#include <mpi.h>
void write_my_block(MPI_File fh, const int *data, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Offset off = (MPI_Offset)rank * n;
    MPI_File_write_at_all(fh, off, data, n, MPI_INT, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void write_my_block(MPI_File fh, const int *data, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Offset off = (MPI_Offset)rank * n * sizeof(int);              /* bytes, in 64 bits */
    MPI_File_write_at_all(fh, off, data, n, MPI_INT, MPI_STATUS_IGNORE);
}
```
```c tests
// mpirun -np 4
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "ex21a.dat", MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    int d[3] = {100 * rank, 100 * rank + 1, 100 * rank + 2};
    write_my_block(fh, d, 3);
    MPI_File_close(&fh);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        FILE *fp = fopen("ex21a.dat", "rb");
        int all[12] = {0};
        size_t got = fp ? fread(all, sizeof(int), 12, fp) : 0;
        if (fp) fclose(fp);
        CHECK_INT((int)got, 3 * size);
        for (int r = 0; r < size; r++) { CHECK_INT(all[3 * r], 100 * r); CHECK_INT(all[3 * r + 2], 100 * r + 2); }
        MPI_File_delete("ex21a.dat", MPI_INFO_NULL);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5** Without a file view, the offset of the `_at` functions counts **bytes**: rank r's block starts after r blocks of n ints, i.e. at r · n · 4 bytes. The starter used r · n, so the blocks overlapped (rank 1 wrote starting at byte 3, in the middle of rank 0's first int), and the file was only 21 bytes long instead of 48.
- The cast to `MPI_Offset` (64-bit) **before** the multiplication matters for large files: `rank * n * sizeof(int)` in 32-bit arithmetic overflows above 2 GiB, which a few hundred processes writing 10 MB each easily exceed.
- **L6** A collective write: every process calls it, and the library can merge the four blocks into one large contiguous write (section 21.4).
:::

## 21.3 File views

A **view** defines which parts of the file a process "sees", so that it can access non-contiguous regions with a single call. **`MPI_File_set_view(fh, disp, etype, filetype, datarep, info)`** (collective) sets three things:

- **displacement** `disp`: the byte offset where the view begins (e.g. after a header);
- **etype** (elementary type): the unit of offsets and positioning in the view (`MPI_DOUBLE`: offsets count doubles);
- **filetype**: a datatype, made of etypes and holes, that is **tiled** repeatedly from the displacement onwards; the process sees only the etypes in the filetype, and the holes are skipped. Usually, each process gets a different filetype that selects its part of the file, and the filetypes of all processes together cover the file.

The classic use: each process owns a block of a **global multi-dimensional array** stored in row-major order in the file. Its filetype is a subarray of the global array (Module 18): `MPI_Type_create_subarray(2, global_sizes, local_sizes, starts, MPI_ORDER_C, MPI_DOUBLE, &filetype)`. Then one collective write puts the block where it belongs in the global layout, although it consists of ny separate pieces in the file:

```c norun
MPI_File_set_view(fh, header_bytes, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);
MPI_File_write_all(fh, local, 1, memtype, MPI_STATUS_IGNORE);   /* memtype: the interior of the */
                                                                /* local array, without ghosts  */
```

The memory side can be non-contiguous too (a subarray type excluding the ghost cells, as here): MPI-IO then gathers from memory and scatters into the file in one operation.

A cyclic distribution: with P processes and blocks of b elements dealt out round-robin, process r's filetype is a vector of b elements every P·b elements, resized to extent P·b, and its displacement is r·b elements. The view hides all of this: the process just writes its local array contiguously, and it lands in its slots.

The **data representation** `datarep` is `"native"` (bytes as in memory: fastest, not portable between architectures), `"internal"` (implementation-defined, portable within one MPI implementation) or `"external32"` (big-endian IEEE, portable everywhere, slower because of conversion).

:::quiz single
A file starts with a 64-byte header followed by an array of doubles. After `MPI_File_set_view(fh, 64, MPI_DOUBLE, MPI_DOUBLE, "native", MPI_INFO_NULL)`, what does `MPI_File_read_at(fh, 10, …)` read first?
- [ ] Byte 10 of the file
- [ ] Byte 74 of the file
- [x] The double at byte 64 + 10 × 8 = 144
- [ ] The 10th byte of the header
> With a view, offsets count etypes from the view's displacement.
:::

:::exercise Leave room for the header
A file starts with a 16-byte header written by rank 0. After it, every process writes its `n` doubles, rank by rank. `write_after_header(fh, x, n)` sets a view in which offsets count doubles and then writes with an explicit offset. The starter overwrites the header. Fix it.
```c starter
#include <mpi.h>
void write_after_header(MPI_File fh, const double *x, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, MPI_DOUBLE, "native", MPI_INFO_NULL);
    MPI_File_write_at_all(fh, (MPI_Offset)rank * n, x, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void write_after_header(MPI_File fh, const double *x, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_File_set_view(fh, 16, MPI_DOUBLE, MPI_DOUBLE, "native", MPI_INFO_NULL);   /* skip the header */
    MPI_File_write_at_all(fh, (MPI_Offset)rank * n, x, n, MPI_DOUBLE, MPI_STATUS_IGNORE);  /* in doubles */
}
```
```c tests
// mpirun -np 3
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "ex21b.dat", MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    if (rank == 0) { long hdr[2] = {1234567, 42}; MPI_File_write_at(fh, 0, hdr, 2, MPI_LONG, MPI_STATUS_IGNORE); }
    MPI_Barrier(MPI_COMM_WORLD);
    double x[2] = {rank + 0.5, rank + 0.75};
    write_after_header(fh, x, 2);
    MPI_File_close(&fh);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        FILE *fp = fopen("ex21b.dat", "rb");
        long hdr[2] = {0, 0};
        double d[6] = {0};
        if (fp) { if (fread(hdr, sizeof(long), 2, fp) != 2 || fread(d, sizeof(double), 6, fp) != 6) hdr[0] = -1; fclose(fp); }
        CHECK(hdr[0] == 1234567 && hdr[1] == 42);
        for (int r = 0; r < size; r++) { CHECK_DBL(d[2 * r], r + 0.5, 0); CHECK_DBL(d[2 * r + 1], r + 0.75, 0); }
        MPI_File_delete("ex21b.dat", MPI_INFO_NULL);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5** The view's **displacement** (16 bytes) puts the start of what the processes see after the header. etype and filetype are both `MPI_DOUBLE`: a contiguous view in which offsets count doubles. The starter's displacement 0 made rank 0's data land on the header.
- **L6** With this view, offset `rank * n` means "after rank · n doubles, counted from byte 16". Setting a view is collective, so every process must call this function (which the test does).
- In real programs the header often has odd sizes; the displacement is always in **bytes**, while offsets inside the view are in etypes.
:::

## 21.4 Collective I/O and why it's faster

Independent calls (`MPI_File_write_at`, `MPI_File_write`) let each process access the file on its own. Collective calls (`…_all`, `…_ordered`) are made by all processes together, which gives the library a global view of the access pattern and enables two key optimisations (implemented, e.g., by ROMIO, the MPI-IO layer of MPICH and of many other MPIs, and by Open MPI's OMPIO):

- **Two-phase I/O (collective buffering)**: a subset of processes, the **aggregators** (often one or a few per node), each takes responsibility for a large contiguous region of the file (ideally aligned with the file system's stripes). In the first phase, data is exchanged among processes over the network so that each aggregator holds the data for its region; in the second phase, each aggregator writes its region with a few large contiguous writes. Thousands of small, scattered, interleaved writes become a few large sequential ones. (The network is much faster than the file system, so the extra exchange pays off.)
- **Data sieving**: for non-contiguous accesses by one process, read a large contiguous chunk covering all the pieces, modify it in memory, and write it back (for writes, under a lock), instead of many small accesses.

For the 2-D block example of section 21.3, each process's block consists of ny separate rows in the file, interleaved with other processes' rows. Independently, this is P · ny small writes, each to a different place; collectively, a handful of large writes. On a real parallel file system the difference can be one or two orders of magnitude. **Rule: use collective I/O whenever all processes do I/O at the same time**, which in simulations is almost always.

Hints tune collective I/O, passed in an `MPI_Info` object to `MPI_File_open` or `MPI_File_set_view` (unknown hints are ignored):

| Hint | Meaning |
|---|---|
| `cb_nodes` | number of aggregators |
| `cb_buffer_size` | buffer size per aggregator for collective buffering |
| `romio_cb_write`, `romio_cb_read` | `enable` / `disable` / `automatic` collective buffering |
| `romio_ds_write` | data sieving for writes |
| `striping_factor`, `striping_unit` | Lustre stripe count and size for a newly created file |

On Lustre, the striping of a new file can also be set beforehand for a directory with `lfs setstripe -c 16 -S 4M dir`; large shared files usually need a stripe count well above the default (often 1).

:::quiz multi
Why is `MPI_File_write_all` with a 2-D subarray view usually much faster than `MPI_File_write` with the same view on a parallel file system?
- [x] The library sees all processes' requests and can merge them into large contiguous writes
- [x] Aggregators can align their writes with the file system's stripes and avoid lock contention
- [ ] Collective writes skip the file system and write directly to disk
- [ ] Independent writes are always serialised by MPI
> Two-phase I/O turns many small interleaved requests into a few large, aligned ones.
:::

## 21.5 Nonblocking and split collective I/O

**Nonblocking I/O**: `MPI_File_iwrite_at`, `MPI_File_iread`, `MPI_File_iwrite_shared` and, since MPI-3.1, the collective `MPI_File_iwrite_all`, `MPI_File_iread_at_all` and so on return a request that completes with `MPI_Wait`/`MPI_Test`, like nonblocking communication. A simulation can start writing a checkpoint, continue computing (with the buffer untouched), and wait before the buffer is next modified. Whether the I/O really progresses in the background depends on the implementation (as with communication, Module 16.5); a common alternative is to dedicate some processes or a thread to I/O.

**Split collectives** (`MPI_File_write_all_begin` … `MPI_File_write_all_end`) are an older, more restricted form of nonblocking collective I/O; prefer the `i…_all` calls.

## 21.6 Consistency semantics

What does a process see when it reads data that another process wrote? MPI-IO's default rules are weaker than POSIX's:

- Data written by a process is visible to **that process's** later reads.
- Data written by one process is guaranteed visible to **another** process only after the writer has **synchronised** the file (`MPI_File_sync`, or closed it) **and** the two processes have synchronised (e.g. a barrier), **and** the reader has synchronised too (`MPI_File_sync` or open): the "sync–barrier–sync" pattern. Closing and reopening the file is the simplest way.
- **Collective calls** by all processes on the same file handle order the accesses they contain relative to one another, so a collective write followed by a collective read on the same handle sees the written data (as in the example in section 21.2).
- Overlapping writes by different processes in the same collective call, or concurrent independent writes to overlapping regions, give undefined results unless **atomic mode** is on (`MPI_File_set_atomicity(fh, 1)`), which makes each call appear atomic and sequentially consistent at a significant performance cost.

In practice: write in one phase, close (or sync + barrier + sync), read in a later phase.

## 21.7 Checkpointing in practice, and higher-level libraries

A checkpoint must allow restarting the simulation **exactly** where it stopped, possibly on a different number of processes. Good practice:

- Store the **global** data in a decomposition-independent layout (global arrays in their natural order), plus a header with sizes, time step, simulation time, a format version and a checksum.
- Write to a new file and only then rename or delete the previous checkpoint, so that a crash during writing never destroys the last good one.
- Write one shared file per checkpoint (or a few, for very large runs) rather than one per process.
- Checkpoint frequency: the classic estimate (Young/Daly) is an interval of about √(2 · C · MTBF), where C is the time to write a checkpoint and MTBF the system's mean time between failures; for C = 2 min and MTBF = 24 h, √(2 × 2 × 1440) min ≈ 76 min, about 1.3 h.

**Higher-level libraries** built on MPI-IO add self-describing, portable formats: **HDF5** (parallel HDF5 with `H5Pset_fapl_mpio`; hierarchical groups, named datasets with metadata, hyperslab selections that correspond to subarray views, collective transfers with `H5Pset_dxpl_mpio(…, H5FD_MPIO_COLLECTIVE)`), **NetCDF-4** (on HDF5) and **PnetCDF** (classic NetCDF formats in parallel), **ADIOS2** (staging, asynchronous and in-situ I/O). Most production codes use one of these rather than raw MPI-IO, because the files are self-describing and readable by analysis and visualisation tools (Python's h5py and xarray, ParaView, VisIt). The concepts (collective access, hyperslabs = subarrays, striping, aggregation) carry over directly. Module 30 introduces them.

**Profiling I/O**: Darshan, installed on many HPC systems, records every process's I/O calls with low overhead and summarises access sizes, patterns and time spent; it's the first tool to look at when I/O is slow.

:::exercise Truncate before rewriting
`save(name, x, n)` writes the `n` doubles of each process (rank-ordered, consecutive) to file `name`, replacing whatever was there. When an older, **longer** file with the same name exists, the starter leaves stale data at its end. Fix it so the file has exactly the new size.
```c starter
#include <mpi.h>
void save(const char *name, const double *x, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, name, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    MPI_File_write_at_all(fh, (MPI_Offset)rank * n * sizeof(double), x, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
}
```
```c solution
#include <mpi.h>
void save(const char *name, const double *x, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, name, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);                        /* collective: discard the old contents */
    MPI_File_write_at_all(fh, (MPI_Offset)rank * n * sizeof(double), x, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
}
```
```c tests
// mpirun -np 4
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    double big[100], small[3];
    for (int i = 0; i < 100; i++) big[i] = -1;
    for (int i = 0; i < 3; i++) small[i] = rank;
    save("ex21c.dat", big, 100);                       /* an old, larger file: 3200 bytes */
    save("ex21c.dat", small, 3);                       /* the new one: 96 bytes */
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        FILE *fp = fopen("ex21c.dat", "rb");
        long len = -1;
        double first = -9, last = -9;
        if (fp) {
            if (fread(&first, sizeof(double), 1, fp) != 1) first = -9;
            fseek(fp, 0, SEEK_END); len = ftell(fp);
            fseek(fp, len - (long)sizeof(double), SEEK_SET);
            if (fread(&last, sizeof(double), 1, fp) != 1) last = -9;
            fclose(fp);
        }
        CHECK(len == 3L * size * (long)sizeof(double));
        CHECK_DBL(first, 0, 0);
        CHECK_DBL(last, size - 1, 0);
        MPI_File_delete("ex21c.dat", MPI_INFO_NULL);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** `MPI_MODE_CREATE` creates the file if necessary but, unlike C's `fopen(…, "w")`, doesn't truncate an existing one (there is no "truncate" mode in MPI). `MPI_File_set_size(fh, 0)` empties the file; it is collective, so all processes call it, before anyone writes.
- **L7** The new data occupies the first 96 bytes. In the starter, the file kept its old size of 3200 bytes: the first 96 bytes were new, the rest stale −1 values from the previous save, which any reader that uses the file size would take as data.
- An alternative is to delete the old file first (`MPI_File_delete` on one rank, then a barrier) or to open with `MPI_MODE_EXCL` and fail if it exists.
:::

:::exercise Variable-sized records in rank order
Each process writes `n` ints (n differs between processes, may be 0) into a shared file, rank 0's first, then rank 1's, and so on, with no gaps. `write_records(fh, d, n)` must use an explicit-offset collective write; compute the offset with a prefix sum. The starter assumes all processes have the same `n`. Fix it.
```c starter
#include <mpi.h>
void write_records(MPI_File fh, const int *d, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Offset off = (MPI_Offset)rank * n * sizeof(int);
    MPI_File_write_at_all(fh, off, d, n, MPI_INT, MPI_STATUS_IGNORE);
}
```
```c solution
#include <mpi.h>
void write_records(MPI_File fh, const int *d, int n) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    long mine = n, before = 0;
    MPI_Exscan(&mine, &before, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);   /* ints of lower ranks */
    if (rank == 0) before = 0;                                         /* undefined on rank 0 */
    MPI_Offset off = (MPI_Offset)before * sizeof(int);
    MPI_File_write_at_all(fh, off, d, n, MPI_INT, MPI_STATUS_IGNORE);
}
```
```c tests
// mpirun -np 4
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    int ns[4] = {2, 0, 3, 1};
    int d[3];
    for (int i = 0; i < ns[rank]; i++) d[i] = 10 * rank + i;
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "ex21d.dat", MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    write_records(fh, d, ns[rank]);
    MPI_File_close(&fh);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        int expect[6] = {0, 1, 20, 21, 22, 30}, got[8] = {0};
        FILE *fp = fopen("ex21d.dat", "rb");
        size_t k = fp ? fread(got, sizeof(int), 8, fp) : 0;
        if (fp) fclose(fp);
        CHECK_INT((int)k, 6);
        for (int i = 0; i < 6; i++) CHECK_INT(got[i], expect[i]);
        MPI_File_delete("ex21d.dat", MPI_INFO_NULL);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5–L6** `MPI_Exscan` with `MPI_SUM` gives each process the number of ints written by all lower ranks (Module 17.6); rank 0's result is undefined, so it is set to 0. `long` because the totals of a large run easily exceed 2³¹.
- **L7** Convert the count of ints into a byte offset (no view is set).
- **L8** The collective write; a process with n = 0 still has to call it. With the starter's `rank * n`, rank 2 (n = 3) wrote at int 6 and rank 3 (n = 1) at int 3: a gap and an overlap. `MPI_File_write_ordered` would do the same as this function in one call, through the shared file pointer.
:::

## Review quiz

:::quiz single
Which problem of "one file per process" does a single shared file solve?
- [ ] It's always faster
- [x] The file layout no longer depends on the number of processes, and the file system doesn't have to handle thousands of files
- [ ] It avoids the need for a parallel file system
- [ ] It allows processes to write without coordination
> N-1 files are decomposition-independent; N-N output tends to overload metadata servers at scale.
:::

:::quiz multi
Which statements about file views are true?
- [x] The displacement is given in bytes
- [x] Offsets in read/write calls are counted in etypes of the view
- [x] The filetype is tiled repeatedly through the file, starting at the displacement
- [ ] All processes must use the same filetype
- [x] `MPI_File_set_view` is collective
> Each process normally has its own filetype selecting its part of the file.
:::

:::quiz single
What does `MPI_File_write_ordered` do?
- [ ] Each process writes at its individual file pointer
- [x] Collectively writes the processes' data in rank order through the shared file pointer, without gaps
- [ ] Writes data sorted by value
- [ ] Writes only on rank 0
> It's the collective counterpart of write_shared, with a deterministic (rank) order.
:::

:::quiz multi
Which describe two-phase collective I/O correctly?
- [x] Some processes act as aggregators for contiguous file regions
- [x] Data is first redistributed over the network, then written in large pieces
- [ ] Every process writes its own data directly to the file twice
- [x] It's typically enabled automatically for `_all` calls, and tunable with hints
> Collective buffering trades network traffic for far better file system access patterns.
:::

:::quiz single
Process A writes a region with `MPI_File_write_at` (independent), then process B reads it with `MPI_File_read_at`. What is needed for B to see A's data with default consistency?
- [ ] Nothing
- [ ] A barrier
- [x] `MPI_File_sync` on A, a barrier, `MPI_File_sync` on B (or closing and reopening the file)
- [ ] Atomic mode on B only
> Sync-barrier-sync (or close/open) is the standard pattern; atomic mode is an expensive alternative.
:::

:::quiz single
Which data representation produces files that are portable between machines of different byte order?
- [ ] native
- [ ] internal
- [x] external32
- [ ] MPI_BYTE
> external32 is a fixed big-endian IEEE representation. native is fastest but not portable.
:::

:::quiz multi
A code writes a 200 GB checkpoint from 4096 processes to Lustre and it takes 20 minutes. Which are sensible first steps?
- [x] Check the file's stripe count and increase it (e.g. with `lfs setstripe` or the `striping_factor` hint)
- [x] Make sure the writes are collective (`_all`)
- [x] Profile with Darshan to see access sizes and patterns
- [ ] Switch to `MPI_File_write_shared`
- [ ] Write in `external32`
> Shared file pointers serialise; external32 adds conversion. Striping and collective access are the usual cures.
:::

:::quiz single
`MPI_File_open` returns an error because the file doesn't exist. What happens by default?
- [ ] All processes abort
- [x] The error code is returned to the caller; the program continues unless it checks
- [ ] MPI creates the file anyway
- [ ] The program deadlocks
> The default error handler for files is MPI_ERRORS_RETURN: always check, or set a fatal handler on MPI_FILE_NULL.
:::

:::quiz single
With the Young/Daly formula, roughly how often should a job checkpoint if writing a checkpoint takes 5 minutes and the MTBF is 50 hours?
- [ ] Every 5 minutes
- [ ] Every 50 hours
- [x] About every 3 hours
- [ ] About every 30 minutes
> √(2 × 5 min × 3000 min) = √30000 ≈ 173 min ≈ 2.9 h, i.e. a few hours. (The order of magnitude is what matters.)
:::

:::quiz multi
Why do most production codes use HDF5 or NetCDF instead of raw MPI-IO?
- [x] The files are self-describing (names, shapes, types, attributes are stored in the file)
- [x] Analysis and visualisation tools can read them directly
- [ ] They don't use MPI-IO internally
- [x] They provide portable formats and versioning of the data layout
> Parallel HDF5 and NetCDF are built on MPI-IO; collective transfers and hyperslabs map to MPI-IO's collective calls and subarray views.
:::

## Challenge questions

1. **A cyclic view.** P processes each hold `m` blocks of `b` doubles; block k of process r belongs at global block index k · P + r in the file. Write the filetype and view so that each process writes all its blocks with one `MPI_File_write_all(fh, local, m * b, MPI_DOUBLE, …)`.

:::answer Answer
Filetype: `MPI_Type_vector(m, b, P * b, MPI_DOUBLE, &vec)` (m blocks of b doubles, P·b doubles apart); resize isn't strictly needed for a single tile, but to let the filetype tile correctly if more is written, resize it to extent m·P·b doubles: `MPI_Type_create_resized(vec, 0, (MPI_Aint)m * P * b * sizeof(double), &ft)`. Commit. View: `MPI_File_set_view(fh, header + (MPI_Offset)r * b * sizeof(double), MPI_DOUBLE, ft, "native", MPI_INFO_NULL)`: the displacement shifts process r's slots by r blocks. Then each process writes its m·b doubles contiguously from memory, and they land in blocks r, P + r, 2P + r, …. The processes' views interleave to cover the file exactly once, and the collective call lets the library aggregate the interleaved pieces into large writes. An equivalent alternative is `MPI_Type_create_darray` with a cyclic(b) distribution.
:::

2. **Funnelling versus MPI-IO.** Estimate the time to write 100 GB from 1000 processes (a) by gathering through rank 0, which writes at 2 GB/s, and (b) with collective MPI-IO on a file system that delivers 100 GB/s in aggregate. What else limits (a)?

:::answer Answer
(a) The gather alone moves 100 GB into one node: at a network injection bandwidth of, say, 25 GB/s that's ≥ 4 s, then 50 s for rank 0 to write at 2 GB/s: about a minute, and more importantly rank 0 would need 100 GB of memory (impossible on most nodes), so in practice it must be done in pieces, serialising further. (b) About 1 s plus overheads (opening, aggregation exchange) if the file is striped across enough servers to reach the aggregate bandwidth; realistic achieved rates are often 30–70 % of peak, so 2–3 s. The funnel also doesn't scale: its time grows linearly with the data and is independent of P, while the parallel version's time falls as more storage servers and aggregators are used.
:::

3. **Restarting on a different number of processes.** Your checkpoint is a global 2-D array written with a subarray view from a px × py process grid. How do you read it on a different grid px′ × py′, and why does nothing in the file need to change?

:::answer Answer
The file contains the global array in global row-major order (plus a header), which doesn't depend on the decomposition that wrote it. On restart, read the header (sizes), compute the new grid with `MPI_Dims_create` and the new block of each process, build the subarray filetype for the **new** block, set the view with the same displacement, and call `MPI_File_read_all` with the local memtype. Each process gets exactly its new block, whatever the old decomposition was; the collective read lets the library aggregate. That's the main argument for decomposition-independent N-1 files: restarts on any process count, and the same file can be read by serial analysis tools. The project demonstrates this with a 2-D block write followed by a row-block read.
:::

## Plan your project: checkpoint and restart of a distributed 2-D array

Write a 1024 × 768 global array of doubles, distributed in 2-D blocks (with ghost cells) over a process grid, to a **single binary file** with a header, and read it back with a different decomposition:

1. Each process holds its block in a local array with a one-element ghost frame and fills the interior with f(i, j) = 1000 · i + j of the **global** indices (ghosts = −1, so that writing a ghost by mistake would be detected).
2. Rank 0 writes a header: the global sizes (two `int`s) and a simulation time (a `double`), 16 bytes in total.
3. All processes set a file view with displacement 16, etype `MPI_DOUBLE` and a **subarray filetype** describing their block in the global array, and write their block's interior with a **subarray memory type** that skips the ghosts, in one call. Do it once with `MPI_File_write_all` and once with independent `MPI_File_write`, into two files, and time both.
4. Restart: every process reads the header, then a contiguous range of **whole rows** (a 1-D row-block decomposition, different from the 2-D blocks) with `MPI_File_read_at_all`, and checks every value against f.
5. Write a log line per process with `MPI_File_write_ordered` and print the log.

**Design decisions**

- The file contains the global array in global row-major order, independent of the decomposition, so the reader can use any decomposition; the header makes the file self-describing enough to read without knowing the writer.
- Truncate files with `MPI_File_set_size(fh, 0)` after opening, because `MPI_MODE_CREATE` keeps old contents.
- Only rank 0 writes the header (independently); all processes read it (collectively).
- Measure the write time including `MPI_File_close`, which completes the writes.
- Clean up the files at the end with `MPI_File_delete`.

**Milestones**: (1) the decomposition and fill; (2) the two types; (3) header + collective write; check the file size (16 + 1024 · 768 · 8 bytes); (4) the restart read and verification; (5) the independent variant and the timings; (6) the ordered log.

**Extensions**: read the checkpoint back with a **2-D** decomposition on a different number of processes (subarray views on the read side); write in `external32` and compare file contents and time; add a checksum to the header; store the array with parallel HDF5 if it's available on your system.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define GY 1024            /* global rows    */
#define GX 768             /* global columns */

static double f(int i, int j) { return i * 1000.0 + j; }   /* the value of global element (i, j) */

static int bstart(int n, int p, int k) { return k * (n / p) + (k < n % p ? k : n % p); }
static int blen(int n, int p, int k) { return n / p + (k < n % p); }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* 1. a 2-D block decomposition; each block is stored with a one-element ghost frame */
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int cy = rank / dims[1], cx = rank % dims[1];
    int y0 = bstart(GY, dims[0], cy), ny = blen(GY, dims[0], cy);
    int x0 = bstart(GX, dims[1], cx), nx = blen(GX, dims[1], cx);
    double *u = malloc((size_t)(ny + 2) * (nx + 2) * sizeof(double));
    for (int i = 0; i < ny + 2; i++)
        for (int j = 0; j < nx + 2; j++)
            u[(size_t)i * (nx + 2) + j] = (i == 0 || j == 0 || i == ny + 1 || j == nx + 1)
                                          ? -1.0 : f(y0 + i - 1, x0 + j - 1);

    /* 2. datatypes: where my block lies in the FILE, and where its interior lies in MEMORY */
    int gsz[2] = {GY, GX}, bsz[2] = {ny, nx}, gst[2] = {y0, x0};
    int lsz[2] = {ny + 2, nx + 2}, lst[2] = {1, 1};
    MPI_Datatype filetype, memtype;
    MPI_Type_create_subarray(2, gsz, bsz, gst, MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_create_subarray(2, lsz, bsz, lst, MPI_ORDER_C, MPI_DOUBLE, &memtype);
    MPI_Type_commit(&filetype);
    MPI_Type_commit(&memtype);

    const MPI_Offset header = 2 * sizeof(int) + sizeof(double);
    const char *names[2] = {"ckpt_collective.dat", "ckpt_independent.dat"};
    for (int mode = 0; mode < 2; mode++) {
        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, names[mode], MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
        MPI_File_set_size(fh, 0);                          /* truncate an old file of the same name */
        if (rank == 0) {                                   /* 3. a small header, written by rank 0 */
            int hdr[2] = {GY, GX};
            double time = 12.5;
            MPI_File_write_at(fh, 0, hdr, 2, MPI_INT, MPI_STATUS_IGNORE);
            MPI_File_write_at(fh, 2 * sizeof(int), &time, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
        }
        /* 4. the view: after the header, this process sees only its block of the global array */
        MPI_File_set_view(fh, header, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        if (mode == 0) MPI_File_write_all(fh, u, 1, memtype, MPI_STATUS_IGNORE);   /* collective */
        else           MPI_File_write(fh, u, 1, memtype, MPI_STATUS_IGNORE);       /* independent */
        MPI_File_close(&fh);                               /* collective: the data is in the file */
        double t = MPI_Wtime() - t0, tmax;
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
            printf("%-11s write: %.1f MB in %.4f s\n", mode == 0 ? "collective" : "independent",
                   GY * (double)GX * 8 / 1e6, tmax);
    }

    /* 5. restart with a DIFFERENT decomposition: contiguous blocks of whole rows */
    int r0 = bstart(GY, size, rank), nr = blen(GY, size, rank);
    double *rows = malloc((size_t)nr * GX * sizeof(double));
    long bad = 0;
    for (int mode = 0; mode < 2; mode++) {
        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, names[mode], MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
        int hdr[2];
        double time;
        MPI_File_read_at_all(fh, 0, hdr, 2, MPI_INT, MPI_STATUS_IGNORE);           /* everyone reads it */
        MPI_File_read_at_all(fh, 2 * sizeof(int), &time, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
        MPI_Offset off = header + (MPI_Offset)r0 * hdr[1] * sizeof(double);
        MPI_File_read_at_all(fh, off, rows, nr * hdr[1], MPI_DOUBLE, MPI_STATUS_IGNORE);
        MPI_Offset fsize;
        MPI_File_get_size(fh, &fsize);
        MPI_File_close(&fh);
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < GX; j++) bad += rows[(size_t)i * GX + j] != f(r0 + i, j);
        if (rank == 0)
            printf("read %s: %d x %d, time %.1f, %lld bytes\n", names[mode], hdr[0], hdr[1], time,
                   (long long)fsize);
    }
    long badall;
    MPI_Reduce(&bad, &badall, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("verification after restart on %d row blocks: %ld wrong values\n", size, badall);

    /* 6. a log in rank order with the shared file pointer */
    MPI_File lg;
    MPI_File_open(MPI_COMM_WORLD, "log.txt", MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &lg);
    MPI_File_set_size(lg, 0);
    char line[96];
    int len = snprintf(line, sizeof line, "rank %d: block (%d,%d) %d x %d at (%d,%d)\n",
                       rank, cy, cx, ny, nx, y0, x0);
    MPI_File_write_ordered(lg, line, len, MPI_CHAR, MPI_STATUS_IGNORE);
    MPI_File_close(&lg);
    if (rank == 0) {
        FILE *fp = fopen("log.txt", "r");
        char buf[256];
        while (fp && fgets(buf, sizeof buf, fp)) fputs(buf, stdout);
        if (fp) fclose(fp);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {                                       /* tidy up */
        MPI_File_delete(names[0], MPI_INFO_NULL);
        MPI_File_delete(names[1], MPI_INFO_NULL);
        MPI_File_delete("log.txt", MPI_INFO_NULL);
    }
    MPI_Type_free(&filetype);
    MPI_Type_free(&memtype);
    free(u); free(rows);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L10** The value of global element (i, j): any process can check any element it reads.
- **L22–L26** A balanced 2-D process grid (2 × 2 for 4 processes, 3 × 1 for 3), this process's grid position, and its block of the global array (rows y0 … y0 + ny − 1, columns x0 … x0 + nx − 1).
- **L27–L31** The local array with a ghost frame: interior = f of the global indices, ghosts = −1, so that writing a ghost into the file would show up in the verification.
- **L34–L37** The **file type**: a subarray of the global GY × GX array, the block at (y0, x0). It describes which doubles of the file belong to this process.
- **L35, L38** The **memory type**: the interior of the local (ny + 2) × (nx + 2) array, starting at (1, 1), so that the ghosts are skipped when writing.
- **L42** The header: two `int`s and a `double`, 16 bytes.
- **L46–L47** Open collectively, then truncate (an older file with the same name might be longer).
- **L48–L53** Only rank 0 writes the header, with independent explicit-offset writes; no view is set yet, so the offsets are bytes.
- **L55** The view: from byte 16 on, this process sees only the doubles of its block, in global row-major order; everything else in the file is a hole for it. Collective.
- **L58** One collective call writes the whole block: MPI takes the ny rows of nx doubles out of the local array (skipping ghosts) and places them at their positions in the global array in the file. With 4 processes, each block is 512 separate pieces of 384 doubles in the file, interleaved with the neighbouring block's pieces.
- **L59** The same with an independent write: each process writes its pieces on its own.
- **L60–L65** Closing completes all writes (and is collective). The time includes it; the maximum over the processes is reported.
- **L69–L70** The restart decomposition: contiguous blocks of whole rows over all processes, different from the 2-D blocks used for writing.
- **L74–L78** Open read-only; every process reads the header (collectively) to learn the sizes: the reader needs no knowledge of how the file was written.
- **L79–L80** Whole rows are contiguous in the file: the offset of row r0 is the header plus r0 · GX doubles (in bytes, since this file handle has no view). One collective read per process.
- **L84–L85** Compare every value with f(global row, column).
- **L96–L101** A text log: each process formats a line, and `MPI_File_write_ordered` writes the lines one after the other in rank order, whatever their lengths, through the shared file pointer.
- **L103–L108** After the collective close, the log is complete; rank 0 prints it with ordinary C I/O (the file is a normal text file).
- **L110–L115** Remove the files: a barrier first, so that no process still has them open.

**Output on the course runner**

```text
collective  write: 6.3 MB in 0.0227 s
independent write: 6.3 MB in 0.0244 s
read ckpt_collective.dat: 1024 x 768, time 12.5, 6291472 bytes
read ckpt_independent.dat: 1024 x 768, time 12.5, 6291472 bytes
verification after restart on 4 row blocks: 0 wrong values
rank 0: block (0,0) 512 x 384 at (0,0)
rank 1: block (0,1) 512 x 384 at (0,384)
rank 2: block (1,0) 512 x 384 at (512,0)
rank 3: block (1,1) 512 x 384 at (512,384)
```

**Correctness.** Both files are exactly 16 + 1024 · 768 · 8 = 6 291 472 bytes, the header reads back correctly, and every one of the 786 432 values, read with a completely different decomposition (four blocks of 256 whole rows instead of four 512 × 384 blocks), is where it belongs. No ghost value (−1) reached the file: the memory type skipped them. With `// mpirun -np 3` the writer uses a 3 × 1 grid and the reader blocks of 342, 341 and 341 rows, and the verification is again 0 wrong values. The log lines appear in rank order although each process wrote its own line.

**Collective versus independent.** Here they take the same time (about 0.02 s for 6.3 MB, i.e. ~300 MB/s on the runner's local disk, and 0.005–0.009 s on the dedicated test machine). That is expected: the course's MPI writes each process's 512 row pieces directly with one system call each, in both modes, and the target is a single local disk with a page cache that absorbs everything. The difference appears on a **parallel file system with many processes**: there, ROMIO or OMPIO turns the collective call's 2048 interleaved pieces into a few large stripe-aligned writes by a few aggregators, while the independent version sends 2048 small requests to the storage servers, competing for the same stripes. Factors of 10–100 between the two are common at scale; measuring them requires a real cluster, which is the first extension of this project.

**What the file looks like.** A plain binary file: a 16-byte header followed by the global array in row-major order. It can be read by any program (`numpy.fromfile(f, dtype='<f8', offset=16).reshape(1024, 768)` in Python, for example), on any number of processes, with no knowledge of the decomposition that wrote it.
:::
