---
title: "Libraries and the HPC Software Ecosystem"
part: Part V · Parallel Algorithms and Applications
focus: ★★ Important
time: 8 h
summary: The libraries and tools that production HPC codes are built on, and how to use and write them well. Numerical libraries - BLAS/LAPACK and their distributed and GPU successors, the solver frameworks PETSc, Trilinos and hypre, SUNDIALS, SLEPc, finite-element and AMR frameworks, FFTs and partitioners; data and I/O - HDF5, NetCDF/PnetCDF, ADIOS2 and in-situ visualisation; programming models beyond MPI + OpenMP - performance-portability layers (Kokkos, RAJA, SYCL, OpenACC), PGAS (OpenSHMEM, UPC++, Coarray Fortran, Chapel), task runtimes (Charm++, HPX, Legion, StarPU) and GPU communication libraries (NCCL, NVSHMEM); HPC from Python (mpi4py, Numba, Dask, CuPy) and Julia; building and deploying with modules, Spack, EasyBuild, CMake and containers; calling Fortran-ordered libraries from C (column-major storage, leading dimensions); and the rules for writing a parallel library - private communicators, thread-level checks, error handlers, collective object lifecycles, attribute caching and MPI Sessions. Project - a small distributed-vector library that shows why libraries must duplicate their communicator.
---

Almost no production code is written from scratch. A typical simulation code builds on an MPI library, BLAS and LAPACK, a solver framework, an I/O library, a partitioner and a build system that ties them together. Knowing the ecosystem saves years of work. Each of these libraries encodes decades of algorithmic and performance engineering, and choosing well is a skill in itself. This module maps the landscape, shows how to call libraries correctly, and explains how to write your own code as a well-behaved library.

## 30.1 Choosing a library

Before you write a solver, an FFT or a parallel I/O layer, look for a library that already does it. Judge candidates on the following:

- **Maturity and community**: release history, users, issue response times, funding. A library from a national lab or a large community (PETSc, Trilinos, hypre, HDF5, FFTW) will still be there in ten years.
- **Scalability evidence**: published scaling studies on machines like yours.
- **Interfaces**: languages (C, C++, Fortran, Python), whether it accepts your data layout and communicator, and whether it is GPU-aware.
- **Licence**: BSD/MIT-style or LGPL for libraries you link against. GPL affects how you can distribute your code.
- **Installability**: availability in Spack, EasyBuild or the system's modules.

The [xSDK](https://xsdk.info) and [E4S](https://e4s.io) projects maintain collections of interoperable, tested HPC libraries.

## 30.2 Numerical libraries

**Dense linear algebra** (Module 27)

- BLAS: OpenBLAS, BLIS, Intel MKL, AMD AOCL; cuBLAS and rocBLAS on GPUs.
- LAPACK, ScaLAPACK.
- ELPA and SLATE for distributed eigenproblems and factorisations; MAGMA for hybrid CPU+GPU.

**Sparse solvers and solver frameworks**

- **PETSc** (Argonne): distributed vectors and matrices; Krylov solvers (KSP) and preconditioners (PC), including algebraic multigrid; nonlinear solvers (SNES); time integrators (TS); optimisation (TAO). It runs from laptops to exascale, with GPU back ends (CUDA, HIP, Kokkos). Its command-line options (`-ksp_type cg -pc_type gamg -ksp_monitor`) let you switch solvers without recompiling. **SLEPc** adds eigensolvers on top.
- **Trilinos** (Sandia): a federation of C++ packages, including Tpetra (distributed objects), Belos (Krylov), MueLu (multigrid), Ifpack2 (preconditioners), Amesos2 (direct solvers) and Zoltan2 (partitioning). It is built on Kokkos for performance portability.
- **hypre** (LLNL): scalable preconditioners, above all BoomerAMG (algebraic multigrid) and structured-grid multigrid. It is often used through PETSc.
- **Sparse direct solvers**: MUMPS, SuperLU_DIST, STRUMPACK, PARDISO.
- **SUNDIALS** (LLNL): ODE and DAE integrators (CVODE, IDA, ARKODE) and nonlinear solvers (KINSOL), with parallel vectors.

**Discretisation frameworks**

- Finite elements: deal.II, MFEM, FEniCS/DOLFINx, Firedrake, libMesh, DUNE, MOOSE.
- Adaptive mesh refinement (AMR): AMReX, p4est/p8est (forests of octrees), Chombo, SAMRAI.

**Other building blocks**

- FFTs: FFTW (including FFTW-MPI), heFFTe, P3DFFT, cuFFT.
- Partitioners: METIS/ParMETIS, Scotch/PT-Scotch, KaHIP, Zoltan.
- Random numbers: Random123, cuRAND.
- Mixed-precision and batched linear algebra: MAGMA, Ginkgo.

Using a framework like PETSc changes your role. You describe the problem (the matrix or a residual function, the vector layout, the communicator), and the framework provides the algorithms, the parallel data structures and the profiling (`-log_view`).

## 30.3 Data, I/O and visualisation

MPI-IO (Module 21) is the foundation. Most codes, however, use a higher-level library built on it, which adds self-describing files and portable formats:

- **HDF5**: hierarchical files of groups, datasets and attributes. Its parallel mode uses MPI-IO, with collective writes via a property list (`H5Pset_dxpl_mpio(…, H5FD_MPIO_COLLECTIVE)`). Most file-based ecosystems (h5py, ParaView/VisIt via XDMF, many checkpoint formats) build on it.
- **NetCDF-4** (on HDF5) and **PnetCDF** (classic format, parallel): the standards in climate and weather.
- **ADIOS2**: a publish/subscribe I/O framework with interchangeable engines — files (BP5), staging, or streaming to other programs. It is designed for exascale I/O rates and for coupling workflows.
- **In-situ analysis and visualisation**: ParaView Catalyst, VisIt Libsim and Ascent analyse or render data while the simulation runs. This avoids writing data that would only be looked at once.

## 30.4 Programming models beyond MPI + OpenMP

**Performance portability**: write a loop once and run it on CPUs and on NVIDIA, AMD or Intel GPUs.

- **Kokkos** (C++; execution and memory spaces, views with layouts chosen per architecture; used by Trilinos and LAMMPS).
- **RAJA** (C++, LLNL).
- **SYCL**/oneAPI (Khronos standard C++).
- **OpenACC** and OpenMP target offload (Module 12; directives for C, C++ and Fortran).
- alpaka.
- C++17 parallel algorithms with `std::execution::par_unseq`, which nvc++ runs on GPUs.

**PGAS** (partitioned global address space) models give every process direct access to remote memory, like MPI RMA (Module 20) but with language support:

- OpenSHMEM.
- UPC++.
- Coarray Fortran (part of Fortran 2008: `a(:)[img]`).
- Chapel, a whole language for parallel programming with global-view arrays.
- GASNet, the communication layer underneath several of these.

**Asynchronous many-task runtimes** (Module 25): Charm++, HPX, Legion/Regent, StarPU, PaRSEC. They over-decompose the work into tasks with dependences and migrate them for load balance.

**GPU communication**:

- **GPU-aware MPI**: pass device pointers directly to MPI calls.
- **NCCL/RCCL**: collectives tuned for GPUs, the backbone of distributed deep learning.
- **NVSHMEM/rocSHMEM**: one-sided GPU-initiated communication.

**Machine learning at scale** uses data parallelism (gradient allreduce with NCCL), model and pipeline parallelism, and frameworks such as PyTorch DDP/FSDP, DeepSpeed, Horovod and JAX. The algorithms are the ones from Module 17: ring and tree allreduce.

## 30.5 HPC from Python and Julia

- **mpi4py** is the standard MPI binding for Python. Lowercase methods (`comm.send(obj)`, `comm.bcast(obj)`) pickle arbitrary Python objects: convenient, but slow. Uppercase methods (`comm.Send(array)`, `comm.Allreduce(sendbuf, recvbuf)`) pass buffers such as NumPy arrays directly, at C speed. Launch with `mpirun -n 4 python script.py`. petsc4py and h5py (built with parallel HDF5) follow the same model.
- **Making Python compute fast**: NumPy (vectorised array operations); **Numba** (JIT compilation of loops, with `prange` for threads and CUDA kernels); Cython; Pythran; CuPy (NumPy on GPUs); JAX.
- **Task parallelism and workflows**: Dask, Ray, Parsl and multiprocessing — more for data analytics and many-task workflows than for tightly coupled simulation.
- **Julia** compiles to native code and has MPI.jl, CUDA.jl, AMDGPU.jl, KernelAbstractions.jl and Distributed. It is used in climate modelling (CliMA) and other projects that want productivity at C-like speed.

A common pattern combines the two worlds: Python drives the simulation, and the heavy loops run in compiled libraries.

## 30.6 Building and deploying

- **Environment modules** (Lmod, Environment Modules) select compilers, MPI and libraries on clusters: `module load gcc/13 openmpi/5 hdf5/1.14`. Libraries must be built with the same compiler and MPI as your code.
- **Spack** builds HPC software from source with all its dependencies, in any combination of compilers and options: `spack install petsc +hypre ^openmpi`. It is also the basis of E4S. **EasyBuild** fills the same role at many European centres.
- **CMake** is the de facto build system. `find_package(MPI REQUIRED)` and `target_link_libraries(app PRIVATE MPI::MPI_C OpenMP::OpenMP_C)` handle flags portably; most libraries ship CMake package configs or pkg-config files.
- **Containers** (Apptainer/Singularity, Podman, Charliecloud) package an application with its user-space dependencies. For MPI across nodes, the MPI inside the container must work with the host's network and launcher. The usual approaches:
    - an ABI-compatible MPI bound from the host (MPICH ABI: Cray MPICH, Intel MPI and MVAPICH are interchangeable at run time);
    - the same Open MPI version inside and out.
  
    MPI 5.0 defines a standard ABI, which will make the swap work across implementations.

- **Reproducibility**: record the versions of all software (Spack environments and lockfiles, containers), the compiler flags, and the run configuration with every result.

## 30.7 Calling libraries correctly: storage order and leading dimensions

BLAS and LAPACK follow Fortran conventions:

- matrices are **column-major** (element (i, j) at `A[i + j*lda]`);
- arguments are passed by reference;
- every matrix comes with a **leading dimension** `lda` ≥ the number of rows: the distance in memory between consecutive columns.

The leading dimension lets you operate on a submatrix without copying it: the top-left m × n block of a larger matrix with ld rows is simply `(A, lda = ld)`. CBLAS and LAPACKE accept a layout flag (`CblasRowMajor`) for C arrays. Getting `lda` or the storage order wrong is the most common bug in calling these libraries: the result is plausible-looking garbage, not a crash.

:::exercise Row-major to column-major
`to_colmajor(A, m, n, B)` copies the m × n row-major matrix A (element (i, j) at `A[i*n + j]`) into B in column-major order (element (i, j) at `B[i + j*m]`), for passing to a Fortran-style library. The starter copies the memory unchanged. Fix it.
```c starter
#include <string.h>
void to_colmajor(const double *A, int m, int n, double *B) {
    memcpy(B, A, (size_t)m * n * sizeof(double));
}
```
```c solution
#include <string.h>
void to_colmajor(const double *A, int m, int n, double *B) {
    for (int j = 0; j < n; j++)                 /* column by column: B is written contiguously */
        for (int i = 0; i < m; i++)
            B[i + (size_t)j * m] = A[(size_t)i * n + j];
}
```
```c tests
int main(void) {
    double A[6] = {1, 2, 3,
                   4, 5, 6};                    /* 2 x 3, row-major */
    double B[6];
    to_colmajor(A, 2, 3, B);
    double want[6] = {1, 4, 2, 5, 3, 6};        /* columns (1,4), (2,5), (3,6) */
    for (int k = 0; k < 6; k++) CHECK_DBL(B[k], want[k], 0);
    return CM_DONE();
}
```
- **L3–L5** Element (i, j) moves from position i·n + j to position i + j·m: a transpose of the memory layout, not of the matrix. The loop runs over the destination in order, so writes are contiguous. For large matrices, a blocked transpose (tiles that fit in cache) is faster, and often the copy can be avoided entirely: a row-major m × n matrix *is* a column-major n × m matrix, namely Aᵀ. So with a transposed operation (for example, `dgemm` with `TRANSA = 'T'`), you can pass the row-major array directly.
- The starter's `memcpy` hands the library the transpose of A (as a 3 × 2 matrix) when it expects a 2 × 3 matrix, and with square matrices it doesn't even produce a dimension error: just the wrong answer.
:::

:::exercise Respect the leading dimension
`gemv_cm(m, n, A, lda, x, y)` must compute y = B x, where B is the m × n submatrix at the top-left of a column-major array A with leading dimension `lda` (column j starts at `A + j*lda`). The starter assumes the columns are packed (stride m). Fix it.
```c starter
void gemv_cm(int m, int n, const double *A, int lda, const double *x, double *y) {
    (void)lda;
    for (int i = 0; i < m; i++) y[i] = 0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) y[i] += A[i + j * m] * x[j];
}
```
```c solution
void gemv_cm(int m, int n, const double *A, int lda, const double *x, double *y) {
    for (int i = 0; i < m; i++) y[i] = 0;
    for (int j = 0; j < n; j++) {
        const double *col = A + (long)j * lda;     /* column j of the big array */
        for (int i = 0; i < m; i++) y[i] += col[i] * x[j];
    }
}
```
```c tests
int main(void) {
    /* a 4 x 3 column-major array; we use only its top 2 rows */
    double A[12] = {1, 2, 90, 91,    /* column 0 */
                    3, 4, 92, 93,    /* column 1 */
                    5, 6, 94, 95};   /* column 2 */
    double x[3] = {1, 1, 1}, y[2];
    gemv_cm(2, 3, A, 4, x, y);
    CHECK_DBL(y[0], 9, 0);           /* 1 + 3 + 5 */
    CHECK_DBL(y[1], 12, 0);          /* 2 + 4 + 6 */
    double y4[4];
    gemv_cm(4, 3, A, 4, x, y4);      /* the whole array: lda == m works too */
    CHECK_DBL(y4[2], 276, 0);        /* 90 + 92 + 94 */
    CHECK_DBL(y4[3], 279, 0);
    return CM_DONE();
}
```
- **L4** Column j starts `j*lda` elements after the start, whatever m is: the leading dimension is a property of the *storage*, m and n of the *operation*. That is what allows BLAS to operate on panels and blocks of larger matrices in place, as every blocked LAPACK algorithm does.
- **L3–L6** The j-outer, i-inner order walks down each column contiguously: the efficient order for column-major data (an "axpy" per column).
- The starter read `A[i + j*2]`: rows 0–1 of the first column, then rows 2–3 of the first column (90, 91) as if they were the second column, giving 1 + 90 + 3 = 94 instead of 9. When lda = m (the whole array, the last call in the test), both versions agree, which is why such bugs survive tests that only use full matrices.
:::

## 30.8 Writing a parallel library

If your code is useful, someone will want to call it from theirs. Parallel libraries must coexist with the application and with other libraries in the same process.

1. **Use a private communicator.** Duplicate the communicator you're given (`MPI_Comm_dup`) at initialisation and use only the duplicate. Messages on different communicators never match, so the library's point-to-point traffic and the application's can't be confused, even with the same tags and wildcards. This module's project shows exactly what happens without it.
2. **Don't assume `MPI_COMM_WORLD`.** Accept a communicator. The application may run your library on a subset of its processes, or several instances side by side.
3. **Don't initialise or finalise MPI yourself**, or do it only if the application hasn't. Check `MPI_Initialized`, and remember whether you started MPI. Since MPI 4, **MPI Sessions** (`MPI_Session_init`, `MPI_Group_from_session_pset`, `MPI_Comm_create_from_group`) let a library initialise its own MPI handle independently of the application.
4. **Check the thread level.** If the library calls MPI from several threads, it needs `MPI_THREAD_MULTIPLE`. Query it (`MPI_Query_thread`) and fail clearly if it isn't provided.
5. **Return errors; don't abort.** Set `MPI_ERRORS_RETURN` (or a custom handler) on your private communicator, check return codes, and translate them into your library's own error codes.
6. **Collective object lifecycles.** Creating and destroying distributed objects are collective operations over the object's communicator (as in PETSc: `VecCreate`/`VecDestroy`). Document which calls are collective, since a call made by only some processes deadlocks.
7. **No hidden global state.** Keep everything in context objects. A library that keeps one communicator in a global variable can't be used twice in the same program.
8. **Attribute caching.** To avoid duplicating the user's communicator again for every object, PETSc stores its private duplicate *as an attribute* on the user's communicator (`MPI_Comm_create_keyval`, `MPI_Comm_set_attr`, `MPI_Comm_get_attr`), and reuses it the next time it sees that communicator. A delete callback frees the duplicate when the user frees theirs.
9. **Language interoperability.** Fortran callers pass communicators as integers: convert with `MPI_Comm_f2c` and `MPI_Comm_c2f`. Provide `extern "C"` interfaces for C++ and `bind(C)` interfaces for Fortran.

:::exercise A library's own communicator
`lib_init(comm, &ctx)` must give the library its own communicator: a duplicate of `comm`, with the same group and ranks but a separate message space. `lib_finalize(&ctx)` must free it. The starter stores the caller's communicator itself. Fix both functions.
```c starter
#include <mpi.h>
typedef struct { MPI_Comm comm; int rank; } lib_ctx;
int lib_init(MPI_Comm comm, lib_ctx *ctx) {
    ctx->comm = comm;
    MPI_Comm_rank(ctx->comm, &ctx->rank);
    return MPI_SUCCESS;
}
void lib_finalize(lib_ctx *ctx) {
    ctx->comm = MPI_COMM_NULL;
}
```
```c solution
#include <mpi.h>
typedef struct { MPI_Comm comm; int rank; } lib_ctx;
int lib_init(MPI_Comm comm, lib_ctx *ctx) {
    int err = MPI_Comm_dup(comm, &ctx->comm);       /* collective over comm */
    if (err != MPI_SUCCESS) return err;
    MPI_Comm_set_errhandler(ctx->comm, MPI_ERRORS_RETURN);
    MPI_Comm_rank(ctx->comm, &ctx->rank);
    return MPI_SUCCESS;
}
void lib_finalize(lib_ctx *ctx) {
    MPI_Comm_free(&ctx->comm);                      /* collective; sets ctx->comm to MPI_COMM_NULL */
}
```
```c tests
// mpirun -np 4
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, cmp;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    lib_ctx ctx;
    CM_RANK(rank);
    CHECK_INT(lib_init(MPI_COMM_WORLD, &ctx), MPI_SUCCESS);
    CHECK_INT(ctx.rank, rank);                       /* same group, same ranks */
    MPI_Comm_compare(ctx.comm, MPI_COMM_WORLD, &cmp);
    CHECK(cmp == MPI_CONGRUENT);                     /* same group, different context: not MPI_IDENT */
    lib_finalize(&ctx);
    CHECK(ctx.comm == MPI_COMM_NULL);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** `MPI_Comm_dup` creates a communicator with the same group (and topology and cached attributes) but a new *context*: an internal tag that every message carries. A receive on the duplicate can only match messages sent on the duplicate, so wildcards in the application (`MPI_ANY_SOURCE`, `MPI_ANY_TAG`) can never catch the library's messages, and vice versa. It's collective: all processes of `comm` must call `lib_init`.
- **L6** Errors on the library's communicator are returned instead of aborting the application, so the library can report them in its own terms (without affecting the error handler of the caller's communicator).
- **L10** Free what you created. `MPI_Comm_free` is collective as well and sets the handle to `MPI_COMM_NULL`.
- `MPI_Comm_compare` returns `MPI_IDENT` only for the same communicator, `MPI_CONGRUENT` for the same group and order in a different context (a duplicate), and `MPI_SIMILAR` or `MPI_UNEQUAL` otherwise. The starter's stored handle compares `MPI_IDENT`.
:::

:::exercise Check the thread level you need
A library that calls MPI from its own threads must make sure that the application initialised MPI with a sufficient thread level. `lib_check_threads(required)` must return 0 if the level MPI actually provides is at least `required`, and −1 otherwise. (The levels are ordered: `MPI_THREAD_SINGLE` < `FUNNELED` < `SERIALIZED` < `MULTIPLE`.) The starter accepts only an exact match. Fix it.
```c starter
#include <mpi.h>
int lib_check_threads(int required) {
    int provided;
    MPI_Query_thread(&provided);
    return provided == required ? 0 : -1;
}
```
```c solution
#include <mpi.h>
int lib_check_threads(int required) {
    int provided;
    MPI_Query_thread(&provided);                 /* the level MPI_Init_thread actually provided */
    return provided >= required ? 0 : -1;        /* any higher level includes the lower guarantees */
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    int provided, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    CHECK_INT(lib_check_threads(MPI_THREAD_SINGLE), 0);                 /* weaker than provided: fine */
    CHECK_INT(lib_check_threads(MPI_THREAD_FUNNELED), provided >= MPI_THREAD_FUNNELED ? 0 : -1);
    CHECK_INT(lib_check_threads(MPI_THREAD_MULTIPLE), provided >= MPI_THREAD_MULTIPLE ? 0 : -1);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** `MPI_Query_thread` returns the level that was actually granted. It may be lower than the application requested (if the MPI library doesn't support it), or higher (some implementations always provide `MPI_THREAD_MULTIPLE`). A library can't know which unless it asks.
- **L5** The standard guarantees that the constants are ordered, and each level permits everything the lower ones do. A library that needs `FUNNELED` works under `MULTIPLE`; the starter rejected that, and also rejected `SINGLE` requirements under any higher level.
- In practice, the library prints a clear message ("this library requires MPI_THREAD_MULTIPLE; initialise MPI with MPI_Init_thread") and returns an error code, rather than deadlocking or corrupting state later. If MPI isn't initialised yet (check `MPI_Initialized` first), `MPI_Query_thread` must not be called.
:::

## Review quiz

:::quiz multi
Which are good reasons to prefer an established library over your own implementation?
- [x] It encodes years of algorithmic and performance tuning
- [x] It is tested on many machines and by many users
- [x] It usually provides features you'd need later (preconditioners, GPU back ends, profiling)
- [ ] It never needs to be configured
> Libraries need learning and configuration, but that's almost always cheaper than rewriting them.
:::

:::quiz single
In PETSc, how can you switch from CG with Jacobi preconditioning to GMRES with algebraic multigrid without recompiling?
- [ ] You can't
- [x] With run-time options such as `-ksp_type gmres -pc_type gamg`, when the code calls `KSPSetFromOptions`
- [ ] By editing a configuration file of PETSc itself
- [ ] By relinking against hypre
> Options-driven configuration is one of PETSc's most useful features.
:::

:::quiz multi
Which libraries provide algebraic multigrid preconditioners?
- [x] hypre (BoomerAMG)
- [x] Trilinos (MueLu)
- [x] PETSc (GAMG)
- [ ] FFTW
> AMG is the method of choice for many elliptic problems at scale.
:::

:::quiz single
What does a parallel HDF5 file offer over raw MPI-IO?
- [ ] Faster writes in all cases
- [x] A self-describing, portable format (groups, named datasets, attributes, types) that other tools can read, while still using MPI-IO for collective parallel access
- [ ] It avoids the need for a parallel file system
- [ ] It compresses data automatically
> Raw MPI-IO files need a separate description of their layout.
:::

:::quiz multi
Which are performance-portability programming models?
- [x] Kokkos
- [x] RAJA
- [x] SYCL
- [x] OpenMP target offload and OpenACC
- [ ] MPI
> MPI handles distribution between processes, not the code that runs on a node.
:::

:::quiz single
In mpi4py, what's the difference between `comm.send(obj, dest)` and `comm.Send(array, dest)`?
- [ ] None
- [x] Lowercase methods pickle arbitrary Python objects (flexible, slow); uppercase methods send buffer-like objects such as NumPy arrays directly (fast)
- [ ] Uppercase methods are nonblocking
- [ ] Lowercase methods only work with one process
> Use the uppercase methods for large numerical data.
:::

:::quiz single
A C program stores a 3 × 3 matrix row-major and passes it unchanged to a Fortran-style LAPACK routine that expects column-major storage. What does the routine see?
- [ ] An error
- [x] The transpose of the matrix
- [ ] The same matrix
- [ ] A random matrix
> For square matrices, no dimension check can catch it. Use LAPACKE's row-major flag, convert, or use the transposed operation.
:::

:::quiz single
What is the leading dimension `lda` of a column-major matrix?
- [ ] The number of columns
- [x] The distance in elements between the starts of consecutive columns in memory; at least the number of rows, and larger for a submatrix of a bigger array
- [ ] The number of nonzeros
- [ ] The size of the largest element
> It lets BLAS operate on blocks in place.
:::

:::quiz multi
What should a parallel library do with the communicator it's given?
- [x] Duplicate it, and use the duplicate for all its communication
- [x] Free the duplicate when the library object is destroyed
- [ ] Use MPI_COMM_WORLD instead, for simplicity
- [x] Make creation and destruction collective over it, and document that
> Duplicating keeps library and application messages apart.
:::

:::quiz single
Why does PETSc cache its private communicator as an attribute on the user's communicator?
- [ ] To make it faster to send messages
- [x] So that many objects created on the same user communicator share one duplicate, instead of calling MPI_Comm_dup (a collective, with a limited number of contexts) for each object
- [ ] Because MPI requires it
- [ ] To hide it from the user
> Attribute caching with keyvals and delete callbacks is the standard mechanism.
:::

:::quiz multi
What do Spack and environment modules help with?
- [x] Building HPC software and its dependencies with a chosen compiler, MPI and options
- [x] Selecting consistent versions of compilers and libraries on a cluster
- [x] Reproducing a software environment later or elsewhere
- [ ] Making programs run faster automatically
> Reproducibility includes recording the environment.
:::

:::quiz single
What is the main challenge in running a containerised MPI application across many nodes?
- [ ] Containers can't use MPI
- [x] The MPI inside the container must work with the host's network hardware and process launcher, typically by using an ABI-compatible host MPI or matching versions
- [ ] Containers can only use one core
- [ ] File systems are not visible from containers
> MPI 5.0's standard ABI is intended to make this easier.
:::

## Challenge questions

1. **Message confusion, step by step.** In this module's project, without a private communicator, rank 1 posts `MPI_Irecv(any source, tag 0, MPI_COMM_WORLD)` for an application message, then calls the library's shift, which receives from rank 0 with tag 0 on the same communicator. Explain exactly which message ends up where, and why it is deterministic here but could deadlock in other variants.

:::answer Answer
Receives are matched to incoming messages in the order they were posted. Rank 1's application receive (posted first) accepts any source and tag 0. The first message to arrive on (`MPI_COMM_WORLD`, tag 0) is rank 0's library message (its last element, 250 for n = 1000 and 4 processes), so the application receive takes it. The library's receive (source 0, tag 0) then matches the next one: rank 0's application message, 12345, sent after its library call returned. Both get the wrong data: the library puts 12345 into y where 250 belongs, and since that element of y is multiplied by x = 251 in the dot product, the result is off by 251 · (12345 − 250) = 3 035 845, exactly what the output shows (336 369 845 − 333 334 000). It's deterministic because the messages are small and sent eagerly: rank 0's library send completes without waiting for rank 1, and nothing else competes. If the library message were large (rendezvous) and rank 0 waited for its completion before sending the application message, or if the application had sent its message before the library call, the pattern would change. In other variants the result is a deadlock: a receive that waits forever for a message that was consumed by the wrong receive. This class of bug is intermittent and timing-dependent, which is exactly why libraries must never share a communicator's message space.
:::

2. **Choose the stack.** You are starting a new 3-D incompressible flow solver (finite volumes on a structured grid, implicit pressure solve) that must run on CPU clusters and GPU machines. Sketch a sensible software stack and justify each choice.

:::answer Answer
One reasonable stack:

- **Language and portability**: C++17 with Kokkos (or SYCL) for the node-level kernels, so the same source runs on CPUs and on NVIDIA, AMD and Intel GPUs.
- **Distribution**: MPI with a 3-D Cartesian decomposition (Module 19) and halo exchanges using GPU-aware MPI.
- **Pressure Poisson solve**: PETSc or hypre. Use structured-grid multigrid (hypre's PFMG/SMG, or PETSc's DMDA with geometric multigrid or GAMG) as the preconditioner for CG, because the pressure solve dominates the run time and multigrid gives mesh-independent iteration counts (Module 26). Both libraries have GPU back ends.
- **I/O**: HDF5 with XDMF (or ADIOS2) for checkpoints and visualisation in ParaView, and optionally Catalyst for in-situ analysis.
- **Build and deployment**: CMake for the build and Spack for dependencies, with a container for portability, CI tests at small scale, and Python (mpi4py, h5py) for pre- and post-processing.

The guiding principle: write the physics yourself, and take everything generic — solvers, I/O, portability — from libraries that are already tuned and maintained.
:::

3. **A library that hangs.** A user reports that your library hangs in `mylib_solve` when called on a sub-communicator of half the processes, while the other half call something else. You find that `mylib_solve` calls `MPI_Allreduce` on `MPI_COMM_WORLD` to check convergence. Explain, and fix.

:::answer Answer
Collectives must be called by **all** processes of the communicator. The library performs an `MPI_Allreduce` on `MPI_COMM_WORLD`, but only half of the processes are inside `mylib_solve`. The other half never call it, so the first half wait forever. (Worse, if the other half happen to call some unrelated collective on `MPI_COMM_WORLD`, the two might even match each other and silently mix up data.)

The fix is the library rules of Section 30.8:

- Accept the communicator as an argument (or take it from the solver object).
- Duplicate it once at creation.
- Perform every collective on the duplicate.
- Never use `MPI_COMM_WORLD` inside a library.

A test that runs the library on a subcommunicator (`MPI_Comm_split` into two halves running different things) belongs in the library's test suite.
:::

## Plan your project: a well-behaved parallel library

Write a tiny distributed-vector library, `dvec`, with:

- a create function (collective; computes a block distribution; reports errors such as more processes than elements);
- a destroy function;
- a fill function (by global index);
- a dot product (`MPI_Allreduce`);
- a cyclic shift (y_i = x_{i−1}, each process passing its last element to the right with `MPI_Sendrecv`).

Then write an application that uses it on `MPI_COMM_WORLD` while doing some point-to-point communication of its own with the same tag: rank 1 waits for a message from any source that rank 0 sends right after the library call. Run the experiment twice: once with the library using a private duplicate of the communicator, once using the caller's communicator directly. Check both the library's result (the dot product of x and its shift, known in closed form) and the application's message.

**Design decisions**

- The library's state lives in an object (`dvec`) that holds its communicator, rank, size and distribution: no global variables.
- Creation duplicates the communicator and sets `MPI_ERRORS_RETURN` on the duplicate. Errors are reported as library error codes.
- Destruction frees the duplicate. Both are collective; say so in the comments.
- The `isolate` flag exists only to demonstrate the failure; a real library always duplicates.
- Choose the test data so the right answer is exact: x_i = i + 1 makes x·shift(x) = (n − 1)n(n + 1)/3 + n, an integer computed exactly in double precision.

**Milestones**

1. Create, fill and dot, checking the dot product of x with itself.
2. The shift.
3. The error case.
4. The application's interfering receive, with and without duplication.
5. Run with 1, 2 and 4 processes. With 1 process, nothing can go wrong. Why?

**Extensions**

- Cache the duplicate as an attribute of the user's communicator (`MPI_Comm_create_keyval` with a delete callback), so that many vectors share it.
- Add `dvec_axpy` and `dvec_norm`, and write a CG solver on top for a tridiagonal matrix (Module 26).
- Make the shift nonblocking (`dvec_shift_begin`/`dvec_shift_end`, like PETSc's `VecScatterBegin`/`End`).
- Add a Fortran interface with `MPI_Comm_f2c`.
- Initialise the library with MPI Sessions instead of a communicator.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

/* ===================== a tiny distributed-vector library ("dvec") ===================== */
typedef struct {
    MPI_Comm comm;          /* the library's private communicator */
    int rank, size;
    long n, lo, nloc;       /* global length, my first index, my length */
    double *a;
} dvec;

enum { DVEC_OK = 0, DVEC_ERR_SIZE = 1, DVEC_ERR_MPI = 2 };

/* collective over comm; isolate = 0 shows what goes wrong without a private communicator */
int dvec_create(MPI_Comm comm, long n, int isolate, dvec **out) {
    *out = NULL;
    int size;
    MPI_Comm_size(comm, &size);
    if (n < size) return DVEC_ERR_SIZE;                     /* every process must own an element */
    dvec *v = malloc(sizeof(dvec));
    if (isolate) {
        if (MPI_Comm_dup(comm, &v->comm) != MPI_SUCCESS) { free(v); return DVEC_ERR_MPI; }
        MPI_Comm_set_errhandler(v->comm, MPI_ERRORS_RETURN);   /* report errors, don't abort */
    } else
        v->comm = comm;                                      /* shares the caller's message space */
    MPI_Comm_rank(v->comm, &v->rank);
    v->size = size;
    v->n = n;
    v->lo = n * v->rank / size;
    v->nloc = n * (v->rank + 1) / size - v->lo;
    v->a = calloc(v->nloc, sizeof(double));
    *out = v;
    return DVEC_OK;
}
void dvec_destroy(dvec **v, int isolate) {
    if (isolate) MPI_Comm_free(&(*v)->comm);
    free((*v)->a); free(*v);
    *v = NULL;
}
void dvec_fill(dvec *v, double (*f)(long)) {               /* v_i = f(i), by global index */
    for (long i = 0; i < v->nloc; i++) v->a[i] = f(v->lo + i);
}
double dvec_dot(const dvec *x, const dvec *y) {
    double s = 0, g;
    for (long i = 0; i < x->nloc; i++) s += x->a[i] * y->a[i];
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, x->comm);
    return g;
}
/* y_i = x_{i-1} (cyclically): each process passes its last element to the right */
int dvec_shift(const dvec *x, dvec *y) {
    int right = (x->rank + 1) % x->size, left = (x->rank - 1 + x->size) % x->size;
    double out = x->a[x->nloc - 1], in;
    int err = MPI_Sendrecv(&out, 1, MPI_DOUBLE, right, 0, &in, 1, MPI_DOUBLE, left, 0, x->comm, MPI_STATUS_IGNORE);
    if (err != MPI_SUCCESS) return DVEC_ERR_MPI;
    for (long i = x->nloc - 1; i > 0; i--) y->a[i] = x->a[i - 1];
    y->a[0] = in;
    return DVEC_OK;
}
/* ===================== end of the library ===================== */

static double f_index(long i) { return (double)(i + 1); }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const long n = 1000;

    /* 1. error handling: an impossible vector is reported, not fatal */
    dvec *bad;
    int err = dvec_create(MPI_COMM_WORLD, P - 1, 1, &bad);
    if (rank == 0) printf("dvec_create with n = %d on %d processes: error %d (%s)\n\n", P - 1, P, err,
                          err == DVEC_ERR_SIZE ? "too few elements, as expected" : "unexpected");

    for (int isolate = 1; isolate >= 0; isolate--) {
        dvec *x, *y;
        dvec_create(MPI_COMM_WORLD, n, isolate, &x);
        dvec_create(MPI_COMM_WORLD, n, isolate, &y);
        dvec_fill(x, f_index);                                /* x = 1, 2, ..., n */

        /* the application has its own traffic on MPI_COMM_WORLD with tag 0:
           rank 1 waits for a message from anyone, which rank 0 sends after the library call */
        MPI_Request req = MPI_REQUEST_NULL;
        double app_msg = -1;
        if (P > 1 && rank == 1) MPI_Irecv(&app_msg, 1, MPI_DOUBLE, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &req);
        dvec_shift(x, y);                                     /* y = n, 1, 2, ..., n-1 */
        if (P > 1 && rank == 0) { double hello = 12345; MPI_Send(&hello, 1, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD); }
        MPI_Wait(&req, MPI_STATUS_IGNORE);

        /* check: x.y = sum i(i-1) + n*1 for i = 2..n, known in closed form */
        double dot = dvec_dot(x, y), expect = (double)(n - 1) * n * (n + 1) / 3 + n;
        int app_ok = P < 2 || rank != 1 || app_msg == 12345, all_ok;
        MPI_Allreduce(&app_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (rank == 0)
            printf("%s communicator:\n  library dot(x, shift(x)) = %.0f (expected %.0f): %s\n"
                   "  application message on rank 1: %s\n\n",
                   isolate ? "private (MPI_Comm_dup)" : "shared (no dup)", dot, expect,
                   dot == expect ? "correct" : "WRONG", all_ok ? "correct" : "WRONG (it received library data)");
        dvec_destroy(&x, isolate);
        dvec_destroy(&y, isolate);
    }
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L8–L13** The library's object. It holds its own communicator and everything derived from it: no global state, so any number of vectors on any communicators can coexist.
- **L15** Library error codes, independent of MPI's.
- **L18–L37** Creation. It is **collective** over `comm`: every process must call it, because `MPI_Comm_dup` is collective.
    - **L19–L22**: validate the arguments first. Every process computes the same condition, so all of them return the error together, and none is left waiting in a collective. The output pointer is set to NULL, so the caller can't use a half-built object.
    - **L24–L26**: the private duplicate, with errors returned instead of aborting.
    - **L27–L28**: the demonstration-only alternative: reuse the caller's communicator.
    - **L29–L34**: block distribution of n elements (Module 14) and zeroed storage.
- **L38–L42** Destruction, also collective: free the duplicate (never the caller's communicator!) and the memory, and NULL the caller's pointer.
- **L43–L45** Fill by global index. The contents don't depend on the number of processes.
- **L46–L51** The dot product: a local sum, then one `MPI_Allreduce` on the vector's communicator.
- **L53–L61** The cyclic shift. Each process sends its last element to the right neighbour and receives the left neighbour's last element as its own first, with one `MPI_Sendrecv` with tag 0. Then the local elements move up by one. The MPI return code is checked and turned into a library error.
- **L73–L77** An impossible vector (fewer elements than processes) is reported as error 1 on every process, and the program continues. Without the check, some process would own zero elements, and `dvec_shift` would read `a[-1]`.
- **L79–L105** The experiment, with and without isolation:
    - **L83**: x = 1, 2, …, n.
    - **L87–L92**: the application's own traffic on `MPI_COMM_WORLD`. Rank 1 posts a wildcard-source receive with tag 0 *before* calling the library. Rank 0 sends the value 12345 *after* the library call returns.
    - **L95**: the dot product x·shift(x), with its exact value Σᵢ₌₂ⁿ i(i − 1) + n·1 = (n − 1)n(n + 1)/3 + n. With n = 1000 that is 333 334 000, exactly representable in double precision.
    - **L96–L97**: the application's message is correct only if rank 1 received 12345. The result is combined over all processes with a logical AND.
    - **L98–L104**: report, and destroy the vectors collectively.

**Output on the course runner**

```text
dvec_create with n = 3 on 4 processes: error 1 (too few elements, as expected)

private (MPI_Comm_dup) communicator:
  library dot(x, shift(x)) = 333334000 (expected 333334000): correct
  application message on rank 1: correct

shared (no dup) communicator:
  library dot(x, shift(x)) = 336369845 (expected 333334000): WRONG
  application message on rank 1: WRONG (it received library data)
```

**Reading the results.**

- **Error handling.** The impossible vector (3 elements for 4 processes) is rejected on every process with the library's error code, and the program carries on. Every process evaluates the same condition, so no process is left waiting in a collective that the others skipped.
- **With a private communicator**, the library and the application share the same processes, the same tag 0 and a wildcard receive, and nothing goes wrong. The library's messages travel on the duplicate's context, and the application's wildcard receive on `MPI_COMM_WORLD` can't see them.
- **Without it**, both go wrong at once, and silently:
    - The application's pending wildcard receive on rank 1 was posted first, so it takes the library's message from rank 0. That message is element 250, the last one rank 0 owns.
    - The library's receive then gets the application's 12345.
    - The dot product is off by 251 · (12345 − 250) = 3 035 845.
  
    Nothing crashes, and no error is reported. In a real code, a corrupted value like this would propagate into the physics. With different timing or message sizes, the same mistake can become a deadlock or work correctly on most runs, which makes it very hard to debug.

- **Process counts.** The result is the same under the course's MPI and under Open MPI, and with 2 processes. With 1 process the program only checks error handling and the library result: there is no rank 1 to send an application message to, so nothing can be stolen.
- **The general rule.** Any code that may be called by someone else's code — a library, a solver module, a coupling layer — communicates only on a communicator it created itself. MPI's matching rules guarantee isolation only between different communicators: tags and wildcards don't provide it.
:::
