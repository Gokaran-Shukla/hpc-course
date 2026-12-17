# Cheat sheet

The essentials of the whole course on one page. Each section links back to its module.

## Compiling and running ([Module 4](modules/04-toolchain.html), [Module 31](modules/31-hpc-in-practice.html))

| Purpose | Command |
|---|---|
| OpenMP program | `gcc -O2 -fopenmp app.c -o app` (Clang: `-fopenmp`; Intel: `-qopenmp`; NVHPC: `-mp`) |
| run with 8 threads, pinned | `OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close ./app` |
| MPI program | `mpicc -O2 app.c -o app` (wrappers: `mpicc`, `mpicxx`, `mpifort`; `mpicc -show` shows the real command) |
| run 4 processes | `mpirun -np 4 ./app` (inside Slurm: `srun -n 4 ./app`) |
| hybrid | `mpicc -O2 -fopenmp ...`; `OMP_NUM_THREADS=16 srun --ntasks-per-node=8 --cpus-per-task=16 --cpu-bind=cores ./app` |
| vectorisation report | `-fopt-info-vec-optimized` (GCC), `-Rpass=loop-vectorize` (Clang) |
| tuned for this CPU | `-O3 -march=native` |
| debugging build | `-g -O0` (or `-Og`), `-fsanitize=address`, `-fsanitize=thread` |
| show thread binding | `OMP_DISPLAY_AFFINITY=true`, `srun --cpu-bind=verbose` |
| CMake | `find_package(MPI REQUIRED)`, `find_package(OpenMP REQUIRED)`, `target_link_libraries(app PRIVATE MPI::MPI_C OpenMP::OpenMP_C)` |

## OpenMP: regions and data ([Module 5](modules/05-omp-parallel.html))

| | |
|---|---|
| parallel region | `#pragma omp parallel` — a team of threads runs the block; implicit barrier at the end |
| who am I | `omp_get_thread_num()`, `omp_get_num_threads()`, `omp_get_max_threads()`, `omp_get_wtime()` |
| data-sharing | `shared(x)` · `private(x)` (uninitialised) · `firstprivate(x)` (copy in) · `lastprivate(x)` (copy out) · `default(none)` (force explicit) |
| rules | variables declared inside the region are private; loop indices of work-shared loops are private; everything else is shared by default |
| if / num_threads | `#pragma omp parallel if(n > 10000) num_threads(4)` |

## OpenMP: work sharing ([Module 6](modules/06-omp-worksharing.html))

| | |
|---|---|
| loop | `#pragma omp parallel for` (iterations must be independent) |
| schedules | `schedule(static)` equal blocks, lowest overhead · `static,c` round-robin chunks · `dynamic,c` first come, first served · `guided,c` shrinking chunks · `runtime` from `OMP_SCHEDULE` |
| nested loops | `collapse(2)` merges perfectly nested loops into one iteration space |
| reduction | `reduction(+:sum)`, also `* min max & \| ^ && \|\|`, arrays `reduction(+:a[0:n])`, `declare reduction` for custom types |
| other | `sections` / `section`, `single` (one thread, implicit barrier), `masked` (thread 0, no barrier), `nowait` (drop the implicit barrier), `ordered` |

## OpenMP: synchronisation and memory ([Module 7](modules/07-omp-sync.html))

| | |
|---|---|
| mutual exclusion | `critical` (named: `critical(name)`), `omp_lock_t` with `omp_set_lock`/`omp_unset_lock` |
| single updates | `#pragma omp atomic` (`update`, `read`, `write`, `capture`), far cheaper than critical |
| barrier | `#pragma omp barrier` (all threads of the team must reach it) |
| memory | `flush`; atomics with `seq_cst` / `acquire` / `release`; data races are undefined behaviour |
| false sharing | per-thread data in the same 64-byte cache line: pad to 64 bytes, or use local variables plus a reduction |

## OpenMP: tasks, NUMA, SIMD, offload ([Modules 8–12](modules/08-omp-tasks.html))

| | |
|---|---|
| tasks | `#pragma omp task` (inside `parallel` + `single`), `taskwait`, `taskgroup`, `depend(in: a) depend(out: b)`, `taskloop grainsize(g)`, cut-off with `if(n > cutoff)` or `final` |
| NUMA | first touch: initialise data in a parallel loop with the same schedule as the compute loops; `OMP_PLACES=cores`, `OMP_PROC_BIND=close/spread` |
| SIMD | `#pragma omp simd`, `simd reduction(+:s)`, `safelen(k)`, `aligned(p:64)`, `declare simd`, `parallel for simd` |
| GPU offload | `#pragma omp target teams distribute parallel for map(to: a[0:n]) map(from: b[0:n])`; `target data` / `target enter data` keep data on the device; `OMP_TARGET_OFFLOAD=MANDATORY` |
| tools | Archer / ThreadSanitizer for races; VTune, perf, LIKWID for performance ([Module 13](modules/13-omp-debug-tune.html)) |

## MPI: basics and point to point ([Modules 14–16](modules/14-mpi-fundamentals.html))

| | |
|---|---|
| skeleton | `MPI_Init(&argc, &argv)` · `MPI_Comm_rank(MPI_COMM_WORLD, &rank)` · `MPI_Comm_size(..., &size)` · `MPI_Finalize()` |
| blocking | `MPI_Send(buf, n, MPI_DOUBLE, dest, tag, comm)` · `MPI_Recv(buf, n, MPI_DOUBLE, src, tag, comm, &status)` |
| wildcards | `MPI_ANY_SOURCE`, `MPI_ANY_TAG`; `status.MPI_SOURCE`, `status.MPI_TAG`; `MPI_Get_count` for the length |
| no deadlock | `MPI_Sendrecv` (exchanges), or nonblocking calls; never rely on `MPI_Send` buffering (eager limit) |
| send modes | `MPI_Ssend` (synchronous: use it to test for unsafe code) · `MPI_Bsend` (buffered) · `MPI_Rsend` (ready) |
| nonblocking | `MPI_Isend` / `MPI_Irecv` → `MPI_Wait`, `MPI_Waitall`, `MPI_Test`; don't touch the buffer until completion |
| persistent | `MPI_Send_init` / `MPI_Recv_init` once, then `MPI_Startall` + `MPI_Waitall` every iteration |
| no partner | `MPI_PROC_NULL`: sends and receives complete immediately and do nothing |
| time | `MPI_Wtime()`; report the maximum over processes |

## MPI: collectives ([Module 17](modules/17-mpi-collectives.html))

| Operation | Effect | Typical cost |
|---|---|---|
| `MPI_Barrier` | everyone waits | α log P |
| `MPI_Bcast` | root → all | α log P + n/β (large n: about 2n/β) |
| `MPI_Reduce` / `MPI_Allreduce` | combine (`MPI_SUM`, `MPI_MAX`, `MPI_MINLOC`, user `MPI_Op`) to root / to all | α log P + about 2n/β |
| `MPI_Scatter(v)` / `MPI_Gather(v)` | distribute / collect pieces | α log P + n/β |
| `MPI_Allgather(v)` | everyone gets everything | α log P + n(P−1)/(Pβ) |
| `MPI_Alltoall(v)` | personalised exchange (transpose) | α(P−1) + n/β |
| `MPI_Scan` / `MPI_Exscan` | prefix reductions | α log P |
| `MPI_Iallreduce`, ... | nonblocking versions, to overlap | — |

All processes of the communicator must call a collective in the same order. `MPI_IN_PLACE` avoids a separate send buffer.

## MPI: datatypes, communicators, topologies ([Modules 18–19](modules/18-mpi-datatypes.html))

| | |
|---|---|
| column of a row-major matrix | `MPI_Type_vector(nrows, 1, ncols, MPI_DOUBLE, &t)`, then `MPI_Type_commit(&t)`; `MPI_Type_free` at the end |
| block of an array | `MPI_Type_create_subarray(ndims, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &t)` |
| structs | `MPI_Type_create_struct` with `offsetof`; `MPI_Type_create_resized` for the extent |
| split | `MPI_Comm_split(comm, color, key, &newcomm)`; `MPI_UNDEFINED` → `MPI_COMM_NULL` |
| per node | `MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node)` |
| library isolation | `MPI_Comm_dup(comm, &mine)`; `MPI_Comm_free(&mine)` |
| Cartesian grid | `MPI_Dims_create(P, 2, dims)` · `MPI_Cart_create(comm, 2, dims, periods, reorder, &cart)` · `MPI_Cart_coords` · `MPI_Cart_shift(cart, dim, 1, &src, &dst)` · `MPI_Cart_sub` |
| graph neighbours | `MPI_Dist_graph_create_adjacent`; `MPI_Neighbor_alltoall(v/w)` |

## MPI: one-sided, I/O, threads, errors ([Modules 20–22](modules/20-mpi-rma.html))

| | |
|---|---|
| windows | `MPI_Win_create` / `MPI_Win_allocate` / `MPI_Win_allocate_shared` (+ `MPI_Win_shared_query`) |
| access | `MPI_Put`, `MPI_Get`, `MPI_Accumulate`, `MPI_Fetch_and_op`, `MPI_Compare_and_swap` |
| synchronisation | `MPI_Win_fence` (active) · `MPI_Win_lock` / `MPI_Win_unlock`, `MPI_Win_lock_all` + `MPI_Win_flush` (passive) |
| parallel I/O | `MPI_File_open` (collective) · `MPI_File_set_view(fh, disp, etype, filetype, "native", info)` · `MPI_File_write_all` / `read_all` (collective, use them) · `MPI_File_write_at` |
| threads | `MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided)` — levels SINGLE < FUNNELED < SERIALIZED < MULTIPLE; check `provided` |
| errors | `MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN)`, `MPI_Error_string`; stop everything with `MPI_Abort(comm, code)` |
| version | `MPI_Get_version`, `MPI_Get_library_version` |

## Performance formulas ([Module 2](modules/02-performance-models.html), [Module 24](modules/24-performance-scalability.html))

| | |
|---|---|
| speedup, efficiency | S(P) = T₁/T_P, E(P) = S(P)/P |
| Amdahl (fixed problem) | S(P) = 1 / (s + (1 − s)/P) ≤ 1/s |
| Gustafson (scaled problem) | S(P) = s + (1 − s)·P |
| Karp–Flatt serial fraction | e = (1/S − 1/P) / (1 − 1/P) |
| message time | T(n) = α + n/β; half-performance length n½ = α·β |
| roofline | attainable FLOP/s = min(peak, bandwidth × arithmetic intensity) |
| load balance (POP) | mean / max of per-process useful time; imbalance factor = max / mean |
| halo / work ratio | 1-D strips: 2N per process (constant); 2-D blocks: 4N/√P per process (shrinking) |
| checkpoint interval (Young) | τ = √(2·C·MTBF) |
| explicit heat equation | Δt ≤ h²/(2dα) in d dimensions |

## Hybrid layout and job scripts ([Module 23](modules/23-hybrid.html), [Module 31](modules/31-hpc-in-practice.html))

- ranks per node × threads per rank = cores per node (never more)
- at least one rank per NUMA domain or socket; one rank per GPU
- request `MPI_THREAD_FUNNELED` if only the main thread calls MPI outside parallel regions; `MULTIPLE` if threads call MPI
- bind: `OMP_PLACES=cores OMP_PROC_BIND=close`, `srun --cpu-bind=cores`; verify the binding
- Slurm: `--nodes`, `--ntasks-per-node`, `--cpus-per-task`, `--time` (accurate!), `--array`, `--dependency=afterok:<id>`

## Most common bugs, and the fix

| Symptom | Likely cause | Fix |
|---|---|---|
| wrong sum, varies between runs | data race on a shared accumulator | `reduction` or `atomic` |
| slower with more threads | false sharing, too little work per thread, oversubscription | pad or use locals; bigger chunks; fewer threads |
| results change with thread or process count | floating-point order (normal) or a race or boundary bug (not normal) | compare with a tolerance; deterministic or exact reductions ([Module 31](modules/31-hpc-in-practice.html)); test several P |
| program hangs | send/send deadlock, mismatched collectives, missing receive | `MPI_Sendrecv` or nonblocking calls; same collectives on all ranks; check counts and tags |
| hangs only for large messages | relied on eager buffering of `MPI_Send` | test with `MPI_Ssend`; restructure |
| garbage in received data | buffer reused before `MPI_Wait`, wrong datatype or count | complete requests first; check the type signature |
| crash at exit or in a library | collective on `MPI_COMM_WORLD` inside a library; unfreed types or communicators | `MPI_Comm_dup` in libraries; free what you create |
| one process much slower | load imbalance, a noisy node, rank 0 doing extra serial work | measure max/mean; rebalance ([Module 25](modules/25-load-balancing.html)) |
| energy drifts in MD | missing interactions at boundaries, wrong neighbour-list criterion | skin/2 rule; check ghosts and migration ([Module 29](modules/29-particles-nbody-md.html)) |

## Tools

| Task | Tools |
|---|---|
| races (OpenMP) | Archer, ThreadSanitizer (`-fsanitize=thread`), Intel Inspector |
| MPI correctness | MUST, `MPI_Ssend` testing, the playground's deadlock detector |
| memory errors | AddressSanitizer (`-fsanitize=address`), Valgrind memcheck |
| debugging | gdb (attach to a rank), Linaro DDT, TotalView, STAT (hangs) |
| profiling | perf, gprof, VTune, LIKWID, PAPI, HPCToolkit, Score-P + Scalasca / Vampir / Cube, TAU, Linaro MAP, mpiP, Darshan (I/O) |
| building | Spack, EasyBuild, environment modules (Lmod), CMake, Apptainer |
