---
title: "MPI VI: Communicators, Groups and Topologies"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★★ Core
time: 10 h
summary: Organising processes. What a communicator is (a group plus a communication context) and why libraries need their own (MPI_Comm_dup); splitting communicators by colour and key (MPI_Comm_split) and by hardware locality (MPI_Comm_split_type with MPI_COMM_TYPE_SHARED); process groups and their set operations, MPI_Comm_create and MPI_Comm_create_group; comparing, naming and freeing communicators; Cartesian topologies (MPI_Dims_create, MPI_Cart_create with periodicity and reordering, coordinates and ranks, MPI_Cart_shift, MPI_Cart_sub for row and column communicators); distributed graph topologies (MPI_Dist_graph_create_adjacent); neighbourhood collectives (MPI_Neighbor_allgather, MPI_Neighbor_alltoall and the v and w variants) and their neighbour order; intercommunicators; attributes and caching; the MPI-4 sessions model. Project - a parallel power iteration with a 2-D block-distributed matrix on a Cartesian process grid, using row and column communicators.
---

Until now every program used `MPI_COMM_WORLD`, the communicator containing all processes. Real codes organise their processes: rows and columns of a process grid for a matrix, the processes of one node for shared memory, the processes running one component of a coupled simulation, the processes a library uses internally. Communicators provide these groupings, and **topologies** attach a structure (a grid, a graph) to a communicator, so that MPI can compute neighbours for you, map processes well onto the machine, and offer collectives over neighbours.

## 19.1 What a communicator is

A communicator combines two things:

- a **group**: an ordered set of processes; a process's position in it is its rank in that communicator (so the same process usually has different ranks in different communicators);
- a **context**: a hidden tag that keeps the communicator's messages separate. A message sent on communicator A can never be received on communicator B, even if the processes, tags and sources would match.

Two communicators exist from the start: `MPI_COMM_WORLD` (all processes started together) and `MPI_COMM_SELF` (only the calling process; useful for calling collective-based libraries, or MPI-IO, on one process). Every new communicator is created **collectively** from an existing one, and every process that obtained one should free it with `MPI_Comm_free` when done.

**Why libraries need their own communicator.** Suppose a library uses point-to-point messages internally with tag 0 on the communicator you pass it, and your code also has messages with tag 0 in flight on the same communicator: the library could receive your message, or you its. The fix is a separate context: the library calls **`MPI_Comm_dup(comm, &private)`** once, at initialisation, and uses `private` for all its own communication. The duplicate has the same group (same ranks) but a new context, so nothing can be confused. Every well-written MPI library does this.

```c norun
typedef struct { MPI_Comm comm; /* ... */ } solver;
void solver_init(solver *s, MPI_Comm user_comm) {
    MPI_Comm_dup(user_comm, &s->comm);        /* private context: our tags can't clash with the user's */
}
void solver_free(solver *s) { MPI_Comm_free(&s->comm); }
```

`MPI_Comm_compare(a, b, &result)` returns `MPI_IDENT` (the same communicator), `MPI_CONGRUENT` (same group and order, different context, e.g. a dup), `MPI_SIMILAR` (same members, different order) or `MPI_UNEQUAL`. `MPI_Comm_set_name` gives a communicator a name that debuggers and tools display.

:::quiz multi
Rank 1 sends a message with tag 5 on communicator `dup` (a duplicate of `MPI_COMM_WORLD`). Which receives on rank 0 can match it?
- [x] `MPI_Recv(…, 1, 5, dup, …)`
- [x] `MPI_Recv(…, MPI_ANY_SOURCE, MPI_ANY_TAG, dup, …)`
- [ ] `MPI_Recv(…, 1, 5, MPI_COMM_WORLD, …)`
- [ ] `MPI_Recv(…, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, …)`
> There is no "any communicator" wildcard: the context must match. That's exactly what isolates a library's messages.
:::

## 19.2 Splitting: MPI_Comm_split and MPI_Comm_split_type

**`MPI_Comm_split(comm, color, key, &newcomm)`** is called by all processes of `comm`. Processes that pass the same `color` end up in the same new communicator; within it, they are ranked by `key` (ties broken by their rank in `comm`). A process that passes `MPI_UNDEFINED` as its colour gets `MPI_COMM_NULL` and belongs to no new communicator. One call creates all the sub-communicators at once, one per colour.

```c
// mpirun -np 6
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int ncols = 3;                       /* view the 6 processes as a 2 x 3 grid */
    int row = rank / ncols, col = rank % ncols;
    MPI_Comm rowcomm;
    MPI_Comm_split(MPI_COMM_WORLD, row, col, &rowcomm);     /* same row = same colour; rank = col */
    int rrank, rsize, rowsum;
    MPI_Comm_rank(rowcomm, &rrank);
    MPI_Comm_size(rowcomm, &rsize);
    MPI_Allreduce(&rank, &rowsum, 1, MPI_INT, MPI_SUM, rowcomm);   /* a collective on one row */
    printf("world rank %d: row %d, rank %d of %d in its row, row sum of world ranks %d\n",
           rank, row, rrank, rsize, rowsum);
    MPI_Comm_free(&rowcomm);
    MPI_Finalize();
    return 0;
}
```

Typical uses: rows and columns of a process grid (Cartesian topologies do it for you, section 19.4), a subset of processes for I/O or a coarse-grid solve (colour 0 for the chosen processes, `MPI_UNDEFINED` for the others), the processes working on one of several independent tasks (ensembles, parameter sweeps), and reversing or permuting ranks (one colour, key = new position).

**`MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, key, MPI_INFO_NULL, &nodecomm)`** splits by **hardware**: processes that can share memory, i.e. those on the same node, end up together. It's the standard way to find out which processes are on your node: for hybrid programming (Module 23), for shared-memory windows (Module 20), and for hierarchical algorithms (combine within a node first, then between nodes using one "leader" per node, found by splitting `MPI_COMM_WORLD` again with colour = (node rank == 0)). MPI-4 adds `MPI_COMM_TYPE_HW_GUIDED` and `MPI_COMM_TYPE_HW_UNGUIDED` for splitting by other hardware levels (sockets, NUMA domains, caches), where implementations support them.

:::quiz single
Eight processes call `MPI_Comm_split(MPI_COMM_WORLD, rank % 2, -rank, &c)`. What is the rank of world rank 2 in `c`?
- [ ] 1
- [x] 2
- [ ] 0
- [ ] 3
> Colour 0 holds world ranks 0, 2, 4, 6. Keys are 0, −2, −4, −6, so the order is 6, 4, 2, 0: world rank 2 has rank 2.
:::

:::exercise Row sums with MPI_Comm_split
The processes form a grid with `ncols` columns, filled row by row (world rank r is in row r / ncols, column r % ncols). `row_sum(value, ncols)` must return the sum of `value` over all processes in the caller's **row**. The starter's split puts the wrong processes together. Fix it.
```c starter
#include <mpi.h>
double row_sum(double value, int ncols) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm rowc;
    MPI_Comm_split(MPI_COMM_WORLD, rank % ncols, rank, &rowc);
    double s;
    MPI_Allreduce(&value, &s, 1, MPI_DOUBLE, MPI_SUM, rowc);
    MPI_Comm_free(&rowc);
    return s;
}
```
```c solution
#include <mpi.h>
double row_sum(double value, int ncols) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm rowc;
    MPI_Comm_split(MPI_COMM_WORLD, rank / ncols, rank, &rowc);   /* colour = row index */
    double s;
    MPI_Allreduce(&value, &s, 1, MPI_DOUBLE, MPI_SUM, rowc);     /* only this row takes part */
    MPI_Comm_free(&rowc);
    return s;
}
```
```c tests
// mpirun -np 6
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    double v = 1 << rank;                              /* 1, 2, 4, 8, 16, 32 */
    double s3 = row_sum(v, 3);                         /* rows {0,1,2} and {3,4,5} */
    CHECK_DBL(s3, rank < 3 ? 7 : 56, 0);
    double s2 = row_sum(v, 2);                         /* rows {0,1}, {2,3}, {4,5} */
    CHECK_DBL(s2, (rank / 2 == 0) ? 3 : (rank / 2 == 1) ? 12 : 48, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** The colour decides membership: all processes in the same row must pass the same colour, and the row index of rank r is `r / ncols`. The starter's `rank % ncols` is the **column** index, so it grouped columns: with 3 columns, rank 0 summed ranks 0 and 3 (1 + 8 = 9 instead of 7). The key `rank` keeps the original order within the row (any increasing key would do).
- **L8** The allreduce runs on the row communicator: each row computes its own sum, independently and concurrently.
- **L9** Each call creates a communicator, so each call frees it; creating communicators is collective and relatively expensive, so real code creates them once and keeps them.
:::

## 19.3 Groups

A **group** (`MPI_Group`) is just an ordered set of processes, with no context: you can't communicate on it, but you can manipulate it locally (no communication) and then create a communicator from it.

- `MPI_Comm_group(comm, &g)`: the group of a communicator.
- `MPI_Group_incl(g, n, ranks, &new)` / `MPI_Group_excl`: the listed ranks (in that order) / all except them; `MPI_Group_range_incl`/`_excl` take (first, last, stride) triplets.
- `MPI_Group_union`, `MPI_Group_intersection`, `MPI_Group_difference`: set operations (ordered by the first group, then the second).
- `MPI_Group_size`, `MPI_Group_rank` (`MPI_UNDEFINED` if not a member), `MPI_Group_translate_ranks` (the ranks of some processes of group 1 in group 2; e.g. "which world ranks are the members of my sub-communicator?"), `MPI_Group_compare`, `MPI_Group_free`.

To turn a group into a communicator:

- **`MPI_Comm_create(comm, group, &newcomm)`**: collective over **all** of `comm`; members get the new communicator, the others `MPI_COMM_NULL`.
- **`MPI_Comm_create_group(comm, group, tag, &newcomm)`** (MPI-3): collective only over the **members** of `group`. Non-members don't have to take part, which matters when only some processes know that the new communicator is needed (e.g. dynamic load balancing, fault recovery).

```c
// mpirun -np 6
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Group world, evens;
    MPI_Comm_group(MPI_COMM_WORLD, &world);
    int range[1][3] = {{0, 5, 2}};                       /* ranks 0 to 5, step 2 */
    MPI_Group_range_incl(world, 1, range, &evens);
    MPI_Comm ec;
    MPI_Comm_create(MPI_COMM_WORLD, evens, &ec);         /* all of MPI_COMM_WORLD calls it */
    if (ec != MPI_COMM_NULL) {
        int er, prod, one = rank + 1;
        MPI_Comm_rank(ec, &er);
        MPI_Allreduce(&one, &prod, 1, MPI_INT, MPI_PROD, ec);   /* 1 * 3 * 5 */
        printf("world rank %d is rank %d in the even communicator; product %d\n", rank, er, prod);
        MPI_Comm_free(&ec);
    } else {
        printf("world rank %d is not a member\n", rank);
    }
    MPI_Group_free(&evens);
    MPI_Group_free(&world);
    MPI_Finalize();
    return 0;
}
```

For simple partitions, `MPI_Comm_split` is shorter; groups are useful when the membership is computed as sets, or with `MPI_Comm_create_group`.

## 19.4 Cartesian topologies

Most domain decompositions are grids of processes. A **Cartesian topology** attaches a d-dimensional grid structure to a communicator:

**`MPI_Dims_create(P, d, dims)`** chooses a balanced factorisation of P into d dimensions (as close to equal as possible, in non-increasing order). Entries of `dims` that are non-zero on input are kept fixed. E.g. P = 12, d = 2 → {4, 3}; P = 12, d = 3 → {3, 2, 2}; P = 7, d = 2 → {7, 1}.

**`MPI_Cart_create(comm, d, dims, periods, reorder, &cart)`** creates a new communicator whose processes are arranged in a `dims[0] × … × dims[d−1]` grid, numbered in **row-major order** (the last dimension varies fastest). `periods[i]` makes dimension i periodic (a ring/torus). With `reorder = 1` the implementation may **renumber** the processes to map the grid onto the machine better (e.g. neighbours on the same node); then a process's rank in `cart` may differ from its rank in `comm`, so always use the rank in `cart`. Processes beyond the product of `dims` get `MPI_COMM_NULL`.

Querying the grid:

- `MPI_Cart_coords(cart, rank, d, coords)`: coordinates of a rank;
- `MPI_Cart_rank(cart, coords, &rank)`: rank at given coordinates (coordinates outside the grid wrap around in periodic dimensions, and are erroneous in non-periodic ones);
- **`MPI_Cart_shift(cart, direction, disp, &source, &dest)`**: for a shift by `disp` along dimension `direction`, the rank to receive from (`source`, at coordinate − disp) and to send to (`dest`, at + disp); `MPI_PROC_NULL` past a non-periodic boundary. This is exactly what an `MPI_Sendrecv` needs, and the normal way to find halo neighbours: `MPI_Cart_shift(cart, 0, 1, &north, &south)` and `MPI_Cart_shift(cart, 1, 1, &west, &east)`;
- `MPI_Cartdim_get`, `MPI_Cart_get` (dims, periods and own coordinates), `MPI_Topo_test` (which kind of topology a communicator has).

**`MPI_Cart_sub(cart, remain_dims, &sub)`** splits the grid into lower-dimensional sub-grids: `remain_dims[i] = 1` keeps dimension i. For a 2-D grid, {0, 1} gives each process the communicator of its **row** (processes with the same coordinate 0, ranked by coordinate 1), and {1, 0} that of its **column**. Row and column communicators are what distributed linear algebra (this module's project, SUMMA and ScaLAPACK in Module 27) and 2-D FFTs need.

```c
// mpirun -np 6
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[2] = {0, 0}, periods[2] = {1, 0};          /* periodic in dimension 0 only */
    MPI_Dims_create(size, 2, dims);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    int c[2], up, down, left, right;
    MPI_Cart_coords(cart, rank, 2, c);
    MPI_Cart_shift(cart, 0, 1, &up, &down);              /* along dimension 0: wraps round */
    MPI_Cart_shift(cart, 1, 1, &left, &right);           /* along dimension 1: PROC_NULL at ends */
    for (int r = 0; r < size; r++) {
        if (r == rank) {
            printf("rank %d at (%d,%d): up %2d down %2d left %2d right %2d\n",
                   rank, c[0], c[1], up, down, left, right);
            fflush(stdout);
        }
        MPI_Barrier(cart);
    }
    if (rank == 0) printf("(MPI_PROC_NULL = %d, grid %d x %d)\n", MPI_PROC_NULL, dims[0], dims[1]);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
```

:::quiz single
In a 4 × 3 Cartesian grid (row-major numbering, no reordering), what are the coordinates of rank 7, and its `MPI_Cart_shift(cart, 1, 1, &src, &dst)` result with non-periodic dimensions?
- [x] (2, 1); src = 6, dst = 8
- [ ] (1, 3); src = 6, dst = 8
- [ ] (2, 1); src = 4, dst = 10
- [ ] (1, 2); src = 4, dst = 10
> Rank = c0·3 + c1, so 7 = 2·3 + 1. Shifting along dimension 1 changes c1 by ±1: ranks 6 and 8. Along dimension 0 it would be 4 and 10.
:::

:::exercise Neighbours on a torus
`torus_neighbours(&west, &east, &north, &south)` must create a 2-D Cartesian communicator over all processes, with a balanced grid from `MPI_Dims_create` and **both** dimensions periodic (a torus), and return the ranks (in that communicator, which is built without reordering) of the four neighbours: north/south along dimension 0, west/east along dimension 1. The starter's neighbours at the grid edges are wrong. Fix it.
```c starter
#include <mpi.h>
void torus_neighbours(int *west, int *east, int *north, int *south) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[2] = {0, 0}, periods[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Cart_shift(cart, 0, 1, north, south);
    MPI_Cart_shift(cart, 1, 1, west, east);
    MPI_Comm_free(&cart);
}
```
```c solution
#include <mpi.h>
void torus_neighbours(int *west, int *east, int *north, int *south) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[2] = {0, 0}, periods[2] = {1, 1};             /* wrap around in both dimensions */
    MPI_Dims_create(size, 2, dims);                        /* e.g. 6 -> 3 x 2 */
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Cart_shift(cart, 0, 1, north, south);              /* source = coordinate - 1, dest = + 1 */
    MPI_Cart_shift(cart, 1, 1, west, east);
    MPI_Comm_free(&cart);                                  /* the ranks stay valid numbers */
}
```
```c tests
// mpirun -np 6
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    int w, e, n, s;
    torus_neighbours(&w, &e, &n, &s);                  /* 3 x 2 grid: rank = 2 * row + col */
    int row = rank / 2, col = rank % 2;
    CHECK_INT(n, 2 * ((row + 2) % 3) + col);
    CHECK_INT(s, 2 * ((row + 1) % 3) + col);
    CHECK_INT(w, 2 * row + (col + 1) % 2);
    CHECK_INT(e, 2 * row + (col + 1) % 2);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L5** `periods = {1, 1}` makes both dimensions rings. The starter's `{0, 0}` gave `MPI_PROC_NULL` beyond the edges (e.g. rank 0 had no north or west neighbour).
- **L6** For 6 processes, `MPI_Dims_create` returns {3, 2}: 3 rows (dimension 0) and 2 columns (dimension 1).
- **L8** Without reordering, the ranks in `cart` equal those in `MPI_COMM_WORLD`, and rank = 2·row + column (row-major).
- **L9–L10** `MPI_Cart_shift(cart, dir, 1, &src, &dst)`: `src` is the neighbour at coordinate − 1 (north, west) and `dst` the one at + 1 (south, east). With only 2 columns, the west and east neighbours are the same process, as the test expects.
- **L11** The neighbour ranks are plain integers and remain meaningful in `MPI_COMM_WORLD` because there was no reordering. (With `reorder = 1` you must keep using `cart`.)
:::

:::exercise Column communicators with MPI_Cart_sub
`column_max(value)` builds a 2-D Cartesian grid over all processes (balanced dims, non-periodic, no reordering) and must return the maximum of `value` over the processes in the caller's **column** (same coordinate in dimension 1). The starter keeps the wrong dimension. Fix it.
```c starter
#include <mpi.h>
double column_max(double value) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[2] = {0, 0}, periods[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    MPI_Comm cart, colc;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int remain[2] = {0, 1};
    MPI_Cart_sub(cart, remain, &colc);
    double m;
    MPI_Allreduce(&value, &m, 1, MPI_DOUBLE, MPI_MAX, colc);
    MPI_Comm_free(&colc);
    MPI_Comm_free(&cart);
    return m;
}
```
```c solution
#include <mpi.h>
double column_max(double value) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[2] = {0, 0}, periods[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    MPI_Comm cart, colc;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int remain[2] = {1, 0};                       /* keep dimension 0: vary the row, fix the column */
    MPI_Cart_sub(cart, remain, &colc);
    double m;
    MPI_Allreduce(&value, &m, 1, MPI_DOUBLE, MPI_MAX, colc);
    MPI_Comm_free(&colc);
    MPI_Comm_free(&cart);
    return m;
}
```
```c tests
// mpirun -np 6
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    double v = (rank * 5) % 6;                         /* 0 5 4 3 2 1 */
    double m = column_max(v);                          /* 3 x 2 grid: columns {0,2,4} and {1,3,5} */
    CHECK_DBL(m, rank % 2 == 0 ? 4 : 5, 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L9** `remain_dims[i] = 1` means "dimension i varies within the sub-communicator". A column is the set of processes with the same column coordinate (dimension 1) and all row coordinates (dimension 0), so dimension 0 is kept: {1, 0}. The starter's {0, 1} kept dimension 1, giving **row** communicators: rank 0 then took the maximum over ranks 0 and 1 (5 instead of 4).
- **L10** One call creates all the column communicators at once (like `MPI_Comm_split` with colour = column coordinate, key = row coordinate).
- **L12** The reduction runs independently in each column.
:::

## 19.5 Graph topologies

When the communication pattern isn't a grid (unstructured meshes, irregular domain decompositions, sparse matrices), describe it as a **graph**: each process lists the processes it receives from (sources) and sends to (destinations).

**`MPI_Dist_graph_create_adjacent(comm, indegree, sources, sourceweights, outdegree, destinations, destweights, info, reorder, &graph)`**: each process specifies only **its own** neighbours (a "distributed" description, scalable to large P). Weights (or `MPI_UNWEIGHTED`) can describe communication volumes, which an implementation may use when `reorder = 1` to place heavily communicating processes close together. `MPI_Dist_graph_neighbors_count` and `MPI_Dist_graph_neighbors` query the lists back. (`MPI_Dist_graph_create` lets any process specify any edges; the old `MPI_Graph_create` requires the whole graph on every process and doesn't scale.)

The main reason to create a graph topology is to use neighbourhood collectives on it.

## 19.6 Neighbourhood collectives

**Neighbourhood collectives** (MPI-3) are collectives over the neighbours defined by a topology, rather than over all processes:

- **`MPI_Neighbor_allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm)`**: send the **same** data to every destination neighbour, receive one block from every source neighbour.
- **`MPI_Neighbor_alltoall`**: send a **different** block to each neighbour, receive one from each: a complete halo exchange in one call.
- `…v` and `…w` variants with per-neighbour counts, displacements (and types, for w), and nonblocking (`MPI_Ineighbor_…`) and, in MPI-4, persistent versions.

**The neighbour order** decides which block goes where. For a graph topology, it's the order of the `sources` and `destinations` lists. For a **Cartesian** topology, it's fixed by the standard: for each dimension in order, first the neighbour in the **negative** direction, then the one in the **positive** direction, i.e. the (source, dest) pairs returned by `MPI_Cart_shift(cart, i, 1, …)` for i = 0, 1, …. In 2-D: [−dim0, +dim0, −dim1, +dim1] = [north, south, west, east]. A missing neighbour (`MPI_PROC_NULL` at a non-periodic boundary) still occupies its slot; nothing is sent there and its receive block is left untouched.

```c
// mpirun -np 4
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[1] = {size}, periods[1] = {1};
    MPI_Comm ring;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &ring);
    MPI_Comm_rank(ring, &rank);
    double send[2] = {rank + 0.1, rank + 0.2};      /* [to left neighbour, to right neighbour] */
    double recv[2];                                 /* [from left, from right] */
    MPI_Neighbor_alltoall(send, 1, MPI_DOUBLE, recv, 1, MPI_DOUBLE, ring);
    printf("rank %d: from left %.1f, from right %.1f\n", rank, recv[0], recv[1]);
    MPI_Comm_free(&ring);
    MPI_Finalize();
    return 0;
}
```

Each rank receives, from its left neighbour, the block that neighbour sent to **its** right (x.2), and from its right neighbour the block sent to its left (x.1): the halo exchange of a periodic 1-D domain in one call.

Advantages over hand-written point-to-point: shorter code, no tag bookkeeping, and the implementation may optimise the whole exchange (schedule it, use the topology mapping, or aggregate messages to the same node).

:::exercise Neighbour order in a Cartesian topology
`left_minus_right(x)` is called on every process of a periodic 1-D ring; each process contributes `x`, and the function must return (value of the left neighbour) − (value of the right neighbour), using `MPI_Neighbor_allgather` on a 1-D periodic Cartesian communicator (no reordering). The starter assumes the wrong neighbour order. Fix it.
```c starter
#include <mpi.h>
double left_minus_right(double x) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[1] = {size}, periods[1] = {1};
    MPI_Comm ring;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &ring);
    double nb[2];
    MPI_Neighbor_allgather(&x, 1, MPI_DOUBLE, nb, 1, MPI_DOUBLE, ring);
    MPI_Comm_free(&ring);
    return nb[1] - nb[0];
}
```
```c solution
#include <mpi.h>
double left_minus_right(double x) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dims[1] = {size}, periods[1] = {1};
    MPI_Comm ring;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &ring);
    double nb[2];                                        /* [negative direction, positive direction] */
    MPI_Neighbor_allgather(&x, 1, MPI_DOUBLE, nb, 1, MPI_DOUBLE, ring);
    MPI_Comm_free(&ring);
    return nb[0] - nb[1];                                /* left (rank - 1) minus right (rank + 1) */
}
```
```c tests
// mpirun -np 5
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CM_RANK(rank);
    double x = rank * rank;                            /* 0 1 4 9 16 */
    int l = (rank - 1 + size) % size, r = (rank + 1) % size;
    CHECK_DBL(left_minus_right(x), (double)(l * l) - (double)(r * r), 0);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L8** For a Cartesian topology, neighbourhood collectives order the neighbours by dimension and, within a dimension, **negative direction first**: slot 0 is the source of `MPI_Cart_shift(ring, 0, 1, …)`, i.e. rank − 1 (the left neighbour), slot 1 is rank + 1.
- **L9** Every process sends its `x` to both neighbours and receives one value from each, into those slots.
- **L11** Left minus right is `nb[0] − nb[1]`. The starter had the slots swapped and returned the negative (except where both neighbours have the same value).
:::

## 19.7 Intercommunicators

The communicators so far are **intracommunicators**: communication among the members of one group. An **intercommunicator** connects **two disjoint groups**: in point-to-point calls, ranks refer to the **remote** group, and collectives move data between the groups (e.g. a broadcast from a root in one group to all processes of the other). They're used for coupling different programs or components (an ocean model and an atmosphere model, a solver and a visualisation process), and they are what `MPI_Comm_spawn` (dynamic process creation) and `MPI_Comm_connect`/`MPI_Comm_accept` return.

- `MPI_Intercomm_create(local_comm, local_leader, peer_comm, remote_leader, tag, &inter)`: built from two intracommunicators whose leaders can talk to each other through `peer_comm`.
- `MPI_Intercomm_merge(inter, high, &intra)`: merge the two groups into one intracommunicator (`high` decides which group's ranks come first).
- `MPI_Comm_test_inter`, `MPI_Comm_remote_size`, `MPI_Comm_remote_group`.

```c
// mpirun -np 6
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int group = rank < 2 ? 0 : 1;                      /* "solver" (ranks 0-1), "analysis" (2-5) */
    MPI_Comm local, inter, merged;
    MPI_Comm_split(MPI_COMM_WORLD, group, rank, &local);
    /* leaders: rank 0 of each local comm; their world ranks are 0 and 2 */
    MPI_Intercomm_create(local, 0, MPI_COMM_WORLD, group == 0 ? 2 : 0, 99, &inter);
    int lr, rsize;
    MPI_Comm_rank(local, &lr);
    MPI_Comm_remote_size(inter, &rsize);
    if (group == 0 && lr == 0) {                       /* solver rank 0 -> every analysis process */
        for (int k = 0; k < rsize; k++) {
            double v = 1.5 * k;
            MPI_Send(&v, 1, MPI_DOUBLE, k, 0, inter);  /* k = rank in the REMOTE group */
        }
    } else if (group == 1) {
        double v;
        MPI_Recv(&v, 1, MPI_DOUBLE, 0, 0, inter, MPI_STATUS_IGNORE);   /* from remote rank 0 */
        printf("analysis rank %d (remote group: %d processes) received %g\n", lr, rsize, v);
    }
    MPI_Intercomm_merge(inter, group, &merged);        /* group 0 first (high = 0), then group 1 */
    int mr, msize;
    MPI_Comm_rank(merged, &mr);
    MPI_Comm_size(merged, &msize);
    int total;
    MPI_Allreduce(&mr, &total, 1, MPI_INT, MPI_SUM, merged);
    if (mr == 0) printf("merged intracommunicator: %d processes, sum of ranks %d\n", msize, total);
    MPI_Comm_free(&merged);
    MPI_Comm_free(&inter);
    MPI_Comm_free(&local);
    MPI_Finalize();
    return 0;
}
```

Collectives on an intercommunicator move data **between** the groups. In an intercommunicator broadcast, for example, the root passes `MPI_ROOT`, the other processes of its group pass `MPI_PROC_NULL`, and all processes of the receiving group pass the root's rank in the remote group: `MPI_Bcast(&v, 1, MPI_DOUBLE, lr == 0 ? MPI_ROOT : MPI_PROC_NULL, inter)` in the sending group, `MPI_Bcast(&v, 1, MPI_DOUBLE, 0, inter)` in the other. (The course's MPI supports point-to-point communication and merging on intercommunicators, but not intercommunicator collectives, so this one isn't runnable here.)

## 19.8 Attributes, info and sessions

**Attributes** let you attach data to a communicator ("caching"): `MPI_Comm_create_keyval` creates a key with copy and delete callbacks (called when the communicator is duplicated or freed), `MPI_Comm_set_attr` / `MPI_Comm_get_attr` / `MPI_Comm_delete_attr` store and retrieve. Libraries use them to keep per-communicator state, e.g. their private duplicate, created on the first call and found again later. Predefined attributes of `MPI_COMM_WORLD` include `MPI_TAG_UB` (the largest tag; at least 32767), `MPI_WTIME_IS_GLOBAL` (whether clocks are synchronised across processes) and `MPI_UNIVERSE_SIZE`.

**Info objects** (`MPI_Info`) pass key–value hints: `MPI_Comm_set_info`, `MPI_Comm_dup_with_info` (e.g. `"mpi_assert_no_any_source" = "true"`, MPI-4 assertions that let the implementation optimise matching).

**Sessions (MPI-4)** are an alternative to `MPI_Init`: `MPI_Session_init` gives a library its own isolated MPI instance; it asks for **process sets** (`"mpi://WORLD"`, `"mpi://SELF"`, implementation-defined ones), makes a group from one with `MPI_Group_from_session_pset`, and a communicator with `MPI_Comm_create_from_group`. Different components can initialise and finalise MPI independently, and MPI can be re-initialised; `MPI_COMM_WORLD` doesn't exist in the sessions model. Adoption is growing in libraries; applications mostly still use the world model.

## Review quiz

:::quiz single
Why should a library call `MPI_Comm_dup` on the communicator it is given?
- [ ] To get more processes
- [ ] To get faster collectives
- [x] To get a private communication context, so its messages can never match the application's
- [ ] Because a communicator can only be used by one function
> The duplicate has the same group and ranks but a separate context.
:::

:::quiz multi
Which statements about `MPI_Comm_split` are true?
- [x] It must be called by all processes of the parent communicator
- [x] Processes with the same colour form one new communicator
- [x] The key determines the rank order in the new communicator
- [ ] Each colour requires a separate call
- [x] `MPI_UNDEFINED` as colour gives `MPI_COMM_NULL`
> One collective call creates all the sub-communicators.
:::

:::quiz single
Which call gives the processes that share a node their own communicator?
- [ ] `MPI_Comm_split(comm, node_id, rank, &c)`, after looking up the node's IP address
- [x] `MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &c)`
- [ ] `MPI_Comm_dup(MPI_COMM_SELF, &c)`
- [ ] `MPI_Cart_sub` with `remain_dims = {0}`
> Split by hostname also works, but split_type is portable and is defined as "processes that can create shared memory".
:::

:::quiz single
`MPI_Dims_create(12, 3, dims)` with `dims = {0, 0, 0}` gives:
- [ ] {4, 3, 1}
- [x] {3, 2, 2}
- [ ] {2, 2, 3}
- [ ] {12, 1, 1}
> As balanced as possible, in non-increasing order.
:::

:::quiz multi
`MPI_Cart_create` is called with `reorder = 1`. Which statements are true?
- [x] A process's rank in the new communicator may differ from its rank in the old one
- [x] Neighbour ranks from `MPI_Cart_shift` refer to the new communicator
- [ ] The processes migrate to different nodes
- [ ] The grid's dimensions may change
> Reordering only renumbers processes (to map the grid better onto the hardware). Nothing moves.
:::

:::quiz single
On a 3 × 4 non-periodic Cartesian grid, what does `MPI_Cart_shift(cart, 0, 1, &src, &dst)` return on the process at coordinates (0, 2)?
- [ ] src = 2, dst = 10
- [x] src = `MPI_PROC_NULL`, dst = 6
- [ ] src = 1, dst = 3
- [ ] src = 10, dst = 6
> Rank = 4·c0 + c1. Along dimension 0, coordinate −1 doesn't exist (non-periodic); +1 is (1, 2) = rank 6.
:::

:::quiz single
In a 2-D Cartesian communicator, `MPI_Neighbor_alltoall` with `sendcount = 1` sends `sendbuf[k]` to neighbour k. In which order are the neighbours?
- [ ] North, east, south, west
- [x] −dim0, +dim0, −dim1, +dim1
- [ ] Increasing rank
- [ ] The order is implementation-defined
> Per dimension, negative direction first — the source then the destination of MPI_Cart_shift.
:::

:::quiz multi
What is true of `MPI_Comm_create_group` compared with `MPI_Comm_create`?
- [x] Only the members of the group need to call it
- [ ] It doesn't need a parent communicator
- [x] It takes a tag, to distinguish concurrent creations
- [ ] It creates an intercommunicator
> MPI_Comm_create is collective over the whole parent communicator; create_group only over the group.
:::

:::quiz single
In an intercommunicator, what does the rank argument of `MPI_Send` refer to?
- [ ] A rank in the local group
- [x] A rank in the remote group
- [ ] A rank in `MPI_COMM_WORLD`
- [ ] Either, depending on a flag
> Point-to-point on an intercommunicator always addresses the other group.
:::

:::quiz multi
Which are good reasons to create a distributed graph topology?
- [x] To use neighbourhood collectives for an irregular halo exchange
- [x] To let the MPI library reorder processes according to communication weights
- [ ] To enable point-to-point communication between non-neighbours
- [ ] To make `MPI_COMM_WORLD` faster
> A topology adds information; it never restricts point-to-point communication.
:::

## Challenge questions

1. **Hierarchical allreduce.** Using `MPI_Comm_split_type` and `MPI_Comm_split`, design an allreduce that first reduces within each node, then across one leader per node, then broadcasts within the node. When can it beat a plain `MPI_Allreduce`?

:::answer Answer
`MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node)`; `MPI_Comm_rank(node, &nr)`; `MPI_Comm_split(MPI_COMM_WORLD, nr == 0 ? 0 : MPI_UNDEFINED, 0, &leaders)`. Then: `MPI_Reduce(x, tmp, n, …, 0, node)`; on leaders `MPI_Allreduce(MPI_IN_PLACE, tmp, n, …, leaders)`; `MPI_Bcast(tmp, n, …, 0, node)`. The inter-node step involves only one process per node, so the number of network messages and the latency term drop from ~log₂ P to ~log₂ (number of nodes), and the network carries one stream per node instead of one per core. Modern MPI libraries already do this internally (topology-aware collectives), so the hand-written version rarely beats `MPI_Allreduce` on a well-configured system; it can help with a poorly tuned library, or when you also exploit shared memory for the intra-node part (a shared-memory window, Module 20, avoids the intra-node messages altogether). Measure before keeping it.
:::

2. **The power iteration's redistribution.** In this module's project, y = A x comes out distributed over grid column 0 (by row blocks), while x must be distributed over grid row 0 (by column blocks). Why does this work only for a square process grid, and how would you generalise it?

:::answer Answer
Row block r of y has the same index range as column block r of x only if the matrix's rows and columns are divided into the same number of blocks with the same sizes, i.e. pr = pc (and the same block distribution function). With pr ≠ pc, the index ranges of the two distributions don't align: one y block overlaps several x blocks. Generalisations: (a) gather y on the column-0 communicator into a full vector (or `MPI_Allgatherv` it), then let each grid column extract its x block — simple, O(N) memory per process; (b) a proper redistribution with `MPI_Alltoallv` on the grid communicator, where each process computes which parts of its y block belong to which x block; (c) use a 2-D block-cyclic distribution (as ScaLAPACK does) with the vector stored in a consistent "row" or "column" distribution and transposition routines. In the project, the square-grid restriction keeps the code short; the abort check makes the assumption explicit.
:::

3. **Library isolation in practice.** A library posts `MPI_Irecv(…, MPI_ANY_SOURCE, MPI_ANY_TAG, comm, …)` internally and the application uses `comm` for its own messages too. Describe a failure, and explain why tags alone can't fix it.

:::answer Answer
While the library's wildcard receive is posted, any application message on `comm` can match it: the library gets data it doesn't understand (wrong size, wrong meaning), and the application's own receive later waits for a message that was consumed: a hang, or worse, silent corruption. Choosing "unusual" tags doesn't help when either side uses `MPI_ANY_TAG`, and different libraries can't coordinate their tag ranges anyway. A separate context does: `MPI_Comm_dup` at initialisation (cached as an attribute on the user's communicator, so later calls find it again) guarantees that no message on the duplicate can match a receive on the original, whatever the tags or wildcards.
:::

## Plan your project: power iteration with a 2-D block-distributed matrix

Compute the largest eigenvalue of the symmetric N × N matrix A with entries aᵢⱼ = 1 / (1 + |i − j|), N = 1200, by the **power iteration** xₖ₊₁ = A xₖ / ‖A xₖ‖, with the matrix distributed in 2-D blocks over a **square** process grid (P = 1, 4, 9, …):

1. Create a 2-D Cartesian communicator with `MPI_Dims_create` and `MPI_Cart_create` (allowing reordering), and **row** and **column** communicators with `MPI_Cart_sub`.
2. Each process generates only its own block A₍ᵣ,꜀₎ of the matrix (rows of row block r, columns of column block c); the matrix is never stored on one process.
3. Keep x distributed by column blocks on grid row 0. Each iteration: **broadcast** x's block c down grid column c; multiply locally; **reduce** the partial products along each grid row to grid column 0; compute ‖y‖ with an allreduce on column 0 and normalise; **send** block r of y from process (r, 0) to process (0, r), where it becomes x's block r.
4. Print the eigenvalue estimate ‖A xₖ‖ for the first and the last iterations, the grid shape and which world rank got which grid position.

**Design decisions**

- With `reorder = 1`, use ranks in the Cartesian communicator everywhere (computing destinations with `MPI_Cart_rank` from coordinates), never world ranks.
- The row communicator's ranks equal the column coordinate and the column communicator's ranks equal the row coordinate, so "root 0" in them means grid column 0 and grid row 0, respectively.
- Only grid column 0 takes part in the norm's allreduce: the column-0 communicator contains exactly those processes.
- Check that the grid is square and abort with a clear message otherwise.
- The vector update on (0, 0) is a local copy (it is both the sender and the receiver).

**Milestones**: (1) the grid, the communicators and a printout of coordinates; (2) the matrix–vector product, checked against a serial product for P = 1; (3) the iteration and the redistribution; (4) compare λ for P = 1, 4 and 9.

**Extensions**: use a Rayleigh quotient xᵀAx for a faster-converging estimate; replace the send/receive redistribution by `MPI_Allgatherv` on the column-0 communicator plus a broadcast along grid row 0, and support non-square grids; time the communication separately from the computation.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define N 1200             /* matrix order */
#define ITERS 60

/* the matrix: symmetric, A[i][j] = 1 / (1 + |i - j|), never stored globally */
static double a_ij(long i, long j) { return 1.0 / (1.0 + labs(i - j)); }

/* block distribution of n items over p parts: start and length of part k */
static int bstart(int n, int p, int k) { return k * (n / p) + (k < n % p ? k : n % p); }
static int blen(int n, int p, int k) { return n / p + (k < n % p); }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* 1. a 2-D process grid; reordering allowed, so use the new communicator's ranks */
    int dims[2] = {0, 0}, periods[2] = {0, 0}, coords[2];
    MPI_Dims_create(size, 2, dims);
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid);
    MPI_Comm_rank(grid, &rank);
    MPI_Cart_coords(grid, rank, 2, coords);
    int pr = dims[0], pc = dims[1], r = coords[0], c = coords[1];
    if (pr != pc) {                               /* the vector redistribution needs a square grid */
        if (rank == 0) fprintf(stderr, "this program needs a square number of processes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* 2. row and column communicators */
    MPI_Comm rowc, colc;
    int keep_row[2] = {0, 1}, keep_col[2] = {1, 0};
    MPI_Cart_sub(grid, keep_row, &rowc);          /* processes with the same r; rank in it = c */
    MPI_Cart_sub(grid, keep_col, &colc);          /* processes with the same c; rank in it = r */

    /* 3. my block of A: rows of block r, columns of block c */
    int i0 = bstart(N, pr, r), m = blen(N, pr, r);
    int j0 = bstart(N, pc, c), n = blen(N, pc, c);
    double *A = malloc((size_t)m * n * sizeof(double));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) A[(size_t)i * n + j] = a_ij(i0 + i, j0 + j);

    /* x is distributed by column blocks over the processes of grid row 0;
       y = A x comes out distributed by row blocks over grid column 0 */
    int nx = blen(N, pc, c);
    double *x = malloc(nx * sizeof(double)), *ypart = malloc(m * sizeof(double));
    double *y = malloc(m * sizeof(double));
    for (int j = 0; j < nx; j++) x[j] = 1 / sqrt(N);  /* start: all equal, norm 1 */
    double lambda = 0;
    double t0 = MPI_Wtime();
    for (int it = 0; it < ITERS; it++) {
        MPI_Bcast(x, nx, MPI_DOUBLE, 0, colc);                    /* x_c down column c   */
        for (int i = 0; i < m; i++) {                             /* local block product */
            double s = 0;
            for (int j = 0; j < n; j++) s += A[(size_t)i * n + j] * x[j];
            ypart[i] = s;
        }
        MPI_Reduce(ypart, y, m, MPI_DOUBLE, MPI_SUM, 0, rowc);    /* sum along row r to (r, 0) */

        /* on grid column 0: norm of y and the Rayleigh-like estimate lambda = ||y|| / ||x|| */
        double norm = 0;
        if (c == 0) {
            double loc = 0;
            for (int i = 0; i < m; i++) loc += y[i] * y[i];
            MPI_Allreduce(&loc, &norm, 1, MPI_DOUBLE, MPI_SUM, colc);
            norm = sqrt(norm);
            for (int i = 0; i < m; i++) y[i] /= norm;
        }
        /* move y's block r from (r, 0) to (0, r), where it becomes the next x for column r
           (this needs pr == pc: the row blocks of y must match the column blocks of x) */
        if (c == 0 && r == 0) {
            for (int i = 0; i < m; i++) x[i] = y[i];
            lambda = norm;
        }
        if (c == 0 && r != 0) {
            int dest, dc[2] = {0, r};
            MPI_Cart_rank(grid, dc, &dest);
            MPI_Send(y, m, MPI_DOUBLE, dest, 7, grid);
        }
        if (r == 0 && c != 0) {
            int src, sc[2] = {c, 0};
            MPI_Cart_rank(grid, sc, &src);
            MPI_Recv(x, nx, MPI_DOUBLE, src, 7, grid, MPI_STATUS_IGNORE);
        }
        if (rank == 0 && (it < 3 || it == ITERS - 1)) printf("iteration %2d: lambda = %.12f\n", it, lambda);
    }
    double t = MPI_Wtime() - t0;

    /* 4. which world rank got which grid position (reordering may change them) */
    int wr;
    MPI_Comm_rank(MPI_COMM_WORLD, &wr);
    int info[4] = {wr, r, c, m * n}, all[4 * 64];
    MPI_Gather(info, 4, MPI_INT, all, 4, MPI_INT, 0, grid);
    if (rank == 0) {
        printf("process grid %d x %d, %d iterations in %.3f s\n", pr, pc, ITERS, t);
        for (int k = 0; k < size; k++)
            printf("  grid rank %d = world rank %d at (%d,%d): block of %d elements\n",
                   k, all[4 * k], all[4 * k + 1], all[4 * k + 2], all[4 * k + 3]);
    }
    free(A); free(x); free(y); free(ypart);
    MPI_Comm_free(&rowc); MPI_Comm_free(&colc); MPI_Comm_free(&grid);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L11** The matrix entries as a function of the global indices: each process computes its own block and nothing else.
- **L14–L15** The usual block distribution (the first n mod p parts get one extra item), used for both the rows and the columns.
- **L23–L26** `MPI_Dims_create` factorises P into a balanced 2-D grid (4 → 2 × 2, 9 → 3 × 3); `MPI_Cart_create` builds the grid communicator, non-periodic, with reordering allowed.
- **L27–L29** The rank **in the grid communicator** (which may differ from the world rank because of reordering) and the process's coordinates: grid row r and grid column c.
- **L30–L33** The vector redistribution at L80–L89 assumes that row block k and column block k cover the same indices, which needs pr = pc (Challenge question 2). With 2 processes, `MPI_Dims_create` gives 2 × 1 and the program stops with a clear message instead of computing nonsense.
- **L37–L39** `MPI_Cart_sub` with {0, 1} keeps dimension 1: the processes of one grid **row**, ranked by their column coordinate. {1, 0} gives the grid **column**, ranked by row coordinate. So rank 0 of `rowc` is the process in grid column 0, and rank 0 of `colc` the one in grid row 0.
- **L42–L46** Block (r, c) of A: rows i0 … i0 + m − 1, columns j0 … j0 + n − 1, generated locally and stored row-major.
- **L50–L53** x's block c has length `nx` (= n). The starting vector has all entries 1/√N, so ‖x‖ = 1. Only the processes of grid row 0 hold the real x; the others receive it in the broadcast.
- **L57** Broadcast x's block c from grid row 0 down grid column c: afterwards every process (r, c) has the part of x that its block of A multiplies.
- **L58–L62** The local product: m partial sums over the n columns of the block.
- **L63** The full y block r is the sum of the partial products of all blocks in grid row r: a reduction along the row communicator to its rank 0, the process in grid column 0.
- **L66–L73** Only the processes of grid column 0 hold y. They compute ‖y‖² with an allreduce on their column communicator (which contains exactly them), take the square root and normalise y. Since ‖x‖ = 1, ‖A x‖ is the eigenvalue estimate.
- **L76–L79** Process (0, 0) holds y's block 0 and also needs x's block 0: a local copy. It also records the estimate for printing.
- **L80–L84** Process (r, 0), r > 0, sends its y block to process (0, r). `MPI_Cart_rank` converts the coordinates to a rank in `grid`, which is correct whether or not the ranks were reordered.
- **L85–L89** Process (0, c), c > 0, receives the block from (c, 0): its new x block. The other processes take no part; they already wait in the next iteration's broadcast, which can't complete before their column's process in grid row 0 has its new x.
- **L95–L104** Each process reports its world rank, grid position and block size to grid rank 0, which prints the mapping. With reordering allowed, an implementation may number the grid differently from `MPI_COMM_WORLD`.
- **L106** Free the three communicators the program created.

**Output on the course runner**

```text
iteration  0: lambda = 12.374348940004
iteration  1: lambda = 12.440495368645
iteration  2: lambda = 12.466426339929
iteration 59: lambda = 12.489106111332
process grid 2 x 2, 60 iterations in 0.086 s
  grid rank 0 = world rank 0 at (0,0): block of 360000 elements
  grid rank 1 = world rank 1 at (0,1): block of 360000 elements
  grid rank 2 = world rank 2 at (1,0): block of 360000 elements
  grid rank 3 = world rank 3 at (1,1): block of 360000 elements
```

**The eigenvalue.** The estimate rises from 12.374 (the first product, with the all-equal start vector) towards 12.4891. The power iteration converges with the ratio λ₂/λ₁ of the two largest eigenvalues, which is close to 1 for this smooth matrix, so 60 iterations give about 4–5 correct digits; Lanczos or a Rayleigh-quotient estimate (an extension) would converge much faster. The printed values are **identical to all 12 decimals** for 1 × 1, 2 × 2 and 3 × 3 process grids (with Open MPI as well): every entry of y is the sum of the same products, and here the partial sums combined by `MPI_Reduce` happen to round identically. Don't count on that in general; the order of the reduction can change the last digits.

**The mapping.** The course's MPI ignores the reordering hint, so grid rank k is world rank k and the grid is numbered row by row: (0,0), (0,1), (1,0), (1,1). On a real cluster, an implementation may renumber to put grid neighbours on the same node; the program would still be correct because it uses only ranks in `grid` and coordinates.

**Communication per iteration.** A broadcast of N/√P doubles down each grid column, a reduction of N/√P doubles along each grid row, a scalar allreduce on one column and √P − 1 point-to-point messages: O(N/√P) data per process per iteration, against O(N²/P) arithmetic. That ratio, √P/N, is why 2-D distributions scale better than 1-D ones for matrix operations: with a 1-D row distribution, every process would need the whole vector x each iteration, O(N) data regardless of P. Here the communication is a small part of the 0.086 s (0.05 s on the dedicated test machine): the 360 000-element block multiply dominates.
:::
