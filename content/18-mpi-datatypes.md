---
title: "MPI V: Derived Datatypes"
part: Part III · Distributed-Memory Programming with MPI
focus: ★★☆ Important
time: 10 h
summary: Sending data that isn't one contiguous array of one basic type. Type maps, type signatures, size, extent, lower and upper bounds; the constructors - contiguous, vector and hvector (matrix columns, strided data), indexed, hindexed and indexed_block (irregular selections), struct (C structs, with MPI_Get_address and offsetof), subarray (blocks of multi-dimensional arrays, ghost layers) and darray; committing and freeing; the type-matching rules and how a send type and a receive type may differ (a transpose for free); extents and MPI_Type_create_resized for scattering columns and arrays of structs; MPI_Pack and MPI_Unpack; true extent; performance of datatypes versus manual packing; large counts. Project - a 2-D Jacobi solver on a process grid whose column halos are exchanged with a vector datatype, compared with manual packing.
---

So far every message has been a contiguous array of one basic type: `n` consecutive `MPI_DOUBLE`s, say. Real data is rarely that simple: a column of a row-major matrix (elements `n` apart), the faces of a 3-D block with ghost layers, an array of C structs mixing `int`s and `double`s, a scattered selection of elements. One option is to **pack** such data into a contiguous buffer, send it, and unpack it on the other side. **Derived datatypes** let you describe the layout to MPI instead: the send and receive calls then gather and scatter the data directly, with no packing code in the program, and the implementation may do it more efficiently (or even use network hardware that gathers data, avoiding the copy altogether).

## 18.1 Type maps, signatures, size and extent

A datatype is a **type map**: a list of (basic type, byte displacement) pairs. `MPI_DOUBLE` is {(double, 0)}. A type describing "a double, then an int 8 bytes later" is {(double, 0), (int, 8)}. Sending `count` elements of a datatype starting at address `buf` sends the basic elements at `buf + displacement` for each entry, for each of the `count` repetitions.

Four properties matter:

- **Type signature**: the sequence of basic types, ignoring displacements: (double, int). Message matching requires the **signatures** of send and receive to agree (section 18.6), not the layouts.
- **Size** (`MPI_Type_size`): the number of bytes of actual data: 8 + 4 = 12.
- **Lower bound and extent** (`MPI_Type_get_extent`): the lower bound is the smallest displacement; the extent is the span from the lower bound to the upper bound, **including padding needed for alignment**. For {(double, 0), (int, 8)} the extent is 16 (like `sizeof` of the corresponding C struct). The extent is the **stride** used when `count` > 1: element k of the message starts at `buf + k × extent`.
- **True extent** (`MPI_Type_get_true_extent`): the span actually touched by data, without artificial bounds (section 18.7).

Every derived type must be **committed** (`MPI_Type_commit`) before it's used in communication (types used only as building blocks of other types needn't be), and **freed** (`MPI_Type_free`) when no longer needed. Freeing a type doesn't affect pending operations or types built from it.

## 18.2 Contiguous and vector types

**`MPI_Type_contiguous(count, oldtype, &newtype)`**: `count` consecutive copies of `oldtype`. Mostly a convenience (and a way around the 2³¹ limit of `int` counts, section 18.9).

**`MPI_Type_vector(count, blocklength, stride, oldtype, &newtype)`**: `count` blocks, each of `blocklength` consecutive elements, with the starts of consecutive blocks `stride` elements apart. The classic use is a **column of a row-major matrix**: in an `nrows × ncols` array of doubles, column j consists of `nrows` single elements, `ncols` apart:

:::figure
```text
row-major 4 x 5 matrix: a[i][j] at offset i*5 + j          column 2 = vector(count 4, blocklength 1, stride 5)

  0  1 [2] 3  4                                            offsets 2, 7, 12, 17
  5  6 [7] 8  9
 10 11[12]13 14                                            two columns (2 and 3) = vector(4, 2, 5)
 15 16[17]18 19                                            offsets 2,3, 7,8, 12,13, 17,18
```
:::

```c
// mpirun -np 2
#include <stdio.h>
#include <mpi.h>

#define R 4
#define C 5

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Datatype column;
    MPI_Type_vector(R, 1, C, MPI_DOUBLE, &column);       /* R blocks of 1 double, C apart */
    MPI_Type_commit(&column);
    if (rank == 0) {
        double a[R][C];
        for (int i = 0; i < R; i++)
            for (int j = 0; j < C; j++) a[i][j] = 10 * i + j;
        MPI_Send(&a[0][2], 1, column, 1, 0, MPI_COMM_WORLD);   /* column 2: start at a[0][2] */
    } else if (rank == 1) {
        double col[R];
        MPI_Recv(col, R, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);   /* contiguous */
        printf("received column:");
        for (int i = 0; i < R; i++) printf(" %g", col[i]);
        printf("\n");
    }
    MPI_Type_free(&column);
    MPI_Finalize();
    return 0;
}
```

The sender describes a strided column; the receiver receives the same four doubles into a contiguous array. That is legal because the **type signatures** match (four doubles on each side).

**`MPI_Type_create_hvector`** is the same with the stride given in **bytes** (`MPI_Aint`) instead of elements; needed when the stride isn't a multiple of the element size, e.g. one field of every struct in an array of structs.

:::quiz single
In a row-major array `double a[100][60]`, which type describes rows 10 to 19 of column 7 (10 elements)?
- [ ] `MPI_Type_vector(10, 1, 100, MPI_DOUBLE, &t)`, starting at `&a[10][7]`
- [x] `MPI_Type_vector(10, 1, 60, MPI_DOUBLE, &t)`, starting at `&a[10][7]`
- [ ] `MPI_Type_vector(1, 10, 60, MPI_DOUBLE, &t)`, starting at `&a[10][7]`
- [ ] `MPI_Type_contiguous(10, MPI_DOUBLE, &t)`, starting at `&a[10][7]`
> Consecutive elements of a column are one row apart: 60 doubles. The starting point is passed as the buffer address.
:::

:::exercise Send a matrix column
`send_column(a, nrows, ncols, j, dest)` sends column `j` of the row-major `nrows × ncols` matrix `a` to `dest` with tag 0, using a derived datatype (the receiver receives `nrows` contiguous doubles). The starter's vector type is wrong. Fix it.
```c starter
#include <mpi.h>
void send_column(const double *a, int nrows, int ncols, int j, int dest) {
    MPI_Datatype col;
    MPI_Type_vector(ncols, 1, nrows, MPI_DOUBLE, &col);
    MPI_Type_commit(&col);
    MPI_Send(&a[j], 1, col, dest, 0, MPI_COMM_WORLD);
    MPI_Type_free(&col);
}
```
```c solution
#include <mpi.h>
void send_column(const double *a, int nrows, int ncols, int j, int dest) {
    MPI_Datatype col;
    MPI_Type_vector(nrows, 1, ncols, MPI_DOUBLE, &col);   /* one element per row, a row apart */
    MPI_Type_commit(&col);
    MPI_Send(&a[j], 1, col, dest, 0, MPI_COMM_WORLD);     /* starts at a[0][j] */
    MPI_Type_free(&col);                                  /* safe: the send has completed */
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    enum { NR = 3, NC = 5 };
    if (rank == 0) {
        double a[NR * NC];
        for (int i = 0; i < NR * NC; i++) a[i] = i;        /* a[i][j] = 5i + j */
        send_column(a, NR, NC, 3, 1);
        send_column(a, NR, NC, 0, 1);
    } else if (rank == 1) {
        double c[NR];
        MPI_Recv(c, NR, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        CHECK_DBL(c[0], 3, 0); CHECK_DBL(c[1], 8, 0); CHECK_DBL(c[2], 13, 0);
        MPI_Recv(c, NR, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        CHECK_DBL(c[0], 0, 0); CHECK_DBL(c[1], 5, 0); CHECK_DBL(c[2], 10, 0);
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** A column has **one element per row** (`count = nrows`), each a block of 1 element, and consecutive elements are one **row** apart (`stride = ncols`). The starter swapped the two dimensions: it described `ncols` elements `nrows` apart, i.e. 5 elements 3 apart in the test, which is neither the right number of elements (the receiver expected 3 and got a truncation error) nor the right positions.
- **L5** Commit before use.
- **L6** The buffer argument gives the address of the **first** element, `a[0][j]` = `a[j]`; the type describes where the others are relative to it.
- **L7** Freeing right after a blocking send is fine. (After a nonblocking send it would also be fine: freeing a type doesn't affect pending operations that use it.)
:::

## 18.3 Indexed types

When the blocks have different lengths or irregular positions:

- **`MPI_Type_indexed(count, blocklengths[], displacements[], oldtype, &newtype)`**: block i has `blocklengths[i]` elements starting at `displacements[i]` (in units of the old type's extent).
- **`MPI_Type_create_hindexed`**: displacements in bytes (`MPI_Aint`).
- **`MPI_Type_create_indexed_block(count, blocklength, displacements[], …)`** and **`MPI_Type_create_hindexed_block`**: all blocks the same length; just a list of positions. Handy for a list of selected elements (e.g. the boundary nodes of an unstructured mesh, sent to a neighbour every step: build the type once).

```c
// mpirun -np 2
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* the upper triangle of a 4 x 4 row-major matrix: row i holds 4 - i elements from a[i][i] */
    int len[4], disp[4];
    for (int i = 0; i < 4; i++) { len[i] = 4 - i; disp[i] = i * 4 + i; }
    MPI_Datatype upper;
    MPI_Type_indexed(4, len, disp, MPI_INT, &upper);
    MPI_Type_commit(&upper);
    int a[16];
    if (rank == 0) {
        for (int i = 0; i < 16; i++) a[i] = i;
        MPI_Send(a, 1, upper, 1, 0, MPI_COMM_WORLD);
    } else if (rank == 1) {
        for (int i = 0; i < 16; i++) a[i] = -1;
        MPI_Recv(a, 1, upper, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);   /* same layout */
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) printf("%3d", a[i * 4 + j]);
            printf("\n");
        }
    }
    int sz;
    MPI_Type_size(upper, &sz);
    if (rank == 1) printf("type size: %d bytes = %d ints\n", sz, sz / 4);
    MPI_Type_free(&upper);
    MPI_Finalize();
    return 0;
}
```

The receiver uses the same type, so the elements land in the upper triangle and the rest of its matrix stays −1.

## 18.4 Structs

C structs mix types, and the compiler inserts **padding** for alignment, so the displacements of the members must be taken from the compiler, never computed by hand. **`MPI_Type_create_struct(count, blocklengths[], displacements[], types[], &newtype)`** takes a type per block and **byte** displacements of type `MPI_Aint`:

```c norun
typedef struct { int id; double pos[3]; char tag; } particle;      /* 4 + (4 padding) + 24 + 1 + (7 padding) */

int          len[3]  = {1, 3, 1};
MPI_Aint     disp[3] = {offsetof(particle, id), offsetof(particle, pos), offsetof(particle, tag)};
MPI_Datatype typ[3]  = {MPI_INT, MPI_DOUBLE, MPI_CHAR};
MPI_Datatype ptype, tmp;
MPI_Type_create_struct(3, len, disp, typ, &tmp);
MPI_Type_create_resized(tmp, 0, sizeof(particle), &ptype);   /* extent = sizeof, for arrays */
MPI_Type_commit(&ptype);
MPI_Type_free(&tmp);
```

`offsetof` (from `<stddef.h>`) gives the byte offset of a member. The alternative is `MPI_Get_address` on the members of an actual variable, subtracting the address of the struct (use `MPI_Aint_diff` for portable subtraction); this also works for data that isn't in one struct.

**Why resize?** MPI computes the extent of the struct type from its members and the alignment rules, which usually, but not always, equals `sizeof(particle)`: trailing padding after the last member may or may not be counted the way the compiler counts it. For sending an **array** of structs (count > 1), the extent must equal `sizeof`, so set it explicitly with `MPI_Type_create_resized(type, lower_bound, extent, &new)`.

Only the members listed are transferred: padding bytes aren't sent, and members you leave out (pointers, for example, which are meaningless in another process) can be skipped. For data exchanged between identical machines, sending a struct as `sizeof(particle)` `MPI_BYTE`s also works and is simpler; the struct type is needed for heterogeneous systems, for MPI-IO with portable data representations, and whenever only some members should be sent.

:::exercise An MPI datatype for a struct
`make_particle_type()` must return a committed datatype describing the struct `particle` (all three members), usable for arrays of particles. The starter computes the displacements by hand and gets them wrong because of padding. Fix it.
```c starter
#include <stddef.h>
#include <mpi.h>
typedef struct { int id; double pos[3]; char tag; } particle;
MPI_Datatype make_particle_type(void) {
    int len[3] = {1, 3, 1};
    MPI_Aint disp[3] = {0, sizeof(int), sizeof(int) + 3 * sizeof(double)};
    MPI_Datatype typ[3] = {MPI_INT, MPI_DOUBLE, MPI_CHAR}, tmp, t;
    MPI_Type_create_struct(3, len, disp, typ, &tmp);
    MPI_Type_create_resized(tmp, 0, sizeof(particle), &t);
    MPI_Type_free(&tmp);
    MPI_Type_commit(&t);
    return t;
}
```
```c solution
#include <stddef.h>
#include <mpi.h>
typedef struct { int id; double pos[3]; char tag; } particle;
MPI_Datatype make_particle_type(void) {
    int len[3] = {1, 3, 1};
    MPI_Aint disp[3] = {offsetof(particle, id), offsetof(particle, pos), offsetof(particle, tag)};
    MPI_Datatype typ[3] = {MPI_INT, MPI_DOUBLE, MPI_CHAR}, tmp, t;
    MPI_Type_create_struct(3, len, disp, typ, &tmp);
    MPI_Type_create_resized(tmp, 0, sizeof(particle), &t);   /* stride of an array of particles */
    MPI_Type_free(&tmp);                                      /* t doesn't depend on the handle */
    MPI_Type_commit(&t);
    return t;
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    MPI_Datatype pt = make_particle_type();
    MPI_Aint lb, ext;
    MPI_Type_get_extent(pt, &lb, &ext);
    CHECK_INT((int)ext, (int)sizeof(particle));
    particle p[3];
    if (rank == 0) {
        for (int k = 0; k < 3; k++) {
            p[k].id = 100 + k; p[k].tag = 'a' + k;
            for (int d = 0; d < 3; d++) p[k].pos[d] = k + 0.25 * d;
        }
        MPI_Send(p, 3, pt, 1, 0, MPI_COMM_WORLD);
    } else if (rank == 1) {
        MPI_Recv(p, 3, pt, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        CHECK_INT(p[2].id, 102);
        CHECK_DBL(p[2].pos[1], 2.25, 0);
        CHECK_DBL(p[1].pos[2], 1.5, 0);
        CHECK_INT(p[2].tag, 'c');
    }
    MPI_Type_free(&pt);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L6** `offsetof` gives the real positions chosen by the compiler: on x86-64, `id` at 0, `pos` at **8** (a `double` must be 8-byte aligned, so 4 bytes of padding follow `id`) and `tag` at 32. The starter assumed no padding (0, 4, 28), so the doubles were read and written 4 bytes too early: garbage values in `pos`, and `tag` taken from inside `pos[2]`.
- **L8** Build the struct type from block lengths, byte displacements and member types.
- **L9** Set the extent to `sizeof(particle)` = 40 (including the 7 bytes of trailing padding), so that element k of an array is found at `k × 40`. The first check in the test verifies this.
- **L10** The intermediate type can be freed at once: the resized type keeps what it needs.
- **L11** Only the final type is committed, because only it is used in communication.
:::

## 18.5 Subarrays (and distributed arrays)

The most common non-contiguous data in scientific codes is a **rectangular block of a multi-dimensional array**: the interior of a local array with ghost layers, one face of a 3-D block, a tile of a matrix. **`MPI_Type_create_subarray(ndims, sizes[], subsizes[], starts[], order, oldtype, &newtype)`** describes it directly:

- `sizes`: the dimensions of the full array;
- `subsizes`: the dimensions of the block;
- `starts`: the index of the block's first element in each dimension (0-based);
- `order`: `MPI_ORDER_C` (row-major, last index fastest) or `MPI_ORDER_FORTRAN` (column-major).

The type's extent is that of the **whole** array, and the buffer argument is the start of the **whole** array (not of the block): the starts are built into the type. So sending one subarray uses `MPI_Send(array, 1, subtype, …)`.

```c norun
/* local array of (ny + 2) x (nx + 2) doubles with one ghost layer; send the east column of
   the interior (column nx, rows 1..ny) */
int sizes[2]    = {ny + 2, nx + 2};
int subsizes[2] = {ny, 1};
int starts[2]   = {1, nx};
MPI_Datatype east_col;
MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &east_col);
MPI_Type_commit(&east_col);
MPI_Send(u, 1, east_col, east, TAG, comm);     /* u = start of the WHOLE local array */
```

For 3-D codes, subarray types for the six faces (and twelve edges and eight corners, for 27-point stencils) are created once at start-up and reused every step. Subarrays are also the basis of MPI-IO file views (Module 21), where each process describes its block of a global array stored in a file.

**`MPI_Type_create_darray`** describes the part of a global array that one process owns under a **block, cyclic or block-cyclic** distribution in each dimension over a process grid, the HPF/ScaLAPACK layouts. It's used mostly with MPI-IO to read and write distributed arrays in their global order.

:::exercise Send the interior of a block
Each process has a local `(ny + 2) × (nx + 2)` row-major array `u` with one ghost layer all round. `send_interior(u, ny, nx, dest)` must send the `ny × nx` interior (rows 1 … ny, columns 1 … nx) to `dest` with tag 0 as one message, using a subarray type; the receiver gets `ny × nx` contiguous doubles in row-major order. The starter's result is wrong. Fix it.
```c starter
#include <mpi.h>
void send_interior(const double *u, int ny, int nx, int dest) {
    int sizes[2] = {ny + 2, nx + 2}, sub[2] = {ny, nx}, starts[2] = {1, 1};
    MPI_Datatype t;
    MPI_Type_create_subarray(2, sizes, sub, starts, MPI_ORDER_FORTRAN, MPI_DOUBLE, &t);
    MPI_Type_commit(&t);
    MPI_Send(u, 1, t, dest, 0, MPI_COMM_WORLD);
    MPI_Type_free(&t);
}
```
```c solution
#include <mpi.h>
void send_interior(const double *u, int ny, int nx, int dest) {
    int sizes[2] = {ny + 2, nx + 2}, sub[2] = {ny, nx}, starts[2] = {1, 1};   /* {rows, columns} */
    MPI_Datatype t;
    MPI_Type_create_subarray(2, sizes, sub, starts, MPI_ORDER_C, MPI_DOUBLE, &t);
    MPI_Type_commit(&t);
    MPI_Send(u, 1, t, dest, 0, MPI_COMM_WORLD);     /* u: the start of the whole array */
    MPI_Type_free(&t);
}
```
```c tests
// mpirun -np 2
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    CM_RANK(rank);
    enum { NY = 3, NX = 4 };
    if (rank == 0) {
        double u[(NY + 2) * (NX + 2)];
        for (int i = 0; i < NY + 2; i++)
            for (int j = 0; j < NX + 2; j++)
                u[i * (NX + 2) + j] = (i == 0 || j == 0 || i == NY + 1 || j == NX + 1) ? -1 : 10 * i + j;
        send_interior(u, NY, NX, 1);
    } else if (rank == 1) {
        double in[NY * NX];
        MPI_Recv(in, NY * NX, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        CHECK_DBL(in[0], 11, 0);                       /* u[1][1] */
        CHECK_DBL(in[1], 12, 0);                       /* u[1][2]: row-major order */
        CHECK_DBL(in[NX], 21, 0);                      /* u[2][1] */
        CHECK_DBL(in[NY * NX - 1], 10 * NY + NX, 0);   /* u[3][4] */
    }
    MPI_Finalize();
    return CM_DONE();
}
```
- **L3** In C order, dimension 0 is the **row** index and dimension 1 the column index, and the last index varies fastest. The full array is `(ny+2) × (nx+2)`, the block `ny × nx`, starting at row 1, column 1.
- **L5** `MPI_ORDER_C` is the layout of a C array. The starter's `MPI_ORDER_FORTRAN` told MPI that the **first** index varies fastest, i.e. that the array was stored column by column with columns of length `ny + 2`: the type then selected different memory locations (including ghost values, −1) in a different order.
- **L7** The buffer is the whole array; the subarray's starting offsets are part of the type. Passing `&u[1 * (nx + 2) + 1]` here would apply the offset twice.
- On the receiving side, a plain contiguous receive of `ny × nx` doubles matches, because the type signature is `ny × nx` doubles either way.
:::

## 18.6 Type matching: what may differ between sender and receiver

A send and a receive match if their **type signatures** agree: the sequence of basic types sent must equal the beginning of the sequence the receive can hold (the receive may be longer, not shorter). The **layouts** may differ completely. This has useful consequences:

- send a strided column, receive it contiguous (section 18.2), or the reverse;
- send rows, receive them as columns: a **matrix transpose** done by the communication, at no extra cost in user code;
- send an array of structs, receive only a stream of doubles (if the signature matches, which requires sending only the double members).

Type signatures are about **basic** types: `MPI_INT` doesn't match `MPI_FLOAT` even though both are 4 bytes. The exceptions are `MPI_BYTE` and `MPI_PACKED`, which match any data bytes-for-bytes (no conversion between different architectures).

```c
// mpirun -np 2
#include <stdio.h>
#include <mpi.h>

#define N 4

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int a[N][N];
    if (rank == 0) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) a[i][j] = 10 * i + j;
        MPI_Send(a, N * N, MPI_INT, 1, 0, MPI_COMM_WORLD);         /* row by row */
    } else if (rank == 1) {
        MPI_Datatype col, col1;                                     /* receive row-by-row data */
        MPI_Type_vector(N, 1, N, MPI_INT, &col);                    /* ... into columns        */
        MPI_Type_create_resized(col, 0, sizeof(int), &col1);        /* next column: 1 int later */
        MPI_Type_commit(&col1);
        MPI_Recv(a, N, col1, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%3d", a[i][j]);
            printf("\n");
        }
        MPI_Type_free(&col);
        MPI_Type_free(&col1);
    }
    MPI_Finalize();
    return 0;
}
```

The receiver gets N "column" elements; the first N incoming ints (row 0 of the sender) fill its column 0, and so on: the matrix arrives transposed. The resize in the receive type is explained next.

## 18.7 Extent games: resizing

When `count > 1` elements of a derived type are sent, or when a type is used in a collective with per-process blocks (scatter, gather, alltoall), consecutive elements start **one extent apart**. The natural extent of a column type covers almost the whole matrix (from the first to the last element of the column), so "the next column" would start after the end of the matrix. **`MPI_Type_create_resized(old, lb, extent, &new)`** sets the lower bound and extent explicitly without changing which bytes are transferred. With extent = one element, element k of the resized column type starts at column k: exactly what is needed to send several columns, or to **scatter the columns of a matrix** to processes:

```c norun
MPI_Datatype col, colr;
MPI_Type_vector(nrows, 1, ncols, MPI_DOUBLE, &col);
MPI_Type_create_resized(col, 0, sizeof(double), &colr);     /* columns start 1 double apart */
MPI_Type_commit(&colr);
/* rank r receives columns r*k .. r*k + k - 1 (k = ncols / P), as k contiguous rows of nrows */
MPI_Scatter(A, k, colr, mycols, k * nrows, MPI_DOUBLE, 0, comm);
```

Other properties you can query: `MPI_Type_get_extent(type, &lb, &extent)`; `MPI_Type_get_true_extent(type, &true_lb, &true_extent)` gives the span of the bytes actually accessed, which is what you need to allocate a buffer for one element of a type whose extent has been artificially changed; `MPI_Type_size` gives the number of data bytes; `MPI_Get_elements` counts basic elements received.

:::quiz single
`MPI_Type_vector(3, 1, 5, MPI_DOUBLE, &t)` is committed. What are its size and extent?
- [ ] size 40, extent 120
- [x] size 24, extent 88
- [ ] size 24, extent 120
- [ ] size 8, extent 40
> Three doubles of data: 24 bytes. From the first element (offset 0) to the end of the last one (offset 10 doubles + 1 double): 11 × 8 = 88 bytes.
:::

:::quiz multi
Which statements about matching send and receive types are true?
- [x] A message sent as one column (vector of 10 doubles) can be received as 10 contiguous doubles
- [ ] A message of 4 `MPI_INT` can be received as 4 `MPI_FLOAT`, because both are 4 bytes
- [x] A receive may specify a longer signature than the message (fewer elements arrive)
- [x] The receiver can use a different layout from the sender, e.g. to transpose a matrix
- [ ] The sender and receiver must use the same derived type handle
> Signatures (sequences of basic types) must match; layouts may differ. Type handles are local to each process anyway.
:::

:::exercise Scatter the columns of a matrix
Rank 0 holds an `n × n` row-major matrix `a` (n = number of processes). `scatter_columns(a, n, mycol)` must give rank r column r of the matrix, as `n` contiguous doubles in `mycol`, with **one** `MPI_Scatter` call that uses a column datatype on the root. The starter's column type is right, but every rank except 0 receives the wrong data. Fix it.
```c starter
#include <mpi.h>
void scatter_columns(const double *a, int n, double *mycol) {
    MPI_Datatype col;
    MPI_Type_vector(n, 1, n, MPI_DOUBLE, &col);
    MPI_Type_commit(&col);
    MPI_Scatter(a, 1, col, mycol, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Type_free(&col);
}
```
```c solution
#include <mpi.h>
void scatter_columns(const double *a, int n, double *mycol) {
    MPI_Datatype col, colr;
    MPI_Type_vector(n, 1, n, MPI_DOUBLE, &col);                /* one column: n elements, n apart */
    MPI_Type_create_resized(col, 0, sizeof(double), &colr);    /* the next column starts 1 double later */
    MPI_Type_commit(&colr);
    MPI_Scatter(a, 1, colr, mycol, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Type_free(&colr);
    MPI_Type_free(&col);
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
    int n = size;
    double *a = calloc((size_t)4 * n * n * n, sizeof(double));   /* generous and zeroed */
    if (rank == 0)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) a[i * n + j] = 10 * i + j + 1;
    double c[16];
    scatter_columns(a, n, c);
    for (int i = 0; i < n; i++) CHECK_DBL(c[i], 10 * i + rank + 1, 0);
    free(a);
    MPI_Finalize();
    return CM_DONE();
}
```
- **L4** The column type: `n` blocks of one double, `n` doubles apart. Its natural extent runs from the first element of the column to the last, `(n − 1)·n + 1` doubles.
- **L5** `MPI_Scatter` sends block r of the root's buffer starting at `a + r × extent`. With the natural extent, block 1 would start `(n − 1)·n + 1` doubles after `a`, i.e. at the last row, and later blocks beyond the end of the matrix: that is what the starter did (rank 1 received mostly zeros from the memory after the matrix). Resizing the extent to one double makes block r start at `a + r`: the top of column r. The data described by the type doesn't change.
- **L6** Only the type actually used in communication must be committed.
- **L7** The receivers get `n` contiguous doubles. The signatures match: `n` doubles on each side.
- **L8–L9** Free both types; freeing `col` doesn't affect `colr`.
:::

## 18.8 Packing and unpacking

**`MPI_Pack(inbuf, incount, type, outbuf, outsize, &position, comm)`** appends data to a contiguous buffer, advancing `position`; **`MPI_Unpack`** extracts it in the same order; **`MPI_Pack_size`** gives an upper bound on the space needed. The packed buffer is sent and received with type `MPI_PACKED`. This lets you combine heterogeneous data of varying size into one message, decided at run time, e.g. a header with counts followed by variable-length arrays:

```c
// mpirun -np 2
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    char buf[1000];
    int pos = 0;
    if (rank == 0) {
        int n = 3;
        double vals[3] = {1.5, 2.5, 3.5};
        char name[8] = "probe A";
        MPI_Pack(&n, 1, MPI_INT, buf, sizeof buf, &pos, MPI_COMM_WORLD);     /* the count ... */
        MPI_Pack(vals, n, MPI_DOUBLE, buf, sizeof buf, &pos, MPI_COMM_WORLD);/* ... the data ... */
        MPI_Pack(name, 8, MPI_CHAR, buf, sizeof buf, &pos, MPI_COMM_WORLD);  /* ... and a label */
        MPI_Send(buf, pos, MPI_PACKED, 1, 0, MPI_COMM_WORLD);                /* pos = bytes used */
        printf("packed %d bytes\n", pos);
    } else if (rank == 1) {
        MPI_Recv(buf, sizeof buf, MPI_PACKED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        int n;
        double vals[16];
        char name[8];
        MPI_Unpack(buf, sizeof buf, &pos, &n, 1, MPI_INT, MPI_COMM_WORLD);   /* same order */
        MPI_Unpack(buf, sizeof buf, &pos, vals, n, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Unpack(buf, sizeof buf, &pos, name, 8, MPI_CHAR, MPI_COMM_WORLD);
        printf("rank 1 unpacked %d values: %g %g %g (%s)\n", n, vals[0], vals[1], vals[2], name);
    }
    MPI_Finalize();
    return 0;
}
```

`MPI_Pack_external` and `MPI_Unpack_external` with the data representation `"external32"` produce a portable, architecture-independent byte stream (big-endian, fixed sizes), e.g. for files or heterogeneous systems.

## 18.9 Performance and large counts

**Datatypes versus manual packing.** A derived datatype tells MPI everything about the layout, so a good implementation can pack faster than a naive user loop (optimised copy kernels for strided data), pack in pieces pipelined with the transfer, or avoid packing entirely (networks with scatter/gather DMA, or direct copies in shared memory). In practice the result varies with the implementation and the layout: for simple strided types (vectors, subarrays), modern MPI libraries are usually at least as fast as hand-written packing; for complicated types with many tiny blocks (an indexed type with thousands of single elements), packing by hand into a buffer can be faster. As always: write the clear version (datatypes), measure, and optimise only if the communication matters. GPU-aware MPI implementations can also pack datatypes on the GPU.

**Create types once.** Type creation and commit cost far more than a message; create the types at start-up and reuse them, as the project does.

**Large counts.** Count arguments in the classic C interface are `int`, limiting one call to 2³¹ − 1 elements. Two solutions: a contiguous derived type as the unit (send 4 elements of a type of 10⁹ doubles: 32 GB in one call), or the MPI-4 **large-count** functions with the `_c` suffix and `MPI_Count` arguments (`MPI_Send_c`, `MPI_Type_contiguous_c`, …).

## Review quiz

:::quiz single
Why must a derived datatype be committed?
- [ ] To allocate the memory for the data
- [x] So that MPI can analyse and optimise its layout before it's used in communication
- [ ] To send it to the other processes
- [ ] Only types built from structs need committing
> Commit is a promise that the type is final and will be used for communication; implementations compile it into an efficient internal form.
:::

:::quiz multi
Which statements about `MPI_Type_create_struct` are true?
- [x] Displacements are in bytes, of type `MPI_Aint`
- [x] `offsetof` or `MPI_Get_address` should be used to find the displacements
- [ ] Padding bytes between members are sent too
- [x] Members not listed in the type are not transferred
- [ ] The struct type's extent always equals `sizeof` of the C struct, without any resizing
> Padding isn't data; the extent may need `MPI_Type_create_resized` to equal sizeof for arrays.
:::

:::quiz single
A subarray type describes rows 1 … 8, columns 1 … 8 of a 10 × 10 local array `u`. Which call sends it?
- [x] `MPI_Send(u, 1, sub, …)`
- [ ] `MPI_Send(&u[11], 1, sub, …)`
- [ ] `MPI_Send(u, 64, sub, …)`
- [ ] `MPI_Send(&u[11], 64, MPI_DOUBLE, …)`
> The starts are part of the subarray type, so the buffer is the start of the whole array, and the count is 1.
:::

:::quiz single
A column type of a 100 × 100 matrix is used in `MPI_Send(&A[0][0], 3, column, …)`, intending to send columns 0, 1 and 2. What is wrong?
- [ ] Nothing
- [x] Consecutive elements of the type start one **extent** apart, which spans almost the whole matrix; the type must be resized to an extent of one double
- [ ] A vector type cannot be sent with count > 1
- [ ] The receiver must use the same column type
> Without resizing, the second "column" would start after the end of the first column's extent, beyond the matrix.
:::

:::quiz multi
When are `MPI_Pack`/`MPI_Unpack` a good choice?
- [x] When a message combines several items whose number or sizes are decided at run time
- [x] When a library needs to send data incrementally into one buffer
- [ ] Always: they are faster than derived datatypes
- [ ] To convert between `MPI_INT` and `MPI_DOUBLE`
> Pack/Unpack provide flexibility; derived datatypes are usually the better choice for fixed layouts.
:::

:::quiz single
What does `MPI_ORDER_FORTRAN` mean in `MPI_Type_create_subarray`?
- [ ] The array was allocated by Fortran code
- [x] The first index varies fastest in memory (column-major storage)
- [ ] Indices start at 1
- [ ] The dimensions are given in reverse order
> Starts are always 0-based; the order flag only says which index is contiguous in memory.
:::

:::quiz single
Process 0 sends 6 `MPI_INT`s; process 1 receives with `MPI_Recv(buf, 2, t, …)` where `t` is a contiguous type of 4 ints. What happens?
- [ ] An error: the counts differ
- [x] It's legal: the receive can hold 8 ints; 6 arrive, filling one full element and half of the second; `MPI_Get_count` returns `MPI_UNDEFINED` and `MPI_Get_elements` returns 6
- [ ] Only 4 ints are received
- [ ] A truncation error
> The receive signature may be longer than the message. Get_count reports whole elements of t (undefined if not a whole number); Get_elements counts basic elements.
:::

:::quiz multi
Which data layouts can be described by a single `MPI_Type_vector`?
- [x] Every k-th element of an array
- [x] A column of a row-major matrix
- [x] A block of b consecutive columns of a row-major matrix
- [ ] The upper triangle of a matrix
- [ ] An array of structs, sending only one member
> Vector = equal blocks at equal strides. The triangle needs indexed; a struct member at a byte stride needs hvector or a resized struct type.
:::

:::quiz single
Your code sends 10 000 single, scattered elements per step with an indexed type and is slow. What is a reasonable experiment?
- [ ] Replace the indexed type with `MPI_BYTE`
- [x] Pack the elements into a buffer with a plain loop, send it contiguously, and compare the timings
- [ ] Commit the type before every send
- [ ] Use `MPI_Type_create_struct` instead
> Datatypes with many tiny blocks can be slower than a hand-written gather loop; measure both. Committing repeatedly only adds cost.
:::

:::quiz single
Why might you prefer `MPI_Type_create_struct` over sending a struct as `sizeof` `MPI_BYTE`s?
- [ ] Bytes are slower to send
- [x] On heterogeneous systems (different byte orders or type sizes), and to send only some of the members
- [ ] `MPI_BYTE` cannot be used with arrays
- [ ] Struct types use less memory
> MPI_BYTE transfers raw bytes without conversion. Between identical machines it works fine.
:::

## Challenge questions

1. **A 3-D halo with subarrays.** A process owns an `nz × ny × nx` block (C order) with one ghost layer, i.e. an array of `(nz+2) × (ny+2) × (nx+2)` doubles. Write the subarray parameters for (a) the interior face to send to the +x neighbour, (b) the ghost face to receive from the −x neighbour, and explain which face is contiguous in memory and which is the most strided.

:::answer Answer
`sizes = {nz+2, ny+2, nx+2}` for all faces, with `MPI_ORDER_C`. (a) The last interior plane in x: `subsizes = {nz, ny, 1}`, `starts = {1, 1, nx}`. (b) The ghost plane on the −x side: `subsizes = {nz, ny, 1}`, `starts = {1, 1, 0}`. For the y faces: `subsizes = {nz, 1, nx}`, starts `{1, ny, 1}` (send to +y) and `{1, 0, 1}` (receive from −y); for z: `subsizes = {1, ny, nx}`, starts `{nz, 1, 1}` and `{0, 1, 1}`. In C order x is the fastest index: a z face consists of ny rows of nx **contiguous** doubles (one block per row, the best case); a y face has nz blocks of nx contiguous doubles; an x face consists of nz·ny **single** doubles, each (nx+2) apart: the most strided, worst case for packing and for cache use. That's why some codes choose the decomposition so that the most expensive faces are the smallest, or store the data so that the most frequently exchanged direction is contiguous.
:::

2. **Scatter a matrix by columns.** Rank 0 holds an N × N row-major matrix; each of P processes (P divides N) should receive N/P consecutive columns, stored as a row-major N × (N/P) local matrix. Write the types and the `MPI_Scatter` call.

:::answer Answer
On the root, a type for **one block of N/P columns**: `MPI_Type_vector(N, N/P, N, MPI_DOUBLE, &blk)` (N rows, N/P elements per row, rows N apart), resized so that consecutive blocks start N/P doubles apart: `MPI_Type_create_resized(blk, 0, (N/P) * sizeof(double), &blkr)`, committed. The receivers get N·(N/P) contiguous doubles, which in row-major order is exactly the local N × (N/P) matrix (row i of the block is row i of the local matrix). Call on all ranks: `MPI_Scatter(A, 1, blkr, local, N * (N/P), MPI_DOUBLE, 0, comm)`. Block r starts at `A + r × extent = A + r·N/P` doubles, i.e. at column r·N/P of row 0, as needed. The signatures match: N·N/P doubles on both sides. The same type with `MPI_Gather` collects the columns back.
:::

3. **Why does the receive type in section 18.6 need resizing?** Explain what would happen with the plain vector type `col` as the receive type and count N, and why the resized version produces the transpose.

:::answer Answer
The vector type `col` (N ints with stride N) has extent (N−1)·N + 1 ints, so element 1 of the receive (count N) would start at offset (N−1)·N + 1, i.e. beyond the end of the N × N array: the incoming data would be written outside the matrix (memory corruption), and only column 0 would be in the right place. Resized to an extent of one int, element k starts at offset k, i.e. at the top of column k. The receive writes incoming ints in order into element 0 (column 0, from top to bottom), then element 1 (column 1), and so on. Since the sender sends its matrix row by row, its row k lands in the receiver's column k: a transpose. The same idea, applied blockwise with `MPI_Alltoall`, gives a distributed matrix transpose without any local reordering code.
:::

## Plan your project: a 2-D Jacobi solver with datatype halo exchange

Solve the Laplace equation on an 800 × 800 grid (u = 1 on the top edge, 0 on the other edges) with 200 Jacobi iterations, distributed over a **2-D process grid**:

1. Choose a px × py process grid with px · py = P (as square as possible), and give each process a block of about (800/px) × (800/py) points, stored with a one-point ghost frame: a `(ny+2) × (nx+2)` row-major array.
2. Exchange ghosts with the four neighbours (north, south, west, east; `MPI_PROC_NULL` at the domain boundary) using nonblocking calls. **Rows** are contiguous; **columns** are strided: describe them with `MPI_Type_vector`.
3. Implement a second exchange that packs the columns into buffers by hand, and check that both give **identical** results.
4. Report a checksum (weighted by global position, so it doesn't depend on the decomposition), the total time and the time spent in the exchange.

**Design decisions**

- Compute each process's grid position (cx, cy), block size and global offsets from its rank; the neighbours are rank ± 1 (west/east) and rank ± px (north/south). Module 19 shows how `MPI_Dims_create` and `MPI_Cart_create` do this for you.
- The boundary condition lives in the ghost frame of the processes at the domain edge: they never receive into it (the neighbour is `MPI_PROC_NULL`), so it keeps its value.
- Create the two datatypes **once** and free them at the end.
- Use one tag per direction, so the north-going and south-going messages between two processes can't be confused.
- With manual packing, unpack received columns only if a neighbour exists, otherwise the boundary values in the ghost frame would be overwritten with garbage.

**Milestones**: (1) the process grid and block distribution (print them); (2) the exchange with datatypes, tested by filling the interior with the rank and checking the ghosts; (3) the Jacobi iteration and the checksum, compared with a run on 1 process; (4) the packing version; (5) timings.

**Extensions**: use `MPI_Type_create_subarray` for all four faces instead of contiguous/vector types; exchange halos of width 2 every 2 iterations; compute the residual every 50 iterations with `MPI_Allreduce` and stop at a tolerance.

:::answer Full solution with line-by-line explanation
```c perf
// mpirun -np 4
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define NX 800             /* global interior points in x (columns) */
#define NY 800             /* global interior points in y (rows)    */
#define ITERS 200

static int rank, size, px, py, cx, cy, nx, ny, x0, y0_;
static int north, south, west, east;                /* neighbour ranks or MPI_PROC_NULL */

#define IDX(i, j) ((size_t)(i) * (nx + 2) + (j))     /* row i, column j, with a ghost frame */

/* the four ghost exchanges using derived datatypes: no copies in user code */
static void exchange_types(double *u, MPI_Datatype row, MPI_Datatype col) {
    MPI_Request r[8];
    MPI_Irecv(&u[IDX(0, 1)],      1, row, north, 0, MPI_COMM_WORLD, &r[0]);
    MPI_Irecv(&u[IDX(ny + 1, 1)], 1, row, south, 1, MPI_COMM_WORLD, &r[1]);
    MPI_Irecv(&u[IDX(1, 0)],      1, col, west,  2, MPI_COMM_WORLD, &r[2]);
    MPI_Irecv(&u[IDX(1, nx + 1)], 1, col, east,  3, MPI_COMM_WORLD, &r[3]);
    MPI_Isend(&u[IDX(1, 1)],      1, row, north, 1, MPI_COMM_WORLD, &r[4]);
    MPI_Isend(&u[IDX(ny, 1)],     1, row, south, 0, MPI_COMM_WORLD, &r[5]);
    MPI_Isend(&u[IDX(1, 1)],      1, col, west,  3, MPI_COMM_WORLD, &r[6]);
    MPI_Isend(&u[IDX(1, nx)],     1, col, east,  2, MPI_COMM_WORLD, &r[7]);
    MPI_Waitall(8, r, MPI_STATUSES_IGNORE);
}

/* the same with manual packing of the columns into contiguous buffers */
static void exchange_pack(double *u, double *buf) {
    double *sw = buf, *se = buf + ny, *rw = buf + 2 * ny, *re = buf + 3 * ny;
    for (int i = 1; i <= ny; i++) { sw[i - 1] = u[IDX(i, 1)]; se[i - 1] = u[IDX(i, nx)]; }
    MPI_Request r[8];
    MPI_Irecv(&u[IDX(0, 1)],      nx, MPI_DOUBLE, north, 0, MPI_COMM_WORLD, &r[0]);
    MPI_Irecv(&u[IDX(ny + 1, 1)], nx, MPI_DOUBLE, south, 1, MPI_COMM_WORLD, &r[1]);
    MPI_Irecv(rw,                 ny, MPI_DOUBLE, west,  2, MPI_COMM_WORLD, &r[2]);
    MPI_Irecv(re,                 ny, MPI_DOUBLE, east,  3, MPI_COMM_WORLD, &r[3]);
    MPI_Isend(&u[IDX(1, 1)],      nx, MPI_DOUBLE, north, 1, MPI_COMM_WORLD, &r[4]);
    MPI_Isend(&u[IDX(ny, 1)],     nx, MPI_DOUBLE, south, 0, MPI_COMM_WORLD, &r[5]);
    MPI_Isend(sw,                 ny, MPI_DOUBLE, west,  3, MPI_COMM_WORLD, &r[6]);
    MPI_Isend(se,                 ny, MPI_DOUBLE, east,  2, MPI_COMM_WORLD, &r[7]);
    MPI_Waitall(8, r, MPI_STATUSES_IGNORE);
    if (west != MPI_PROC_NULL) for (int i = 1; i <= ny; i++) u[IDX(i, 0)] = rw[i - 1];
    if (east != MPI_PROC_NULL) for (int i = 1; i <= ny; i++) u[IDX(i, nx + 1)] = re[i - 1];
}

/* boundary condition: u = 1 on the top edge of the global domain, 0 on the other three */
static void init(double *u) {
    memset(u, 0, (size_t)(ny + 2) * (nx + 2) * sizeof(double));
    if (north == MPI_PROC_NULL)
        for (int j = 0; j <= nx + 1; j++) u[IDX(0, j)] = 1.0;
}

static double run(int use_types, double *u, double *v, double *buf, MPI_Datatype row, MPI_Datatype col,
                  double *checksum) {
    init(u); init(v);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime(), tcomm = 0;
    for (int it = 0; it < ITERS; it++) {
        double tc = MPI_Wtime();
        if (use_types) exchange_types(u, row, col); else exchange_pack(u, buf);
        tcomm += MPI_Wtime() - tc;
        for (int i = 1; i <= ny; i++)                 /* Jacobi sweep */
            for (int j = 1; j <= nx; j++)
                v[IDX(i, j)] = 0.25 * (u[IDX(i - 1, j)] + u[IDX(i + 1, j)] + u[IDX(i, j - 1)] + u[IDX(i, j + 1)]);
        double *t = u; u = v; v = t;
    }
    double t = MPI_Wtime() - t0, s = 0;
    for (int i = 1; i <= ny; i++)                     /* weighted by global position */
        for (int j = 1; j <= nx; j++) s += u[IDX(i, j)] * (1 + ((y0_ + i) * 3 + (x0 + j)) % 5);
    MPI_Allreduce(&s, checksum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double times[2] = {t, tcomm};
    MPI_Allreduce(MPI_IN_PLACE, times, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0)
        printf("%-16s checksum %.10f  total %.3f s, exchange %.3f s\n",
               use_types ? "derived types" : "manual packing", *checksum, times[0], times[1]);
    return times[0];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    /* a px x py process grid, px the largest divisor of P not above sqrt(P) */
    for (px = 1; px * px <= size; px++) ;
    for (px--; size % px; px--) ;
    py = size / px;
    cx = rank % px; cy = rank / px;                   /* my column and row in the process grid */
    nx = NX / px + (cx < NX % px); ny = NY / py + (cy < NY % py);
    x0 = cx * (NX / px) + (cx < NX % px ? cx : NX % px);
    y0_ = cy * (NY / py) + (cy < NY % py ? cy : NY % py);
    north = cy > 0 ? rank - px : MPI_PROC_NULL;   south = cy < py - 1 ? rank + px : MPI_PROC_NULL;
    west  = cx > 0 ? rank - 1  : MPI_PROC_NULL;   east  = cx < px - 1 ? rank + 1  : MPI_PROC_NULL;

    MPI_Datatype row, col;
    MPI_Type_contiguous(nx, MPI_DOUBLE, &row);                 /* nx neighbouring doubles  */
    MPI_Type_vector(ny, 1, nx + 2, MPI_DOUBLE, &col);          /* ny doubles, stride nx + 2 */
    MPI_Type_commit(&row);
    MPI_Type_commit(&col);

    size_t cells = (size_t)(ny + 2) * (nx + 2);
    double *u = malloc(cells * sizeof(double)), *v = malloc(cells * sizeof(double));
    double *buf = malloc(4 * ny * sizeof(double));
    if (rank == 0) printf("%d x %d grid on a %d x %d process grid, %d Jacobi iterations\n", NX, NY, px, py, ITERS);
    double c1, c2;
    run(1, u, v, buf, row, col, &c1);
    run(0, u, v, buf, row, col, &c2);
    if (rank == 0) printf("results %s\n", c1 == c2 ? "identical" : "DIFFERENT");

    MPI_Type_free(&row);
    MPI_Type_free(&col);
    free(u); free(v); free(buf);
    MPI_Finalize();
    return 0;
}
```

**Line by line**

- **L7–L9** The global grid (interior points only) and the number of iterations.
- **L11–L12** Each process's position in the process grid (cx, cy), its block size (nx × ny), the global index of its first point (x0, y0_; the underscore avoids a clash with the Bessel function `y0` that some C libraries declare) and its four neighbours.
- **L14** Index of row i, column j of the local array with its ghost frame: rows of `nx + 2` doubles, row 0 and row ny + 1 are ghosts, column 0 and column nx + 1 too.
- **L19–L22** Post the four receives into the ghost frame: the north ghost row (row 0, columns 1 … nx) and the south ghost row as one `row` element each; the west and east ghost columns as one `col` element each, starting at row 1 of column 0 and column nx + 1.
- **L23–L26** Send the first and last interior rows north and south, and the first and last interior columns west and east. The column type picks `ny` doubles, one per row, `nx + 2` apart, straight out of the array: no copying in the program.
- Tags: a message travelling south has tag 0, north 1, east 2, west 3. The receive from the north neighbour (L19) expects tag 0, which is what that neighbour uses for its southward send (L24), and so on.
- **L27** Wait for all eight operations; at the domain edges some of them involve `MPI_PROC_NULL` and complete at once.
- **L32–L33** The packing version: four contiguous buffers of `ny` doubles; copy the first and last interior columns into the two send buffers.
- **L35–L42** The same eight operations, with rows sent directly (they're contiguous) and columns from and to the buffers.
- **L44–L45** Copy the received columns into the ghost columns, but only where there is a neighbour: at the domain boundary, the ghost column holds the boundary value and must not be overwritten.
- **L49–L53** Zero everything, then put the boundary value 1 into the north ghost row of the processes at the top of the domain (including the corners, which the 5-point stencil never reads).
- **L57–L59** Both arrays get the boundary values, because they swap roles every iteration; time from a common starting point.
- **L61–L63** Time the exchange separately: it includes waiting for neighbours that are slower, i.e. load imbalance and synchronisation, not just data transfer.
- **L64–L67** The Jacobi sweep: each new value is the average of the four neighbours; then swap the arrays.
- **L69–L72** A checksum weighted by the global position of each point, summed over all processes, so that it can be compared between decompositions.
- **L73–L74** The maximum of the total and exchange times over the processes, in one allreduce with `MPI_IN_PLACE`.
- **L86–L88** px is the largest divisor of P that doesn't exceed √P: 4 → 2 × 2, 6 → 2 × 3, 7 → 1 × 7.
- **L89** Rank r sits in column r mod px and row r / px of the process grid (row-major numbering).
- **L90–L92** The block distribution in each direction, with the first `NX % px` columns of processes (`NY % py` rows) getting one extra point, and the global offsets of the block.
- **L93–L94** North and south neighbours are a whole process row (px ranks) away; west and east are adjacent ranks. `MPI_PROC_NULL` at the domain boundary.
- **L97–L100** The two datatypes: a row is `nx` contiguous doubles (a contiguous type, so each send has count 1), a column is `ny` doubles with stride `nx + 2`. Created and committed once.
- **L107–L109** Run both versions from the same initial state and compare the checksums for exact equality: both versions must move exactly the same values.
- **L111–L112** Free the datatypes.

**Output on the course runner**

```text
800 x 800 grid on a 2 x 2 process grid, 200 Jacobi iterations
derived types    checksum 17816.5211863167  total 0.105 s, exchange 0.061 s
manual packing   checksum 17816.5211863167  total 0.099 s, exchange 0.053 s
results identical
```

**Correctness.** Both exchanges produce exactly the same checksum, so the vector type moves exactly the values the packing loop moves. On 1, 2 or 3 processes (process grids 1 × 1, 1 × 2 and 1 × 3) the checksum is 17816.5211863188: equal in the first 12 significant digits. The difference in the last digits comes only from the final `MPI_Allreduce`, which adds the per-process partial sums in a different grouping; the grid values themselves are identical, because every point is updated from the same four values in the same order whatever the decomposition.

**Time.** The exchange appears to take more than half of the total time. That isn't the cost of moving 4 × 400 doubles per process per iteration (about 13 kB, a few microseconds): the measured "exchange" time also contains **waiting** for neighbours that are still computing. On the runner the four processes share less than two cores, so at any moment some of them are descheduled and their neighbours wait in `MPI_Waitall`. On the dedicated test machine (4 processes on 2 cores, also oversubscribed) the picture is similar: 0.076 s and 0.072 s in total, 0.047 s and 0.044 s "exchange". With 2 processes on 2 cores (grid 1 × 2), the total drops to 0.053 s and the exchange to 0.008 s; with one process (no exchange at all) the run takes 0.109 s. That's the general lesson about timing communication: time spent in an MPI call = transfer + waiting for the partner, and the waiting part reflects load imbalance and scheduling, not the network.

**Datatypes versus packing.** Within the noise, the two versions are equally fast (on the dedicated machine with Open MPI: 0.090 s versus 0.106 s for 4 processes; with the course's MPI, 0.076 s versus 0.072 s). A column here is 400 doubles with a stride of 402: a simple layout that every implementation handles efficiently. So the datatype version, with less code and nothing to get wrong in the unpacking, is the better choice.
:::
