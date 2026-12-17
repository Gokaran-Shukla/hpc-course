#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <mpi.h>
typedef struct { char c; double x; int n[3]; } Rec;
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    /* vector: a column of a 4x5 matrix */
    double m[4][5];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 5; j++) m[i][j] = rank * 100 + i * 10 + j;
    MPI_Datatype col; MPI_Type_vector(4, 1, 5, MPI_DOUBLE, &col); MPI_Type_commit(&col);
    MPI_Aint lb, ext; MPI_Type_get_extent(col, &lb, &ext); int sz; MPI_Type_size(col, &sz);
    if (!rank) printf("A col size %d extent %ld\n", sz, (long)ext);
    double c4[4];
    if (rank == 0) MPI_Send(&m[0][2], 1, col, 1, 0, MPI_COMM_WORLD);
    if (rank == 1) { MPI_Recv(c4, 4, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); printf("B col %g %g %g %g\n", c4[0], c4[1], c4[2], c4[3]); }
    /* resized column to scatter columns */
    MPI_Datatype colr; MPI_Type_create_resized(col, 0, sizeof(double), &colr); MPI_Type_commit(&colr);
    double mycol[4];
    MPI_Scatter(m, 1, colr, mycol, 4, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    printf("C rank %d col %g %g\n", rank, mycol[0], mycol[3]);
    /* struct */
    Rec rr[2] = {{'a', 1.5, {1, 2, 3}}, {'b', 2.5, {4, 5, 6}}};
    int bl[3] = {1, 1, 3}; MPI_Aint di[3] = {offsetof(Rec, c), offsetof(Rec, x), offsetof(Rec, n)};
    MPI_Datatype ty[3] = {MPI_CHAR, MPI_DOUBLE, MPI_INT}, rec, rec2;
    MPI_Type_create_struct(3, bl, di, ty, &rec); MPI_Type_create_resized(rec, 0, sizeof(Rec), &rec2); MPI_Type_commit(&rec2);
    MPI_Type_size(rec2, &sz); if (!rank) printf("D rec size %d\n", sz);
    Rec in[2];
    if (rank == 0) MPI_Send(rr, 2, rec2, 2, 1, MPI_COMM_WORLD);
    if (rank == 2) { MPI_Recv(in, 2, rec2, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE); printf("E %c %g %d %c %g %d\n", in[0].c, in[0].x, in[0].n[2], in[1].c, in[1].x, in[1].n[0]); }
    /* indexed + subarray */
    int idx_bl[3] = {2, 1, 3}, idx_d[3] = {0, 5, 8}; MPI_Datatype ind; MPI_Type_indexed(3, idx_bl, idx_d, MPI_INT, &ind); MPI_Type_commit(&ind);
    int arr[12]; for (int i = 0; i < 12; i++) arr[i] = i;
    int packed[6], pos = 0; MPI_Pack(arr, 1, ind, packed, sizeof packed, &pos, MPI_COMM_WORLD);
    if (!rank) printf("F pack %d %d %d %d %d %d pos %d\n", packed[0], packed[1], packed[2], packed[3], packed[4], packed[5], pos);
    int sizes[2] = {6, 8}, subs[2] = {2, 3}, starts[2] = {1, 4}; MPI_Datatype sub;
    MPI_Type_create_subarray(2, sizes, subs, starts, MPI_ORDER_C, MPI_INT, &sub); MPI_Type_commit(&sub);
    int g[48]; for (int i = 0; i < 48; i++) g[i] = i; int out[6], p2 = 0;
    MPI_Pack(g, 1, sub, out, sizeof out, &p2, MPI_COMM_WORLD);
    MPI_Type_get_extent(sub, &lb, &ext);
    if (!rank) printf("G sub %d %d %d %d %d %d ext %ld\n", out[0], out[1], out[2], out[3], out[4], out[5], (long)ext);
    MPI_Status st; int cnt, el;
    if (rank == 3) MPI_Send(arr, 5, MPI_INT, 0, 4, MPI_COMM_WORLD);
    if (rank == 0) { MPI_Recv(arr, 2, ind, 3, 4, MPI_COMM_WORLD, &st); MPI_Get_count(&st, ind, &cnt); MPI_Get_elements(&st, ind, &el); printf("H count %d elements %d\n", cnt, el); }
    /* comm split, groups */
    MPI_Comm half; MPI_Comm_split(MPI_COMM_WORLD, rank % 2, -rank, &half);
    int hr, hs; MPI_Comm_rank(half, &hr); MPI_Comm_size(half, &hs);
    int hsum; MPI_Allreduce(&rank, &hsum, 1, MPI_INT, MPI_SUM, half);
    printf("I rank %d half %d/%d sum %d\n", rank, hr, hs, hsum);
    MPI_Group wg, eg; MPI_Comm_group(MPI_COMM_WORLD, &wg); int ev[2] = {0, 2}; MPI_Group_incl(wg, 2, ev, &eg);
    MPI_Comm evc; MPI_Comm_create(MPI_COMM_WORLD, eg, &evc);
    if (evc != MPI_COMM_NULL) { int er; MPI_Comm_rank(evc, &er); printf("J rank %d even-comm rank %d\n", rank, er); MPI_Comm_free(&evc); }
    int tr[2] = {0, 1}, out2[2]; MPI_Group hg; MPI_Comm_group(half, &hg); MPI_Group_translate_ranks(hg, 2, tr, wg, out2);
    printf("K rank %d translate %d %d\n", rank, out2[0], out2[1]);
    MPI_Comm dup; MPI_Comm_dup(MPI_COMM_WORLD, &dup); int cmp; MPI_Comm_compare(dup, MPI_COMM_WORLD, &cmp); if (!rank) printf("L congruent %d\n", cmp == MPI_CONGRUENT);
    /* cart */
    int dims[2] = {0, 0}, per[2] = {1, 0}; MPI_Dims_create(size, 2, dims);
    MPI_Comm cart; MPI_Cart_create(MPI_COMM_WORLD, 2, dims, per, 0, &cart);
    int co[2], cr; MPI_Comm_rank(cart, &cr); MPI_Cart_coords(cart, cr, 2, co);
    int up, down, lf, rt; MPI_Cart_shift(cart, 0, 1, &up, &down); MPI_Cart_shift(cart, 1, 1, &lf, &rt);
    printf("M rank %d dims %dx%d coords (%d,%d) d0 %d %d d1 %d %d\n", rank, dims[0], dims[1], co[0], co[1], up, down, lf, rt);
    int nb[4] = {-9, -9, -9, -9}; MPI_Neighbor_allgather(&rank, 1, MPI_INT, nb, 1, MPI_INT, cart);
    printf("N rank %d nbrs %d %d %d %d\n", rank, nb[0], nb[1], nb[2], nb[3]);
    int sendv[4] = {rank * 10, rank * 10 + 1, rank * 10 + 2, rank * 10 + 3}, recvv[4] = {-1, -1, -1, -1};
    MPI_Neighbor_alltoall(sendv, 1, MPI_INT, recvv, 1, MPI_INT, cart);
    printf("O rank %d a2a %d %d %d %d\n", rank, recvv[0], recvv[1], recvv[2], recvv[3]);
    int rem[2] = {0, 1}; MPI_Comm row; MPI_Cart_sub(cart, rem, &row); int rs; MPI_Comm_size(row, &rs); int rrk; MPI_Comm_rank(row, &rrk);
    printf("P rank %d row size %d rank %d\n", rank, rs, rrk);
    int d3[3] = {0, 0, 0}; MPI_Dims_create(12, 3, d3); int d2[2] = {0, 3}; MPI_Dims_create(12, 2, d2);
    if (!rank) printf("Q dims12 %d %d %d / %d %d\n", d3[0], d3[1], d3[2], d2[0], d2[1]);
    /* dist graph: ring */
    int src = (rank - 1 + size) % size, dst = (rank + 1) % size; MPI_Comm dg;
    MPI_Dist_graph_create_adjacent(MPI_COMM_WORLD, 1, &src, MPI_UNWEIGHTED, 1, &dst, MPI_UNWEIGHTED, MPI_INFO_NULL, 0, &dg);
    int gv; MPI_Neighbor_allgather(&rank, 1, MPI_INT, &gv, 1, MPI_INT, dg); printf("R rank %d got %d\n", rank, gv);
    /* attributes */
    int *tub, flag; MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &tub, &flag); if (!rank) printf("S tag_ub>=32767 %d\n", flag && *tub >= 32767);
    MPI_Finalize();
    return 0;
}
