#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
typedef struct { double v; int i; } DI;
static void mymin(void *in, void *io, int *len, MPI_Datatype *dt) {   /* non-commutative: string concat-like: keep a*10+b */
    long *a = in, *b = io; for (int i = 0; i < *len; i++) b[i] = a[i] * 10 + b[i];
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    int v = rank + 1, r;
    MPI_Reduce(&v, &r, 1, MPI_INT, MPI_PROD, 2, MPI_COMM_WORLD); if (rank == 2) printf("A prod %d\n", r);
    double d[3] = {rank, -rank, rank * 0.5}, dm[3];
    MPI_Allreduce(d, dm, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); printf("B rank %d max %g %g %g\n", rank, dm[0], dm[1], dm[2]);
    int ip = rank; MPI_Allreduce(MPI_IN_PLACE, &ip, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD); printf("C rank %d inplace %d\n", rank, ip);
    DI x = {(rank * 7) % 4, rank}, y; MPI_Allreduce(&x, &y, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD); printf("D maxloc %g at %d\n", y.v, y.i);
    MPI_Op op; MPI_Op_create(mymin, 0, &op);
    long lv = rank + 1, lr = 0; MPI_Reduce(&lv, &lr, 1, MPI_LONG, op, 0, MPI_COMM_WORLD); if (!rank) printf("E noncomm %ld\n", lr);
    MPI_Op_free(&op);
    int sc; MPI_Scan(&v, &sc, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD); int ex = -1; MPI_Exscan(&v, &ex, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("F rank %d scan %d exscan %d\n", rank, sc, rank ? ex : 0);
    int bc[4] = {0}; if (rank == 1) for (int i = 0; i < 4; i++) bc[i] = 10 + i;
    MPI_Bcast(bc, 4, MPI_INT, 1, MPI_COMM_WORLD); printf("G rank %d bc %d %d\n", rank, bc[0], bc[3]);
    int *all = malloc(sizeof(int) * 2 * size), mine[2] = {rank, rank * rank};
    MPI_Gather(mine, 2, MPI_INT, all, 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (!rank) { printf("H gather"); for (int i = 0; i < 2 * size; i++) printf(" %d", all[i]); printf("\n"); }
    MPI_Allgather(mine, 2, MPI_INT, all, 2, MPI_INT, MPI_COMM_WORLD); printf("I rank %d allg last %d\n", rank, all[2 * size - 1]);
    int sv[16]; for (int i = 0; i < 16; i++) sv[i] = 100 + i; int part[4];
    MPI_Scatter(sv, 4, MPI_INT, part, 4, MPI_INT, 3, MPI_COMM_WORLD); printf("J rank %d scat %d %d\n", rank, part[0], part[3]);
    int counts[4], displs[4], tot = 0; for (int i = 0; i < size; i++) { counts[i] = i + 1; displs[i] = tot; tot += i + 1; }
    int vin[4]; for (int i = 0; i <= rank; i++) vin[i] = rank * 100 + i;
    int vout[16]; MPI_Allgatherv(vin, rank + 1, MPI_INT, vout, counts, displs, MPI_INT, MPI_COMM_WORLD);
    printf("K rank %d agv", rank); for (int i = 0; i < tot; i++) printf(" %d", vout[i]); printf("\n");
    int a2a_s[4], a2a_r[4]; for (int i = 0; i < size; i++) a2a_s[i] = rank * 10 + i;
    MPI_Alltoall(a2a_s, 1, MPI_INT, a2a_r, 1, MPI_INT, MPI_COMM_WORLD);
    printf("L rank %d a2a %d %d %d %d\n", rank, a2a_r[0], a2a_r[1], a2a_r[2], a2a_r[3]);
    int rsb_in[4] = {1, 2, 3, 4}, rsb_out; MPI_Reduce_scatter_block(rsb_in, &rsb_out, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("M rank %d rsb %d\n", rank, rsb_out);
    int ga[16]; ga[rank] = rank * 3; MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, ga, 1, MPI_INT, MPI_COMM_WORLD);
    printf("N rank %d inplace-allg %d %d\n", rank, ga[0], ga[size - 1]);
    MPI_Request q; double t0 = rank, t1; MPI_Iallreduce(&t0, &t1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD, &q);
    MPI_Wait(&q, MPI_STATUS_IGNORE); printf("O rank %d iallreduce %g\n", rank, t1);
    MPI_Ibarrier(MPI_COMM_WORLD, &q); MPI_Wait(&q, MPI_STATUS_IGNORE);
    int a2v_sc[4], a2v_sd[4], a2v_rc[4], a2v_rd[4], sbuf[16], rbuf[16], so = 0, ro = 0;
    for (int i = 0; i < size; i++) { a2v_sc[i] = i + 1; a2v_sd[i] = so; so += i + 1; a2v_rc[i] = rank + 1; a2v_rd[i] = ro; ro += rank + 1; }
    for (int i = 0; i < so; i++) sbuf[i] = rank * 100 + i;
    MPI_Alltoallv(sbuf, a2v_sc, a2v_sd, MPI_INT, rbuf, a2v_rc, a2v_rd, MPI_INT, MPI_COMM_WORLD);
    printf("P rank %d a2av", rank); for (int i = 0; i < ro; i++) printf(" %d", rbuf[i]); printf("\n");
    MPI_Finalize();
    return 0;
}
