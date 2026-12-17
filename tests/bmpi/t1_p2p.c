#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    /* ring with nonblocking */
    int left = (rank - 1 + size) % size, right = (rank + 1) % size;
    int big = 100000;
    double *s = malloc(sizeof(double) * big), *r = malloc(sizeof(double) * big);
    for (int i = 0; i < big; i++) s[i] = rank + i;
    MPI_Request q[2];
    MPI_Irecv(r, big, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, &q[0]);
    MPI_Isend(s, big, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &q[1]);
    MPI_Status st[2];
    MPI_Waitall(2, q, st);
    int cnt; MPI_Get_count(&st[0], MPI_DOUBLE, &cnt);
    printf("A rank %d r[5]=%g count=%d src=%d\n", rank, r[5], cnt, st[0].MPI_SOURCE);
    /* any source / tags / probe */
    MPI_Comm pc; MPI_Comm_dup(MPI_COMM_WORLD, &pc);
    if (rank == 0) {
        for (int k = 1; k < size; k++) {
            MPI_Status ps; MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, pc, &ps);
            int n; MPI_Get_count(&ps, MPI_INT, &n);
            int *buf = malloc(sizeof(int) * n);
            MPI_Recv(buf, n, MPI_INT, ps.MPI_SOURCE, ps.MPI_TAG, pc, MPI_STATUS_IGNORE);
            int sum = 0; for (int i = 0; i < n; i++) sum += buf[i];
            printf("B from %d tag %d n %d sum %d\n", ps.MPI_SOURCE, ps.MPI_TAG, n, sum);
            free(buf);
        }
    } else {
        int n = rank * 3, buf[64];
        for (int i = 0; i < n; i++) buf[i] = i;
        MPI_Ssend(buf, n, MPI_INT, 0, 100 + rank, pc);
    }
    /* message ordering: same tag from same source arrives in order */
    if (rank == 1) for (int i = 0; i < 5; i++) MPI_Send(&i, 1, MPI_INT, 0, 9, MPI_COMM_WORLD);
    if (rank == 0) { for (int i = 0; i < 5; i++) { int v; MPI_Recv(&v, 1, MPI_INT, 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE); printf("C %d\n", v); } }
    /* persistent */
    int val = rank, got = -1;
    MPI_Request pr[2];
    MPI_Send_init(&val, 1, MPI_INT, right, 5, MPI_COMM_WORLD, &pr[0]);
    MPI_Recv_init(&got, 1, MPI_INT, left, 5, MPI_COMM_WORLD, &pr[1]);
    int acc = 0;
    for (int it = 0; it < 3; it++) { val = rank * 10 + it; MPI_Startall(2, pr); MPI_Waitall(2, pr, MPI_STATUSES_IGNORE); acc += got; }
    MPI_Request_free(&pr[0]); MPI_Request_free(&pr[1]);
    printf("D rank %d acc %d\n", rank, acc);
    /* mprobe */
    if (rank == 2) { double d[3] = {1.5, 2.5, 3.5}; MPI_Send(d, 3, MPI_DOUBLE, 3, 77, MPI_COMM_WORLD); }
    if (rank == 3) {
        MPI_Message m; MPI_Status ms;
        MPI_Mprobe(MPI_ANY_SOURCE, 77, MPI_COMM_WORLD, &m, &ms);
        int n; MPI_Get_count(&ms, MPI_DOUBLE, &n);
        double d[3]; MPI_Mrecv(d, n, MPI_DOUBLE, &m, MPI_STATUS_IGNORE);
        printf("E n %d d2 %g\n", n, d[2]);
    }
    /* PROC_NULL, sendrecv_replace */
    MPI_Send(&val, 1, MPI_INT, MPI_PROC_NULL, 0, MPI_COMM_WORLD);
    int x = rank;
    MPI_Sendrecv_replace(&x, 1, MPI_INT, right, 3, left, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    printf("F rank %d x %d\n", rank, x);
    /* waitany/testsome */
    MPI_Request rq[3]; int vals[3];
    for (int k = 0; k < 3; k++) MPI_Irecv(&vals[k], 1, MPI_INT, left, 50 + k, MPI_COMM_WORLD, &rq[k]);
    for (int k = 2; k >= 0; k--) { int v = 1000 * rank + k; MPI_Send(&v, 1, MPI_INT, right, 50 + k, MPI_COMM_WORLD); }
    int done = 0, tot = 0;
    while (done < 3) { int idx; MPI_Waitany(3, rq, &idx, MPI_STATUS_IGNORE); tot += vals[idx]; done++; }
    printf("G rank %d tot %d\n", rank, tot);
    /* truncation with ERRORS_RETURN */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    if (rank == 0) { int a5[5] = {0}; MPI_Send(a5, 5, MPI_INT, 1, 99, MPI_COMM_WORLD); }
    if (rank == 1) { int a2[2]; int e = MPI_Recv(a2, 2, MPI_INT, 0, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE); int cls; MPI_Error_class(e, &cls); printf("H truncate class ok %d\n", cls == MPI_ERR_TRUNCATE); }
    int e = MPI_Send(&val, 1, MPI_INT, size + 3, 0, MPI_COMM_WORLD); int cls; MPI_Error_class(e, &cls);
    printf("I rank %d bad rank class ok %d\n", rank, cls == MPI_ERR_RANK);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL);
    free(s); free(r);
    MPI_Finalize();
    return 0;
}
