#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <mpi.h>
int main(int argc, char **argv) {
    int prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (!rank) printf("A provided multiple %d\n", prov == MPI_THREAD_MULTIPLE);
    /* threads each send with their own tag */
    #pragma omp parallel num_threads(2)
    {
        int t = omp_get_thread_num(), v = rank * 10 + t, got;
        MPI_Sendrecv(&v, 1, MPI_INT, (rank + 1) % size, t, &got, 1, MPI_INT, (rank + size - 1) % size, t, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        #pragma omp critical
        printf("B rank %d thread %d got %d\n", rank, t, got);
    }
    /* NBX: sparse exchange, each rank sends to rank+1 and rank+2 (mod size) */
    int dests[2] = {(rank + 1) % size, (rank + 2) % size}, payload = rank;
    MPI_Request sreq[2], bar = MPI_REQUEST_NULL;
    for (int i = 0; i < 2; i++) MPI_Issend(&payload, 1, MPI_INT, dests[i], 33, MPI_COMM_WORLD, &sreq[i]);
    int done = 0, got = 0, sum = 0;
    while (!done) {
        int flag; MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, 33, MPI_COMM_WORLD, &flag, &st);
        if (flag) { int x; MPI_Recv(&x, 1, MPI_INT, st.MPI_SOURCE, 33, MPI_COMM_WORLD, MPI_STATUS_IGNORE); got++; sum += x; }
        if (bar == MPI_REQUEST_NULL) { int all; MPI_Testall(2, sreq, &all, MPI_STATUSES_IGNORE); if (all) MPI_Ibarrier(MPI_COMM_WORLD, &bar); }
        else MPI_Test(&bar, &done, MPI_STATUS_IGNORE);
    }
    printf("C rank %d nbx got %d sum %d\n", rank, got, sum);
    /* intercommunicator */
    MPI_Comm half, inter; int color = rank < size / 2;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &half);
    MPI_Intercomm_create(half, 0, MPI_COMM_WORLD, color ? size / 2 : 0, 12, &inter);
    int rs; MPI_Comm_remote_size(inter, &rs); int hr; MPI_Comm_rank(half, &hr);
    int msg = rank, back;
    MPI_Sendrecv(&msg, 1, MPI_INT, hr, 0, &back, 1, MPI_INT, hr, 0, inter, MPI_STATUS_IGNORE);
    printf("D rank %d remote size %d partner %d\n", rank, rs, back);
    MPI_Comm merged; MPI_Intercomm_merge(inter, !color, &merged); int mr; MPI_Comm_rank(merged, &mr);
    printf("E rank %d merged rank %d\n", rank, mr);
    /* comm_create_group on odd ranks */
    MPI_Group wg, og; MPI_Comm_group(MPI_COMM_WORLD, &wg); int odd[2] = {1, 3}; MPI_Group_incl(wg, 2, odd, &og);
    if (rank % 2) { MPI_Comm oc; MPI_Comm_create_group(MPI_COMM_WORLD, og, 5, &oc); int s2; MPI_Allreduce(&rank, &s2, 1, MPI_INT, MPI_SUM, oc); printf("F rank %d odd sum %d\n", rank, s2); }
    /* nonblocking collective overlapping with computation */
    double lv = rank, gv; MPI_Request q; MPI_Iallreduce(&lv, &gv, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD, &q);
    volatile double s = 0; for (int i = 0; i < 1000000; i++) s += i;
    MPI_Wait(&q, MPI_STATUS_IGNORE); printf("G rank %d sum %g\n", rank, gv);
    MPI_Finalize();
#if MPI_VERSION >= 4
    /* sessions */
    MPI_Session ses; MPI_Session_init(MPI_INFO_NULL, MPI_ERRORS_RETURN, &ses);
    MPI_Group sg; MPI_Group_from_session_pset(ses, "mpi://WORLD", &sg);
    MPI_Comm sc; MPI_Comm_create_from_group(sg, "course.example", MPI_INFO_NULL, MPI_ERRORS_RETURN, &sc);
    int ssum, me; MPI_Comm_rank(sc, &me); MPI_Allreduce(&me, &ssum, 1, MPI_INT, MPI_SUM, sc);
    printf("H session rank %d sum %d\n", me, ssum);
    MPI_Comm_free(&sc); MPI_Group_free(&sg); MPI_Session_finalize(&ses);
#endif
    return 0;
}
