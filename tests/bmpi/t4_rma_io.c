#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    /* fence + put/get on a win_create window */
    int buf[8] = {0}; MPI_Win w;
    MPI_Win_create(buf, sizeof buf, sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &w);
    MPI_Win_fence(0, w);
    int v = rank + 100; MPI_Put(&v, 1, MPI_INT, (rank + 1) % size, rank, 1, MPI_INT, w);
    MPI_Win_fence(0, w);
    printf("A rank %d buf %d %d %d %d\n", rank, buf[0], buf[1], buf[2], buf[3]);
    int g = -1; MPI_Get(&g, 1, MPI_INT, (rank + 2) % size, (rank + 1) % size, 1, MPI_INT, w); MPI_Win_fence(0, w);
    printf("B rank %d get %d\n", rank, g);
    /* accumulate to rank 0 */
    int one = rank + 1; MPI_Accumulate(&one, 1, MPI_INT, 0, 7, 1, MPI_INT, MPI_SUM, w); MPI_Win_fence(0, w);
    if (!rank) printf("C acc %d\n", buf[7]);
    MPI_Win_free(&w);
    /* passive target: counter with fetch_and_op under lock */
    int *ctr; MPI_Win cw; MPI_Win_allocate(sizeof(int), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &ctr, &cw);
    *ctr = 0; MPI_Barrier(MPI_COMM_WORLD);
    int mine[5], inc = 1;
    for (int k = 0; k < 5; k++) { MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, cw); MPI_Fetch_and_op(&inc, &mine[k], MPI_INT, 0, 0, MPI_SUM, cw); MPI_Win_unlock(0, cw); }
    MPI_Barrier(MPI_COMM_WORLD);
    if (!rank) printf("D counter %d\n", *ctr);
    MPI_Barrier(MPI_COMM_WORLD);
    int old, newv = 42, cmpv = 5 * size; MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, 0, cw); MPI_Compare_and_swap(&newv, &cmpv, &old, MPI_INT, 0, 0, cw); MPI_Win_unlock(0, cw);
    MPI_Barrier(MPI_COMM_WORLD);
    if (!rank) printf("E cas final %d\n", *ctr);
    MPI_Win_free(&cw);
    /* passive target on private memory: rank 1 busy while others put */
    double arr[4] = {0}; MPI_Win pw; MPI_Win_create(arr, sizeof arr, sizeof(double), MPI_INFO_NULL, MPI_COMM_WORLD, &pw);
    if (rank != 1) { double x = rank * 1.5; MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 1, 0, pw); MPI_Put(&x, 1, MPI_DOUBLE, 1, rank, 1, MPI_DOUBLE, pw); MPI_Win_unlock(1, pw); }
    else { volatile double s = 0; for (long i = 0; i < 20000000; i++) s += i; }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 1) printf("F arr %g %g %g %g\n", arr[0], arr[1], arr[2], arr[3]);
    MPI_Win_free(&pw);
    /* shared memory window */
    MPI_Comm node; MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    double *mem; MPI_Win sw; MPI_Win_allocate_shared(2 * sizeof(double), sizeof(double), MPI_INFO_NULL, node, &mem, &sw);
    mem[0] = rank; mem[1] = rank * 2; MPI_Win_fence(0, sw);
    MPI_Aint ssz; int du; double *other; MPI_Win_shared_query(sw, (rank + 1) % size, &ssz, &du, &other);
    printf("G rank %d neighbour mem %g %g size %ld\n", rank, other[0], other[1], (long)ssz);
    MPI_Win_fence(0, sw); MPI_Win_free(&sw);
    /* PSCW: rank 0 exposes, others access */
    int pb[4] = {0}; MPI_Win ww; MPI_Win_create(pb, sizeof pb, sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &ww);
    MPI_Group wg, g0, gothers; MPI_Comm_group(MPI_COMM_WORLD, &wg); int z = 0; MPI_Group_incl(wg, 1, &z, &g0); MPI_Group_excl(wg, 1, &z, &gothers);
    if (rank == 0) { MPI_Win_post(gothers, 0, ww); MPI_Win_wait(ww); printf("H pscw %d %d %d\n", pb[1], pb[2], pb[3]); }
    else { MPI_Win_start(g0, 0, ww); int val = rank * rank; MPI_Put(&val, 1, MPI_INT, 0, rank, 1, MPI_INT, ww); MPI_Win_complete(ww); }
    MPI_Win_free(&ww);
    /* MPI-IO: each rank writes its block with a view, rank 0 reads all */
    MPI_File fh; char fname[] = "/tmp/bmpi_test_io.dat";
    MPI_File_open(MPI_COMM_WORLD, fname, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    int data[3]; for (int i = 0; i < 3; i++) data[i] = rank * 10 + i;
    MPI_Datatype ft; MPI_Type_vector(3, 1, size, MPI_INT, &ft); MPI_Datatype ftr; MPI_Type_create_resized(ft, 0, 3 * size * sizeof(int), &ftr); MPI_Type_commit(&ftr);
    MPI_File_set_view(fh, rank * sizeof(int), MPI_INT, ftr, "native", MPI_INFO_NULL);
    MPI_File_write_all(fh, data, 3, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
    if (!rank) {
        MPI_File_open(MPI_COMM_SELF, fname, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
        int all[64]; MPI_Status st; MPI_File_read(fh, all, 3 * size, MPI_INT, &st); int n; MPI_Get_count(&st, MPI_INT, &n);
        printf("I file n %d:", n); for (int i = 0; i < n; i++) printf(" %d", all[i]); printf("\n");
        MPI_Offset fs; MPI_File_get_size(fh, &fs); printf("J size %lld\n", fs);
        MPI_File_close(&fh);
    }
    MPI_File_open(MPI_COMM_WORLD, fname, MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
    char line[32]; snprintf(line, sizeof line, "rank %d\n", rank);
    MPI_File_set_size(fh, 0);
    MPI_File_write_ordered(fh, line, (int)strlen(line), MPI_CHAR, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
    if (!rank) { FILE *f = fopen(fname, "r"); char b[200] = {0}; size_t n = fread(b, 1, 199, f); fclose(f); printf("K ordered (%zu bytes)\n%s", n, b); }
    MPI_Barrier(MPI_COMM_WORLD);
    int err = MPI_File_open(MPI_COMM_WORLD, "/nonexistent/dir/x", MPI_MODE_RDONLY, MPI_INFO_NULL, &fh); int cls; MPI_Error_class(err, &cls);
    if (!rank) printf("L open error class no-such-file %d\n", cls == MPI_ERR_NO_SUCH_FILE);
    MPI_Finalize();
    return 0;
}
