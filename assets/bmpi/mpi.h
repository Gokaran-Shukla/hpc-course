/* bmpi: a small but real MPI implementation for the HPC Mastery course.
 *
 * Every MPI program that includes this header becomes BMPI_NP processes: the program forks itself
 * before main() runs (exactly like `mpirun -np N ./a.out`, where every process runs main from the start).
 * Processes exchange messages through shared memory. It implements most of MPI-3.1/4.0 that a course
 * needs: point-to-point (all modes, nonblocking, persistent, probe, matched probe), collectives
 * (blocking and nonblocking, MPI_IN_PLACE), derived datatypes, communicators, groups, topologies and
 * neighbourhood collectives, one-sided communication, shared-memory windows, MPI-IO, sessions,
 * partitioned communication, error handlers, attributes and info objects.
 *
 * Teaching extras: a message larger than the eager limit (4 KiB, like Open MPI's shared-memory
 * transport) waits for the matching receive, so unsafe programs deadlock as they would on a real
 * system; and a global deadlock is detected and reported (which call each rank is stuck in) instead of
 * hanging until a timeout.
 *
 * Use: #define BMPI_NP 4 (or compile with -DBMPI_NP=4) and #include "mpi.h"; build with -pthread.
 * The course's runner does this for you from the comment  // mpirun -np 4  in the program. */
#ifndef BMPI_MPI_H
#define BMPI_MPI_H
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wformat-truncation"
#pragma GCC diagnostic ignored "-Wstringop-truncation"
#pragma GCC diagnostic ignored "-Wcast-function-type"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#ifndef _GNU_SOURCE        /* for sched_getcpu and friends when this header is included first */
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <errno.h>
#include <time.h>
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <complex.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <sys/prctl.h>

#ifndef BMPI_NP
#define BMPI_NP 4
#endif
#ifndef BMPI_EAGER
#define BMPI_EAGER 4096
#endif
#ifndef BMPI_SHM_MB
#define BMPI_SHM_MB 384
#endif
#define BMPI_MAXP 64
#define BF static __attribute__((unused))

/* ------------------------------------------------------------------ public types and constants */
typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;
typedef int MPI_Request;
typedef int MPI_Group;
typedef int MPI_Win;
typedef int MPI_Info;
typedef int MPI_Errhandler;
typedef int MPI_Message;
typedef int MPI_File;
typedef int MPI_Session;
typedef long MPI_Aint;
typedef long long MPI_Offset;
typedef long long MPI_Count;
typedef long MPI_Fint;

typedef struct MPI_Status {
    int MPI_SOURCE, MPI_TAG, MPI_ERROR;
    int bmpi_cancelled;
    long long bmpi_bytes;
} MPI_Status;

typedef void MPI_User_function(void *invec, void *inoutvec, int *len, MPI_Datatype *datatype);
typedef void MPI_User_function_c(void *invec, void *inoutvec, MPI_Count *len, MPI_Datatype *datatype);
typedef void MPI_Comm_errhandler_function(MPI_Comm *, int *, ...);
typedef void MPI_Win_errhandler_function(MPI_Win *, int *, ...);
typedef void MPI_File_errhandler_function(MPI_File *, int *, ...);
typedef MPI_Comm_errhandler_function MPI_Comm_errhandler_fn;
typedef int MPI_Comm_copy_attr_function(MPI_Comm, int, void *, void *, void *, int *);
typedef int MPI_Comm_delete_attr_function(MPI_Comm, int, void *, void *);
typedef int MPI_Type_copy_attr_function(MPI_Datatype, int, void *, void *, void *, int *);
typedef int MPI_Type_delete_attr_function(MPI_Datatype, int, void *, void *);
typedef int MPI_Win_copy_attr_function(MPI_Win, int, void *, void *, void *, int *);
typedef int MPI_Win_delete_attr_function(MPI_Win, int, void *, void *);
typedef int MPI_Grequest_query_function(void *, MPI_Status *);
typedef int MPI_Grequest_free_function(void *);
typedef int MPI_Grequest_cancel_function(void *, int);

#define MPI_VERSION 4
#define MPI_SUBVERSION 0

#define MPI_COMM_NULL 0
#define MPI_COMM_WORLD 1
#define MPI_COMM_SELF 2
#define MPI_GROUP_NULL 0
#define MPI_GROUP_EMPTY 1
#define MPI_DATATYPE_NULL 0
#define MPI_OP_NULL 0
#define MPI_REQUEST_NULL 0
#define MPI_WIN_NULL 0
#define MPI_INFO_NULL 0
#define MPI_INFO_ENV 1
#define MPI_ERRHANDLER_NULL 0
#define MPI_ERRORS_ARE_FATAL 1
#define MPI_ERRORS_RETURN 2
#define MPI_ERRORS_ABORT 3
#define MPI_MESSAGE_NULL 0
#define MPI_MESSAGE_NO_PROC (-1)
#define MPI_FILE_NULL 0
#define MPI_SESSION_NULL 0

#define MPI_ANY_SOURCE (-1)
#define MPI_ANY_TAG (-1)
#define MPI_PROC_NULL (-2)
#define MPI_ROOT (-3)
#define MPI_UNDEFINED (-32766)
#define MPI_KEYVAL_INVALID (-1)
#define MPI_BSEND_OVERHEAD 64
#define MPI_IN_PLACE ((void *)1)
#define MPI_BOTTOM ((void *)0)
#define MPI_STATUS_IGNORE ((MPI_Status *)0)
#define MPI_STATUSES_IGNORE ((MPI_Status *)0)
#define MPI_ERRCODES_IGNORE ((int *)0)
#define MPI_ARGV_NULL ((char **)0)
#define MPI_UNWEIGHTED ((int *)2)
#define MPI_WEIGHTS_EMPTY ((int *)3)
#define MPI_MAX_PROCESSOR_NAME 256
#define MPI_MAX_ERROR_STRING 512
#define MPI_MAX_OBJECT_NAME 128
#define MPI_MAX_LIBRARY_VERSION_STRING 256
#define MPI_MAX_INFO_KEY 255
#define MPI_MAX_INFO_VAL 1024
#define MPI_MAX_PORT_NAME 1024
#define MPI_MAX_PSET_NAME_LEN 256

#define MPI_THREAD_SINGLE 0
#define MPI_THREAD_FUNNELED 1
#define MPI_THREAD_SERIALIZED 2
#define MPI_THREAD_MULTIPLE 3

#define MPI_IDENT 0
#define MPI_CONGRUENT 1
#define MPI_SIMILAR 2
#define MPI_UNEQUAL 3

#define MPI_GRAPH 1
#define MPI_CART 2
#define MPI_DIST_GRAPH 3

#define MPI_COMM_TYPE_SHARED 1
#define MPI_COMM_TYPE_HW_GUIDED 2
#define MPI_COMM_TYPE_HW_UNGUIDED 3

#define MPI_ORDER_C 56
#define MPI_ORDER_FORTRAN 57
#define MPI_DISTRIBUTE_BLOCK 121
#define MPI_DISTRIBUTE_CYCLIC 122
#define MPI_DISTRIBUTE_NONE 123
#define MPI_DISTRIBUTE_DFLT_DARG (-49767)

/* combiners (MPI_Type_get_envelope) */
#define MPI_COMBINER_NAMED 1
#define MPI_COMBINER_DUP 2
#define MPI_COMBINER_CONTIGUOUS 3
#define MPI_COMBINER_VECTOR 4
#define MPI_COMBINER_HVECTOR 5
#define MPI_COMBINER_INDEXED 6
#define MPI_COMBINER_HINDEXED 7
#define MPI_COMBINER_INDEXED_BLOCK 8
#define MPI_COMBINER_HINDEXED_BLOCK 9
#define MPI_COMBINER_STRUCT 10
#define MPI_COMBINER_SUBARRAY 11
#define MPI_COMBINER_DARRAY 12
#define MPI_COMBINER_RESIZED 13

/* error classes */
#define MPI_SUCCESS 0
#define MPI_ERR_BUFFER 1
#define MPI_ERR_COUNT 2
#define MPI_ERR_TYPE 3
#define MPI_ERR_TAG 4
#define MPI_ERR_COMM 5
#define MPI_ERR_RANK 6
#define MPI_ERR_REQUEST 7
#define MPI_ERR_ROOT 8
#define MPI_ERR_GROUP 9
#define MPI_ERR_OP 10
#define MPI_ERR_TOPOLOGY 11
#define MPI_ERR_DIMS 12
#define MPI_ERR_ARG 13
#define MPI_ERR_UNKNOWN 14
#define MPI_ERR_TRUNCATE 15
#define MPI_ERR_OTHER 16
#define MPI_ERR_INTERN 17
#define MPI_ERR_IN_STATUS 18
#define MPI_ERR_PENDING 19
#define MPI_ERR_ACCESS 20
#define MPI_ERR_AMODE 21
#define MPI_ERR_ASSERT 22
#define MPI_ERR_BAD_FILE 23
#define MPI_ERR_BASE 24
#define MPI_ERR_CONVERSION 25
#define MPI_ERR_DISP 26
#define MPI_ERR_DUP_DATAREP 27
#define MPI_ERR_FILE_EXISTS 28
#define MPI_ERR_FILE_IN_USE 29
#define MPI_ERR_FILE 30
#define MPI_ERR_INFO_KEY 31
#define MPI_ERR_INFO_NOKEY 32
#define MPI_ERR_INFO_VALUE 33
#define MPI_ERR_INFO 34
#define MPI_ERR_IO 35
#define MPI_ERR_KEYVAL 36
#define MPI_ERR_LOCKTYPE 37
#define MPI_ERR_NAME 38
#define MPI_ERR_NO_MEM 39
#define MPI_ERR_NOT_SAME 40
#define MPI_ERR_NO_SPACE 41
#define MPI_ERR_NO_SUCH_FILE 42
#define MPI_ERR_PORT 43
#define MPI_ERR_QUOTA 44
#define MPI_ERR_READ_ONLY 45
#define MPI_ERR_RMA_CONFLICT 46
#define MPI_ERR_RMA_SYNC 47
#define MPI_ERR_SERVICE 48
#define MPI_ERR_SIZE 49
#define MPI_ERR_SPAWN 50
#define MPI_ERR_UNSUPPORTED_DATAREP 51
#define MPI_ERR_UNSUPPORTED_OPERATION 52
#define MPI_ERR_WIN 53
#define MPI_ERR_RMA_RANGE 54
#define MPI_ERR_RMA_ATTACH 55
#define MPI_ERR_RMA_SHARED 56
#define MPI_ERR_RMA_FLAVOR 57
#define MPI_ERR_SESSION 58
#define MPI_ERR_PROC_ABORTED 59
#define MPI_ERR_VALUE_TOO_LARGE 60
#define MPI_ERR_LASTCODE 92

/* predefined attribute keys */
#define MPI_TAG_UB 1
#define MPI_HOST 2
#define MPI_IO 3
#define MPI_WTIME_IS_GLOBAL 4
#define MPI_UNIVERSE_SIZE 5
#define MPI_APPNUM 6
#define MPI_LASTUSEDCODE 7
#define MPI_WIN_BASE 10
#define MPI_WIN_SIZE 11
#define MPI_WIN_DISP_UNIT 12
#define MPI_WIN_CREATE_FLAVOR 13
#define MPI_WIN_MODEL 14
#define MPI_WIN_FLAVOR_CREATE 1
#define MPI_WIN_FLAVOR_ALLOCATE 2
#define MPI_WIN_FLAVOR_DYNAMIC 3
#define MPI_WIN_FLAVOR_SHARED 4
#define MPI_WIN_SEPARATE 1
#define MPI_WIN_UNIFIED 2

/* one-sided */
#define MPI_LOCK_EXCLUSIVE 234
#define MPI_LOCK_SHARED 235
#define MPI_MODE_NOCHECK 1024
#define MPI_MODE_NOSTORE 2048
#define MPI_MODE_NOPUT 4096
#define MPI_MODE_NOPRECEDE 8192
#define MPI_MODE_NOSUCCEED 16384

/* MPI-IO */
#define MPI_MODE_CREATE 1
#define MPI_MODE_RDONLY 2
#define MPI_MODE_WRONLY 4
#define MPI_MODE_RDWR 8
#define MPI_MODE_DELETE_ON_CLOSE 16
#define MPI_MODE_UNIQUE_OPEN 32
#define MPI_MODE_EXCL 64
#define MPI_MODE_APPEND 128
#define MPI_MODE_SEQUENTIAL 256
#define MPI_SEEK_SET 600
#define MPI_SEEK_CUR 602
#define MPI_SEEK_END 604
#define MPI_DISPLACEMENT_CURRENT (-54278278)

/* attribute callbacks */
#define MPI_COMM_NULL_COPY_FN ((MPI_Comm_copy_attr_function *)0)
#define MPI_COMM_NULL_DELETE_FN ((MPI_Comm_delete_attr_function *)0)
#define MPI_COMM_DUP_FN ((MPI_Comm_copy_attr_function *)1)
#define MPI_TYPE_NULL_COPY_FN ((MPI_Type_copy_attr_function *)0)
#define MPI_TYPE_NULL_DELETE_FN ((MPI_Type_delete_attr_function *)0)
#define MPI_WIN_NULL_COPY_FN ((MPI_Win_copy_attr_function *)0)
#define MPI_WIN_NULL_DELETE_FN ((MPI_Win_delete_attr_function *)0)

/* datatypes: handle = 1 + index into the basic type table */
enum { B_CHAR, B_SCHAR, B_UCHAR, B_BYTE, B_SHORT, B_USHORT, B_INT, B_UNSIGNED, B_LONG, B_ULONG, B_LLONG, B_ULLONG,
       B_FLOAT, B_DOUBLE, B_LDOUBLE, B_BOOL, B_I8, B_I16, B_I32, B_I64, B_U8, B_U16, B_U32, B_U64, B_WCHAR,
       B_FLOAT_INT, B_DOUBLE_INT, B_LONG_INT, B_2INT, B_SHORT_INT, B_LDOUBLE_INT,
       B_CFLOAT, B_CDOUBLE, B_CLDOUBLE, B_AINT, B_OFFSET, B_COUNT, B_PACKED, B_LB, B_UB, B_NBASIC };
#define MPI_CHAR (1 + B_CHAR)
#define MPI_SIGNED_CHAR (1 + B_SCHAR)
#define MPI_UNSIGNED_CHAR (1 + B_UCHAR)
#define MPI_BYTE (1 + B_BYTE)
#define MPI_SHORT (1 + B_SHORT)
#define MPI_UNSIGNED_SHORT (1 + B_USHORT)
#define MPI_INT (1 + B_INT)
#define MPI_UNSIGNED (1 + B_UNSIGNED)
#define MPI_LONG (1 + B_LONG)
#define MPI_UNSIGNED_LONG (1 + B_ULONG)
#define MPI_LONG_LONG_INT (1 + B_LLONG)
#define MPI_LONG_LONG (1 + B_LLONG)
#define MPI_UNSIGNED_LONG_LONG (1 + B_ULLONG)
#define MPI_FLOAT (1 + B_FLOAT)
#define MPI_DOUBLE (1 + B_DOUBLE)
#define MPI_LONG_DOUBLE (1 + B_LDOUBLE)
#define MPI_C_BOOL (1 + B_BOOL)
#define MPI_INT8_T (1 + B_I8)
#define MPI_INT16_T (1 + B_I16)
#define MPI_INT32_T (1 + B_I32)
#define MPI_INT64_T (1 + B_I64)
#define MPI_UINT8_T (1 + B_U8)
#define MPI_UINT16_T (1 + B_U16)
#define MPI_UINT32_T (1 + B_U32)
#define MPI_UINT64_T (1 + B_U64)
#define MPI_WCHAR (1 + B_WCHAR)
#define MPI_FLOAT_INT (1 + B_FLOAT_INT)
#define MPI_DOUBLE_INT (1 + B_DOUBLE_INT)
#define MPI_LONG_INT (1 + B_LONG_INT)
#define MPI_2INT (1 + B_2INT)
#define MPI_SHORT_INT (1 + B_SHORT_INT)
#define MPI_LONG_DOUBLE_INT (1 + B_LDOUBLE_INT)
#define MPI_C_FLOAT_COMPLEX (1 + B_CFLOAT)
#define MPI_C_COMPLEX (1 + B_CFLOAT)
#define MPI_C_DOUBLE_COMPLEX (1 + B_CDOUBLE)
#define MPI_C_LONG_DOUBLE_COMPLEX (1 + B_CLDOUBLE)
#define MPI_AINT (1 + B_AINT)
#define MPI_OFFSET (1 + B_OFFSET)
#define MPI_COUNT (1 + B_COUNT)
#define MPI_PACKED (1 + B_PACKED)
#define MPI_LB (1 + B_LB)
#define MPI_UB (1 + B_UB)

/* reduction operations */
#define MPI_MAX 1
#define MPI_MIN 2
#define MPI_SUM 3
#define MPI_PROD 4
#define MPI_LAND 5
#define MPI_BAND 6
#define MPI_LOR 7
#define MPI_BOR 8
#define MPI_LXOR 9
#define MPI_BXOR 10
#define MPI_MAXLOC 11
#define MPI_MINLOC 12
#define MPI_REPLACE 13
#define MPI_NO_OP 14
#define BMPI_NBUILTIN_OPS 14

/* ================================================================== implementation */
typedef struct bmsg {
    struct bmsg *next;
    int ctx, src, tag, sync, from;
    volatile int done;
    size_t bytes;
    char *data;
} bmsg;

typedef struct bsvc {                       /* a one-sided operation handed to the target's service thread */
    struct bsvc *next;
    int kind, op, origin;
    volatile int done;
    char *addr;                             /* target address (in the target's address space) */
    long count;
    int nblk; long extent;                  /* flattened target datatype */
    struct bblk *blk;
    char *data;                             /* packed origin data (put/accumulate), or result (get) */
    char *cmp;                              /* compare_and_swap */
    size_t bytes;
    pthread_mutex_t *acc;                   /* accumulate lock of the target window */
} bsvc;

typedef struct bshm {
    pthread_mutex_t lock;
    int np;
    volatile int aborting, abort_reported;
    long long next_cid;
    volatile long long activity;
    pid_t pid[BMPI_MAXP];
    pthread_cond_t cond[BMPI_MAXP];
    bmsg *qh[BMPI_MAXP], *qt[BMPI_MAXP];
    volatile int nwait[BMPI_MAXP], exited[BMPI_MAXP];
    char desc[BMPI_MAXP][240];
    pthread_cond_t svc[BMPI_MAXP];
    bsvc *sh[BMPI_MAXP], *st[BMPI_MAXP];
    int svc_started[BMPI_MAXP];
    char *heap, *heap_end, *bump;
    void *freel[48];
    long long session_cid[4];
} bshm;

static bshm *bS;
static int bme, bnp;
static int b_inited, b_finalized, b_thread_level, b_sessions;
static pthread_t b_main_thread;
static int b_child_status[BMPI_MAXP], b_child_reaped[BMPI_MAXP];

static __thread int b_depth;
#define BLOCK() (pthread_mutex_lock(&bS->lock), b_depth++)
#define BUNLOCK() (b_depth--, pthread_mutex_unlock(&bS->lock))

static double bmpi_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void bmpi_write(const char *s) {
    size_t n = strlen(s);
    while (n) { ssize_t w = write(2, s, n); if (w <= 0) break; s += w; n -= (size_t)w; }
}

static void bmpi_kill_others(void) {
    for (int r = 1; r < bnp; r++)
        if (r != bme && bS->pid[r] > 0) kill(bS->pid[r], SIGKILL);
}

/* terminate every process; the message (if any) has already been printed */
static void bmpi_die(int code) {
    bS->aborting = 1;
    bS->abort_reported = 1;
    fflush(stdout);
    fflush(stderr);
    if (bme == 0) { bmpi_kill_others(); _exit(code ? code : 1); }
    _exit(code ? code : 1);          /* rank 0 sees a child exit with a non-zero code and stops the rest */
}

static void bmpi_sigchld(int sig) {
    int saved = errno, st;
    pid_t p;
    while ((p = waitpid(-1, &st, WNOHANG)) > 0) {
        int r = -1;
        for (int k = 1; k < bnp; k++) if (bS->pid[k] == p) r = k;
        if (r < 0) continue;
        b_child_reaped[r] = 1;
        b_child_status[r] = st;
        int bad = WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) != 0);
        if (bad) {
            int code = WIFSIGNALED(st) ? 128 + WTERMSIG(st) : WEXITSTATUS(st);
            if (!bS->abort_reported) {
                char buf[256];
                if (WIFSIGNALED(st))
                    snprintf(buf, sizeof buf, "bmpi: rank %d was killed by signal %d (%s); stopping all processes\n",
                             r, WTERMSIG(st), WTERMSIG(st) == SIGSEGV ? "segmentation fault" :
                             WTERMSIG(st) == SIGABRT ? "abort" : WTERMSIG(st) == SIGFPE ? "floating-point exception" :
                             WTERMSIG(st) == SIGBUS ? "bus error" : "signal");
                else
                    snprintf(buf, sizeof buf, "bmpi: rank %d exited with code %d; stopping all processes\n", r, code);
                bmpi_write(buf);
            }
            bS->abort_reported = 1;
            bS->aborting = 1;
            bmpi_kill_others();
            fflush(stdout);
            _exit(code);
        }
    }
    errno = saved;
}

static void bmpi_atexit(void) {
    fflush(stdout);
    if (b_inited && !b_finalized && !bS->aborting) {
        char buf[200];
        snprintf(buf, sizeof buf, "bmpi: rank %d returned from main without calling MPI_Finalize\n", bme);
        bmpi_write(buf);
    }
    BLOCK();
    bS->exited[bme] = 1;
    bS->activity++;
    for (int r = 0; r < bnp; r++) pthread_cond_broadcast(&bS->cond[r]);
    BUNLOCK();
    if (bme != 0) return;
    sigset_t s, old;
    sigemptyset(&s);
    sigaddset(&s, SIGCHLD);
    sigprocmask(SIG_BLOCK, &s, &old);
    int worst = 0;
    for (int r = 1; r < bnp; r++) {
        if (!b_child_reaped[r]) {
            int st;
            if (waitpid(bS->pid[r], &st, 0) == bS->pid[r]) { b_child_reaped[r] = 1; b_child_status[r] = st; }
        }
        int st = b_child_status[r];
        int code = WIFSIGNALED(st) ? 128 + WTERMSIG(st) : (WIFEXITED(st) ? WEXITSTATUS(st) : 0);
        if (code && !worst) {
            worst = code;
            if (!bS->abort_reported) {
                char buf[200];
                snprintf(buf, sizeof buf, "bmpi: rank %d exited with code %d\n", r, code);
                bmpi_write(buf);
            }
        }
    }
    if (worst) { fflush(stdout); _exit(worst); }
}

__attribute__((constructor)) static void bmpi_boot(void) {
    int np = BMPI_NP;
    const char *e = getenv("BMPI_NP");
    if (e && atoi(e) > 0) np = atoi(e);
    if (np < 1) np = 1;
    if (np > BMPI_MAXP) np = BMPI_MAXP;
    size_t sz = (size_t)BMPI_SHM_MB << 20;
    void *m = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) { perror("bmpi: mmap"); _exit(1); }
    bS = (bshm *)m;
    memset(bS, 0, sizeof *bS);
    bS->np = bnp = np;
    pthread_mutexattr_t ma;
    pthread_mutexattr_init(&ma);
    pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
    pthread_mutexattr_settype(&ma, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&bS->lock, &ma);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_SHARED);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    for (int r = 0; r < BMPI_MAXP; r++) { pthread_cond_init(&bS->cond[r], &ca); pthread_cond_init(&bS->svc[r], &ca); }
    bS->heap = (char *)m + ((sizeof(bshm) + 4095) & ~(size_t)4095);
    bS->bump = bS->heap;
    bS->heap_end = (char *)m + sz;
    bS->next_cid = 16;
    setvbuf(stdout, NULL, _IOLBF, 0);
    fflush(stdout);
    fflush(stderr);
    bme = 0;
    bS->pid[0] = getpid();
    b_main_thread = pthread_self();
    if (np > 1) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = bmpi_sigchld;
        sa.sa_flags = SA_NOCLDSTOP | SA_RESTART;
        sigaction(SIGCHLD, &sa, NULL);
    }
    for (int r = 1; r < np; r++) {
        pid_t p = fork();
        if (p < 0) { perror("bmpi: fork"); bS->pid[r] = -1; continue; }
        if (p == 0) {
            bme = r;
            signal(SIGCHLD, SIG_DFL);
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (getppid() != bS->pid[0]) _exit(1);
            int fd = open("/dev/null", O_RDONLY);
            if (fd >= 0) { dup2(fd, 0); close(fd); }
            bS->pid[r] = getpid();
            break;
        }
        bS->pid[r] = p;
    }
    atexit(bmpi_atexit);
}

/* ------------------------------------------------------------------ shared-memory allocator (G held) */
static void *bmpi_shalloc(size_t n) {
    int k = 6;
    while (((size_t)1 << k) < n + 16) k++;
    char *p = (char *)bS->freel[k];
    if (p) bS->freel[k] = *(void **)(p + 16);
    else {
        size_t need = (size_t)1 << k;
        if (bS->bump + need > bS->heap_end) {
            fprintf(stderr, "bmpi: rank %d: out of shared memory (asked for %zu bytes); "
                            "compile with -DBMPI_SHM_MB=<larger>\n", bme, n);
            bmpi_die(1);
        }
        p = bS->bump;
        bS->bump += need;
    }
    *(int *)p = k;
    return p + 16;
}
static void bmpi_shfree(void *q) {
    if (!q) return;
    char *p = (char *)q - 16;
    int k = *(int *)p;
    *(void **)(p + 16) = bS->freel[k];
    bS->freel[k] = p;
}

/* ------------------------------------------------------------------ object tables */
typedef struct { void **p; int n, cap; } btab;
static int btab_add(btab *t, void *o) {
    for (int i = 1; i < t->n; i++) if (!t->p[i]) { t->p[i] = o; return i; }
    if (t->n == 0) { t->cap = 64; t->p = (void **)calloc(t->cap, sizeof(void *)); t->n = 1; }
    if (t->n == t->cap) { t->cap *= 2; t->p = (void **)realloc(t->p, t->cap * sizeof(void *)); }
    t->p[t->n] = o;
    return t->n++;
}
static void *btab_get(btab *t, int h) { return (h > 0 && h < t->n) ? t->p[h] : NULL; }
static void btab_set(btab *t, int h, void *o) {
    while (t->n <= h) btab_add(t, NULL), t->p[t->n - 1] = NULL;
    t->p[h] = o;
}

/* ------------------------------------------------------------------ errors */
typedef struct bcomm bcomm;
static btab b_comms, b_types, b_ops, b_reqs, b_groups, b_wins, b_infos, b_errhs, b_files, b_msgs;
typedef struct { int kind; MPI_Comm_errhandler_function *cfn; } berrh;
static const char *bmpi_errnames[] = {
    "MPI_SUCCESS: no error", "MPI_ERR_BUFFER: invalid buffer pointer", "MPI_ERR_COUNT: invalid count argument",
    "MPI_ERR_TYPE: invalid datatype", "MPI_ERR_TAG: invalid tag", "MPI_ERR_COMM: invalid communicator",
    "MPI_ERR_RANK: invalid rank", "MPI_ERR_REQUEST: invalid request", "MPI_ERR_ROOT: invalid root",
    "MPI_ERR_GROUP: invalid group", "MPI_ERR_OP: invalid reduce operation", "MPI_ERR_TOPOLOGY: invalid topology",
    "MPI_ERR_DIMS: invalid dimension argument", "MPI_ERR_ARG: invalid argument", "MPI_ERR_UNKNOWN: unknown error",
    "MPI_ERR_TRUNCATE: message truncated", "MPI_ERR_OTHER: known error not in list",
    "MPI_ERR_INTERN: internal error", "MPI_ERR_IN_STATUS: error code is in status",
    "MPI_ERR_PENDING: pending request", "MPI_ERR_ACCESS: permission denied", "MPI_ERR_AMODE: invalid amode",
    "MPI_ERR_ASSERT: invalid assert", "MPI_ERR_BAD_FILE: bad file name", "MPI_ERR_BASE: invalid base",
    "MPI_ERR_CONVERSION: data conversion error", "MPI_ERR_DISP: invalid displacement",
    "MPI_ERR_DUP_DATAREP: duplicate data representation", "MPI_ERR_FILE_EXISTS: file exists",
    "MPI_ERR_FILE_IN_USE: file in use", "MPI_ERR_FILE: invalid file", "MPI_ERR_INFO_KEY: invalid info key",
    "MPI_ERR_INFO_NOKEY: no such info key", "MPI_ERR_INFO_VALUE: invalid info value", "MPI_ERR_INFO: invalid info",
    "MPI_ERR_IO: I/O error", "MPI_ERR_KEYVAL: invalid keyval", "MPI_ERR_LOCKTYPE: invalid lock type",
    "MPI_ERR_NAME: invalid name", "MPI_ERR_NO_MEM: out of memory", "MPI_ERR_NOT_SAME: arguments not identical",
    "MPI_ERR_NO_SPACE: no space left", "MPI_ERR_NO_SUCH_FILE: no such file", "MPI_ERR_PORT: invalid port",
    "MPI_ERR_QUOTA: quota exceeded", "MPI_ERR_READ_ONLY: read-only file", "MPI_ERR_RMA_CONFLICT: conflicting RMA",
    "MPI_ERR_RMA_SYNC: wrong RMA synchronization", "MPI_ERR_SERVICE: invalid service",
    "MPI_ERR_SIZE: invalid size", "MPI_ERR_SPAWN: process spawning is not supported here",
    "MPI_ERR_UNSUPPORTED_DATAREP: unsupported data representation",
    "MPI_ERR_UNSUPPORTED_OPERATION: unsupported operation", "MPI_ERR_WIN: invalid window",
    "MPI_ERR_RMA_RANGE: target memory out of window", "MPI_ERR_RMA_ATTACH: memory cannot be attached",
    "MPI_ERR_RMA_SHARED: memory cannot be shared", "MPI_ERR_RMA_FLAVOR: wrong window flavor",
    "MPI_ERR_SESSION: invalid session", "MPI_ERR_PROC_ABORTED: process aborted",
    "MPI_ERR_VALUE_TOO_LARGE: value too large"};

static MPI_Errhandler bmpi_comm_errh(MPI_Comm c);
static const char *bmpi_comm_label(MPI_Comm c);

static int bmpi_raise(MPI_Comm comm, int code, const char *fn, const char *fmt, ...) {
    char det[400] = "";
    if (fmt) { va_list ap; va_start(ap, fmt); vsnprintf(det, sizeof det, fmt, ap); va_end(ap); }
    MPI_Errhandler eh = bmpi_comm_errh(comm);
    if (eh == MPI_ERRORS_RETURN) return code;
    berrh *h = (berrh *)btab_get(&b_errhs, eh);
    if (h && h->cfn) { MPI_Comm cc = comm; int c2 = code; h->cfn(&cc, &c2); return code; }
    fflush(stdout);
    fprintf(stderr, "bmpi: rank %d: %s failed on %s: %s%s%s\n", bme, fn, bmpi_comm_label(comm),
            code >= 0 && code <= MPI_ERR_VALUE_TOO_LARGE ? bmpi_errnames[code] : "error", det[0] ? " -- " : "", det);
    fprintf(stderr, "bmpi: the error handler is MPI_ERRORS_ARE_FATAL, so all %d processes are stopped\n", bnp);
    bmpi_die(1);
    return code;
}
#define BRAISE(comm, code, ...) return bmpi_raise(comm, code, __func__, __VA_ARGS__)

static void bmpi_need_init(const char *fn) {
    if (!b_inited && !b_sessions) {
        fflush(stdout);
        fprintf(stderr, "bmpi: rank %d: %s called before MPI_Init\n", bme, fn);
        bmpi_die(1);
    }
    if (b_finalized && !b_sessions) {
        fflush(stdout);
        fprintf(stderr, "bmpi: rank %d: %s called after MPI_Finalize\n", bme, fn);
        bmpi_die(1);
    }
}
#define BINIT() bmpi_need_init(__func__)

/* ------------------------------------------------------------------ waiting with deadlock detection
 * Called with the lock held. Runs the progress engine until pred(arg) is true. */
static void bmpi_progress(void);
static void bmpi_wait(int (*pred)(void *), void *arg, const char *desc) {
    bS->nwait[bme]++;
    if (desc) snprintf(bS->desc[bme], sizeof bS->desc[bme], "%s", desc);
    long long last = bS->activity;
    double since = bmpi_now();
    for (;;) {
        bmpi_progress();
        if (pred(arg)) break;
        if (bS->activity != last) { last = bS->activity; since = bmpi_now(); }
        else if (bmpi_now() - since > 2.5) {
            int all = 1;
            for (int r = 0; r < bnp; r++) if (!bS->nwait[r] && !bS->exited[r]) all = 0;
            if (all && !bS->abort_reported) {
                bS->abort_reported = 1;
                fflush(stdout);
                char buf[400];
                bmpi_write("bmpi: DEADLOCK: every process is waiting for another one, so none can continue.\n");
                for (int r = 0; r < bnp; r++) {
                    snprintf(buf, sizeof buf, "  rank %d: %s\n", r,
                             bS->exited[r] ? "has finished (returned from main or called exit)" : bS->desc[r]);
                    bmpi_write(buf);
                }
                bmpi_die(1);
            }
            since = bmpi_now();
        }
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_nsec += 2000000;
        if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        int extra = b_depth - 1;
        for (int k = 0; k < extra; k++) pthread_mutex_unlock(&bS->lock);
        pthread_cond_timedwait(&bS->cond[bme], &bS->lock, &ts);
        for (int k = 0; k < extra; k++) pthread_mutex_lock(&bS->lock);
    }
    bS->nwait[bme]--;
}
static void bmpi_wake(int world) { bS->activity++; pthread_cond_broadcast(&bS->cond[world]); }

/* ------------------------------------------------------------------ datatypes */
typedef struct bblk { long disp; int basic; long count; } bblk;
typedef struct bdt {
    size_t size;                 /* bytes of data */
    long lb, ub, tlb, tub;       /* extent = ub - lb; true bounds */
    int nblk;
    bblk *blk;
    int committed, builtin, combiner;
    long nelem;                  /* basic elements per element (MPI_Get_elements) */
    char name[MPI_MAX_OBJECT_NAME];
} bdt;

static const struct { int size; const char *name; } bbasic[B_NBASIC] = {
    {sizeof(char), "MPI_CHAR"}, {sizeof(signed char), "MPI_SIGNED_CHAR"}, {sizeof(unsigned char), "MPI_UNSIGNED_CHAR"},
    {1, "MPI_BYTE"}, {sizeof(short), "MPI_SHORT"}, {sizeof(unsigned short), "MPI_UNSIGNED_SHORT"},
    {sizeof(int), "MPI_INT"}, {sizeof(unsigned), "MPI_UNSIGNED"}, {sizeof(long), "MPI_LONG"},
    {sizeof(unsigned long), "MPI_UNSIGNED_LONG"}, {sizeof(long long), "MPI_LONG_LONG"},
    {sizeof(unsigned long long), "MPI_UNSIGNED_LONG_LONG"}, {sizeof(float), "MPI_FLOAT"},
    {sizeof(double), "MPI_DOUBLE"}, {sizeof(long double), "MPI_LONG_DOUBLE"}, {sizeof(_Bool), "MPI_C_BOOL"},
    {1, "MPI_INT8_T"}, {2, "MPI_INT16_T"}, {4, "MPI_INT32_T"}, {8, "MPI_INT64_T"}, {1, "MPI_UINT8_T"},
    {2, "MPI_UINT16_T"}, {4, "MPI_UINT32_T"}, {8, "MPI_UINT64_T"}, {sizeof(wchar_t), "MPI_WCHAR"},
    {sizeof(struct { float a; int b; }), "MPI_FLOAT_INT"}, {sizeof(struct { double a; int b; }), "MPI_DOUBLE_INT"},
    {sizeof(struct { long a; int b; }), "MPI_LONG_INT"}, {2 * sizeof(int), "MPI_2INT"},
    {sizeof(struct { short a; int b; }), "MPI_SHORT_INT"}, {sizeof(struct { long double a; int b; }), "MPI_LONG_DOUBLE_INT"},
    {sizeof(float _Complex), "MPI_C_FLOAT_COMPLEX"}, {sizeof(double _Complex), "MPI_C_DOUBLE_COMPLEX"},
    {sizeof(long double _Complex), "MPI_C_LONG_DOUBLE_COMPLEX"}, {sizeof(MPI_Aint), "MPI_AINT"},
    {sizeof(MPI_Offset), "MPI_OFFSET"}, {sizeof(MPI_Count), "MPI_COUNT"}, {1, "MPI_PACKED"}, {0, "MPI_LB"}, {0, "MPI_UB"}};

static void bmpi_types_init(void) {
    for (int b = 0; b < B_NBASIC; b++) {
        bdt *t = (bdt *)calloc(1, sizeof(bdt));
        t->size = bbasic[b].size;
        t->lb = t->tlb = 0;
        t->ub = t->tub = bbasic[b].size;
        t->nblk = t->size ? 1 : 0;
        t->blk = (bblk *)calloc(1, sizeof(bblk));
        t->blk[0].disp = 0; t->blk[0].basic = b; t->blk[0].count = 1;
        t->committed = t->builtin = 1;
        t->combiner = MPI_COMBINER_NAMED;
        t->nelem = 1;
        strcpy(t->name, bbasic[b].name);
        btab_set(&b_types, 1 + b, t);
    }
}
static bdt *bmpi_dt(MPI_Datatype d) { return (bdt *)btab_get(&b_types, d); }
#define BEXT(t) ((t)->ub - (t)->lb)

/* new type from blocks of an old type: n blocks, block j = len[j] copies of old at byte disp[j] */
static bdt *bmpi_dt_build(bdt *old, int n, const long *len, const long *disp) {
    bdt *t = (bdt *)calloc(1, sizeof(bdt));
    long oext = BEXT(old);
    long total = 0;
    for (int j = 0; j < n; j++) total += len[j] * old->nblk;
    t->blk = (bblk *)malloc((total ? total : 1) * sizeof(bblk));
    int first = 1;
    for (int j = 0; j < n; j++) {
        if (len[j] <= 0) continue;
        long lo = disp[j] + old->lb, hi = disp[j] + old->lb + len[j] * oext;
        long tlo = disp[j] + old->tlb, thi = disp[j] + (len[j] - 1) * oext + old->tub;
        if (first) { t->lb = lo; t->ub = hi; t->tlb = tlo; t->tub = thi; first = 0; }
        else {
            if (lo < t->lb) t->lb = lo;
            if (hi > t->ub) t->ub = hi;
            if (tlo < t->tlb) t->tlb = tlo;
            if (thi > t->tub) t->tub = thi;
        }
        for (long k = 0; k < len[j]; k++)
            for (int b = 0; b < old->nblk; b++) {
                bblk x = old->blk[b];
                x.disp += disp[j] + k * oext;
                if (t->nblk) {
                    bblk *p = &t->blk[t->nblk - 1];
                    if (p->basic == x.basic && p->disp + p->count * (long)bbasic[p->basic].size == x.disp) {
                        p->count += x.count;
                        continue;
                    }
                }
                t->blk[t->nblk++] = x;
            }
        t->size += (size_t)len[j] * old->size;
        t->nelem += len[j] * old->nelem;
    }
    if (first) { t->lb = t->ub = t->tlb = t->tub = 0; }
    return t;
}
static int bmpi_dt_new(bdt *t, int combiner, MPI_Datatype *out) {
    t->combiner = combiner;
    *out = btab_add(&b_types, t);
    return MPI_SUCCESS;
}

/* pack count elements of type t from buf into out (contiguous bytes) */
static void bmpi_pack(const void *buf, long count, bdt *t, char *out) {
    const char *b = (const char *)buf;
    if (t->nblk == 1 && t->blk[0].disp == 0 && (long)t->size == BEXT(t)) {
        memcpy(out, b, (size_t)count * t->size);
        return;
    }
    long ext = BEXT(t);
    for (long i = 0; i < count; i++)
        for (int k = 0; k < t->nblk; k++) {
            size_t n = (size_t)t->blk[k].count * bbasic[t->blk[k].basic].size;
            memcpy(out, b + i * ext + t->blk[k].disp, n);
            out += n;
        }
}
/* unpack up to `bytes` bytes into count elements of type t */
static void bmpi_unpack(const char *in, size_t bytes, void *buf, long count, bdt *t) {
    char *b = (char *)buf;
    if (t->nblk == 1 && t->blk[0].disp == 0 && (long)t->size == BEXT(t)) {
        size_t n = (size_t)count * t->size;
        memcpy(b, in, bytes < n ? bytes : n);
        return;
    }
    long ext = BEXT(t);
    for (long i = 0; i < count && bytes; i++)
        for (int k = 0; k < t->nblk && bytes; k++) {
            size_t n = (size_t)t->blk[k].count * bbasic[t->blk[k].basic].size;
            if (n > bytes) n = bytes;
            memcpy(b + i * ext + t->blk[k].disp, in, n);
            in += n;
            bytes -= n;
        }
}
/* a buffer able to hold count elements of t in their memory layout */
static char *bmpi_layout_alloc(long count, bdt *t, char **raw) {
    long ext = BEXT(t);
    long span = count > 0 ? (count - 1) * ext + (t->tub - t->tlb) : 0;
    if (ext < 0) span = count * (t->tub - t->tlb) - (count - 1) * ext;
    *raw = (char *)calloc(1, (size_t)(span > 0 ? span : 1) + 64);
    return *raw - t->tlb + (ext < 0 ? -(count - 1) * ext : 0);
}

/* ------------------------------------------------------------------ reduction operations */
typedef struct { MPI_User_function *fn; MPI_User_function_c *fnc; int commute; } bop;

#define BOP_LOOP(T, EXPR) { T *a = (T *)in, *b = (T *)io; for (long i = 0; i < n; i++) { T x = a[i], y = b[i]; b[i] = (EXPR); } } break
#define BOP_INT(op, T) \
    switch (op) { case MPI_MAX: BOP_LOOP(T, x > y ? x : y); case MPI_MIN: BOP_LOOP(T, x < y ? x : y); \
                  case MPI_SUM: BOP_LOOP(T, x + y); case MPI_PROD: BOP_LOOP(T, x * y); \
                  case MPI_LAND: BOP_LOOP(T, (T)(x && y)); case MPI_LOR: BOP_LOOP(T, (T)(x || y)); \
                  case MPI_LXOR: BOP_LOOP(T, (T)(!x != !y)); case MPI_BAND: BOP_LOOP(T, x & y); \
                  case MPI_BOR: BOP_LOOP(T, x | y); case MPI_BXOR: BOP_LOOP(T, x ^ y); \
                  case MPI_REPLACE: BOP_LOOP(T, x); default: return MPI_ERR_OP; }
#define BOP_FLT(op, T) \
    switch (op) { case MPI_MAX: BOP_LOOP(T, x > y ? x : y); case MPI_MIN: BOP_LOOP(T, x < y ? x : y); \
                  case MPI_SUM: BOP_LOOP(T, x + y); case MPI_PROD: BOP_LOOP(T, x * y); \
                  case MPI_REPLACE: BOP_LOOP(T, x); default: return MPI_ERR_OP; }
#define BOP_CPX(op, T) \
    switch (op) { case MPI_SUM: BOP_LOOP(T, x + y); case MPI_PROD: BOP_LOOP(T, x * y); \
                  case MPI_REPLACE: BOP_LOOP(T, x); default: return MPI_ERR_OP; }
#define BOP_PAIR(op, V)                                                                                   \
    {                                                                                                     \
        typedef struct { V v; int i; } P;                                                                \
        P *a = (P *)in, *b = (P *)io;                                                                   \
        for (long i = 0; i < n; i++) {                                                                   \
            if (op == MPI_REPLACE) { b[i] = a[i]; continue; }                                            \
            if (op != MPI_MAXLOC && op != MPI_MINLOC) return MPI_ERR_OP;                                 \
            int better = op == MPI_MAXLOC ? a[i].v > b[i].v : a[i].v < b[i].v;                          \
            if (better) b[i] = a[i];                                                                     \
            else if (a[i].v == b[i].v && a[i].i < b[i].i) b[i].i = a[i].i;                              \
        }                                                                                                 \
    } break

/* apply a builtin op to n basic elements: io[i] = in[i] op io[i] */
static int bmpi_op_basic(int op, int basic, const void *in, void *io, long n) {
    if (op == MPI_NO_OP) return MPI_SUCCESS;
    switch (basic) {
        case B_CHAR: case B_SCHAR: case B_I8: BOP_INT(op, signed char); break;
        case B_UCHAR: case B_BYTE: case B_U8: case B_PACKED: BOP_INT(op, unsigned char); break;
        case B_SHORT: case B_I16: BOP_INT(op, short); break;
        case B_USHORT: case B_U16: BOP_INT(op, unsigned short); break;
        case B_INT: case B_I32: BOP_INT(op, int); break;
        case B_UNSIGNED: case B_U32: BOP_INT(op, unsigned); break;
        case B_LONG: case B_AINT: BOP_INT(op, long); break;
        case B_ULONG: BOP_INT(op, unsigned long); break;
        case B_LLONG: case B_I64: case B_OFFSET: case B_COUNT: BOP_INT(op, long long); break;
        case B_ULLONG: case B_U64: BOP_INT(op, unsigned long long); break;
        case B_WCHAR: BOP_INT(op, wchar_t); break;
        case B_BOOL: BOP_INT(op, _Bool); break;
        case B_FLOAT: BOP_FLT(op, float); break;
        case B_DOUBLE: BOP_FLT(op, double); break;
        case B_LDOUBLE: BOP_FLT(op, long double); break;
        case B_CFLOAT: BOP_CPX(op, float _Complex); break;
        case B_CDOUBLE: BOP_CPX(op, double _Complex); break;
        case B_CLDOUBLE: BOP_CPX(op, long double _Complex); break;
        case B_FLOAT_INT: switch (0) { default: BOP_PAIR(op, float); } break;
        case B_DOUBLE_INT: switch (0) { default: BOP_PAIR(op, double); } break;
        case B_LONG_INT: switch (0) { default: BOP_PAIR(op, long); } break;
        case B_2INT: switch (0) { default: BOP_PAIR(op, int); } break;
        case B_SHORT_INT: switch (0) { default: BOP_PAIR(op, short); } break;
        case B_LDOUBLE_INT: switch (0) { default: BOP_PAIR(op, long double); } break;
        default: return MPI_ERR_TYPE;
    }
    return MPI_SUCCESS;
}
/* io = in op io, both in the memory layout of `count` elements of datatype dt */
static int bmpi_apply_op(MPI_Op op, const void *in, void *io, long count, MPI_Datatype dt) {
    bdt *t = bmpi_dt(dt);
    if (op > BMPI_NBUILTIN_OPS) {
        bop *u = (bop *)btab_get(&b_ops, op);
        if (!u) return MPI_ERR_OP;
        MPI_Datatype d = dt;
        if (u->fnc) { MPI_Count c = count; u->fnc((void *)in, io, &c, &d); }
        else { int c = (int)count; u->fn((void *)in, io, &c, &d); }
        return MPI_SUCCESS;
    }
    long ext = BEXT(t);
    for (long i = 0; i < count; i++)
        for (int k = 0; k < t->nblk; k++) {
            int e = bmpi_op_basic(op, t->blk[k].basic, (const char *)in + i * ext + t->blk[k].disp,
                                  (char *)io + i * ext + t->blk[k].disp, t->blk[k].count);
            if (e) return e;
        }
    return MPI_SUCCESS;
}
static int bmpi_op_commutes(MPI_Op op) {
    if (op >= 1 && op <= BMPI_NBUILTIN_OPS) return 1;
    bop *u = (bop *)btab_get(&b_ops, op);
    return u ? u->commute : 1;
}

/* ------------------------------------------------------------------ groups and communicators */
typedef struct { int size; int *w; } bgroup;
typedef struct battr { int key; void *val; struct battr *next; } battr;
typedef struct { MPI_Comm_copy_attr_function *copy; MPI_Comm_delete_attr_function *del; void *extra; int used; } bkeyval;
static bkeyval b_keyvals[1024];
static int b_nkeyvals = 100;

struct bcomm {
    int cid, size, rank;
    int *w;                      /* world rank of each member of the (local) group */
    int inter, rsize, *rw;       /* intercommunicator: the remote group */
    MPI_Errhandler eh;
    char name[MPI_MAX_OBJECT_NAME];
    unsigned collseq;
    int topo, ndims, *dims, *periods;            /* MPI_CART */
    int gn, *gindex, *gedges;                     /* MPI_GRAPH */
    int indeg, outdeg, *srcs, *dsts, weighted;    /* MPI_DIST_GRAPH (also filled for cart and graph) */
    battr *attrs;
    MPI_Info info;
};

static bcomm *b_fincomm;
static bcomm *bmpi_c(MPI_Comm c) { return (bcomm *)btab_get(&b_comms, c); }
static MPI_Errhandler bmpi_comm_errh(MPI_Comm c) {
    bcomm *x = bmpi_c(c);
    if (!x) x = bmpi_c(MPI_COMM_WORLD);
    return x ? x->eh : MPI_ERRORS_ARE_FATAL;
}
static const char *bmpi_comm_label(MPI_Comm c) {
    static __thread char buf[160];
    bcomm *x = bmpi_c(c);
    if (!x) { snprintf(buf, sizeof buf, "an invalid communicator (handle %d)", c); return buf; }
    if (x->name[0]) return x->name;
    snprintf(buf, sizeof buf, "communicator %d (%d processes)", c, x->size);
    return buf;
}
static bcomm *bmpi_comm_alloc(int cid, int size, const int *w) {
    bcomm *x = (bcomm *)calloc(1, sizeof(bcomm));
    x->cid = cid;
    x->size = size;
    x->w = (int *)malloc(sizeof(int) * (size ? size : 1));
    memcpy(x->w, w, sizeof(int) * size);
    x->rank = MPI_UNDEFINED;
    for (int i = 0; i < size; i++) if (w[i] == bme) x->rank = i;
    x->eh = MPI_ERRORS_ARE_FATAL;
    return x;
}
#define BCOMM(var, comm)                                                                   \
    bcomm *var = bmpi_c(comm);                                                            \
    if (!var) BRAISE(MPI_COMM_WORLD, MPI_ERR_COMM, "the communicator handle %d is not valid (MPI_COMM_NULL or freed?)", comm)

static void bmpi_runtime_init(int level) {
    if (b_types.n) return;
    bmpi_types_init();
    for (int i = 1; i <= BMPI_NBUILTIN_OPS; i++) btab_set(&b_ops, i, calloc(1, sizeof(bop)));
    for (int i = 1; i <= 3; i++) { berrh *h = (berrh *)calloc(1, sizeof(berrh)); h->kind = i; btab_set(&b_errhs, i, h); }
    int *w = (int *)malloc(sizeof(int) * bnp);
    for (int i = 0; i < bnp; i++) w[i] = i;
    bcomm *world = bmpi_comm_alloc(0, bnp, w);
    strcpy(world->name, "MPI_COMM_WORLD");
    btab_set(&b_comms, MPI_COMM_WORLD, world);
    int me = bme;
    bcomm *self = bmpi_comm_alloc(1 + 0x40000 * (1 + bme), 1, &me);
    strcpy(self->name, "MPI_COMM_SELF");
    btab_set(&b_comms, MPI_COMM_SELF, self);
    b_fincomm = bmpi_comm_alloc(3, bnp, w);
    strcpy(b_fincomm->name, "MPI_COMM_WORLD (inside MPI_Finalize)");
    bgroup *empty = (bgroup *)calloc(1, sizeof(bgroup));
    btab_set(&b_groups, MPI_GROUP_EMPTY, empty);
    btab_set(&b_infos, MPI_INFO_ENV, calloc(1, 64));
    btab_set(&b_reqs, 0, NULL);
    b_thread_level = level;
    free(w);
}

/* ------------------------------------------------------------------ requests */
enum { RQ_SEND = 1, RQ_RECV, RQ_GEN, RQ_DONE };
typedef struct breq {
    int kind, active, complete, persistent, freed, cancelled, handle;
    MPI_Comm comm;
    int ctx, peer, tag, mode;
    void *buf;
    long count;
    MPI_Datatype dt;
    MPI_Status st;
    bmsg *msg;
    struct breq *pnext;              /* posted-receive list */
    int err;
    /* generalized / nonblocking collectives */
    pthread_t th;
    void *arg;
    void (*cleanup)(struct breq *);
    MPI_Grequest_query_function *gq;
    MPI_Grequest_free_function *gf;
    void *gstate;
    /* partitioned */
    int parts, ready;
    long partcount;
} breq;
static breq *b_ph, *b_pt;            /* posted receives, in posting order */

static void bmpi_empty_status(MPI_Status *st) {
    if (!st) return;
    st->MPI_SOURCE = MPI_ANY_SOURCE; st->MPI_TAG = MPI_ANY_TAG; st->MPI_ERROR = MPI_SUCCESS;
    st->bmpi_bytes = 0; st->bmpi_cancelled = 0;
}
static breq *bmpi_req_new(int kind) {
    breq *r = (breq *)calloc(1, sizeof(breq));
    r->kind = kind;
    r->handle = btab_add(&b_reqs, r);
    r->st.MPI_SOURCE = MPI_ANY_SOURCE;
    r->st.MPI_TAG = MPI_ANY_TAG;
    return r;
}
static void bmpi_req_free(breq *r) {
    if (r->handle) btab_set(&b_reqs, r->handle, NULL);
    free(r);
}

static int bmpi_match(const breq *r, const bmsg *m) {
    return r->ctx == m->ctx && (r->peer == MPI_ANY_SOURCE || r->peer == m->src) &&
           (r->tag == MPI_ANY_TAG || r->tag == m->tag);
}
static void bmpi_msg_release(bmsg *m) {
    if (m->sync) { m->done = 1; bmpi_wake(m->from); }
    else { bmpi_shfree(m->data); bmpi_shfree(m); }
}
static void bmpi_deliver(breq *r, bmsg *m) {
    bdt *t = bmpi_dt(r->dt);
    size_t cap = (size_t)r->count * (t ? t->size : 0), n = m->bytes;
    r->st.MPI_ERROR = MPI_SUCCESS;
    if (n > cap) { r->st.MPI_ERROR = MPI_ERR_TRUNCATE; r->err = MPI_ERR_TRUNCATE; n = cap; }
    if (n) bmpi_unpack(m->data, n, r->buf, r->count, t);
    r->st.MPI_SOURCE = m->src;
    r->st.MPI_TAG = m->tag;
    r->st.bmpi_bytes = (long long)n;
    if (r->err == MPI_ERR_TRUNCATE) r->st.bmpi_bytes = (long long)m->bytes;
    r->complete = 1;
    bmpi_msg_release(m);
    bS->activity++;
}
/* match incoming messages against posted receives, in arrival order */
static void bmpi_progress(void) {
    bmsg *prev = NULL, *m = bS->qh[bme];
    while (m) {
        bmsg *next = m->next;
        breq *pp = NULL, *r = b_ph;
        while (r && !bmpi_match(r, m)) { pp = r; r = r->pnext; }
        if (r) {
            if (prev) prev->next = next; else bS->qh[bme] = next;
            if (bS->qt[bme] == m) bS->qt[bme] = prev;
            if (pp) pp->pnext = r->pnext; else b_ph = r->pnext;
            if (b_pt == r) b_pt = pp;
            r->pnext = NULL;
            bmpi_deliver(r, m);
            if (r->freed) bmpi_req_free(r);
        } else prev = m;
        m = next;
    }
}
static void bmpi_post_recv(breq *r) {
    r->pnext = NULL;
    if (b_pt) b_pt->pnext = r; else b_ph = r;
    b_pt = r;
    bmpi_progress();
}
/* create and enqueue a message; returns it if the sender must wait for it (synchronous) */
static bmsg *bmpi_post_send(int world, int ctx, int src, int tag, const void *buf, long count, bdt *t, int sync) {
    size_t bytes = (size_t)count * t->size;
    bmsg *m = (bmsg *)bmpi_shalloc(sizeof(bmsg));
    memset(m, 0, sizeof *m);
    m->data = bytes ? (char *)bmpi_shalloc(bytes) : NULL;
    if (bytes) bmpi_pack(buf, count, t, m->data);
    m->bytes = bytes;
    m->ctx = ctx; m->src = src; m->tag = tag; m->from = bme;
    m->sync = sync;
    if (bS->qt[world]) bS->qt[world]->next = m; else bS->qh[world] = m;
    bS->qt[world] = m;
    bmpi_wake(world);
    return sync ? m : NULL;
}
static int bmpi_req_ready(breq *r) {
    if (r->complete) return 1;
    if (r->kind == RQ_SEND && r->active && (!r->msg || r->msg->done)) {
        if (r->msg) { bmpi_shfree(r->msg->data); bmpi_shfree(r->msg); r->msg = NULL; }
        r->complete = 1;
        return 1;
    }
    return 0;
}
static int bmpi_pred_req(void *a) { return bmpi_req_ready((breq *)a); }

static void bmpi_req_desc(breq *r, char *buf, size_t n, const char *fn) {
    bcomm *c = bmpi_c(r->comm);
    const char *cn = c ? (c->name[0] ? c->name : "a communicator") : "a communicator";
    if (r->kind == RQ_SEND)
        snprintf(buf, n, "%s(dest=%d, tag=%d, %ld bytes, %s): %s", fn, r->peer, r->tag,
                 r->count * (long)bmpi_dt(r->dt)->size, cn,
                 r->mode == 1 ? "a synchronous send waits for the matching receive"
                              : "waiting for the matching receive (the message is larger than the eager limit)");
    else if (r->kind == RQ_RECV) {
        char s[24], t[24];
        if (r->peer == MPI_ANY_SOURCE) strcpy(s, "MPI_ANY_SOURCE"); else snprintf(s, sizeof s, "%d", r->peer);
        if (r->tag == MPI_ANY_TAG) strcpy(t, "MPI_ANY_TAG"); else snprintf(t, sizeof t, "%d", r->tag);
        snprintf(buf, n, "%s(source=%s, tag=%s, %s): no matching message has been sent", fn, s, t, cn);
    } else snprintf(buf, n, "%s: waiting for a nonblocking operation to complete", fn);
}

/* complete request r (lock held); returns error code; fills status */
static int bmpi_req_finish(breq *r, MPI_Status *st, const char *fn) {
    if (!bmpi_req_ready(r)) {
        char d[240];
        bmpi_req_desc(r, d, sizeof d, fn);
        bmpi_wait(bmpi_pred_req, r, d);
    }
    if (st) *st = r->st;
    int err = r->err;
    if (r->kind == RQ_GEN && r->gq) { MPI_Status s2; r->gq(r->gstate, st ? st : &s2); }
    return err;
}
/* after completion: free or deactivate; sets *h */
static void bmpi_req_retire(breq *r, MPI_Request *h) {
    if (r->persistent) { r->active = 0; r->complete = 0; return; }
    if (r->cleanup) r->cleanup(r);
    if (r->gf) r->gf(r->gstate);
    bmpi_req_free(r);
    *h = MPI_REQUEST_NULL;
}

/* ------------------------------------------------------------------ init, finalize, environment */
static int bx_barrier(bcomm *c, int tag);
static __thread const char *b_collname;
BF int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
    BLOCK();
    if (b_inited) { BUNLOCK(); fprintf(stderr, "bmpi: rank %d: MPI_Init called twice\n", bme); bmpi_die(1); }
    bmpi_runtime_init(required > MPI_THREAD_MULTIPLE ? MPI_THREAD_MULTIPLE : required);
    b_inited = 1;
    BUNLOCK();
    if (provided) *provided = b_thread_level;
    return MPI_SUCCESS;
}
BF int MPI_Init(int *argc, char ***argv) {
    int p;
    return MPI_Init_thread(argc, argv, MPI_THREAD_SINGLE, &p);
}
BF int MPI_Initialized(int *flag) { *flag = b_inited; return MPI_SUCCESS; }
BF int MPI_Finalized(int *flag) { *flag = b_finalized; return MPI_SUCCESS; }
BF int MPI_Query_thread(int *p) { *p = 0; *p = b_thread_level; return MPI_SUCCESS; }
BF int MPI_Is_thread_main(int *flag) { *flag = 0; *flag = pthread_equal(pthread_self(), b_main_thread); return MPI_SUCCESS; }
BF int MPI_Finalize(void) {
    BINIT();
    BLOCK();
    b_collname = "MPI_Finalize";
    bx_barrier(b_fincomm, (b_fincomm->collseq++ & 0xFFFFF) << 8);
    BUNLOCK();
    b_finalized = 1;
    fflush(stdout);
    return MPI_SUCCESS;
}
BF int MPI_Abort(MPI_Comm comm, int code) {
    fflush(stdout);
    char buf[200];
    snprintf(buf, sizeof buf, "bmpi: MPI_Abort was called by rank %d with error code %d; stopping all processes\n", bme, code);
    if (!bS->abort_reported) bmpi_write(buf);
    bmpi_die(code ? code : 1);
    return MPI_SUCCESS;
}
BF double MPI_Wtime(void) { return bmpi_now(); }
BF double MPI_Wtick(void) { return 1e-9; }
BF int MPI_Get_processor_name(char *name, int *len) {
    char h[128] = "localhost";
    gethostname(h, sizeof h);
    h[sizeof h - 1] = 0;
    snprintf(name, MPI_MAX_PROCESSOR_NAME, "%s", h);
    *len = (int)strlen(name);
    return MPI_SUCCESS;
}
BF int MPI_Get_version(int *v, int *s) { *v = MPI_VERSION; *s = MPI_SUBVERSION; return MPI_SUCCESS; }
BF int MPI_Get_library_version(char *v, int *len) {
    snprintf(v, MPI_MAX_LIBRARY_VERSION_STRING, "bmpi 1.0 (the HPC Mastery course's teaching MPI; %d processes, "
             "shared memory, eager limit %d bytes)", bnp, BMPI_EAGER);
    *len = (int)strlen(v);
    return MPI_SUCCESS;
}
BF int MPI_Comm_size(MPI_Comm comm, int *size) { *size = 0;
    *size = 0;
    BINIT();
    BCOMM(c, comm);
    *size = c->size;
    return MPI_SUCCESS;
}
BF int MPI_Comm_rank(MPI_Comm comm, int *rank) { *rank = 0;
    *rank = MPI_UNDEFINED;
    BINIT();
    BCOMM(c, comm);
    *rank = c->rank;
    return MPI_SUCCESS;
}
BF int MPI_Comm_remote_size(MPI_Comm comm, int *size) { *size = 0;
    BCOMM(c, comm);
    if (!c->inter) BRAISE(comm, MPI_ERR_COMM, "not an intercommunicator");
    *size = c->rsize;
    return MPI_SUCCESS;
}
BF int MPI_Comm_test_inter(MPI_Comm comm, int *flag) { *flag = 0;
    BCOMM(c, comm);
    *flag = c->inter;
    return MPI_SUCCESS;
}
/* user-defined error classes and codes (MPI_Add_error_class/code/string) */
#define BMPI_MAXUSERERR 64
static int b_next_errcode = MPI_ERR_LASTCODE + 1;
static int b_user_class[BMPI_MAXUSERERR];              /* class of user code LASTCODE + 1 + k */
static char b_user_str[BMPI_MAXUSERERR][MPI_MAX_ERROR_STRING];
BF int MPI_Error_string(int code, char *s, int *len) {
    int k = code - MPI_ERR_LASTCODE - 1;
    if (k >= 0 && k < b_next_errcode - MPI_ERR_LASTCODE - 1 && k < BMPI_MAXUSERERR)
        snprintf(s, MPI_MAX_ERROR_STRING, "%s", b_user_str[k]);
    else if (code < 0 || code > MPI_ERR_VALUE_TOO_LARGE) snprintf(s, MPI_MAX_ERROR_STRING, "unknown error code %d", code);
    else snprintf(s, MPI_MAX_ERROR_STRING, "%s", bmpi_errnames[code]);
    *len = (int)strlen(s);
    return MPI_SUCCESS;
}
BF int MPI_Error_class(int code, int *cls) {
    int k = code - MPI_ERR_LASTCODE - 1;
    if (k >= 0 && k < b_next_errcode - MPI_ERR_LASTCODE - 1 && k < BMPI_MAXUSERERR) *cls = b_user_class[k];
    else *cls = code > MPI_ERR_LASTCODE ? MPI_ERR_OTHER : code;
    return MPI_SUCCESS;
}
BF int MPI_Add_error_class(int *cls) {
    int k = b_next_errcode - MPI_ERR_LASTCODE - 1;
    if (k >= BMPI_MAXUSERERR) { *cls = MPI_ERR_OTHER; return MPI_ERR_OTHER; }
    *cls = b_next_errcode++;
    b_user_class[k] = *cls; b_user_str[k][0] = 0;
    return MPI_SUCCESS;
}
BF int MPI_Add_error_code(int cls, int *code) {
    int k = b_next_errcode - MPI_ERR_LASTCODE - 1;
    if (k >= BMPI_MAXUSERERR) { *code = MPI_ERR_OTHER; return MPI_ERR_OTHER; }
    *code = b_next_errcode++;
    b_user_class[k] = cls; b_user_str[k][0] = 0;
    return MPI_SUCCESS;
}
BF int MPI_Add_error_string(int code, const char *s) {
    int k = code - MPI_ERR_LASTCODE - 1;
    if (k < 0 || k >= b_next_errcode - MPI_ERR_LASTCODE - 1 || k >= BMPI_MAXUSERERR) return MPI_ERR_ARG;
    snprintf(b_user_str[k], MPI_MAX_ERROR_STRING, "%s", s);
    return MPI_SUCCESS;
}

/* error handlers */
BF int MPI_Comm_set_errhandler(MPI_Comm comm, MPI_Errhandler eh) {
    BCOMM(c, comm);
    if (!btab_get(&b_errhs, eh)) BRAISE(comm, MPI_ERR_ARG, "invalid error handler");
    c->eh = eh;
    return MPI_SUCCESS;
}
BF int MPI_Comm_get_errhandler(MPI_Comm comm, MPI_Errhandler *eh) { *eh = MPI_ERRHANDLER_NULL;
    BCOMM(c, comm);
    *eh = c->eh;
    return MPI_SUCCESS;
}
BF int MPI_Comm_create_errhandler(MPI_Comm_errhandler_function *fn, MPI_Errhandler *eh) {
    berrh *h = (berrh *)calloc(1, sizeof(berrh));
    h->kind = 4;
    h->cfn = fn;
    *eh = btab_add(&b_errhs, h);
    return MPI_SUCCESS;
}
BF int MPI_Errhandler_free(MPI_Errhandler *eh) { *eh = MPI_ERRHANDLER_NULL; return MPI_SUCCESS; }
BF int MPI_Comm_call_errhandler(MPI_Comm comm, int code) {
    return bmpi_raise(comm, code, "MPI_Comm_call_errhandler", NULL);
}

/* ------------------------------------------------------------------ point-to-point */
static int bmpi_check_buf(MPI_Comm comm, const char *fn, long count, MPI_Datatype dt) {
    bdt *t = bmpi_dt(dt);
    if (!t) return bmpi_raise(comm, MPI_ERR_TYPE, fn, "datatype handle %d is not valid", dt);
    if (!t->committed) return bmpi_raise(comm, MPI_ERR_TYPE, fn, "the datatype has not been committed (call MPI_Type_commit)");
    if (count < 0) return bmpi_raise(comm, MPI_ERR_COUNT, fn, "count = %ld is negative", count);
    return MPI_SUCCESS;
}
/* mode: 0 standard, 1 synchronous, 2 buffered, 3 ready */
static int bmpi_isend(const void *buf, long count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, int mode,
                      breq **out, const char *fn) {
    bcomm *c = bmpi_c(comm);
    if (!c) return bmpi_raise(MPI_COMM_WORLD, MPI_ERR_COMM, fn, "the communicator handle %d is not valid", comm);
    int e = bmpi_check_buf(comm, fn, count, dt);
    if (e) return e;
    int lim = c->inter ? c->rsize : c->size;
    if (dest != MPI_PROC_NULL && (dest < 0 || dest >= lim))
        return bmpi_raise(comm, MPI_ERR_RANK, fn, "dest = %d, but the communicator has %d processes (ranks 0..%d)", dest, lim, lim - 1);
    if (tag < 0 || tag > 0x3fffffff) return bmpi_raise(comm, MPI_ERR_TAG, fn, "tag = %d (tags must be 0..MPI_TAG_UB)", tag);
    breq *r = bmpi_req_new(RQ_SEND);
    r->comm = comm; r->buf = (void *)buf; r->count = count; r->dt = dt; r->peer = dest; r->tag = tag; r->mode = mode;
    r->ctx = 2 * c->cid;
    r->active = 1;
    if (dest == MPI_PROC_NULL) { r->complete = 1; r->st.MPI_SOURCE = MPI_PROC_NULL; r->st.MPI_TAG = MPI_ANY_TAG; *out = r; return 0; }
    bdt *t = bmpi_dt(dt);
    int sync = mode == 1 || (mode == 0 && (size_t)count * t->size > BMPI_EAGER);
    int world = c->inter ? c->rw[dest] : c->w[dest];
    r->msg = bmpi_post_send(world, r->ctx, c->rank, tag, buf, count, t, sync);
    *out = r;
    return 0;
}
static int bmpi_irecv(void *buf, long count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, breq **out, const char *fn) {
    bcomm *c = bmpi_c(comm);
    if (!c) return bmpi_raise(MPI_COMM_WORLD, MPI_ERR_COMM, fn, "the communicator handle %d is not valid", comm);
    int e = bmpi_check_buf(comm, fn, count, dt);
    if (e) return e;
    int lim = c->inter ? c->rsize : c->size;
    if (src != MPI_PROC_NULL && src != MPI_ANY_SOURCE && (src < 0 || src >= lim))
        return bmpi_raise(comm, MPI_ERR_RANK, fn, "source = %d, but the communicator has %d processes", src, lim);
    if (tag != MPI_ANY_TAG && (tag < 0 || tag > 0x3fffffff)) return bmpi_raise(comm, MPI_ERR_TAG, fn, "tag = %d", tag);
    breq *r = bmpi_req_new(RQ_RECV);
    r->comm = comm; r->buf = buf; r->count = count; r->dt = dt; r->peer = src; r->tag = tag;
    r->ctx = 2 * c->cid;
    r->active = 1;
    if (src == MPI_PROC_NULL) {
        r->complete = 1; r->st.MPI_SOURCE = MPI_PROC_NULL; r->st.MPI_TAG = MPI_ANY_TAG; r->st.bmpi_bytes = 0;
        *out = r; return 0;
    }
    bmpi_post_recv(r);
    *out = r;
    return 0;
}
static int bmpi_blocking(breq *r, MPI_Status *st, const char *fn) {
    int e = bmpi_req_finish(r, st, fn);
    MPI_Comm comm = r->comm;
    bmpi_req_free(r);
    if (e == MPI_ERR_TRUNCATE)
        return bmpi_raise(comm, e, fn, "the message (%lld bytes) is longer than the receive buffer",
                          st ? st->bmpi_bytes : 0LL);
    return e;
}
#define BSENDFN(NAME, MODE)                                                                              \
    BF int NAME(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm) {          \
        BINIT(); BLOCK(); breq *r = NULL;                                                                        \
        int e = bmpi_isend(buf, count, dt, dest, tag, comm, MODE, &r, #NAME);                            \
        if (!e) e = bmpi_blocking(r, NULL, #NAME);                                                       \
        BUNLOCK(); return e;                                                                               \
    }
BSENDFN(MPI_Send, 0)
BSENDFN(MPI_Ssend, 1)
BSENDFN(MPI_Bsend, 2)
BSENDFN(MPI_Rsend, 3)
BF int MPI_Send_c(const void *buf, MPI_Count count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm) {
    BINIT(); BLOCK(); breq *r = NULL;
    int e = bmpi_isend(buf, count, dt, dest, tag, comm, 0, &r, "MPI_Send_c");
    if (!e) e = bmpi_blocking(r, NULL, "MPI_Send_c");
    BUNLOCK(); return e;
}
#define BISENDFN(NAME, MODE)                                                                                         \
    BF int NAME(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {  \
        BINIT(); BLOCK(); breq *r = NULL;                                                                                    \
        int e = bmpi_isend(buf, count, dt, dest, tag, comm, MODE, &r, #NAME);                                        \
        *req = e ? MPI_REQUEST_NULL : r->handle;                                                                      \
        BUNLOCK(); return e;                                                                                           \
    }
BISENDFN(MPI_Isend, 0)
BISENDFN(MPI_Issend, 1)
BISENDFN(MPI_Ibsend, 2)
BISENDFN(MPI_Irsend, 3)
BF int MPI_Recv(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Status *st) {
    bmpi_empty_status(st);
    BINIT(); BLOCK(); breq *r = NULL;
    MPI_Status tmp;
    int e = bmpi_irecv(buf, count, dt, src, tag, comm, &r, "MPI_Recv");
    if (!e) e = bmpi_blocking(r, st ? st : &tmp, "MPI_Recv");
    BUNLOCK(); return e;
}
BF int MPI_Recv_c(void *buf, MPI_Count count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Status *st) {
    BINIT(); BLOCK(); breq *r = NULL;
    MPI_Status tmp;
    int e = bmpi_irecv(buf, count, dt, src, tag, comm, &r, "MPI_Recv_c");
    if (!e) e = bmpi_blocking(r, st ? st : &tmp, "MPI_Recv_c");
    BUNLOCK(); return e;
}
BF int MPI_Irecv(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Request *req) {
    BINIT(); BLOCK(); breq *r = NULL;
    int e = bmpi_irecv(buf, count, dt, src, tag, comm, &r, "MPI_Irecv");
    *req = e ? MPI_REQUEST_NULL : r->handle;
    BUNLOCK(); return e;
}
BF int MPI_Isend_c(const void *buf, MPI_Count count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {
    BINIT(); BLOCK(); breq *r = NULL;
    int e = bmpi_isend(buf, count, dt, dest, tag, comm, 0, &r, "MPI_Isend_c");
    *req = e ? MPI_REQUEST_NULL : r->handle;
    BUNLOCK(); return e;
}
BF int MPI_Irecv_c(void *buf, MPI_Count count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Request *req) {
    BINIT(); BLOCK(); breq *r = NULL;
    int e = bmpi_irecv(buf, count, dt, src, tag, comm, &r, "MPI_Irecv_c");
    *req = e ? MPI_REQUEST_NULL : r->handle;
    BUNLOCK(); return e;
}
static char *b_attached;
static int b_attached_size;
BF int MPI_Buffer_attach(void *buf, int size) { b_attached = (char *)buf; b_attached_size = size; return MPI_SUCCESS; }
BF int MPI_Buffer_detach(void *buf, int *size) {
    *(void **)buf = b_attached; *size = b_attached_size; b_attached = NULL; b_attached_size = 0;
    return MPI_SUCCESS;
}

/* completion */
static breq *bmpi_rq(MPI_Request h) { return (breq *)btab_get(&b_reqs, h); }
BF int MPI_Wait(MPI_Request *req, MPI_Status *st) {
    BINIT();
    if (*req == MPI_REQUEST_NULL) { bmpi_empty_status(st); return MPI_SUCCESS; }
    BLOCK();
    breq *r = bmpi_rq(*req);
    if (!r) { BUNLOCK(); BRAISE(MPI_COMM_WORLD, MPI_ERR_REQUEST, "request handle %d is not valid", *req); }
    if (r->persistent && !r->active) { BUNLOCK(); bmpi_empty_status(st); return MPI_SUCCESS; }
    MPI_Status tmp;
    int e = bmpi_req_finish(r, st ? st : &tmp, "MPI_Wait");
    MPI_Comm comm = r->comm;
    long long bytes = r->st.bmpi_bytes;
    bmpi_req_retire(r, req);
    BUNLOCK();
    if (e == MPI_ERR_TRUNCATE) BRAISE(comm, e, "the message (%lld bytes) is longer than the receive buffer", bytes);
    return e;
}
BF int MPI_Test(MPI_Request *req, int *flag, MPI_Status *st) {
    BINIT();
    if (*req == MPI_REQUEST_NULL) { *flag = 1; bmpi_empty_status(st); return MPI_SUCCESS; }
    BLOCK();
    breq *r = bmpi_rq(*req);
    if (!r) { BUNLOCK(); BRAISE(MPI_COMM_WORLD, MPI_ERR_REQUEST, "request handle %d is not valid", *req); }
    if (r->persistent && !r->active) { BUNLOCK(); *flag = 1; bmpi_empty_status(st); return MPI_SUCCESS; }
    bmpi_progress();
    *flag = bmpi_req_ready(r);
    int e = 0;
    if (*flag) {
        if (st) *st = r->st;
        e = r->err;
        if (r->kind == RQ_GEN && r->gq) { MPI_Status s2; r->gq(r->gstate, st ? st : &s2); }
        bmpi_req_retire(r, req);
    }
    BUNLOCK();
    if (!*flag) sched_yield();
    return e;
}
BF int MPI_Request_get_status(MPI_Request req, int *flag, MPI_Status *st) {
    if (req == MPI_REQUEST_NULL) { *flag = 1; bmpi_empty_status(st); return MPI_SUCCESS; }
    BLOCK();
    breq *r = bmpi_rq(req);
    bmpi_progress();
    *flag = r ? bmpi_req_ready(r) : 1;
    if (*flag && st && r) *st = r->st;
    BUNLOCK();
    return MPI_SUCCESS;
}
static int bmpi_pred_all(void *a) {
    MPI_Request *v = ((MPI_Request **)a)[0];
    int n = *(int *)((void **)a)[1];
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (r && !(r->persistent && !r->active) && !bmpi_req_ready(r)) return 0;
    }
    return 1;
}
static int bmpi_pred_any(void *a) {
    MPI_Request *v = ((MPI_Request **)a)[0];
    int n = *(int *)((void **)a)[1], live = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) continue;
        live++;
        if (bmpi_req_ready(r)) return 1;
    }
    return live == 0;
}
static void bmpi_first_pending_desc(MPI_Request *v, int n, const char *fn, char *d, size_t dn) {
    snprintf(d, dn, "%s", fn);
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (r && !(r->persistent && !r->active) && !bmpi_req_ready(r)) {
            char x[200];
            bmpi_req_desc(r, x, sizeof x, r->kind == RQ_SEND ? "MPI_Isend" : r->kind == RQ_RECV ? "MPI_Irecv" : "request");
            snprintf(d, dn, "%s on request %d of %d: %s", fn, i, n, x);
            return;
        }
    }
}
BF int MPI_Waitall(int n, MPI_Request *v, MPI_Status *st) {
    BINIT(); BLOCK();
    void *arg[2] = {v, &n};
    if (!bmpi_pred_all(arg)) {
        char d[240];
        bmpi_first_pending_desc(v, n, "MPI_Waitall", d, sizeof d);
        bmpi_wait(bmpi_pred_all, arg, d);
    }
    int err = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) { if (st) bmpi_empty_status(&st[i]); continue; }
        if (st) st[i] = r->st;
        if (r->err) err = MPI_ERR_IN_STATUS;
        if (r->kind == RQ_GEN && r->gq) { MPI_Status s2; r->gq(r->gstate, st ? &st[i] : &s2); }
        bmpi_req_retire(r, &v[i]);
    }
    BUNLOCK();
    if (err) BRAISE(MPI_COMM_WORLD, err, "a request completed with an error (see the statuses)");
    return MPI_SUCCESS;
}
BF int MPI_Waitany(int n, MPI_Request *v, int *idx, MPI_Status *st) {
    BINIT(); BLOCK();
    void *arg[2] = {v, &n};
    char d[240];
    bmpi_first_pending_desc(v, n, "MPI_Waitany", d, sizeof d);
    bmpi_wait(bmpi_pred_any, arg, d);
    *idx = MPI_UNDEFINED;
    int e = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) continue;
        if (bmpi_req_ready(r)) {
            *idx = i;
            if (st) *st = r->st;
            e = r->err;
            bmpi_req_retire(r, &v[i]);
            break;
        }
    }
    if (*idx == MPI_UNDEFINED) bmpi_empty_status(st);
    BUNLOCK();
    return e;
}
BF int MPI_Testany(int n, MPI_Request *v, int *idx, int *flag, MPI_Status *st) {
    BINIT(); BLOCK();
    bmpi_progress();
    *idx = MPI_UNDEFINED; *flag = 0;
    int live = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) continue;
        live++;
        if (bmpi_req_ready(r)) {
            *idx = i; *flag = 1;
            if (st) *st = r->st;
            bmpi_req_retire(r, &v[i]);
            break;
        }
    }
    if (!live) { *flag = 1; bmpi_empty_status(st); }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Testall(int n, MPI_Request *v, int *flag, MPI_Status *st) {
    BINIT(); BLOCK();
    bmpi_progress();
    void *arg[2] = {v, &n};
    *flag = bmpi_pred_all(arg);
    if (*flag)
        for (int i = 0; i < n; i++) {
            breq *r = bmpi_rq(v[i]);
            if (!r || (r->persistent && !r->active)) { if (st) bmpi_empty_status(&st[i]); continue; }
            if (st) st[i] = r->st;
            bmpi_req_retire(r, &v[i]);
        }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Waitsome(int n, MPI_Request *v, int *outcount, int *idx, MPI_Status *st) {
    BINIT(); BLOCK();
    void *arg[2] = {v, &n};
    char d[240];
    bmpi_first_pending_desc(v, n, "MPI_Waitsome", d, sizeof d);
    bmpi_wait(bmpi_pred_any, arg, d);
    int k = 0, live = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) continue;
        live++;
        if (bmpi_req_ready(r)) {
            idx[k] = i;
            if (st) st[k] = r->st;
            k++;
            bmpi_req_retire(r, &v[i]);
        }
    }
    *outcount = live ? k : MPI_UNDEFINED;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Testsome(int n, MPI_Request *v, int *outcount, int *idx, MPI_Status *st) {
    BINIT(); BLOCK();
    bmpi_progress();
    int k = 0, live = 0;
    for (int i = 0; i < n; i++) {
        breq *r = bmpi_rq(v[i]);
        if (!r || (r->persistent && !r->active)) continue;
        live++;
        if (bmpi_req_ready(r)) {
            idx[k] = i;
            if (st) st[k] = r->st;
            k++;
            bmpi_req_retire(r, &v[i]);
        }
    }
    *outcount = live ? k : MPI_UNDEFINED;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Request_free(MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_rq(*req);
    if (r) {
        if (r->kind == RQ_RECV && r->active && !r->complete) r->freed = 1, btab_set(&b_reqs, r->handle, NULL), r->handle = 0;
        else if (r->kind == RQ_SEND && r->active && !bmpi_req_ready(r)) btab_set(&b_reqs, r->handle, NULL), r->handle = 0;
        else bmpi_req_free(r);
    }
    *req = MPI_REQUEST_NULL;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Cancel(MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_rq(*req);
    if (r && r->kind == RQ_RECV && r->active && !r->complete) {
        breq *pp = NULL, *x = b_ph;
        while (x && x != r) { pp = x; x = x->pnext; }
        if (x) {
            if (pp) pp->pnext = r->pnext; else b_ph = r->pnext;
            if (b_pt == r) b_pt = pp;
            r->complete = 1;
            r->st.bmpi_cancelled = 1;
        }
    }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Test_cancelled(const MPI_Status *st, int *flag) { *flag = st->bmpi_cancelled; return MPI_SUCCESS; }

BF int MPI_Get_count(const MPI_Status *st, MPI_Datatype dt, int *count) {
    *count = 0;
    bdt *t = bmpi_dt(dt);
    if (!t) BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "invalid datatype");
    if (t->size == 0) { *count = st->bmpi_bytes ? MPI_UNDEFINED : 0; return MPI_SUCCESS; }
    *count = st->bmpi_bytes % (long long)t->size ? MPI_UNDEFINED : (int)(st->bmpi_bytes / (long long)t->size);
    return MPI_SUCCESS;
}
BF int MPI_Get_count_c(const MPI_Status *st, MPI_Datatype dt, MPI_Count *count) {
    int c;
    MPI_Get_count(st, dt, &c);
    *count = c;
    return MPI_SUCCESS;
}
BF int MPI_Get_elements_x(const MPI_Status *st, MPI_Datatype dt, MPI_Count *count) {
    bdt *t = bmpi_dt(dt);
    long long bytes = st->bmpi_bytes, n = 0;
    if (!t->size) { *count = 0; return MPI_SUCCESS; }
    n = (bytes / (long long)t->size) * t->nelem;
    bytes %= (long long)t->size;
    for (int k = 0; k < t->nblk && bytes > 0; k++) {
        long long bs = bbasic[t->blk[k].basic].size, full = bytes / bs;
        if (full > t->blk[k].count) full = t->blk[k].count;
        n += full;
        bytes -= full * bs;
        if (full < t->blk[k].count) break;
    }
    *count = bytes ? MPI_UNDEFINED : n;
    return MPI_SUCCESS;
}
BF int MPI_Get_elements(const MPI_Status *st, MPI_Datatype dt, int *count) {
    MPI_Count c;
    MPI_Get_elements_x(st, dt, &c);
    *count = (int)c;
    return MPI_SUCCESS;
}
BF int MPI_Status_set_elements(MPI_Status *st, MPI_Datatype dt, int count) {
    st->bmpi_bytes = (long long)count * (long long)bmpi_dt(dt)->size / (bmpi_dt(dt)->nelem ? bmpi_dt(dt)->nelem : 1);
    return MPI_SUCCESS;
}
BF int MPI_Status_set_cancelled(MPI_Status *st, int flag) { st->bmpi_cancelled = flag; return MPI_SUCCESS; }

/* probe */
static bmsg *bmpi_find(int ctx, int src, int tag, bmsg **prevp) {
    bmsg *prev = NULL;
    for (bmsg *m = bS->qh[bme]; m; prev = m, m = m->next)
        if (m->ctx == ctx && (src == MPI_ANY_SOURCE || src == m->src) && (tag == MPI_ANY_TAG || tag == m->tag)) {
            if (prevp) *prevp = prev;
            return m;
        }
    return NULL;
}
typedef struct { int ctx, src, tag; } bprobe;
static int bmpi_pred_probe(void *a) { bprobe *p = (bprobe *)a; return bmpi_find(p->ctx, p->src, p->tag, NULL) != NULL; }
static void bmpi_fill_status(MPI_Status *st, bmsg *m) {
    if (!st) return;
    st->MPI_SOURCE = m->src; st->MPI_TAG = m->tag; st->MPI_ERROR = 0; st->bmpi_bytes = (long long)m->bytes;
    st->bmpi_cancelled = 0;
}
BF int MPI_Iprobe(int src, int tag, MPI_Comm comm, int *flag, MPI_Status *st) {
    *flag = 0;
    bmpi_empty_status(st);
    BINIT();
    BCOMM(c, comm);
    if (src == MPI_PROC_NULL) { *flag = 1; bmpi_empty_status(st); if (st) st->MPI_SOURCE = MPI_PROC_NULL; return 0; }
    BLOCK();
    bmpi_progress();
    bmsg *m = bmpi_find(2 * c->cid, src, tag, NULL);
    *flag = m != NULL;
    if (m) bmpi_fill_status(st, m);
    BUNLOCK();
    if (!*flag) sched_yield();
    return MPI_SUCCESS;
}
BF int MPI_Probe(int src, int tag, MPI_Comm comm, MPI_Status *st) {
    bmpi_empty_status(st);
    BINIT();
    BCOMM(c, comm);
    if (src == MPI_PROC_NULL) { bmpi_empty_status(st); if (st) st->MPI_SOURCE = MPI_PROC_NULL; return 0; }
    BLOCK();
    bprobe p = {2 * c->cid, src, tag};
    char d[200];
    snprintf(d, sizeof d, "MPI_Probe(source=%d, tag=%d): no matching message has been sent", src, tag);
    bmpi_wait(bmpi_pred_probe, &p, d);
    bmpi_fill_status(st, bmpi_find(p.ctx, src, tag, NULL));
    BUNLOCK();
    return MPI_SUCCESS;
}
static MPI_Message bmpi_take(bmsg *m, bmsg *prev, MPI_Comm comm) {
    if (prev) prev->next = m->next; else bS->qh[bme] = m->next;
    if (bS->qt[bme] == m) bS->qt[bme] = prev;
    m->next = NULL;
    void **h = (void **)malloc(2 * sizeof(void *));
    h[0] = m;
    h[1] = (void *)(intptr_t)comm;
    return btab_add(&b_msgs, h);
}
BF int MPI_Improbe(int src, int tag, MPI_Comm comm, int *flag, MPI_Message *msg, MPI_Status *st) {
    *flag = 0;
    bmpi_empty_status(st);
    BINIT();
    BCOMM(c, comm);
    if (src == MPI_PROC_NULL) { *flag = 1; *msg = MPI_MESSAGE_NO_PROC; bmpi_empty_status(st); return 0; }
    BLOCK();
    bmpi_progress();
    bmsg *prev, *m = bmpi_find(2 * c->cid, src, tag, &prev);
    *flag = m != NULL;
    if (m) { bmpi_fill_status(st, m); *msg = bmpi_take(m, prev, comm); }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Mprobe(int src, int tag, MPI_Comm comm, MPI_Message *msg, MPI_Status *st) {
    bmpi_empty_status(st);
    BINIT();
    BCOMM(c, comm);
    if (src == MPI_PROC_NULL) { *msg = MPI_MESSAGE_NO_PROC; bmpi_empty_status(st); return 0; }
    BLOCK();
    bprobe p = {2 * c->cid, src, tag};
    bmpi_wait(bmpi_pred_probe, &p, "MPI_Mprobe: no matching message has been sent");
    bmsg *prev, *m = bmpi_find(p.ctx, src, tag, &prev);
    bmpi_fill_status(st, m);
    *msg = bmpi_take(m, prev, comm);
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Mrecv(void *buf, int count, MPI_Datatype dt, MPI_Message *msg, MPI_Status *st) {
    if (*msg == MPI_MESSAGE_NO_PROC) { bmpi_empty_status(st); if (st) st->MPI_SOURCE = MPI_PROC_NULL; *msg = MPI_MESSAGE_NULL; return 0; }
    BLOCK();
    void **h = (void **)btab_get(&b_msgs, *msg);
    if (!h) { BUNLOCK(); BRAISE(MPI_COMM_WORLD, MPI_ERR_REQUEST, "invalid message handle"); }
    breq r;
    memset(&r, 0, sizeof r);
    r.buf = buf; r.count = count; r.dt = dt;
    bmpi_deliver(&r, (bmsg *)h[0]);
    if (st) *st = r.st;
    btab_set(&b_msgs, *msg, NULL);
    free(h);
    *msg = MPI_MESSAGE_NULL;
    BUNLOCK();
    return r.err;
}
BF int MPI_Imrecv(void *buf, int count, MPI_Datatype dt, MPI_Message *msg, MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_req_new(RQ_RECV);
    r->active = 1;
    if (*msg == MPI_MESSAGE_NO_PROC) { r->complete = 1; r->st.MPI_SOURCE = MPI_PROC_NULL; *msg = MPI_MESSAGE_NULL; }
    else {
        void **h = (void **)btab_get(&b_msgs, *msg);
        r->buf = buf; r->count = count; r->dt = dt; r->comm = (MPI_Comm)(intptr_t)h[1];
        bmpi_deliver(r, (bmsg *)h[0]);
        btab_set(&b_msgs, *msg, NULL);
        free(h);
        *msg = MPI_MESSAGE_NULL;
    }
    *req = r->handle;
    BUNLOCK();
    return MPI_SUCCESS;
}

BF int MPI_Sendrecv(const void *sbuf, int scount, MPI_Datatype sdt, int dest, int stag, void *rbuf, int rcount,
                    MPI_Datatype rdt, int src, int rtag, MPI_Comm comm, MPI_Status *st) {
    BINIT(); BLOCK();
    breq *rr = NULL, *sr = NULL;
    int e = bmpi_irecv(rbuf, rcount, rdt, src, rtag, comm, &rr, "MPI_Sendrecv");
    if (!e) e = bmpi_isend(sbuf, scount, sdt, dest, stag, comm, 0, &sr, "MPI_Sendrecv");
    if (!e) {
        e = bmpi_req_finish(sr, NULL, "MPI_Sendrecv (send part)");
        bmpi_req_free(sr);
        MPI_Status tmp;
        int e2 = bmpi_blocking(rr, st ? st : &tmp, "MPI_Sendrecv (receive part)");
        if (!e) e = e2;
    }
    BUNLOCK();
    return e;
}
BF int MPI_Sendrecv_replace(void *buf, int count, MPI_Datatype dt, int dest, int stag, int src, int rtag,
                            MPI_Comm comm, MPI_Status *st) {
    BINIT();
    bdt *t = bmpi_dt(dt);
    char *raw, *tmp = bmpi_layout_alloc(count, t, &raw);
    char *pk = (char *)malloc((size_t)count * t->size + 1);
    bmpi_pack(buf, count, t, pk);
    bmpi_unpack(pk, (size_t)count * t->size, tmp, count, t);
    int e = MPI_Sendrecv(tmp, count, dt, dest, stag, buf, count, dt, src, rtag, comm, st);
    free(pk);
    free(raw);
    return e;
}

/* persistent requests */
static int bmpi_persist(int kind, void *buf, int count, MPI_Datatype dt, int peer, int tag, MPI_Comm comm, int mode,
                        MPI_Request *req) {
    BINIT();
    BCOMM(c, comm);
    BLOCK();
    breq *r = bmpi_req_new(kind);
    r->persistent = 1; r->buf = buf; r->count = count; r->dt = dt; r->peer = peer; r->tag = tag;
    r->comm = comm; r->ctx = 2 * c->cid; r->mode = mode;
    *req = r->handle;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Send_init(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {
    return bmpi_persist(RQ_SEND, (void *)buf, count, dt, dest, tag, comm, 0, req);
}
BF int MPI_Ssend_init(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {
    return bmpi_persist(RQ_SEND, (void *)buf, count, dt, dest, tag, comm, 1, req);
}
BF int MPI_Bsend_init(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {
    return bmpi_persist(RQ_SEND, (void *)buf, count, dt, dest, tag, comm, 2, req);
}
BF int MPI_Rsend_init(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm, MPI_Request *req) {
    return bmpi_persist(RQ_SEND, (void *)buf, count, dt, dest, tag, comm, 3, req);
}
BF int MPI_Recv_init(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Request *req) {
    return bmpi_persist(RQ_RECV, buf, count, dt, src, tag, comm, 0, req);
}
static int bmpi_start_one(breq *r) {
    if (r->active) return bmpi_raise(r->comm, MPI_ERR_REQUEST, "MPI_Start", "the persistent request is already active");
    r->complete = 0; r->err = 0;
    bmpi_empty_status(&r->st);
    r->active = 1;
    if (r->kind == RQ_GEN && r->parts) { r->ready = 0; return 0; }        /* partitioned: wait for MPI_Pready */
    if (r->kind == RQ_GEN) return 0;
    bcomm *c = bmpi_c(r->comm);
    if (r->peer == MPI_PROC_NULL) { r->complete = 1; r->st.MPI_SOURCE = MPI_PROC_NULL; return 0; }
    if (r->kind == RQ_SEND) {
        bdt *t = bmpi_dt(r->dt);
        int sync = r->mode == 1 || (r->mode == 0 && (size_t)r->count * t->size > BMPI_EAGER);
        r->msg = bmpi_post_send(c->inter ? c->rw[r->peer] : c->w[r->peer], r->ctx, c->rank, r->tag, r->buf, r->count, t, sync);
    } else bmpi_post_recv(r);
    return 0;
}
BF int MPI_Start(MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_rq(*req);
    int e = r ? bmpi_start_one(r) : MPI_ERR_REQUEST;
    BUNLOCK();
    return e;
}
BF int MPI_Startall(int n, MPI_Request *v) {
    BLOCK();
    for (int i = 0; i < n; i++) { breq *r = bmpi_rq(v[i]); if (r) bmpi_start_one(r); }
    BUNLOCK();
    return MPI_SUCCESS;
}

/* partitioned communication (MPI 4.0) */
BF int MPI_Psend_init(const void *buf, int partitions, MPI_Count count, MPI_Datatype dt, int dest, int tag,
                      MPI_Comm comm, MPI_Info info, MPI_Request *req) {
    int e = bmpi_persist(RQ_GEN, (void *)buf, (int)(partitions * count), dt, dest, tag, comm, 0, req);
    BLOCK();
    breq *r = bmpi_rq(*req);
    r->parts = partitions; r->partcount = count; r->mode = 10;
    BUNLOCK();
    return e;
}
BF int MPI_Precv_init(void *buf, int partitions, MPI_Count count, MPI_Datatype dt, int src, int tag,
                      MPI_Comm comm, MPI_Info info, MPI_Request *req) {
    int e = bmpi_persist(RQ_RECV, buf, (int)(partitions * count), dt, src, tag, comm, 0, req);
    BLOCK();
    bmpi_rq(*req)->parts = partitions;
    bmpi_rq(*req)->partcount = count;
    BUNLOCK();
    return e;
}
BF int MPI_Pready(int partition, MPI_Request req) {
    BLOCK();
    breq *r = bmpi_rq(req);
    if (++r->ready == r->parts) {
        bcomm *c = bmpi_c(r->comm);
        bdt *t = bmpi_dt(r->dt);
        bmpi_post_send(c->w[r->peer], r->ctx, c->rank, r->tag, r->buf, r->count, t, 0);
        r->complete = 1;
    }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Pready_range(int lo, int hi, MPI_Request req) {
    for (int p = lo; p <= hi; p++) MPI_Pready(p, req);
    return MPI_SUCCESS;
}
BF int MPI_Parrived(MPI_Request req, int partition, int *flag) {
    BLOCK();
    bmpi_progress();
    breq *r = bmpi_rq(req);
    *flag = r ? r->complete : 1;
    BUNLOCK();
    return MPI_SUCCESS;
}

/* generalized requests */
BF int MPI_Grequest_start(MPI_Grequest_query_function *q, MPI_Grequest_free_function *f,
                          MPI_Grequest_cancel_function *c, void *state, MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_req_new(RQ_GEN);
    r->active = 1; r->gq = q; r->gf = f; r->gstate = state;
    *req = r->handle;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Grequest_complete(MPI_Request req) {
    BLOCK();
    breq *r = bmpi_rq(req);
    if (r) { r->complete = 1; bmpi_wake(bme); }
    BUNLOCK();
    return MPI_SUCCESS;
}

/* ------------------------------------------------------------------ collective building blocks (lock held) */
static __thread int b_helper;           /* nonblocking-collective helper thread: not counted by the deadlock detector */

static unsigned bmpi_coll_tag(bcomm *c) { return (c->collseq++ & 0xFFFFFu) << 8; }
static void bc_send(bcomm *c, int dest, int tag, const void *buf, long count, MPI_Datatype dt) {
    bmpi_post_send(c->w[dest], 2 * c->cid + 1, c->rank, tag, buf, count, bmpi_dt(dt), 0);
}
static int bc_recv(bcomm *c, int src, int tag, void *buf, long count, MPI_Datatype dt) {
    breq *r = bmpi_req_new(RQ_RECV);
    r->buf = buf; r->count = count; r->dt = dt; r->peer = src; r->tag = tag; r->ctx = 2 * c->cid + 1; r->active = 1;
    bmpi_post_recv(r);
    if (!r->complete) {
        char d[240];
        snprintf(d, sizeof d, "%s on %s: waiting for rank %d to take part (has every process called it, "
                 "in the same order?)", b_collname, c->name[0] ? c->name : "a communicator", src);
        if (b_helper) bS->nwait[bme]--;
        bmpi_wait(bmpi_pred_req, r, d);
        if (b_helper) bS->nwait[bme]++;
    }
    int e = r->err;
    if (!e && r->st.bmpi_bytes != (long long)count * (long long)bmpi_dt(dt)->size) e = MPI_ERR_TRUNCATE;
    bmpi_req_free(r);
    return e;
}
static int bmpi_coll_check(bcomm *c, const char *fn, long count, MPI_Datatype dt) {
    bdt *t = bmpi_dt(dt);
    if (!t) return bmpi_raise(0, MPI_ERR_TYPE, fn, "invalid datatype handle %d", dt);
    if (!t->committed) return bmpi_raise(0, MPI_ERR_TYPE, fn, "the datatype has not been committed");
    if (count < 0) return bmpi_raise(0, MPI_ERR_COUNT, fn, "negative count %ld", count);
    if (c->inter) return bmpi_raise(0, MPI_ERR_COMM, fn, "collectives on intercommunicators are not supported by bmpi");
    return 0;
}
/* copy count elements of sdt at s into count2 elements of rdt at d (type signatures assumed to match) */
static void bmpi_copy(const void *s, long scount, MPI_Datatype sdt, void *d, long rcount, MPI_Datatype rdt) {
    bdt *st = bmpi_dt(sdt), *rt = bmpi_dt(rdt);
    size_t n = (size_t)scount * st->size;
    char *tmp = (char *)malloc(n + 1);
    bmpi_pack(s, scount, st, tmp);
    bmpi_unpack(tmp, n, d, rcount, rt);
    free(tmp);
}

static int bx_barrier(bcomm *c, int tag) {
    int n = c->size, me = c->rank, round = 0;
    char x = 0;
    for (int k = 1; k < n; k <<= 1, round++) {
        bc_send(c, (me + k) % n, tag | round, &x, 0, MPI_BYTE);
        bc_recv(c, (me - k + n) % n, tag | round, &x, 0, MPI_BYTE);
    }
    return 0;
}
static int bx_bcast(bcomm *c, int tag, void *buf, long count, MPI_Datatype dt, int root) {
    int n = c->size, rel = (c->rank - root + n) % n, mask = 1, e = 0;
    while (mask < n) {
        if (rel & mask) { e = bc_recv(c, (rel - mask + root) % n, tag, buf, count, dt); break; }
        mask <<= 1;
    }
    mask >>= 1;
    while (mask > 0) {
        if (rel + mask < n) bc_send(c, (rel + mask + root) % n, tag, buf, count, dt);
        mask >>= 1;
    }
    return e;
}
static int bx_reduce(bcomm *c, int tag, const void *sbuf, void *rbuf, long count, MPI_Datatype dt, MPI_Op op, int root) {
    int n = c->size, me = c->rank;
    const void *mine = sbuf == MPI_IN_PLACE ? rbuf : sbuf;
    if (me != root) { bc_send(c, root, tag, mine, count, dt); return 0; }
    bdt *t = bmpi_dt(dt);
    char *rawa, *rawv, *acc = bmpi_layout_alloc(count, t, &rawa), *v = bmpi_layout_alloc(count, t, &rawv);
    int e = 0;
    for (int r = n - 1; r >= 0; r--) {
        char *dst = r == n - 1 ? acc : v;
        if (r == me) bmpi_copy(mine, count, dt, dst, count, dt);
        else e |= bc_recv(c, r, tag, dst, count, dt);
        if (r != n - 1) { int x = bmpi_apply_op(op, v, acc, count, dt); if (x) e = x; }
    }
    bmpi_copy(acc, count, dt, rbuf, count, dt);
    free(rawa);
    free(rawv);
    return e;
}
static int bx_allreduce(bcomm *c, int tag, const void *sbuf, void *rbuf, long count, MPI_Datatype dt, MPI_Op op) {
    int e = bx_reduce(c, tag, sbuf, rbuf, count, dt, op, 0);
    if (!e) e = bx_bcast(c, tag | 1, rbuf, count, dt, 0);
    return e;
}
static int bx_gatherv(bcomm *c, int tag, const void *sbuf, long scount, MPI_Datatype sdt, void *rbuf,
                      const int *rcounts, const int *displs, long rcount1, MPI_Datatype rdt, int root) {
    int n = c->size, me = c->rank, e = 0;
    if (me != root) { bc_send(c, root, tag, sbuf, scount, sdt); return 0; }
    long ext = BEXT(bmpi_dt(rdt));
    for (int r = 0; r < n; r++) {
        long cnt = rcounts ? rcounts[r] : rcount1;
        char *dst = (char *)rbuf + (displs ? (long)displs[r] : (long)r * rcount1) * ext;
        if (r == me) { if (sbuf != MPI_IN_PLACE) bmpi_copy(sbuf, scount, sdt, dst, cnt, rdt); }
        else e |= bc_recv(c, r, tag, dst, cnt, rdt);
    }
    return e;
}
static int bx_scatterv(bcomm *c, int tag, const void *sbuf, const int *scounts, const int *displs, long scount1,
                       MPI_Datatype sdt, void *rbuf, long rcount, MPI_Datatype rdt, int root) {
    int n = c->size, me = c->rank;
    if (me != root) return bc_recv(c, root, tag, rbuf, rcount, rdt);
    long ext = BEXT(bmpi_dt(sdt));
    for (int r = 0; r < n; r++) {
        long cnt = scounts ? scounts[r] : scount1;
        const char *src = (const char *)sbuf + (displs ? (long)displs[r] : (long)r * scount1) * ext;
        if (r == me) { if (rbuf != MPI_IN_PLACE) bmpi_copy(src, cnt, sdt, rbuf, rcount, rdt); }
        else bc_send(c, r, tag, src, cnt, sdt);
    }
    return 0;
}
static int bx_allgatherv(bcomm *c, int tag, const void *sbuf, long scount, MPI_Datatype sdt, void *rbuf,
                         const int *rcounts, const int *displs, long rcount1, MPI_Datatype rdt) {
    int n = c->size, me = c->rank, e = 0;
    long ext = BEXT(bmpi_dt(rdt));
    char *mine = (char *)rbuf + (displs ? (long)displs[me] : (long)me * rcount1) * ext;
    long mycnt = rcounts ? rcounts[me] : rcount1;
    const void *src = sbuf == MPI_IN_PLACE ? mine : sbuf;
    long scnt = sbuf == MPI_IN_PLACE ? mycnt : scount;
    MPI_Datatype st = sbuf == MPI_IN_PLACE ? rdt : sdt;
    for (int k = 1; k < n; k++) bc_send(c, (me + k) % n, tag, src, scnt, st);
    if (sbuf != MPI_IN_PLACE) bmpi_copy(sbuf, scount, sdt, mine, mycnt, rdt);
    for (int k = 1; k < n; k++) {
        int r = (me - k + n) % n;
        e |= bc_recv(c, r, tag, (char *)rbuf + (displs ? (long)displs[r] : (long)r * rcount1) * ext,
                     rcounts ? rcounts[r] : rcount1, rdt);
    }
    return e;
}
/* alltoallw is the general case: byte displacements and a datatype per peer */
static int bx_alltoallw(bcomm *c, int tag, const void *sbuf, const int *scounts, const int *sdispls_b,
                        const MPI_Datatype *sdts, void *rbuf, const int *rcounts, const int *rdispls_b,
                        const MPI_Datatype *rdts) {
    int n = c->size, me = c->rank, e = 0;
    char *copy = NULL;
    if (sbuf == MPI_IN_PLACE) {          /* send from a copy of the receive buffer */
        long hi = 0;
        for (int r = 0; r < n; r++) {
            bdt *t = bmpi_dt(rdts[r]);
            long end = rdispls_b[r] + (long)rcounts[r] * BEXT(t) + t->tub;
            if (end > hi) hi = end;
        }
        copy = (char *)malloc(hi + 1);
        memcpy(copy, rbuf, hi);
        sbuf = copy; scounts = rcounts; sdispls_b = rdispls_b; sdts = rdts;
    }
    for (int k = 1; k < n; k++) {
        int r = (me + k) % n;
        bc_send(c, r, tag, (const char *)sbuf + sdispls_b[r], scounts[r], sdts[r]);
    }
    bmpi_copy((const char *)sbuf + sdispls_b[me], scounts[me], sdts[me], (char *)rbuf + rdispls_b[me], rcounts[me], rdts[me]);
    for (int k = 1; k < n; k++) {
        int r = (me - k + n) % n;
        e |= bc_recv(c, r, tag, (char *)rbuf + rdispls_b[r], rcounts[r], rdts[r]);
    }
    free(copy);
    return e;
}
static int bx_alltoallv(bcomm *c, int tag, const void *sbuf, const int *scounts, const int *sdispls, MPI_Datatype sdt,
                        void *rbuf, const int *rcounts, const int *rdispls, MPI_Datatype rdt) {
    int n = c->size;
    int *sb = (int *)malloc(sizeof(int) * n * 4), *rb = sb + n;
    MPI_Datatype *st = (MPI_Datatype *)(sb + 2 * n), *rt = (MPI_Datatype *)(sb + 3 * n);
    long se = sbuf == MPI_IN_PLACE ? 0 : BEXT(bmpi_dt(sdt)), re = BEXT(bmpi_dt(rdt));
    for (int r = 0; r < n; r++) {
        if (sbuf != MPI_IN_PLACE) sb[r] = (int)(sdispls[r] * se);
        rb[r] = (int)(rdispls[r] * re);
        st[r] = sdt; rt[r] = rdt;
    }
    int e = bx_alltoallw(c, tag, sbuf, scounts, sb, st, rbuf, rcounts, rb, rt);
    free(sb);
    return e;
}
static int bx_alltoall(bcomm *c, int tag, const void *sbuf, long scount, MPI_Datatype sdt, void *rbuf, long rcount,
                       MPI_Datatype rdt) {
    int n = c->size;
    int *v = (int *)malloc(sizeof(int) * n * 4);
    for (int r = 0; r < n; r++) {
        v[r] = (int)scount; v[n + r] = (int)(r * scount); v[2 * n + r] = (int)rcount; v[3 * n + r] = (int)(r * rcount);
    }
    if (sbuf == MPI_IN_PLACE) { for (int r = 0; r < n; r++) v[r] = (int)rcount, v[n + r] = (int)(r * rcount); sdt = rdt; }
    int e = bx_alltoallv(c, tag, sbuf, v, v + n, sdt, rbuf, v + 2 * n, v + 3 * n, rdt);
    free(v);
    return e;
}
static int bx_scan(bcomm *c, int tag, const void *sbuf, void *rbuf, long count, MPI_Datatype dt, MPI_Op op, int ex) {
    int me = c->rank, n = c->size, e = 0;
    bdt *t = bmpi_dt(dt);
    char *rawm, *mine = bmpi_layout_alloc(count, t, &rawm);
    bmpi_copy(sbuf == MPI_IN_PLACE ? rbuf : sbuf, count, dt, mine, count, dt);
    if (me > 0) {
        char *rawp, *prev = bmpi_layout_alloc(count, t, &rawp);
        e = bc_recv(c, me - 1, tag, prev, count, dt);     /* prefix of ranks 0..me-1 */
        if (ex) bmpi_copy(prev, count, dt, rbuf, count, dt);
        bmpi_apply_op(op, prev, mine, count, dt);         /* mine = prefix op mine */
        free(rawp);
    }
    if (!ex) bmpi_copy(mine, count, dt, rbuf, count, dt);
    if (me < n - 1) bc_send(c, me + 1, tag, mine, count, dt);
    free(rawm);
    return e;
}
static int bx_reduce_scatter(bcomm *c, int tag, const void *sbuf, void *rbuf, const int *rcounts, long rcount1,
                             MPI_Datatype dt, MPI_Op op) {
    int n = c->size;
    long total = 0;
    int *displs = (int *)malloc(sizeof(int) * n), *cnts = (int *)malloc(sizeof(int) * n);
    for (int r = 0; r < n; r++) { cnts[r] = rcounts ? rcounts[r] : (int)rcount1; displs[r] = (int)total; total += cnts[r]; }
    bdt *t = bmpi_dt(dt);
    char *raw = NULL, *full = c->rank == 0 ? bmpi_layout_alloc(total, t, &raw) : NULL;
    const void *src = sbuf;
    if (sbuf == MPI_IN_PLACE) src = rbuf;
    int e = bx_reduce(c, tag, src, full, total, dt, op, 0);
    if (!e) e = bx_scatterv(c, tag | 1, full, cnts, displs, 0, dt, rbuf, cnts[c->rank], dt, 0);
    free(raw); free(displs); free(cnts);
    return e;
}

/* ------------------------------------------------------------------ nonblocking collectives: a helper thread */
typedef struct bicoll {
    int kind, tag, root, ex;
    bcomm *c;
    const void *sbuf; void *rbuf;
    long scount, rcount;
    MPI_Datatype sdt, rdt;
    const int *scounts, *sdispls, *rcounts, *rdispls;
    const MPI_Datatype *sdts, *rdts;
    MPI_Op op;
    breq *req;
    const char *name;
} bicoll;
enum { IC_BARRIER, IC_BCAST, IC_REDUCE, IC_ALLREDUCE, IC_GATHER, IC_GATHERV, IC_SCATTER, IC_SCATTERV, IC_ALLGATHER,
       IC_ALLGATHERV, IC_ALLTOALL, IC_ALLTOALLV, IC_ALLTOALLW, IC_SCAN, IC_EXSCAN, IC_RSB, IC_RS, IC_NBR };
static int bmpi_neighbor_run(bicoll *a);
static int bmpi_icoll_run(bicoll *a) {
    bcomm *c = a->c;
    switch (a->kind) {
        case IC_BARRIER: return bx_barrier(c, a->tag);
        case IC_BCAST: return bx_bcast(c, a->tag, a->rbuf, a->rcount, a->rdt, a->root);
        case IC_REDUCE: return bx_reduce(c, a->tag, a->sbuf, a->rbuf, a->rcount, a->rdt, a->op, a->root);
        case IC_ALLREDUCE: return bx_allreduce(c, a->tag, a->sbuf, a->rbuf, a->rcount, a->rdt, a->op);
        case IC_GATHER: return bx_gatherv(c, a->tag, a->sbuf, a->scount, a->sdt, a->rbuf, NULL, NULL, a->rcount, a->rdt, a->root);
        case IC_GATHERV: return bx_gatherv(c, a->tag, a->sbuf, a->scount, a->sdt, a->rbuf, a->rcounts, a->rdispls, 0, a->rdt, a->root);
        case IC_SCATTER: return bx_scatterv(c, a->tag, a->sbuf, NULL, NULL, a->scount, a->sdt, a->rbuf, a->rcount, a->rdt, a->root);
        case IC_SCATTERV: return bx_scatterv(c, a->tag, a->sbuf, a->scounts, a->sdispls, 0, a->sdt, a->rbuf, a->rcount, a->rdt, a->root);
        case IC_ALLGATHER: return bx_allgatherv(c, a->tag, a->sbuf, a->scount, a->sdt, a->rbuf, NULL, NULL, a->rcount, a->rdt);
        case IC_ALLGATHERV: return bx_allgatherv(c, a->tag, a->sbuf, a->scount, a->sdt, a->rbuf, a->rcounts, a->rdispls, 0, a->rdt);
        case IC_ALLTOALL: return bx_alltoall(c, a->tag, a->sbuf, a->scount, a->sdt, a->rbuf, a->rcount, a->rdt);
        case IC_ALLTOALLV: return bx_alltoallv(c, a->tag, a->sbuf, a->scounts, a->sdispls, a->sdt, a->rbuf, a->rcounts, a->rdispls, a->rdt);
        case IC_ALLTOALLW: return bx_alltoallw(c, a->tag, a->sbuf, a->scounts, a->sdispls, a->sdts, a->rbuf, a->rcounts, a->rdispls, a->rdts);
        case IC_SCAN: return bx_scan(c, a->tag, a->sbuf, a->rbuf, a->rcount, a->rdt, a->op, 0);
        case IC_EXSCAN: return bx_scan(c, a->tag, a->sbuf, a->rbuf, a->rcount, a->rdt, a->op, 1);
        case IC_RSB: return bx_reduce_scatter(c, a->tag, a->sbuf, a->rbuf, NULL, a->rcount, a->rdt, a->op);
        case IC_RS: return bx_reduce_scatter(c, a->tag, a->sbuf, a->rbuf, a->rcounts, 0, a->rdt, a->op);
        case IC_NBR: return bmpi_neighbor_run(a);
    }
    return 0;
}
static void *bmpi_icoll_thread(void *p) {
    bicoll *a = (bicoll *)p;
    b_helper = 1;
    b_collname = a->name;
    BLOCK();
    int e = bmpi_icoll_run(a);
    a->req->err = e;
    a->req->complete = 1;
    bmpi_wake(bme);
    BUNLOCK();
    return NULL;
}
static void bmpi_icoll_cleanup(breq *r) {
    pthread_join(r->th, NULL);
    free(r->arg);
}
/* run a collective now (blocking) or in a helper thread (nonblocking) */
static int bmpi_coll(bicoll *a, MPI_Request *req) {
    a->tag = bmpi_coll_tag(a->c);
    if (!req) {
        const char *old = b_collname;
        b_collname = a->name;
        int e = bmpi_icoll_run(a);
        b_collname = old;
        return e;
    }
    breq *r = bmpi_req_new(RQ_GEN);
    r->active = 1;
    r->comm = MPI_COMM_WORLD;
    bicoll *h = (bicoll *)malloc(sizeof *h);
    *h = *a;
    h->req = r;
    r->arg = h;
    r->cleanup = bmpi_icoll_cleanup;
    pthread_create(&r->th, NULL, bmpi_icoll_thread, h);
    *req = r->handle;
    return 0;
}
#define BCOLL_BEGIN(NAME, comm)                                                \
    BINIT();                                                                    \
    BCOMM(c, comm);                                                             \
    BLOCK();                                                                    \
    bicoll a;                                                                   \
    memset(&a, 0, sizeof a);                                                    \
    a.c = c;                                                                    \
    a.name = NAME;
#define BCOLL_END(req, comm)                                                    \
    int e = bmpi_coll(&a, req);                                                 \
    BUNLOCK();                                                                  \
    if (e) BRAISE(comm, e, "message sizes do not match between the processes (check counts and datatypes)"); \
    return MPI_SUCCESS;
#define BROOT(root)                                                                                     \
    if (root < 0 || root >= c->size) {                                                                  \
        BUNLOCK();                                                                                      \
        BRAISE(comm, MPI_ERR_ROOT, "root = %d, but the communicator has %d processes", root, c->size); \
    }
#define BCHK(cnt, dt)                                                   \
    { int ce_ = bmpi_coll_check(c, a.name, cnt, dt); if (ce_) { BUNLOCK(); return ce_; } }

BF int MPI_Barrier(MPI_Comm comm) { BCOLL_BEGIN("MPI_Barrier", comm) a.kind = IC_BARRIER; BCOLL_END(NULL, comm) }
BF int MPI_Ibarrier(MPI_Comm comm, MPI_Request *req) { BCOLL_BEGIN("MPI_Ibarrier", comm) a.kind = IC_BARRIER; BCOLL_END(req, comm) }
#define BCAST_ARGS a.kind = IC_BCAST; a.rbuf = buf; a.rcount = count; a.rdt = dt; a.root = root; BROOT(root) BCHK(count, dt)
BF int MPI_Bcast(void *buf, int count, MPI_Datatype dt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Bcast", comm) BCAST_ARGS BCOLL_END(NULL, comm)
}
BF int MPI_Bcast_c(void *buf, MPI_Count count, MPI_Datatype dt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Bcast_c", comm) BCAST_ARGS BCOLL_END(NULL, comm)
}
BF int MPI_Ibcast(void *buf, int count, MPI_Datatype dt, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ibcast", comm) BCAST_ARGS BCOLL_END(req, comm)
}
#define RED_ARGS(K) a.kind = K; a.sbuf = sbuf; a.rbuf = rbuf; a.rcount = count; a.rdt = dt; a.op = op; \
    if (!btab_get(&b_ops, op)) { BUNLOCK(); BRAISE(comm, MPI_ERR_OP, "invalid operation handle %d", op); } BCHK(count, dt)
BF int MPI_Reduce(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Reduce", comm) RED_ARGS(IC_REDUCE) a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Reduce_c(const void *sbuf, void *rbuf, MPI_Count count, MPI_Datatype dt, MPI_Op op, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Reduce_c", comm) RED_ARGS(IC_REDUCE) a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Ireduce(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ireduce", comm) RED_ARGS(IC_REDUCE) a.root = root; BROOT(root) BCOLL_END(req, comm)
}
BF int MPI_Allreduce(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Allreduce", comm) RED_ARGS(IC_ALLREDUCE) BCOLL_END(NULL, comm)
}
BF int MPI_Allreduce_c(const void *sbuf, void *rbuf, MPI_Count count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Allreduce_c", comm) RED_ARGS(IC_ALLREDUCE) BCOLL_END(NULL, comm)
}
BF int MPI_Iallreduce(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iallreduce", comm) RED_ARGS(IC_ALLREDUCE) BCOLL_END(req, comm)
}
BF int MPI_Scan(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Scan", comm) RED_ARGS(IC_SCAN) BCOLL_END(NULL, comm)
}
BF int MPI_Iscan(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iscan", comm) RED_ARGS(IC_SCAN) BCOLL_END(req, comm)
}
BF int MPI_Exscan(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Exscan", comm) RED_ARGS(IC_EXSCAN) BCOLL_END(NULL, comm)
}
BF int MPI_Iexscan(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iexscan", comm) RED_ARGS(IC_EXSCAN) BCOLL_END(req, comm)
}
BF int MPI_Reduce_scatter_block(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Reduce_scatter_block", comm) RED_ARGS(IC_RSB) BCOLL_END(NULL, comm)
}
BF int MPI_Ireduce_scatter_block(const void *sbuf, void *rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ireduce_scatter_block", comm) RED_ARGS(IC_RSB) BCOLL_END(req, comm)
}
BF int MPI_Reduce_scatter(const void *sbuf, void *rbuf, const int *rcounts, MPI_Datatype dt, MPI_Op op, MPI_Comm comm) {
    int count = 0;
    BCOLL_BEGIN("MPI_Reduce_scatter", comm) RED_ARGS(IC_RS) a.rcounts = rcounts; BCOLL_END(NULL, comm)
}
BF int MPI_Ireduce_scatter(const void *sbuf, void *rbuf, const int *rcounts, MPI_Datatype dt, MPI_Op op, MPI_Comm comm, MPI_Request *req) {
    int count = 0;
    BCOLL_BEGIN("MPI_Ireduce_scatter", comm) RED_ARGS(IC_RS) a.rcounts = rcounts; BCOLL_END(req, comm)
}
#define G_ARGS(K) a.kind = K; a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rdt = rdt; \
    if (sbuf != MPI_IN_PLACE) BCHK(scount, sdt)
BF int MPI_Gather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Gather", comm) G_ARGS(IC_GATHER) a.rcount = rcount; a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Igather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Igather", comm) G_ARGS(IC_GATHER) a.rcount = rcount; a.root = root; BROOT(root) BCOLL_END(req, comm)
}
BF int MPI_Gatherv(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, const int *rcounts, const int *displs,
                   MPI_Datatype rdt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Gatherv", comm) G_ARGS(IC_GATHERV) a.rcounts = rcounts; a.rdispls = displs; a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Igatherv(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, const int *rcounts, const int *displs,
                    MPI_Datatype rdt, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Igatherv", comm) G_ARGS(IC_GATHERV) a.rcounts = rcounts; a.rdispls = displs; a.root = root; BROOT(root) BCOLL_END(req, comm)
}
#define S_ARGS(K) a.kind = K; a.sbuf = sbuf; a.sdt = sdt; a.rbuf = rbuf; a.rcount = rcount; a.rdt = rdt; \
    if (rbuf != MPI_IN_PLACE) BCHK(rcount, rdt)
BF int MPI_Scatter(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Scatter", comm) S_ARGS(IC_SCATTER) a.scount = scount; a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Iscatter(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iscatter", comm) S_ARGS(IC_SCATTER) a.scount = scount; a.root = root; BROOT(root) BCOLL_END(req, comm)
}
BF int MPI_Scatterv(const void *sbuf, const int *scounts, const int *displs, MPI_Datatype sdt, void *rbuf, int rcount,
                    MPI_Datatype rdt, int root, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Scatterv", comm) S_ARGS(IC_SCATTERV) a.scounts = scounts; a.sdispls = displs; a.root = root; BROOT(root) BCOLL_END(NULL, comm)
}
BF int MPI_Iscatterv(const void *sbuf, const int *scounts, const int *displs, MPI_Datatype sdt, void *rbuf, int rcount,
                     MPI_Datatype rdt, int root, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iscatterv", comm) S_ARGS(IC_SCATTERV) a.scounts = scounts; a.sdispls = displs; a.root = root; BROOT(root) BCOLL_END(req, comm)
}
BF int MPI_Allgather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Allgather", comm) G_ARGS(IC_ALLGATHER) a.rcount = rcount; BCOLL_END(NULL, comm)
}
BF int MPI_Iallgather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iallgather", comm) G_ARGS(IC_ALLGATHER) a.rcount = rcount; BCOLL_END(req, comm)
}
BF int MPI_Allgatherv(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, const int *rcounts, const int *displs,
                      MPI_Datatype rdt, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Allgatherv", comm) G_ARGS(IC_ALLGATHERV) a.rcounts = rcounts; a.rdispls = displs; BCOLL_END(NULL, comm)
}
BF int MPI_Iallgatherv(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, const int *rcounts, const int *displs,
                       MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Iallgatherv", comm) G_ARGS(IC_ALLGATHERV) a.rcounts = rcounts; a.rdispls = displs; BCOLL_END(req, comm)
}
BF int MPI_Alltoall(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Alltoall", comm) G_ARGS(IC_ALLTOALL) a.rcount = rcount; BCOLL_END(NULL, comm)
}
BF int MPI_Ialltoall(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ialltoall", comm) G_ARGS(IC_ALLTOALL) a.rcount = rcount; BCOLL_END(req, comm)
}
#define A2AV_ARGS(K) a.kind = K; a.sbuf = sbuf; a.scounts = scounts; a.sdispls = sdispls; a.rbuf = rbuf; \
    a.rcounts = rcounts; a.rdispls = rdispls;
BF int MPI_Alltoallv(const void *sbuf, const int *scounts, const int *sdispls, MPI_Datatype sdt, void *rbuf,
                     const int *rcounts, const int *rdispls, MPI_Datatype rdt, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Alltoallv", comm) A2AV_ARGS(IC_ALLTOALLV) a.sdt = sdt; a.rdt = rdt; BCOLL_END(NULL, comm)
}
BF int MPI_Ialltoallv(const void *sbuf, const int *scounts, const int *sdispls, MPI_Datatype sdt, void *rbuf,
                      const int *rcounts, const int *rdispls, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ialltoallv", comm) A2AV_ARGS(IC_ALLTOALLV) a.sdt = sdt; a.rdt = rdt; BCOLL_END(req, comm)
}
BF int MPI_Alltoallw(const void *sbuf, const int *scounts, const int *sdispls, const MPI_Datatype *sdts, void *rbuf,
                     const int *rcounts, const int *rdispls, const MPI_Datatype *rdts, MPI_Comm comm) {
    BCOLL_BEGIN("MPI_Alltoallw", comm) A2AV_ARGS(IC_ALLTOALLW) a.sdts = sdts; a.rdts = rdts; BCOLL_END(NULL, comm)
}
BF int MPI_Ialltoallw(const void *sbuf, const int *scounts, const int *sdispls, const MPI_Datatype *sdts, void *rbuf,
                      const int *rcounts, const int *rdispls, const MPI_Datatype *rdts, MPI_Comm comm, MPI_Request *req) {
    BCOLL_BEGIN("MPI_Ialltoallw", comm) A2AV_ARGS(IC_ALLTOALLW) a.sdts = sdts; a.rdts = rdts; BCOLL_END(req, comm)
}

/* ------------------------------------------------------------------ groups */
static bgroup *bmpi_g(MPI_Group g) { return (bgroup *)btab_get(&b_groups, g); }
static MPI_Group bmpi_group_new(int n, const int *w) {
    bgroup *g = (bgroup *)calloc(1, sizeof(bgroup));
    g->size = n;
    g->w = (int *)malloc(sizeof(int) * (n ? n : 1));
    if (n) memcpy(g->w, w, sizeof(int) * n);
    return btab_add(&b_groups, g);
}
static int bmpi_group_rank_of(bgroup *g, int world) {
    for (int i = 0; i < g->size; i++) if (g->w[i] == world) return i;
    return MPI_UNDEFINED;
}
BF int MPI_Comm_group(MPI_Comm comm, MPI_Group *g) {
    *g = MPI_GROUP_NULL;
    BINIT();
    BCOMM(c, comm);
    *g = bmpi_group_new(c->size, c->w);
    return MPI_SUCCESS;
}
BF int MPI_Comm_remote_group(MPI_Comm comm, MPI_Group *g) {
    *g = MPI_GROUP_NULL;
    BCOMM(c, comm);
    *g = bmpi_group_new(c->rsize, c->rw);
    return MPI_SUCCESS;
}
BF int MPI_Group_size(MPI_Group g, int *size) { *size = 0;
    bgroup *x = bmpi_g(g);
    if (!x) BRAISE(MPI_COMM_WORLD, MPI_ERR_GROUP, "invalid group");
    *size = x->size;
    return MPI_SUCCESS;
}
BF int MPI_Group_rank(MPI_Group g, int *rank) { *rank = 0;
    bgroup *x = bmpi_g(g);
    if (!x) BRAISE(MPI_COMM_WORLD, MPI_ERR_GROUP, "invalid group");
    *rank = bmpi_group_rank_of(x, bme);
    return MPI_SUCCESS;
}
BF int MPI_Group_free(MPI_Group *g) {
    if (*g > MPI_GROUP_EMPTY) {
        bgroup *x = bmpi_g(*g);
        if (x) { free(x->w); free(x); btab_set(&b_groups, *g, NULL); }
    }
    *g = MPI_GROUP_NULL;
    return MPI_SUCCESS;
}
BF int MPI_Group_translate_ranks(MPI_Group g1, int n, const int *r1, MPI_Group g2, int *r2) {
    bgroup *a = bmpi_g(g1), *b = bmpi_g(g2);
    for (int i = 0; i < n; i++)
        r2[i] = r1[i] == MPI_PROC_NULL ? MPI_PROC_NULL : bmpi_group_rank_of(b, a->w[r1[i]]);
    return MPI_SUCCESS;
}
BF int MPI_Group_compare(MPI_Group g1, MPI_Group g2, int *res) { *res = 0;
    bgroup *a = bmpi_g(g1), *b = bmpi_g(g2);
    if (a->size != b->size) { *res = MPI_UNEQUAL; return 0; }
    int same = 1, sim = 1;
    for (int i = 0; i < a->size; i++) {
        if (a->w[i] != b->w[i]) same = 0;
        if (bmpi_group_rank_of(b, a->w[i]) == MPI_UNDEFINED) sim = 0;
    }
    *res = same ? MPI_IDENT : sim ? MPI_SIMILAR : MPI_UNEQUAL;
    return MPI_SUCCESS;
}
BF int MPI_Group_incl(MPI_Group g, int n, const int *ranks, MPI_Group *out) {
    *out = MPI_GROUP_NULL;
    bgroup *a = bmpi_g(g);
    int *w = (int *)malloc(sizeof(int) * (n ? n : 1));
    for (int i = 0; i < n; i++) {
        if (ranks[i] < 0 || ranks[i] >= a->size) { free(w); BRAISE(MPI_COMM_WORLD, MPI_ERR_RANK, "rank %d is not in the group", ranks[i]); }
        w[i] = a->w[ranks[i]];
    }
    *out = n ? bmpi_group_new(n, w) : MPI_GROUP_EMPTY;
    free(w);
    return MPI_SUCCESS;
}
BF int MPI_Group_excl(MPI_Group g, int n, const int *ranks, MPI_Group *out) {
    *out = MPI_GROUP_NULL;
    bgroup *a = bmpi_g(g);
    int *w = (int *)malloc(sizeof(int) * (a->size + 1)), k = 0;
    for (int i = 0; i < a->size; i++) {
        int skip = 0;
        for (int j = 0; j < n; j++) if (ranks[j] == i) skip = 1;
        if (!skip) w[k++] = a->w[i];
    }
    *out = k ? bmpi_group_new(k, w) : MPI_GROUP_EMPTY;
    free(w);
    return MPI_SUCCESS;
}
BF int MPI_Group_range_incl(MPI_Group g, int n, int ranges[][3], MPI_Group *out) {
    *out = MPI_GROUP_NULL;
    bgroup *a = bmpi_g(g);
    int *w = (int *)malloc(sizeof(int) * (a->size * 4 + 1)), k = 0;
    for (int j = 0; j < n; j++) {
        int f = ranges[j][0], l = ranges[j][1], s = ranges[j][2];
        for (int r = f; s > 0 ? r <= l : r >= l; r += s) w[k++] = a->w[r];
    }
    *out = k ? bmpi_group_new(k, w) : MPI_GROUP_EMPTY;
    free(w);
    return MPI_SUCCESS;
}
BF int MPI_Group_range_excl(MPI_Group g, int n, int ranges[][3], MPI_Group *out) {
    *out = MPI_GROUP_NULL;
    bgroup *a = bmpi_g(g);
    int *ex = (int *)calloc(a->size + 1, sizeof(int)), *v = (int *)malloc(sizeof(int) * (a->size + 1)), k = 0;
    for (int j = 0; j < n; j++) {
        int f = ranges[j][0], l = ranges[j][1], s = ranges[j][2];
        for (int r = f; s > 0 ? r <= l : r >= l; r += s) ex[r] = 1;
    }
    for (int i = 0; i < a->size; i++) if (!ex[i]) v[k++] = i;
    int e = MPI_Group_incl(g, k, v, out);
    free(ex); free(v);
    return e;
}
static int bmpi_group_setop(MPI_Group g1, MPI_Group g2, int kind, MPI_Group *out) {
    bgroup *a = bmpi_g(g1), *b = bmpi_g(g2);
    int *w = (int *)malloc(sizeof(int) * (a->size + b->size + 1)), k = 0;
    if (kind == 0) {                       /* union: a, then members of b not in a */
        for (int i = 0; i < a->size; i++) w[k++] = a->w[i];
        for (int i = 0; i < b->size; i++) if (bmpi_group_rank_of(a, b->w[i]) == MPI_UNDEFINED) w[k++] = b->w[i];
    } else
        for (int i = 0; i < a->size; i++) {
            int inb = bmpi_group_rank_of(b, a->w[i]) != MPI_UNDEFINED;
            if ((kind == 1) == inb) w[k++] = a->w[i];
        }
    *out = k ? bmpi_group_new(k, w) : MPI_GROUP_EMPTY;
    free(w);
    return MPI_SUCCESS;
}
BF int MPI_Group_union(MPI_Group a, MPI_Group b, MPI_Group *o) {
    *o = MPI_GROUP_NULL; return bmpi_group_setop(a, b, 0, o); }
BF int MPI_Group_intersection(MPI_Group a, MPI_Group b, MPI_Group *o) {
    *o = MPI_GROUP_NULL; return bmpi_group_setop(a, b, 1, o); }
BF int MPI_Group_difference(MPI_Group a, MPI_Group b, MPI_Group *o) {
    *o = MPI_GROUP_NULL; return bmpi_group_setop(a, b, 2, o); }

/* ------------------------------------------------------------------ communicator management */
static int bmpi_new_cids(bcomm *c, int n) {      /* collective over c: a block of n fresh context ids */
    int base = 0;
    if (c->rank == 0) { base = (int)bS->next_cid; bS->next_cid += n; }
    bx_bcast(c, bmpi_coll_tag(c), &base, 1, MPI_INT, 0);
    return base;
}
static void bmpi_copy_attrs(MPI_Comm old, bcomm *from, MPI_Comm nc, bcomm *to) {
    for (battr *a = from->attrs; a; a = a->next) {
        bkeyval *k = &b_keyvals[a->key];
        if (!k->copy) continue;
        void *val = a->val;
        int flag = 1;
        if (k->copy != MPI_COMM_DUP_FN) k->copy(old, a->key, k->extra, a->val, &val, &flag);
        if (flag) {
            battr *x = (battr *)malloc(sizeof(battr));
            x->key = a->key; x->val = val; x->next = to->attrs; to->attrs = x;
        }
    }
}
static void bmpi_copy_topo(bcomm *to, bcomm *from) {
    to->topo = from->topo; to->ndims = from->ndims;
    if (from->ndims) {
        to->dims = (int *)malloc(sizeof(int) * from->ndims); memcpy(to->dims, from->dims, sizeof(int) * from->ndims);
        to->periods = (int *)malloc(sizeof(int) * from->ndims); memcpy(to->periods, from->periods, sizeof(int) * from->ndims);
    }
    to->gn = from->gn;
    if (from->gn) {
        to->gindex = (int *)malloc(sizeof(int) * from->gn); memcpy(to->gindex, from->gindex, sizeof(int) * from->gn);
        int ne = from->gindex[from->gn - 1];
        to->gedges = (int *)malloc(sizeof(int) * (ne + 1)); memcpy(to->gedges, from->gedges, sizeof(int) * ne);
    }
    to->indeg = from->indeg; to->outdeg = from->outdeg; to->weighted = from->weighted;
    to->srcs = (int *)malloc(sizeof(int) * (from->indeg + 1)); memcpy(to->srcs, from->srcs ? from->srcs : to->srcs, sizeof(int) * from->indeg);
    to->dsts = (int *)malloc(sizeof(int) * (from->outdeg + 1)); memcpy(to->dsts, from->dsts ? from->dsts : to->dsts, sizeof(int) * from->outdeg);
}
BF int MPI_Comm_dup(MPI_Comm comm, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, comm);
    BLOCK();
    b_collname = "MPI_Comm_dup";
    int cid = bmpi_new_cids(c, 1);
    bcomm *x = bmpi_comm_alloc(cid, c->size, c->w);
    x->eh = c->eh;
    if (c->inter) { x->inter = 1; x->rsize = c->rsize; x->rw = (int *)malloc(sizeof(int) * c->rsize); memcpy(x->rw, c->rw, sizeof(int) * c->rsize); }
    bmpi_copy_topo(x, c);
    *out = btab_add(&b_comms, x);
    bmpi_copy_attrs(comm, c, *out, x);
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Comm_dup_with_info(MPI_Comm comm, MPI_Info info, MPI_Comm *out) {
    *out = MPI_COMM_NULL; return MPI_Comm_dup(comm, out); }
BF int MPI_Comm_idup(MPI_Comm comm, MPI_Comm *out, MPI_Request *req) {
    *out = MPI_COMM_NULL;
    int e = MPI_Comm_dup(comm, out);
    BLOCK();
    breq *r = bmpi_req_new(RQ_GEN);
    r->active = r->complete = 1;
    *req = r->handle;
    BUNLOCK();
    return e;
}
BF int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, comm);
    BLOCK();
    b_collname = "MPI_Comm_split";
    int n = c->size;
    int mine[2] = {color, key}, *all = (int *)malloc(sizeof(int) * 2 * n);
    bx_allgatherv(c, bmpi_coll_tag(c), mine, 2, MPI_INT, all, NULL, NULL, 2, MPI_INT);
    int base = bmpi_new_cids(c, n);
    *out = MPI_COMM_NULL;
    if (color != MPI_UNDEFINED) {
        int idx = 0;                                  /* index of my colour among the distinct colours */
        for (int r = 0; r < n; r++) {
            int cl = all[2 * r], first = 1;
            if (cl == MPI_UNDEFINED || cl >= color) continue;
            for (int q = 0; q < r; q++) if (all[2 * q] == cl) first = 0;
            idx += first;
        }
        int *m = (int *)malloc(sizeof(int) * n), k = 0;
        for (int r = 0; r < n; r++) if (all[2 * r] == color) m[k++] = r;
        for (int i = 1; i < k; i++)                   /* stable sort by key, then by old rank */
            for (int j = i; j > 0 && all[2 * m[j - 1] + 1] > all[2 * m[j] + 1]; j--) { int t = m[j]; m[j] = m[j - 1]; m[j - 1] = t; }
        int *w = (int *)malloc(sizeof(int) * k);
        for (int i = 0; i < k; i++) w[i] = c->w[m[i]];
        bcomm *x = bmpi_comm_alloc(base + idx, k, w);
        x->eh = c->eh;
        *out = btab_add(&b_comms, x);
        free(m); free(w);
    }
    free(all);
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Comm_split_type(MPI_Comm comm, int type, int key, MPI_Info info, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    return MPI_Comm_split(comm, type == MPI_UNDEFINED ? MPI_UNDEFINED : 0, key, out);
}
BF int MPI_Comm_create(MPI_Comm comm, MPI_Group group, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, comm);
    bgroup *g = bmpi_g(group);
    BLOCK();
    int cid = bmpi_new_cids(c, 1);
    *out = MPI_COMM_NULL;
    if (g && bmpi_group_rank_of(g, bme) != MPI_UNDEFINED) {
        bcomm *x = bmpi_comm_alloc(cid, g->size, g->w);
        x->eh = c->eh;
        *out = btab_add(&b_comms, x);
    }
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Comm_create_group(MPI_Comm comm, MPI_Group group, int tag, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, comm);
    bgroup *g = bmpi_g(group);
    *out = MPI_COMM_NULL;
    int me = bmpi_group_rank_of(g, bme);
    if (me == MPI_UNDEFINED) return MPI_SUCCESS;
    BLOCK();
    int cid, t = 0x30000000 | (tag & 0x0fffffff);
    if (me == 0) {
        cid = (int)bS->next_cid++;
        for (int i = 1; i < g->size; i++) bmpi_post_send(g->w[i], 2 * c->cid + 1, c->rank, t, &cid, 1, bmpi_dt(MPI_INT), 0);
    } else {
        int leader = 0;
        for (int i = 0; i < c->size; i++) if (c->w[i] == g->w[0]) leader = i;
        bc_recv(c, leader, t, &cid, 1, MPI_INT);
    }
    bcomm *x = bmpi_comm_alloc(cid, g->size, g->w);
    x->eh = c->eh;
    *out = btab_add(&b_comms, x);
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Comm_free(MPI_Comm *comm) {
    if (*comm == MPI_COMM_WORLD || *comm == MPI_COMM_SELF)
        BRAISE(*comm, MPI_ERR_COMM, "MPI_COMM_WORLD and MPI_COMM_SELF cannot be freed");
    bcomm *c = bmpi_c(*comm);
    if (!c) BRAISE(MPI_COMM_WORLD, MPI_ERR_COMM, "invalid communicator");
    for (battr *a = c->attrs; a;) {
        bkeyval *k = &b_keyvals[a->key];
        if (k->del) k->del(*comm, a->key, a->val, k->extra);
        battr *n = a->next; free(a); a = n;
    }
    free(c->w); free(c->rw); free(c->dims); free(c->periods); free(c->gindex); free(c->gedges); free(c->srcs); free(c->dsts);
    free(c);
    btab_set(&b_comms, *comm, NULL);
    *comm = MPI_COMM_NULL;
    return MPI_SUCCESS;
}
BF int MPI_Comm_disconnect(MPI_Comm *comm) { MPI_Barrier(*comm); return MPI_Comm_free(comm); }
BF int MPI_Comm_compare(MPI_Comm a, MPI_Comm b, int *res) { *res = 0;
    bcomm *x = bmpi_c(a), *y = bmpi_c(b);
    if (a == b) { *res = MPI_IDENT; return 0; }
    MPI_Group ga, gb;
    MPI_Comm_group(a, &ga); MPI_Comm_group(b, &gb);
    MPI_Group_compare(ga, gb, res);
    if (*res == MPI_IDENT) *res = MPI_CONGRUENT;
    MPI_Group_free(&ga); MPI_Group_free(&gb);
    (void)x; (void)y;
    return MPI_SUCCESS;
}
BF int MPI_Comm_set_name(MPI_Comm comm, const char *name) {
    BCOMM(c, comm);
    snprintf(c->name, sizeof c->name, "%s", name);
    return MPI_SUCCESS;
}
BF int MPI_Comm_get_name(MPI_Comm comm, char *name, int *len) {
    BCOMM(c, comm);
    snprintf(name, MPI_MAX_OBJECT_NAME, "%s", c->name);
    *len = (int)strlen(name);
    return MPI_SUCCESS;
}
BF int MPI_Comm_set_info(MPI_Comm comm, MPI_Info info) { return MPI_SUCCESS; }
BF int MPI_Comm_get_info(MPI_Comm comm, MPI_Info *info);
BF int MPI_Comm_spawn(const char *cmd, char *argv[], int maxprocs, MPI_Info info, int root, MPI_Comm comm,
                      MPI_Comm *inter, int *errcodes) {
    *inter = MPI_COMM_NULL;
    BRAISE(comm, MPI_ERR_SPAWN, "dynamic process creation needs a real MPI launcher");
}
BF int MPI_Comm_get_parent(MPI_Comm *parent) {
    *parent = MPI_COMM_NULL; *parent = MPI_COMM_NULL; return MPI_SUCCESS; }

/* intercommunicators */
BF int MPI_Intercomm_create(MPI_Comm local, int lleader, MPI_Comm peer, int rleader, int tag, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(lc, local);
    BLOCK();
    b_collname = "MPI_Intercomm_create";
    int info[2] = {0, 0};                         /* remote size, cid */
    int *rw = NULL;
    if (lc->rank == lleader) {
        bcomm *pc = bmpi_c(peer);
        int t = 0x31000000 | (tag & 0xffffff);
        bmpi_post_send(pc->w[rleader], 2 * pc->cid + 1, pc->rank, t, &lc->size, 1, bmpi_dt(MPI_INT), 0);
        bmpi_post_send(pc->w[rleader], 2 * pc->cid + 1, pc->rank, t + 1, lc->w, lc->size, bmpi_dt(MPI_INT), 0);
        bc_recv(pc, rleader, t, &info[0], 1, MPI_INT);
        rw = (int *)malloc(sizeof(int) * info[0]);
        bc_recv(pc, rleader, t + 1, rw, info[0], MPI_INT);
        if (bme < pc->w[rleader]) {               /* the leader with the lower world rank chooses the context id */
            info[1] = (int)bS->next_cid++;
            bmpi_post_send(pc->w[rleader], 2 * pc->cid + 1, pc->rank, t + 2, &info[1], 1, bmpi_dt(MPI_INT), 0);
        } else bc_recv(pc, rleader, t + 2, &info[1], 1, MPI_INT);
    }
    bx_bcast(lc, bmpi_coll_tag(lc), info, 2, MPI_INT, lleader);
    if (!rw) rw = (int *)malloc(sizeof(int) * info[0]);
    bx_bcast(lc, bmpi_coll_tag(lc), rw, info[0], MPI_INT, lleader);
    bcomm *x = bmpi_comm_alloc(info[1], lc->size, lc->w);
    x->inter = 1; x->rsize = info[0]; x->rw = rw;
    *out = btab_add(&b_comms, x);
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Intercomm_merge(MPI_Comm inter, int high, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, inter);
    BLOCK();
    /* local leaders exchange their "high" flags; the low group comes first */
    int lh[2] = {high, 0}, rh[2] = {0, 0};
    bcomm loc = *c;
    loc.inter = 0;
    if (c->rank == 0) {
        bmpi_post_send(c->rw[0], 2 * c->cid + 1, 0, 0x32000000, lh, 1, bmpi_dt(MPI_INT), 0);
        breq *r = bmpi_req_new(RQ_RECV);
        r->buf = rh; r->count = 1; r->dt = MPI_INT; r->peer = 0; r->tag = 0x32000000; r->ctx = 2 * c->cid + 1; r->active = 1;
        bmpi_post_recv(r);
        bmpi_wait(bmpi_pred_req, r, "MPI_Intercomm_merge: waiting for the other group's leader");
        bmpi_req_free(r);
        int cid = 0;
        if (bme < c->rw[0]) { cid = (int)bS->next_cid++; bmpi_post_send(c->rw[0], 2 * c->cid + 1, 0, 0x32000001, &cid, 1, bmpi_dt(MPI_INT), 0); }
        else {
            breq *q = bmpi_req_new(RQ_RECV);
            q->buf = &cid; q->count = 1; q->dt = MPI_INT; q->peer = 0; q->tag = 0x32000001; q->ctx = 2 * c->cid + 1; q->active = 1;
            bmpi_post_recv(q);
            bmpi_wait(bmpi_pred_req, q, "MPI_Intercomm_merge");
            bmpi_req_free(q);
        }
        lh[1] = cid; rh[1] = cid;
        lh[0] = high; lh[1] = cid;
        int pack3[3] = {high, rh[0], cid};
        bx_bcast(&loc, (loc.collseq++ & 0xFFFFF) << 8, pack3, 3, MPI_INT, 0);
        rh[0] = pack3[1]; lh[1] = cid;
    } else {
        int pack3[3];
        bx_bcast(&loc, (loc.collseq++ & 0xFFFFF) << 8, pack3, 3, MPI_INT, 0);
        lh[0] = pack3[0]; rh[0] = pack3[1]; lh[1] = pack3[2];
    }
    c->collseq = loc.collseq;
    int lowfirst = !lh[0] && rh[0] ? 1 : (lh[0] && !rh[0] ? 0 : (c->w[0] < c->rw[0]));
    int n = c->size + c->rsize, *w = (int *)malloc(sizeof(int) * n), k = 0;
    if (lowfirst) { for (int i = 0; i < c->size; i++) w[k++] = c->w[i]; for (int i = 0; i < c->rsize; i++) w[k++] = c->rw[i]; }
    else { for (int i = 0; i < c->rsize; i++) w[k++] = c->rw[i]; for (int i = 0; i < c->size; i++) w[k++] = c->w[i]; }
    bcomm *x = bmpi_comm_alloc(lh[1], n, w);
    *out = btab_add(&b_comms, x);
    free(w);
    BUNLOCK();
    return MPI_SUCCESS;
}

/* ------------------------------------------------------------------ process topologies */
BF int MPI_Dims_create(int nnodes, int ndims, int *dims) {
    int fixed = 1, free_ = 0;
    for (int i = 0; i < ndims; i++) { if (dims[i] > 0) fixed *= dims[i]; else if (dims[i] == 0) free_++; else BRAISE(MPI_COMM_WORLD, MPI_ERR_DIMS, "negative dimension"); }
    if (nnodes % fixed) BRAISE(MPI_COMM_WORLD, MPI_ERR_DIMS, "%d is not divisible by the product of the fixed dimensions", nnodes);
    if (!free_) return MPI_SUCCESS;
    int rem = nnodes / fixed, *f = (int *)calloc(free_, sizeof(int));
    for (int i = 0; i < free_; i++) f[i] = 1;
    /* distribute prime factors, largest first, to the currently smallest dimension */
    int primes[64], np_ = 0, x = rem;
    for (int p = 2; p * p <= x; p++) while (x % p == 0) { primes[np_++] = p; x /= p; }
    if (x > 1) primes[np_++] = x;
    for (int i = np_ - 1; i >= 0; i--) {
        int k = 0;
        for (int j = 1; j < free_; j++) if (f[j] < f[k]) k = j;
        f[k] *= primes[i];
    }
    for (int i = 0; i < free_; i++)            /* non-increasing order */
        for (int j = i + 1; j < free_; j++) if (f[j] > f[i]) { int t = f[i]; f[i] = f[j]; f[j] = t; }
    for (int i = 0, k = 0; i < ndims; i++) if (dims[i] == 0) dims[i] = f[k++];
    free(f);
    return MPI_SUCCESS;
}
static void bmpi_cart_coords(bcomm *c, int rank, int *coords) {
    for (int i = c->ndims - 1; i >= 0; i--) { coords[i] = rank % c->dims[i]; rank /= c->dims[i]; }
}
static int bmpi_cart_rank(bcomm *c, const int *coords) {
    int r = 0;
    for (int i = 0; i < c->ndims; i++) {
        int x = coords[i];
        if (c->periods[i]) x = ((x % c->dims[i]) + c->dims[i]) % c->dims[i];
        else if (x < 0 || x >= c->dims[i]) return MPI_PROC_NULL;
        r = r * c->dims[i] + x;
    }
    return r;
}
static void bmpi_cart_neighbors(bcomm *c) {
    c->indeg = c->outdeg = 2 * c->ndims;
    c->srcs = (int *)malloc(sizeof(int) * (2 * c->ndims + 1));
    c->dsts = (int *)malloc(sizeof(int) * (2 * c->ndims + 1));
    int *co = (int *)malloc(sizeof(int) * (c->ndims + 1));
    for (int d = 0; d < c->ndims; d++) {
        bmpi_cart_coords(c, c->rank, co);
        co[d] -= 1; c->srcs[2 * d] = c->dsts[2 * d] = bmpi_cart_rank(c, co);
        co[d] += 2; c->srcs[2 * d + 1] = c->dsts[2 * d + 1] = bmpi_cart_rank(c, co);
    }
    free(co);
}
BF int MPI_Cart_create(MPI_Comm comm, int ndims, const int *dims, const int *periods, int reorder, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BINIT();
    BCOMM(c, comm);
    int total = 1;
    for (int i = 0; i < ndims; i++) total *= dims[i];
    if (total > c->size) BRAISE(comm, MPI_ERR_DIMS, "the grid needs %d processes but the communicator has %d", total, c->size);
    MPI_Comm_split(comm, c->rank < total ? 0 : MPI_UNDEFINED, c->rank, out);
    if (*out == MPI_COMM_NULL) return MPI_SUCCESS;
    bcomm *x = bmpi_c(*out);
    x->topo = MPI_CART; x->ndims = ndims;
    x->dims = (int *)malloc(sizeof(int) * (ndims + 1)); x->periods = (int *)malloc(sizeof(int) * (ndims + 1));
    for (int i = 0; i < ndims; i++) { x->dims[i] = dims[i]; x->periods[i] = periods[i] != 0; }
    bmpi_cart_neighbors(x);
    return MPI_SUCCESS;
}
#define BCART(c, comm) BCOMM(c, comm); if (c->topo != MPI_CART) BRAISE(comm, MPI_ERR_TOPOLOGY, "the communicator has no Cartesian topology")
BF int MPI_Cartdim_get(MPI_Comm comm, int *ndims) { *ndims = 0; BCART(c, comm); *ndims = c->ndims; return 0; }
BF int MPI_Cart_get(MPI_Comm comm, int maxdims, int *dims, int *periods, int *coords) {
    BCART(c, comm);
    for (int i = 0; i < c->ndims && i < maxdims; i++) { dims[i] = c->dims[i]; periods[i] = c->periods[i]; }
    int *co = (int *)malloc(sizeof(int) * (c->ndims + 1));
    bmpi_cart_coords(c, c->rank, co);
    for (int i = 0; i < c->ndims && i < maxdims; i++) coords[i] = co[i];
    free(co);
    return 0;
}
BF int MPI_Cart_coords(MPI_Comm comm, int rank, int maxdims, int *coords) {
    BCART(c, comm);
    if (rank < 0 || rank >= c->size) BRAISE(comm, MPI_ERR_RANK, "rank %d is not in the grid", rank);
    bmpi_cart_coords(c, rank, coords);
    return 0;
}
BF int MPI_Cart_rank(MPI_Comm comm, const int *coords, int *rank) { *rank = 0;
    BCART(c, comm);
    *rank = bmpi_cart_rank(c, coords);
    if (*rank == MPI_PROC_NULL) BRAISE(comm, MPI_ERR_ARG, "coordinates outside a non-periodic dimension");
    return 0;
}
BF int MPI_Cart_shift(MPI_Comm comm, int dir, int disp, int *src, int *dst) {
    BCART(c, comm);
    if (dir < 0 || dir >= c->ndims) BRAISE(comm, MPI_ERR_DIMS, "direction %d, but the grid has %d dimensions", dir, c->ndims);
    int *co = (int *)malloc(sizeof(int) * (c->ndims + 1));
    bmpi_cart_coords(c, c->rank, co);
    co[dir] += disp; *dst = bmpi_cart_rank(c, co);
    co[dir] -= 2 * disp; *src = bmpi_cart_rank(c, co);
    free(co);
    return 0;
}
BF int MPI_Cart_sub(MPI_Comm comm, const int *remain, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BCART(c, comm);
    int *co = (int *)malloc(sizeof(int) * (c->ndims + 1)), color = 0, key = 0, nd = 0;
    bmpi_cart_coords(c, c->rank, co);
    for (int i = 0; i < c->ndims; i++) {
        if (remain[i]) { key = key * c->dims[i] + co[i]; nd++; }
        else color = color * c->dims[i] + co[i];
    }
    MPI_Comm_split(comm, color, key, out);
    bcomm *x = bmpi_c(*out);
    x->topo = MPI_CART; x->ndims = nd;
    x->dims = (int *)malloc(sizeof(int) * (nd + 1)); x->periods = (int *)malloc(sizeof(int) * (nd + 1));
    for (int i = 0, k = 0; i < c->ndims; i++) if (remain[i]) { x->dims[k] = c->dims[i]; x->periods[k++] = c->periods[i]; }
    bmpi_cart_neighbors(x);
    free(co);
    return 0;
}
BF int MPI_Cart_map(MPI_Comm comm, int ndims, const int *dims, const int *periods, int *newrank) {
    BCOMM(c, comm);
    int total = 1;
    for (int i = 0; i < ndims; i++) total *= dims[i];
    *newrank = c->rank < total ? c->rank : MPI_UNDEFINED;
    return 0;
}
BF int MPI_Topo_test(MPI_Comm comm, int *status) { *status = 0;
    BCOMM(c, comm);
    *status = c->topo ? c->topo : MPI_UNDEFINED;
    return 0;
}
BF int MPI_Graph_create(MPI_Comm comm, int nnodes, const int *index, const int *edges, int reorder, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BCOMM(c, comm);
    MPI_Comm_split(comm, c->rank < nnodes ? 0 : MPI_UNDEFINED, c->rank, out);
    if (*out == MPI_COMM_NULL) return 0;
    bcomm *x = bmpi_c(*out);
    x->topo = MPI_GRAPH; x->gn = nnodes;
    x->gindex = (int *)malloc(sizeof(int) * nnodes); memcpy(x->gindex, index, sizeof(int) * nnodes);
    int ne = index[nnodes - 1];
    x->gedges = (int *)malloc(sizeof(int) * (ne + 1)); memcpy(x->gedges, edges, sizeof(int) * ne);
    int lo = x->rank ? index[x->rank - 1] : 0, hi = index[x->rank];
    x->indeg = x->outdeg = hi - lo;
    x->srcs = (int *)malloc(sizeof(int) * (hi - lo + 1)); x->dsts = (int *)malloc(sizeof(int) * (hi - lo + 1));
    for (int i = lo; i < hi; i++) x->srcs[i - lo] = x->dsts[i - lo] = edges[i];
    return 0;
}
BF int MPI_Graphdims_get(MPI_Comm comm, int *nnodes, int *nedges) { *nnodes = 0; *nedges = 0;
    BCOMM(c, comm);
    *nnodes = c->gn; *nedges = c->gn ? c->gindex[c->gn - 1] : 0;
    return 0;
}
BF int MPI_Graph_get(MPI_Comm comm, int maxindex, int maxedges, int *index, int *edges) {
    BCOMM(c, comm);
    for (int i = 0; i < c->gn && i < maxindex; i++) index[i] = c->gindex[i];
    for (int i = 0; i < c->gindex[c->gn - 1] && i < maxedges; i++) edges[i] = c->gedges[i];
    return 0;
}
BF int MPI_Graph_neighbors_count(MPI_Comm comm, int rank, int *n) {
    BCOMM(c, comm);
    *n = c->gindex[rank] - (rank ? c->gindex[rank - 1] : 0);
    return 0;
}
BF int MPI_Graph_neighbors(MPI_Comm comm, int rank, int max, int *nb) {
    BCOMM(c, comm);
    int lo = rank ? c->gindex[rank - 1] : 0;
    for (int i = lo; i < c->gindex[rank] && i - lo < max; i++) nb[i - lo] = c->gedges[i];
    return 0;
}
BF int MPI_Dist_graph_create_adjacent(MPI_Comm comm, int indeg, const int *srcs, const int *sw, int outdeg,
                                      const int *dsts, const int *dw, MPI_Info info, int reorder, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    MPI_Comm_dup(comm, out);
    bcomm *x = bmpi_c(*out);
    x->topo = MPI_DIST_GRAPH;
    x->indeg = indeg; x->outdeg = outdeg;
    x->weighted = sw != MPI_UNWEIGHTED;
    x->srcs = (int *)malloc(sizeof(int) * (indeg + 1)); if (indeg) memcpy(x->srcs, srcs, sizeof(int) * indeg);
    x->dsts = (int *)malloc(sizeof(int) * (outdeg + 1)); if (outdeg) memcpy(x->dsts, dsts, sizeof(int) * outdeg);
    return 0;
}
BF int MPI_Dist_graph_create(MPI_Comm comm, int n, const int *sources, const int *degrees, const int *dests,
                             const int *weights, MPI_Info info, int reorder, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    BCOMM(c, comm);
    int p = c->size, total = 0;
    for (int i = 0; i < n; i++) total += degrees[i];
    int *edges = (int *)malloc(sizeof(int) * (2 * total + 1)), k = 0;           /* (src, dst) pairs */
    for (int i = 0, e = 0; i < n; i++) for (int j = 0; j < degrees[i]; j++, e++) { edges[k++] = sources[i]; edges[k++] = dests[e]; }
    int *cnt = (int *)malloc(sizeof(int) * p), *dis = (int *)malloc(sizeof(int) * p), mine = 2 * total;
    MPI_Allgather(&mine, 1, MPI_INT, cnt, 1, MPI_INT, comm);
    int all = 0;
    for (int r = 0; r < p; r++) { dis[r] = all; all += cnt[r]; }
    int *E = (int *)malloc(sizeof(int) * (all + 1));
    MPI_Allgatherv(edges, mine, MPI_INT, E, cnt, dis, MPI_INT, comm);
    int *in = (int *)malloc(sizeof(int) * (all / 2 + 1)), *outv = (int *)malloc(sizeof(int) * (all / 2 + 1)), ni = 0, no = 0;
    for (int i = 0; i < all; i += 2) {
        if (E[i + 1] == c->rank) in[ni++] = E[i];
        if (E[i] == c->rank) outv[no++] = E[i + 1];
    }
    int e = MPI_Dist_graph_create_adjacent(comm, ni, in, MPI_UNWEIGHTED, no, outv, MPI_UNWEIGHTED, info, reorder, out);
    free(edges); free(cnt); free(dis); free(E); free(in); free(outv);
    return e;
}
BF int MPI_Dist_graph_neighbors_count(MPI_Comm comm, int *indeg, int *outdeg, int *weighted) { *indeg = 0; *outdeg = 0; *weighted = 0;
    BCOMM(c, comm);
    *indeg = c->indeg; *outdeg = c->outdeg; *weighted = c->weighted;
    return 0;
}
BF int MPI_Dist_graph_neighbors(MPI_Comm comm, int maxin, int *srcs, int *sw, int maxout, int *dsts, int *dw) {
    BCOMM(c, comm);
    for (int i = 0; i < c->indeg && i < maxin; i++) { srcs[i] = c->srcs[i]; if (sw != MPI_UNWEIGHTED && sw) sw[i] = 1; }
    for (int i = 0; i < c->outdeg && i < maxout; i++) { dsts[i] = c->dsts[i]; if (dw != MPI_UNWEIGHTED && dw) dw[i] = 1; }
    return 0;
}

/* neighbourhood collectives: for a Cartesian topology the k-th outgoing message (direction k) arrives in the
 * receiver's slot for the opposite direction, so the tag carries the direction */
static int bmpi_neighbor_run(bicoll *a) {
    bcomm *c = a->c;
    int cart = c->topo == MPI_CART, e = 0;
    bdt *st = bmpi_dt(a->sdt ? a->sdt : MPI_BYTE), *rt = bmpi_dt(a->rdt ? a->rdt : MPI_BYTE);
    for (int k = 0; k < c->outdeg; k++) {
        int d = c->dsts[k];
        if (d == MPI_PROC_NULL) continue;
        const char *src;
        long cnt;
        MPI_Datatype dt;
        if (a->sdts) { src = (const char *)a->sbuf + a->sdispls[k]; cnt = a->scounts[k]; dt = a->sdts[k]; }
        else if (a->scounts) { src = (const char *)a->sbuf + (long)a->sdispls[k] * BEXT(st); cnt = a->scounts[k]; dt = a->sdt; }
        else if (a->ex) { src = (const char *)a->sbuf + (long)k * a->scount * BEXT(st); cnt = a->scount; dt = a->sdt; }
        else { src = (const char *)a->sbuf; cnt = a->scount; dt = a->sdt; }
        bc_send(c, d, a->tag | (cart ? k : 0), src, cnt, dt);
    }
    for (int k = 0; k < c->indeg; k++) {
        int s = c->srcs[k];
        if (s == MPI_PROC_NULL) continue;
        char *dst;
        long cnt;
        MPI_Datatype dt;
        if (a->rdts) { dst = (char *)a->rbuf + a->rdispls[k]; cnt = a->rcounts[k]; dt = a->rdts[k]; }
        else if (a->rcounts) { dst = (char *)a->rbuf + (long)a->rdispls[k] * BEXT(rt); cnt = a->rcounts[k]; dt = a->rdt; }
        else { dst = (char *)a->rbuf + (long)k * a->rcount * BEXT(rt); cnt = a->rcount; dt = a->rdt; }
        e |= bc_recv(c, s, a->tag | (cart ? (k ^ 1) : 0), dst, cnt, dt);
    }
    return e;
}
#define BNBR(NAME, comm) BCOLL_BEGIN(NAME, comm) a.kind = IC_NBR; \
    if (!c->topo) { BUNLOCK(); BRAISE(comm, MPI_ERR_TOPOLOGY, "neighbourhood collectives need a communicator with a topology"); }
BF int MPI_Neighbor_allgather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm) {
    BNBR("MPI_Neighbor_allgather", comm) a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rcount = rcount; a.rdt = rdt;
    BCOLL_END(NULL, comm)
}
BF int MPI_Ineighbor_allgather(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BNBR("MPI_Ineighbor_allgather", comm) a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rcount = rcount; a.rdt = rdt;
    BCOLL_END(req, comm)
}
BF int MPI_Neighbor_alltoall(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm) {
    BNBR("MPI_Neighbor_alltoall", comm) a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rcount = rcount; a.rdt = rdt; a.ex = 1;
    BCOLL_END(NULL, comm)
}
BF int MPI_Ineighbor_alltoall(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, int rcount, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BNBR("MPI_Ineighbor_alltoall", comm) a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rcount = rcount; a.rdt = rdt; a.ex = 1;
    BCOLL_END(req, comm)
}
BF int MPI_Neighbor_allgatherv(const void *sbuf, int scount, MPI_Datatype sdt, void *rbuf, const int *rcounts,
                               const int *displs, MPI_Datatype rdt, MPI_Comm comm) {
    BNBR("MPI_Neighbor_allgatherv", comm) a.sbuf = sbuf; a.scount = scount; a.sdt = sdt; a.rbuf = rbuf; a.rcounts = rcounts; a.rdispls = displs; a.rdt = rdt;
    BCOLL_END(NULL, comm)
}
BF int MPI_Neighbor_alltoallv(const void *sbuf, const int *scounts, const int *sdispls, MPI_Datatype sdt, void *rbuf,
                              const int *rcounts, const int *rdispls, MPI_Datatype rdt, MPI_Comm comm) {
    BNBR("MPI_Neighbor_alltoallv", comm) a.sbuf = sbuf; a.scounts = scounts; a.sdispls = sdispls; a.sdt = sdt;
    a.rbuf = rbuf; a.rcounts = rcounts; a.rdispls = rdispls; a.rdt = rdt;
    BCOLL_END(NULL, comm)
}
BF int MPI_Ineighbor_alltoallv(const void *sbuf, const int *scounts, const int *sdispls, MPI_Datatype sdt, void *rbuf,
                               const int *rcounts, const int *rdispls, MPI_Datatype rdt, MPI_Comm comm, MPI_Request *req) {
    BNBR("MPI_Ineighbor_alltoallv", comm) a.sbuf = sbuf; a.scounts = scounts; a.sdispls = sdispls; a.sdt = sdt;
    a.rbuf = rbuf; a.rcounts = rcounts; a.rdispls = rdispls; a.rdt = rdt;
    BCOLL_END(req, comm)
}
BF int MPI_Neighbor_alltoallw(const void *sbuf, const int *scounts, const MPI_Aint *sdispls, const MPI_Datatype *sdts,
                              void *rbuf, const int *rcounts, const MPI_Aint *rdispls, const MPI_Datatype *rdts, MPI_Comm comm) {
    BCOMM(c0, comm);
    int *sd = (int *)malloc(sizeof(int) * (c0->outdeg + 1)), *rd = (int *)malloc(sizeof(int) * (c0->indeg + 1));
    for (int i = 0; i < c0->outdeg; i++) sd[i] = (int)sdispls[i];
    for (int i = 0; i < c0->indeg; i++) rd[i] = (int)rdispls[i];
    int ret;
    {
        BNBR("MPI_Neighbor_alltoallw", comm) a.sbuf = sbuf; a.scounts = scounts; a.sdispls = sd; a.sdts = sdts;
        a.rbuf = rbuf; a.rcounts = rcounts; a.rdispls = rd; a.rdts = rdts;
        a.tag = bmpi_coll_tag(c);
        ret = bmpi_neighbor_run(&a);
        BUNLOCK();
    }
    free(sd); free(rd);
    return ret;
}

/* ------------------------------------------------------------------ datatype API */
#define BTYPE_CHECK(t, old)                                                                         \
    bdt *t = bmpi_dt(old);                                                                          \
    if (!t) BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "invalid base datatype handle %d", old)
BF int MPI_Type_contiguous(int count, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long len = count, disp = 0;
    return bmpi_dt_new(bmpi_dt_build(t, 1, &len, &disp), MPI_COMBINER_CONTIGUOUS, out);
}
BF int MPI_Type_vector(int count, int blen, int stride, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blen; disp[i] = (long)i * stride * BEXT(t); }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_VECTOR, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_create_hvector(int count, int blen, MPI_Aint stride, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blen; disp[i] = (long)i * stride; }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_HVECTOR, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_indexed(int count, const int *blens, const int *displs, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blens[i]; disp[i] = (long)displs[i] * BEXT(t); }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_INDEXED, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_create_hindexed(int count, const int *blens, const MPI_Aint *displs, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blens[i]; disp[i] = displs[i]; }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_HINDEXED, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_create_indexed_block(int count, int blen, const int *displs, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blen; disp[i] = (long)displs[i] * BEXT(t); }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_INDEXED_BLOCK, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_create_hindexed_block(int count, int blen, const MPI_Aint *displs, MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(t, old);
    long *len = (long *)malloc(sizeof(long) * (count + 1)), *disp = (long *)malloc(sizeof(long) * (count + 1));
    for (int i = 0; i < count; i++) { len[i] = blen; disp[i] = displs[i]; }
    int e = bmpi_dt_new(bmpi_dt_build(t, count, len, disp), MPI_COMBINER_HINDEXED_BLOCK, out);
    free(len); free(disp);
    return e;
}
BF int MPI_Type_create_struct(int count, const int *blens, const MPI_Aint *displs, const MPI_Datatype *types, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    bdt *t = (bdt *)calloc(1, sizeof(bdt));
    int first = 1;
    long cap = 1;
    for (int i = 0; i < count; i++) cap += (long)blens[i] * bmpi_dt(types[i])->nblk;
    t->blk = (bblk *)malloc(sizeof(bblk) * cap);
    for (int i = 0; i < count; i++) {
        bdt *o = bmpi_dt(types[i]);
        if (!o) { free(t->blk); free(t); BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "invalid datatype in position %d", i); }
        long len = blens[i], disp = displs[i];
        bdt *p = bmpi_dt_build(o, 1, &len, &disp);
        if (len > 0) {
            if (first) { t->lb = p->lb; t->ub = p->ub; t->tlb = p->tlb; t->tub = p->tub; first = 0; }
            else {
                if (p->lb < t->lb) t->lb = p->lb;
                if (p->ub > t->ub) t->ub = p->ub;
                if (p->tlb < t->tlb) t->tlb = p->tlb;
                if (p->tub > t->tub) t->tub = p->tub;
            }
            for (int k = 0; k < p->nblk; k++) t->blk[t->nblk++] = p->blk[k];
            t->size += p->size;
            t->nelem += p->nelem;
        }
        free(p->blk); free(p);
    }
    return bmpi_dt_new(t, MPI_COMBINER_STRUCT, out);
}
BF int MPI_Type_create_resized(MPI_Datatype old, MPI_Aint lb, MPI_Aint extent, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(o, old);
    bdt *t = (bdt *)malloc(sizeof(bdt));
    *t = *o;
    t->blk = (bblk *)malloc(sizeof(bblk) * (o->nblk + 1));
    memcpy(t->blk, o->blk, sizeof(bblk) * o->nblk);
    t->lb = lb; t->ub = lb + extent; t->committed = 0; t->builtin = 0;
    t->name[0] = 0;
    return bmpi_dt_new(t, MPI_COMBINER_RESIZED, out);
}
BF int MPI_Type_dup(MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(o, old);
    bdt *t = (bdt *)malloc(sizeof(bdt));
    *t = *o;
    t->blk = (bblk *)malloc(sizeof(bblk) * (o->nblk + 1));
    memcpy(t->blk, o->blk, sizeof(bblk) * o->nblk);
    t->builtin = 0;
    return bmpi_dt_new(t, MPI_COMBINER_DUP, out);
}
BF int MPI_Type_create_subarray(int ndims, const int *sizes, const int *subsizes, const int *starts, int order,
                                MPI_Datatype old, MPI_Datatype *out) {
    *out = MPI_DATATYPE_NULL;
    BTYPE_CHECK(o, old);
    for (int i = 0; i < ndims; i++)
        if (subsizes[i] < 1 || starts[i] < 0 || starts[i] + subsizes[i] > sizes[i])
            BRAISE(MPI_COMM_WORLD, MPI_ERR_ARG, "dimension %d: start %d + subsize %d exceeds size %d", i, starts[i], subsizes[i], sizes[i]);
    /* enumerate the rows of the subarray along the fastest dimension */
    int fast = order == MPI_ORDER_C ? ndims - 1 : 0;
    long nrows = 1;
    for (int i = 0; i < ndims; i++) if (i != fast) nrows *= subsizes[i];
    long *len = (long *)malloc(sizeof(long) * (nrows + 1)), *disp = (long *)malloc(sizeof(long) * (nrows + 1));
    long *stride = (long *)malloc(sizeof(long) * ndims), ext = BEXT(o), total = 1;
    if (order == MPI_ORDER_C) { long s = 1; for (int i = ndims - 1; i >= 0; i--) { stride[i] = s; s *= sizes[i]; } }
    else { long s = 1; for (int i = 0; i < ndims; i++) { stride[i] = s; s *= sizes[i]; } }
    for (int i = 0; i < ndims; i++) total *= sizes[i];
    int *idx = (int *)calloc(ndims + 1, sizeof(int));
    for (long r = 0; r < nrows; r++) {
        long off = 0;
        for (int i = 0; i < ndims; i++) off += (long)(starts[i] + (i == fast ? 0 : idx[i])) * stride[i];
        len[r] = subsizes[fast];
        disp[r] = off * ext;
        if (order == MPI_ORDER_C) { for (int i = ndims - 2; i >= 0; i--) { if (++idx[i] < subsizes[i]) break; idx[i] = 0; } }
        else { for (int i = 1; i < ndims; i++) { if (++idx[i] < subsizes[i]) break; idx[i] = 0; } }
    }
    bdt *t = bmpi_dt_build(o, (int)nrows, len, disp);
    t->lb = 0; t->ub = total * ext;
    free(len); free(disp); free(stride); free(idx);
    return bmpi_dt_new(t, MPI_COMBINER_SUBARRAY, out);
}
BF int MPI_Type_commit(MPI_Datatype *dt) {
    bdt *t = bmpi_dt(*dt);
    if (!t) BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "invalid datatype");
    t->committed = 1;
    return MPI_SUCCESS;
}
BF int MPI_Type_free(MPI_Datatype *dt) {
    bdt *t = bmpi_dt(*dt);
    if (!t) BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "invalid datatype");
    if (t->builtin) BRAISE(MPI_COMM_WORLD, MPI_ERR_TYPE, "predefined datatypes cannot be freed");
    free(t->blk); free(t);
    btab_set(&b_types, *dt, NULL);
    *dt = MPI_DATATYPE_NULL;
    return MPI_SUCCESS;
}
BF int MPI_Type_size(MPI_Datatype dt, int *size) { *size = 0; BTYPE_CHECK(t, dt); *size = (int)t->size; return 0; }
BF int MPI_Type_size_x(MPI_Datatype dt, MPI_Count *size) { *size = 0; BTYPE_CHECK(t, dt); *size = (MPI_Count)t->size; return 0; }
BF int MPI_Type_size_c(MPI_Datatype dt, MPI_Count *size) { return MPI_Type_size_x(dt, size); }
BF int MPI_Type_get_extent(MPI_Datatype dt, MPI_Aint *lb, MPI_Aint *ext) { *lb = 0; *ext = 0; BTYPE_CHECK(t, dt); *lb = t->lb; *ext = BEXT(t); return 0; }
BF int MPI_Type_get_extent_x(MPI_Datatype dt, MPI_Count *lb, MPI_Count *ext) { *lb = 0; *ext = 0; BTYPE_CHECK(t, dt); *lb = t->lb; *ext = BEXT(t); return 0; }
BF int MPI_Type_get_extent_c(MPI_Datatype dt, MPI_Count *lb, MPI_Count *ext) { return MPI_Type_get_extent_x(dt, lb, ext); }
BF int MPI_Type_get_true_extent(MPI_Datatype dt, MPI_Aint *lb, MPI_Aint *ext) { *lb = 0; *ext = 0; BTYPE_CHECK(t, dt); *lb = t->tlb; *ext = t->tub - t->tlb; return 0; }
BF int MPI_Type_get_true_extent_x(MPI_Datatype dt, MPI_Count *lb, MPI_Count *ext) { *lb = 0; *ext = 0; BTYPE_CHECK(t, dt); *lb = t->tlb; *ext = t->tub - t->tlb; return 0; }
BF int MPI_Type_set_name(MPI_Datatype dt, const char *name) { BTYPE_CHECK(t, dt); snprintf(t->name, sizeof t->name, "%s", name); return 0; }
BF int MPI_Type_get_name(MPI_Datatype dt, char *name, int *len) {
    BTYPE_CHECK(t, dt);
    snprintf(name, MPI_MAX_OBJECT_NAME, "%s", t->name);
    *len = (int)strlen(name);
    return 0;
}
BF int MPI_Type_get_envelope(MPI_Datatype dt, int *ni, int *na, int *nd, int *combiner) {
    BTYPE_CHECK(t, dt);
    *ni = *na = *nd = 0;
    *combiner = t->combiner;
    return 0;
}
BF int MPI_Type_match_size(int typeclass, int size, MPI_Datatype *dt) {
    if (typeclass == 1) *dt = size == 4 ? MPI_FLOAT : size == 8 ? MPI_DOUBLE : MPI_LONG_DOUBLE;
    else *dt = size == 1 ? MPI_INT8_T : size == 2 ? MPI_INT16_T : size == 4 ? MPI_INT32_T : MPI_INT64_T;
    return 0;
}
#define MPI_TYPECLASS_REAL 1
#define MPI_TYPECLASS_INTEGER 2
#define MPI_TYPECLASS_COMPLEX 3
BF int MPI_Get_address(const void *p, MPI_Aint *a) { *a = (MPI_Aint)(intptr_t)p; return 0; }
BF MPI_Aint MPI_Aint_add(MPI_Aint a, MPI_Aint b) { return a + b; }
BF MPI_Aint MPI_Aint_diff(MPI_Aint a, MPI_Aint b) { return a - b; }
BF int MPI_Pack_size(int count, MPI_Datatype dt, MPI_Comm comm, int *size) {
    *size = 0;
    BTYPE_CHECK(t, dt);
    *size = (int)((size_t)count * t->size);
    return 0;
}
BF int MPI_Pack(const void *in, int count, MPI_Datatype dt, void *out, int outsize, int *pos, MPI_Comm comm) {
    BTYPE_CHECK(t, dt);
    size_t n = (size_t)count * t->size;
    if (*pos + (long)n > outsize) BRAISE(comm, MPI_ERR_TRUNCATE, "the pack buffer is too small (%d bytes, need %zu more)", outsize, n);
    bmpi_pack(in, count, t, (char *)out + *pos);
    *pos += (int)n;
    return 0;
}
BF int MPI_Unpack(const void *in, int insize, int *pos, void *out, int count, MPI_Datatype dt, MPI_Comm comm) {
    BTYPE_CHECK(t, dt);
    size_t n = (size_t)count * t->size;
    if (*pos + (long)n > insize) BRAISE(comm, MPI_ERR_TRUNCATE, "not enough data left in the packed buffer");
    bmpi_unpack((const char *)in + *pos, n, out, count, t);
    *pos += (int)n;
    return 0;
}

/* ------------------------------------------------------------------ user operations */
BF int MPI_Op_create(MPI_User_function *fn, int commute, MPI_Op *op) {
    bop *o = (bop *)calloc(1, sizeof(bop));
    o->fn = fn; o->commute = commute;
    *op = btab_add(&b_ops, o);
    if (*op <= BMPI_NBUILTIN_OPS) { btab_set(&b_ops, *op, NULL); *op = btab_add(&b_ops, o); }
    return MPI_SUCCESS;
}
BF int MPI_Op_create_c(MPI_User_function_c *fn, int commute, MPI_Op *op) {
    bop *o = (bop *)calloc(1, sizeof(bop));
    o->fnc = fn; o->commute = commute;
    *op = btab_add(&b_ops, o);
    return MPI_SUCCESS;
}
BF int MPI_Op_free(MPI_Op *op) {
    if (*op > BMPI_NBUILTIN_OPS) { free(btab_get(&b_ops, *op)); btab_set(&b_ops, *op, NULL); }
    *op = MPI_OP_NULL;
    return MPI_SUCCESS;
}
BF int MPI_Op_commutative(MPI_Op op, int *commute) { *commute = bmpi_op_commutes(op); return 0; }
BF int MPI_Reduce_local(const void *in, void *inout, int count, MPI_Datatype dt, MPI_Op op) {
    return bmpi_apply_op(op, in, inout, count, dt);
}

/* ------------------------------------------------------------------ attributes */
static int b_tag_ub = 0x3fffffff, b_host = MPI_PROC_NULL, b_io = MPI_ANY_SOURCE, b_wtime_global = 1, b_universe, b_appnum = 0;
BF int MPI_Comm_create_keyval(MPI_Comm_copy_attr_function *copy, MPI_Comm_delete_attr_function *del, int *key, void *extra) {
    *key = b_nkeyvals++;
    b_keyvals[*key].copy = copy; b_keyvals[*key].del = del; b_keyvals[*key].extra = extra; b_keyvals[*key].used = 1;
    return 0;
}
BF int MPI_Comm_free_keyval(int *key) { b_keyvals[*key].used = 0; *key = MPI_KEYVAL_INVALID; return 0; }
BF int MPI_Comm_set_attr(MPI_Comm comm, int key, void *val) {
    BCOMM(c, comm);
    for (battr *a = c->attrs; a; a = a->next)
        if (a->key == key) {
            if (b_keyvals[key].del) b_keyvals[key].del(comm, key, a->val, b_keyvals[key].extra);
            a->val = val;
            return 0;
        }
    battr *a = (battr *)malloc(sizeof(battr));
    a->key = key; a->val = val; a->next = c->attrs; c->attrs = a;
    return 0;
}
BF int MPI_Comm_get_attr(MPI_Comm comm, int key, void *val, int *flag) {
    BCOMM(c, comm);
    *flag = 1;
    b_universe = bnp;
    switch (key) {
        case MPI_TAG_UB: *(void **)val = &b_tag_ub; return 0;
        case MPI_HOST: *(void **)val = &b_host; return 0;
        case MPI_IO: *(void **)val = &b_io; return 0;
        case MPI_WTIME_IS_GLOBAL: *(void **)val = &b_wtime_global; return 0;
        case MPI_UNIVERSE_SIZE: *(void **)val = &b_universe; return 0;
        case MPI_APPNUM: *(void **)val = &b_appnum; return 0;
    }
    for (battr *a = c->attrs; a; a = a->next) if (a->key == key) { *(void **)val = a->val; return 0; }
    *flag = 0;
    return 0;
}
BF int MPI_Comm_delete_attr(MPI_Comm comm, int key) {
    BCOMM(c, comm);
    for (battr **p = &c->attrs; *p; p = &(*p)->next)
        if ((*p)->key == key) {
            battr *a = *p;
            if (b_keyvals[key].del) b_keyvals[key].del(comm, key, a->val, b_keyvals[key].extra);
            *p = a->next; free(a);
            return 0;
        }
    return 0;
}

/* ------------------------------------------------------------------ info objects */
typedef struct { int n; char key[32][MPI_MAX_INFO_KEY + 1]; char *val[32]; } binfo;
BF int MPI_Info_create(MPI_Info *info) { *info = btab_add(&b_infos, calloc(1, sizeof(binfo))); return 0; }
static binfo *bmpi_info(MPI_Info i) { return i == MPI_INFO_ENV ? NULL : (binfo *)btab_get(&b_infos, i); }
BF int MPI_Info_set(MPI_Info info, const char *key, const char *val) {
    binfo *x = bmpi_info(info);
    if (!x) BRAISE(MPI_COMM_WORLD, MPI_ERR_INFO, "invalid info object");
    for (int i = 0; i < x->n; i++) if (!strcmp(x->key[i], key)) { free(x->val[i]); x->val[i] = strdup(val); return 0; }
    if (x->n == 32) BRAISE(MPI_COMM_WORLD, MPI_ERR_INFO, "too many keys");
    snprintf(x->key[x->n], MPI_MAX_INFO_KEY + 1, "%s", key);
    x->val[x->n++] = strdup(val);
    return 0;
}
BF int MPI_Info_get(MPI_Info info, const char *key, int len, char *val, int *flag) {
    binfo *x = bmpi_info(info);
    *flag = 0;
    if (!x) return 0;
    for (int i = 0; i < x->n; i++)
        if (!strcmp(x->key[i], key)) { snprintf(val, len + 1, "%s", x->val[i]); *flag = 1; }
    return 0;
}
BF int MPI_Info_get_string(MPI_Info info, const char *key, int *len, char *val, int *flag) {
    binfo *x = bmpi_info(info);
    *flag = 0;
    if (!x) return 0;
    for (int i = 0; i < x->n; i++)
        if (!strcmp(x->key[i], key)) {
            int need = (int)strlen(x->val[i]) + 1;
            if (*len > 0) snprintf(val, *len, "%s", x->val[i]);
            *len = need; *flag = 1;
        }
    return 0;
}
BF int MPI_Info_get_valuelen(MPI_Info info, const char *key, int *len, int *flag) {
    binfo *x = bmpi_info(info);
    *flag = 0;
    if (x) for (int i = 0; i < x->n; i++) if (!strcmp(x->key[i], key)) { *len = (int)strlen(x->val[i]); *flag = 1; }
    return 0;
}
BF int MPI_Info_get_nkeys(MPI_Info info, int *n) { binfo *x = bmpi_info(info); *n = x ? x->n : 0; return 0; }
BF int MPI_Info_get_nthkey(MPI_Info info, int k, char *key) { snprintf(key, MPI_MAX_INFO_KEY + 1, "%s", bmpi_info(info)->key[k]); return 0; }
BF int MPI_Info_delete(MPI_Info info, const char *key) {
    binfo *x = bmpi_info(info);
    for (int i = 0; x && i < x->n; i++)
        if (!strcmp(x->key[i], key)) {
            free(x->val[i]);
            for (int j = i + 1; j < x->n; j++) { strcpy(x->key[j - 1], x->key[j]); x->val[j - 1] = x->val[j]; }
            x->n--;
            return 0;
        }
    BRAISE(MPI_COMM_WORLD, MPI_ERR_INFO_NOKEY, "no key \"%s\"", key);
}
BF int MPI_Info_dup(MPI_Info info, MPI_Info *out) {
    MPI_Info_create(out);
    binfo *x = bmpi_info(info);
    for (int i = 0; x && i < x->n; i++) MPI_Info_set(*out, x->key[i], x->val[i]);
    return 0;
}
BF int MPI_Info_free(MPI_Info *info) {
    binfo *x = bmpi_info(*info);
    if (x) { for (int i = 0; i < x->n; i++) free(x->val[i]); free(x); btab_set(&b_infos, *info, NULL); }
    *info = MPI_INFO_NULL;
    return 0;
}
BF int MPI_Comm_get_info(MPI_Comm comm, MPI_Info *info) { return MPI_Info_create(info); }

/* ------------------------------------------------------------------ one-sided communication */
typedef struct bwinsh {                   /* per-window data in shared memory, indexed by rank in the window */
    char *base[BMPI_MAXP];
    long size[BMPI_MAXP];
    int disp[BMPI_MAXP];
    int shmem[BMPI_MAXP];
    int excl[BMPI_MAXP], nshared[BMPI_MAXP];
    pthread_mutex_t acc[BMPI_MAXP];
    char *shared_block;
} bwinsh;
typedef struct bwin {
    MPI_Comm comm;
    int flavor, rank, size;
    void *base;
    MPI_Aint wsize;
    int disp_unit;
    bwinsh *sh;
    MPI_Group post_g, start_g;
    char name[MPI_MAX_OBJECT_NAME];
    MPI_Errhandler eh;
    int lockall;
} bwin;
enum { RMA_PUT = 1, RMA_GET, RMA_ACC, RMA_GACC, RMA_CAS };

static bwin *bmpi_w(MPI_Win w) { return (bwin *)btab_get(&b_wins, w); }
#define BWIN(x, win) bwin *x = bmpi_w(win); if (!x) BRAISE(MPI_COMM_WORLD, MPI_ERR_WIN, "invalid window handle %d", win)

/* apply one operation to target memory (in the caller's address space) */
static void bmpi_rma_apply(bsvc *q) {
    bdt t;
    memset(&t, 0, sizeof t);
    t.blk = q->blk; t.nblk = q->nblk; t.lb = 0; t.ub = q->extent;
    for (int k = 0; k < q->nblk; k++) t.size += (size_t)q->blk[k].count * bbasic[q->blk[k].basic].size;
    int locked = q->kind != RMA_PUT && q->kind != RMA_GET;
    if (locked) pthread_mutex_lock(q->acc);
    if (q->kind == RMA_GET || q->kind == RMA_GACC || q->kind == RMA_CAS) bmpi_pack(q->addr, q->count, &t, q->data + q->bytes);
    if (q->kind == RMA_PUT || (q->kind == RMA_ACC && q->op == MPI_REPLACE) || (q->kind == RMA_GACC && q->op == MPI_REPLACE))
        bmpi_unpack(q->data, q->bytes, q->addr, q->count, &t);
    else if ((q->kind == RMA_ACC || q->kind == RMA_GACC) && q->op != MPI_NO_OP) {
        const char *in = q->data;
        for (long i = 0; i < q->count; i++)
            for (int k = 0; k < q->nblk; k++) {
                bmpi_op_basic(q->op, q->blk[k].basic, in, q->addr + i * q->extent + q->blk[k].disp, q->blk[k].count);
                in += (size_t)q->blk[k].count * bbasic[q->blk[k].basic].size;
            }
    } else if (q->kind == RMA_CAS) {
        if (!memcmp(q->addr, q->cmp, q->bytes)) memcpy(q->addr, q->data, q->bytes);
    }
    if (locked) pthread_mutex_unlock(q->acc);
}
static void *bmpi_svc_thread(void *p) {
    b_helper = 1;
    BLOCK();
    for (;;) {
        while (!bS->sh[bme]) pthread_cond_wait(&bS->svc[bme], &bS->lock);
        bsvc *q = bS->sh[bme];
        bS->sh[bme] = q->next;
        if (!bS->sh[bme]) bS->st[bme] = NULL;
        BUNLOCK();
        bmpi_rma_apply(q);
        BLOCK();
        q->done = 1;
        bmpi_wake(q->origin);
    }
    return NULL;
}
static int bmpi_pred_svc(void *a) { return ((bsvc *)a)->done; }

static int bmpi_rma(MPI_Win win, int kind, MPI_Op op, const void *oaddr, long ocount, MPI_Datatype odt, int target,
                    MPI_Aint tdisp, long tcount, MPI_Datatype tdt, void *raddr, long rcount, MPI_Datatype rdt,
                    const void *caddr, const char *fn) {
    BINIT();
    BWIN(w, win);
    if (target == MPI_PROC_NULL) return 0;
    if (target < 0 || target >= w->size) BRAISE(w->comm, MPI_ERR_RANK, "target rank %d is not in the window's group", target);
    bdt *tt = bmpi_dt(tdt), *ot = bmpi_dt(odt);
    if (!tt || !tt->committed) BRAISE(w->comm, MPI_ERR_TYPE, "the target datatype is invalid or not committed");
    BLOCK();
    bwinsh *sh = w->sh;
    char *addr = w->flavor == MPI_WIN_FLAVOR_DYNAMIC ? (char *)(intptr_t)tdisp : sh->base[target] + tdisp * sh->disp[target];
    long span = tcount ? (tcount - 1) * BEXT(tt) + tt->tub : 0;
    if (w->flavor != MPI_WIN_FLAVOR_DYNAMIC && tcount && (tdisp * sh->disp[target] + tt->tlb < 0 ||
                                                          tdisp * sh->disp[target] + span > sh->size[target])) {
        BUNLOCK();
        BRAISE(w->comm, MPI_ERR_RMA_RANGE, "%s: bytes %ld..%ld of rank %d's window, which has only %ld bytes", fn,
               (long)(tdisp * sh->disp[target]), (long)(tdisp * sh->disp[target] + span), target, sh->size[target]);
    }
    size_t bytes = (size_t)tcount * tt->size;
    bsvc *q = (bsvc *)bmpi_shalloc(sizeof(bsvc));
    memset(q, 0, sizeof *q);
    q->kind = kind; q->op = op; q->origin = bme; q->addr = addr; q->count = tcount;
    q->nblk = tt->nblk; q->extent = BEXT(tt); q->bytes = bytes;
    q->blk = (bblk *)bmpi_shalloc(sizeof(bblk) * (tt->nblk + 1));
    memcpy(q->blk, tt->blk, sizeof(bblk) * tt->nblk);
    q->data = (char *)bmpi_shalloc(2 * bytes + 16);
    if (kind != RMA_GET && oaddr && ot) bmpi_pack(oaddr, ocount, ot, q->data);
    if (kind == RMA_CAS) { q->cmp = (char *)bmpi_shalloc(bytes + 16); memcpy(q->cmp, caddr, bytes); }
    q->acc = &sh->acc[target];
    int world = bmpi_c(w->comm)->w[target];
    if (sh->shmem[target] || world == bme) {
        BUNLOCK();
        bmpi_rma_apply(q);
        BLOCK();
    } else {
        q->next = NULL;
        if (bS->st[world]) bS->st[world]->next = q; else bS->sh[world] = q;
        bS->st[world] = q;
        pthread_cond_broadcast(&bS->svc[world]);
        char d[200];
        snprintf(d, sizeof d, "%s to rank %d: waiting for the target to apply it", fn, target);
        bmpi_wait(bmpi_pred_svc, q, d);
    }
    if (kind == RMA_GET) bmpi_unpack(q->data + bytes, bytes, (void *)oaddr, ocount, ot);
    if (kind == RMA_GACC || kind == RMA_CAS) bmpi_unpack(q->data + bytes, bytes, raddr, rcount, bmpi_dt(rdt));
    bmpi_shfree(q->blk); bmpi_shfree(q->data); bmpi_shfree(q->cmp); bmpi_shfree(q);
    bS->activity++;
    BUNLOCK();
    return MPI_SUCCESS;
}
BF int MPI_Put(const void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Win w) {
    return bmpi_rma(w, RMA_PUT, MPI_REPLACE, o, oc, odt, t, d, tc, tdt, NULL, 0, 0, NULL, "MPI_Put");
}
BF int MPI_Get(void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Win w) {
    return bmpi_rma(w, RMA_GET, MPI_NO_OP, o, oc, odt, t, d, tc, tdt, NULL, 0, 0, NULL, "MPI_Get");
}
BF int MPI_Accumulate(const void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Op op, MPI_Win w) {
    return bmpi_rma(w, RMA_ACC, op, o, oc, odt, t, d, tc, tdt, NULL, 0, 0, NULL, "MPI_Accumulate");
}
BF int MPI_Get_accumulate(const void *o, int oc, MPI_Datatype odt, void *r, int rc, MPI_Datatype rdt, int t, MPI_Aint d,
                          int tc, MPI_Datatype tdt, MPI_Op op, MPI_Win w) {
    return bmpi_rma(w, RMA_GACC, op, o, oc, odt, t, d, tc, tdt, r, rc, rdt, NULL, "MPI_Get_accumulate");
}
BF int MPI_Fetch_and_op(const void *o, void *r, MPI_Datatype dt, int t, MPI_Aint d, MPI_Op op, MPI_Win w) {
    return bmpi_rma(w, RMA_GACC, op, o, 1, dt, t, d, 1, dt, r, 1, dt, NULL, "MPI_Fetch_and_op");
}
BF int MPI_Compare_and_swap(const void *o, const void *c, void *r, MPI_Datatype dt, int t, MPI_Aint d, MPI_Win w) {
    return bmpi_rma(w, RMA_CAS, MPI_REPLACE, o, 1, dt, t, d, 1, dt, r, 1, dt, c, "MPI_Compare_and_swap");
}
static int bmpi_done_req(MPI_Request *req) {
    BLOCK();
    breq *r = bmpi_req_new(RQ_GEN);
    r->active = r->complete = 1;
    *req = r->handle;
    BUNLOCK();
    return 0;
}
BF int MPI_Rput(const void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Win w, MPI_Request *req) {
    int e = MPI_Put(o, oc, odt, t, d, tc, tdt, w); bmpi_done_req(req); return e;
}
BF int MPI_Rget(void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Win w, MPI_Request *req) {
    int e = MPI_Get(o, oc, odt, t, d, tc, tdt, w); bmpi_done_req(req); return e;
}
BF int MPI_Raccumulate(const void *o, int oc, MPI_Datatype odt, int t, MPI_Aint d, int tc, MPI_Datatype tdt, MPI_Op op,
                       MPI_Win w, MPI_Request *req) {
    int e = MPI_Accumulate(o, oc, odt, t, d, tc, tdt, op, w); bmpi_done_req(req); return e;
}
BF int MPI_Rget_accumulate(const void *o, int oc, MPI_Datatype odt, void *r, int rc, MPI_Datatype rdt, int t, MPI_Aint d,
                           int tc, MPI_Datatype tdt, MPI_Op op, MPI_Win w, MPI_Request *req) {
    int e = MPI_Get_accumulate(o, oc, odt, r, rc, rdt, t, d, tc, tdt, op, w); bmpi_done_req(req); return e;
}

/* window creation */
static int bmpi_win_setup(void *base, MPI_Aint size, int disp_unit, MPI_Comm comm, int flavor, MPI_Win *win, int shmem,
                          void **outbase) {
    BINIT();
    BCOMM(c, comm);
    bwin *w = (bwin *)calloc(1, sizeof(bwin));
    MPI_Comm_dup(comm, &w->comm);
    bcomm *wc = bmpi_c(w->comm);
    snprintf(wc->name, sizeof wc->name, "the window's communicator");
    w->flavor = flavor; w->rank = c->rank; w->size = c->size; w->wsize = size; w->disp_unit = disp_unit;
    w->eh = MPI_ERRORS_ARE_FATAL;
    BLOCK();
    MPI_Aint shp = 0;
    if (c->rank == 0) {
        bwinsh *sh = (bwinsh *)bmpi_shalloc(sizeof(bwinsh));
        memset(sh, 0, sizeof *sh);
        pthread_mutexattr_t ma;
        pthread_mutexattr_init(&ma);
        pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
        for (int i = 0; i < BMPI_MAXP; i++) pthread_mutex_init(&sh->acc[i], &ma);
        shp = (MPI_Aint)(intptr_t)sh;
    }
    bx_bcast(wc, bmpi_coll_tag(wc), &shp, 1, MPI_AINT, 0);
    w->sh = (bwinsh *)(intptr_t)shp;
    if (flavor == MPI_WIN_FLAVOR_SHARED) {         /* one contiguous block, rank 0 allocates it */
        long *sizes = (long *)malloc(sizeof(long) * c->size), total = 0, mine = size;
        bx_allgatherv(wc, bmpi_coll_tag(wc), &mine, 1, MPI_LONG, sizes, NULL, NULL, 1, MPI_LONG);
        for (int i = 0; i < c->size; i++) total += sizes[i];
        if (c->rank == 0) w->sh->shared_block = (char *)bmpi_shalloc(total + 64), memset(w->sh->shared_block, 0, total);
        bx_barrier(wc, bmpi_coll_tag(wc));
        long off = 0;
        for (int i = 0; i < c->rank; i++) off += sizes[i];
        base = w->sh->shared_block + off;
        free(sizes);
    } else if (shmem) {
        base = bmpi_shalloc(size + 16);
        memset(base, 0, size);
    }
    w->base = base;
    w->sh->base[c->rank] = (char *)base;
    w->sh->size[c->rank] = size;
    w->sh->disp[c->rank] = disp_unit;
    w->sh->shmem[c->rank] = shmem || flavor == MPI_WIN_FLAVOR_SHARED;
    if (!shmem && flavor != MPI_WIN_FLAVOR_SHARED && !bS->svc_started[bme]) {
        bS->svc_started[bme] = 1;
        pthread_t th;
        pthread_create(&th, NULL, bmpi_svc_thread, NULL);
        pthread_detach(th);
    }
    bx_barrier(wc, bmpi_coll_tag(wc));
    BUNLOCK();
    if (outbase) *outbase = base;
    *win = btab_add(&b_wins, w);
    return MPI_SUCCESS;
}
BF int MPI_Win_create(void *base, MPI_Aint size, int disp_unit, MPI_Info info, MPI_Comm comm, MPI_Win *win) {
    *win = MPI_WIN_NULL;
    return bmpi_win_setup(base, size, disp_unit, comm, MPI_WIN_FLAVOR_CREATE, win, 0, NULL);
}
BF int MPI_Win_allocate(MPI_Aint size, int disp_unit, MPI_Info info, MPI_Comm comm, void *baseptr, MPI_Win *win) {
    *win = MPI_WIN_NULL; *(void **)baseptr = NULL;
    return bmpi_win_setup(NULL, size, disp_unit, comm, MPI_WIN_FLAVOR_ALLOCATE, win, 1, (void **)baseptr);
}
BF int MPI_Win_allocate_shared(MPI_Aint size, int disp_unit, MPI_Info info, MPI_Comm comm, void *baseptr, MPI_Win *win) {
    *win = MPI_WIN_NULL; *(void **)baseptr = NULL;
    return bmpi_win_setup(NULL, size, disp_unit, comm, MPI_WIN_FLAVOR_SHARED, win, 0, (void **)baseptr);
}
BF int MPI_Win_create_dynamic(MPI_Info info, MPI_Comm comm, MPI_Win *win) {
    *win = MPI_WIN_NULL;
    return bmpi_win_setup(NULL, 0, 1, comm, MPI_WIN_FLAVOR_DYNAMIC, win, 0, NULL);
}
BF int MPI_Win_attach(MPI_Win win, void *base, MPI_Aint size) { return MPI_SUCCESS; }
BF int MPI_Win_detach(MPI_Win win, const void *base) { return MPI_SUCCESS; }
BF int MPI_Win_shared_query(MPI_Win win, int rank, MPI_Aint *size, int *disp_unit, void *baseptr) {
    *size = 0; *disp_unit = 1; *(void **)baseptr = NULL;
    BWIN(w, win);
    if (w->flavor != MPI_WIN_FLAVOR_SHARED) BRAISE(w->comm, MPI_ERR_RMA_FLAVOR, "the window was not created with MPI_Win_allocate_shared");
    if (rank == MPI_PROC_NULL) for (rank = 0; rank < w->size - 1 && !w->sh->size[rank]; rank++) {}
    *size = w->sh->size[rank];
    *disp_unit = w->sh->disp[rank];
    *(void **)baseptr = w->sh->base[rank];
    return MPI_SUCCESS;
}
BF int MPI_Win_free(MPI_Win *win) {
    BWIN(w, *win);
    MPI_Barrier(w->comm);
    BLOCK();
    if (w->flavor == MPI_WIN_FLAVOR_ALLOCATE) bmpi_shfree(w->base);
    BUNLOCK();
    MPI_Barrier(w->comm);
    BLOCK();
    if (w->rank == 0) { if (w->sh->shared_block) bmpi_shfree(w->sh->shared_block); bmpi_shfree(w->sh); }
    BUNLOCK();
    MPI_Comm_free(&w->comm);
    free(w);
    btab_set(&b_wins, *win, NULL);
    *win = MPI_WIN_NULL;
    return MPI_SUCCESS;
}
BF int MPI_Win_fence(int assert_, MPI_Win win) { BWIN(w, win); return MPI_Barrier(w->comm); }
typedef struct { bwinsh *sh; int t, type; } blockarg;
static int bmpi_pred_lock(void *a) {
    blockarg *x = (blockarg *)a;
    if (x->type == MPI_LOCK_EXCLUSIVE) return !x->sh->excl[x->t] && !x->sh->nshared[x->t];
    return !x->sh->excl[x->t];
}
BF int MPI_Win_lock(int type, int rank, int assert_, MPI_Win win) {
    BWIN(w, win);
    if (type != MPI_LOCK_EXCLUSIVE && type != MPI_LOCK_SHARED) BRAISE(w->comm, MPI_ERR_LOCKTYPE, "lock type %d", type);
    if (rank == MPI_PROC_NULL || (assert_ & MPI_MODE_NOCHECK)) return 0;
    BLOCK();
    blockarg a = {w->sh, rank, type};
    char d[160];
    snprintf(d, sizeof d, "MPI_Win_lock(%s, rank %d): another process holds a conflicting lock",
             type == MPI_LOCK_EXCLUSIVE ? "MPI_LOCK_EXCLUSIVE" : "MPI_LOCK_SHARED", rank);
    bmpi_wait(bmpi_pred_lock, &a, d);
    if (type == MPI_LOCK_EXCLUSIVE) w->sh->excl[rank] = 1; else w->sh->nshared[rank]++;
    BUNLOCK();
    return 0;
}
BF int MPI_Win_unlock(int rank, MPI_Win win) {
    BWIN(w, win);
    if (rank == MPI_PROC_NULL) return 0;
    BLOCK();
    if (w->sh->excl[rank]) w->sh->excl[rank] = 0;
    else if (w->sh->nshared[rank]) w->sh->nshared[rank]--;
    for (int r = 0; r < bnp; r++) bmpi_wake(r);
    BUNLOCK();
    return 0;
}
BF int MPI_Win_lock_all(int assert_, MPI_Win win) {
    BWIN(w, win);
    if (assert_ & MPI_MODE_NOCHECK) { w->lockall = 2; return 0; }
    for (int r = 0; r < w->size; r++) MPI_Win_lock(MPI_LOCK_SHARED, r, 0, win);
    w->lockall = 1;
    return 0;
}
BF int MPI_Win_unlock_all(MPI_Win win) {
    BWIN(w, win);
    if (w->lockall == 1) for (int r = 0; r < w->size; r++) MPI_Win_unlock(r, win);
    w->lockall = 0;
    return 0;
}
BF int MPI_Win_flush(int rank, MPI_Win win) { return 0; }
BF int MPI_Win_flush_all(MPI_Win win) { return 0; }
BF int MPI_Win_flush_local(int rank, MPI_Win win) { return 0; }
BF int MPI_Win_flush_local_all(MPI_Win win) { return 0; }
BF int MPI_Win_sync(MPI_Win win) { __sync_synchronize(); return 0; }
/* post-start-complete-wait */
static void bmpi_win_group_ranks(bwin *w, MPI_Group g, int **ranks, int *n) {
    bgroup *x = bmpi_g(g);
    bcomm *c = bmpi_c(w->comm);
    *n = x->size;
    *ranks = (int *)malloc(sizeof(int) * (x->size + 1));
    for (int i = 0; i < x->size; i++) for (int r = 0; r < c->size; r++) if (c->w[r] == x->w[i]) (*ranks)[i] = r;
}
BF int MPI_Win_post(MPI_Group g, int assert_, MPI_Win win) {
    BWIN(w, win);
    int *r, n;
    w->post_g = g;
    bmpi_win_group_ranks(w, g, &r, &n);
    char x = 0;
    for (int i = 0; i < n; i++) MPI_Send(&x, 0, MPI_BYTE, r[i], 0x3300000, w->comm);
    free(r);
    return 0;
}
BF int MPI_Win_start(MPI_Group g, int assert_, MPI_Win win) {
    BWIN(w, win);
    int *r, n;
    w->start_g = g;
    bmpi_win_group_ranks(w, g, &r, &n);
    char x;
    for (int i = 0; i < n; i++) MPI_Recv(&x, 0, MPI_BYTE, r[i], 0x3300000, w->comm, MPI_STATUS_IGNORE);
    free(r);
    return 0;
}
BF int MPI_Win_complete(MPI_Win win) {
    BWIN(w, win);
    int *r, n;
    bmpi_win_group_ranks(w, w->start_g, &r, &n);
    char x = 0;
    for (int i = 0; i < n; i++) MPI_Send(&x, 0, MPI_BYTE, r[i], 0x3300001, w->comm);
    free(r);
    return 0;
}
BF int MPI_Win_wait(MPI_Win win) {
    BWIN(w, win);
    int *r, n;
    bmpi_win_group_ranks(w, w->post_g, &r, &n);
    char x;
    for (int i = 0; i < n; i++) MPI_Recv(&x, 0, MPI_BYTE, r[i], 0x3300001, w->comm, MPI_STATUS_IGNORE);
    free(r);
    return 0;
}
BF int MPI_Win_test(MPI_Win win, int *flag) {
    BWIN(w, win);
    int *r, n, all = 1;
    bmpi_win_group_ranks(w, w->post_g, &r, &n);
    for (int i = 0; i < n && all; i++) { int f; MPI_Iprobe(r[i], 0x3300001, w->comm, &f, MPI_STATUS_IGNORE); all = f; }
    free(r);
    if (all) MPI_Win_wait(win);
    *flag = all;
    return 0;
}
static MPI_Aint b_win_attr_size;
static int b_win_attr_int[3];
BF int MPI_Win_get_attr(MPI_Win win, int key, void *val, int *flag) {
    BWIN(w, win);
    *flag = 1;
    switch (key) {
        case MPI_WIN_BASE: *(void **)val = w->base; break;
        case MPI_WIN_SIZE: b_win_attr_size = w->wsize; *(void **)val = &b_win_attr_size; break;
        case MPI_WIN_DISP_UNIT: b_win_attr_int[0] = w->disp_unit; *(void **)val = &b_win_attr_int[0]; break;
        case MPI_WIN_CREATE_FLAVOR: b_win_attr_int[1] = w->flavor; *(void **)val = &b_win_attr_int[1]; break;
        case MPI_WIN_MODEL: b_win_attr_int[2] = MPI_WIN_UNIFIED; *(void **)val = &b_win_attr_int[2]; break;
        default: *flag = 0;
    }
    return 0;
}
BF int MPI_Win_get_group(MPI_Win win, MPI_Group *g) {
    *g = MPI_GROUP_NULL; BWIN(w, win); return MPI_Comm_group(w->comm, g); }
BF int MPI_Win_set_name(MPI_Win win, const char *name) { BWIN(w, win); snprintf(w->name, sizeof w->name, "%s", name); return 0; }
BF int MPI_Win_get_name(MPI_Win win, char *name, int *len) {
    BWIN(w, win); snprintf(name, MPI_MAX_OBJECT_NAME, "%s", w->name); *len = (int)strlen(name); return 0;
}
BF int MPI_Win_set_errhandler(MPI_Win win, MPI_Errhandler eh) { BWIN(w, win); w->eh = eh; bmpi_c(w->comm)->eh = eh; return 0; }
BF int MPI_Win_get_errhandler(MPI_Win win, MPI_Errhandler *eh) { *eh = MPI_ERRHANDLER_NULL; BWIN(w, win); *eh = w->eh; return 0; }
BF int MPI_Win_create_errhandler(MPI_Win_errhandler_function *fn, MPI_Errhandler *eh) {
    return MPI_Comm_create_errhandler((MPI_Comm_errhandler_function *)fn, eh);
}
BF int MPI_Win_set_info(MPI_Win win, MPI_Info info) { return 0; }
BF int MPI_Win_get_info(MPI_Win win, MPI_Info *info) { return MPI_Info_create(info); }
BF int MPI_Alloc_mem(MPI_Aint size, MPI_Info info, void *baseptr) {
    *(void **)baseptr = malloc(size ? size : 1);
    return *(void **)baseptr ? 0 : MPI_ERR_NO_MEM;
}
BF int MPI_Free_mem(void *base) { free(base); return 0; }

/* ------------------------------------------------------------------ MPI-IO */
typedef struct bfile {
    int fd, amode, atomic;
    MPI_Comm comm;
    MPI_Offset disp, pos;
    MPI_Datatype etype, ftype;
    long long *shfp;
    char name[512];
    MPI_Errhandler eh;
} bfile;
static MPI_Errhandler b_file_default_eh = MPI_ERRORS_RETURN;
static bfile *bmpi_f(MPI_File f) { return (bfile *)btab_get(&b_files, f); }
static int bmpi_ferr(bfile *f, int code, const char *fn, const char *fmt, ...) {
    char det[300] = "";
    if (fmt) { va_list ap; va_start(ap, fmt); vsnprintf(det, sizeof det, fmt, ap); va_end(ap); }
    MPI_Errhandler eh = f ? f->eh : b_file_default_eh;
    if (eh == MPI_ERRORS_RETURN) return code;
    fflush(stdout);
    fprintf(stderr, "bmpi: rank %d: %s failed: %s -- %s\n", bme, fn, bmpi_errnames[code], det);
    bmpi_die(1);
    return code;
}
#define BFILE(f, fh) bfile *f = bmpi_f(fh); if (!f) return bmpi_ferr(NULL, MPI_ERR_FILE, __func__, "invalid file handle")
static int bmpi_errno_class(int e) {
    return e == ENOENT ? MPI_ERR_NO_SUCH_FILE : e == EEXIST ? MPI_ERR_FILE_EXISTS : e == EACCES ? MPI_ERR_ACCESS
         : e == ENOSPC ? MPI_ERR_NO_SPACE : e == EROFS ? MPI_ERR_READ_ONLY : MPI_ERR_IO;
}
BF int MPI_File_open(MPI_Comm comm, const char *name, int amode, MPI_Info info, MPI_File *fh) {
    *fh = MPI_FILE_NULL;
    BINIT();
    BCOMM(c, comm);
    *fh = MPI_FILE_NULL;
    int acc = !!(amode & MPI_MODE_RDONLY) + !!(amode & MPI_MODE_WRONLY) + !!(amode & MPI_MODE_RDWR);
    if (acc != 1 || ((amode & MPI_MODE_RDONLY) && (amode & (MPI_MODE_CREATE | MPI_MODE_EXCL))) ||
        ((amode & MPI_MODE_RDWR) && (amode & MPI_MODE_SEQUENTIAL)))
        return bmpi_ferr(NULL, MPI_ERR_AMODE, "MPI_File_open", "invalid combination of access mode flags");
    int fl = (amode & MPI_MODE_RDONLY) ? O_RDONLY : (amode & MPI_MODE_WRONLY) ? O_WRONLY : O_RDWR;
    int fd = -1, err = 0;
    if (c->rank == 0) {
        fd = open(name, fl | ((amode & MPI_MODE_CREATE) ? O_CREAT : 0) | ((amode & MPI_MODE_EXCL) ? O_EXCL : 0), 0644);
        if (fd < 0) err = bmpi_errno_class(errno);
    }
    MPI_Bcast(&err, 1, MPI_INT, 0, comm);
    if (err) { if (fd >= 0) close(fd); return bmpi_ferr(NULL, err, "MPI_File_open", "%s: %s", name, bmpi_errnames[err]); }
    if (c->rank != 0) { fd = open(name, fl); if (fd < 0) err = bmpi_errno_class(errno); }
    int any;
    MPI_Allreduce(&err, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any) { if (fd >= 0) close(fd); return bmpi_ferr(NULL, any, "MPI_File_open", "%s", name); }
    bfile *f = (bfile *)calloc(1, sizeof(bfile));
    f->fd = fd; f->amode = amode; f->etype = f->ftype = MPI_BYTE; f->eh = b_file_default_eh;
    MPI_Comm_dup(comm, &f->comm);
    snprintf(f->name, sizeof f->name, "%s", name);
    MPI_Aint p = 0;
    BLOCK();
    if (c->rank == 0) { long long *s = (long long *)bmpi_shalloc(sizeof(long long)); *s = 0; p = (MPI_Aint)(intptr_t)s; }
    BUNLOCK();
    MPI_Bcast(&p, 1, MPI_AINT, 0, comm);
    f->shfp = (long long *)(intptr_t)p;
    if (amode & MPI_MODE_APPEND) { struct stat sb; fstat(fd, &sb); f->pos = sb.st_size; *f->shfp = sb.st_size; }
    *fh = btab_add(&b_files, f);
    return MPI_SUCCESS;
}
BF int MPI_File_close(MPI_File *fh) {
    BFILE(f, *fh);
    MPI_Barrier(f->comm);
    close(f->fd);
    int r;
    MPI_Comm_rank(f->comm, &r);
    if (r == 0 && (f->amode & MPI_MODE_DELETE_ON_CLOSE)) unlink(f->name);
    MPI_Barrier(f->comm);
    MPI_Comm_free(&f->comm);
    free(f);
    btab_set(&b_files, *fh, NULL);
    *fh = MPI_FILE_NULL;
    return 0;
}
BF int MPI_File_delete(const char *name, MPI_Info info) {
    if (unlink(name)) return bmpi_ferr(NULL, bmpi_errno_class(errno), "MPI_File_delete", "%s", name);
    return 0;
}
BF int MPI_File_set_size(MPI_File fh, MPI_Offset size) {
    BFILE(f, fh);
    MPI_Barrier(f->comm);
    int r;
    MPI_Comm_rank(f->comm, &r);
    if (r == 0 && ftruncate(f->fd, size)) return bmpi_ferr(f, MPI_ERR_IO, "MPI_File_set_size", "ftruncate failed");
    MPI_Barrier(f->comm);
    return 0;
}
BF int MPI_File_preallocate(MPI_File fh, MPI_Offset size) {
    BFILE(f, fh);
    struct stat sb;
    fstat(f->fd, &sb);
    if (sb.st_size < size) return MPI_File_set_size(fh, size);
    MPI_Barrier(f->comm);
    return 0;
}
BF int MPI_File_get_size(MPI_File fh, MPI_Offset *size) {
    *size = 0;
    BFILE(f, fh);
    struct stat sb;
    fstat(f->fd, &sb);
    *size = sb.st_size;
    return 0;
}
BF int MPI_File_get_amode(MPI_File fh, int *amode) {
    *amode = 0; BFILE(f, fh); *amode = f->amode; return 0; }
BF int MPI_File_get_group(MPI_File fh, MPI_Group *g) {
    *g = MPI_GROUP_NULL; BFILE(f, fh); return MPI_Comm_group(f->comm, g); }
BF int MPI_File_set_view(MPI_File fh, MPI_Offset disp, MPI_Datatype etype, MPI_Datatype ftype, const char *datarep, MPI_Info info) {
    BFILE(f, fh);
    if (strcmp(datarep, "native")) return bmpi_ferr(f, MPI_ERR_UNSUPPORTED_DATAREP, "MPI_File_set_view", "only \"native\" is supported");
    bdt *ft = bmpi_dt(ftype), *et = bmpi_dt(etype);
    if (!ft || !ft->committed || !et || !et->committed) return bmpi_ferr(f, MPI_ERR_TYPE, "MPI_File_set_view", "uncommitted or invalid datatype");
    MPI_Barrier(f->comm);
    if (disp == MPI_DISPLACEMENT_CURRENT) disp = f->disp + f->pos;
    f->disp = disp; f->etype = etype; f->ftype = ftype; f->pos = 0;
    *f->shfp = 0;
    return 0;
}
BF int MPI_File_get_view(MPI_File fh, MPI_Offset *disp, MPI_Datatype *etype, MPI_Datatype *ftype, char *datarep) {
    *disp = 0;
    BFILE(f, fh);
    *disp = f->disp; *etype = f->etype; *ftype = f->ftype; strcpy(datarep, "native");
    return 0;
}
/* read or write n bytes of the view's data stream starting at stream offset s */
static long long bmpi_view_io(bfile *f, long long s, char *buf, long long n, int wr) {
    bdt *ft = bmpi_dt(f->ftype);
    long long done = 0, tile_bytes = (long long)ft->size, ext = BEXT(ft);
    if (!tile_bytes) return 0;
    if (ft->nblk == 1 && ft->blk[0].disp == 0 && tile_bytes == ext) {   /* contiguous view: one call */
        while (done < n) {
            ssize_t r = wr ? pwrite(f->fd, buf + done, n - done, f->disp + s + done)
                           : pread(f->fd, buf + done, n - done, f->disp + s + done);
            if (r < 0) return -1;
            if (r == 0) break;                   /* end of file */
            done += r;
        }
        return done;
    }
    while (done < n) {
        long long tile = s / tile_bytes, within = s % tile_bytes;
        for (int k = 0; k < ft->nblk && done < n; k++) {
            long long bl = (long long)ft->blk[k].count * bbasic[ft->blk[k].basic].size;
            if (within >= bl) { within -= bl; continue; }
            long long len = bl - within;
            if (len > n - done) len = n - done;
            off_t off = f->disp + tile * ext + ft->blk[k].disp + within;
            ssize_t r = wr ? pwrite(f->fd, buf + done, len, off) : pread(f->fd, buf + done, len, off);
            if (r < 0) return -1;
            done += r; s += r;
            if (r < len) return done;            /* end of file */
            within = 0;
        }
    }
    return done;
}
static int bmpi_fio(bfile *f, long long etype_off, void *buf, int count, MPI_Datatype dt, MPI_Status *st, int wr,
                    const char *fn, long long *moved_etypes) {
    bdt *t = bmpi_dt(dt), *et = bmpi_dt(f->etype);
    if (!t || !t->committed) return bmpi_ferr(f, MPI_ERR_TYPE, fn, "invalid or uncommitted datatype");
    if (wr && (f->amode & MPI_MODE_RDONLY)) return bmpi_ferr(f, MPI_ERR_READ_ONLY, fn, "the file was opened read-only");
    if (!wr && (f->amode & MPI_MODE_WRONLY)) return bmpi_ferr(f, MPI_ERR_ACCESS, fn, "the file was opened write-only");
    long long n = (long long)count * t->size;
    char *tmp = (char *)malloc(n + 1);
    if (wr) bmpi_pack(buf, count, t, tmp);
    long long got = bmpi_view_io(f, etype_off * (long long)et->size, tmp, n, wr);
    if (got < 0) { free(tmp); return bmpi_ferr(f, MPI_ERR_IO, fn, "%s", strerror(errno)); }
    if (!wr) bmpi_unpack(tmp, got, buf, count, t);
    free(tmp);
    if (st) { st->MPI_SOURCE = MPI_ANY_SOURCE; st->MPI_TAG = MPI_ANY_TAG; st->MPI_ERROR = 0; st->bmpi_bytes = got; }
    if (moved_etypes) *moved_etypes = got / (long long)et->size;
    return 0;
}
#define BFIO_AT(NAME, WR, COLL)                                                                                         \
    BF int NAME(MPI_File fh, MPI_Offset off, CONSTQ void *buf, int count, MPI_Datatype dt, MPI_Status *st) {             \
        BFILE(f, fh);                                                                                                    \
        int e = bmpi_fio(f, off, (void *)buf, count, dt, st, WR, #NAME, NULL);                                          \
        if (COLL) MPI_Barrier(f->comm);                                                                                  \
        return e;                                                                                                        \
    }
#define BFIO(NAME, WR, COLL)                                                                                            \
    BF int NAME(MPI_File fh, CONSTQ void *buf, int count, MPI_Datatype dt, MPI_Status *st) {                             \
        BFILE(f, fh);                                                                                                    \
        long long moved = 0;                                                                                             \
        int e = bmpi_fio(f, f->pos, (void *)buf, count, dt, st, WR, #NAME, &moved);                                     \
        f->pos += moved;                                                                                                 \
        if (COLL) MPI_Barrier(f->comm);                                                                                  \
        return e;                                                                                                        \
    }
#define CONSTQ
BFIO_AT(MPI_File_read_at, 0, 0)
BFIO_AT(MPI_File_read_at_all, 0, 1)
BFIO(MPI_File_read, 0, 0)
BFIO(MPI_File_read_all, 0, 1)
#undef CONSTQ
#define CONSTQ const
BFIO_AT(MPI_File_write_at, 1, 0)
BFIO_AT(MPI_File_write_at_all, 1, 1)
BFIO(MPI_File_write, 1, 0)
BFIO(MPI_File_write_all, 1, 1)
#undef CONSTQ
static int bmpi_fio_shared(MPI_File fh, void *buf, int count, MPI_Datatype dt, MPI_Status *st, int wr, const char *fn) {
    BFILE(f, fh);
    bdt *t = bmpi_dt(dt), *et = bmpi_dt(f->etype);
    long long n = (long long)count * t->size / (long long)et->size;
    BLOCK();
    long long at = *f->shfp;
    *f->shfp += n;
    BUNLOCK();
    return bmpi_fio(f, at, buf, count, dt, st, wr, fn, NULL);
}
BF int MPI_File_write_shared(MPI_File fh, const void *buf, int count, MPI_Datatype dt, MPI_Status *st) {
    return bmpi_fio_shared(fh, (void *)buf, count, dt, st, 1, "MPI_File_write_shared");
}
BF int MPI_File_read_shared(MPI_File fh, void *buf, int count, MPI_Datatype dt, MPI_Status *st) {
    return bmpi_fio_shared(fh, buf, count, dt, st, 0, "MPI_File_read_shared");
}
static int bmpi_fio_ordered(MPI_File fh, void *buf, int count, MPI_Datatype dt, MPI_Status *st, int wr, const char *fn) {
    BFILE(f, fh);
    bdt *t = bmpi_dt(dt), *et = bmpi_dt(f->etype);
    long long n = (long long)count * t->size / (long long)et->size, before = 0, total = 0;
    MPI_Exscan(&n, &before, 1, MPI_LONG_LONG, MPI_SUM, f->comm);
    int r;
    MPI_Comm_rank(f->comm, &r);
    if (r == 0) before = 0;
    MPI_Allreduce(&n, &total, 1, MPI_LONG_LONG, MPI_SUM, f->comm);
    long long base = *f->shfp;
    MPI_Barrier(f->comm);
    int e = bmpi_fio(f, base + before, buf, count, dt, st, wr, fn, NULL);
    MPI_Barrier(f->comm);
    if (r == 0) *f->shfp = base + total;
    MPI_Barrier(f->comm);
    return e;
}
BF int MPI_File_write_ordered(MPI_File fh, const void *buf, int count, MPI_Datatype dt, MPI_Status *st) {
    return bmpi_fio_ordered(fh, (void *)buf, count, dt, st, 1, "MPI_File_write_ordered");
}
BF int MPI_File_read_ordered(MPI_File fh, void *buf, int count, MPI_Datatype dt, MPI_Status *st) {
    return bmpi_fio_ordered(fh, buf, count, dt, st, 0, "MPI_File_read_ordered");
}
#define BFIO_I(NAME, BASE, CONSTQ2)                                                                                      \
    BF int NAME(MPI_File fh, CONSTQ2 void *buf, int count, MPI_Datatype dt, MPI_Request *req) {                          \
        MPI_Status st;                                                                                                  \
        int e = BASE(fh, buf, count, dt, &st);                                                                          \
        bmpi_done_req(req);                                                                                             \
        BLOCK(); bmpi_rq(*req)->st = st; BUNLOCK();                                                                     \
        return e;                                                                                                       \
    }
#define BFIO_IAT(NAME, BASE, CONSTQ2)                                                                                    \
    BF int NAME(MPI_File fh, MPI_Offset off, CONSTQ2 void *buf, int count, MPI_Datatype dt, MPI_Request *req) {          \
        MPI_Status st;                                                                                                  \
        int e = BASE(fh, off, buf, count, dt, &st);                                                                     \
        bmpi_done_req(req);                                                                                             \
        BLOCK(); bmpi_rq(*req)->st = st; BUNLOCK();                                                                     \
        return e;                                                                                                       \
    }
BFIO_I(MPI_File_iread, MPI_File_read, )
BFIO_I(MPI_File_iwrite, MPI_File_write, const)
BFIO_I(MPI_File_iread_all, MPI_File_read_all, )
BFIO_I(MPI_File_iwrite_all, MPI_File_write_all, const)
BFIO_I(MPI_File_iread_shared, MPI_File_read_shared, )
BFIO_I(MPI_File_iwrite_shared, MPI_File_write_shared, const)
BFIO_IAT(MPI_File_iread_at, MPI_File_read_at, )
BFIO_IAT(MPI_File_iwrite_at, MPI_File_write_at, const)
BFIO_IAT(MPI_File_iread_at_all, MPI_File_read_at_all, )
BFIO_IAT(MPI_File_iwrite_at_all, MPI_File_write_at_all, const)
BF int MPI_File_seek(MPI_File fh, MPI_Offset off, int whence) {
    BFILE(f, fh);
    if (whence == MPI_SEEK_SET) f->pos = off;
    else if (whence == MPI_SEEK_CUR) f->pos += off;
    else { struct stat sb; fstat(f->fd, &sb); f->pos = (sb.st_size - f->disp) / (long long)bmpi_dt(f->etype)->size + off; }
    return 0;
}
BF int MPI_File_seek_shared(MPI_File fh, MPI_Offset off, int whence) {
    BFILE(f, fh);
    MPI_Barrier(f->comm);
    int r;
    MPI_Comm_rank(f->comm, &r);
    if (r == 0) {
        if (whence == MPI_SEEK_SET) *f->shfp = off;
        else if (whence == MPI_SEEK_CUR) *f->shfp += off;
        else { struct stat sb; fstat(f->fd, &sb); *f->shfp = (sb.st_size - f->disp) / (long long)bmpi_dt(f->etype)->size + off; }
    }
    MPI_Barrier(f->comm);
    return 0;
}
BF int MPI_File_get_position(MPI_File fh, MPI_Offset *off) {
    *off = 0; BFILE(f, fh); *off = f->pos; return 0; }
BF int MPI_File_get_position_shared(MPI_File fh, MPI_Offset *off) {
    *off = 0; BFILE(f, fh); *off = *f->shfp; return 0; }
BF int MPI_File_get_byte_offset(MPI_File fh, MPI_Offset off, MPI_Offset *disp) {
    *disp = 0;
    BFILE(f, fh);
    bdt *ft = bmpi_dt(f->ftype);
    long long s = off * (long long)bmpi_dt(f->etype)->size, tile = s / (long long)ft->size, within = s % (long long)ft->size;
    for (int k = 0; k < ft->nblk; k++) {
        long long bl = (long long)ft->blk[k].count * bbasic[ft->blk[k].basic].size;
        if (within < bl) { *disp = f->disp + tile * BEXT(ft) + ft->blk[k].disp + within; return 0; }
        within -= bl;
    }
    *disp = f->disp + tile * BEXT(ft);
    return 0;
}
BF int MPI_File_get_type_extent(MPI_File fh, MPI_Datatype dt, MPI_Aint *ext) {
    *ext = 0; *ext = 0; *ext = BEXT(bmpi_dt(dt)); return 0; }
BF int MPI_File_sync(MPI_File fh) { BFILE(f, fh); fsync(f->fd); MPI_Barrier(f->comm); return 0; }
BF int MPI_File_set_atomicity(MPI_File fh, int flag) { BFILE(f, fh); f->atomic = flag; MPI_Barrier(f->comm); return 0; }
BF int MPI_File_get_atomicity(MPI_File fh, int *flag) {
    *flag = 0; BFILE(f, fh); *flag = f->atomic; return 0; }
BF int MPI_File_set_errhandler(MPI_File fh, MPI_Errhandler eh) {
    if (fh == MPI_FILE_NULL) { b_file_default_eh = eh; return 0; }
    BFILE(f, fh);
    f->eh = eh;
    return 0;
}
BF int MPI_File_get_errhandler(MPI_File fh, MPI_Errhandler *eh) { *eh = MPI_ERRHANDLER_NULL;
    if (fh == MPI_FILE_NULL) { *eh = b_file_default_eh; return 0; }
    BFILE(f, fh);
    *eh = f->eh;
    return 0;
}
BF int MPI_File_create_errhandler(MPI_File_errhandler_function *fn, MPI_Errhandler *eh) {
    return MPI_Comm_create_errhandler((MPI_Comm_errhandler_function *)fn, eh);
}
BF int MPI_File_set_info(MPI_File fh, MPI_Info info) { return 0; }
BF int MPI_File_get_info(MPI_File fh, MPI_Info *info) { return MPI_Info_create(info); }

/* ------------------------------------------------------------------ sessions (MPI 4.0) */
BF int MPI_Session_init(MPI_Info info, MPI_Errhandler eh, MPI_Session *s) {
    BLOCK();
    bmpi_runtime_init(MPI_THREAD_MULTIPLE);
    BUNLOCK();
    *s = ++b_sessions;
    return 0;
}
BF int MPI_Session_finalize(MPI_Session *s) {
    if (b_sessions > 0) b_sessions--;
    *s = MPI_SESSION_NULL;
    return 0;
}
BF int MPI_Session_get_num_psets(MPI_Session s, MPI_Info info, int *n) { *n = 2; return 0; }
BF int MPI_Session_get_nth_pset(MPI_Session s, MPI_Info info, int n, int *len, char *name) {
    const char *p = n == 0 ? "mpi://WORLD" : "mpi://SELF";
    if (*len > 0) snprintf(name, *len, "%s", p);
    *len = (int)strlen(p) + 1;
    return 0;
}
BF int MPI_Session_get_pset_info(MPI_Session s, const char *pset, MPI_Info *info) {
    MPI_Info_create(info);
    char v[16];
    snprintf(v, sizeof v, "%d", strcmp(pset, "mpi://SELF") ? bnp : 1);
    MPI_Info_set(*info, "mpi_size", v);
    return 0;
}
BF int MPI_Group_from_session_pset(MPI_Session s, const char *pset, MPI_Group *g) {
    *g = MPI_GROUP_NULL;
    if (!strcmp(pset, "mpi://SELF")) { int me = bme; *g = bmpi_group_new(1, &me); return 0; }
    if (strcmp(pset, "mpi://WORLD")) BRAISE(MPI_COMM_WORLD, MPI_ERR_ARG, "unknown process set \"%s\"", pset);
    int *w = (int *)malloc(sizeof(int) * bnp);
    for (int i = 0; i < bnp; i++) w[i] = i;
    *g = bmpi_group_new(bnp, w);
    free(w);
    return 0;
}
BF int MPI_Comm_create_from_group(MPI_Group group, const char *tag, MPI_Info info, MPI_Errhandler eh, MPI_Comm *out) {
    *out = MPI_COMM_NULL;
    bgroup *g = bmpi_g(group);
    int me = bmpi_group_rank_of(g, bme);
    *out = MPI_COMM_NULL;
    if (me == MPI_UNDEFINED) return 0;
    unsigned h = 5381;
    for (const char *p = tag; *p; p++) h = h * 33 + (unsigned char)*p;
    int t = (int)(h & 0x0fffffff);
    BLOCK();
    int cid;
    if (me == 0) {
        cid = (int)bS->next_cid++;
        for (int i = 1; i < g->size; i++) bmpi_post_send(g->w[i], -2, bme, t, &cid, 1, bmpi_dt(MPI_INT), 0);
    } else {
        breq *r = bmpi_req_new(RQ_RECV);
        r->buf = &cid; r->count = 1; r->dt = MPI_INT; r->peer = g->w[0]; r->tag = t; r->ctx = -2; r->active = 1;
        bmpi_post_recv(r);
        bmpi_wait(bmpi_pred_req, r, "MPI_Comm_create_from_group: waiting for the group's first process");
        bmpi_req_free(r);
    }
    bcomm *x = bmpi_comm_alloc(cid, g->size, g->w);
    x->eh = eh ? eh : MPI_ERRORS_ARE_FATAL;
    *out = btab_add(&b_comms, x);
    BUNLOCK();
    return 0;
}

/* ------------------------------------------------------------------ odds and ends */
BF int MPI_Pcontrol(const int level, ...) { return 0; }
BF MPI_Fint MPI_Comm_c2f(MPI_Comm c) { return c; }
BF MPI_Comm MPI_Comm_f2c(MPI_Fint c) { return (MPI_Comm)c; }
BF MPI_Fint MPI_Type_c2f(MPI_Datatype c) { return c; }
BF MPI_Datatype MPI_Type_f2c(MPI_Fint c) { return (MPI_Datatype)c; }

#pragma GCC diagnostic pop
#endif /* BMPI_MPI_H */
