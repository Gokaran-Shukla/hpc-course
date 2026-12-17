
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
