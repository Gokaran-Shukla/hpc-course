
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
