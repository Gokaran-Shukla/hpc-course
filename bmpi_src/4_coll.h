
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
