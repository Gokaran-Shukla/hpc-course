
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
