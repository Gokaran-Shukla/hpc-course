---
title: "Concurrency Fundamentals: Threads, Races, Memory Models and Dependences"
part: Part I · Foundations of Parallel Computing
focus: ★★★ Core
time: 13 h
summary: The concepts underneath OpenMP and MPI. Processes versus threads and what they share; POSIX threads; race conditions and data races (and why a data race is undefined behaviour); mutual exclusion, lock granularity, deadlock and its four conditions, livelock and starvation; condition variables and the producer–consumer pattern; atomic operations and compare-and-swap; the C11 memory model, reordering, happens-before, acquire/release and relaxed ordering; data dependences (flow, anti, output), loop-carried dependences and dependence distance, and how to remove the removable ones; cache coherence and false sharing. Project - a thread pool with a bounded, thread-safe work queue.
---

OpenMP and MPI hide most of the low-level machinery, but every bug and every performance problem you'll meet in them is explained by the ideas in this module. A program with a data race gives different answers from run to run; a program with two locks taken in the wrong order hangs once a week; a loop that "obviously" can be parallel gives wrong results because iteration *i* reads what iteration *i − 1* wrote. Here we look at these ideas directly, with POSIX threads and C11 atomics, so that later `#pragma omp critical`, `reduction`, `MPI_Win_lock` and the rest are no mystery.

## 3.1 Processes and threads

A **process** is a running program with its own **address space** (its own memory: code, global data, heap, stack), its own open files, and one or more threads. Two processes do not see each other's memory unless they explicitly set up shared memory; they communicate by sending data (pipes, sockets, **MPI messages**).

A **thread** is a flow of execution inside a process. All threads of a process **share** the address space, so every global variable and every heap object is visible to all of them; each thread has only its own **registers**, **stack** (local variables) and thread-local storage.

| | Processes (MPI's model) | Threads (OpenMP's model) |
|---|---|---|
| Memory | separate address spaces | one shared address space |
| Communication | explicit messages | reads and writes of shared variables |
| Creating one | expensive (~100 µs, new page tables) | cheaper (~10 µs) |
| A crash | kills one process | kills the whole process (all threads) |
| Typical bug | deadlock, mismatched messages | data race |
| Scales to | many nodes | one node (shared memory) |

The difference is easy to see with `fork`, which creates a copy of the calling process:

```c
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int counter = 0;

int main(void) {
    pid_t pid = fork();                 /* now two processes run this code */
    if (pid == 0) {                     /* child */
        counter += 100;
        printf("child:  counter = %d\n", counter);
        return 0;
    }
    waitpid(pid, NULL, 0);              /* parent waits for the child to finish */
    printf("parent: counter = %d (the child changed its own copy)\n", counter);
    return 0;
}
```

The child's change is invisible to the parent: after `fork` each has its own copy of `counter`. Threads instead see the same variable:

```c
#include <stdio.h>
#include <pthread.h>

int counter = 0;

void *body(void *arg) {
    (void)arg;
    counter += 100;                     /* the one and only counter */
    return NULL;
}

int main(void) {
    pthread_t t;
    pthread_create(&t, NULL, body, NULL);
    pthread_join(t, NULL);              /* wait for the thread to finish */
    printf("main: counter = %d (the thread changed the shared variable)\n", counter);
    return 0;
}
```

:::quiz multi
Which of these are shared by all threads of one process?
- [x] Global variables
- [x] Objects allocated with `malloc`
- [ ] Local (automatic) variables of a function, for each call
- [ ] The register contents
- [x] Open file descriptors
> Each thread has its own stack, so each call's local variables belong to the thread making it (though a thread can still pass a pointer to one of them to another thread). Registers are per thread. Everything else is shared.
:::

## 3.2 POSIX threads in brief

OpenMP is usually implemented on top of POSIX threads (pthreads). The essentials:

```c norun
#include <pthread.h>
int pthread_create(pthread_t *t, const pthread_attr_t *attr,
                   void *(*fn)(void *), void *arg);    /* start fn(arg) in a new thread */
int pthread_join(pthread_t t, void **result);          /* wait for t to finish */
pthread_t pthread_self(void);                          /* the calling thread */
```

The thread function takes and returns a `void *`; pass a pointer to a per-thread structure for arguments and results:

```c
#include <stdio.h>
#include <pthread.h>

typedef struct { int id; long lo, hi; double partial; } Arg;

void *sum_range(void *p) {
    Arg *a = p;
    double s = 0;
    for (long i = a->lo; i < a->hi; i++) s += 1.0 / (i + 1);
    a->partial = s;                                 /* each thread writes only its own Arg */
    return NULL;
}

int main(void) {
    enum { T = 4 };
    const long n = 1000000;
    pthread_t th[T];
    Arg args[T];
    for (int t = 0; t < T; t++) {
        args[t] = (Arg){t, n * t / T, n * (t + 1) / T, 0};
        pthread_create(&th[t], NULL, sum_range, &args[t]);
    }
    double total = 0;
    for (int t = 0; t < T; t++) {
        pthread_join(th[t], NULL);                  /* after the join, its results are visible */
        total += args[t].partial;
    }
    printf("H(%ld) = %.10f\n", n, total);
    return 0;
}
```

This is exactly what `#pragma omp parallel for reduction(+:total)` does for you: divide the range, give each thread a private partial result, and combine them after the threads finish. One detail matters: we read `args[t].partial` *after* `pthread_join`. The join guarantees that everything the thread wrote is visible to the joining thread (section 3.7).

## 3.3 Race conditions and data races

A **race condition** is a bug where the result depends on the relative timing of threads. The classic example is a shared counter incremented by several threads. `count++` is not one operation but three: **load** count into a register, **add** one, **store** it back. If two threads load the same old value, one increment is lost:

:::figure Two threads increment a counter that holds 5; both read 5, both write 6, one increment is lost.
<svg viewBox="0 0 560 150" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12">
<text x="10" y="20" fill="currentColor" font-weight="bold">thread A</text>
<text x="10" y="120" fill="currentColor" font-weight="bold">thread B</text>
<g fill="#4c8bf5" opacity=".85"><rect x="90" y="8" width="90" height="22" rx="4"/><rect x="250" y="8" width="70" height="22" rx="4"/><rect x="390" y="8" width="90" height="22" rx="4"/></g>
<g fill="#f2a93b" opacity=".85"><rect x="140" y="108" width="90" height="22" rx="4"/><rect x="300" y="108" width="70" height="22" rx="4"/><rect x="450" y="108" width="90" height="22" rx="4"/></g>
<g fill="#fff" font-size="11"><text x="98" y="23">load 5</text><text x="258" y="23">5+1</text><text x="398" y="23">store 6</text><text x="148" y="123">load 5</text><text x="308" y="123">5+1</text><text x="458" y="123">store 6</text></g>
<text x="200" y="72" fill="currentColor">count in memory: 5 → 6 → 6   (should be 7)</text>
</svg>
:::

A **data race**, in the C11 (and C++, OpenMP, Java) sense, is more precise: two accesses to the same memory location, from different threads, **at least one of them a write**, **at least one of them not atomic**, and **not ordered** by synchronisation. A C program with a data race has **undefined behaviour**: not just "maybe a wrong value", but anything, because the compiler is allowed to assume races don't happen. For example, gcc at `-O2` often turns a loop `for (i...) count++;` into a single `count += n`, so the race seems to disappear in testing and reappears in production.

To see lost updates reliably we make every load and store a real memory access (C11 atomic loads and stores), yet the increment is still not atomic as a whole:

```c perf
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>

atomic_long count;

void *body(void *arg) {
    (void)arg;
    for (int i = 0; i < 1000000; i++) {
        long v = atomic_load_explicit(&count, memory_order_relaxed);   /* read */
        atomic_store_explicit(&count, v + 1, memory_order_relaxed);    /* write: not one step with the read */
    }
    return NULL;
}

int main(void) {
    pthread_t t[2];
    for (int i = 0; i < 2; i++) pthread_create(&t[i], NULL, body, NULL);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    printf("count = %ld (expected 2000000)\n", (long)count);
    return 0;
}
```

Run it a few times: the count is wrong, and different each time. Other common shapes of race conditions:

- **Check-then-act**: `if (!initialised) { init(); initialised = 1; }` executed by two threads can initialise twice. Use `pthread_once`, an atomic flag, or OpenMP `single`.
- **Read-modify-write** on anything: `x = x * 2`, `list->head = new_node`, `max = (v > max) ? v : max`.
- **Iterator invalidation**: one thread modifies a data structure (resizes an array, removes a node) while another traverses it.

The tools: **ThreadSanitizer** (`-fsanitize=thread`, Module 13) detects data races at run time; on the course's runner you can request it with `// gcc-flags: -fsanitize=thread -g`.

:::quiz multi
Which of these, executed concurrently by two threads on a shared `int x` with no synchronisation, are data races?
- [x] Both execute `x++`
- [x] One executes `x = 1`, the other `printf("%d", x)`
- [ ] Both execute `printf("%d", x)`
- [x] One executes `x = 1`, the other `x = 2`
- [ ] Both execute `atomic_fetch_add(&x, 1)` on an `atomic_int x`
> A data race needs at least one write and at least one non-atomic access. Two reads never race; two atomic operations never race (but can still form a higher-level race condition).
:::

:::quiz single
Why can a data race make a program behave in ways that no interleaving of its statements could explain?
- [ ] Because the CPU executes instructions at random
- [x] Because the language makes data races undefined behaviour, so the compiler (and hardware) may reorder, merge or eliminate accesses assuming no other thread interferes
- [ ] Because threads share registers
- [ ] It cannot: every racy execution corresponds to some interleaving
> For example, a loop waiting on a non-atomic flag `while (!done);` may be compiled into an infinite loop that reads `done` only once.
:::

## 3.4 Mutual exclusion and deadlock

A **critical section** is code that only one thread may execute at a time. A **mutex** (mutual-exclusion lock) protects it:

```c
#include <stdio.h>
#include <pthread.h>

long count = 0;
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

void *body(void *arg) {
    (void)arg;
    for (int i = 0; i < 1000000; i++) {
        pthread_mutex_lock(&lock);        /* only one thread at a time beyond this point */
        count++;
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}

int main(void) {
    pthread_t t[2];
    for (int i = 0; i < 2; i++) pthread_create(&t[i], NULL, body, NULL);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    printf("count = %ld\n", count);
    return 0;
}
```

The result is now always correct, but notice the cost: the two threads spend nearly all their time fighting over one lock, and the program is *slower* than one thread would be. **Lock contention** and the time spent inside critical sections are serial fractions in Amdahl's sense. Guidelines:

- Keep critical sections **short**: compute outside, lock only to publish.
- Better, **avoid sharing**: give each thread its own partial result and combine at the end (a reduction), as in the project of section 3.2.
- Choose the **granularity**: one global lock is simple but serialises everything; one lock per object (per bucket of a hash table, per account) allows parallelism but needs care.

**Deadlock** occurs when threads wait for each other in a cycle. Four conditions (Coffman, 1971) are necessary, and breaking any one prevents deadlock:

1. **Mutual exclusion**: resources can be held by only one thread.
2. **Hold and wait**: a thread holds one resource while waiting for another.
3. **No preemption**: resources can't be taken away.
4. **Circular wait**: a cycle of threads, each waiting for a resource held by the next.

The standard cure attacks circular wait: **always acquire locks in one global order** (for example by address or by an ID). A bank transfer that locks `from` then `to` deadlocks when one thread transfers A→B while another transfers B→A; locking the lower-numbered account first cannot. Other cures: `pthread_mutex_trylock` and back off (attacks hold-and-wait), or one coarser lock.

Related problems: **livelock** (threads keep reacting to each other and make no progress, like two people stepping aside in a corridor), and **starvation** (a thread never gets the lock because others always win). MPI programs deadlock too, without any locks: two processes that both wait to receive before sending (Module 15).

:::quiz multi
Thread 1 locks A then B; thread 2 locks B then A. Which changes prevent the possible deadlock?
- [x] Make both threads lock A before B
- [x] Replace the two locks by one lock protecting both resources
- [x] Use `trylock` for the second lock and, if it fails, release the first and retry
- [ ] Add a `sleep(1)` before the second lock
> Sleeping only changes the timing: the deadlock becomes rarer, not impossible. The first option removes circular wait, the second removes hold-and-wait between two locks, the third gives up held resources.
:::

:::exercise Lock ordering
`transfer` must lock both accounts before moving money. Locking `from` first deadlocks when two threads transfer in opposite directions. Rewrite `lock_both` so that the two locks are always taken in increasing order of `id` (and `unlock_both` in either order). The helper `lock` records the order of acquisitions so the tests can check it.
```c starter
#include <pthread.h>
typedef struct { int id; long balance; pthread_mutex_t m; } Account;

int lock_log[16], nlog = 0;
static void lock(Account *a) { lock_log[nlog++] = a->id; pthread_mutex_lock(&a->m); }

void lock_both(Account *from, Account *to) {
    lock(from);
    lock(to);
}
void unlock_both(Account *from, Account *to) {
    pthread_mutex_unlock(&from->m);
    pthread_mutex_unlock(&to->m);
}
void transfer(Account *from, Account *to, long amount) {
    lock_both(from, to);
    from->balance -= amount;
    to->balance += amount;
    unlock_both(from, to);
}
```
```c solution
#include <pthread.h>
typedef struct { int id; long balance; pthread_mutex_t m; } Account;

int lock_log[16], nlog = 0;
static void lock(Account *a) { lock_log[nlog++] = a->id; pthread_mutex_lock(&a->m); }

void lock_both(Account *from, Account *to) {
    Account *first = from->id < to->id ? from : to;     /* one global order: by id */
    Account *second = from->id < to->id ? to : from;
    lock(first);
    lock(second);
}
void unlock_both(Account *from, Account *to) {
    pthread_mutex_unlock(&from->m);                     /* releasing never blocks: any order */
    pthread_mutex_unlock(&to->m);
}
void transfer(Account *from, Account *to, long amount) {
    lock_both(from, to);
    from->balance -= amount;
    to->balance += amount;
    unlock_both(from, to);
}
```
```c tests
int main(void) {
    Account a = {1, 100, PTHREAD_MUTEX_INITIALIZER}, b = {2, 50, PTHREAD_MUTEX_INITIALIZER};
    transfer(&a, &b, 30);
    CHECK_INT(lock_log[0], 1);
    CHECK_INT(lock_log[1], 2);
    transfer(&b, &a, 10);                 /* the opposite direction must use the same order */
    CHECK_INT(lock_log[2], 1);
    CHECK_INT(lock_log[3], 2);
    CHECK_INT(a.balance, 80);
    CHECK_INT(b.balance, 70);
    return CM_DONE();
}
```
- **L8–L9** Pick the account with the smaller id as the one to lock first, whichever direction the money flows. Every thread now acquires any pair of locks in the same order, so a cycle of waiting threads is impossible: a thread holding account 2 never waits for account 1.
- **L10–L11** Acquire the locks in that order.
- **L13–L16** Unlocking needs no order, because releasing a lock never waits.
- **L17–L22** The transfer itself is unchanged. With the starter, thread 1 doing `transfer(&a, &b, …)` and thread 2 doing `transfer(&b, &a, …)` can each hold one lock and wait forever for the other.
:::

## 3.5 Condition variables: waiting for a condition

Often a thread must wait until something becomes true: a queue becomes non-empty, a phase finishes. Spinning in a loop that re-checks wastes a core. A **condition variable** lets a thread sleep until another thread signals it:

```c norun
pthread_mutex_lock(&m);
while (!condition)                 /* ALWAYS a while loop, never an if */
    pthread_cond_wait(&cv, &m);    /* atomically: unlock m and sleep; on wake-up, re-lock m */
/* here condition is true and we hold m */
pthread_mutex_unlock(&m);

/* the other thread */
pthread_mutex_lock(&m);
condition = 1;
pthread_cond_signal(&cv);          /* wake one waiter (pthread_cond_broadcast: all of them) */
pthread_mutex_unlock(&m);
```

The condition is always re-checked in a `while` loop, because (1) wake-ups can be **spurious** (allowed by POSIX), (2) another thread may have consumed the condition between the signal and the waiter re-acquiring the lock, and (3) with `broadcast`, several waiters wake for one event. This pattern, a mutex plus one or more condition variables protecting a shared state, is a **monitor**. The project builds the most important instance: a bounded **producer–consumer queue**, which is how thread pools, OpenMP task queues and MPI progress engines hand out work.

:::quiz single
Why must `pthread_cond_wait` be called in a `while` loop that re-checks the condition?
- [ ] Because `pthread_cond_wait` returns immediately the first time
- [x] Because the thread may wake up when the condition is not (or no longer) true: spurious wake-ups, or another thread consumed it first
- [ ] To keep the core busy
- [ ] Because the mutex is released permanently
> After waking, the thread re-acquires the mutex, but by then the state may have changed. Re-checking makes the code correct in every case.
:::

## 3.6 Atomic operations

Hardware provides instructions that perform a read-modify-write on one memory location **indivisibly**: increment, exchange, and the universal **compare-and-swap (CAS)**. C11 exposes them in `<stdatomic.h>`:

| Operation | Meaning (as one indivisible step) |
|---|---|
| `atomic_load(&x)`, `atomic_store(&x, v)` | read / write |
| `atomic_fetch_add(&x, v)` (also sub, and, or, xor) | `old = x; x = old + v; return old;` |
| `atomic_exchange(&x, v)` | `old = x; x = v; return old;` |
| `atomic_compare_exchange_strong(&x, &expected, desired)` | `if (x == expected) { x = desired; return 1; } else { expected = x; return 0; }` |

An atomic increment is much cheaper than a mutex for a single variable (tens of nanoseconds under contention, a few without), but it is still a **serialisation point**: every core must get exclusive ownership of the cache line in turn. A million atomic increments of one counter by many threads are slow; a million private increments followed by one atomic add each are fast.

CAS lets you build any atomic update in a loop: read the old value, compute the new one, and install it only if nobody changed the variable meanwhile; otherwise retry.

```c
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>

_Atomic double best = -1e300;          /* atomic maximum of doubles: no fetch_max exists, so use CAS */

void update_max(double v) {
    double old = atomic_load(&best);
    while (v > old && !atomic_compare_exchange_weak(&best, &old, v))
        ;                              /* on failure, old now holds the current value: re-test */
}

void *body(void *arg) {
    long id = (long)arg;
    for (int i = 0; i < 100000; i++) update_max((double)((i * 7919 + id * 104729) % 1000003));
    return NULL;
}

int main(void) {
    pthread_t t[4];
    for (long i = 0; i < 4; i++) pthread_create(&t[i], NULL, body, (void *)i);
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    printf("max = %.0f\n", atomic_load(&best));
    return 0;
}
```

`compare_exchange_weak` may fail spuriously (on some architectures), which is fine inside a loop. Data structures built only from atomics are **lock-free**: some thread always makes progress even if others are suspended. They are subtle (the **ABA problem**: a value changes from A to B and back to A, and a CAS wrongly succeeds), so in HPC code prefer the higher-level constructs of OpenMP and MPI.

:::quiz single
Four threads each perform `atomic_fetch_add(&c, 1)` 10⁶ times on the same counter. Which statement is true?
- [ ] The result may be less than 4·10⁶
- [x] The result is exactly 4·10⁶, but the threads contend for the counter's cache line, so it is much slower than private counting
- [ ] Atomics are free, so it is as fast as one thread counting to 10⁶
- [ ] It deadlocks
> Atomic operations are correct, but they serialise on the cache line holding the counter.
:::

:::exercise An atomic counter
`increment` is called by four threads, a million times each. The starter reads the counter and writes it back with separate atomic operations, so increments are lost. Make the increment atomic as a whole.
```c starter
#include <stdatomic.h>
#include <pthread.h>
atomic_long counter;

void increment(void) {
    long v = atomic_load(&counter);
    atomic_store(&counter, v + 1);
}
```
```c solution
#include <stdatomic.h>
#include <pthread.h>
atomic_long counter;

void increment(void) {
    atomic_fetch_add(&counter, 1);       /* read, add and write as one indivisible operation */
}
```
```c tests
static void *body(void *arg) {
    (void)arg;
    for (int i = 0; i < 1000000; i++) increment();
    return NULL;
}
int main(void) {
    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, body, NULL);
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    CHECK_INT(atomic_load(&counter), 4000000);
    return CM_DONE();
}
```
- **L6** Each atomic load and each atomic store in the starter is indivisible on its own, but another thread can run between them, so two threads can read the same value and both store value + 1. `atomic_fetch_add` performs the whole read-modify-write as one hardware operation (on x86, a `lock xadd` instruction), so no increment can be lost. In OpenMP the same is `#pragma omp atomic` before `counter++` (Module 7).
:::

## 3.7 Memory models: what one thread sees of another's writes

You might expect that memory operations happen in program order and that a write is immediately visible to all threads (**sequential consistency**). Real systems don't work that way:

- **Compilers** reorder, merge and remove loads and stores, keep variables in registers, and hoist loads out of loops, provided a single thread can't tell the difference.
- **Processors** execute out of order and buffer stores: on x86, a store can be delayed in a **store buffer** while later loads proceed (store→load reordering); ARM and POWER reorder much more.

So in this code, the consumer might see `ready == 1` and still read the old `data`:

```c norun
int data = 0, ready = 0;          /* plain variables: WRONG */
/* producer */                     /* consumer */
data = 42;                         while (!ready) ;      /* may spin forever: the load can be hoisted */
ready = 1;                         printf("%d", data);   /* may print 0 */
```

The **C11 memory model** defines when one thread's writes are guaranteed visible to another. The key relation is **happens-before**: if a write *happens before* a read of the same location, the read sees it (or something later). Happens-before is created by **synchronisation**:

- unlocking a mutex happens before any later lock of the same mutex;
- `pthread_create` happens before the new thread starts; a thread's end happens before `pthread_join` returns;
- a **release** store to an atomic happens before an **acquire** load that reads the stored value (**synchronises-with**);
- in OpenMP: barriers, the start and end of parallel regions, critical sections, locks, `flush`, and atomics with release/acquire semantics; in MPI: a message's send happens before the matching receive completes.

The correct version of the example uses an atomic flag with release/acquire ordering:

```c
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>

int data = 0;                     /* ordinary variable, published by the flag */
atomic_int ready = 0;

void *producer(void *arg) {
    (void)arg;
    data = 42;                                                   /* 1 */
    atomic_store_explicit(&ready, 1, memory_order_release);      /* 2: everything before is published */
    return NULL;
}
void *consumer(void *arg) {
    (void)arg;
    while (!atomic_load_explicit(&ready, memory_order_acquire))  /* 3: sees 2, so sees 1 too */
        ;
    printf("data = %d\n", data);                                 /* 4: guaranteed 42 */
    return NULL;
}
int main(void) {
    pthread_t p, c;
    pthread_create(&c, NULL, consumer, NULL);
    pthread_create(&p, NULL, producer, NULL);
    pthread_join(p, NULL);
    pthread_join(c, NULL);
    return 0;
}
```

The memory orders, from strongest to weakest:

| Order | Guarantee | Use |
|---|---|---|
| `memory_order_seq_cst` (default) | all such operations appear in one global order consistent with every thread's program order | the safe default |
| `memory_order_acq_rel` / `release` / `acquire` | a release store and an acquire load that reads it create happens-before | publishing data through a flag, locks |
| `memory_order_relaxed` | atomicity only, no ordering of other memory | counters, statistics |

Two rules of thumb: **`volatile` is not for threads** in C (it prevents some compiler optimisations but gives no atomicity and no ordering between threads); and if you use OpenMP or MPI correctly (barriers, critical, atomic, reductions, messages), they insert the necessary synchronisation for you. Module 7 covers OpenMP's version of this model (the *flush* and the implied synchronisation points).

:::quiz single
In the release/acquire example, what guarantees that the consumer prints 42?
- [ ] The producer thread was created after the consumer
- [ ] `data` is a global variable
- [x] The acquire load that reads the value written by the release store synchronises with it, so the write to `data` happens before the read of `data`
- [ ] x86 never reorders memory operations
> Without release/acquire (or a lock), nothing orders the write of `data` before the consumer's read, even though `ready` is written later in program order.
:::

:::quiz multi
Which of these establish a happens-before relation between thread A's writes and thread B's later reads?
- [x] A unlocks mutex m, then B locks m
- [x] B calls `pthread_join` on A
- [x] A does a release store to atomic flag f, B does an acquire load of f that reads A's value
- [ ] A writes a `volatile int` and B reads it
- [x] A and B both pass an OpenMP barrier
> `volatile` provides no inter-thread ordering in C. The other four are synchronisation operations.
:::

:::exercise Is it a data race?
Two memory accesses are described by an `Access` (the thread, the address, whether it is a write, whether it is atomic). Write `int data_race(Access x, Access y, int ordered)` returning 1 if the two accesses form a data race, where `ordered` is 1 when synchronisation orders them (one happens before the other).
```c starter
typedef struct { int thread; long addr; int is_write; int is_atomic; } Access;

int data_race(Access x, Access y, int ordered) {
    return x.addr == y.addr && (x.is_write && y.is_write);
}
```
```c solution
typedef struct { int thread; long addr; int is_write; int is_atomic; } Access;

int data_race(Access x, Access y, int ordered) {
    if (x.thread == y.thread) return 0;              /* one thread: program order orders them */
    if (x.addr != y.addr) return 0;                  /* different locations never conflict */
    if (!x.is_write && !y.is_write) return 0;        /* two reads don't conflict */
    if (x.is_atomic && y.is_atomic) return 0;        /* atomic accesses never race */
    return !ordered;                                 /* conflicting and unsynchronised: a race */
}
```
```c tests
int main(void) {
    Access w1 = {1, 100, 1, 0}, r2 = {2, 100, 0, 0}, w2 = {2, 100, 1, 0}, r1 = {1, 100, 0, 0};
    CHECK_INT(data_race(w1, r2, 0), 1);                 /* write vs read, unsynchronised */
    CHECK_INT(data_race(w1, w2, 0), 1);
    CHECK_INT(data_race(w1, r2, 1), 0);                 /* ordered by a lock or a join */
    CHECK_INT(data_race(r1, r2, 0), 0);                 /* two reads */
    CHECK_INT(data_race(w1, r1, 0), 0);                 /* the same thread */
    Access aw1 = {1, 100, 1, 1}, ar2 = {2, 100, 0, 1};
    CHECK_INT(data_race(aw1, ar2, 0), 0);               /* both atomic */
    CHECK_INT(data_race(aw1, r2, 0), 1);                /* only one atomic: still a race */
    Access w3 = {3, 200, 1, 0};
    CHECK_INT(data_race(w1, w3, 0), 0);                 /* different addresses */
    return CM_DONE();
}
```
- **L4** Within one thread, accesses are ordered by program order: no race.
- **L5** Accesses to different locations never conflict.
- **L6** At least one must be a write; the starter required *both* to be writes and missed write–read races, the most common kind.
- **L7** If both accesses are atomic, there is no data race (though there can be a higher-level race condition). If only one is atomic, it's still a race: the non-atomic side is unprotected.
- **L8** Conflicting accesses race exactly when no synchronisation orders them.
:::

## 3.8 Data dependences: which loops can run in parallel?

To parallelise a loop, its iterations must be executable in any order. **Dependences** say when they can't. Two statements (or iterations) that access the same location, at least one of them writing, have a dependence:

| Kind | Pattern | Also called | Removable? |
|---|---|---|---|
| **Flow** | write, then read (`a = …; … = a`) | true dependence, RAW | no: a genuine flow of data |
| **Anti** | read, then write (`… = a; a = …`) | WAR | yes: rename / copy |
| **Output** | write, then write (`a = …; a = …`) | WAW | yes: privatise |

A dependence is **loop-carried** if it connects different iterations, and its **distance** is how many iterations apart they are. A loop can be run in parallel (each iteration independent) only if it has **no loop-carried dependences** (after removing the removable ones).

```c norun
for (i = 1; i < n; i++) a[i] = a[i - 1] + b[i];   /* flow, distance 1: a prefix sum, not parallel as written */
for (i = 0; i < n - 1; i++) a[i] = a[i + 1] * 2;  /* anti, distance 1: parallel if we read from a copy of a */
for (i = 0; i < n; i++) { t = b[i] * 2; c[i] = t + 1; }   /* output dep on t: privatise t (OpenMP private) */
for (i = 0; i < n; i++) s += a[i];                /* flow on s, but a reduction: parallel with reduction(+:s) */
for (i = 0; i < n; i++) a[idx[i]] += 1;           /* unknown: depends on whether idx has repeated values */
for (i = 0; i < n; i++) a[i] = a[i] * b[i];       /* same element in the same iteration: not loop-carried, parallel */
```

Common transformations that remove dependences:

- **Privatisation**: a scalar written and then read within each iteration (a temporary) gets a private copy per thread (OpenMP `private`, or declare it inside the loop).
- **Reduction**: an associative update `s = s ⊕ x` gets a private partial result per thread, combined at the end (OpenMP `reduction`, `MPI_Reduce`). Floating-point addition is not exactly associative, so the result can change in the last bits.
- **Induction variable substitution**: `j += 2` inside the loop is replaced by `j = j0 + 2*i`.
- **Renaming / copying**: anti dependences disappear if the reads come from a copy (`a_new[i] = f(a_old[…])`, the double-buffering of every stencil code).
- **Algorithm change**: a prefix sum (flow distance 1) is not parallel as written, but parallel scan algorithms exist (Module 2's work–span table).

:::quiz multi
Which loops can be parallelised as written (iterations executed in any order), possibly with `private` or `reduction`?
- [x] `for (i = 0; i < n; i++) c[i] = a[i] + b[i];`
- [ ] `for (i = 1; i < n; i++) a[i] = a[i-1] * 2;`
- [x] `for (i = 0; i < n; i++) { double t = sqrt(a[i]); b[i] = t * t; }`
- [x] `for (i = 0; i < n; i++) m = a[i] > m ? a[i] : m;` (with a max reduction)
- [ ] `for (i = 0; i < n-1; i++) a[i+1] = a[i] + b[i];`
> The second and last carry a flow dependence of distance 1. The fourth is a reduction (max is associative).
:::

:::exercise Classify a dependence
In the loop `for (i = …) A[i + w] = f(A[i + r]);`, iteration *i* writes `A[i+w]` and reads `A[i+r]`. Write `int dep_kind(int w, int r, int *distance)` returning 0 if there is no loop-carried dependence, 1 for a flow dependence, 2 for an anti dependence, and storing the distance (iterations apart, positive) in `*distance` (0 when there's none). Iterations run in increasing order of *i*.
```c starter
int dep_kind(int w, int r, int *distance) {
    *distance = w - r;
    if (w > r) return 2;
    if (w < r) return 1;
    return 0;
}
```
```c solution
int dep_kind(int w, int r, int *distance) {
    if (w > r) { *distance = w - r; return 1; }   /* a later iteration reads what this one wrote: flow */
    if (w < r) { *distance = r - w; return 2; }   /* a later iteration overwrites what this one read: anti */
    *distance = 0;                                /* same element in the same iteration only */
    return 0;
}
```
```c tests
int main(void) {
    int d;
    CHECK_INT(dep_kind(0, -1, &d), 1);  CHECK_INT(d, 1);     /* a[i] = f(a[i-1]): flow, distance 1 */
    CHECK_INT(dep_kind(0, 1, &d), 2);   CHECK_INT(d, 1);     /* a[i] = f(a[i+1]): anti, distance 1 */
    CHECK_INT(dep_kind(3, 0, &d), 1);   CHECK_INT(d, 3);     /* a[i+3] = f(a[i]) */
    CHECK_INT(dep_kind(0, 0, &d), 0);   CHECK_INT(d, 0);     /* a[i] = f(a[i]): parallel */
    CHECK_INT(dep_kind(-2, 2, &d), 2);  CHECK_INT(d, 4);
    return CM_DONE();
}
```
- **L2** Iteration *i* writes element *i + w*. Iteration *j* reads element *j + r*; the same element when *j = i + (w − r)*. If *w > r*, that *j* is later than *i*: a later iteration reads a value written earlier, a **flow** dependence of distance *w − r*. The starter had the two kinds swapped and returned a negative distance.
- **L3** If *w < r*, the reading iteration comes *before* the writing one: iteration *i* reads element *i + r*, which iteration *i + (r − w)* later overwrites. That is an **anti** dependence, removable by reading from a copy of the array.
- **L4–L5** If *w = r*, each iteration reads and writes only its own element: no loop-carried dependence, the loop is parallel.
:::

## 3.9 Cache coherence and false sharing

Each core has private caches, so the same memory line can have copies in several caches. **Cache coherence** protocols (MESI and variants) keep them consistent: before a core writes a line, all other copies are invalidated. This happens per **cache line** (64 bytes on most CPUs), not per variable.

Consequently, two threads that write **different variables in the same cache line** keep invalidating each other's copy, and the line ping-pongs between cores: **false sharing**. Nothing is logically shared, yet performance can drop by 10× or more. Typical culprit: an array of per-thread counters, `long sum[NTHREADS]`, updated in a hot loop. Fixes: accumulate in a local variable and write once at the end; or pad each element to its own line (`_Alignas(64)` or a struct with padding). Module 9 measures this in detail.

:::widget falseshare
:::

:::quiz single
Eight threads each increment their own element of `long count[8]` 10⁸ times. Why is this much slower than eight separate local counters?
- [ ] The increments race and must be retried
- [x] All eight counters share one 64-byte cache line, which is invalidated in the other cores on every write (false sharing)
- [ ] Arrays are slower than scalars
- [ ] The compiler inserts locks
> There is no data race (different elements), but the coherence protocol works per line.
:::

:::exercise Private histograms
`histogram` counts how many values of `x[0..n-1]` fall in each of `B` bins, using `T` threads. To avoid races and contention, each thread fills a **private** histogram `priv[t][…]` for its slice of the data; the main thread merges them after joining. The starter's merge is wrong. Fix it.
```c starter
#include <pthread.h>
#include <string.h>
enum { T = 4, B = 8 };
typedef struct { const int *x; long lo, hi; long *bins; } Job;

static void *fill(void *p) {
    Job *j = p;
    for (long i = j->lo; i < j->hi; i++) j->bins[j->x[i]]++;
    return NULL;
}
void histogram(const int *x, long n, long out[B]) {
    long priv[T][B];
    memset(priv, 0, sizeof priv);
    pthread_t th[T]; Job jobs[T];
    for (int t = 0; t < T; t++) {
        jobs[t] = (Job){x, n * t / T, n * (t + 1) / T, priv[t]};
        pthread_create(&th[t], NULL, fill, &jobs[t]);
    }
    for (int t = 0; t < T; t++) pthread_join(th[t], NULL);
    for (int b = 0; b < B; b++) {
        out[b] = 0;
        for (int t = 1; t < T; t++) out[b] += priv[t][b];
    }
}
```
```c solution
#include <pthread.h>
#include <string.h>
enum { T = 4, B = 8 };
typedef struct { const int *x; long lo, hi; long *bins; } Job;

static void *fill(void *p) {
    Job *j = p;
    for (long i = j->lo; i < j->hi; i++) j->bins[j->x[i]]++;    /* only this thread's private bins */
    return NULL;
}
void histogram(const int *x, long n, long out[B]) {
    long priv[T][B];
    memset(priv, 0, sizeof priv);
    pthread_t th[T]; Job jobs[T];
    for (int t = 0; t < T; t++) {
        jobs[t] = (Job){x, n * t / T, n * (t + 1) / T, priv[t]};
        pthread_create(&th[t], NULL, fill, &jobs[t]);
    }
    for (int t = 0; t < T; t++) pthread_join(th[t], NULL);   /* joins make the private results visible */
    for (int b = 0; b < B; b++) {
        out[b] = 0;
        for (int t = 0; t < T; t++) out[b] += priv[t][b];   /* merge every thread's histogram */
    }
}
```
```c tests
int main(void) {
    enum { N = 100003 };
    static int x[N];
    long expect[B] = {0}, got[B];
    for (long i = 0; i < N; i++) { x[i] = (int)((i * 2654435761u) % B); expect[x[i]]++; }
    histogram(x, N, got);
    for (int b = 0; b < B; b++) CHECK_INT(got[b], expect[b]);
    long total = 0;
    for (int b = 0; b < B; b++) total += got[b];
    CHECK_INT(total, N);
    return CM_DONE();
}
```
- **L6–L9** Each thread counts its slice into its own row of `priv`, so no two threads write the same counter: no race, no atomics. (The rows of `priv` are 64 bytes each, so here each row is even close to its own cache line; with smaller rows, false sharing could appear.)
- **L11–L18** Divide the data into `T` nearly equal contiguous slices, the same block distribution as Module 1, and start a thread per slice.
- **L19** Joining all threads guarantees that their writes to `priv` are visible to the main thread.
- **L20–L23** The merge must add the histograms of **all** threads, starting at `t = 0`; the starter skipped thread 0's slice and lost a quarter of the data. This private-then-merge pattern is exactly what OpenMP's array reductions (`reduction(+:bins[:B])`) do for you.
:::

## Review quiz

:::quiz single
A program forks into two processes with `fork()`, and each process starts 4 threads. How many separate address spaces are there?
- [ ] 8
- [x] 2
- [ ] 10
- [ ] 1
> Each process has one address space shared by all its threads.
:::

:::quiz multi
Which statements about deadlock are true?
- [x] It requires a cycle of threads each waiting for a resource held by the next
- [x] Acquiring locks in one global order prevents it
- [ ] It can only happen with at least three threads
- [x] Two MPI processes that both call a blocking receive before sending can deadlock, without any locks
> Two threads suffice (A holds X and waits for Y, B holds Y and waits for X). Message passing has the same circular-wait structure.
:::

:::quiz single
Which loop has a loop-carried **anti** dependence?
- [ ] `for (i = 1; i < n; i++) a[i] = a[i-1] + 1;`
- [x] `for (i = 0; i < n-1; i++) a[i] = a[i+1] + 1;`
- [ ] `for (i = 0; i < n; i++) a[i] = a[i] + 1;`
- [ ] `for (i = 0; i < n; i++) b[i] = a[i] + 1;`
> Iteration i reads a[i+1] before iteration i+1 writes it: read-then-write, an anti dependence of distance 1. The first loop is a flow dependence; the last two have none carried.
:::

:::quiz multi
Which are valid reasons to prefer a reduction (private partial results combined at the end) over an atomic update of one shared variable in every iteration?
- [x] Far fewer synchronised operations
- [x] No contention for one cache line during the loop
- [ ] Reductions give bit-identical floating-point results for any thread count
- [x] The loop body becomes free of shared writes, which also helps vectorisation
> The order of combining partial sums depends on the thread count, so floating-point results can differ in the last bits.
:::

## Challenge questions

1. **The broken singleton.** Several threads call `get_table()`, which does `if (table == NULL) table = build_table(); return table;`. List everything that can go wrong and give two correct versions.

:::answer Answer
Problems: (1) two threads can both see `NULL` and both build the table: wasted work, a memory leak, and possibly two different tables in use. (2) Worse, it's a data race on `table`: a thread might see the pointer non-NULL before the table's contents (written inside `build_table`) are visible to it, and read garbage; the compiler and CPU are allowed to make the pointer store visible before the stores that filled the table.

Correct versions: (a) `pthread_once(&once, init)` where `init` builds the table, the standard and simplest solution; (b) a mutex around the check and the build (correct but takes the lock every call); (c) "double-checked locking" done properly with atomics: `T *p = atomic_load_explicit(&table, memory_order_acquire); if (!p) { lock; p = atomic_load_explicit(&table, memory_order_relaxed); if (!p) { p = build_table(); atomic_store_explicit(&table, p, memory_order_release); } unlock; } return p;`. The release store publishes the contents together with the pointer, the acquire load guarantees a reader that sees the pointer also sees the contents. In OpenMP, building it before the parallel region or inside a `single` construct is simplest.
:::

2. **Is this loop parallel?** `for (i = 0; i < n; i++) a[2*i] = a[2*i + 1] + 1;` and `for (i = 0; i < n; i++) a[i] = a[n - 1 - i] + 1;`. Which can be parallelised, and how?

:::answer Answer
First loop: iteration *i* writes the even element 2i and reads the odd element 2i + 1. No iteration ever writes an odd element, so no element is both read by one iteration and written by another: **no dependence, parallel as written**.

Second loop: iteration *i* writes `a[i]` and reads `a[n−1−i]`. Iterations *i* and *n−1−i* form pairs: for *i < n/2*, iteration *i* reads `a[n−1−i]` before iteration *n−1−i* writes it (an anti dependence), and iteration *n−1−i* later reads `a[i]`, which iteration *i* wrote (a flow dependence). The result of the serial loop: the first half gets old values from the second half + 1, and the second half gets the *new* first-half values + 1. Running in parallel would change which values are read: **not parallel as written**. Making it parallel requires reproducing those semantics, e.g. first `for i < n/2: a[i] = a[n−1−i] + 1` (parallel: reads only the untouched second half), then `for i ≥ n/2: a[i] = a[n−1−i] + 1` (parallel: reads only the already-updated first half). If n is odd, the middle element reads itself, which is fine in either phase.
:::

3. **Why is the mutex version slower than one thread?** In section 3.4, two threads incrementing a mutex-protected counter take longer than one thread doing all the increments. Explain the costs involved, and estimate the time per increment if a contended lock transfer between cores costs about 100 ns.

:::answer Answer
With one thread, the lock is always free and cached: lock and unlock are cheap atomic instructions on a line in its own L1 (perhaps 10–20 ns per iteration, dominated by the two atomic instructions). With two threads, both hammer the same lock: each acquisition usually finds the lock's cache line in the other core's cache, so it must be transferred (≈100 ns), and when the lock is held, the waiter spins or goes to sleep in the kernel (futex), which costs microseconds. The counter itself also moves between cores. At ≈100–200 ns per increment, 2·10⁶ increments take 0.2–0.4 s, several times the one-thread time, and there is no parallelism at all because the critical section *is* the whole loop. The fix is to remove sharing: private counters added once at the end (a reduction).
:::

4. **A spin-wait that never ends.** `int done = 0;` thread A runs `while (!done) {}` and thread B later sets `done = 1`. On some compilers at -O2, A loops forever. Why, and what are the correct fixes?

:::answer Answer
`done` is a plain `int` and the loop body doesn't modify it or call any function that might, so, assuming no data races (as the language allows), the compiler concludes `done` can't change during the loop. It loads it once and compiles `if (!done) for (;;);`. Fixes: make it an atomic (`atomic_int done`, loaded with `atomic_load`, acquire order if it publishes data); or wait with a condition variable (no busy waiting); in OpenMP, use `#pragma omp atomic read` / `write` with appropriate memory semantics, or better, a barrier or task dependence. `volatile` would make the loop re-read `done`, but provides no ordering for other data, so it isn't a correct fix for publication.
:::

## Plan your project: a thread pool with a work queue

Build `pool.c`: a fixed set of worker threads that take tasks from a **bounded, thread-safe queue**, used to count the primes below 1.5 million in chunks of 10 000. This pattern (a pool of workers pulling from a queue) underlies OpenMP's `dynamic` schedule and its task scheduler, and the manager–worker programs of MPI (Module 25).

**Requirements**

1. A `Queue` type holding `Task` records (`lo`, `hi`) in a circular buffer of fixed capacity, with `q_push` (blocks while full), `q_pop` (blocks while empty; returns 0 when the queue is closed and drained) and `q_close`.
2. Workers loop: pop a task, count primes in its range by trial division, add the count to a shared total, repeat until `q_pop` returns 0.
3. The main thread starts the workers, pushes all tasks, closes the queue and joins the workers.
4. Report the count, the time for 1, 2 and 4 workers (best of 2), the speedup, and how many tasks each worker processed.

**Design decisions**

- *Synchronisation*: one mutex for the queue state, and two condition variables, `not_empty` (consumers wait on it) and `not_full` (the producer waits on it).
- *Termination*: without a `closed` flag, idle workers would wait forever for tasks that never come. Closing must wake **all** waiters (`broadcast`), each of which then sees the queue empty and closed.
- *Result accumulation*: count privately within a task and update the shared total once per task with an atomic add, so the shared update is rare.
- *Chunk size*: trial division costs grow with n, so later chunks are more expensive. Taking tasks from a queue balances this automatically (dynamic load balancing); a static split into 2 halves would leave one thread with much more work.
- *Testing*: compile with `-fsanitize=thread` (add `// gcc-flags: -fsanitize=thread -g` on the runner) to confirm there are no data races.

**Milestones**: (1) the queue, tested single-threaded (push a few tasks, pop them, check order and the closed behaviour); (2) one worker; (3) several workers and timing; (4) task counts per worker; (5) ThreadSanitizer clean.

**Pitfalls**: using `if` instead of `while` around `pthread_cond_wait`; signalling `not_empty` without holding the lock *and* without changing state under the lock (lost wake-ups); forgetting to wake all workers on close; reading the shared total before joining the workers.

**Extensions**: compare with an OpenMP version (`#pragma omp parallel for schedule(dynamic, 10000) reduction(+:count)`, one line); measure the effect of chunk size (1 000, 10 000, 100 000) and explain it with load balance and overhead; make the queue grow when full instead of blocking; let workers push new tasks (a work-stealing design, as in OpenMP tasks).

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <omp.h>

/* ---- a bounded, thread-safe queue of work items (ranges of numbers to test) ---- */
typedef struct { long lo, hi; } Task;
typedef struct {
    Task *buf; int cap, head, tail, count;
    int closed;                                  /* no more tasks will be pushed */
    pthread_mutex_t m;
    pthread_cond_t not_empty, not_full;
} Queue;

static void q_init(Queue *q, int cap) {
    q->buf = malloc(cap * sizeof(Task)); q->cap = cap;
    q->head = q->tail = q->count = 0; q->closed = 0;
    pthread_mutex_init(&q->m, NULL);
    pthread_cond_init(&q->not_empty, NULL); pthread_cond_init(&q->not_full, NULL);
}
static void q_push(Queue *q, Task t) {
    pthread_mutex_lock(&q->m);
    while (q->count == q->cap) pthread_cond_wait(&q->not_full, &q->m);   /* wait for space */
    q->buf[q->tail] = t; q->tail = (q->tail + 1) % q->cap; q->count++;
    pthread_cond_signal(&q->not_empty);                                  /* wake one consumer */
    pthread_mutex_unlock(&q->m);
}
static int q_pop(Queue *q, Task *t) {            /* returns 0 when the queue is closed and empty */
    pthread_mutex_lock(&q->m);
    while (q->count == 0 && !q->closed) pthread_cond_wait(&q->not_empty, &q->m);
    if (q->count == 0) { pthread_mutex_unlock(&q->m); return 0; }
    *t = q->buf[q->head]; q->head = (q->head + 1) % q->cap; q->count--;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->m);
    return 1;
}
static void q_close(Queue *q) {
    pthread_mutex_lock(&q->m);
    q->closed = 1;
    pthread_cond_broadcast(&q->not_empty);       /* wake every waiting consumer */
    pthread_mutex_unlock(&q->m);
}

/* ---- the work: count primes in [lo, hi) by trial division (cost grows with n) ---- */
static int is_prime(long n) {
    if (n < 2) return 0;
    for (long d = 2; d * d <= n; d++) if (n % d == 0) return 0;
    return 1;
}
static Queue q;
static atomic_long total;                        /* shared result, updated once per task */
static atomic_int tasks_done[16];

static void *worker(void *arg) {
    int id = (int)(long)arg;
    Task t;
    while (q_pop(&q, &t)) {
        long local = 0;                          /* accumulate privately, publish once */
        for (long n = t.lo; n < t.hi; n++) local += is_prime(n);
        atomic_fetch_add(&total, local);
        atomic_fetch_add(&tasks_done[id], 1);
    }
    return NULL;
}

static double run(int nworkers, long N, long chunk) {
    q_init(&q, 64);
    atomic_store(&total, 0);
    for (int i = 0; i < 16; i++) atomic_store(&tasks_done[i], 0);
    pthread_t th[16];
    double t0 = omp_get_wtime();
    for (int i = 0; i < nworkers; i++) pthread_create(&th[i], NULL, worker, (void *)(long)i);
    for (long lo = 0; lo < N; lo += chunk) q_push(&q, (Task){lo, lo + chunk < N ? lo + chunk : N});
    q_close(&q);
    for (int i = 0; i < nworkers; i++) pthread_join(th[i], NULL);
    double dt = omp_get_wtime() - t0;
    free(q.buf);
    return dt;
}

int main(void) {
    const long N = 1500000, chunk = 10000;
    double t1 = 0;
    for (int w = 1; w <= 4; w *= 2) {
        double best = 1e30;
        for (int rep = 0; rep < 2; rep++) { double t = run(w, N, chunk); if (t < best) best = t; }
        if (w == 1) t1 = best;
        printf("%d worker(s): %ld primes below %ld in %.1f ms, speedup %.2f, tasks per worker:",
               w, atomic_load(&total), N, best * 1e3, t1 / best);
        for (int i = 0; i < w; i++) printf(" %d", atomic_load(&tasks_done[i]));
        printf("\n");
    }
    return 0;
}
```
- **L8** A task is a half-open range of numbers to test.
- **L9–L14** The queue: a circular buffer (`head` is the next slot to read, `tail` the next to write, `count` the number of items), a `closed` flag, the mutex protecting all of these, and the two condition variables.
- **L16–L21** Initialisation of the buffer, indices and synchronisation objects.
- **L22–L28** `q_push`: lock; while the buffer is full, sleep on `not_full` (the `while` re-checks after every wake-up); store the task at `tail` and advance it modulo the capacity; signal `not_empty` because a consumer may be waiting for exactly this item; unlock.
- **L29–L37** `q_pop`: lock; sleep while there is nothing to take **and** more may come. Leaving the loop means either an item is available or the queue is closed; if it's empty (L32), it must be closed and drained: return 0. Otherwise take the item at `head`, signal `not_full` because the producer may be waiting for space, unlock, return 1.
- **L38–L43** Closing sets the flag under the lock and broadcasts, so **every** sleeping worker wakes, re-checks the condition and exits through L32.
- **L46–L50** Trial division: the cost of testing n grows like √n for primes, so tasks are uneven.
- **L51–L53** The queue and the shared results. `total` is an atomic, updated once per task (L61); `tasks_done` counts tasks per worker for the report.
- **L55–L65** The worker loop: pop until the queue says it's finished, count primes into a local variable, publish once.
- **L67–L80** One timed run: fresh queue (capacity 64, so the producer blocks sometimes: the bounded case is exercised), start the workers, push all tasks (`chunk`-sized ranges; the last may be shorter), close, join. The join (L76) also guarantees that all updates of `total` are visible when we read it.
- **L82–L95** For 1, 2 and 4 workers: best of 2 runs, then print the count, time, speedup relative to 1 worker, and the per-worker task counts.

Output on the course's runner (2 cores):

```text
1 worker(s): 114155 primes below 1500000 in 239.7 ms, speedup 1.00, tasks per worker: 150
2 worker(s): 114155 primes below 1500000 in 884.7 ms, speedup 0.27, tasks per worker: 75 75
4 worker(s): 114155 primes below 1500000 in 985.9 ms, speedup 0.24, tasks per worker: 62 29 29 30
```

**The correctness part** is exactly right: every run finds 114 155 primes below 1.5 million (the true value of π(1 500 000)), the tasks are shared between the workers, and with 4 workers on 2 cores the counts vary from run to run because whichever worker is free takes the next task.

**The timing part is a warning, not a result.** Two workers took *longer* than one. Nothing in the program explains that: the workers share almost nothing (one lock operation and one atomic add per 10 000 numbers). The cause is the machine: the course's runner is a shared sandbox that limits how much CPU time a program may use. When two threads run flat out, the program exhausts its CPU allowance twice as fast and is then paused by the operating system until the next accounting period, so wall-clock time *increases*. To confirm, a plain two-thread `pthread_create` version with no queue at all showed the same 2–2.5× slowdown on the runner at the same time, and an OpenMP `parallel for` too.

You will meet exactly this on clusters: SLURM confines a job to the CPUs it requested using the same mechanism (Linux control groups). Ask for `--cpus-per-task=1` and start 8 OpenMP threads, and your threads share one core, or the job is throttled; the program gets slower, not faster. **Always match the number of threads to the cores you were actually given** (`OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, Module 4).

On a dedicated 2-core Linux machine, the same program gives:

```text
1 worker(s): 114155 primes below 1500000 in 384.7 ms, speedup 1.00, tasks per worker: 150
2 worker(s): 114155 primes below 1500000 in 184.3 ms, speedup 2.09, tasks per worker: 60 90
4 worker(s): 114155 primes below 1500000 in 189.0 ms, speedup 2.04, tasks per worker: 71 24 30 25
```

That is what the design predicts: near-perfect speedup on 2 cores (the slight superlinearity is measurement noise), no gain from 4 workers on 2 cores, and an uneven task count per worker. The uneven counts show the dynamic load balancing working: tasks with large numbers cost more (trial division up to √n), so a worker that happened to take expensive tasks completes fewer of them, and nobody waits idle. A static split of the range into two halves would give the second half about 1.6 times the work of the first (the cost grows roughly like n^1.5), and a speedup of about 1.6 at best.
:::
