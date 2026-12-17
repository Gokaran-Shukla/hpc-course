---
title: "OpenMP IV: Tasks, Dependences and Taskloops"
part: Part II · Shared-Memory Programming with OpenMP
focus: ★★★ Core
time: 12 h
summary: Parallelism that loops can't express. The task construct and the task model (creation, deferred execution, task scheduling points); the data environment of tasks and its default (firstprivate unless shared in the enclosing context), the most common task bug; waiting with taskwait, taskgroup and barriers; recursive divide-and-conquer with cutoffs (if, final, mergeable); traversing linked lists and trees; task dependences (in, out, inout, mutexinoutset, inoutset, depobj) and dataflow graphs; taskloop with grainsize, num_tasks and reductions; task reductions (task_reduction, in_reduction); tied and untied tasks, priorities and detached tasks; task overheads and granularity. Project - a task-parallel merge sort with a cutoff study.
---

Work-sharing loops need the amount of work to be known in advance and divided into iterations. Much real work isn't like that: recursive algorithms (quicksort, tree traversals, adaptive integration), linked data structures, and graphs of operations where each step can start as soon as its inputs are ready. OpenMP **tasks**, introduced in OpenMP 3.0 and extended in every version since, express all of these. A task is a piece of work (code plus its data) that is **created** at one point and **executed** later, by any thread of the team.

## 8.1 The task construct

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    #pragma omp parallel num_threads(4)
    #pragma omp single                         /* one thread creates the tasks ... */
    {
        for (int i = 0; i < 6; i++) {
            #pragma omp task                   /* ... any thread of the team may run them */
            printf("task %d run by thread %d\n", i, omp_get_thread_num());
        }
        printf("all tasks created by thread %d\n", omp_get_thread_num());
    }                                          /* barrier: all tasks are complete here */
    return 0;
}
```

The usual structure is **parallel + single**: the team is created, one thread runs the code that generates tasks, and the other threads, waiting at the implicit barrier at the end of `single`, pick up tasks and execute them. (At a barrier, waiting threads execute pending tasks; the barrier completes only when all tasks of the team have finished.)

When a thread encounters a `task` construct, the runtime packages the code and its data environment and may either **defer** it (put it in a queue for any thread) or execute it **immediately** (an *undeferred* task). The order and placement of task execution are up to the runtime, so never assume an order unless you specify dependences.

**Task scheduling points** are where a thread may switch to executing another task: at task creation, at `taskwait`, at the end of a task, at barriers, at `taskyield`, and a few others. A **tied** task (the default) is resumed by the same thread if it is suspended; an **untied** task may be resumed by any thread.

## 8.2 The data environment of tasks

This is the most important rule of the module. A task runs **later**, maybe after the variables it uses have changed or gone out of scope. So the default for tasks is different from parallel regions:

- A variable that is **shared** in the context where the task is created stays **shared** in the task.
- Any other variable referenced in the task (one that is private in that context, e.g. a local variable of a function called inside a parallel region, or a loop counter) is **firstprivate**: the task gets a **copy** of its value **at creation time**.

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    int shared_count = 0;                      /* shared in the parallel region */
    #pragma omp parallel num_threads(2)
    #pragma omp single
    {
        for (int i = 0; i < 3; i++) {          /* i is private to the single thread */
            #pragma omp task                   /* i is firstprivate: each task keeps its own i */
            {
                printf("task sees i = %d\n", i);
                #pragma omp atomic
                shared_count++;                /* shared_count stays shared */
            }
        }
    }
    printf("tasks run: %d\n", shared_count);
    return 0;
}
```

The firstprivate default is what you want for loop counters: each task remembers *its* value of `i`. But it bites when a task is meant to **return a result** through a local variable of the creating function:

```c norun
int sum(Node *t) {
    if (!t) return 0;
    int left, right;                     /* locals of this call: not shared ... */
    #pragma omp task                     /* ... so the task gets its own copy of left */
    left = sum(t->left);                 /* writes the copy, which is then discarded */
    #pragma omp task
    right = sum(t->right);
    #pragma omp taskwait
    return left + right + t->value;      /* reads the uninitialised originals */
}
```

Fix: declare the result variables `shared` on the task: `#pragma omp task shared(left)`. They live on the creating function's stack, which is safe because the `taskwait` keeps the function from returning before the tasks finish. As with parallel regions, `default(none)` on tasks forces you to state everything explicitly.

:::quiz single
Inside a function called from a parallel region, `int x = 5; #pragma omp task { x = 10; } #pragma omp taskwait printf("%d", x);` prints:
- [x] 5
- [ ] 10
- [ ] An undefined value
- [ ] Either 5 or 10
> `x` is private in the enclosing context (a local of the calling thread), so it is firstprivate in the task: the task changes its own copy. Use `shared(x)` to get 10.
:::

:::quiz multi
Which variables are shared, by default, in a task created inside `#pragma omp parallel` → `#pragma omp single` in `main`?
- [x] A variable declared in `main` before the parallel region
- [x] A global variable
- [ ] The loop counter of a `for` loop written inside the single block
- [ ] A variable declared inside the single block
> Variables shared in the parallel region stay shared; variables private to the thread running single (declared inside the region) become firstprivate.
:::

:::exercise The lost result
`tree_sum` adds up the values of a binary tree with one task per subtree. It returns wrong results: the results of the child tasks never reach the parent. Fix the data-sharing of the task.
```c starter
#include <stddef.h>
typedef struct Node { long value; struct Node *left, *right; } Node;

long tree_sum(Node *t) {
    if (t == NULL) return 0;
    long l = 0, r = 0;
    #pragma omp task
    l = tree_sum(t->left);
    #pragma omp task
    r = tree_sum(t->right);
    #pragma omp taskwait
    return l + r + t->value;
}
```
```c solution
#include <stddef.h>
typedef struct Node { long value; struct Node *left, *right; } Node;

long tree_sum(Node *t) {
    if (t == NULL) return 0;
    long l = 0, r = 0;
    #pragma omp task shared(l)          /* the task writes the parent's l, not a copy */
    l = tree_sum(t->left);
    #pragma omp task shared(r)
    r = tree_sum(t->right);
    #pragma omp taskwait                /* l and r are final, and still alive, after this */
    return l + r + t->value;
}
```
```c tests
#include <stdlib.h>
static Node pool[1023];
static Node *build(int *next, int depth) {
    if (depth == 0) return NULL;
    Node *n = &pool[(*next)++];
    n->value = *next;
    n->left = build(next, depth - 1);
    n->right = build(next, depth - 1);
    return n;
}
int main(void) {
    int next = 0;
    Node *root = build(&next, 10);                  /* 1023 nodes valued 1 .. 1023 */
    long s = -1;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    s = tree_sum(root);
    CHECK_INT(s, 1023L * 1024 / 2);
    CHECK_INT(tree_sum(NULL), 0);
    return CM_DONE();
}
```
- **L6** `l` and `r` are local variables of this call, private to the thread executing it.
- **L7–L10** Without a clause, the tasks got **firstprivate** copies of `l` and `r` and wrote their sums there; the parent's `l` and `r` stayed 0, so the starter returned just the root's value. `shared(l)` and `shared(r)` make each task write the parent's variables.
- **L11** `taskwait` waits for the two child tasks, so the writes are complete and visible. It also guarantees that this function doesn't return, and its stack variables `l` and `r` don't disappear, while the tasks still use them.
:::

## 8.3 Waiting for tasks

| Construct | Waits for |
|---|---|
| `#pragma omp taskwait` | the **child** tasks of the current task (not their descendants) |
| `#pragma omp taskgroup { … }` | all tasks created in the block **and all their descendants** |
| a barrier (explicit or implicit) | all tasks created by the team so far |
| `taskwait depend(...)` (5.0) | only the tasks with matching dependences |

Use `taskwait` in recursive functions (each level waits for its own children, whose own `taskwait` covers their children). Use `taskgroup` when tasks may spawn further tasks that you also need to complete, without adding a `taskwait` inside them.

:::exercise taskwait or taskgroup?
`spawn_and_wait` creates a task that itself creates a slow task writing `*result`. After waiting, the function must see the final value. The starter's `taskwait` waits only for the direct child, which finishes immediately after *creating* the grandchild. Make the wait cover all descendants.
```c starter
#include <unistd.h>
void spawn_and_wait(int *result) {
    #pragma omp task
    {
        #pragma omp task
        { usleep(30000); *result = 42; }      /* a grandchild that takes 30 ms */
    }
    #pragma omp taskwait
}
```
```c solution
#include <unistd.h>
void spawn_and_wait(int *result) {
    #pragma omp taskgroup                     /* waits for every task created inside, at any depth */
    {
        #pragma omp task
        {
            #pragma omp task
            { usleep(30000); *result = 42; }  /* a grandchild that takes 30 ms */
        }
    }
}
```
```c tests
int main(void) {
    int r = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    {
        spawn_and_wait(&r);
        CHECK_INT(r, 42);
    }
    return CM_DONE();
}
```
- **L3** `taskgroup` waits at its end for all tasks created inside the block **and their descendant tasks**. With `taskwait`, the function returned as soon as the child task had finished, which happened right after it created the grandchild; the grandchild was still sleeping, so the caller saw 0.
- **L5–L8** The task tree itself is unchanged. (`result` is a pointer variable: firstprivate in both tasks, which is fine, since the copies point to the same `int`.)
:::

## 8.4 Divide and conquer, and granularity

Recursive algorithms map naturally onto tasks: create a task per subproblem, then wait. The classic teaching example is Fibonacci:

```c
#include <stdio.h>
#include <omp.h>

static long fib(int n) {
    if (n < 2) return n;
    if (n < 20) return fib(n - 1) + fib(n - 2);      /* cutoff: small problems run serially */
    long x, y;
    #pragma omp task shared(x)
    x = fib(n - 1);
    #pragma omp task shared(y)
    y = fib(n - 2);
    #pragma omp taskwait
    return x + y;
}

int main(void) {
    long r;
    double t0 = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    r = fib(34);
    printf("fib(34) = %ld in %.3f s\n", r, omp_get_wtime() - t0);
    return 0;
}
```

Creating a task costs roughly 0.1–1 µs (allocating the task, copying firstprivate data, queueing, and later dequeuing). Without the cutoff, `fib(34)` would create about 18 million tasks for additions that take a nanosecond: the program would be dozens of times slower than serial. **Granularity** is the key performance parameter: each task should do at least several microseconds of work, and there should still be many more tasks than threads (at least 10 per thread) for load balancing. Tools for controlling it:

- an explicit **cutoff** in the code (the `if (n < 20)` above), the most portable and efficient;
- **`if(expr)`** clause: when false, the task is **undeferred**: executed immediately by the creating thread (but still a task, with its overhead);
- **`final(expr)`**: when true, the task and **all its descendants** are *included* tasks, executed immediately and sequentially; `omp_in_final()` lets the code switch to a serial path;
- **`mergeable`**: allows the implementation to run an included/undeferred task in the parent's data environment, avoiding copies.

:::quiz multi
Which statements about task granularity are true?
- [x] Tasks that do only a few nanoseconds of work make a program slower than serial
- [x] There should be many more tasks than threads, so idle threads can always find work
- [ ] The more tasks, the better
- [x] A cutoff that switches to serial code for small subproblems is the usual remedy
> Too few tasks: poor load balance. Too many tiny ones: overhead dominates.
:::

## 8.5 Lists, trees and pipelines

Loops over linked lists can't be work-shared (the iteration count isn't known in advance), but one thread can walk the list and create a task per element:

```c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct Item { double x; struct Item *next; } Item;

int main(void) {
    Item *head = NULL;
    for (int i = 0; i < 1000; i++) {            /* build a list of 1000 items */
        Item *it = malloc(sizeof *it);
        it->x = i; it->next = head; head = it;
    }
    #pragma omp parallel
    #pragma omp single
    for (Item *p = head; p != NULL; p = p->next) {
        #pragma omp task                        /* p is firstprivate: each task keeps its item */
        p->x = sqrt(p->x) * 2.0;
    }
    double s = 0;
    for (Item *p = head; p != NULL; p = p->next) s += p->x;
    printf("sum = %.6f\n", s);
    while (head) { Item *n = head->next; free(head); head = n; }
    return 0;
}
```

Because `p` is private to the single thread, each task captures the current pointer: exactly what we want. For very cheap per-item work, create one task per **block** of items instead.

## 8.6 Task dependences: dataflow

The `depend` clause states what data a task reads and writes; the runtime then orders tasks so that each task starts only after the tasks it depends on have finished, while independent tasks run in parallel. The task graph becomes a **dataflow** graph, built automatically from the order in which tasks are created:

| Dependence type | Meaning |
|---|---|
| `depend(in: x)` | reads `x`: waits for previously created tasks with `out`/`inout` on `x` |
| `depend(out: x)`, `depend(inout: x)` | writes `x`: waits for previous tasks with any dependence on `x` |
| `depend(mutexinoutset: x)` (5.0) | like inout, but tasks in the same set may run in any order, one at a time (e.g. accumulating into `x`) |
| `depend(inoutset: x)` (5.1) | tasks in the set may run concurrently with each other, but after earlier and before later `in`/`out` tasks |
| `depend(depobj: d)` | a dependence stored in an `omp_depend_t` object (`#pragma omp depobj`) |

Dependences are matched by **address** (an lvalue or array section such as `a[0:n]`), and only among **sibling** tasks (children of the same task).

```c
#include <stdio.h>
#include <unistd.h>

int main(void) {
    double a = 0, b = 0, c = 0, d = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    {
        #pragma omp task depend(out: a)
        { usleep(20000); a = 1.0; }                 /* produce a (slowly) */
        #pragma omp task depend(in: a) depend(out: b)
        b = a + 1.0;                                 /* both consume a ... */
        #pragma omp task depend(in: a) depend(out: c)
        c = a * 10.0;                                /* ... and may run in parallel */
        #pragma omp task depend(in: b, c) depend(out: d)
        d = b + c;                                   /* waits for both */
        #pragma omp taskwait
        printf("a = %g, b = %g, c = %g, d = %g\n", a, b, c, d);
    }
    return 0;
}
```

:::figure The task graph of the example: a feeds b and c, which run in parallel; d waits for both.
<svg viewBox="0 0 420 120" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13">
<g fill="#4c8bf5" opacity=".9"><circle cx="50" cy="60" r="22"/><circle cx="210" cy="30" r="22"/><circle cx="210" cy="90" r="22"/><circle cx="370" cy="60" r="22"/></g>
<g fill="#fff" text-anchor="middle"><text x="50" y="65">a</text><text x="210" y="35">b</text><text x="210" y="95">c</text><text x="370" y="65">d</text></g>
<g stroke="currentColor" stroke-width="1.5" opacity=".7" marker-end="url(#ar)"><line x1="72" y1="54" x2="186" y2="34"/><line x1="72" y1="66" x2="186" y2="86"/><line x1="232" y1="34" x2="346" y2="54"/><line x1="232" y1="86" x2="346" y2="66"/></g>
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
</svg>
:::

Dependences enable algorithms whose parallelism is irregular but known locally: blocked matrix factorisations (each block operation depends on a few earlier block operations), wavefronts, and pipelines where stage *k* of item *i* depends on stage *k* of item *i − 1* and stage *k − 1* of item *i*.

:::exercise Declare what each task reads
Task A produces `a` (slowly); B and C read it; D combines B and C. The starter declares only what B and C *write*, so the runtime doesn't know they need `a`, and they run before A has produced it. Add the missing dependences.
```c starter
#include <unistd.h>
double pipeline(void) {
    double a = 0, b = 0, c = 0, d = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    {
        #pragma omp task depend(out: a)
        { usleep(30000); a = 2.0; }
        #pragma omp task depend(out: b)
        b = a * 3.0;
        #pragma omp task depend(out: c)
        c = a + 4.0;
        #pragma omp task depend(in: b, c) depend(out: d)
        d = b + c;
    }
    return d;
}
```
```c solution
#include <unistd.h>
double pipeline(void) {
    double a = 0, b = 0, c = 0, d = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    {
        #pragma omp task depend(out: a)                   /* A writes a */
        { usleep(30000); a = 2.0; }
        #pragma omp task depend(in: a) depend(out: b)     /* B reads a: runs after A */
        b = a * 3.0;
        #pragma omp task depend(in: a) depend(out: c)     /* C reads a: after A, in parallel with B */
        c = a + 4.0;
        #pragma omp task depend(in: b, c) depend(out: d)  /* D reads b and c: after B and C */
        d = b + c;
    }                                                     /* barrier: all tasks finished */
    return d;
}
```
```c tests
int main(void) {
    CHECK_DBL(pipeline(), 12.0, 1e-12);       /* b = 6, c = 6 */
    return CM_DONE();
}
```
- **L7–L8** A declares that it writes `a`.
- **L9–L12** B and C read `a`, so they must say `depend(in: a)`. The runtime only knows what you declare: in the starter, B and C had no dependence on A at all, so idle threads started them immediately while A was still sleeping. They read `a = 0`, giving b = 0, c = 4 and d = 4. With `in: a`, both wait for A, and since two `in` dependences don't conflict, B and C can still run at the same time.
- **L13–L14** D waits for B and C (it declares `in` on both results).
- **L15** The barrier at the end of `single` (and of the region) waits for all tasks, so `d` is final when it is returned. (The variables are shared in the parallel region, so they are shared in the tasks too.)
:::

## 8.7 taskloop

`taskloop` divides a loop into tasks, like `for` divides it among threads, but the chunks become tasks that any thread can execute and that combine with other tasks. Typical use: parallelising a loop **inside** a task-based program, or a loop with irregular iterations where the dynamic execution of tasks gives load balancing.

```c norun
#pragma omp parallel
#pragma omp single
#pragma omp taskloop grainsize(1000)      /* tasks of about 1000 iterations */
for (long i = 0; i < n; i++) work(i);
```

| Clause | Purpose |
|---|---|
| `grainsize(g)` | each task gets between g and 2g iterations (5.1: `strict` modifier for exactly g) |
| `num_tasks(k)` | create k tasks |
| `nogroup` | don't wrap the taskloop in an implicit taskgroup (by default it waits for its tasks) |
| `reduction(op: x)` (5.0) | a reduction over the loop's tasks |
| `collapse`, `private`, `firstprivate`, `lastprivate`, `shared`, `if`, `final`, `priority`, `untied`, `mergeable` | as for loops and tasks |

`#pragma omp taskloop simd` adds vectorisation of each task's chunk.

:::exercise A taskloop reduction
`count_multiples(n)` counts the numbers 1 … n divisible by 3 or 5 with a taskloop. The starter's clauses give each task a private copy of `count` and discard it. Use a reduction.
```c starter
long count_multiples(long n) {
    long count = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    #pragma omp taskloop grainsize(500) firstprivate(count)
    for (long i = 1; i <= n; i++)
        if (i % 3 == 0 || i % 5 == 0) count++;
    return count;
}
```
```c solution
long count_multiples(long n) {
    long count = 0;
    #pragma omp parallel num_threads(4)
    #pragma omp single
    #pragma omp taskloop grainsize(500) reduction(+:count)   /* each task counts privately; summed at the end */
    for (long i = 1; i <= n; i++)
        if (i % 3 == 0 || i % 5 == 0) count++;
    return count;
}
```
```c tests
int main(void) {
    CHECK_INT(count_multiples(15), 7);
    CHECK_INT(count_multiples(100000), 46667);
    CHECK_INT(count_multiples(1), 0);
    return CM_DONE();
}
```
- **L5** `reduction(+:count)` on the taskloop (OpenMP 5.0) gives each generated task a private `count` starting at 0 and adds all of them into the original when the taskloop's implicit taskgroup ends. With `firstprivate(count)`, each task incremented its own copy, which was discarded; the function returned 0.
- **L6–L7** The loop body is unchanged; the taskloop splits the 100 000 iterations into tasks of 500 to 1000 iterations.
:::

**Task reductions** in general (OpenMP 5.0): `#pragma omp taskgroup task_reduction(+: s)` declares a reduction over all tasks of the group, and each participating task declares `in_reduction(+: s)`. Inside the task, `s` refers to a per-thread (or per-task) private copy; the copies are combined when the taskgroup ends. This makes reductions possible in recursive task code.

## 8.8 Scheduling, priorities and other features

- **Work stealing.** Implementations keep a task queue per thread: a thread pushes the tasks it creates onto its own queue and executes from it (depth-first, good for locality); an idle thread steals tasks from another thread's queue (usually the oldest, which tends to be the largest piece of work). This is why recursive task programs balance load automatically.
- **`priority(p)`**: a hint (0 … `OMP_MAX_TASK_PRIORITY`, which defaults to 0, so priorities are ignored unless you set that variable) that tasks with higher priority should run first, e.g. tasks on the critical path of a dependence graph.
- **`untied`**: the task may resume on a different thread after a scheduling point; useful for long-running task generators, but it breaks thread-identity assumptions (`omp_get_thread_num()` can change, threadprivate data changes).
- **`taskyield`**: a hint that the current task can be suspended in favour of others (e.g. while polling).
- **`detach(event)`** (5.0): the task completes only when `omp_fulfill_event(event)` is called, typically by an asynchronous operation (MPI request, GPU transfer), so dependences can express asynchronous I/O.
- **Tasks and threads**: tasks don't replace thread affinity; a task touching data first-touched by another socket pays the NUMA cost like any thread.

:::quiz single
A thread waiting at a barrier while tasks remain pending will:
- [ ] Sleep until all tasks are finished
- [x] Execute pending tasks itself
- [ ] Abort the remaining tasks
- [ ] Return an error
> Barriers are task scheduling points: idle threads help execute the outstanding tasks.
:::

:::quiz multi
Which statements about `depend` are true?
- [x] Dependences are only enforced among sibling tasks (with the same parent)
- [x] Two tasks with `depend(in: x)` may run at the same time
- [ ] A task with `depend(out: x)` can start before a previously created task with `depend(in: x)` finishes
- [x] Dependences are matched by the address of the listed storage
> An `out` dependence waits for all previously created tasks that read or write the same location (anti and output dependences are respected too).
:::

## Review quiz

:::quiz single
What does the following print? `int n = 0; #pragma omp parallel num_threads(4) { #pragma omp task { #pragma omp atomic n++; } } printf("%d", n);`
- [ ] 1
- [x] 4
- [ ] 0
- [ ] Unpredictable
> Without `single`, each of the 4 threads executes the task construct and creates one task: 4 tasks, all completed at the barrier at the end of the region.
:::

:::quiz single
Why does a naive task-parallel Fibonacci without a cutoff often run slower than the serial version?
- [ ] Tasks can't be nested
- [x] It creates millions of tasks, each doing far less work than the cost of creating and scheduling a task
- [ ] taskwait is a barrier for the whole team
- [ ] Recursion is not allowed inside tasks
> The fix is granularity control: serial recursion below a threshold.
:::

:::quiz multi
Which are good uses of tasks rather than a work-sharing loop?
- [x] Traversing a linked list and processing each element
- [x] A recursive divide-and-conquer algorithm such as merge sort
- [ ] Adding two large arrays element by element
- [x] A set of operations whose order is constrained by data dependences
> A uniform array loop is best served by `omp for` with a static schedule.
:::

:::quiz single
`#pragma omp task if(0)` creates:
- [ ] No task: the block is skipped
- [x] An undeferred task, executed immediately by the encountering thread
- [ ] A task with the lowest priority
- [ ] A compile error
> The task still exists (its data environment is set up), but the creator executes it before continuing.
:::

:::quiz multi
`#pragma omp taskloop grainsize(100)` over 1050 iterations: which task sizes does the specification allow?
- [x] 105 iterations per task
- [x] 150 iterations per task
- [ ] 50 iterations per task
- [ ] 210 iterations per task
- [x] 199 iterations per task
> Each task must get at least the grain size (unless the loop is shorter) and fewer than twice the grain size. GCC creates 10 tasks of 105.
:::

:::quiz single
Which construct waits for all tasks created inside it **including** grandchildren?
- [ ] `taskwait`
- [x] `taskgroup`
- [ ] `taskyield`
- [ ] `single nowait`
> `taskwait` waits only for the current task's children.
:::

:::quiz multi
In `#pragma omp parallel` → `#pragma omp single` → `for (int i = 0; i < n; i++) { #pragma omp task process(&data[i]); }`, which statements are true?
- [x] Each task receives its own copy of `i` taken when the task was created
- [x] `data` (declared before the parallel region) is shared by all tasks
- [ ] All tasks use the final value of `i`
- [x] The tasks are guaranteed to be complete after the end of the single construct (its barrier)
> `i` is private to the single thread, so it is firstprivate in the tasks.
:::

:::quiz single
Why do work-stealing schedulers let idle threads steal the **oldest** task from another thread's queue?
- [ ] Old tasks have the highest priority
- [x] In recursive programs the oldest tasks are near the root, representing the largest pieces of work, so one steal gives the thief a lot to do
- [ ] Young tasks can't be stolen
- [ ] It's random
> The owner works depth-first on its youngest tasks (cache-friendly), thieves take big chunks from the other end: few steals, good balance.
:::

## Challenge questions

1. **Parallel quicksort.** Why is task-parallel quicksort harder to make efficient than merge sort?

:::answer Answer
In merge sort the splitting is free and balanced (halves), and the expensive step, the merge, comes after the recursive calls; parallelism is plentiful near the leaves. In quicksort, the partitioning step comes first and is done serially by one task: the top-level partition of n elements is O(n) work on one thread, so the span is at least O(n) (the first levels have little parallelism); with bad pivots the tree is unbalanced and the span grows further. Efficient parallel quicksorts partition in parallel at the top levels (parallel partition via prefix sums, or sample sort with many pivots, Module 28), and use median-of-three or sampling for pivots. Merge sort also has a serial merge at the top (O(n)); a parallel merge (splitting by binary search) removes that bottleneck.
:::

2. **Dependences versus barriers.** A code performs a blocked LU factorisation with `#pragma omp for` loops separated by barriers at each step. Explain why a task-dependence version can be much faster on many cores.

:::answer Answer
With barriers, each step k waits until **all** updates of step k − 1 are done, although the factorisation of the next panel only needs the updates of its own column of blocks. As the matrix shrinks, each step has less work, so many threads idle at every barrier (and the serial panel factorisation is fully exposed). With dependences, each block operation (factor the panel block, solve the row and column blocks, update the trailing blocks) starts as soon as the specific blocks it reads are ready. Work from step k + 1 (and beyond) overlaps with step k's remaining updates ("lookahead"), the critical path (the chain of panel factorisations) can be prioritised, and idle time collapses. This is the design of libraries such as PLASMA and Chameleon, and of runtime systems such as StarPU and PaRSEC.
:::

3. **What is wrong?** `#pragma omp parallel for for (i = 0; i < n; i++) { #pragma omp task process(a[i]); }`

:::answer Answer
It works, but it is a strange mixture. Each thread creates tasks for its share of iterations, and the tasks are executed by any threads, at the latest at the implicit barrier at the end of the loop. The work-sharing already gives every thread work, and adding a task per iteration only adds overhead (task creation per iteration) unless `process` has very irregular costs, in which case the tasks rebalance. Clearer alternatives: `#pragma omp parallel for schedule(dynamic)` if the costs vary, or `taskloop` from a single thread. (One subtle point: `a[i]` is evaluated inside the task, and `i` is firstprivate, so each task uses the right element.)
:::

## Plan your project: a task-parallel merge sort

Sort 2 Mi random integers with a recursive merge sort that creates two tasks per split above a **cutoff** size, and below it sorts serially; below 32 elements, use insertion sort. Measure:

- the serial version (no tasks, one thread);
- the task version with cutoffs of 64, 1 000, 10 000 and 100 000 elements, on all cores;
- for each run, the time (best of 2) and the number of tasks created, and verify that the result is sorted.

**Design decisions**

- *Data environment*: the arrays `a` and `tmp` are pointers that tasks receive as firstprivate copies pointing to the same shared memory; `lo`, `mid`, `hi` and `cutoff` are firstprivate values. No results are returned through local variables, so no `shared` clause is needed.
- *Synchronisation*: a `taskwait` before each merge, because the merge needs both sorted halves.
- *Disjoint writes*: each task writes only `a[lo, hi)` and `tmp[lo, hi)`, its own range, so tasks never conflict.
- *Counting tasks*: an atomic counter incremented by 2 at each split above the cutoff.
- *Predict*: how many tasks does a cutoff of 64 create for 2 Mi elements? (About 2·n/64.) Which cutoff will be fastest?

**Milestones**: (1) serial merge sort with verification; (2) tasks with parallel + single; (3) the cutoff; (4) the measurement table; (5) analysis.

**Extensions**: a parallel merge for the top levels (split the larger half at its midpoint, find the split point in the other half by binary search, merge the two pairs in parallel); `final(hi - lo <= cutoff)` instead of the explicit if/else; compare with `qsort` from the C library; sort 64-bit keys with payloads.

:::answer Full solution with line-by-line explanation
```c perf
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>

static long tasks_created;                       /* how many tasks a run created */

static void merge(const int *a, long lo, long mid, long hi, int *tmp) {
    long i = lo, j = mid, k = lo;
    while (i < mid && j < hi) tmp[k++] = a[i] <= a[j] ? a[i++] : a[j++];
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
}

/* sort a[lo, hi) using tmp[lo, hi) as scratch; result ends up in a */
static void msort(int *a, int *tmp, long lo, long hi, long cutoff) {
    if (hi - lo < 2) return;
    if (hi - lo <= 32) {                         /* insertion sort for tiny ranges */
        for (long i = lo + 1; i < hi; i++) {
            int v = a[i]; long j = i - 1;
            while (j >= lo && a[j] > v) { a[j + 1] = a[j]; j--; }
            a[j + 1] = v;
        }
        return;
    }
    long mid = lo + (hi - lo) / 2;
    if (hi - lo > cutoff) {                      /* big enough: sort the halves as two tasks */
        #pragma omp atomic
        tasks_created += 2;
        #pragma omp task                         /* a, tmp, lo, mid, cutoff are firstprivate */
        msort(a, tmp, lo, mid, cutoff);
        #pragma omp task
        msort(a, tmp, mid, hi, cutoff);
        #pragma omp taskwait                     /* both halves must be sorted before merging */
    } else {                                     /* small: sort serially in this task */
        msort(a, tmp, lo, mid, cutoff);
        msort(a, tmp, mid, hi, cutoff);
    }
    merge(a, lo, mid, hi, tmp);
    memcpy(a + lo, tmp + lo, (hi - lo) * sizeof(int));
}

static double sort_run(int *a, const int *orig, int *tmp, long n, long cutoff, int threads) {
    memcpy(a, orig, n * sizeof(int));
    tasks_created = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    #pragma omp single                           /* one thread starts the recursion; all execute tasks */
    msort(a, tmp, 0, n, cutoff);
    return omp_get_wtime() - t0;
}

int main(void) {
    const long n = 1 << 21;
    int *orig = malloc(n * sizeof(int)), *a = malloc(n * sizeof(int)), *tmp = malloc(n * sizeof(int));
    uint32_t s = 12345;
    for (long i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; orig[i] = (int)(s >> 1); }
    int P = omp_get_num_procs();
    long cutoffs[] = {n, 64, 1000, 10000, 100000};
    printf("%ld integers, up to %d threads\n%-22s %8s %10s %10s\n", n, P, "version", "threads", "tasks", "time (ms)");
    for (int c = 0; c < 5; c++) {
        int threads = c == 0 ? 1 : P;
        double best = 1e30;
        for (int r = 0; r < 2; r++) { double t = sort_run(a, orig, tmp, n, cutoffs[c], threads); if (t < best) best = t; }
        for (long i = 1; i < n; i++) if (a[i - 1] > a[i]) { printf("NOT SORTED at %ld\n", i); return 1; }
        char name[32];
        if (c == 0) snprintf(name, sizeof name, "serial (no tasks)");
        else snprintf(name, sizeof name, "tasks, cutoff %ld", cutoffs[c]);
        printf("%-22s %8d %10ld %10.1f\n", name, threads, tasks_created, best * 1e3);
    }
    printf("all results verified sorted\n");
    free(orig); free(a); free(tmp);
    return 0;
}
```
- **L7** The task counter, shared by all tasks and updated atomically.
- **L9–L14** Merge two sorted runs `a[lo, mid)` and `a[mid, hi)` into `tmp[lo, hi)`.
- **L18–L26** Ranges of fewer than 2 elements are already sorted; ranges of up to 32 elements are sorted by insertion sort: fast for tiny arrays, and it ends the recursion.
- **L27** Split point.
- **L28–L35** Above the cutoff: count two tasks, create a task for each half (both get firstprivate copies of `a`, `tmp`, `lo`, `mid`, `hi` and `cutoff`), then wait for both. The tasks work on disjoint ranges of the same arrays.
- **L36–L39** Below the cutoff: plain recursive calls, no task overhead.
- **L40–L41** Merge the sorted halves into `tmp` and copy back.
- **L44–L52** One timed sort: restore the unsorted input, reset the counter, start a team, and let one thread start the recursion inside `single`; the other threads execute tasks as soon as they are created.
- **L55–L58** Allocate, and fill the input with a linear congruential generator.
- **L59–L60** Thread count and the cutoffs; `n` as the first "cutoff" means no tasks at all (and that run uses one thread).
- **L62–L71** For each configuration: best of 2 runs, verification that the array is sorted, and a table row.

Output on the course's runner:

```text
2097152 integers, up to 2 threads
version                 threads      tasks  time (ms)
serial (no tasks)             1          0      245.2
tasks, cutoff 64              2      65534      371.6
tasks, cutoff 1000            2       8190      191.8
tasks, cutoff 10000           2        510      238.3
tasks, cutoff 100000          2         62      116.5
all results verified sorted
```

**The task counts are exact**: with a cutoff of c, the recursion splits until ranges are at most c elements, so it creates about 2n/c tasks: 65 534 for c = 64, 8 190 for c = 1 000, 510 for 10 000, 62 for 100 000 (each is 2 × (2^k − 1), because the splitting tree is a complete binary tree with 2^k − 1 splits). All five runs sort correctly.

**The times on the shared runner are noisy** (the serial run alone varies between 200 and 250 ms from run to run there), but one effect is unmistakable: with a cutoff of 64, the 65 534 tasks make the sort **slower than serial** (372 vs 245 ms). Each task costs on the order of a microsecond to create, queue and run, and a 64-element merge sort takes about the same: half the time goes to task management. On a dedicated 2-core machine:

```text
version                 threads      tasks  time (ms)
serial (no tasks)             1          0      196.6
tasks, cutoff 64              2      65534      120.1
tasks, cutoff 1000            2       8190      103.2
tasks, cutoff 10000           2        510      115.4
tasks, cutoff 100000          2         62      106.1
```

The best cutoffs reach a speedup of about 1.9 on 2 cores. The tiny cutoff still helps there (1.6×) but is clearly worse. With 62 tasks for 2 threads there are still about 30 tasks per thread, enough for balance; on a 64-core node, a cutoff of 100 000 would leave only one task per core and poor balance, so the best cutoff shrinks as the core count grows: aim for **10–100 tasks per thread**, each of at least tens of microseconds.

Notice also what limits the speedup even with a perfect cutoff: the **top-level merge** of 2 Mi elements runs on one thread after both halves finish (a serial O(n) step), the next level runs two merges in parallel, and so on. The merge tree's span is O(n), so on many cores merge sort needs a parallel merge (see the extensions) to keep scaling.
:::
