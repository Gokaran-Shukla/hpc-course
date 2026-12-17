## Study plan and how the course is weighted

The course runs to about **356 hours** and is deliberately **unequal**. Parallel programs are easy to write and hard to make correct and fast. So the heaviest weight goes to the two programming models themselves: Part II (OpenMP) and Part III (MPI) make up almost 60 % of the course. Parts IV–VI then use them on real algorithms and at real scale. Every module asks the same three questions: **what runs in parallel, what must be shared or communicated, and what does it cost?**

| Part | Modules | Level | Hours | Share |
|---|---|---|---|---|
| I · Foundations of Parallel Computing | 01–04 | Beginner | 44 h | 12% |
| II · Shared-Memory Programming with OpenMP ★ | 05–13 | Core | 99 h | 28% |
| III · Distributed-Memory Programming with MPI ★ | 14–22 | Core | 102 h | 29% |
| IV · Hybrid Programming and Performance at Scale | 23–25 | Advanced | 34 h | 10% |
| V · Parallel Algorithms and Applications | 26–30 | Advanced | 52 h | 15% |
| VI · HPC in Practice and Capstone | 31–32 | Expert | 25 h | 7% |

**Choose a pace**

| Pace | Daily time | Finishes in | Suggested rhythm |
|---|---|---|---|
| Steady | 1 h/day | about 12 months | one section a day, the module project at the weekend |
| Focused | 2 h/day | about 6 months | one module a week |
| Intensive | 5 h/day | about 10 weeks | one module every 2–3 days, project included |

**Shorter routes**

- **OpenMP only** (a multicore workstation): Modules 1–13, then 23–24 and 26.
- **MPI only** (you already know threads): Modules 1–4 and 14–22, then 24–26 and 31.
- **Practitioner's route** (you must parallelise an existing code soon): 1, 2, 4, 5, 6, 7, 14, 15, 16, 17, 19, 23, 24, 26, 31, 32.

**The method that works**

1. **Predict, then run.** Before pressing ▶ Run, write down what you expect: the output, the deadlock, the speedup. Wrong predictions are where learning happens, and predictions about parallel performance are wrong more often than anything else.
2. **Think in costs.** For every parallel loop or message, estimate:
    - the work per thread or process;
    - the bytes it must move: from memory, between caches, or over the network (α + n/β);
    - how often everyone must synchronise.

    Then compare with the measurement (Modules 2 and 24). That habit separates people who guess from people who know.

3. **Break things on purpose.** Remove a `private` clause, a barrier or a `MPI_Wait`. Swap the order of a send and a receive. Run with 3 processes instead of 4. See what happens, and what the deadlock detector and the correctness tools report.
4. **Use the widgets** (loop schedules, false sharing, collectives step by step, domain decomposition, α–β message costs, Amdahl and Gustafson, the roofline) until you can predict what they'll show.
5. **Solve every auto-graded exercise.** Press ▶ Run tests until all pass, then read the line-by-line walkthrough even if you passed: each starter contains a classic bug, and the explanation says why it is a bug. MPI exercises run as real processes; test them in your head with other process counts too.
6. **Quizzes are not optional.** Retry until you are correct *and* can explain why each wrong option is wrong.
7. **Build each module project yourself first.** Open the solution only to compare. Then run it, change one thing, and measure again. The outputs in the solutions come from the playground's shared runner, alongside numbers measured on a dedicated machine. Trust the correctness of the runner's outputs, not its timings.
8. **Work on a real machine too.**
    - Install a compiler with OpenMP (GCC or Clang) and an MPI library (Open MPI or MPICH) on your own computer.
    - If you can, get an account on a cluster.
    - Repeat the projects with more cores and more processes. The scaling plots in Modules 23–25 and 32 only become meaningful there.
9. **Spaced repetition.** Once a week, do 20 questions in the [Practice Arena](arena.html), drawn from your review deck.

**Prerequisites:** C at the level of functions, pointers, arrays, structs and dynamic memory. The companion [C course](https://gokaran-shukla.github.io/c-course/) covers it. You also need enough mathematics to follow vectors, matrices and simple differential equations. Module 12 (GPU offload) is easier after the [CUDA course](https://gokaran-shukla.github.io/cuda-course/), though it doesn't require it. Parts IV–VI assume Parts II and III.
